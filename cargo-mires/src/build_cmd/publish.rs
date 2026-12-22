//! Artifact publishing into `out_dir`: primary JS, sidecars, external runtime shim, chunks, and npm package.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::{Artifact, ArtifactManifest, SafeRelPath, Sha256Hex};

use crate::cli::OutputFormat;
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{PackageContext, ResolvedBuildConfig, ResolvedNpmConfig};
use crate::npm::{self, NpmChunkExport, NpmPackageInput};
use crate::sysroot::ToolchainInfo;
use crate::util::append_ext;

use super::manifest::{
    chunk_should_emit_use_client, extract_external_imports, extract_local_asset_candidates,
    extract_published_chunks, find_artifact_manifest, find_parts_dir, find_sidecar,
    js_imports_react_server, locate_raw_artifact, publish_parts_dir, validate_npm_portable_imports,
    NpmImportValidationContext, PublishedManifest,
};
use super::plan::{CompiledBuild, PublishedBuild};
use super::source_map::{
    rewrite_dev_parts_dir_imports, rewrite_source_map_for_publish, rewrite_source_mapping_url,
    shift_source_map_lines,
};

#[derive(Clone, Debug)]
pub(super) struct EmittedFile {
    pub(super) path: PathBuf,
    pub(super) relative_name: String,
    pub(super) bytes: u64,
}

#[derive(Clone, Debug)]
pub(super) struct PublishedArtifacts {
    pub(super) emitted: Vec<EmittedFile>,
    pub(super) program: PathBuf,
    pub(super) source_map: Option<PathBuf>,
    pub(super) dts: Option<PathBuf>,
    pub(super) runtime_file: Option<PathBuf>,
    pub(super) package_json: Option<PathBuf>,
    pub(super) manifest: Option<PublishedManifest>,
    pub(super) local_assets: Vec<PathBuf>,
    pub(super) extra_files: Vec<PathBuf>,
}

struct PrimaryJsOutput {
    out_js_path: PathBuf,
    out_js_name: String,
    out_map_name: String,
    out_dts_name: String,
    out_parts_name: String,
    rewrite_parts_from: Option<String>,
    raw_artifact: PathBuf,
    prepended_use_client: bool,
    extra_files: Vec<PathBuf>,
}

/// Stateful publisher that stages compiled JS, dev-ESM `.parts/`, source maps, `.d.mts`,
/// external runtime shims, code-split chunks, crate-local JS assets, and `package.json`
/// into `ctx.config.out_dir`.
pub(crate) struct ArtifactPublisher<'a> {
    ctx: &'a PackageContext,
    toolchain: &'a ToolchainInfo,
    emitted: Vec<EmittedFile>,
    copied: BTreeSet<String>,
}

impl ArtifactPublisher<'_> {
    /// Publish a completed [`CompiledBuild`] into `out_dir`, consuming it by value.
    pub(crate) fn publish(compiled: CompiledBuild) -> Result<PublishedBuild> {
        let artifacts = ArtifactPublisher::publish_raw(
            &compiled.plan.ctx,
            &compiled.toolchain,
            &compiled.artifact_path,
            compiled.recorded_raw.as_deref(),
        )?;
        Ok(PublishedBuild {
            plan: compiled.plan,
            artifacts,
        })
    }
}

impl<'a> ArtifactPublisher<'a> {
    fn publish_raw(
        ctx: &'a PackageContext,
        toolchain: &'a ToolchainInfo,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
    ) -> Result<PublishedArtifacts> {
        let publisher = Self {
            ctx,
            toolchain,
            emitted: Vec::new(),
            copied: BTreeSet::new(),
        };
        publisher.publish_all(artifact_path, recorded_raw)
    }

    fn out_dir(&self) -> &Path {
        &self.ctx.config.out_dir
    }

    fn record_emitted(&mut self, path: PathBuf, relative_name: String, bytes: u64) {
        self.copied.insert(relative_name.clone());
        self.emitted.push(EmittedFile {
            path,
            relative_name,
            bytes,
        });
    }

    fn has_emitted(&self, relative_name: &str) -> bool {
        self.emitted
            .iter()
            .any(|f| f.relative_name == relative_name)
    }

    fn publish_all(
        mut self,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
    ) -> Result<PublishedArtifacts> {
        fs::create_dir_all(self.out_dir()).map_err(|err| {
            io_err(
                format!(
                    "failed to create output directory `{}`",
                    self.out_dir().display()
                ),
                err,
            )
        })?;

        let stem = artifact_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                MiresError::Build(format!(
                    "artifact path `{}` has no valid UTF-8 file stem",
                    artifact_path.display()
                ))
            })?;

        let mut primary = self.publish_primary_js(artifact_path, recorded_raw, stem)?;
        let published_map = self.publish_primary_source_map(artifact_path, &primary)?;
        let (published_dts, emitted_dts_name) =
            self.publish_primary_dts(artifact_path, &primary)?;

        let manifest_src = find_artifact_manifest(&primary.raw_artifact, artifact_path);
        let (runtime_file, runtime_rel_name) =
            self.publish_external_runtime(&primary.raw_artifact, manifest_src.as_deref())?;

        // Always inspect the linker artifact manifest when present (even when no explicit
        // CLI/metadata chunks were configured) so auto-discovered `#[js_export(chunk = ...)]`
        // outputs and the deployment manifest itself are published to `out_dir`.
        let published_manifest = match manifest_src.as_deref() {
            Some(src_manifest) => Some(self.publish_manifest_and_chunks(
                src_manifest,
                &primary.raw_artifact,
                stem,
                runtime_rel_name.as_deref(),
            )?),
            None => None,
        };

        let (local_assets, local_asset_outputs) = if let Some(ref published) = published_manifest {
            self.publish_local_js_assets(&published.manifest)?
        } else {
            (Vec::new(), Vec::new())
        };
        primary.extra_files.extend(local_asset_outputs);
        primary.extra_files.sort();
        primary.extra_files.dedup();

        let package_json = if let Some(npm_config) = &self.ctx.config.npm {
            if let Some(ref published) = published_manifest {
                validate_npm_portable_imports(
                    &published.manifest,
                    &NpmImportValidationContext {
                        primary_raw_name: primary.raw_artifact.file_name().and_then(|n| n.to_str()),
                        primary_out_name: &primary.out_js_name,
                        rewrite_parts_from: primary.rewrite_parts_from.as_deref(),
                        out_parts_name: &primary.out_parts_name,
                        published_files: &self.copied,
                        out_dir: self.out_dir(),
                    },
                )?;
            }
            Some(self.publish_npm_package_json(
                npm_config,
                &primary.out_js_name,
                emitted_dts_name.as_deref(),
                published_manifest.as_ref(),
            )?)
        } else {
            None
        };

        Ok(PublishedArtifacts {
            emitted: self.emitted,
            program: primary.out_js_path,
            source_map: published_map,
            dts: published_dts,
            runtime_file,
            package_json,
            manifest: published_manifest,
            local_assets,
            extra_files: primary.extra_files,
        })
    }

    fn publish_primary_js(
        &mut self,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
        stem: &str,
    ) -> Result<PrimaryJsOutput> {
        let out_js_name = format!("{stem}.{}", self.ctx.config.format.extension());
        let out_map_name = format!("{out_js_name}.map");
        let out_dts_name = format!("{stem}.d.mts");

        let js_bytes = fs::read(artifact_path)
            .map_err(|err| io_err(format!("failed to read `{}`", artifact_path.display()), err))?;
        let raw_artifact = locate_raw_artifact(artifact_path, recorded_raw, &js_bytes);
        let src_parts_dir = find_parts_dir(&raw_artifact, artifact_path);
        let out_parts_name = format!("{stem}.parts");
        let rewrite_parts_from = src_parts_dir
            .as_deref()
            .and_then(|dir| dir.file_name().and_then(|n| n.to_str()))
            .filter(|src_name| *src_name != out_parts_name)
            .map(str::to_owned);

        let out_js_path = self.out_dir().join(&out_js_name);
        let mut prepended_use_client = false;
        let final_js_bytes = if self.ctx.config.source_map
            || self.ctx.config.use_client
            || rewrite_parts_from.is_some()
        {
            let mut js_text = String::from_utf8(js_bytes).map_err(|err| {
                MiresError::Build(format!(
                    "emitted JavaScript `{}` is not valid UTF-8: {err}",
                    artifact_path.display()
                ))
            })?;
            if let Some(from_dir) = rewrite_parts_from.as_deref() {
                js_text = rewrite_dev_parts_dir_imports(&js_text, from_dir, &out_parts_name);
            }
            if self.ctx.config.use_client
                && !js_imports_react_server(&js_text)
                && !js_text.starts_with("\"use client\"")
                && !js_text.starts_with("'use client'")
            {
                js_text = format!("\"use client\";\n{js_text}");
                prepended_use_client = true;
            }
            if self.ctx.config.source_map {
                js_text = rewrite_source_mapping_url(&js_text, &out_map_name);
            }
            js_text.into_bytes()
        } else {
            js_bytes
        };

        fs::write(&out_js_path, &final_js_bytes)
            .map_err(|err| io_err(format!("failed to write `{}`", out_js_path.display()), err))?;

        self.record_emitted(
            out_js_path.clone(),
            out_js_name.clone(),
            final_js_bytes.len() as u64,
        );

        let mut extra_files = Vec::new();
        if let Some(src_parts) = src_parts_dir {
            let out_parts_dir = self.out_dir().join(&out_parts_name);
            let (parts_bytes, part_paths) = publish_parts_dir(&src_parts, &out_parts_dir)?;
            extra_files.extend(part_paths);
            self.record_emitted(out_parts_dir, out_parts_name.clone(), parts_bytes);
        }

        Ok(PrimaryJsOutput {
            out_js_path,
            out_js_name,
            out_map_name,
            out_dts_name,
            out_parts_name,
            rewrite_parts_from,
            raw_artifact,
            prepended_use_client,
            extra_files,
        })
    }

    fn publish_primary_source_map(
        &mut self,
        artifact_path: &Path,
        primary: &PrimaryJsOutput,
    ) -> Result<Option<PathBuf>> {
        if !self.ctx.config.source_map {
            return Ok(None);
        }
        let Some(src_map) = find_sidecar(&primary.raw_artifact, artifact_path, |p| {
            append_ext(p, ".map")
        }) else {
            return Ok(None);
        };
        let map_text = fs::read_to_string(&src_map).map_err(|err| {
            io_err(
                format!("failed to read source map `{}`", src_map.display()),
                err,
            )
        })?;
        let mut rewritten = rewrite_source_map_for_publish(
            &map_text,
            &primary.out_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
        )?;
        if primary.prepended_use_client {
            rewritten = shift_source_map_lines(&rewritten, 1)?;
        }
        let out_map_path = self.out_dir().join(&primary.out_map_name);
        fs::write(&out_map_path, rewritten.as_bytes()).map_err(|err| {
            io_err(
                format!("failed to write source map `{}`", out_map_path.display()),
                err,
            )
        })?;
        self.record_emitted(
            out_map_path.clone(),
            primary.out_map_name.clone(),
            rewritten.len() as u64,
        );
        Ok(Some(out_map_path))
    }

    fn publish_primary_dts(
        &mut self,
        artifact_path: &Path,
        primary: &PrimaryJsOutput,
    ) -> Result<(Option<PathBuf>, Option<String>)> {
        if !self.ctx.config.dts {
            return Ok((None, None));
        }
        let Some(src_dts) = find_sidecar(&primary.raw_artifact, artifact_path, |p| {
            p.with_extension("d.ts")
        }) else {
            return Ok((None, None));
        };
        let bytes = fs::read(&src_dts)
            .map_err(|err| io_err(format!("failed to read `{}`", src_dts.display()), err))?;
        let out_dts_path = self.out_dir().join(&primary.out_dts_name);
        fs::write(&out_dts_path, &bytes)
            .map_err(|err| io_err(format!("failed to write `{}`", out_dts_path.display()), err))?;
        self.record_emitted(
            out_dts_path.clone(),
            primary.out_dts_name.clone(),
            bytes.len() as u64,
        );
        Ok((Some(out_dts_path), Some(primary.out_dts_name.clone())))
    }

    fn publish_external_runtime(
        &mut self,
        raw_artifact: &Path,
        manifest_src: Option<&Path>,
    ) -> Result<(Option<PathBuf>, Option<String>)> {
        let Some(shim_rel) = external_shim_relative_path(&self.ctx.config) else {
            return Ok((None, None));
        };
        let manifest_path = manifest_src.ok_or_else(|| {
            MiresError::Build(format!(
                "external runtime requested, but no artifact manifest was found beside `{}`",
                raw_artifact.display()
            ))
        })?;
        let minify_shim = self.ctx.config.mode.is_release();
        let out_shim_path = publish_external_runtime_shim(
            &self.toolchain.mires_link_path,
            self.ctx.config.format,
            minify_shim,
            manifest_path,
            self.out_dir(),
            &shim_rel,
        )?;
        let shim_bytes = fs::metadata(&out_shim_path).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(out_shim_path.clone(), shim_rel.clone(), shim_bytes);
        Ok((Some(out_shim_path), Some(shim_rel)))
    }

    fn publish_npm_package_json(
        &mut self,
        npm_config: &ResolvedNpmConfig,
        out_js_name: &str,
        emitted_dts_name: Option<&str>,
        manifest: Option<&PublishedManifest>,
    ) -> Result<PathBuf> {
        self.copy_npm_docs_and_license()?;
        let out_dir = self.out_dir();
        let chunks = manifest.map_or(&[][..], |m| m.chunks.as_slice());
        let external_imports = manifest.map_or(&[][..], |m| m.external_imports.as_slice());
        let rel_files: Vec<String> = self
            .emitted
            .iter()
            .filter(|f| !f.relative_name.ends_with(".artifacts.json"))
            .map(|f| f.relative_name.clone())
            .collect();
        let owned_chunks: Vec<(String, String, Option<String>)> = chunks
            .iter()
            .filter(|chunk| !chunk.kind.is_shared())
            .filter_map(|chunk| {
                let entry_file = chunk
                    .path
                    .strip_prefix(out_dir)
                    .ok()
                    .and_then(|p| p.to_str())?
                    .replace('\\', "/");
                let dts_file = chunk
                    .dts
                    .as_ref()
                    .and_then(|p| p.strip_prefix(out_dir).ok())
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"));
                Some((chunk.name.clone(), entry_file, dts_file))
            })
            .collect();
        let npm_chunks: Vec<NpmChunkExport<'_>> = owned_chunks
            .iter()
            .map(|(name, entry_file, dts_file)| NpmChunkExport {
                name: name.as_str(),
                entry_file: entry_file.as_str(),
                dts_file: dts_file.as_deref(),
            })
            .collect();
        let local_versions = npm::read_local_package_versions(&[
            &self.ctx.package.manifest_dir,
            &self.ctx.workspace_root,
        ]);
        let pkg_path = npm::write_package_json(
            out_dir,
            &NpmPackageInput {
                name: &self.ctx.package.name,
                version: &self.ctx.package.version,
                description: self.ctx.package.description.as_deref(),
                license: self.ctx.package.license.as_deref(),
                repository: self.ctx.package.repository.as_deref(),
                homepage: self.ctx.package.homepage.as_deref(),
                keywords: &self.ctx.package.keywords,
                format: self.ctx.config.format,
                entry_file: out_js_name,
                dts_file: emitted_dts_name,
                chunks: &npm_chunks,
                files: &rel_files,
                external_imports,
                npm_config: Some(npm_config),
                local_versions: (!local_versions.is_empty()).then_some(&local_versions),
            },
        )?;
        let pkg_bytes = fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(pkg_path.clone(), "package.json".to_owned(), pkg_bytes);
        Ok(pkg_path)
    }

    fn copy_npm_docs_and_license(&mut self) -> Result<()> {
        let mut readme_candidates = Vec::new();
        if let Some(readme) = &self.ctx.package.readme {
            let p = PathBuf::from(readme);
            readme_candidates.push(if p.is_absolute() {
                p
            } else {
                self.ctx.package.manifest_dir.join(p)
            });
        }
        readme_candidates.push(self.ctx.package.manifest_dir.join("README.md"));
        readme_candidates.push(self.ctx.workspace_root.join("README.md"));
        self.copy_first_npm_doc(&readme_candidates, "README.md")?;

        for license_name in ["LICENSE", "LICENSE.md", "LICENSE-MIT", "LICENSE-APACHE"] {
            let candidates = [
                self.ctx.package.manifest_dir.join(license_name),
                self.ctx.workspace_root.join(license_name),
            ];
            self.copy_first_npm_doc(&candidates, license_name)?;
        }
        Ok(())
    }

    fn copy_first_npm_doc(&mut self, candidates: &[PathBuf], dst_name: &str) -> Result<()> {
        if self.has_emitted(dst_name) {
            return Ok(());
        }
        let Some(src) = candidates.iter().find(|p| p.is_file()) else {
            return Ok(());
        };
        let dst = self.out_dir().join(dst_name);
        if !same_existing_file(src, &dst) {
            fs::copy(src, &dst).map_err(|err| {
                io_err(
                    format!("failed to copy `{}` to `{}`", src.display(), dst.display()),
                    err,
                )
            })?;
        }
        let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(dst, dst_name.to_owned(), bytes);
        Ok(())
    }

    fn publish_local_js_assets(
        &mut self,
        doc: &ArtifactManifest,
    ) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
        let known_emitted: BTreeSet<String> = self
            .emitted
            .iter()
            .map(|file| file.relative_name.clone())
            .collect();
        let candidates = extract_local_asset_candidates(doc, &known_emitted);
        let mut local_assets = Vec::new();
        let mut published_outputs = Vec::new();

        for rel in candidates {
            let root_candidate = self.ctx.package.manifest_dir.join(&rel);
            let src = if root_candidate.is_file() {
                Some(root_candidate)
            } else {
                let src_candidate = self.ctx.package.manifest_dir.join("src").join(&rel);
                src_candidate.is_file().then_some(src_candidate)
            };
            let Some(src) = src else {
                continue;
            };

            let dst = self.out_dir().join(&rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|err| {
                    io_err(format!("failed to create `{}`", parent.display()), err)
                })?;
            }
            if !same_existing_file(&src, &dst) {
                fs::copy(&src, &dst).map_err(|err| {
                    io_err(
                        format!(
                            "failed to copy crate-local JS asset `{}` to `{}`",
                            src.display(),
                            dst.display()
                        ),
                        err,
                    )
                })?;
            }
            let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
            published_outputs.push(dst.clone());
            self.record_emitted(dst, rel, bytes);
            local_assets.push(src);
        }

        Ok((local_assets, published_outputs))
    }

    fn publish_manifest_and_chunks(
        &mut self,
        manifest_src: &Path,
        raw_artifact: &Path,
        stem: &str,
        runtime_rel_name: Option<&str>,
    ) -> Result<PublishedManifest> {
        let raw_bytes = fs::read(manifest_src)
            .map_err(|err| io_err(format!("failed to read `{}`", manifest_src.display()), err))?;
        let doc: ArtifactManifest = serde_json::from_slice(&raw_bytes).map_err(|err| {
            MiresError::Build(format!(
                "failed to decode artifact manifest `{}`: {err}",
                manifest_src.display()
            ))
        })?;
        let external_imports = extract_external_imports(&doc);

        let out_manifest_name = format!("{stem}.artifacts.json");
        let out_manifest_path = self.out_dir().join(&out_manifest_name);
        if !same_existing_file(manifest_src, &out_manifest_path) {
            fs::write(&out_manifest_path, &raw_bytes).map_err(|err| {
                io_err(
                    format!("failed to write manifest `{}`", out_manifest_path.display()),
                    err,
                )
            })?;
        }
        self.record_emitted(
            out_manifest_path.clone(),
            out_manifest_name,
            raw_bytes.len() as u64,
        );

        let Some(src_dir) = manifest_src.parent() else {
            return Ok(PublishedManifest {
                manifest_path: out_manifest_path,
                manifest: doc,
                chunks: Vec::new(),
                external_imports,
            });
        };

        let raw_name = raw_artifact.file_name().and_then(|n| n.to_str());
        let raw_map_name = raw_name.map(|n| format!("{n}.map"));
        let raw_dts_name = raw_artifact
            .with_extension("d.ts")
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned);

        let entry_name_by_program: BTreeMap<&str, &str> = doc
            .entries
            .iter()
            .map(|(entry_name, entry)| (entry.program.as_str(), entry_name.as_str()))
            .collect();

        let mut shifted_maps: BTreeSet<String> = BTreeSet::new();
        let mut rewritten_chunks: BTreeMap<String, (u64, Sha256Hex)> = BTreeMap::new();

        for (name, artifact_doc) in &doc.artifacts {
            if Some(name.as_str()) == raw_name
                || raw_map_name.as_deref() == Some(name.as_str())
                || raw_dts_name.as_deref() == Some(name.as_str())
                || runtime_rel_name == Some(name.as_str())
                || (!self.ctx.config.source_map && name.ends_with(".map"))
                || (!self.ctx.config.dts && (name.ends_with(".d.ts") || name.ends_with(".d.mts")))
            {
                continue;
            }
            let is_js_chunk = Path::new(name)
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|ext| matches!(ext, "js" | "mjs"));

            if is_js_chunk {
                let chunk_name = entry_name_by_program.get(name.as_str()).copied();
                if let Some((prepended, bytes_len, sha)) =
                    self.publish_chunk_js_artifact(src_dir, name, chunk_name, artifact_doc)?
                {
                    if prepended {
                        if let Some(map_name) = artifact_doc.source_map.as_deref() {
                            shifted_maps.insert(map_name.to_owned());
                        }
                        rewritten_chunks.insert(name.clone(), (bytes_len, sha));
                    }
                }
            } else {
                self.copy_extra_artifact(src_dir, name)?;
            }

            if let Some(map_name) = artifact_doc.source_map.as_deref() {
                if self.ctx.config.source_map {
                    let shift_lines = usize::from(shifted_maps.contains(map_name));
                    self.publish_chunk_source_map(src_dir, map_name, name, shift_lines)?;
                }
            }
            if let Some(dts_name) = artifact_doc.declarations.as_deref() {
                if self.ctx.config.dts {
                    self.copy_extra_artifact(src_dir, dts_name)?;
                }
            }
        }

        let chunks = extract_published_chunks(
            &doc,
            raw_name,
            self.out_dir(),
            &rewritten_chunks,
            self.ctx.config.source_map,
            self.ctx.config.dts,
        )?;
        Ok(PublishedManifest {
            manifest_path: out_manifest_path,
            manifest: doc,
            chunks,
            external_imports,
        })
    }

    fn publish_chunk_js_artifact(
        &mut self,
        src_dir: &Path,
        rel_name: &str,
        chunk_name: Option<&str>,
        artifact_doc: &Artifact,
    ) -> Result<Option<(bool, u64, Sha256Hex)>> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(None);
        }
        let src = src_dir.join(rel_name);
        if !src.is_file() {
            return Ok(None);
        }
        let dst = self.out_dir().join(rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let raw_bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;

        let mut prepended = false;
        let final_bytes = if self.ctx.config.use_client {
            if let Ok(mut text) = String::from_utf8(raw_bytes.clone()) {
                if chunk_should_emit_use_client(chunk_name, artifact_doc, &text)
                    && !text.starts_with("\"use client\"")
                    && !text.starts_with("'use client'")
                {
                    text = format!("\"use client\";\n{text}");
                    prepended = true;
                }
                text.into_bytes()
            } else {
                raw_bytes
            }
        } else {
            raw_bytes
        };

        if prepended || !same_existing_file(&src, &dst) {
            fs::write(&dst, &final_bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
        }
        let bytes_len = final_bytes.len() as u64;
        let sha = mires_config::sha256_bytes(&final_bytes);
        self.record_emitted(dst, rel_name.to_owned(), bytes_len);
        Ok(Some((prepended, bytes_len, sha)))
    }

    fn publish_chunk_source_map(
        &mut self,
        src_dir: &Path,
        map_rel_name: &str,
        chunk_js_name: &str,
        shift_lines: usize,
    ) -> Result<()> {
        if !self.copied.insert(map_rel_name.to_owned()) {
            return Ok(());
        }
        let src = src_dir.join(map_rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = self.out_dir().join(map_rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let map_text = fs::read_to_string(&src).map_err(|err| {
            io_err(
                format!("failed to read source map `{}`", src.display()),
                err,
            )
        })?;
        let mut rewritten = rewrite_source_map_for_publish(
            &map_text,
            chunk_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
        )?;
        if shift_lines > 0 {
            rewritten = shift_source_map_lines(&rewritten, shift_lines)?;
        }
        fs::write(&dst, rewritten.as_bytes()).map_err(|err| {
            io_err(
                format!("failed to write source map `{}`", dst.display()),
                err,
            )
        })?;
        self.record_emitted(dst, map_rel_name.to_owned(), rewritten.len() as u64);
        Ok(())
    }

    fn copy_extra_artifact(&mut self, src_dir: &Path, rel_name: &str) -> Result<()> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(());
        }
        let src = src_dir.join(rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = self.out_dir().join(rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
        if !same_existing_file(&src, &dst) {
            fs::write(&dst, &bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
        }
        self.record_emitted(dst, rel_name.to_owned(), bytes.len() as u64);
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn publish_artifacts(
    ctx: &PackageContext,
    toolchain: &ToolchainInfo,
    artifact_path: &Path,
    recorded_raw: Option<&Path>,
) -> Result<PublishedArtifacts> {
    ArtifactPublisher::publish_raw(ctx, toolchain, artifact_path, recorded_raw)
}

fn publish_external_runtime_shim(
    mires_link: &Path,
    format: OutputFormat,
    minify: bool,
    manifest_path: &Path,
    out_dir: &Path,
    shim_rel: &str,
) -> Result<PathBuf> {
    let manifest_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged_shim_path = manifest_dir.join(shim_rel);
    emit_external_runtime(mires_link, format, minify, manifest_path, &staged_shim_path)?;

    let out_shim_path = out_dir.join(shim_rel);
    if let Some(parent) = out_shim_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
    }
    if !same_existing_file(&staged_shim_path, &out_shim_path) {
        fs::copy(&staged_shim_path, &out_shim_path).map_err(|err| {
            io_err(
                format!(
                    "failed to copy emitted runtime `{}` to `{}`",
                    staged_shim_path.display(),
                    out_shim_path.display()
                ),
                err,
            )
        })?;
    }
    Ok(out_shim_path)
}

pub(super) fn same_existing_file(a: &Path, b: &Path) -> bool {
    b.exists() && fs::canonicalize(a).ok() == fs::canonicalize(b).ok()
}

pub(crate) fn emit_external_runtime(
    mires_link: &Path,
    format: OutputFormat,
    minify: bool,
    manifest_path: &Path,
    out_shim_path: &Path,
) -> Result<()> {
    let _ = format;
    let mut cmd = Command::new(mires_link);
    cmd.arg("--emit-runtime").arg("--module");
    if minify {
        cmd.arg("--minify");
    }
    cmd.arg("--manifest")
        .arg(manifest_path)
        .arg(out_shim_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = cmd.output().map_err(|err| {
        io_err(
            format!(
                "failed to invoke `{}` for `--emit-runtime`",
                mires_link.display()
            ),
            err,
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "mires-link --emit-runtime",
            format!(
                "({}) {}",
                output.status,
                if stderr.is_empty() {
                    "no diagnostic output"
                } else {
                    &stderr
                }
            ),
        ));
    }
    Ok(())
}

/// Returns the relative output path when `shim_module` refers to a safe local `./` file to emit.
///
/// Bare external specifiers (e.g. `solid-js/web`, `@scope/runtime`) and invalid or escaping relative
/// paths (empty, backslashes, `.`/`..`, or non-normal components) return `None` so local shim
/// emission is cleanly skipped.
pub(super) fn external_shim_relative_path(config: &ResolvedBuildConfig) -> Option<String> {
    config
        .runtime
        .shim_module()
        .and_then(external_shim_relative_path_str)
}

pub(crate) fn external_shim_relative_path_str(shim_module: &str) -> Option<String> {
    SafeRelPath::parse_dot_slash(shim_module).map(SafeRelPath::into_string)
}
