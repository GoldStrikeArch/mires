//! Artifact publishing into `out_dir`: primary JS, sidecars, external runtime shim, chunks, and npm package.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::{Artifact, ArtifactKind, ArtifactManifest, EntryKind, SafeRelPath, Sha256Hex};

use crate::cli::OutputFormat;
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{PackageContext, ResolvedBuildConfig, ResolvedNpmConfig};
use crate::npm::{self, NpmChunkExport, NpmPackageInput};
use crate::sysroot::ToolchainInfo;
use crate::util::append_ext;

use super::local_assets::{
    has_any_js_export, join_posix_segments, publish_local_assets, scan_esm_module, LocalAssetsPlan,
};
use super::manifest::{
    chunk_should_emit_use_client, extract_external_imports, extract_published_chunks,
    find_artifact_manifest, find_parts_dir, find_sidecar, locate_raw_artifact,
    manifest_has_mixed_rsc_split, manifest_has_separate_client_entry_chunks,
    primary_should_emit_use_client_from_specifiers, publish_parts_dir,
    specifiers_reference_parts_dir, PublishedManifest,
};
use super::plan::{CompiledBuild, PublishedBuild};
use super::source_map::{
    rewrite_dev_parts_dir_imports, rewrite_source_map_for_publish_shifted,
    rewrite_source_mapping_url,
};
use super::verify::verify_npm_package_static_with_bundled;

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
    has_any_export: Option<bool>,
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
        let CompiledBuild {
            plan,
            toolchain,
            artifact_path,
            recorded_raw,
            publish_lock,
        } = compiled;
        let artifacts = ArtifactPublisher::publish_raw(
            &plan.ctx,
            &toolchain,
            &artifact_path,
            recorded_raw.as_deref(),
        )?;
        drop(publish_lock);
        Ok(PublishedBuild { plan, artifacts })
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
        let mut published_manifest = match manifest_src.as_deref() {
            Some(src_manifest) => Some(self.publish_manifest_and_chunks(
                src_manifest,
                &primary.raw_artifact,
                stem,
                runtime_rel_name.as_deref(),
            )?),
            None => None,
        };

        let mut local_assets = Vec::new();
        let mut css_files = Vec::new();
        let mut bundled_alias_pkgs: BTreeSet<String> = BTreeSet::new();
        if let Some(ref mut published) = published_manifest {
            let known_emitted: BTreeSet<String> = self
                .emitted
                .iter()
                .map(|file| file.relative_name.clone())
                .collect();
            let outcome = publish_local_assets(&LocalAssetsPlan {
                out_dir: self.out_dir(),
                manifest_dir: &self.ctx.package.manifest_dir,
                js_dir: self.ctx.js_dir.as_deref(),
                workspace_root: &self.ctx.workspace_root,
                npm_config: self.ctx.config.npm.as_ref(),
                doc: &published.manifest,
                primary_raw_name: primary.raw_artifact.file_name().and_then(|n| n.to_str()),
                primary_out_name: &primary.out_js_name,
                rewrite_parts_from: primary.rewrite_parts_from.as_deref(),
                out_parts_name: &primary.out_parts_name,
                known_emitted: &known_emitted,
            })?;

            for (dst, rel, bytes) in outcome.copied_outputs {
                primary.extra_files.push(dst.clone());
                self.record_emitted(dst, rel, bytes);
            }
            for (rel_name, (bytes, sha)) in outcome.rewritten_artifacts {
                if let Some(emitted) = self
                    .emitted
                    .iter_mut()
                    .find(|file| file.relative_name == rel_name)
                {
                    emitted.bytes = bytes;
                }
                for chunk in &mut published.chunks {
                    let chunk_rel = chunk
                        .path
                        .strip_prefix(self.out_dir())
                        .ok()
                        .and_then(|p| p.to_str())
                        .map(|s| s.replace('\\', "/"));
                    if chunk_rel.as_deref() == Some(rel_name.as_str()) {
                        chunk.bytes = bytes;
                        chunk.sha256 = sha.clone();
                    }
                }
            }
            for spec in &outcome.rewritten_specifiers {
                if let Some(pkg) = npm::npm_package_from_specifier(spec) {
                    bundled_alias_pkgs.insert(pkg);
                }
            }
            if !outcome.rewritten_specifiers.is_empty()
                || !outcome.extra_external_imports.is_empty()
            {
                let mut merged: BTreeSet<String> = published
                    .external_imports
                    .iter()
                    .filter(|spec| !outcome.rewritten_specifiers.contains(*spec))
                    .cloned()
                    .collect();
                merged.extend(
                    outcome
                        .extra_external_imports
                        .into_iter()
                        .filter(|spec| !outcome.rewritten_specifiers.contains(spec)),
                );
                published.external_imports = merged.into_iter().collect();
            }
            local_assets = outcome.source_dep_files;
            css_files = outcome.css_files;
        }
        primary.extra_files.sort();
        primary.extra_files.dedup();

        if detect_zero_exports_with_hint(
            &primary.out_js_path,
            primary.has_any_export,
            published_manifest.as_ref(),
        ) {
            eprintln!(
                "{}",
                format_zero_export_warning(&self.ctx.package.name, &primary.out_js_name)
            );
        }

        let package_json = if let Some(npm_config) = &self.ctx.config.npm {
            let pkg_target = self.out_dir().join("package.json");
            let prior_package_json = fs::read(&pkg_target).ok();
            let out_is_manifest_dir = fs::canonicalize(self.out_dir()).ok()
                == fs::canonicalize(&self.ctx.package.manifest_dir).ok();
            let pkg_path = self.publish_npm_package_json(
                npm_config,
                &primary.out_js_name,
                emitted_dts_name.as_deref(),
                published_manifest.as_ref(),
                &css_files,
            )?;
            if out_is_manifest_dir {
                if let Some(ref prior) = prior_package_json {
                    if fs::read(&pkg_path).ok().as_deref() != Some(prior.as_slice()) {
                        eprintln!(
                            "warning: `--npm` with `--out-dir {}` overwrote an existing `package.json`; use a dedicated `--out-dir` (e.g. `dist`) to keep your project manifest intact",
                            self.out_dir().display()
                        );
                    }
                }
            }
            let user_declared_deps: BTreeSet<String> = npm_config
                .dependencies
                .keys()
                .chain(npm_config.peer_dependencies.keys())
                .cloned()
                .collect();
            if let Err(err) = verify_npm_package_static_with_bundled(
                self.out_dir(),
                npm_config.infer_peer_dependencies,
                &bundled_alias_pkgs,
                &user_declared_deps,
            ) {
                if let Some(prior) = prior_package_json {
                    if let Err(restore_err) = fs::write(&pkg_path, prior) {
                        eprintln!(
                            "warning: failed to restore prior `{}`: {restore_err}",
                            pkg_path.display()
                        );
                    }
                } else if pkg_path.is_file() {
                    if let Err(rm_err) = fs::remove_file(&pkg_path) {
                        eprintln!(
                            "warning: failed to remove invalid `{}`: {rm_err}",
                            pkg_path.display()
                        );
                    }
                }
                return Err(err);
            }
            let effective_pkg_name = npm_config.name.as_deref().unwrap_or(&self.ctx.package.name);
            let external_imports = published_manifest
                .as_ref()
                .map_or(&[][..], |m| m.external_imports.as_slice());
            let version_dirs = self.local_package_dirs();
            if let Some(hint) =
                format_tailwind_v4_hint(effective_pkg_name, external_imports, &version_dirs)
            {
                eprintln!("{hint}");
            }
            Some(pkg_path)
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
        let mut has_any_export: Option<bool> = None;
        let mut active_parts_dir: Option<PathBuf> = None;
        let mut applied_rewrite_parts_from: Option<String> = None;
        let final_js_bytes = if self.ctx.config.source_map
            || self.ctx.config.use_client.is_enabled()
            || src_parts_dir.is_some()
        {
            let mut js_text = String::from_utf8(js_bytes).map_err(|err| {
                MiresError::Build(format!(
                    "emitted JavaScript `{}` is not valid UTF-8: {err}",
                    artifact_path.display()
                ))
            })?;
            let primary_scan = if src_parts_dir.is_some() || self.ctx.config.use_client.is_enabled()
            {
                let scan = scan_esm_module(&js_text);
                has_any_export = Some(scan.has_any_export);
                Some(scan)
            } else {
                None
            };
            if let Some(src_parts) = src_parts_dir {
                let src_parts_name = src_parts.file_name().and_then(|n| n.to_str());
                let specs = primary_scan
                    .as_ref()
                    .map_or(&[][..], |scan| scan.specifiers.as_slice());
                let refs_src_parts = src_parts_name
                    .is_some_and(|name| specifiers_reference_parts_dir(specs, name))
                    || specifiers_reference_parts_dir(specs, &out_parts_name);
                if refs_src_parts {
                    if let Some(from_dir) = rewrite_parts_from.as_deref() {
                        js_text =
                            rewrite_dev_parts_dir_imports(&js_text, from_dir, &out_parts_name);
                        applied_rewrite_parts_from = Some(from_dir.to_owned());
                    }
                    active_parts_dir = Some(src_parts);
                }
            }
            if self.ctx.config.use_client.is_enabled() {
                let raw_manifest_doc = find_artifact_manifest(&raw_artifact, artifact_path)
                    .and_then(|path| fs::read(&path).ok())
                    .and_then(|bytes| serde_json::from_slice::<ArtifactManifest>(&bytes).ok());
                let primary_raw_name = raw_artifact.file_name().and_then(|n| n.to_str());
                let has_mixed_rsc_split = raw_manifest_doc
                    .as_ref()
                    .is_some_and(|doc| manifest_has_mixed_rsc_split(doc, primary_raw_name));
                let has_separate_client_chunks = raw_manifest_doc.as_ref().is_some_and(|doc| {
                    raw_artifact.parent().is_some_and(|dir| {
                        manifest_has_separate_client_entry_chunks(doc, dir, primary_raw_name)
                    })
                });
                let specs = primary_scan
                    .as_ref()
                    .map_or(&[][..], |scan| scan.specifiers.as_slice());
                if primary_should_emit_use_client_from_specifiers(
                    self.ctx.config.use_client,
                    &js_text,
                    specs,
                    applied_rewrite_parts_from
                        .as_deref()
                        .map(|from| (from, out_parts_name.as_str())),
                    active_parts_dir.as_deref(),
                    &out_parts_name,
                    has_mixed_rsc_split,
                    has_separate_client_chunks,
                ) {
                    js_text = format!("\"use client\";\n{js_text}");
                    prepended_use_client = true;
                }
            }
            if self.ctx.config.source_map {
                js_text = rewrite_source_mapping_url(&js_text, &out_map_name);
            }
            js_text.into_bytes()
        } else {
            js_bytes
        };

        write_if_changed(&out_js_path, &final_js_bytes)?;

        self.record_emitted(
            out_js_path.clone(),
            out_js_name.clone(),
            final_js_bytes.len() as u64,
        );

        let mut extra_files = Vec::new();
        if let Some(src_parts) = active_parts_dir {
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
            rewrite_parts_from: applied_rewrite_parts_from,
            raw_artifact,
            prepended_use_client,
            has_any_export,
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
        let rewritten = rewrite_source_map_for_publish_shifted(
            &map_text,
            &primary.out_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
            usize::from(primary.prepended_use_client),
        )?;
        let out_map_path = self.out_dir().join(&primary.out_map_name);
        write_if_changed(&out_map_path, rewritten.as_bytes())?;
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
        write_if_changed(&out_dts_path, &bytes)?;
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

    fn local_package_dirs(&self) -> Vec<&Path> {
        let mut dirs: Vec<&Path> = Vec::with_capacity(3);
        if let Some(js_dir) = self.ctx.js_dir.as_deref() {
            dirs.push(js_dir);
        }
        dirs.push(&self.ctx.package.manifest_dir);
        dirs.push(&self.ctx.workspace_root);
        dirs
    }

    fn publish_npm_package_json(
        &mut self,
        npm_config: &ResolvedNpmConfig,
        out_js_name: &str,
        emitted_dts_name: Option<&str>,
        manifest: Option<&PublishedManifest>,
        css_files: &[String],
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
        let version_dirs = self.local_package_dirs();
        let local_versions = npm::read_local_package_versions(&version_dirs);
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
                css_files,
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
            write_if_changed(&out_manifest_path, &raw_bytes)?;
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

        let entry_by_program: BTreeMap<&str, (&str, EntryKind)> = doc
            .entries
            .iter()
            .map(|(entry_name, entry)| (entry.program.as_str(), (entry_name.as_str(), entry.kind)))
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
                let entry_info = entry_by_program.get(name.as_str()).copied();
                let chunk_name = entry_info.map(|(entry_name, _)| entry_name);
                let entry_kind = entry_info.map(|(_, kind)| kind);
                if let Some((prepended, bytes_len, sha)) = self.publish_chunk_js_artifact(
                    src_dir,
                    name,
                    chunk_name,
                    entry_kind,
                    artifact_doc,
                )? {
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
        entry_kind: Option<EntryKind>,
        artifact_doc: &Artifact,
    ) -> Result<Option<(bool, u64, Sha256Hex)>> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(None);
        }
        let src = join_posix_segments(src_dir, rel_name);
        if !src.is_file() {
            return Ok(None);
        }
        let dst = join_posix_segments(self.out_dir(), rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let raw_bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;

        let mut prepended = false;
        let final_bytes = if self.ctx.config.use_client.is_enabled() {
            if let Ok(mut text) = String::from_utf8(raw_bytes.clone()) {
                if chunk_should_emit_use_client(chunk_name, entry_kind, artifact_doc, &text) {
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
            write_if_changed(&dst, &final_bytes)?;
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
        let src = join_posix_segments(src_dir, map_rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = join_posix_segments(self.out_dir(), map_rel_name);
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
        let rewritten = rewrite_source_map_for_publish_shifted(
            &map_text,
            chunk_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
            shift_lines,
        )?;
        write_if_changed(&dst, rewritten.as_bytes())?;
        self.record_emitted(dst, map_rel_name.to_owned(), rewritten.len() as u64);
        Ok(())
    }

    fn copy_extra_artifact(&mut self, src_dir: &Path, rel_name: &str) -> Result<()> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(());
        }
        let src = join_posix_segments(src_dir, rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = join_posix_segments(self.out_dir(), rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
        if !same_existing_file(&src, &dst) {
            write_if_changed(&dst, &bytes)?;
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
    let staged_shim_path = join_posix_segments(manifest_dir, shim_rel);
    emit_external_runtime(mires_link, format, minify, manifest_path, &staged_shim_path)?;

    let out_shim_path = join_posix_segments(out_dir, shim_rel);
    if let Some(parent) = out_shim_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
    }
    if !same_existing_file(&staged_shim_path, &out_shim_path) {
        let shim_bytes = fs::read(&staged_shim_path).map_err(|err| {
            io_err(
                format!(
                    "failed to read emitted runtime `{}`",
                    staged_shim_path.display()
                ),
                err,
            )
        })?;
        write_if_changed(&out_shim_path, &shim_bytes)?;
    }
    Ok(out_shim_path)
}

/// Write `bytes` to `path` only when `path` is missing or its current contents differ.
/// Preserving the mtime of byte-identical `.mjs`, `.d.mts`, `.mjs.map`, and `.artifacts.json`
/// files prevents redundant downstream bundler/Vite HMR invalidations.
fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() && meta.len() == bytes.len() as u64 {
            if let Ok(existing) = fs::read(path) {
                if existing == bytes {
                    return Ok(());
                }
            }
        }
    }
    fs::write(path, bytes)
        .map_err(|err| io_err(format!("failed to write `{}`", path.display()), err))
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

/// Returns `true` when the published build exposes 0 JavaScript exports across its primary entry
/// and non-shared code-split chunks (for example, an unannotated binary-only `src/main.rs` crate).
#[cfg(test)]
pub(super) fn detect_zero_exports(
    primary_js_path: &Path,
    manifest: Option<&PublishedManifest>,
) -> bool {
    detect_zero_exports_with_hint(primary_js_path, None, manifest)
}

fn detect_zero_exports_with_hint(
    primary_js_path: &Path,
    primary_has_any_export: Option<bool>,
    manifest: Option<&PublishedManifest>,
) -> bool {
    if let Some(published) = manifest {
        let has_entry_root = published
            .manifest
            .entries
            .values()
            .any(|entry| !entry.kind.is_shared() && !entry.roots.is_empty());
        if has_entry_root {
            return false;
        }
        let shared_programs: BTreeSet<&str> = published
            .manifest
            .entries
            .values()
            .filter(|entry| entry.kind.is_shared())
            .map(|entry| entry.program.as_str())
            .collect();
        let has_artifact_export = published.manifest.artifacts.iter().any(|(name, art)| {
            art.kind == ArtifactKind::Program
                && !shared_programs.contains(name.as_str())
                && !art.exports.is_empty()
        });
        if has_artifact_export {
            return false;
        }
    }

    match primary_has_any_export {
        Some(true) => return false,
        Some(false) => {}
        None => {
            if let Ok(primary_text) = fs::read_to_string(primary_js_path) {
                if has_any_js_export(&primary_text) {
                    return false;
                }
            }
        }
    }
    if let Some(published) = manifest {
        for chunk in &published.chunks {
            if !chunk.kind.is_shared() {
                if let Ok(chunk_text) = fs::read_to_string(&chunk.path) {
                    if has_any_js_export(&chunk_text) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Format an actionable stderr warning when a Mires build produces an ESM module with 0 exports.
pub(super) fn format_zero_export_warning(package_name: &str, out_js_name: &str) -> String {
    format!(
        "warning: `{package_name}` (`{out_js_name}`) emitted an ESM module with 0 exports.\n\
         help: annotate Rust functions with `#[js_export]` or React components with `#[component(export)]` to expose them to JavaScript."
    )
}

/// Format a concise Tailwind CSS v4 `@source` hint when an `--npm` package imports React and
/// `tailwindcss` / `@tailwindcss/vite` is present in the local project's `package.json`.
pub(super) fn format_tailwind_v4_hint(
    npm_pkg_name: &str,
    external_imports: &[String],
    package_dirs: &[&Path],
) -> Option<String> {
    let imports_react = external_imports
        .iter()
        .any(|spec| spec == "react" || spec.starts_with("react/"));
    if !imports_react || !npm::has_tailwind_dependency(package_dirs) {
        return None;
    }
    Some(format!(
        "note: `{npm_pkg_name}` imports React and this project uses Tailwind CSS; downstream consumers using Tailwind CSS v4 should add `@source \"../node_modules/{npm_pkg_name}\";` to their CSS entry."
    ))
}
