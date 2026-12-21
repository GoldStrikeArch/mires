//! Standalone `.rs` file builder ([`SingleFile`]) and artifacts ([`SingleFileArtifacts`]).

use std::{
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
};

use mires_config::{CompileJsonOutput, Edition, SafeRelPath};

use crate::{BuildError, ModuleFormat, PanicFmt, PanicMode, Profile, Result, RuntimeMode};

use super::crate_spec::ArtifactManifestFile;
use super::publish::{
    load_artifact_manifest, parse_ipc_json, validate_relative_module_path, write_rust_module_rel,
    RustModuleSource,
};
use super::toolchain::{
    collect_included_asset_paths, collect_sibling_mod_rs_files, locate_cargo_mires, SkipEnv,
};
use super::{BuildOutcome, CargoMiresRun, CommonBuildSpec, InvocationContext};

/// Artifacts emitted by [`SingleFile::build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleFileArtifacts {
    /// Compiled JavaScript module.
    pub program: PathBuf,
    /// Source map emitted beside `program`, when `source_map` is enabled.
    pub source_map: Option<PathBuf>,
    /// TypeScript declarations emitted beside `program`, when `dts` is enabled.
    pub dts: Option<PathBuf>,
    /// External runtime shim emitted beside `program`, when `runtime` is [`RuntimeMode::External`]
    /// with a local `./` shim specifier.
    pub runtime: Option<PathBuf>,
    /// Directory containing all emitted artifacts.
    pub out_dir: PathBuf,
    /// Path to the linker `.artifacts.json` deployment manifest, if present.
    pub manifest_path: Option<PathBuf>,
    /// Raw JSON contents of the linker `.artifacts.json` deployment manifest, if present.
    pub manifest_json: Option<String>,
    /// Path to the generated Rust assets module when [`SingleFile::emit_rust_module`] was configured.
    pub rust_module: Option<PathBuf>,
    /// `true` when `cargo-mires` was skipped (`MIRES_SKIP_BUILD`, `skip_on_clippy`,
    /// `skip_on_rust_analyzer`) or absent under [`.optional(true)`](SingleFile::optional) /
    /// [`.if_toolchain_available()`](SingleFile::if_toolchain_available).
    pub is_stub: bool,
}

impl SingleFileArtifacts {
    /// Return the paired on-disk manifest path and JSON contents when a linker manifest was
    /// emitted.
    #[must_use]
    pub fn manifest(&self) -> Option<ArtifactManifestFile> {
        ArtifactManifestFile::from_parts(self.manifest_path.as_ref(), self.manifest_json.as_ref())
    }

    pub(super) fn as_rust_module_source(&self) -> RustModuleSource<'_> {
        RustModuleSource {
            out_dir: &self.out_dir,
            program: &self.program,
            source_map: self.source_map.as_deref(),
            runtime: self.runtime.as_deref(),
            chunks: &[],
            extra_files: &[],
            external_imports: &[],
            manifest_path: self.manifest_path.as_deref(),
            manifest_json: self.manifest_json.as_deref(),
        }
    }
}

/// Compile a standalone Rust file from the host's `build.rs`. Cargo tracks
/// changes to the input file and toolchain automatically.
///
/// ```rust,no_run
/// let artifacts = mires_build::SingleFile::new("client/hello.rs")
///     .release()
///     .build()
///     .unwrap();
/// println!("built {}", artifacts.program.display());
/// ```
#[derive(Debug, Clone)]
pub struct SingleFile {
    input: PathBuf,
    output_name: Option<String>,
    pub(super) common: CommonBuildSpec,
    edition: Option<String>,
    externs: Vec<(String, PathBuf)>,
    search_dirs: Vec<PathBuf>,
    rust_module: Option<String>,
}

impl SingleFile {
    /// Create a builder targeting a standalone `.rs` source file.
    #[must_use]
    pub fn new(input: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            output_name: None,
            common: CommonBuildSpec::default(),
            edition: None,
            externs: Vec::new(),
            search_dirs: Vec::new(),
            rust_module: None,
        }
    }

    /// Override the emitted filename inside `out_dir` (e.g. `"app.mjs"` or `"widget.js"`).
    ///
    /// Defaults to `<input_stem>.mjs`.
    #[must_use]
    pub fn output_name(mut self, name: impl Into<String>) -> Self {
        self.output_name = Some(name.into());
        self
    }

    delegate_common_setters!();

    /// Select how the runtime shim is delivered (`--runtime`). Defaults to [`RuntimeMode::Inline`].
    #[must_use]
    pub fn runtime(mut self, runtime: RuntimeMode) -> Self {
        self.common.runtime = Some(runtime);
        self
    }

    /// Control TypeScript declaration emission (`--dts` / `--no-dts`).
    ///
    /// Defaults to `true`.
    #[must_use]
    pub fn dts(mut self, on: bool) -> Self {
        self.common.dts = Some(on);
        self
    }

    /// Select the Rust edition (`--edition`, e.g. `"2021"` or `"2024"`). Defaults to `"2021"`.
    #[must_use]
    pub fn edition(mut self, edition: impl Into<String>) -> Self {
        self.edition = Some(edition.into());
        self
    }

    /// Link an external compiled `.rlib` crate (`--extern <name>=<path>`). Calls accumulate in order.
    #[must_use]
    pub fn extern_crate(mut self, name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        self.externs.push((name.into(), path.into()));
        self
    }

    /// Add a dependency search directory (`--search <dir>`). Calls accumulate in order.
    #[must_use]
    pub fn search_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.search_dirs.push(dir.into());
        self
    }

    /// Emit a Rust module containing the published assets for inclusion via
    /// `include!(concat!(env!("OUT_DIR"), "/..."))`.
    #[must_use]
    pub fn emit_rust_module(mut self, file_name: impl Into<String>) -> Self {
        self.rust_module = Some(file_name.into());
        self
    }

    pub(super) fn validate(
        &self,
    ) -> Result<(Option<SafeRelPath>, Option<Edition>, Option<SafeRelPath>)> {
        self.common.validate_cfgs()?;
        self.common.validate_runtime_shim(self.resolved_runtime())?;

        let output_name = self
            .output_name
            .as_deref()
            .map(|raw| {
                SafeRelPath::parse(raw.trim()).map_err(|_| BuildError::InvalidOutputName {
                    path: raw.to_owned(),
                })
            })
            .transpose()?;

        let edition = self
            .edition
            .as_deref()
            .map(|raw| {
                Edition::parse(raw.trim()).ok_or_else(|| BuildError::InvalidEdition {
                    value: raw.to_owned(),
                })
            })
            .transpose()?;

        let rust_module = self
            .rust_module
            .as_deref()
            .map(validate_relative_module_path)
            .transpose()?;

        Ok((output_name, edition, rust_module))
    }

    /// Compile the standalone `.rs` file via `cargo-mires compile --message-format=json`,
    /// returning a typed [`BuildOutcome`] distinguishing a real compiled bundle
    /// ([`BuildOutcome::Built`]) from compilable stub artifacts ([`BuildOutcome::Stub`]).
    ///
    /// # Errors
    ///
    /// Returns `Err` if builder options are invalid (escaping output name, unsupported edition,
    /// invalid cfg, or conflicting `RuntimeMode::Inline` + `shim_module`), if `OUT_DIR` is unset
    /// (and [`out_dir`](Self::out_dir) was not called), if the input `.rs` file is missing, if
    /// `cargo-mires` cannot be located (unless [`optional`](Self::optional) is enabled), if
    /// `cargo-mires compile` fails, or if its JSON output cannot be parsed.
    pub fn build_outcome(self) -> Result<BuildOutcome<SingleFileArtifacts>> {
        let skip_env = SkipEnv::from_process();
        self.build_outcome_with_env_locator_and_sink(&skip_env, locate_cargo_mires, &mut |line| {
            println!("{line}")
        })
    }

    /// Compile the standalone `.rs` file via `cargo-mires compile --message-format=json`,
    /// emit Cargo rerun/check-cfg directives, and return the emitted artifacts.
    ///
    /// Prefer [`build_outcome`](Self::build_outcome) when distinguishing real builds from stubs
    /// explicitly via [`BuildOutcome`].
    ///
    /// # Errors
    ///
    /// Returns `Err` if builder options are invalid (escaping output name, unsupported edition,
    /// invalid cfg, or conflicting `RuntimeMode::Inline` + `shim_module`), if `OUT_DIR` is unset
    /// (and [`out_dir`](Self::out_dir) was not called), if the input `.rs` file is missing, if
    /// `cargo-mires` cannot be located, if `cargo-mires compile` fails, or if its JSON output
    /// cannot be parsed.
    pub fn build(self) -> Result<SingleFileArtifacts> {
        self.build_outcome().map(BuildOutcome::into_artifacts)
    }

    /// Compile the standalone `.rs` file when `cargo-mires` is available (and not skipped),
    /// returning `Ok(None)` with a `cargo:warning` and a stub file when the toolchain is absent
    /// or skipped via `MIRES_SKIP_BUILD`.
    pub fn build_if_available(self) -> Result<Option<SingleFileArtifacts>> {
        self.optional(true)
            .build_outcome()
            .map(BuildOutcome::into_built)
    }

    #[cfg(test)]
    pub(super) fn build_with_env_and_locator<F>(
        self,
        skip_env: &SkipEnv,
        locate: F,
    ) -> Result<SingleFileArtifacts>
    where
        F: FnOnce(Option<&Path>) -> Result<PathBuf>,
    {
        self.build_with_env_locator_and_sink(skip_env, locate, &mut |line| println!("{line}"))
    }

    #[cfg(test)]
    pub(super) fn build_with_env_locator_and_sink<F, E>(
        self,
        skip_env: &SkipEnv,
        locate: F,
        emit: &mut E,
    ) -> Result<SingleFileArtifacts>
    where
        F: FnOnce(Option<&Path>) -> Result<PathBuf>,
        E: FnMut(String),
    {
        self.build_outcome_with_env_locator_and_sink(skip_env, locate, emit)
            .map(BuildOutcome::into_artifacts)
    }

    pub(super) fn build_outcome_with_env_locator_and_sink<F, E>(
        self,
        skip_env: &SkipEnv,
        locate: F,
        emit: &mut E,
    ) -> Result<BuildOutcome<SingleFileArtifacts>>
    where
        F: FnOnce(Option<&Path>) -> Result<PathBuf>,
        E: FnMut(String),
    {
        let (validated_output_name, validated_edition, rust_module) = self.validate()?;
        let out_dir = self.common.resolve_out_dir()?;
        let profile = self.common.resolve_profile();
        let embed_source_map = self.common.resolved_embed_source_map(profile);
        let toolchain_root = self.common.resolve_toolchain_root();

        for directive in self.common.check_cfg_directives() {
            emit(directive);
        }

        if self.common.should_skip_build(skip_env) {
            for directive in self.common.skip_env_rerun_directives() {
                emit(directive);
            }
            return self
                .write_stub_artifacts(
                    &out_dir,
                    validated_output_name.as_ref(),
                    rust_module.as_ref(),
                    embed_source_map,
                    "MIRES_SKIP_BUILD",
                )
                .map(BuildOutcome::Stub);
        }

        for directive in self.rerun_directives(toolchain_root.as_deref()) {
            emit(directive);
        }

        match fs::metadata(&self.input) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => {
                return Err(BuildError::Io {
                    path: self.input,
                    source: std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "expected a Rust source file",
                    ),
                });
            }
            Err(source) => {
                return Err(BuildError::Io {
                    path: self.input,
                    source,
                });
            }
        }

        let out_path =
            self.resolved_output_path_validated(&out_dir, validated_output_name.as_ref());
        let invocation = InvocationContext {
            toolchain_root: toolchain_root.as_deref(),
            target_label: &self.input,
            error_context: "cargo-mires compile failed for",
        };
        let stdout = match self.common.invoke_cargo_mires_or_stub(
            &invocation,
            locate,
            || {
                self.build_args_with_edition(
                    &out_path,
                    profile,
                    validated_edition,
                    toolchain_root.as_deref(),
                )
            },
            emit,
        )? {
            CargoMiresRun::Succeeded(out) => out,
            CargoMiresRun::Stubbed(reason) => {
                return self
                    .write_stub_artifacts(
                        &out_dir,
                        validated_output_name.as_ref(),
                        rust_module.as_ref(),
                        embed_source_map,
                        reason,
                    )
                    .map(BuildOutcome::Stub);
            }
        };
        let parsed = parse_ipc_json(&stdout, |parsed: &CompileJsonOutput| parsed.schema)?;
        let mut artifacts = build_single_file_artifacts_from_json(parsed)?;
        if let Some(rel) = &rust_module {
            let module_path =
                write_rust_module_rel(&artifacts.as_rust_module_source(), rel, embed_source_map)?;
            artifacts.rust_module = Some(module_path);
        }
        Ok(BuildOutcome::Built(artifacts))
    }

    fn write_stub_artifacts(
        &self,
        out_dir: &Path,
        output_name: Option<&SafeRelPath>,
        rust_module: Option<&SafeRelPath>,
        embed_source_map: bool,
        reason: &str,
    ) -> Result<SingleFileArtifacts> {
        let out_path = self.resolved_output_path_validated(out_dir, output_name);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|source| BuildError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let stub_js = format!("// @generated stub by mires-build ({reason})\n");
        fs::write(&out_path, stub_js.as_bytes()).map_err(|source| BuildError::Io {
            path: out_path.clone(),
            source,
        })?;
        let mut artifacts = SingleFileArtifacts {
            program: out_path,
            source_map: None,
            dts: None,
            runtime: None,
            out_dir: out_dir.to_path_buf(),
            manifest_path: None,
            manifest_json: None,
            rust_module: None,
            is_stub: true,
        };
        if let Some(rel) = rust_module {
            let module_path =
                write_rust_module_rel(&artifacts.as_rust_module_source(), rel, embed_source_map)?;
            artifacts.rust_module = Some(module_path);
        }
        Ok(artifacts)
    }

    pub(super) fn resolved_runtime(&self) -> RuntimeMode {
        self.common.runtime.unwrap_or_else(|| {
            if self.common.shim_module.is_some() {
                RuntimeMode::External
            } else {
                RuntimeMode::Inline
            }
        })
    }

    pub(super) fn resolved_dts(&self) -> bool {
        self.common
            .dts
            .unwrap_or(self.common.format == ModuleFormat::Esm)
    }

    #[cfg(test)]
    pub(super) fn resolved_output_path(&self, out_dir: &Path) -> PathBuf {
        let validated = self
            .output_name
            .as_deref()
            .and_then(|raw| SafeRelPath::parse(raw.trim()).ok());
        self.resolved_output_path_validated(out_dir, validated.as_ref())
    }

    pub(super) fn resolved_output_path_validated(
        &self,
        out_dir: &Path,
        output_name: Option<&SafeRelPath>,
    ) -> PathBuf {
        if let Some(name) = output_name {
            return name.join_onto(out_dir);
        }
        let stem = self
            .input
            .file_stem()
            .and_then(OsStr::to_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("app");
        let ext = self.common.format.extension();
        out_dir.join(format!("{stem}.{ext}"))
    }

    pub(super) fn rerun_directives(&self, toolchain_root: Option<&Path>) -> Vec<String> {
        let mut directives = self.common.skip_env_rerun_directives();
        CommonBuildSpec::push_env_rerun_directives(&mut directives);
        directives.push(format!("cargo:rerun-if-changed={}", self.input.display()));

        let mut rs_files = vec![self.input.clone()];
        let mod_files = collect_sibling_mod_rs_files(&self.input);
        for mod_file in &mod_files {
            directives.push(format!("cargo:rerun-if-changed={}", mod_file.display()));
        }
        rs_files.extend(mod_files);

        for asset in collect_included_asset_paths(&rs_files) {
            directives.push(format!("cargo:rerun-if-changed={}", asset.display()));
        }

        for (_, path) in &self.externs {
            directives.push(format!("cargo:rerun-if-changed={}", path.display()));
        }

        CommonBuildSpec::push_toolchain_binary_rerun_directives(toolchain_root, &mut directives);

        directives
    }

    #[cfg(test)]
    pub(super) fn build_args(
        &self,
        out_path: &Path,
        profile: Profile,
        toolchain_root: Option<&Path>,
    ) -> Vec<OsString> {
        let edition = self
            .edition
            .as_deref()
            .and_then(|raw| Edition::parse(raw.trim()));
        self.build_args_with_edition(out_path, profile, edition, toolchain_root)
    }

    pub(super) fn build_args_with_edition(
        &self,
        out_path: &Path,
        profile: Profile,
        edition: Option<Edition>,
        toolchain_root: Option<&Path>,
    ) -> Vec<OsString> {
        let mut args: Vec<OsString> = vec![
            OsString::from("compile"),
            self.input.as_os_str().to_os_string(),
            OsString::from("--out"),
            out_path.as_os_str().to_os_string(),
        ];

        self.common.push_core_emit_args(
            &mut args,
            profile,
            self.resolved_runtime(),
            self.resolved_dts(),
        );
        self.common.push_panic_args(&mut args);

        if let Some(edition) = edition {
            args.push(OsString::from("--edition"));
            args.push(OsString::from(edition.as_str()));
        }

        self.common.push_cfg_args(&mut args);

        for (name, path) in &self.externs {
            args.push(OsString::from("--extern"));
            args.push(OsString::from(format!("{name}={}", path.display())));
        }

        for dir in &self.search_dirs {
            args.push(OsString::from("--search"));
            args.push(dir.as_os_str().to_os_string());
        }

        CommonBuildSpec::push_mires_root_arg(&mut args, toolchain_root);
        self.common.push_extra_args(&mut args);

        args.push(OsString::from("--message-format"));
        args.push(OsString::from("json"));

        args
    }
}

pub(super) fn build_single_file_artifacts_from_json(
    parsed: CompileJsonOutput,
) -> Result<SingleFileArtifacts> {
    if !parsed.program.is_file() {
        return Err(BuildError::MissingOutput {
            path: parsed.program,
        });
    }

    let (manifest_path, manifest_json) = load_artifact_manifest(parsed.manifest_path, None)?;

    Ok(SingleFileArtifacts {
        program: parsed.program,
        source_map: parsed.source_map,
        dts: parsed.dts,
        runtime: parsed.runtime_file,
        out_dir: parsed.out_dir,
        manifest_path,
        manifest_json,
        rust_module: None,
        is_stub: false,
    })
}
