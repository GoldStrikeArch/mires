//! Full Cargo package builder ([`Crate`]) and artifact metadata ([`CrateArtifacts`]).

#[cfg(test)]
use std::process::Command;
use std::{
    collections::BTreeSet,
    env,
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
};

use mires_config::SafeRelPath;
use sha2::{Digest, Sha256};

use crate::{
    BuildError, DiscoverChunks, ModuleFormat, PanicFmt, PanicMode, Profile, Result, RuntimeMode,
};

use super::publish::{
    build_artifacts_from_json, collect_published_relative_paths, parse_cargo_mires_json,
    reconcile_published_outputs, validate_relative_module_path, write_rust_module_rel,
    RustModuleSource,
};
use super::toolchain::{
    collect_included_asset_paths, collect_rs_paths, derive_cargo_target_root, locate_cargo_mires,
    manifest_crate_name, resolve_manifest_and_dir, SkipEnv,
};
use super::{
    BuildOutcome, CargoMiresRun, CommonBuildSpec, InvocationContext, DEFAULT_TARGET_SUBDIR,
};

#[cfg(doc)]
use super::SKIP_BUILD_ENV;

/// Paired on-disk linker `.artifacts.json` manifest path and its raw JSON contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactManifestFile {
    /// Path to the `.artifacts.json` manifest on disk.
    pub path: PathBuf,
    /// Raw JSON contents of the manifest file.
    pub json: String,
}

impl ArtifactManifestFile {
    pub(super) fn from_parts(path: Option<&PathBuf>, json: Option<&String>) -> Option<Self> {
        Some(Self {
            path: path?.clone(),
            json: json?.clone(),
        })
    }
}

pub use mires_config::{ChunkSpec, JsonChunkInfo as CrateChunk};

/// Structured Cargo feature selection for [`Crate`].
///
/// Prevents contradictory `--all-features` + `--no-default-features` combinations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureSelection {
    /// Activate all available Cargo features (`--all-features`).
    All,
    /// Activate default Cargo features (when `default_features` is `true`) plus `features`.
    Selected {
        /// Whether Cargo's `default` feature remains enabled (`false` passes `--no-default-features`).
        default_features: bool,
        /// Additional features passed via `--features`.
        features: Vec<String>,
    },
}

impl Default for FeatureSelection {
    fn default() -> Self {
        Self::Selected {
            default_features: true,
            features: Vec::new(),
        }
    }
}

impl FeatureSelection {
    pub(super) fn push_args(&self, args: &mut Vec<OsString>) {
        match self {
            Self::All => {
                args.push(OsString::from("--all-features"));
            }
            Self::Selected {
                default_features,
                features,
            } => {
                if !default_features {
                    args.push(OsString::from("--no-default-features"));
                }
                for feature in features {
                    args.push(OsString::from("--features"));
                    args.push(OsString::from(feature));
                }
            }
        }
    }
}

/// Artifacts emitted by [`Crate::build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateArtifacts {
    /// Main JavaScript module.
    pub program: PathBuf,
    /// Source map emitted beside `program`, when `source_map` is enabled.
    pub source_map: Option<PathBuf>,
    /// TypeScript declarations emitted beside `program`, when `dts` is enabled.
    pub dts: Option<PathBuf>,
    /// External runtime shim emitted beside `program`, when `runtime` is [`RuntimeMode::External`]
    /// with a local `./` shim specifier.
    pub runtime: Option<PathBuf>,
    /// Generated `package.json`, when `npm` packaging is enabled.
    pub package_json: Option<PathBuf>,
    /// Directory containing all emitted artifacts.
    pub out_dir: PathBuf,
    /// Split chunk artifacts emitted alongside `program` (empty for unsplit builds).
    pub chunks: Vec<CrateChunk>,
    /// External JavaScript module specifiers imported by the compiled bundle
    /// (e.g., bare npm package specifiers or external runtime modules).
    pub external_imports: Vec<String>,
    /// Additional published asset paths inside `out_dir` (such as crate-local JS assets and
    /// `--dev-esm` `.parts/` module files).
    pub extra_files: Vec<PathBuf>,
    /// Path to the copied linker `.artifacts.json` deployment manifest, if present.
    pub manifest_path: Option<PathBuf>,
    /// Raw JSON contents of the linker `.artifacts.json` deployment manifest, if present.
    pub manifest_json: Option<String>,
    /// Path to the generated Rust assets module when [`Crate::emit_rust_module`] was configured.
    pub rust_module: Option<PathBuf>,
    /// `true` when `cargo-mires` was skipped (`MIRES_SKIP_BUILD`, `skip_on_clippy`,
    /// `skip_on_rust_analyzer`) or absent under [`.optional(true)`](Crate::optional) /
    /// [`.if_toolchain_available()`](Crate::if_toolchain_available) and stub artifacts were
    /// emitted instead of a compiled JS bundle.
    pub is_stub: bool,
}

impl CrateArtifacts {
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
            chunks: &self.chunks,
            extra_files: &self.extra_files,
            external_imports: &self.external_imports,
            manifest_path: self.manifest_path.as_deref(),
            manifest_json: self.manifest_json.as_deref(),
        }
    }
}

/// Cargo target selection for [`Crate`] (`--lib` or `--bin <name>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetSelection {
    /// Compile only the crate's library target (`--lib`).
    Lib,
    /// Compile only the named binary target (`--bin <name>`).
    Bin(String),
}

/// Compile a client package from the host's `build.rs`. The nested Cargo
/// invocation uses a separate target directory to avoid the host's build lock.
///
/// ```rust,no_run
/// let artifacts = mires_build::Crate::new("../client")
///     .release()
///     .emit_rust_module("client_assets.rs")
///     .build()
///     .unwrap();
/// println!("built {}", artifacts.program.display());
/// ```
#[derive(Debug, Clone)]
pub struct Crate {
    pub(super) manifest_path: PathBuf,
    pub(super) crate_dir: PathBuf,
    package: Option<String>,
    target_selection: Option<TargetSelection>,
    pub(super) common: CommonBuildSpec,
    npm: Option<bool>,
    dev_esm: Option<bool>,
    use_client: Option<bool>,
    target_dir: Option<PathBuf>,
    features: FeatureSelection,
    chunks: Vec<ChunkSpec>,
    shared_chunk: Option<String>,
    discover_chunks: Option<DiscoverChunks>,
    reexports: Vec<String>,
    rust_module: Option<String>,
}

impl Crate {
    /// Create a builder targeting a Cargo crate directory or direct `Cargo.toml` path.
    ///
    /// If `path` ends with `Cargo.toml` (or points to an existing file), it is used
    /// directly as the manifest path; otherwise `<path>/Cargo.toml` is resolved.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let input = path.into();
        let (manifest_path, crate_dir) = resolve_manifest_and_dir(&input);
        Self {
            manifest_path,
            crate_dir,
            package: None,
            target_selection: None,
            common: CommonBuildSpec::default(),
            npm: None,
            dev_esm: None,
            use_client: None,
            target_dir: None,
            features: FeatureSelection::default(),
            chunks: Vec::new(),
            shared_chunk: None,
            discover_chunks: None,
            reexports: Vec::new(),
            rust_module: None,
        }
    }

    /// Create a builder targeting the current Cargo package (`CARGO_MANIFEST_DIR`, falling back
    /// to `.`).
    ///
    /// Pair with [`super::is_target_build`] at the top of `build.rs` to avoid infinite recursion when
    /// compiling the current package to JavaScript.
    #[must_use]
    pub fn current() -> Self {
        let dir = env::var_os("CARGO_MANIFEST_DIR")
            .filter(|v| !v.is_empty())
            .map_or_else(|| PathBuf::from("."), PathBuf::from);
        Self::new(dir)
    }

    /// Select a specific Cargo package name within a workspace (`--package`).
    #[must_use]
    pub fn package(mut self, name: impl Into<String>) -> Self {
        self.package = Some(name.into());
        self
    }

    /// Build only the crate's library target (`--lib`), useful when a crate has both `lib.rs` and `main.rs`.
    #[must_use]
    pub fn lib(mut self) -> Self {
        self.target_selection = Some(TargetSelection::Lib);
        self
    }

    /// Build only the named binary target (`--bin <name>`).
    #[must_use]
    pub fn bin(mut self, name: impl Into<String>) -> Self {
        self.target_selection = Some(TargetSelection::Bin(name.into()));
        self
    }

    /// Re-export `#[js_export]` items from a dependency crate (`--reexport <crate>`). Repeatable.
    #[must_use]
    pub fn reexport(mut self, crate_name: impl Into<String>) -> Self {
        self.reexports.push(crate_name.into());
        self
    }

    /// Control incremental per-partition ES modules in dev builds (`--dev-esm` / `--no-dev-esm`).
    #[must_use]
    pub fn dev_esm(mut self, on: bool) -> Self {
        self.dev_esm = Some(on);
        self
    }

    /// Prepend a `"use client";` directive to emitted client JS modules (`--use-client` / `--no-use-client`).
    #[must_use]
    pub fn use_client(mut self, on: bool) -> Self {
        self.use_client = Some(on);
        self
    }

    delegate_common_setters!();

    /// Select how the runtime shim is delivered (`--runtime`). Defaults to [`RuntimeMode::Inline`]
    /// (or [`RuntimeMode::External`] when chunks or [`shim_module`](Self::shim_module) are
    /// configured).
    #[must_use]
    pub fn runtime(mut self, runtime: RuntimeMode) -> Self {
        self.common.runtime = Some(runtime);
        self
    }

    /// Control TypeScript declaration emission (`--dts` / `--no-dts`).
    #[must_use]
    pub fn dts(mut self, on: bool) -> Self {
        self.common.dts = Some(on);
        self
    }

    /// Control npm `package.json` generation (`--npm` / `--no-npm`).
    #[must_use]
    pub fn npm(mut self, on: bool) -> Self {
        self.npm = Some(on);
        self
    }

    /// Override Cargo's `--target-dir` for the nested `cargo-mires` build.
    ///
    /// Defaults to `<target_root>/mires-target` derived from Cargo's `OUT_DIR`
    /// (so invoking `cargo-mires` inside a host `build.rs` keeps its own isolated
    /// `.cargo-lock` without thrashing across changing `OUT_DIR` hashes), falling
    /// back to `<out_dir>/mires-target` for non-Cargo output directories.
    #[must_use]
    pub fn target_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.target_dir = Some(dir.into());
        self
    }

    /// Configure Cargo feature selection explicitly via [`FeatureSelection`].
    #[must_use]
    pub fn feature_selection(mut self, selection: FeatureSelection) -> Self {
        self.features = selection;
        self
    }

    /// Activate a Cargo feature (`--features`). Calls accumulate in order.
    #[must_use]
    pub fn feature(mut self, feature: impl Into<String>) -> Self {
        let feature = feature.into();
        match &mut self.features {
            FeatureSelection::Selected { features, .. } => features.push(feature),
            FeatureSelection::All => {}
        }
        self
    }

    /// Activate all available Cargo features (`--all-features`).
    #[must_use]
    pub fn all_features(mut self, on: bool) -> Self {
        if on {
            self.features = FeatureSelection::All;
        } else if matches!(self.features, FeatureSelection::All) {
            self.features = FeatureSelection::default();
        }
        self
    }

    /// Disable default Cargo features (`--no-default-features`).
    #[must_use]
    pub fn no_default_features(mut self, on: bool) -> Self {
        match &mut self.features {
            FeatureSelection::Selected {
                default_features, ..
            } => *default_features = !on,
            FeatureSelection::All if on => {
                self.features = FeatureSelection::Selected {
                    default_features: false,
                    features: Vec::new(),
                };
            }
            FeatureSelection::All => {}
        }
        self
    }

    /// Request a named code-split chunk (`--chunk <name>:<entry>`). Calls accumulate in order.
    #[must_use]
    pub fn chunk(mut self, name: impl Into<String>, entry: impl Into<String>) -> Self {
        self.chunks.push(ChunkSpec {
            name: name.into(),
            entry: entry.into(),
        });
        self
    }

    /// Set the shared chunk name holding items common to multiple chunks (`--shared-chunk`).
    #[must_use]
    pub fn shared_chunk(mut self, name: impl Into<String>) -> Self {
        self.shared_chunk = Some(name.into());
        self
    }

    /// Control automatic chunk discovery from `#[js_export(chunk = ...)]` (`--discover-chunks`).
    #[must_use]
    pub fn discover_chunks(mut self, mode: DiscoverChunks) -> Self {
        self.discover_chunks = Some(mode);
        self
    }

    /// Emit a Rust module containing the published assets for inclusion via
    /// `include!(concat!(env!("OUT_DIR"), "/..."))`.
    #[must_use]
    pub fn emit_rust_module(mut self, file_name: impl Into<String>) -> Self {
        self.rust_module = Some(file_name.into());
        self
    }

    /// Compile the Cargo crate via `cargo-mires build --message-format=json`, returning a typed
    /// [`BuildOutcome`] distinguishing a real compiled bundle ([`BuildOutcome::Built`]) from
    /// compilable stub artifacts ([`BuildOutcome::Stub`]).
    ///
    /// # Errors
    ///
    /// Returns `Err` if builder options are invalid, `OUT_DIR` is unset (and [`out_dir`](Self::out_dir)
    /// was not called), the client `Cargo.toml` is missing, `cargo-mires` cannot be located
    /// (unless [`optional`](Self::optional) is enabled), `cargo-mires build` fails, its JSON
    /// output cannot be parsed, or generating the optional Rust assets module fails.
    pub fn build_outcome(self) -> Result<BuildOutcome<CrateArtifacts>> {
        let skip_env = SkipEnv::from_process();
        self.build_outcome_with_env_locator_and_sink(&skip_env, locate_cargo_mires, &mut |line| {
            println!("{line}")
        })
    }

    /// Compile the Cargo crate via `cargo-mires build --message-format=json`, emit Cargo
    /// check-cfg and rerun directives (including transitive local path dependencies), and
    /// return the emitted artifacts.
    ///
    /// When [`SKIP_BUILD_ENV`] (`MIRES_SKIP_BUILD`) is truthy — or when [`skip_on_clippy`](Self::skip_on_clippy)
    /// / [`skip_on_rust_analyzer`](Self::skip_on_rust_analyzer) matches the active environment —
    /// skips invoking `cargo-mires` and writes a minimal stub program (plus stub Rust assets
    /// module if [`emit_rust_module`](Self::emit_rust_module) was configured).
    ///
    /// Prefer [`build_outcome`](Self::build_outcome) when distinguishing real builds from stubs
    /// explicitly via [`BuildOutcome`].
    ///
    /// # Errors
    ///
    /// Returns `Err` if `OUT_DIR` is unset (and [`out_dir`](Self::out_dir) was not called),
    /// if the client `Cargo.toml` is missing, if `cargo-mires` cannot be located, if
    /// `cargo-mires build` fails, if its JSON output cannot be parsed, or if generating the
    /// optional Rust assets module fails.
    pub fn build(self) -> Result<CrateArtifacts> {
        self.build_outcome().map(BuildOutcome::into_artifacts)
    }

    /// Build the crate when `cargo-mires` is available (and not skipped), returning `Ok(None)`
    /// with a `cargo:warning` and stub artifacts (including a compilable Rust assets module if
    /// [`emit_rust_module`](Self::emit_rust_module) was configured) when the toolchain is absent
    /// or skipped via `MIRES_SKIP_BUILD`.
    ///
    /// Configuration errors and real Rust compilation errors still return `Err(...)`.
    pub fn build_if_available(self) -> Result<Option<CrateArtifacts>> {
        self.optional(true)
            .build_outcome()
            .map(BuildOutcome::into_built)
    }

    pub(super) fn validate(&self) -> Result<Option<SafeRelPath>> {
        self.common.validate_cfgs()?;
        self.common.validate_runtime_shim(self.resolved_runtime())?;

        for chunk in &self.chunks {
            if chunk.name.trim().is_empty() || chunk.entry.trim().is_empty() {
                return Err(BuildError::InvalidConfig {
                    detail: format!(
                        "invalid `.chunk({:?}, {:?})` (both chunk name and entry symbol must be non-empty)",
                        chunk.name, chunk.entry
                    ),
                });
            }
        }
        if let Some(shared) = &self.shared_chunk {
            if shared.trim().is_empty() {
                return Err(BuildError::InvalidConfig {
                    detail: "`.shared_chunk(...)` requires a non-empty chunk name".to_owned(),
                });
            }
        }

        self.rust_module
            .as_deref()
            .map(validate_relative_module_path)
            .transpose()
    }

    #[cfg(test)]
    pub(super) fn build_with_env(self, skip_env: &SkipEnv) -> Result<CrateArtifacts> {
        self.build_with_env_and_locator(skip_env, locate_cargo_mires)
    }

    #[cfg(test)]
    pub(super) fn build_with_env_and_locator<F>(
        self,
        skip_env: &SkipEnv,
        locate: F,
    ) -> Result<CrateArtifacts>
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
    ) -> Result<CrateArtifacts>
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
    ) -> Result<BuildOutcome<CrateArtifacts>>
    where
        F: FnOnce(Option<&Path>) -> Result<PathBuf>,
        E: FnMut(String),
    {
        let rust_module = self.validate()?;
        let out_dir = self.common.resolve_out_dir()?;
        let profile = self.common.resolve_profile();
        let embed_source_map = self.common.resolved_embed_source_map(profile);

        for directive in self.common.check_cfg_directives() {
            emit(directive);
        }

        if self.should_skip_build(skip_env) {
            for directive in self.skip_env_rerun_directives() {
                emit(directive);
            }
            return self
                .write_stub_artifacts(
                    &out_dir,
                    rust_module.as_ref(),
                    embed_source_map,
                    "MIRES_SKIP_BUILD",
                )
                .map(BuildOutcome::Stub);
        }

        let toolchain_root = self.common.resolve_toolchain_root();

        // Emit baseline rerun directives before any fallible check so Cargo knows when to retry.
        let mut emitted_paths = BTreeSet::new();
        for directive in self.rerun_directives(toolchain_root.as_deref()) {
            if let Some(path) = directive.strip_prefix("cargo:rerun-if-changed=") {
                emitted_paths.insert(PathBuf::from(path));
            }
            emit(directive);
        }

        if !self.manifest_path.is_file() {
            return Err(BuildError::ManifestMissing {
                path: self.manifest_path,
            });
        }

        let target_dir = self.resolved_target_dir(&out_dir);
        let invocation = InvocationContext {
            toolchain_root: toolchain_root.as_deref(),
            target_label: &self.manifest_path,
            error_context: "cargo-mires failed building",
        };
        let stdout = match self.common.invoke_cargo_mires_or_stub(
            &invocation,
            locate,
            || self.build_args(&out_dir, &target_dir, profile, toolchain_root.as_deref()),
            emit,
        )? {
            CargoMiresRun::Succeeded(out) => out,
            CargoMiresRun::Stubbed(reason) => {
                return self
                    .write_stub_artifacts(&out_dir, rust_module.as_ref(), embed_source_map, reason)
                    .map(BuildOutcome::Stub);
            }
        };
        let parsed = parse_cargo_mires_json(&stdout)?;

        for dep in &parsed.dep_files {
            if emitted_paths.insert(dep.clone()) {
                emit(format!("cargo:rerun-if-changed={}", dep.display()));
            }
        }

        let mut artifacts = build_artifacts_from_json(parsed)?;

        if let Some(rel) = &rust_module {
            let module_path =
                write_rust_module_rel(&artifacts.as_rust_module_source(), rel, embed_source_map)?;
            artifacts.rust_module = Some(module_path);
        }

        let stamp_path = self.published_stamp_path(&out_dir);
        let published = collect_published_relative_paths(&out_dir, &artifacts);
        reconcile_published_outputs(&out_dir, &stamp_path, &published)?;

        Ok(BuildOutcome::Built(artifacts))
    }

    pub(super) fn should_skip_build(&self, skip_env: &SkipEnv) -> bool {
        self.common.should_skip_build(skip_env)
    }

    pub(super) fn skip_env_rerun_directives(&self) -> Vec<String> {
        self.common.skip_env_rerun_directives()
    }

    pub(super) fn stub_program_name(&self) -> String {
        let raw_stem = self
            .package
            .as_deref()
            .filter(|name| !name.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| manifest_crate_name(&self.manifest_path))
            .or_else(|| {
                self.crate_dir
                    .file_name()
                    .and_then(OsStr::to_str)
                    .filter(|name| !name.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "mires_stub".to_owned());
        let stem: String = raw_stem
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    ch
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if stem.is_empty() {
            "mires_stub"
        } else {
            stem.as_str()
        };
        format!("{stem}.{}", self.common.format.extension())
    }

    pub(super) fn write_stub_artifacts(
        &self,
        out_dir: &Path,
        rust_module: Option<&SafeRelPath>,
        embed_source_map: bool,
        reason: &str,
    ) -> Result<CrateArtifacts> {
        fs::create_dir_all(out_dir).map_err(|source| BuildError::Io {
            path: out_dir.to_path_buf(),
            source,
        })?;

        let program_path = out_dir.join(self.stub_program_name());
        let stub_js = format!("// @generated stub by mires-build ({reason})\n");
        fs::write(&program_path, stub_js.as_bytes()).map_err(|source| BuildError::Io {
            path: program_path.clone(),
            source,
        })?;

        let mut artifacts = CrateArtifacts {
            program: program_path,
            source_map: None,
            dts: None,
            runtime: None,
            package_json: None,
            out_dir: out_dir.to_path_buf(),
            chunks: Vec::new(),
            external_imports: Vec::new(),
            extra_files: Vec::new(),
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

        let stamp_path = self.published_stamp_path(out_dir);
        let published = collect_published_relative_paths(out_dir, &artifacts);
        reconcile_published_outputs(out_dir, &stamp_path, &published)?;

        Ok(artifacts)
    }

    /// Deterministic stamp file inside `out_dir` recording every relative output path emitted by
    /// this build invocation so stale chunks/maps/declarations are pruned on subsequent rebuilds
    /// without ever touching unrelated files in `OUT_DIR`.
    pub(super) fn published_stamp_path(&self, out_dir: &Path) -> PathBuf {
        let mut hasher = Sha256::new();
        if let Some(module) = &self.rust_module {
            hasher.update(b"rust_module:");
            hasher.update(module.as_bytes());
        } else {
            hasher.update(b"manifest:");
            hasher.update(self.manifest_path.to_string_lossy().as_bytes());
            if let Some(pkg) = &self.package {
                hasher.update(b":package:");
                hasher.update(pkg.as_bytes());
            }
        }
        let digest = format!("{:x}", hasher.finalize());
        out_dir.join(format!(".mires-published-{}.txt", &digest[..16]))
    }

    pub(super) fn resolved_runtime(&self) -> RuntimeMode {
        self.common.runtime.unwrap_or_else(|| {
            if !self.chunks.is_empty() || self.common.shim_module.is_some() {
                RuntimeMode::External
            } else {
                RuntimeMode::Inline
            }
        })
    }

    /// Resolve the Cargo target directory used by `cargo-mires`.
    ///
    /// When [`target_dir`](Self::target_dir) is unset, inspects `out_dir` for a
    /// standard Cargo build-script layout (`<target_root>/<profile>/build/<pkg>/out`
    /// or `<target_root>/<triple>/<profile>/build/<pkg>/out`) and returns
    /// `<target_root>/mires-target`. Because the nested `cargo-mires` invocation
    /// places its own `.cargo-lock` inside `<target_root>/mires-target`, it never
    /// contends on the outer Cargo's `<target_root>/.cargo-lock` while remaining
    /// stable across changing `OUT_DIR` hashes (`check`, `test`, `clippy`,
    /// `rust-analyzer`, and `build.rs` edits).
    ///
    /// Falls back to `<out_dir>/mires-target` when `out_dir` does not match a
    /// Cargo `build/<pkg>/out` layout (e.g., custom test output directories).
    pub(super) fn resolved_target_dir(&self, out_dir: &Path) -> PathBuf {
        if let Some(target_dir) = &self.target_dir {
            return target_dir.clone();
        }
        derive_cargo_target_root(out_dir)
            .unwrap_or(out_dir)
            .join(DEFAULT_TARGET_SUBDIR)
    }

    /// Prepare the spawned `cargo-mires` command with scrubbed Cargo env and optional
    /// `MIRES_AUTO_INSTALL=1`.
    #[cfg(test)]
    pub(super) fn build_command(
        &self,
        cargo_mires: &Path,
        out_dir: &Path,
        target_dir: &Path,
        profile: Profile,
        toolchain_root: Option<&Path>,
    ) -> Command {
        let args = self.build_args(out_dir, target_dir, profile, toolchain_root);
        self.common.build_command(cargo_mires, &args)
    }

    /// Build the exact CLI arguments passed to `cargo-mires`.
    pub(super) fn build_args(
        &self,
        out_dir: &Path,
        target_dir: &Path,
        profile: Profile,
        toolchain_root: Option<&Path>,
    ) -> Vec<OsString> {
        let mut args: Vec<OsString> = vec![
            OsString::from("build"),
            OsString::from("--manifest-path"),
            self.manifest_path.as_os_str().to_os_string(),
        ];

        if let Some(pkg) = &self.package {
            args.push(OsString::from("--package"));
            args.push(OsString::from(pkg));
        }

        match &self.target_selection {
            Some(TargetSelection::Lib) => {
                args.push(OsString::from("--lib"));
            }
            Some(TargetSelection::Bin(name)) => {
                args.push(OsString::from("--bin"));
                args.push(OsString::from(name));
            }
            None => {}
        }

        self.common
            .push_crate_emit_args(&mut args, profile, !self.chunks.is_empty());

        if let Some(dev_esm) = self.dev_esm {
            args.push(OsString::from(if dev_esm {
                "--dev-esm"
            } else {
                "--no-dev-esm"
            }));
        }

        if let Some(use_client) = self.use_client {
            args.push(OsString::from(if use_client {
                "--use-client"
            } else {
                "--no-use-client"
            }));
        }

        if let Some(npm) = self.npm {
            args.push(OsString::from(if npm { "--npm" } else { "--no-npm" }));
        }

        self.common.push_panic_args(&mut args);
        self.common.push_cfg_args(&mut args);

        for crate_name in &self.reexports {
            args.push(OsString::from("--reexport"));
            args.push(OsString::from(crate_name));
        }

        for chunk in &self.chunks {
            args.push(OsString::from("--chunk"));
            args.push(OsString::from(format!("{}:{}", chunk.name, chunk.entry)));
        }

        if let Some(shared) = &self.shared_chunk {
            args.push(OsString::from("--shared-chunk"));
            args.push(OsString::from(shared));
        }

        if let Some(mode) = self.discover_chunks {
            args.push(OsString::from("--discover-chunks"));
            args.push(OsString::from(mode.as_str()));
        }

        args.push(OsString::from("--out-dir"));
        args.push(out_dir.as_os_str().to_os_string());

        args.push(OsString::from("--target-dir"));
        args.push(target_dir.as_os_str().to_os_string());

        CommonBuildSpec::push_mires_root_arg(&mut args, toolchain_root);

        self.features.push_args(&mut args);
        self.common.push_extra_args(&mut args);

        args.push(OsString::from("--message-format"));
        args.push(OsString::from("json"));

        args
    }

    /// Collect baseline `cargo:rerun-if-*` directives for this crate build.
    pub(super) fn rerun_directives(&self, toolchain_root: Option<&Path>) -> Vec<String> {
        let mut directives = self.skip_env_rerun_directives();
        CommonBuildSpec::push_env_rerun_directives(&mut directives);
        directives.push(format!(
            "cargo:rerun-if-changed={}",
            self.manifest_path.display()
        ));

        let src_dir = self.crate_dir.join("src");
        if src_dir.is_dir() {
            directives.push(format!("cargo:rerun-if-changed={}", src_dir.display()));
            let mut rs_files = Vec::new();
            collect_rs_paths(&src_dir, &mut rs_files);
            rs_files.sort();
            for path in &rs_files {
                directives.push(format!("cargo:rerun-if-changed={}", path.display()));
            }
            for asset in collect_included_asset_paths(&rs_files) {
                directives.push(format!("cargo:rerun-if-changed={}", asset.display()));
            }
        }

        CommonBuildSpec::push_toolchain_binary_rerun_directives(toolchain_root, &mut directives);

        directives
    }
}
