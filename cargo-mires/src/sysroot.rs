//! Mires toolchain resolution and cached sysroot management (100% pure Rust, zero `bash`).

use std::borrow::Cow;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::{PanicTarget, RustOptLevel, Sha256Hex, SysrootKeyInput};
use serde::{Deserialize, Serialize};

use crate::cli::{PanicFmt, PanicMode, Profile, ProfileSelection, SysrootCliOptions};
use crate::error::{MiresError, Result};
use crate::metadata;
use crate::sysroot_build::{self, SysrootBuildRequest};
use crate::toolchain::{
    self, ensure_checkout_backend_built, ensure_rustup_channel, resolve_toolchain_source,
    ToolchainManifest, ToolchainSource, DEFAULT_PINNED_CHANNEL,
};

/// Canonical Cargo/`rustc` target specification replacing separate
/// `(target_arg, target_name, is_json_target)` triples.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum TargetSpec {
    /// Built-in rustc target triple (e.g. `wasm32-unknown-unknown`).
    Builtin { name: String },
    /// Custom JSON target specification file on disk (e.g. `mires32-unwind.json`).
    Json { spec_path: PathBuf, name: String },
}

impl TargetSpec {
    /// Short target name used in sysroot/target directories and `CARGO_TARGET_*_RUSTFLAGS`.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Builtin { name } | Self::Json { name, .. } => name.as_str(),
        }
    }

    /// Value passed to `--target <ARG>`.
    #[must_use]
    pub fn rustc_arg(&self) -> Cow<'_, str> {
        match self {
            Self::Builtin { name } => Cow::Borrowed(name.as_str()),
            Self::Json { spec_path, .. } => spec_path.to_string_lossy(),
        }
    }

    /// Returns `true` when this target requires `-Zjson-target-spec` / `-Zunstable-options`.
    #[must_use]
    pub const fn is_json(&self) -> bool {
        matches!(self, Self::Json { .. })
    }

    /// Convert to [`PanicTarget`] for sysroot cache key computation and sysroot builds.
    #[must_use]
    pub fn panic_target(&self) -> PanicTarget<'_> {
        match self {
            Self::Builtin { .. } => PanicTarget::Abort,
            Self::Json { spec_path, .. } => PanicTarget::Unwind {
                target_spec: Some(spec_path.as_path()),
            },
        }
    }

    /// Returns `true` when `candidate` from a `rustc --target` argument refers to this target.
    #[must_use]
    pub fn matches_target_arg(&self, candidate: &str) -> bool {
        let expected_name = self.name();
        if candidate == expected_name || candidate == self.rustc_arg().as_ref() {
            return true;
        }
        if candidate.ends_with(".json") {
            let stem = Path::new(candidate).file_stem().and_then(|s| s.to_str());
            if stem == Some(expected_name) {
                return true;
            }
        }
        false
    }

    /// Returns `true` when the target fields are non-empty.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Builtin { name } => !name.is_empty(),
            Self::Json { spec_path, name } => !spec_path.as_os_str().is_empty() && !name.is_empty(),
        }
    }
}

/// Resolved toolchain binaries, pinned nightly channel, target, and sysroot directory.
#[derive(Clone, Debug)]
pub struct ToolchainInfo {
    pub channel: String,
    pub dylib_path: PathBuf,
    pub dylib_sha256: Sha256Hex,
    pub mires_link_path: PathBuf,
    pub mires_link_sha256: Sha256Hex,
    pub sysroot_dir: PathBuf,
    pub target: TargetSpec,
}

/// Request parameters for ensuring a matching sysroot exists.
#[derive(Clone, Debug)]
pub struct SysrootRequest<'a> {
    pub mires_root_override: Option<&'a Path>,
    pub profile: Profile,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub rust_opt_level: Option<RustOptLevel>,
    pub clean: bool,
    pub verbose: bool,
}

/// Execute `cargo mires sysroot [--clean] [--print-path]`.
pub fn run_sysroot_cmd(opts: &SysrootCliOptions) -> Result<()> {
    let needs_meta = !matches!(opts.profile, Some(ProfileSelection::Explicit { .. }))
        || opts.panic.is_none()
        || opts.panic_fmt.is_none();
    let meta = if needs_meta {
        metadata::try_load_sysroot_metadata(opts.manifest_path.as_deref(), opts.package.as_deref())?
    } else {
        None
    };

    let meta_profile = meta.as_ref().and_then(|m| m.profile);
    let meta_panic = meta.as_ref().and_then(|m| m.panic);
    let meta_panic_fmt = meta.as_ref().and_then(|m| m.panic_fmt);

    let (profile, _) = ProfileSelection::resolve_with_metadata(opts.profile, meta_profile);
    let panic = opts.panic.or(meta_panic).unwrap_or(PanicMode::Abort);
    let panic_fmt = opts
        .panic_fmt
        .or(meta_panic_fmt)
        .unwrap_or_else(|| PanicFmt::default_for_profile(profile));
    let rust_opt_level = match opts.rust_opt_level {
        Some(level) => Some(level),
        None => match env::var("MIRES_RUST_OPT_LEVEL") {
            Ok(raw) if !raw.is_empty() => Some(RustOptLevel::parse(&raw).ok_or_else(|| {
                MiresError::Cli(format!(
                    "invalid `MIRES_RUST_OPT_LEVEL` value `{raw}` (expected 0|1|2|3|s|z)"
                ))
            })?),
            _ => None,
        },
    };

    let req = SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile,
        panic,
        panic_fmt,
        rust_opt_level,
        clean: opts.clean,
        verbose: opts.verbose,
    };

    if opts.print_path {
        let path = resolve_sysroot_path(&req)?;
        println!("{}", path.display());
        return Ok(());
    }

    let info = ensure_sysroot(&req)?;

    println!("{}", info.sysroot_dir.display());
    Ok(())
}

/// Compute the cached sysroot directory path for `req` without triggering a sysroot build.
pub fn resolve_sysroot_path(req: &SysrootRequest<'_>) -> Result<PathBuf> {
    match resolve_toolchain_source(req.mires_root_override)? {
        ToolchainSource::SourceCheckout(checkout_root) => {
            let channel = read_pinned_channel(&checkout_root);
            let dylib_path = checkout_root
                .join("target")
                .join("release")
                .join(toolchain::current_dylib_filename());
            if !dylib_path.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "backend not built at `{}`; run `scripts/build.sh` first",
                    dylib_path.display()
                )));
            }
            let spec_path = checkout_root.join("targets").join("mires32-unwind.json");
            let target = resolve_target(&spec_path, req.panic)?;
            let emit_args = format!("js-profile={}", req.profile.as_str());
            let cache_root = checkout_root.join("build");
            let dylib_sha256 = cached_sha256_file(&dylib_path, &cache_root)?;
            let key = sysroot_build::compute_sysroot_key_with_dylib_sha(
                &SysrootKeyInput {
                    sources_root: &checkout_root,
                    dylib_path: &dylib_path,
                    channel: &channel,
                    panic_target: target.panic_target(),
                    panic_fmt: req.panic_fmt,
                    emit_args_raw: &emit_args,
                    rust_opt_level: req.rust_opt_level,
                },
                &dylib_sha256,
                Some(&cache_root),
            )?;
            Ok(cache_root.join("sysroots").join(key.as_str()))
        }
        ToolchainSource::InstalledBundle { root, manifest } => {
            let spec_path = manifest.target_spec.join_onto(&root);
            let target = resolve_target(&spec_path, req.panic)?;
            if req.rust_opt_level.is_none() && !req.clean {
                let explicit_key =
                    mires_config::prebuilt_sysroot_key(req.profile, req.panic, req.panic_fmt);
                if let Some(rel) = manifest.prebuilt_sysroots.get(&explicit_key) {
                    return Ok(rel.join_onto(&root));
                }
            }
            let dylib_path = manifest.dylib.join_onto(&root);
            let emit_args = format!("js-profile={}", req.profile.as_str());
            let dylib_sha256 = cached_sha256_file(&dylib_path, &root)?;
            let key = sysroot_build::compute_sysroot_key_with_dylib_sha(
                &SysrootKeyInput {
                    sources_root: &root,
                    dylib_path: &dylib_path,
                    channel: &manifest.channel,
                    panic_target: target.panic_target(),
                    panic_fmt: req.panic_fmt,
                    emit_args_raw: &emit_args,
                    rust_opt_level: req.rust_opt_level,
                },
                &dylib_sha256,
                Some(&root),
            )?;
            Ok(root.join("sysroots").join(key.as_str()))
        }
    }
}

/// Ensure the backend dylib, `mires-link`, pinned nightly toolchain, and matching sysroot exist.
pub fn ensure_sysroot(req: &SysrootRequest<'_>) -> Result<ToolchainInfo> {
    match resolve_toolchain_source(req.mires_root_override)? {
        ToolchainSource::SourceCheckout(checkout_root) => {
            ensure_from_source_checkout(&checkout_root, req)
        }
        ToolchainSource::InstalledBundle { root, manifest } => {
            ensure_from_installed_bundle(&root, &manifest, req)
        }
    }
}

fn ensure_from_source_checkout(
    checkout_root: &Path,
    req: &SysrootRequest<'_>,
) -> Result<ToolchainInfo> {
    let channel = read_pinned_channel(checkout_root);
    ensure_rustup_channel(&channel, false, req.verbose)?;

    let (dylib_path, mires_link_path) =
        ensure_checkout_backend_built(checkout_root, &channel, req.verbose)?;
    let hash_cache_root = checkout_root.join("build");
    let dylib_sha256 = cached_sha256_file(&dylib_path, &hash_cache_root)?;
    let mires_link_sha256 = cached_sha256_file(&mires_link_path, &hash_cache_root)?;
    let spec_path = checkout_root.join("targets/mires32-unwind.json");
    let target = resolve_target(&spec_path, req.panic)?;

    let emit_args = format!("js-profile={}", req.profile.as_str());
    let sysroot_dir = sysroot_build::build_sysroot_native(&SysrootBuildRequest {
        sources_root: checkout_root,
        cache_root: &checkout_root.join("build"),
        sysroots_dir: &checkout_root.join("build/sysroots"),
        dylib_path: &dylib_path,
        dylib_sha256: &dylib_sha256,
        channel: &channel,
        panic_target: target.panic_target(),
        panic_fmt: req.panic_fmt,
        emit_args_raw: &emit_args,
        rust_opt_level: req.rust_opt_level,
        clean: req.clean,
        verbose: req.verbose,
    })?;

    if !sysroot_build::sysroot_has_core_libs(&sysroot_dir, target.name()) {
        return Err(MiresError::Toolchain(format!(
            "sysroot build completed but expected libraries are missing under `{}`",
            sysroot_dir.display()
        )));
    }

    Ok(ToolchainInfo {
        channel,
        dylib_path,
        dylib_sha256,
        mires_link_path,
        mires_link_sha256,
        sysroot_dir,
        target,
    })
}

fn ensure_from_installed_bundle(
    bundle_root: &Path,
    manifest: &ToolchainManifest,
    req: &SysrootRequest<'_>,
) -> Result<ToolchainInfo> {
    ensure_rustup_channel(&manifest.channel, false, req.verbose)?;

    let dylib_path = manifest.dylib.join_onto(bundle_root);
    if !dylib_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "installed toolchain at `{}` is missing backend `{}`",
            bundle_root.display(),
            manifest.dylib
        )));
    }
    let mires_link_path = env::var_os("MIRES_LINK_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .unwrap_or_else(|| manifest.mires_link.join_onto(bundle_root));
    if !mires_link_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "installed toolchain at `{}` is missing linker `{}`",
            bundle_root.display(),
            manifest.mires_link
        )));
    }

    let dylib_sha256 = cached_sha256_file(&dylib_path, bundle_root)?;
    let mires_link_sha256 = cached_sha256_file(&mires_link_path, bundle_root)?;
    let spec_path = manifest.target_spec.join_onto(bundle_root);
    let target = resolve_target(&spec_path, req.panic)?;

    // Fast path: reuse a prebuilt sysroot from `manifest.json` instantaneously (no `rust-src` needed!).
    // Sysroots are profile-independent (keyed only by panic mode + panic-fmt), so if an exact
    // profile key is absent (e.g. an older bundle lacking `release-size`), fall back to any
    // prebuilt entry matching the same `(panic, panic_fmt)`.
    let explicit_key = mires_config::prebuilt_sysroot_key(req.profile, req.panic, req.panic_fmt);
    let panic_suffix = format!(":{}:{}", req.panic.as_str(), req.panic_fmt.as_str());
    let lookup_entry = if !req.clean && req.rust_opt_level.is_none() {
        manifest
            .prebuilt_sysroots
            .get(&explicit_key)
            .map(|rel| (explicit_key.as_str(), rel))
            .or_else(|| {
                manifest
                    .prebuilt_sysroots
                    .iter()
                    .find(|(k, _)| k.ends_with(&panic_suffix))
                    .map(|(k, rel)| (k.as_str(), rel))
            })
    } else {
        None
    };
    if let Some((matched_key, rel)) = lookup_entry {
        let candidate = rel.join_onto(bundle_root);
        let stamp_ok = fs::read_to_string(candidate.join(".panic-fmt"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .is_none_or(|recorded| recorded == req.panic_fmt.as_str());
        if stamp_ok && sysroot_build::sysroot_has_core_libs(&candidate, target.name()) {
            if req.verbose {
                eprintln!(
                    "cargo-mires: using prebuilt sysroot `{matched_key}` at {}",
                    candidate.display()
                );
            }
            return Ok(ToolchainInfo {
                channel: manifest.channel.clone(),
                dylib_path,
                dylib_sha256,
                mires_link_path,
                mires_link_sha256,
                sysroot_dir: candidate,
                target,
            });
        }
    }

    // Custom profile/panic/panic-fmt fallback: build on-demand using bundled `patches/` and `mires-std/`.
    if !manifest.has_sysroot_sources
        || !bundle_root.join("patches").is_dir()
        || !bundle_root.join("mires-std").is_dir()
    {
        let available: Vec<&str> = manifest
            .prebuilt_sysroots
            .keys()
            .map(String::as_str)
            .collect();
        return Err(MiresError::Toolchain(format!(
            "installed toolchain at `{}` has no prebuilt sysroot for `{explicit_key}` \
             (bundled: [{}]) and does not include sysroot sources for on-demand rebuilds",
            bundle_root.display(),
            available.join(", ")
        )));
    }

    let emit_args = format!("js-profile={}", req.profile.as_str());
    let sysroot_dir = sysroot_build::build_sysroot_native(&SysrootBuildRequest {
        sources_root: bundle_root,
        cache_root: bundle_root,
        sysroots_dir: &bundle_root.join("sysroots"),
        dylib_path: &dylib_path,
        dylib_sha256: &dylib_sha256,
        channel: &manifest.channel,
        panic_target: target.panic_target(),
        panic_fmt: req.panic_fmt,
        emit_args_raw: &emit_args,
        rust_opt_level: req.rust_opt_level,
        clean: req.clean,
        verbose: req.verbose,
    })?;

    Ok(ToolchainInfo {
        channel: manifest.channel.clone(),
        dylib_path,
        dylib_sha256,
        mires_link_path,
        mires_link_sha256,
        sysroot_dir,
        target,
    })
}

/// Discover the active Mires root (source checkout or installed bundle).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "kept as public discovery helper for tests and callers"
    )
)]
pub fn locate_mires_root(cli_override: Option<&Path>) -> Result<PathBuf> {
    toolchain::resolve_toolchain_source(cli_override).map(|source| source.root().to_path_buf())
}

fn resolve_target(spec_path: &Path, panic: PanicMode) -> Result<TargetSpec> {
    match panic {
        PanicMode::Unwind => {
            if !spec_path.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "unwind target spec not found at `{}`",
                    spec_path.display()
                )));
            }
            let canonical = crate::util::canonicalize_clean(spec_path);
            Ok(TargetSpec::Json {
                spec_path: canonical,
                name: panic.target_name().to_owned(),
            })
        }
        PanicMode::Abort => Ok(TargetSpec::Builtin {
            name: panic.target_name().to_owned(),
        }),
    }
}

/// Read the pinned nightly channel from `<mires_root>/rust-toolchain.toml`.
pub fn read_pinned_channel(mires_root: &Path) -> String {
    let content = fs::read_to_string(mires_root.join("rust-toolchain.toml")).unwrap_or_default();
    parse_pinned_channel(&content)
}

/// Parse the `channel = "..."` field out of a `rust-toolchain.toml` body.
pub fn parse_pinned_channel(toml_text: &str) -> String {
    mires_config::parse_toolchain_channel(toml_text)
        .unwrap_or_else(|| DEFAULT_PINNED_CHANNEL.to_owned())
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<Sha256Hex> {
    mires_config::sha256_file(path).map_err(MiresError::Toolchain)
}

/// Minimum age before trusting an mtime-based SHA-256 cache entry (guards against coarse filesystem
/// timestamp ticks on rapid back-to-back writes).
const SHA256_CACHE_RACY_WINDOW: Duration = Duration::from_secs(2);

/// Compute or reuse a cached SHA-256 digest for `path`, keyed by `(canonical_path, len, mtime)` in
/// a tiny sidecar file under `<cache_root>/sha256-cache/`.
pub fn cached_sha256_file(path: &Path, cache_root: &Path) -> Result<Sha256Hex> {
    cached_sha256_file_at(path, cache_root, SystemTime::now())
}

fn cached_sha256_file_at(path: &Path, cache_root: &Path, now: SystemTime) -> Result<Sha256Hex> {
    let meta = fs::metadata(path).map_err(|err| {
        MiresError::Toolchain(format!("failed to stat `{}`: {err}", path.display()))
    })?;
    let len = meta.len();
    let modified = meta.modified().ok();
    let mtime_key = modified.and_then(|t| {
        t.duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| (d.as_secs(), d.subsec_nanos()))
    });

    let canon = crate::util::canonicalize_clean(path);
    let canon_str = canon.to_string_lossy();
    let entry_id = mires_config::sha256_bytes(canon_str.as_bytes());
    let cache_dir = cache_root.join("sha256-cache");
    let sidecar = cache_dir.join(format!("{}.txt", &entry_id.as_str()[..24]));

    let mtime_is_settled = modified
        .and_then(|t| now.duration_since(t).ok())
        .is_some_and(|age| age >= SHA256_CACHE_RACY_WINDOW);

    if mtime_is_settled {
        if let Some((secs, nanos)) = mtime_key {
            if let Ok(raw) = fs::read_to_string(&sidecar) {
                if let Some(cached) = parse_sha256_cache_entry(&raw, len, secs, nanos) {
                    return Ok(cached);
                }
            }
        }
    }

    let digest = sha256_file(path)?;

    if let Some((secs, nanos)) = mtime_key {
        if fs::create_dir_all(&cache_dir).is_ok() {
            let payload = format!("{len} {secs} {nanos} {digest}\n");
            let tmp = cache_dir.join(format!(
                ".{}-{}.tmp",
                &entry_id.as_str()[..16],
                std::process::id()
            ));
            if fs::write(&tmp, payload.as_bytes()).is_ok() && fs::rename(&tmp, &sidecar).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }

    Ok(digest)
}

fn parse_sha256_cache_entry(raw: &str, len: u64, secs: u64, nanos: u32) -> Option<Sha256Hex> {
    let mut parts = raw.split_whitespace();
    let cached_len: u64 = parts.next()?.parse().ok()?;
    let cached_secs: u64 = parts.next()?.parse().ok()?;
    let cached_nanos: u32 = parts.next()?.parse().ok()?;
    let cached_hex = parts.next()?;
    if cached_len == len && cached_secs == secs && cached_nanos == nanos {
        Sha256Hex::parse(cached_hex).ok()
    } else {
        None
    }
}

/// Remove Cargo/rustc/wrapper environment variables that would interfere with nested tool runs.
pub fn scrub_cargo_env(cmd: &mut Command) {
    mires_config::scrub_cargo_env(cmd);
    cmd.env_remove(crate::wrapper::ENV_LINK_WRAPPER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_pinned_channel_ignoring_comments() {
        let text = "\
# channel = \"stable\"
[toolchain]
channel = \"nightly-2026-07-27\" # pinned
profile = \"minimal\"
";
        assert_eq!(parse_pinned_channel(text), "nightly-2026-07-27");
        assert_eq!(parse_pinned_channel(""), DEFAULT_PINNED_CHANNEL);
    }

    #[test]
    fn locates_checkout_mires_root_via_compile_time_fallback() {
        let root = locate_mires_root(None).unwrap();
        assert!(root.join("rust-toolchain.toml").is_file());
        assert!(root.join("patches").is_dir());
    }

    #[test]
    fn installed_bundle_hashes_mires_link_separately_from_dylib() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-sysroot-bundle-{}-{nanos}",
            std::process::id()
        ));
        let lib_dir = root.join("lib");
        let bin_dir = root.join("bin");
        let targets_dir = root.join("targets");
        let prebuilt_libs = root.join("sysroots/dev-unwind/lib/rustlib/mires32-unwind/lib");
        fs::create_dir_all(&lib_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&targets_dir).unwrap();
        fs::create_dir_all(&prebuilt_libs).unwrap();

        let dylib_path = lib_dir.join("librustc_codegen_mires.dylib");
        let mires_link_path = bin_dir.join("mires-link");
        fs::write(&dylib_path, b"fake-backend-dylib-v1").unwrap();
        fs::write(&mires_link_path, b"fake-mires-link-v1-with-shim-a").unwrap();
        fs::write(targets_dir.join("mires32-unwind.json"), b"{}").unwrap();
        for lib in [
            "libcore-1111.rlib",
            "libcompiler_builtins-2222.rlib",
            "liballoc-3333.rlib",
            "libstd-4444.rlib",
            "libtest-5555.rlib",
        ] {
            fs::write(prebuilt_libs.join(lib), b"rlib").unwrap();
        }

        let checkout_root = locate_mires_root(None).unwrap();
        let channel = [
            env::var("RUSTUP_TOOLCHAIN").ok(),
            Some(read_pinned_channel(&checkout_root)),
            Some("stable".to_owned()),
        ]
        .into_iter()
        .flatten()
        .find(|cand| !cand.is_empty() && toolchain::rustc_channel_is_installed(cand))
        .unwrap_or_else(|| read_pinned_channel(&checkout_root));
        let mut prebuilt = BTreeMap::new();
        prebuilt.insert(
            "dev:unwind:full".to_owned(),
            mires_config::SafeRelPath::parse("sysroots/dev-unwind").unwrap(),
        );
        let manifest = ToolchainManifest {
            schema: 1,
            version: "0.0.0-test".to_owned(),
            host: "test-host".to_owned(),
            channel,
            dylib: mires_config::SafeRelPath::parse("lib/librustc_codegen_mires.dylib").unwrap(),
            dylib_sha256: sha256_file(&dylib_path).unwrap(),
            mires_link: mires_config::SafeRelPath::parse("bin/mires-link").unwrap(),
            target_spec: mires_config::SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
            prebuilt_sysroots: prebuilt,
            has_sysroot_sources: false,
        };
        let req = SysrootRequest {
            mires_root_override: Some(&root),
            profile: Profile::Dev,
            panic: PanicMode::Unwind,
            panic_fmt: PanicFmt::Full,
            rust_opt_level: None,
            clean: false,
            verbose: false,
        };

        let first = ensure_from_installed_bundle(&root, &manifest, &req).unwrap();
        assert_eq!(first.dylib_sha256, sha256_file(&dylib_path).unwrap());
        assert_eq!(
            first.mires_link_sha256,
            sha256_file(&mires_link_path).unwrap()
        );

        // Requesting non-default `Minimal` for `dev:unwind` must not silently reuse the `Full` prebuilt entry.
        let minimal_req = SysrootRequest {
            panic_fmt: PanicFmt::Minimal,
            ..req.clone()
        };
        assert!(ensure_from_installed_bundle(&root, &manifest, &minimal_req).is_err());

        // Simulate rebuilding `mires-link` / `runtime/shim.js` without changing backend dylib.
        fs::write(&mires_link_path, b"fake-mires-link-v2-with-shim-b").unwrap();
        let second = ensure_from_installed_bundle(&root, &manifest, &req).unwrap();
        assert_eq!(second.dylib_sha256, first.dylib_sha256);
        assert_ne!(second.mires_link_sha256, first.mires_link_sha256);
        assert_eq!(
            second.mires_link_sha256,
            sha256_file(&mires_link_path).unwrap()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cached_sha256_file_reuses_settled_entry_and_invalidates_on_change() {
        let base =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-sha256-cache")
                .unwrap();
        let bin = base.path().join("fake-backend.dylib");
        let cache = base.path().join("cache");
        fs::write(&bin, b"backend-binary-v1").unwrap();

        let real_v1 = sha256_file(&bin).unwrap();
        let now_initial = SystemTime::now();
        assert_eq!(
            cached_sha256_file_at(&bin, &cache, now_initial).unwrap(),
            real_v1
        );

        let canon = crate::util::canonicalize_clean(&bin);
        let entry_id = mires_config::sha256_bytes(canon.to_string_lossy().as_bytes());
        let sidecar = cache
            .join("sha256-cache")
            .join(format!("{}.txt", &entry_id.as_str()[..24]));
        let meta = fs::metadata(&bin).unwrap();
        let mtime = meta.modified().unwrap().duration_since(UNIX_EPOCH).unwrap();
        let sentinel = Sha256Hex::parse(&"ab".repeat(32)).unwrap();
        fs::write(
            &sidecar,
            format!(
                "{} {} {} {sentinel}\n",
                meta.len(),
                mtime.as_secs(),
                mtime.subsec_nanos()
            ),
        )
        .unwrap();

        // Within racy window, cache is bypassed and real hash is computed.
        assert_eq!(
            cached_sha256_file_at(&bin, &cache, now_initial).unwrap(),
            real_v1
        );

        // Once settled past the racy window, cache hit returns the cached digest without re-hashing.
        fs::write(
            &sidecar,
            format!(
                "{} {} {} {sentinel}\n",
                meta.len(),
                mtime.as_secs(),
                mtime.subsec_nanos()
            ),
        )
        .unwrap();
        let settled_now = now_initial + Duration::from_secs(10);
        assert_eq!(
            cached_sha256_file_at(&bin, &cache, settled_now).unwrap(),
            sentinel
        );

        // Changing file contents/size invalidates immediately even when settled.
        fs::write(&bin, b"backend-binary-v2-longer").unwrap();
        let real_v2 = sha256_file(&bin).unwrap();
        assert_eq!(
            cached_sha256_file_at(&bin, &cache, settled_now + Duration::from_secs(10)).unwrap(),
            real_v2
        );
    }
}
