//! Programmatic whole-program linking API ([`LinkPlan`], [`LinkResult`], [`link_plan`]),
//! native test-harness `main` discovery, and `--link` / `--manifest --test-main` CLI parsing.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use mires_object::manifest::{Manifest, MANIFEST_VERSION};
use mires_object::opts::{
    is_chunk_name, ChunkExt, EcmaTarget, MinifyMode, Modules, OptimizerMode, Opts, Profile,
    RawOpts, RuntimeMode,
};

use crate::item::{read_object, ItemKind};

/// Sentinel `js-root` placed in manifests by `cargo-mires` for `--test` binaries and resolved
/// natively by [`link_plan`] when [`LinkPlan::test_main_crate`] is set.
pub const TEST_MAIN_ROOT_SENTINEL: &str = "__MIRES_TEST_MAIN__";

/// Structured specification for a single `mires-link` invocation.
///
/// Decouples callers from postcard [`Manifest`] serialization and enables fast, profile-independent
/// relinking of cached `.o` / `.rlib` artifacts with arbitrary link-time [`Opts`].
#[derive(Clone, Debug, Default)]
pub struct LinkPlan {
    pub objects: Vec<PathBuf>,
    pub rlibs: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub opts: Opts,
    pub sources: BTreeMap<String, String>,
    pub test_main_crate: Option<String>,
    pub assert_zero_witness_failures: Option<bool>,
    pub rsc_split: bool,
    pub rsc_client_specifiers: Vec<String>,
}

impl LinkPlan {
    /// Creates an empty [`LinkPlan`] with default link options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Converts a deserialized compiler [`Manifest`] into a [`LinkPlan`].
    pub fn from_manifest(manifest: Manifest) -> Self {
        Self {
            objects: manifest.objects,
            rlibs: manifest.rlibs,
            output: manifest.output,
            opts: manifest.opts,
            sources: manifest.sources.into_iter().collect(),
            test_main_crate: None,
            assert_zero_witness_failures: None,
            rsc_split: false,
            rsc_client_specifiers: Vec::new(),
        }
    }

    /// Appends one CGU `.o` object file to the link plan.
    pub fn object(mut self, path: impl Into<PathBuf>) -> Self {
        self.objects.push(path.into());
        self
    }

    /// Appends multiple CGU `.o` object files to the link plan.
    pub fn objects<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.objects.extend(paths.into_iter().map(Into::into));
        self
    }

    /// Appends one dependency `.rlib` archive to the link plan.
    pub fn rlib(mut self, path: impl Into<PathBuf>) -> Self {
        self.rlibs.push(path.into());
        self
    }

    /// Appends multiple dependency `.rlib` archives to the link plan.
    pub fn rlibs<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.rlibs.extend(paths.into_iter().map(Into::into));
        self
    }

    /// Sets the output file path for the linked JavaScript program.
    pub fn output(mut self, path: impl Into<PathBuf>) -> Self {
        self.output = Some(path.into());
        self
    }

    /// Replaces the linker options on this plan.
    pub fn opts(mut self, opts: Opts) -> Self {
        self.opts = opts;
        self
    }

    /// Enables native test-harness `main` discovery and `export function main()` emission for
    /// `crate_name`.
    pub fn test_main_crate(mut self, crate_name: impl Into<String>) -> Self {
        self.test_main_crate = Some(crate_name.into());
        self
    }

    /// Requires zero optimizer witness verification failures during this link (hard-fails the link
    /// if any witness check rejects a rewrite).
    pub fn assert_zero_witness_failures(mut self, strict: bool) -> Self {
        self.assert_zero_witness_failures = Some(strict);
        self
    }

    /// Enables automatic per-export React Server/Client boundary splitting for mixed primary
    /// ES modules (`--rsc-split`).
    pub fn rsc_split(mut self, enabled: bool) -> Self {
        self.rsc_split = enabled;
        self
    }

    /// Declares explicit client module specifiers (`"use client"`) for automatic RSC splitting.
    pub fn rsc_client_specifiers<I, S>(mut self, specifiers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.rsc_client_specifiers
            .extend(specifiers.into_iter().map(Into::into));
        self
    }

    /// Converts this plan into a [`Manifest`] consumable by [`crate::run`].
    pub fn to_manifest(&self) -> Manifest {
        let crate_name = self
            .test_main_crate
            .clone()
            .or_else(|| {
                self.output
                    .as_deref()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "program".to_owned());

        Manifest {
            version: MANIFEST_VERSION,
            opts: self.opts.clone(),
            crate_name,
            crate_type: "cdylib".to_owned(),
            output: self.output.clone(),
            rlibs: self.rlibs.clone(),
            objects: self.objects.clone(),
            sources: self
                .sources
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }
}

/// Outcome of executing a [`LinkPlan`] via [`link_plan`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinkResult {
    pub errors: u32,
    pub output: Option<PathBuf>,
    pub manifest_path: Option<PathBuf>,
    pub test_main_symbol: Option<String>,
}

impl LinkResult {
    /// Returns `true` when the link completed with zero errors.
    pub const fn is_ok(&self) -> bool {
        self.errors == 0
    }
}

/// Executes `plan`, performing native test-main discovery when [`LinkPlan::test_main_crate`] is
/// set, and returning a structured [`LinkResult`].
pub fn link_plan(plan: &LinkPlan) -> LinkResult {
    let mut manifest = plan.to_manifest();

    let test_main_symbol = if let Some(crate_name) = plan.test_main_crate.as_deref() {
        match discover_test_main_symbol(&plan.objects, crate_name) {
            Some(main_sym) => {
                let mut roots = manifest.opts.roots().to_vec();
                replace_or_push_test_root(&mut roots, &main_sym);
                manifest.opts = std::mem::take(&mut manifest.opts).with_roots(roots);
                Some(main_sym)
            }
            None => {
                let dcx = crate::diag::Sink::new();
                let listed = plan
                    .objects
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                dcx.err(format!(
                    "failed to locate test `main` symbol for crate `{crate_name}` in objects ({listed})"
                ));
                return LinkResult {
                    errors: dcx.errors(),
                    output: plan.output.clone(),
                    manifest_path: None,
                    test_main_symbol: None,
                };
            }
        }
    } else {
        None
    };

    let mut rsc_client_specifiers = match crate::env::rsc_client_specifiers() {
        Ok(specs) => specs,
        Err(err) => {
            let dcx = crate::diag::Sink::new();
            dcx.err(err);
            return LinkResult {
                errors: dcx.errors(),
                output: plan.output.clone(),
                manifest_path: None,
                test_main_symbol,
            };
        }
    };
    rsc_client_specifiers.extend(
        plan.rsc_client_specifiers
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    );
    let rsc_local_dirs = crate::env::rsc_local_dirs();
    let _strict_guard =
        crate::opt::witness::StrictZeroFailuresGuard::scoped(plan.assert_zero_witness_failures);
    let errors = crate::link::run_with_options(
        &manifest,
        crate::link::LinkRunOptions {
            test_main: test_main_symbol.as_deref(),
            caches: None,
            rsc_split: crate::env::RscSplitMode::from_bool(plan.rsc_split),
            rsc_client_specifiers: &rsc_client_specifiers,
            rsc_local_dirs: &rsc_local_dirs,
        },
    );
    let manifest_path = if errors == 0 {
        plan.output
            .as_deref()
            .map(mires_jsast::artifact::manifest_path)
    } else {
        None
    };

    LinkResult {
        errors,
        output: plan.output.clone(),
        manifest_path,
        test_main_symbol,
    }
}

fn replace_or_push_test_root(roots: &mut Vec<String>, main_sym: &str) {
    let mut replaced = false;
    for root in roots.iter_mut() {
        if root == TEST_MAIN_ROOT_SENTINEL {
            main_sym.clone_into(root);
            replaced = true;
        }
    }
    if !replaced && !roots.iter().any(|root| root == main_sym) {
        roots.push(main_sym.to_owned());
    }
}

/// Discovers the compiled test harness `main` symbol from CGU object files using structured object
/// summary metadata (`read_object`) rather than raw text scanning.
///
/// When a crate defines both a user `fn main()` and `#[test]` functions, `rustc --test` emits two
/// `<crate>$main$h<16hex>` items: the user's `fn main()` and the synthesized `--test` entrypoint
/// that invokes `test::test_main_static` / `__mires_test_main_static`. We scan all objects and
/// strongly prefer any candidate referencing the test harness over an ordinary user `fn main()`.
pub fn discover_test_main_symbol(objects: &[PathBuf], crate_name: &str) -> Option<String> {
    let normalized = crate_name.trim().replace('-', "_");
    let expected_prefix = (!normalized.is_empty()).then(|| format!("{normalized}$main$h"));
    let expected_debug_path = (!normalized.is_empty()).then(|| format!("{normalized}::main"));

    let mut harness_any_crate_main: Option<String> = None;
    let mut harness_debug_path: Option<String> = None;
    let mut harness_plain_main: Option<String> = None;

    let mut fallback_expected: Option<String> = None;
    let mut fallback_any_crate_main: Option<String> = None;
    let mut fallback_debug_path: Option<String> = None;
    let mut fallback_plain_main: Option<String> = None;

    for path in objects {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let Ok(Some(read)) = read_object(&bytes) else {
            continue;
        };
        for item in &read.items {
            if item.kind != ItemKind::Fn {
                continue;
            }
            let name = item.name.as_str();
            let is_harness = is_test_harness_main_item(item);
            if is_crate_main_symbol(name) {
                if expected_prefix
                    .as_deref()
                    .is_some_and(|prefix| name.starts_with(prefix))
                {
                    if is_harness {
                        return Some(name.to_owned());
                    }
                    if fallback_expected.is_none() {
                        fallback_expected = Some(name.to_owned());
                    }
                } else if is_harness {
                    if harness_any_crate_main.is_none() {
                        harness_any_crate_main = Some(name.to_owned());
                    }
                } else if fallback_any_crate_main.is_none() {
                    fallback_any_crate_main = Some(name.to_owned());
                }
            } else if expected_debug_path
                .as_deref()
                .is_some_and(|expected| item.debug_path == expected)
            {
                if is_harness {
                    if harness_debug_path.is_none() {
                        harness_debug_path = Some(name.to_owned());
                    }
                } else if fallback_debug_path.is_none() {
                    fallback_debug_path = Some(name.to_owned());
                }
            } else if name == "main" || item.debug_path == "main" {
                if is_harness {
                    if harness_plain_main.is_none() {
                        harness_plain_main = Some(name.to_owned());
                    }
                } else if fallback_plain_main.is_none() {
                    fallback_plain_main = Some(name.to_owned());
                }
            }
        }
    }

    harness_any_crate_main
        .or(harness_debug_path)
        .or(harness_plain_main)
        .or(fallback_expected)
        .or(fallback_any_crate_main)
        .or(fallback_debug_path)
        .or(fallback_plain_main)
}

/// Returns `true` when `item` directly references the `mires-test` / `libtest` runner entry point
/// (`__mires_test_main_static`, `test::test_main_static*`, or `test::test_main_env_args*`).
fn is_test_harness_main_item(item: &crate::item::LinkItem) -> bool {
    item.refs.iter().any(|dep| {
        let s = dep.as_str();
        s == "__mires_test_main_static"
            || s.starts_with("test$test_main_static$")
            || s.starts_with("test$test_main_static_abort$")
            || s.starts_with("test$test_main_env_args$")
            || s.starts_with("test$test_main_env_args_abort$")
            || s.contains("$test_main_static$")
            || s.contains("$test_main_static_abort$")
            || s.contains("$test_main_env_args$")
            || s.contains("$test_main_env_args_abort$")
    })
}

/// Returns `true` when `ident` has the readable top-level crate `main` shape
/// `<crate_ident>$main$h<16hex>` (rejecting nested module items like `crate$sub$main$h...`).
pub fn is_crate_main_symbol(ident: &str) -> bool {
    let Some((prefix, hash)) = ident.rsplit_once("$main$h") else {
        return false;
    };
    !prefix.is_empty()
        && !prefix.contains('$')
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && hash.len() == 16
        && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

// -------------------------------------------------------------------------------------------
// CLI argument parsers for `--manifest [--test-main]` and `--link`
// -------------------------------------------------------------------------------------------

/// Parsed arguments for `mires-link --manifest <path> [--test-main <crate>] [--rsc-split] [--rsc-client-specifier <spec>] [--assert-zero-witness-failures]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManifestCliArgs {
    pub manifest: PathBuf,
    pub test_main: Option<String>,
    pub assert_zero_witness_failures: Option<bool>,
    pub rsc_split: Option<bool>,
    pub rsc_client_specifiers: Vec<String>,
}

/// Parses arguments for `--manifest <path>` with optional `--test-main <crate>`,
/// `--rsc-split` / `--no-rsc-split`, `--rsc-client-specifier <spec>`, and
/// `--assert-zero-witness-failures` / `--no-assert-zero-witness-failures` in any order.
pub fn parse_manifest_args(args: &[String]) -> Result<ManifestCliArgs, String> {
    let mut manifest: Option<PathBuf> = None;
    let mut test_main: Option<String> = None;
    let mut assert_zero_witness_failures: Option<bool> = None;
    let mut rsc_split: Option<bool> = None;
    let mut rsc_client_specifiers: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "--manifest" => {
                if manifest.is_some() {
                    return Err("`--manifest` was given more than once".to_owned());
                }
                let path = take_value(args, &mut i, flag, inline)?;
                manifest = Some(PathBuf::from(path));
            }
            "--test-main" => {
                if test_main.is_some() {
                    return Err("`--test-main` was given more than once".to_owned());
                }
                let crate_name = take_value(args, &mut i, flag, inline)?;
                test_main = Some(crate_name);
            }
            "--rsc-split" => {
                rsc_split = Some(parse_optional_bool_flag(flag, inline)?);
            }
            "--no-rsc-split" => {
                reject_value(flag, inline)?;
                rsc_split = Some(false);
            }
            "--rsc-client-specifier" => {
                let spec = take_value(args, &mut i, flag, inline)?;
                rsc_client_specifiers.push(spec);
            }
            "--assert-zero-witness-failures" => {
                assert_zero_witness_failures = Some(parse_optional_bool_flag(flag, inline)?);
            }
            "--no-assert-zero-witness-failures" => {
                reject_value(flag, inline)?;
                assert_zero_witness_failures = Some(false);
            }
            other => {
                return Err(format!("unknown option `{other}`"));
            }
        }
        i += 1;
    }

    let manifest = manifest.ok_or_else(|| "missing required `--manifest <path>`".to_owned())?;
    Ok(ManifestCliArgs {
        manifest,
        test_main,
        assert_zero_witness_failures,
        rsc_split,
        rsc_client_specifiers,
    })
}

/// Parses arguments following `--link` into a validated [`LinkPlan`].
pub fn parse_link_args(args: &[String]) -> Result<LinkPlan, String> {
    let mut plan = LinkPlan::new();
    let mut raw = RawOpts::default();
    let mut profile: Option<Profile> = None;
    let mut opt_override: Option<OptimizerMode> = None;
    let mut minify_override: Option<MinifyMode> = None;
    let mut ecma_target_override: Option<EcmaTarget> = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-o" | "--out" => {
                let value = take_value(args, &mut i, flag, inline)?;
                plan.output = Some(PathBuf::from(value));
            }
            "--obj" => {
                let value = take_value(args, &mut i, flag, inline)?;
                plan.objects.push(PathBuf::from(value));
            }
            "--rlib" => {
                let value = take_value(args, &mut i, flag, inline)?;
                plan.rlibs.push(PathBuf::from(value));
            }
            "--root" => {
                let value = take_value(args, &mut i, flag, inline)?;
                raw.roots.push(value);
            }
            "--chunk" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let Some((name, entry)) = value.split_once(':') else {
                    return Err(format!(
                        "invalid value `{value}` for `--chunk` (expected `<name>:<entry>`)"
                    ));
                };
                if !is_chunk_name(name) || entry.is_empty() {
                    return Err(format!(
                        "invalid value `{value}` for `--chunk` (expected `<name>:<entry>`)"
                    ));
                }
                raw.chunks.push((name.to_owned(), entry.to_owned()));
            }
            "--shared-chunk" => {
                let value = take_value(args, &mut i, flag, inline)?;
                if !is_chunk_name(&value) {
                    return Err(format!(
                        "invalid value `{value}` for `--shared-chunk` (expected a chunk name)"
                    ));
                }
                raw.shared_chunk = value;
            }
            "--chunk-ext" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = ChunkExt::parse(&value).ok_or_else(|| {
                    format!("invalid value `{value}` for `--chunk-ext` (expected `js` or `mjs`)")
                })?;
                raw.chunk_ext = parsed;
            }
            "--rsc-split" => {
                plan.rsc_split = parse_optional_bool_flag(flag, inline)?;
            }
            "--no-rsc-split" => {
                reject_value(flag, inline)?;
                plan.rsc_split = false;
            }
            "--rsc-client-specifier" => {
                let value = take_value(args, &mut i, flag, inline)?;
                plan.rsc_client_specifiers.push(value);
            }
            "--profile" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = Profile::parse(&value).ok_or_else(|| {
                    format!(
                        "invalid value `{value}` for `--profile` \
                         (expected `dev`, `release`, `release-fast`, `release-speed`, or `release-size`)"
                    )
                })?;
                profile = Some(parsed);
            }
            "--opt" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = OptimizerMode::parse(&value).ok_or_else(|| {
                    format!("invalid value `{value}` for `--opt` (expected `on` or `off`)")
                })?;
                opt_override = Some(parsed);
            }
            "--minify" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = match value.as_str() {
                    "on" => MinifyMode::All,
                    "locals" => MinifyMode::Locals,
                    "off" => MinifyMode::Off,
                    _ => {
                        return Err(format!(
                            "invalid value `{value}` for `--minify` (expected `on`, `locals`, or `off`)"
                        ));
                    }
                };
                minify_override = Some(parsed);
            }
            "--ecma-target" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = EcmaTarget::parse(&value).ok_or_else(|| {
                    format!(
                        "invalid value `{value}` for `--ecma-target` (expected `2018`, `2020`, or `latest`)"
                    )
                })?;
                ecma_target_override = Some(parsed);
            }
            "--modules" => {
                let value = take_value(args, &mut i, flag, inline)?;
                if Modules::parse(&value).is_none() {
                    return Err(format!(
                        "invalid value `{value}` for `--modules` (expected `esm`; script mode was retired)"
                    ));
                }
            }
            "--runtime" => {
                let value = take_value(args, &mut i, flag, inline)?;
                let parsed = RuntimeMode::parse(&value).ok_or_else(|| {
                    format!(
                        "invalid value `{value}` for `--runtime` (expected `inline`, `external`, or `none`)"
                    )
                })?;
                raw.runtime = parsed;
            }
            "--shim-module" => {
                let value = take_value(args, &mut i, flag, inline)?;
                raw.shim_module = value;
            }
            "--dts" => {
                raw.dts = parse_optional_bool_flag(flag, inline)?;
            }
            "--no-dts" => {
                reject_value(flag, inline)?;
                raw.dts = false;
            }
            "--source-map" => {
                raw.source_map = parse_optional_bool_flag(flag, inline)?;
            }
            "--no-source-map" => {
                reject_value(flag, inline)?;
                raw.source_map = false;
            }
            "--test-main" => {
                let value = take_value(args, &mut i, flag, inline)?;
                plan.test_main_crate = Some(value);
            }
            "--assert-zero-witness-failures" => {
                plan.assert_zero_witness_failures = Some(parse_optional_bool_flag(flag, inline)?);
            }
            "--no-assert-zero-witness-failures" => {
                reject_value(flag, inline)?;
                plan.assert_zero_witness_failures = Some(false);
            }
            other => {
                return Err(format!("unknown option `{other}` for `--link`"));
            }
        }
        i += 1;
    }

    if let Some(profile) = profile {
        raw.apply_profile(profile);
    }
    if let Some(opt) = opt_override {
        raw.optimizer = opt;
    }
    if let Some(minify) = minify_override {
        raw.minify = minify;
    }
    if let Some(ecma_target) = ecma_target_override {
        raw.ecma_target = ecma_target;
    }
    plan.opts = raw.validate().map_err(|errs| errs.join("; "))?;
    validate_link_plan_args(&plan)?;
    Ok(plan)
}

fn validate_link_plan_args(plan: &LinkPlan) -> Result<(), String> {
    if plan.output.is_none() {
        return Err("`--link` requires `--out <path>`".to_owned());
    }
    if plan.objects.is_empty() && plan.rlibs.is_empty() {
        return Err("`--link` requires at least one `--obj <path>` or `--rlib <path>`".to_owned());
    }
    Ok(())
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if let Some((flag, value)) = arg.split_once('=') {
        if flag.starts_with('-') {
            return (flag, Some(value));
        }
    }
    (arg, None)
}

fn take_value(
    args: &[String],
    index: &mut usize,
    flag: &str,
    inline: Option<&str>,
) -> Result<String, String> {
    if let Some(value) = inline {
        if value.is_empty() {
            return Err(format!("`{flag}` requires a non-empty value"));
        }
        return Ok(value.to_owned());
    }
    let next = *index + 1;
    let Some(value) = args.get(next) else {
        return Err(format!("`{flag}` requires a value"));
    };
    if value.is_empty() {
        return Err(format!("`{flag}` requires a non-empty value"));
    }
    *index = next;
    Ok(value.clone())
}

fn reject_value(flag: &str, inline: Option<&str>) -> Result<(), String> {
    if inline.is_some() {
        return Err(format!("`{flag}` does not take a value"));
    }
    Ok(())
}

fn parse_optional_bool_flag(flag: &str, inline: Option<&str>) -> Result<bool, String> {
    match inline {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => Err(format!(
            "invalid value `{other}` for `{flag}` (expected `on` or `off`)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_jsast::artifact::VerifiedManifest;

    use crate::item::{write_object, Linkage, ObjectIdentity};
    use crate::link::{test_jir_i32_object_items, TestJirFnKind, TestJirFnSpec};
    use crate::opts::{ChunkName, OptimizerConfig, RuntimeDelivery};

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mires_link_plan_api_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn const_fn_item<'a>(
        name: &'a str,
        val: i32,
        linkage: Linkage,
        debug_path: &'a str,
    ) -> TestJirFnSpec<'a> {
        TestJirFnSpec {
            name,
            kind: TestJirFnKind::Const(val),
            linkage,
            debug_path,
            dts: None,
        }
    }

    fn call_fn_item<'a>(
        name: &'a str,
        callee: &'a str,
        linkage: Linkage,
        debug_path: &'a str,
    ) -> TestJirFnSpec<'a> {
        TestJirFnSpec {
            name,
            kind: TestJirFnKind::Call(callee),
            linkage,
            debug_path,
            dts: None,
        }
    }

    fn write_test_object(path: &Path, crate_name: &str, specs: &[TestJirFnSpec<'_>]) {
        let (items, interns) = test_jir_i32_object_items(specs);
        let bytes = write_object(
            &items,
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        fs::write(path, bytes).expect("write test object");
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn link_plan_links_object_with_test_main_discovery_and_esm_export() {
        let dir = temp_dir("test_main_esm");
        let obj_path = dir.join("my_pkg.cgu.0.rcgu.o");
        let out_path = dir.join("test_bin.mjs");

        let helper_sym = "my_pkg$helper$h0000000000000001";
        let main_sym = "my_pkg$main$h0123456789abcdef";
        let nested_main_sym = "my_pkg$sub$main$hfedcba9876543210";
        let unused_sym = "other$foo$h1111222233334444";

        let items = [
            const_fn_item(unused_sym, 0, Linkage::internal(), "other::foo"),
            const_fn_item(nested_main_sym, 1, Linkage::internal(), "my_pkg::sub::main"),
            const_fn_item(helper_sym, 42, Linkage::internal(), "my_pkg::helper"),
            call_fn_item(main_sym, helper_sym, Linkage::internal(), "my_pkg::main"),
        ];
        write_test_object(&obj_path, "my_pkg", &items);

        let opts = Opts::default()
            .with_runtime(RuntimeDelivery::Inline)
            .with_roots(vec![TEST_MAIN_ROOT_SENTINEL.to_owned()]);

        let plan = LinkPlan::new()
            .object(&obj_path)
            .output(&out_path)
            .opts(opts)
            .test_main_crate("my_pkg");

        let result = link_plan(&plan);
        assert!(result.is_ok(), "link failed with {} errors", result.errors);
        assert_eq!(result.output.as_deref(), Some(out_path.as_path()));
        assert_eq!(result.test_main_symbol.as_deref(), Some(main_sym));

        let manifest_path = result.manifest_path.expect("manifest path written");
        assert!(manifest_path.is_file());
        VerifiedManifest::read_and_verify(&manifest_path, &dir)
            .expect("artifact manifest must verify after test-main export synthesis");

        let emitted = fs::read_to_string(&out_path).expect("read linked output");
        assert!(
            emitted.contains(&format!("function {main_sym}(")),
            "expected main definition in:\n{emitted}"
        );
        assert!(
            emitted.contains(&format!(
                "export function main() {{ return {main_sym}(); }}"
            )),
            "expected exported main wrapper in:\n{emitted}"
        );
        assert!(
            emitted.contains(helper_sym),
            "expected reachable helper in:\n{emitted}"
        );
        assert!(
            !emitted.contains(unused_sym) && !emitted.contains(nested_main_sym),
            "unreachable items must be dead-code eliminated:\n{emitted}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_plan_test_main_works_with_minification_and_source_map() {
        let dir = temp_dir("test_main_minified");
        let obj_path = dir.join("crate_min.cgu.0.rcgu.o");
        let out_path = dir.join("test_min.mjs");

        let helper_sym = "crate_min$compute$h0000000000000002";
        let main_sym = "crate_min$main$haabbccddeeff0011";

        let items = [
            const_fn_item(helper_sym, 99, Linkage::internal(), "crate_min::compute"),
            call_fn_item(main_sym, helper_sym, Linkage::internal(), "crate_min::main"),
        ];
        write_test_object(&obj_path, "crate_min", &items);

        let opts = Opts::default()
            .with_runtime(RuntimeDelivery::Inline)
            .with_minify(MinifyMode::All)
            .with_optimizer(OptimizerConfig::on())
            .with_source_map(true)
            .with_comments(false);

        // Also test hyphenated crate name normalization ("crate-min" -> "crate_min")
        // and automatic root insertion when sentinel is not already in `opts.roots`.
        let plan = LinkPlan::new()
            .object(&obj_path)
            .output(&out_path)
            .opts(opts)
            .test_main_crate("crate-min");

        let result = link_plan(&plan);
        assert!(result.is_ok(), "minified test-main link failed");
        assert_eq!(result.test_main_symbol.as_deref(), Some(main_sym));

        let emitted = fs::read_to_string(&out_path).expect("read minified output");
        assert!(
            emitted.contains(&format!("function {main_sym}(")),
            "main symbol must stay pinned under minification:\n{emitted}"
        );
        assert!(
            !emitted.contains(helper_sym),
            "non-fixed helper should still be minified:\n{emitted}"
        );
        assert!(
            emitted.contains(&format!(
                "export function main() {{ return {main_sym}(); }}\n"
            )),
            "exported main wrapper missing:\n{emitted}"
        );

        let last_line = emitted.trim_end_matches('\n').lines().last().unwrap_or("");
        assert_eq!(
            last_line, "//# sourceMappingURL=test_min.mjs.map",
            "sourceMappingURL must remain the final line:\n{emitted}"
        );

        let manifest_path = result.manifest_path.expect("manifest written");
        let verified = VerifiedManifest::read_and_verify(&manifest_path, &dir)
            .expect("minified test-main manifest must verify");
        assert!(verified.manifest().artifacts["test_min.mjs"]
            .exports
            .contains("main"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_plan_reports_error_when_test_main_symbol_is_missing() {
        let dir = temp_dir("test_main_missing");
        let obj_path = dir.join("no_main.o");
        let out_path = dir.join("out.mjs");

        let items = [const_fn_item(
            "demo$helper$h0123456789abcdef",
            1,
            Linkage::internal(),
            "demo::helper",
        )];
        write_test_object(&obj_path, "demo", &items);

        let plan = LinkPlan::new()
            .object(&obj_path)
            .output(&out_path)
            .test_main_crate("demo");
        let result = link_plan(&plan);
        assert!(!result.is_ok());
        assert_eq!(result.errors, 1);
        assert!(result.manifest_path.is_none());
        assert!(result.test_main_symbol.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_plan_builder_and_manifest_round_trip() {
        let opts = Opts::default()
            .with_runtime(RuntimeDelivery::Inline)
            .with_roots(vec!["entry".to_owned()]);

        let plan = LinkPlan::new()
            .object("a.o")
            .objects(["b.o", "c.o"])
            .rlib("libcore.rlib")
            .rlibs(["liballoc.rlib"])
            .output("dist/app.mjs")
            .opts(opts)
            .test_main_crate("my_crate");

        let manifest = plan.to_manifest();
        assert_eq!(manifest.version, MANIFEST_VERSION);
        assert_eq!(manifest.crate_name, "my_crate");
        assert_eq!(
            manifest.objects,
            vec![
                PathBuf::from("a.o"),
                PathBuf::from("b.o"),
                PathBuf::from("c.o")
            ]
        );
        assert_eq!(
            manifest.rlibs,
            vec![
                PathBuf::from("libcore.rlib"),
                PathBuf::from("liballoc.rlib")
            ]
        );
        assert_eq!(manifest.output.as_deref(), Some(Path::new("dist/app.mjs")));

        let restored = LinkPlan::from_manifest(manifest);
        assert_eq!(restored.objects, plan.objects);
        assert_eq!(restored.rlibs, plan.rlibs);
        assert_eq!(restored.output, plan.output);
        assert_eq!(restored.opts.roots(), &["entry".to_owned()]);
    }

    #[test]
    fn parse_link_args_parses_all_flags_and_profile_overrides() {
        let args = strs(&[
            "--out",
            "dist/app.mjs",
            "--obj",
            "a.o",
            "--obj=b.o",
            "--rlib",
            "libcore.rlib",
            "--root",
            "boot",
            "--chunk",
            "app:boot",
            "--shared-chunk",
            "common",
            "--opt",
            "off",
            "--minify=locals",
            "--ecma-target",
            "2020",
            "--profile",
            "release-size",
            "--modules",
            "esm",
            "--runtime=external",
            "--shim-module",
            "./runtime.mjs",
            "--dts",
            "--source-map",
            "--test-main",
            "my_crate",
        ]);
        let plan = parse_link_args(&args).expect("parse --link args");
        assert_eq!(plan.output, Some(PathBuf::from("dist/app.mjs")));
        assert_eq!(
            plan.objects,
            vec![PathBuf::from("a.o"), PathBuf::from("b.o")]
        );
        assert_eq!(plan.rlibs, vec![PathBuf::from("libcore.rlib")]);
        assert_eq!(plan.opts.roots(), &["boot".to_owned()]);
        assert_eq!(
            plan.opts.chunks(),
            &[(ChunkName::parse("app").unwrap(), "boot".to_owned())]
        );
        assert_eq!(plan.opts.shared_chunk().as_str(), "common");
        // Explicit `--opt off`, `--minify locals`, and `--ecma-target 2020` override `--profile release-size`.
        assert_eq!(plan.opts.profile(), Some(Profile::ReleaseSize));
        assert_eq!(plan.opts.optimizer_mode(), OptimizerMode::Off);
        assert_eq!(plan.opts.minify(), MinifyMode::Locals);
        assert_eq!(plan.opts.ecma_target(), EcmaTarget::Es2020);
        assert!(!plan.opts.comments());
        assert_eq!(plan.opts.runtime_mode(), RuntimeMode::External);
        assert_eq!(plan.opts.runtime().shim_module(), Some("./runtime.mjs"));
        assert!(plan.opts.dts());
        assert!(plan.opts.source_map());
        assert_eq!(plan.test_main_crate.as_deref(), Some("my_crate"));
    }

    #[test]
    fn parse_link_args_rejects_invalid_and_incomplete_invocations() {
        assert!(parse_link_args(&strs(&["--obj", "a.o"])).is_err());
        assert!(parse_link_args(&strs(&["--out", "a.mjs"])).is_err());
        assert!(
            parse_link_args(&strs(&["--out", "a.mjs", "--obj", "a.o", "--opt", "yes"])).is_err()
        );
        assert!(parse_link_args(&strs(&[
            "--out", "a.mjs", "--obj", "a.o", "--minify", "max"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&[
            "--out",
            "a.mjs",
            "--obj",
            "a.o",
            "--modules",
            "cjs"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&[
            "--out",
            "a.mjs",
            "--obj",
            "a.o",
            "--runtime",
            "bad"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&[
            "--out",
            "a.mjs",
            "--obj",
            "a.o",
            "--modules",
            "script",
            "--chunk",
            "app:boot"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&[
            "--out",
            "a.mjs",
            "--obj",
            "a.o",
            "--modules",
            "esm",
            "--chunk",
            "app:boot",
            "--chunk",
            "app:other"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&[
            "--out",
            "a.mjs",
            "--obj",
            "a.o",
            "--ecma-target",
            "2021"
        ]))
        .is_err());
        assert!(parse_link_args(&strs(&["--out", "a.mjs", "--obj", "a.o", "--bogus"])).is_err());
    }

    #[test]
    fn parse_link_args_relinks_cached_object_across_profiles() {
        let dir = temp_dir("relink_profiles");
        let obj_path = dir.join("cached.o");
        let dev_out = dir.join("dev.js");
        let rel_out = dir.join("rel.mjs");

        let helper_sym = "demo$add_one$h0000000000000003";
        let items = [
            const_fn_item(helper_sym, 7, Linkage::internal(), "demo::add_one"),
            call_fn_item(
                "entry",
                helper_sym,
                Linkage::exported("entry".into()),
                "demo::entry",
            ),
        ];
        write_test_object(&obj_path, "demo", &items);

        let dev_plan = parse_link_args(&strs(&[
            "--out",
            dev_out.to_str().unwrap(),
            "--obj",
            obj_path.to_str().unwrap(),
            "--modules",
            "esm",
            "--runtime",
            "none",
            "--opt",
            "off",
            "--minify",
            "off",
        ]))
        .expect("parse dev link args");
        let dev_res = link_plan(&dev_plan);
        assert!(dev_res.is_ok());
        let dev_js = fs::read_to_string(&dev_out).expect("read dev output");
        assert!(dev_js.contains(helper_sym));
        assert!(dev_js.contains("export { entry };"));

        let rel_plan = parse_link_args(&strs(&[
            "--out",
            rel_out.to_str().unwrap(),
            "--obj",
            obj_path.to_str().unwrap(),
            "--modules",
            "esm",
            "--runtime",
            "inline",
            "--opt",
            "on",
            "--minify",
            "on",
            "--dts",
            "--source-map",
        ]))
        .expect("parse release link args");
        let rel_res = link_plan(&rel_plan);
        assert!(rel_res.is_ok());
        let rel_js = fs::read_to_string(&rel_out).expect("read release output");
        assert!(!rel_js.contains(helper_sym), "helper should be minified");
        assert!(rel_js.contains("export{entry};"));
        assert!(dir.join("rel.d.mts").is_file());
        assert!(dir.join("rel.mjs.map").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_manifest_args_accepts_test_main_before_or_after_manifest() {
        let plain = parse_manifest_args(&strs(&["--manifest", "m.bin"])).unwrap();
        assert_eq!(
            plain,
            ManifestCliArgs {
                manifest: PathBuf::from("m.bin"),
                test_main: None,
                assert_zero_witness_failures: None,
                rsc_split: None,
                rsc_client_specifiers: Vec::new(),
            }
        );

        let after =
            parse_manifest_args(&strs(&["--manifest", "m.bin", "--test-main", "shared"])).unwrap();
        let before =
            parse_manifest_args(&strs(&["--test-main", "shared", "--manifest", "m.bin"])).unwrap();
        let inline =
            parse_manifest_args(&strs(&["--test-main=shared", "--manifest=m.bin"])).unwrap();
        let expected = ManifestCliArgs {
            manifest: PathBuf::from("m.bin"),
            test_main: Some("shared".to_owned()),
            assert_zero_witness_failures: None,
            rsc_split: None,
            rsc_client_specifiers: Vec::new(),
        };
        assert_eq!(after, expected);
        assert_eq!(before, expected);
        assert_eq!(inline, expected);

        let strict_on = parse_manifest_args(&strs(&[
            "--manifest",
            "m.bin",
            "--assert-zero-witness-failures",
        ]))
        .unwrap();
        assert_eq!(strict_on.assert_zero_witness_failures, Some(true));

        let strict_off = parse_manifest_args(&strs(&[
            "--manifest",
            "m.bin",
            "--no-assert-zero-witness-failures",
        ]))
        .unwrap();
        assert_eq!(strict_off.assert_zero_witness_failures, Some(false));

        let link_strict = parse_link_args(&strs(&[
            "--out",
            "out.mjs",
            "--obj",
            "a.o",
            "--assert-zero-witness-failures",
        ]))
        .unwrap();
        assert_eq!(link_strict.assert_zero_witness_failures, Some(true));

        let link_non_strict = parse_link_args(&strs(&[
            "--out",
            "out.mjs",
            "--obj",
            "a.o",
            "--no-assert-zero-witness-failures",
        ]))
        .unwrap();
        assert_eq!(link_non_strict.assert_zero_witness_failures, Some(false));

        assert!(parse_manifest_args(&strs(&["--test-main", "shared"])).is_err());
        assert!(parse_manifest_args(&strs(&["--manifest", "a", "--manifest", "b"])).is_err());
        assert!(parse_manifest_args(&strs(&["--manifest", "a", "--unknown"])).is_err());

        let rsc_on = parse_manifest_args(&strs(&["--manifest", "m.bin", "--rsc-split"])).unwrap();
        assert_eq!(rsc_on.rsc_split, Some(true));
        let rsc_inline =
            parse_manifest_args(&strs(&["--manifest", "m.bin", "--rsc-split=off"])).unwrap();
        assert_eq!(rsc_inline.rsc_split, Some(false));
        let rsc_no =
            parse_manifest_args(&strs(&["--manifest", "m.bin", "--no-rsc-split"])).unwrap();
        assert_eq!(rsc_no.rsc_split, Some(false));

        let link_rsc = parse_link_args(&strs(&[
            "--out",
            "out.mjs",
            "--obj",
            "a.o",
            "--chunk-ext",
            "mjs",
            "--rsc-split",
        ]))
        .unwrap();
        assert!(link_rsc.rsc_split);
        assert_eq!(link_rsc.opts.chunk_ext(), ChunkExt::Mjs);

        let link_no_rsc = parse_link_args(&strs(&[
            "--out",
            "out.mjs",
            "--obj",
            "a.o",
            "--no-rsc-split",
        ]))
        .unwrap();
        assert!(!link_no_rsc.rsc_split);

        let rsc_specs = parse_manifest_args(&strs(&[
            "--manifest",
            "m.bin",
            "--rsc-split",
            "--rsc-client-specifier",
            "./store.ts",
            "--rsc-client-specifier=@/context",
        ]))
        .unwrap();
        assert_eq!(
            rsc_specs.rsc_client_specifiers,
            vec!["./store.ts".to_owned(), "@/context".to_owned()]
        );

        let link_specs = parse_link_args(&strs(&[
            "--out",
            "out.mjs",
            "--obj",
            "a.o",
            "--rsc-split",
            "--rsc-client-specifier",
            "./client.mjs",
        ]))
        .unwrap();
        assert_eq!(
            link_specs.rsc_client_specifiers,
            vec!["./client.mjs".to_owned()]
        );
    }

    #[test]
    fn link_plan_test_main_handles_plain_main_and_script_mode_cleanly() {
        let dir = temp_dir("test_main_edge_cases");
        let plain_obj = dir.join("plain.o");
        let esm_out = dir.join("plain.mjs");

        let plain_items = [const_fn_item("main", 123, Linkage::internal(), "main")];
        write_test_object(&plain_obj, "plain", &plain_items);

        let esm_opts = Opts::default().with_runtime(RuntimeDelivery::None);
        let esm_res = link_plan(
            &LinkPlan::new()
                .object(&plain_obj)
                .output(&esm_out)
                .opts(esm_opts)
                .test_main_crate("plain"),
        );
        assert!(esm_res.is_ok());
        assert_eq!(esm_res.test_main_symbol.as_deref(), Some("main"));
        let esm_js = fs::read_to_string(&esm_out).unwrap();
        assert!(esm_js.contains("export { main };"));
        assert!(
            !esm_js.contains("export function main() { return main(); }"),
            "plain `main` must not emit self-recursive wrapper:\n{esm_js}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
