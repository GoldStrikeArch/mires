//! `cargo mires test` implementation: compile Rust test targets to JS, execute
//! them in Node.js, and optionally diff every test outcome against native `cargo test`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::Deserialize;

use crate::cli::{
    CfgSpec, DiffMode, EcmaTarget, PackageScope, PanicFmt, PanicMode, Profile, ProfileSelection,
    TestCliOptions, TestJsRuntime,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata;
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::util::{append_ext, fingerprint, target_rustflags_env_name};
use crate::wrapper::{self, CodegenConfig, WrapperConfig, WrapperMode};

/// Environment variable enabling/configuring the read-only fixture filesystem in `cargo mires test`.
pub const ENV_FIXTURE_FS: &str = "MIRES_FIXTURE_FS";

/// Maximum serialized `MIRES_TEST_ENV` JSON byte size passed via a single environment variable
/// (staying safely under Windows's 32 KiB per-variable limit; the runner also seeds from
/// `process.env` directly so all user variables remain available even on huge CI environments).
const MAX_SERIALIZED_TEST_ENV_BYTES: usize = 24_000;

/// JavaScript ESM test runner invoked by Node.js, Bun, or Deno for each compiled test binary.
const NODE_TEST_RUNNER_JS: &str = concat!(
    "import fs from 'node:fs';\n",
    "import { createRequire } from 'node:module';\n",
    "import path from 'node:path';\n",
    "import process from 'node:process';\n",
    "import { pathToFileURL } from 'node:url';\n",
    include_str!("rofs_provider.js"),
    r#"
const INTERNAL_ENV_EXACT = new Set([
  'MIRES_TEST_ARGS',
  'MIRES_TEST_ENV',
  'MIRES_TEST_MODULE',
  'MIRES_TEST_MANIFEST_DIR',
  'MIRES_TEST_DOM',
  'MIRES_TEST_DOM_DIR',
  'MIRES_ROFS_ROOTS',
  'MIRES_RUSTC_WRAPPER',
  'MIRES_LINK_WRAPPER',
  'MIRES_DAEMON_SOCK',
  'RUSTC_WRAPPER',
  'RUSTC_WORKSPACE_WRAPPER',
]);

function isInternalHarnessEnv(key) {
  return INTERNAL_ENV_EXACT.has(key) || key.startsWith('MIRES_WRAPPER_');
}

function buildTestEnv() {
  const out = Object.create(null);
  for (const [k, v] of Object.entries(process.env)) {
    if (typeof v === 'string' && !isInternalHarnessEnv(k)) {
      out[k] = v;
    }
  }
  if (process.env.MIRES_TEST_ENV) {
    const parsed = JSON.parse(process.env.MIRES_TEST_ENV);
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === 'string') {
        out[k] = v;
      }
    }
  }
  if (process.env.MIRES_TEST_MANIFEST_DIR) {
    out.CARGO_MANIFEST_DIR = process.env.MIRES_TEST_MANIFEST_DIR;
  }
  return Object.freeze(out);
}

function installGlobalProp(key, value) {
  if (value === undefined) return;
  try {
    Object.defineProperty(globalThis, key, {
      value,
      configurable: true,
      writable: true,
    });
  } catch {
    try {
      globalThis[key] = value;
    } catch {}
  }
}

function installWindowGlobals(win) {
  const keys = [
    'document', 'navigator', 'location', 'history', 'localStorage', 'sessionStorage',
    'HTMLElement', 'SVGElement', 'Element', 'Node', 'Text', 'Comment', 'DocumentFragment',
    'Document', 'Event', 'CustomEvent', 'MouseEvent', 'KeyboardEvent', 'InputEvent',
    'FocusEvent', 'EventTarget', 'MutationObserver', 'DOMParser', 'XMLSerializer',
    'getComputedStyle', 'requestAnimationFrame', 'cancelAnimationFrame', 'NodeFilter',
    'Range', 'Selection', 'HTMLInputElement', 'HTMLButtonElement', 'HTMLFormElement',
    'HTMLDivElement', 'HTMLSpanElement', 'HTMLAnchorElement', 'HTMLCanvasElement',
  ];
  installGlobalProp('window', win);
  installGlobalProp('self', win);
  for (const key of keys) {
    if (key in win && win[key] !== undefined) {
      installGlobalProp(key, win[key]);
    }
  }
  if (typeof globalThis.requestAnimationFrame !== 'function') {
    installGlobalProp('requestAnimationFrame', (cb) => setTimeout(() => cb(Date.now()), 16));
  }
  if (typeof globalThis.cancelAnimationFrame !== 'function') {
    installGlobalProp('cancelAnimationFrame', (id) => clearTimeout(id));
  }
}

async function resolveOptionalPackage(pkgName, startDir) {
  let dir = path.resolve(startDir || process.cwd());
  while (true) {
    try {
      const req = createRequire(path.join(dir, 'package.json'));
      const resolved = req.resolve(pkgName);
      return await import(pathToFileURL(resolved).href);
    } catch {}
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  try {
    return await import(pkgName);
  } catch {
    return null;
  }
}

async function setupDomEnvironment(startDir) {
  const happyDom = await resolveOptionalPackage('happy-dom', startDir);
  if (happyDom) {
    const WindowCtor = happyDom.Window ?? happyDom.default?.Window;
    if (typeof WindowCtor === 'function') {
      const win = new WindowCtor({ url: 'http://localhost/' });
      installWindowGlobals(win);
      return;
    }
  }
  const jsdomMod = await resolveOptionalPackage('jsdom', startDir);
  if (jsdomMod) {
    const JSDOM = jsdomMod.JSDOM ?? jsdomMod.default?.JSDOM;
    if (typeof JSDOM === 'function') {
      const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost/' });
      installWindowGlobals(dom.window);
      return;
    }
  }
  console.error(
    'cargo-mires test --dom: could not find `happy-dom` or `jsdom` in `node_modules/`.\n' +
    'Install one of them to run DOM / React tests:\n' +
    '  npm install -D happy-dom\n' +
    '(or: npm install -D jsdom)'
  );
  process.exit(2);
}

globalThis.__mires_test_args = process.env.MIRES_TEST_ARGS ?? '';
globalThis.__mires_test_env = buildTestEnv();
if (process.env.MIRES_ROFS_ROOTS) {
  const roots = JSON.parse(process.env.MIRES_ROFS_ROOTS);
  if (Array.isArray(roots) && roots.length > 0) {
    globalThis.__mires_rofs = createRoFs(fs, path, roots, globalThis.__mires_test_env || null);
  }
}
if (process.env.MIRES_TEST_DOM === '1') {
  await setupDomEnvironment(process.env.MIRES_TEST_DOM_DIR || process.cwd());
}
const targetModule = process.env.MIRES_TEST_MODULE || process.argv[2] || process.argv[1];
if (!targetModule) {
  console.error('cargo-mires test: missing compiled test module path');
  process.exit(2);
}
const mod = await import(pathToFileURL(targetModule).href);
if (typeof mod.main !== 'function') {
  console.error('cargo-mires test: compiled test module does not export `main()`');
  process.exit(2);
}
const mainRet = await mod.main();
if (mainRet && typeof mainRet.then === 'function') {
  await mainRet;
}
let prevPromise = null;
while (true) {
  const next = globalThis.__mires_test_promise;
  if (next && typeof next.then === 'function' && next !== prevPromise) {
    prevPromise = next;
    await next;
    continue;
  }
  const pending = globalThis.__mires_test_pending_promise;
  if (pending && typeof pending.then === 'function') {
    globalThis.__mires_test_pending_promise = null;
    await pending;
    continue;
  }
  if (Array.isArray(globalThis.__mires_test_pending_promises) && globalThis.__mires_test_pending_promises.length > 0) {
    const batch = globalThis.__mires_test_pending_promises.splice(0);
    await Promise.all(batch);
    continue;
  }
  break;
}
if (typeof globalThis.__mires_test_exit_code === 'number' && globalThis.__mires_test_exit_code !== 0) {
  process.exitCode = globalThis.__mires_test_exit_code;
}
"#,
);

#[derive(Debug, Deserialize)]
struct CargoTestMessage {
    reason: String,
    #[serde(default)]
    package_id: String,
    #[serde(default)]
    manifest_path: Option<PathBuf>,
    #[serde(default)]
    target: Option<CargoTestTarget>,
    #[serde(default)]
    profile: Option<CargoTestProfile>,
    #[serde(default)]
    executable: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoTestTarget {
    name: String,
    #[serde(default)]
    kind: Vec<String>,
    #[serde(default)]
    src_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoTestProfile {
    #[serde(default)]
    test: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CompiledTestBinary {
    package_id: String,
    manifest_path: Option<PathBuf>,
    target_name: String,
    target_kind: String,
    src_path: Option<PathBuf>,
    executable: PathBuf,
}

/// Outcome of one individual test case reported by `libtest` or `mires-test`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TestOutcome {
    Ok,
    Failed,
    Ignored,
}

impl TestOutcome {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Failed => "FAILED",
            Self::Ignored => "ignored",
        }
    }
}

/// Unique key identifying a single test case across multi-binary test runs.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TestKey {
    pub binary: String,
    pub test: String,
}

impl TestKey {
    /// Construct a [`TestKey`] from a normalized binary name and test path.
    pub fn new(binary: impl Into<String>, test: impl Into<String>) -> Self {
        Self {
            binary: binary.into(),
            test: test.into(),
        }
    }
}

impl fmt::Display for TestKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}::{}", self.binary, self.test)
    }
}

/// Parsed test results for a single test run (native or Mires).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ParsedTestRun {
    /// Map from [`TestKey`] to outcome.
    pub outcomes: BTreeMap<TestKey, TestOutcome>,
    /// Per-test captured stdout keyed by [`TestKey`].
    pub test_stdout: BTreeMap<TestKey, String>,
    /// Tests marked `#[should_panic]` (whose native `--show-output` block includes
    /// platform-specific panic-hook stderr with OS thread IDs).
    pub should_panic: BTreeSet<TestKey>,
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub filtered_out: usize,
}

/// Outcome of executing a full native or Mires test suite.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TestRunResult {
    pub run: ParsedTestRun,
    pub succeeded: bool,
}

/// Whether differential verification also compares captured per-test stdout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StdoutComparison {
    Ignore,
    Exact,
}

/// Execute `cargo mires test`.
pub fn run_test(opts: &TestCliOptions) -> Result<()> {
    let started = Instant::now();
    if !opts.fixture_fs.is_empty() {
        let cwd = env::current_dir()
            .map_err(|err| io_err("failed to determine current working directory", err))?;
        let _ = resolve_fixture_roots(&opts.fixture_fs, None, None, &cwd)?;
    }
    let settings = resolve_test_settings(opts)?;
    let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile: settings.profile,
        panic: settings.panic,
        panic_fmt: settings.panic_fmt,
        rust_opt_level: None,
        clean: false,
        verbose: opts.verbose,
    })?;

    let binaries = compile_mires_tests(opts, &toolchain, &settings)?;

    if opts.no_run {
        println!(
            "Compiled {} test target(s) for `{}` (profile={}) in {:.2}s:",
            binaries.len(),
            toolchain.target.name(),
            settings.profile,
            started.elapsed().as_secs_f64()
        );
        for bin in &binaries {
            println!("  {} ({})", bin.target_name, bin.executable.display());
        }
        return Ok(());
    }

    if binaries.is_empty() {
        println!("running 0 tests");
        println!();
        println!("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out");
        return Ok(());
    }

    let mires_res = execute_mires_binaries(opts, &binaries)?;

    match opts.diff_mode {
        DiffMode::None => {}
        DiffMode::Outcomes => {
            let native_res = execute_native_tests(opts, &toolchain.channel, settings.profile)?;
            verify_differential_parity(&native_res, &mires_res, StdoutComparison::Ignore)?;
        }
        DiffMode::OutcomesAndStdout => {
            let native_res = execute_native_tests(opts, &toolchain.channel, settings.profile)?;
            verify_differential_parity(&native_res, &mires_res, StdoutComparison::Exact)?;
        }
    }

    if !mires_res.succeeded {
        return Err(MiresError::Build(format!(
            "test failed ({} passed, {} failed, {} ignored)",
            mires_res.run.passed, mires_res.run.failed, mires_res.run.ignored
        )));
    }

    Ok(())
}

struct ResolvedTestSettings {
    profile: Profile,
    ecma_target: EcmaTarget,
    panic: PanicMode,
    panic_fmt: PanicFmt,
    meta_cfgs: Vec<CfgSpec>,
}

fn resolve_test_settings(opts: &TestCliOptions) -> Result<ResolvedTestSettings> {
    let (meta_profile, meta_ecma_target, meta_cfgs) = match &opts.scope {
        PackageScope::Workspace => {
            let members =
                metadata::try_load_workspace_member_metadata(opts.manifest_path.as_deref())?;
            merge_workspace_test_metadata(&members)
        }
        PackageScope::Default | PackageScope::Package(_) => {
            let meta = metadata::try_load_sysroot_metadata(
                opts.manifest_path.as_deref(),
                opts.scope.package_name(),
            )?;
            let meta_profile = meta.as_ref().and_then(|m| m.profile);
            let meta_ecma_target = meta.as_ref().and_then(|m| m.ecma_target);
            let meta_cfgs = meta.map(|m| m.cfgs).unwrap_or_default();
            (meta_profile, meta_ecma_target, meta_cfgs)
        }
    };

    let profile = match opts.profile {
        Some(ProfileSelection::Explicit { profile, .. }) => profile,
        Some(ProfileSelection::Release) => match meta_profile {
            Some(p) if p.is_release() => p,
            _ => Profile::ReleaseSpeed,
        },
        None => Profile::Dev,
    };

    let ecma_target = opts
        .ecma_target
        .or(meta_ecma_target)
        .unwrap_or_else(|| EcmaTarget::default_for_profile(profile));
    // Tests always default to `PanicMode::Unwind` even if `[package.metadata.mires]` sets
    // `panic = "abort"` for production builds, so `#[should_panic]` tests are never silently
    // broken unless `--panic abort` is explicitly passed on the CLI.
    let panic = opts.panic.unwrap_or(PanicMode::Unwind);
    // Test runs always default to `full` panic formatting (even with `--release`) so
    // `#[should_panic(expected = "...")]` assertions work unless `--panic-fmt minimal`
    // is explicitly requested on the CLI.
    let panic_fmt = opts.panic_fmt.unwrap_or(PanicFmt::Full);
    let combined_cfgs = metadata::merge_cfgs(&meta_cfgs, &opts.cfgs);
    Ok(ResolvedTestSettings {
        profile,
        ecma_target,
        panic,
        panic_fmt,
        meta_cfgs: combined_cfgs,
    })
}

fn merge_workspace_test_metadata(
    members: &[(String, metadata::MiresMetadata)],
) -> (Option<Profile>, Option<EcmaTarget>, Vec<CfgSpec>) {
    let mut release_profile: Option<Profile> = None;
    let mut ecma_target: Option<EcmaTarget> = None;
    let mut cfgs: Vec<CfgSpec> = Vec::new();
    let mut seen_cfgs: BTreeSet<String> = BTreeSet::new();

    for (_, meta) in members {
        if release_profile.is_none() {
            if let Some(p) = meta.profile.filter(|p| p.is_release()) {
                release_profile = Some(p);
            }
        }
        if let Some(target) = meta.ecma_target {
            ecma_target = Some(match ecma_target {
                None => target,
                Some(prev) => most_conservative_ecma_target(prev, target),
            });
        }
        for cfg in &meta.cfgs {
            let rendered = cfg.to_string();
            if seen_cfgs.insert(rendered) {
                cfgs.push(cfg.clone());
            }
        }
    }

    (release_profile, ecma_target, cfgs)
}

const fn ecma_target_rank(target: EcmaTarget) -> u8 {
    match target {
        EcmaTarget::Es2018 => 0,
        EcmaTarget::Es2020 => 1,
        EcmaTarget::Latest => 2,
    }
}

const fn most_conservative_ecma_target(a: EcmaTarget, b: EcmaTarget) -> EcmaTarget {
    if ecma_target_rank(a) <= ecma_target_rank(b) {
        a
    } else {
        b
    }
}

fn compute_test_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    link_args: &[&str],
    cfgs: &[CfgSpec],
    link_env_overrides: &[(String, String)],
    codegen_units: u32,
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let link_joined = link_args.join("\n");
    let cfgs_joined: String = cfgs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(9 + link_env_overrides.len());
    parts.push(toolchain.dylib_sha256.as_str().to_owned());
    parts.push(toolchain.mires_link_sha256.as_str().to_owned());
    parts.push(sysroot.into_owned());
    parts.push(panic.as_str().to_owned());
    parts.push(emit_joined);
    parts.push(link_joined);
    parts.push(cfgs_joined);
    parts.push(format!("cgu={codegen_units}"));
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    parts.push("mode=test".to_owned());
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}

fn resolve_test_target_dir(opts: &TestCliOptions) -> Option<PathBuf> {
    if let Some(dir) = &opts.target_dir {
        return Some(dir.clone());
    }
    if let Some(dir) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(path) = &opts.manifest_path {
        cmd.arg("--manifest-path").arg(path);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    #[derive(Deserialize)]
    struct TargetDirOnly {
        target_directory: PathBuf,
    }
    serde_json::from_slice::<TargetDirOnly>(&output.stdout)
        .ok()
        .map(|meta| meta.target_directory)
}

fn compile_mires_tests(
    opts: &TestCliOptions,
    toolchain: &ToolchainInfo,
    settings: &ResolvedTestSettings,
) -> Result<Vec<CompiledTestBinary>> {
    let profile = settings.profile;
    let panic = settings.panic;
    let meta_cfgs = &settings.meta_cfgs;
    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let emit_args = vec![format!("js-profile={}", profile.as_str())];
    let link_args = [
        "js-modules=esm",
        "js-runtime=inline",
        "js-dts=off",
        "js-source-map=on",
        settings.ecma_target.backend_arg(),
    ];

    let rustflags_env = target_rustflags_env_name(toolchain.target.name());
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = crate::build::effective_cfgs(
        meta_cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let codegen_units = crate::build::resolve_codegen_units(profile);
    let link_env_overrides = crate::build::collect_link_env_overrides();
    let build_fp = compute_test_build_fp(
        toolchain,
        panic,
        &emit_args,
        &link_args,
        &effective,
        &link_env_overrides,
        codegen_units,
    );

    let target_rustflags = crate::build::build_target_rustflags(
        existing_rustflags.as_deref(),
        Some(&build_fp),
        &effective,
    );

    let dev_checks = !profile.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Test {
            codegen: CodegenConfig {
                backend: toolchain.dylib_path.clone(),
                producer: toolchain.dylib_sha256.clone(),
                overflow_checks: dev_checks,
                debug_assertions: dev_checks,
                codegen_units,
                emit_args,
                link_args: link_args.iter().map(|s| (*s).to_owned()).collect(),
                mires_link: toolchain.mires_link_path.clone(),
            },
        },
        target: toolchain.target.clone(),
        sysroot: toolchain.sysroot_dir.clone(),
        panic,
        cfgs: effective,
        verbose: opts.verbose,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("test");
    if toolchain.target.is_json() {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--no-run")
        .arg("--target")
        .arg(toolchain.target.rustc_arg().as_ref())
        .arg("--message-format=json-render-diagnostics");

    append_test_cargo_flags(&mut cmd, opts, profile.is_release());

    cmd.env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTC_WRAPPER", &wrapper_exe)
        .env(&rustflags_env, &target_rustflags)
        .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
        .env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let cache_target_dir = if env::var_os(crate::build::ENV_CACHE_DIR).is_none()
        && env::var_os(crate::build::ENV_CACHE_DISABLE).as_deref() != Some(OsStr::new("1"))
    {
        resolve_test_target_dir(opts)
    } else {
        None
    };
    crate::build::apply_default_cargo_env(&mut cmd, profile, cache_target_dir.as_deref());

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to invoke `cargo test --no-run`", err))?;

    if !output.status.success() {
        return Err(command_failed(
            "cargo test --no-run",
            format!("exited with {}", output.status),
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(extract_test_binaries(&stdout))
}

fn append_test_cargo_flags(cmd: &mut Command, opts: &TestCliOptions, release: bool) {
    if let Some(manifest) = &opts.manifest_path {
        cmd.arg("--manifest-path").arg(manifest);
    }
    match &opts.scope {
        PackageScope::Default => {}
        PackageScope::Workspace => {
            cmd.arg("--workspace");
        }
        PackageScope::Package(pkg) => {
            cmd.arg("-p").arg(pkg);
        }
    }
    if release {
        cmd.arg("--release");
    }
    if let Some(target_dir) = &opts.target_dir {
        cmd.arg("--target-dir").arg(target_dir);
    }
    if opts.no_default_features {
        cmd.arg("--no-default-features");
    }
    if opts.all_features {
        cmd.arg("--all-features");
    }
    for feat in &opts.features {
        cmd.arg("--features").arg(feat);
    }
    if opts.targets.lib {
        cmd.arg("--lib");
    }
    if opts.targets.tests {
        cmd.arg("--tests");
    }
    for name in &opts.targets.test_names {
        cmd.arg("--test").arg(name);
    }
    if opts.targets.bins {
        cmd.arg("--bins");
    }
    for name in &opts.targets.bin_names {
        cmd.arg("--bin").arg(name);
    }
}

fn extract_test_binaries(stdout: &str) -> Vec<CompiledTestBinary> {
    let mut binaries = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<CargoTestMessage>(trimmed) else {
            continue;
        };
        if msg.reason != "compiler-artifact" {
            continue;
        }
        let is_test = msg.profile.as_ref().is_some_and(|p| p.test);
        let Some(executable) = msg.executable else {
            continue;
        };
        if !is_test {
            continue;
        }
        let (target_name, target_kind, src_path) = match msg.target {
            Some(t) => (
                t.name,
                t.kind.first().cloned().unwrap_or_else(|| "test".to_owned()),
                t.src_path,
            ),
            None => ("test".to_owned(), "test".to_owned(), None),
        };
        binaries.push(CompiledTestBinary {
            package_id: msg.package_id,
            manifest_path: msg.manifest_path,
            target_name,
            target_kind,
            src_path,
            executable,
        });
    }
    binaries
}

fn resolve_fixture_roots(
    cli_dirs: &[PathBuf],
    env_val: Option<&OsStr>,
    manifest_dir: Option<&Path>,
    cwd: &Path,
) -> Result<Vec<PathBuf>> {
    let raw_candidates: Vec<PathBuf> = if !cli_dirs.is_empty() {
        cli_dirs.to_vec()
    } else if let Some(val) = env_val {
        let as_str = val.to_string_lossy();
        let trimmed = as_str.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
        {
            Vec::new()
        } else if trimmed.eq_ignore_ascii_case("1")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("on")
        {
            vec![manifest_dir.unwrap_or(cwd).to_path_buf()]
        } else {
            env::split_paths(val)
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        }
    } else {
        Vec::new()
    };

    let mut roots = Vec::with_capacity(raw_candidates.len());
    for dir in raw_candidates {
        let resolved = if dir.is_absolute() {
            dir
        } else {
            cwd.join(dir)
        };
        let meta = fs::metadata(&resolved).map_err(|err| {
            MiresError::Cli(format!(
                "invalid `--fixture-fs` directory `{}`: {err}",
                resolved.display()
            ))
        })?;
        if !meta.is_dir() {
            return Err(MiresError::Cli(format!(
                "invalid `--fixture-fs` path `{}`: expected a directory",
                resolved.display()
            )));
        }
        if !roots.contains(&resolved) {
            roots.push(resolved);
        }
    }
    Ok(roots)
}

fn virtual_path_string(path: &Path) -> String {
    let s = path.to_string_lossy();
    if cfg!(windows) {
        s.replace('\\', "/")
    } else {
        s.into_owned()
    }
}

fn is_internal_harness_env_key(key: &str) -> bool {
    key.starts_with("MIRES_WRAPPER_")
        || matches!(
            key,
            "MIRES_TEST_ARGS"
                | "MIRES_TEST_ENV"
                | "MIRES_TEST_MODULE"
                | "MIRES_TEST_MANIFEST_DIR"
                | "MIRES_TEST_DOM"
                | "MIRES_TEST_DOM_DIR"
                | "MIRES_ROFS_ROOTS"
                | "MIRES_RUSTC_WRAPPER"
                | "MIRES_LINK_WRAPPER"
                | "MIRES_DAEMON_SOCK"
                | "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
        )
}

fn collect_forwarded_test_env<I>(
    manifest_dir: Option<&Path>,
    host_vars: I,
) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (String, String)>,
{
    let mut out = BTreeMap::new();
    for (k, v) in host_vars {
        if !is_internal_harness_env_key(&k) {
            out.insert(k, v);
        }
    }
    if let Some(dir) = manifest_dir {
        out.insert("CARGO_MANIFEST_DIR".to_owned(), virtual_path_string(dir));
    }
    out
}

fn build_test_runtime_command(
    runtime: TestJsRuntime,
    mjs_path: &Path,
    staged_runner: Option<&Path>,
) -> Command {
    match runtime {
        TestJsRuntime::Node => {
            let mut cmd = Command::new("node");
            cmd.arg("--enable-source-maps")
                .arg("--input-type=module")
                .arg("-e")
                .arg(NODE_TEST_RUNNER_JS)
                .arg(mjs_path);
            cmd
        }
        TestJsRuntime::Bun => {
            let runner = staged_runner
                .expect("invariant: bun runtime requires a staged runner `.mjs` script");
            let mut cmd = Command::new("bun");
            cmd.arg("run").arg(runner).arg(mjs_path);
            cmd
        }
        TestJsRuntime::Deno => {
            let runner = staged_runner
                .expect("invariant: deno runtime requires a staged runner `.mjs` script");
            let mut cmd = Command::new("deno");
            cmd.arg("run")
                .arg("--allow-read")
                .arg("--allow-env")
                .arg("--allow-sys")
                .arg("--no-prompt")
                .arg(runner)
                .arg(mjs_path);
            cmd
        }
    }
}

fn runtime_missing_hint(runtime: TestJsRuntime) -> &'static str {
    match runtime {
        TestJsRuntime::Node => "Node.js (`node`) — install Node.js 20+ in PATH",
        TestJsRuntime::Bun => "Bun (`bun`) — install from https://bun.sh/ or pass `--runtime node`",
        TestJsRuntime::Deno => {
            "Deno (`deno`) — install from https://deno.com/ or pass `--runtime node`"
        }
    }
}

fn stage_runner_script(mjs_path: &Path) -> Result<PathBuf> {
    let runner_path = append_ext(mjs_path, ".runner.mjs");
    fs::write(&runner_path, NODE_TEST_RUNNER_JS.as_bytes()).map_err(|err| {
        io_err(
            format!("failed to stage JS test runner `{}`", runner_path.display()),
            err,
        )
    })?;
    Ok(runner_path)
}

fn resolve_binary_manifest_dir(
    opts: &TestCliOptions,
    bin: &CompiledTestBinary,
    cwd: &Path,
) -> PathBuf {
    let raw = bin
        .manifest_path
        .as_deref()
        .and_then(Path::parent)
        .or_else(|| opts.manifest_path.as_deref().and_then(Path::parent));
    match raw {
        Some(dir) if dir.as_os_str().is_empty() => cwd.to_path_buf(),
        Some(dir) if dir.is_absolute() => dir.to_path_buf(),
        Some(dir) => cwd.join(dir),
        None => cwd.to_path_buf(),
    }
}

fn execute_mires_binaries(
    opts: &TestCliOptions,
    binaries: &[CompiledTestBinary],
) -> Result<TestRunResult> {
    let cwd = env::current_dir()
        .map_err(|err| io_err("failed to determine current working directory", err))?;
    let fixture_env = env::var_os(ENV_FIXTURE_FS);

    let mut combined_args: Vec<String> = Vec::new();
    combined_args.extend(opts.filters.iter().cloned());
    combined_args.extend(opts.harness_args.iter().cloned());
    let encoded_args = combined_args.join("\u{001f}");

    let mut aggregate = ParsedTestRun::default();
    let mut all_ok = true;

    for bin in binaries {
        let mjs_path = stage_mjs_module(&bin.executable)?;
        let label = format_binary_banner(bin);
        println!("     Running {label} ({})", mjs_path.display());

        let manifest_dir = resolve_binary_manifest_dir(opts, bin, &cwd);
        let fixture_roots = resolve_fixture_roots(
            &opts.fixture_fs,
            fixture_env.as_deref(),
            Some(&manifest_dir),
            &cwd,
        )?;
        let forwarded_env = collect_forwarded_test_env(Some(&manifest_dir), env::vars());
        let env_json = serde_json::to_string(&forwarded_env)
            .map_err(|err| MiresError::Build(format!("failed to encode MIRES_TEST_ENV: {err}")))?;

        let staged_runner = match opts.runtime {
            TestJsRuntime::Node => None,
            TestJsRuntime::Bun | TestJsRuntime::Deno => Some(stage_runner_script(&mjs_path)?),
        };
        let mut cmd = build_test_runtime_command(opts.runtime, &mjs_path, staged_runner.as_deref());
        cmd.env("MIRES_TEST_ARGS", &encoded_args)
            .env("MIRES_TEST_MODULE", &mjs_path)
            .env(
                "MIRES_TEST_MANIFEST_DIR",
                virtual_path_string(&manifest_dir),
            );

        if env_json.len() <= MAX_SERIALIZED_TEST_ENV_BYTES {
            cmd.env("MIRES_TEST_ENV", &env_json);
        } else {
            cmd.env_remove("MIRES_TEST_ENV");
        }

        if opts.dom {
            cmd.env("MIRES_TEST_DOM", "1")
                .env("MIRES_TEST_DOM_DIR", &manifest_dir);
        } else {
            cmd.env_remove("MIRES_TEST_DOM")
                .env_remove("MIRES_TEST_DOM_DIR");
        }

        if fixture_roots.is_empty() {
            cmd.env_remove("MIRES_ROFS_ROOTS");
        } else {
            let root_strings: Vec<String> = fixture_roots
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let roots_json = serde_json::to_string(&root_strings).map_err(|err| {
                MiresError::Build(format!("failed to encode MIRES_ROFS_ROOTS: {err}"))
            })?;
            cmd.env("MIRES_ROFS_ROOTS", &roots_json);
        }

        let output_res = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).output();
        if let Some(runner_path) = &staged_runner {
            if fs::remove_file(runner_path).is_err() {
                // Best-effort cleanup of temporary runner script.
            }
        }
        let output = output_res.map_err(|err| {
            io_err(
                format!(
                    "failed to execute {} for `{}`",
                    runtime_missing_hint(opts.runtime),
                    mjs_path.display()
                ),
                err,
            )
        })?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stdout.is_empty() {
            print!("{stdout}");
        }
        if !stderr.is_empty() {
            eprint!("{stderr}");
        }

        if !output.status.success() {
            all_ok = false;
        }

        let bin_key = normalize_binary_key(&bin.target_name);
        parse_libtest_output_into(&stdout, &bin_key, &mut aggregate);
    }

    Ok(TestRunResult {
        run: aggregate,
        succeeded: all_ok,
    })
}

fn stage_mjs_module(executable: &Path) -> Result<PathBuf> {
    let mjs_path = append_ext(executable, ".mjs");
    fs::copy(executable, &mjs_path).map_err(|err| {
        io_err(
            format!(
                "failed to stage test module `{}` -> `{}`",
                executable.display(),
                mjs_path.display()
            ),
            err,
        )
    })?;
    Ok(mjs_path)
}

fn format_binary_banner(bin: &CompiledTestBinary) -> String {
    let kind_label = if bin.target_kind == "test" {
        "tests"
    } else {
        "unittests"
    };
    match &bin.src_path {
        Some(path) => {
            let tail = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&bin.target_name);
            format!("{kind_label} {} ({tail})", bin.target_name)
        }
        None => format!("{kind_label} {}", bin.target_name),
    }
}

fn execute_native_tests(
    opts: &TestCliOptions,
    channel: &str,
    profile: Profile,
) -> Result<TestRunResult> {
    println!("==> Running native `cargo test` for differential comparison");
    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{channel}"))
        .arg("test")
        .arg("--no-fail-fast")
        .arg("--color=never");
    append_test_cargo_flags(&mut cmd, opts, profile.is_release());
    // Skip doctests during differential comparison unless specifically requested,
    // because `cargo mires test` compiles unit/integration/bin test harnesses.
    let explicit_target = opts.targets.lib
        || opts.targets.tests
        || opts.targets.bins
        || !opts.targets.test_names.is_empty()
        || !opts.targets.bin_names.is_empty();
    if !explicit_target {
        cmd.arg("--lib").arg("--bins").arg("--tests");
    }

    let has_test_threads = opts
        .harness_args
        .iter()
        .any(|a| a == "--test-threads" || a.starts_with("--test-threads="));
    let has_output_flag = opts
        .harness_args
        .iter()
        .any(|a| a == "--show-output" || a == "--nocapture");
    let need_show_output = opts.diff_mode == DiffMode::OutcomesAndStdout && !has_output_flag;

    if !opts.filters.is_empty()
        || !opts.harness_args.is_empty()
        || !has_test_threads
        || need_show_output
    {
        cmd.arg("--");
        for filter in &opts.filters {
            cmd.arg(filter);
        }
        for arg in &opts.harness_args {
            cmd.arg(arg);
        }
        if !has_test_threads {
            cmd.arg("--test-threads=1");
        }
        if need_show_output {
            cmd.arg("--show-output");
        }
    }

    cmd.env("CARGO_TERM_COLOR", "never")
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC_WRAPPER")
        .env_remove(wrapper::ENV_WRAPPER_ACTIVE)
        .env_remove(wrapper::ENV_WRAPPER_CONFIG)
        .env_remove(wrapper::ENV_LINK_WRAPPER)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to run native `cargo test`", err))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if opts.verbose && !stderr.is_empty() {
        eprint!("{stderr}");
    }

    let parsed = parse_native_cargo_test_output(&stdout, &stderr);
    Ok(TestRunResult {
        run: parsed,
        succeeded: output.status.success(),
    })
}

fn verify_differential_parity(
    native: &TestRunResult,
    mires: &TestRunResult,
    stdout_comparison: StdoutComparison,
) -> Result<()> {
    let mut mismatches: Vec<String> = Vec::new();

    for (key, native_outcome) in &native.run.outcomes {
        match mires.run.outcomes.get(key) {
            Some(mires_outcome) if mires_outcome == native_outcome => {
                // Native `libtest --show-output` captures panic-hook stderr (OS thread IDs
                // and `RUST_BACKTRACE` notes) into `---- <test> stdout ----` for passing
                // `#[should_panic]` tests; skip stdout comparison on those while keeping
                // strict outcome parity.
                if stdout_comparison == StdoutComparison::Exact
                    && *native_outcome == TestOutcome::Ok
                    && !native.run.should_panic.contains(key)
                    && !mires.run.should_panic.contains(key)
                {
                    let native_out = native.run.test_stdout.get(key).map_or("", String::as_str);
                    let mires_out = mires.run.test_stdout.get(key).map_or("", String::as_str);
                    if native_out != mires_out {
                        mismatches.push(format!(
                            "  {key}: stdout mismatch:\n{}",
                            format_stdout_diff(native_out, mires_out)
                        ));
                    }
                }
            }
            Some(mires_outcome) => {
                mismatches.push(format!(
                    "  {key}: native={} vs mires={}",
                    native_outcome.as_str(),
                    mires_outcome.as_str()
                ));
            }
            None => {
                mismatches.push(format!(
                    "  {key}: native={} vs mires=MISSING",
                    native_outcome.as_str()
                ));
            }
        }
    }

    for (key, mires_outcome) in &mires.run.outcomes {
        if !native.run.outcomes.contains_key(key) {
            mismatches.push(format!(
                "  {key}: native=MISSING vs mires={}",
                mires_outcome.as_str()
            ));
        }
    }

    if native.succeeded != mires.succeeded {
        mismatches.push(format!(
            "  exit status mismatch: native_ok={} vs mires_ok={}",
            native.succeeded, mires.succeeded
        ));
    }

    if !mismatches.is_empty() {
        return Err(MiresError::Build(format!(
            "differential check FAILED ({} mismatch(es)):\n{}",
            mismatches.len(),
            mismatches.join("\n")
        )));
    }

    let stdout_suffix = match stdout_comparison {
        StdoutComparison::Exact => " (+ stdout parity)",
        StdoutComparison::Ignore => "",
    };
    println!(
        "Differential check PASSED{stdout_suffix}: {}/{} tests matched native rustc ({} passed, {} failed, {} ignored)",
        mires.run.outcomes.len(),
        native.run.outcomes.len(),
        mires.run.passed,
        mires.run.failed,
        mires.run.ignored
    );
    Ok(())
}

fn format_stdout_diff(native_out: &str, mires_out: &str) -> String {
    const MAX_DIFF_LINES: usize = 40;
    let native_lines: Vec<&str> = if native_out.is_empty() {
        Vec::new()
    } else {
        native_out.lines().collect()
    };
    let mires_lines: Vec<&str> = if mires_out.is_empty() {
        Vec::new()
    } else {
        mires_out.lines().collect()
    };
    let max_len = native_lines.len().max(mires_lines.len());
    let mut out = Vec::new();
    let mut emitted = 0usize;
    for i in 0..max_len {
        let n = native_lines.get(i).copied();
        let m = mires_lines.get(i).copied();
        if n == m {
            continue;
        }
        if emitted >= MAX_DIFF_LINES {
            out.push("    ... (truncated)".to_owned());
            break;
        }
        if let Some(line) = n {
            out.push(format!("    -native[{}]: {line}", i + 1));
            emitted += 1;
        }
        if let Some(line) = m {
            out.push(format!("    +mires [{}]: {line}", i + 1));
            emitted += 1;
        }
    }
    out.join("\n")
}

fn flush_captured_stdout(
    run: &mut ParsedTestRun,
    bin_key: &str,
    test_name: &str,
    buf: &mut Vec<String>,
) {
    while buf.last().is_some_and(String::is_empty) {
        buf.pop();
    }
    if !buf.is_empty() {
        run.test_stdout
            .insert(TestKey::new(bin_key, test_name), buf.join("\n"));
    }
    buf.clear();
}

struct ActiveTestOutput {
    test_name: String,
    lines: Vec<String>,
}

enum SectionState {
    RunningTests,
    OutputBlocks { active: Option<ActiveTestOutput> },
    SummaryList,
}

impl SectionState {
    fn flush_active(&mut self, run: &mut ParsedTestRun, bin_key: &str) {
        if let Self::OutputBlocks { active } = self {
            if let Some(mut block) = active.take() {
                flush_captured_stdout(run, bin_key, &block.test_name, &mut block.lines);
            }
        }
    }
}

/// Parse native `cargo test` output (tracking `Running ... (<exe>)` headers from stderr/stdout).
pub fn parse_native_cargo_test_output(stdout: &str, stderr: &str) -> ParsedTestRun {
    // Cargo writes `Running ... (target/debug/deps/<name>-<hash>)` on stderr and
    // test lines on stdout; extract ordered binary keys from stderr and map each
    // `running N tests` section in stdout to its corresponding binary key.
    let headers = extract_running_binary_keys(stderr);
    let mut run = ParsedTestRun::default();
    let mut section_idx = 0usize;
    let mut current_key = headers
        .first()
        .cloned()
        .unwrap_or_else(|| "default".to_owned());
    let mut saw_first_section = false;
    let mut state = SectionState::RunningTests;

    for raw_line in stdout.lines() {
        let cleaned = strip_ansi_escapes(raw_line);
        let no_cr = cleaned.strip_suffix('\r').unwrap_or(&cleaned);
        let trimmed = no_cr.trim();

        if trimmed.starts_with("running ")
            && (trimmed.ends_with(" test") || trimmed.ends_with(" tests"))
        {
            state.flush_active(&mut run, &current_key);
            if saw_first_section {
                section_idx += 1;
                current_key = headers
                    .get(section_idx)
                    .cloned()
                    .unwrap_or_else(|| format!("target_{section_idx}"));
            } else {
                saw_first_section = true;
            }
            state = SectionState::RunningTests;
            continue;
        }

        if trimmed.starts_with("test result: ") {
            state.flush_active(&mut run, &current_key);
            parse_single_libtest_line(trimmed, &current_key, &mut run);
            state = SectionState::SummaryList;
            continue;
        }

        if trimmed == "successes:" || trimmed == "failures:" {
            state.flush_active(&mut run, &current_key);
            state = match state {
                SectionState::RunningTests => SectionState::OutputBlocks { active: None },
                SectionState::OutputBlocks { .. } | SectionState::SummaryList => {
                    SectionState::SummaryList
                }
            };
            continue;
        }

        match &mut state {
            SectionState::RunningTests => {
                parse_single_libtest_line(trimmed, &current_key, &mut run);
            }
            SectionState::OutputBlocks { active } => {
                if let Some(rest) = trimmed
                    .strip_prefix("---- ")
                    .and_then(|s| s.strip_suffix(" stdout ----"))
                {
                    if let Some(mut prev) = active.take() {
                        flush_captured_stdout(
                            &mut run,
                            &current_key,
                            &prev.test_name,
                            &mut prev.lines,
                        );
                    }
                    *active = Some(ActiveTestOutput {
                        test_name: rest.trim().to_owned(),
                        lines: Vec::new(),
                    });
                } else if let Some(block) = active {
                    block.lines.push(no_cr.to_owned());
                }
            }
            SectionState::SummaryList => {}
        }
    }

    state.flush_active(&mut run, &current_key);

    run
}

fn extract_running_binary_keys(stderr: &str) -> Vec<String> {
    let mut keys = Vec::new();
    for line in stderr.lines() {
        let cleaned = strip_ansi_escapes(line);
        let trimmed = cleaned.trim();
        if !trimmed.starts_with("Running ") {
            continue;
        }
        let Some(open) = trimmed.rfind('(') else {
            continue;
        };
        let Some(close) = trimmed.rfind(')') else {
            continue;
        };
        if close <= open + 1 {
            continue;
        }
        let path_str = &trimmed[open + 1..close];
        let file_stem = Path::new(path_str)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path_str);
        // Strip Cargo's `-<16hex>` hash suffix from `deps/<name>-<16hex>`.
        let base = strip_cargo_hash_suffix(file_stem);
        keys.push(normalize_binary_key(base));
    }
    keys
}

/// Strip ANSI CSI escape sequences (e.g. `\x1b[1m\x1b[32m`) emitted when `CARGO_TERM_COLOR=always`
/// is set in the environment.
fn strip_ansi_escapes(s: &str) -> Cow<'_, str> {
    if !s.contains('\x1b') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    Cow::Owned(out)
}

fn strip_cargo_hash_suffix(stem: &str) -> &str {
    if let Some((prefix, suffix)) = stem.rsplit_once('-') {
        if suffix.len() == 16 && suffix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return prefix;
        }
    }
    stem
}

fn normalize_binary_key(name: &str) -> String {
    name.replace('-', "_")
}

/// Parse standard `libtest` output for a single test binary into `run`.
pub fn parse_libtest_output_into(stdout: &str, bin_key: &str, run: &mut ParsedTestRun) {
    let mut in_test_body = false;
    let mut pending_stdout: Vec<String> = Vec::new();

    for raw_line in stdout.lines() {
        let cleaned = strip_ansi_escapes(raw_line);
        let no_cr = cleaned.strip_suffix('\r').unwrap_or(&cleaned);
        let trimmed = no_cr.trim();

        if trimmed.starts_with("running ")
            && (trimmed.ends_with(" test") || trimmed.ends_with(" tests"))
        {
            in_test_body = true;
            pending_stdout.clear();
            continue;
        }

        if trimmed == "failures:" || trimmed == "successes:" {
            in_test_body = false;
            pending_stdout.clear();
            continue;
        }

        if trimmed.starts_with("test result: ") {
            in_test_body = false;
            pending_stdout.clear();
            parse_single_libtest_line(trimmed, bin_key, run);
            continue;
        }

        if let Some((name, _outcome)) = parse_single_libtest_line(trimmed, bin_key, run) {
            if in_test_body {
                flush_captured_stdout(run, bin_key, &name, &mut pending_stdout);
            }
            continue;
        }

        if in_test_body {
            pending_stdout.push(no_cr.to_owned());
        }
    }
}

fn parse_single_libtest_line(
    trimmed: &str,
    bin_key: &str,
    run: &mut ParsedTestRun,
) -> Option<(String, TestOutcome)> {
    if let Some(rest) = trimmed.strip_prefix("test ") {
        if let Some((lhs, rhs)) = rest.rsplit_once(" ... ") {
            let (name, is_should_panic) = match lhs.strip_suffix(" - should panic") {
                Some(stripped) => (stripped.trim(), true),
                None => (lhs.trim(), false),
            };
            // Tests writing directly to `std::io::stdout()` without a trailing newline (bypassing
            // libtest's print-macro capture) appear inline between `... ` and `ok`/`FAILED` on
            // native `cargo test` (e.g., `test foo::run ... hellook`). Match exact outcomes first,
            // then trailing status suffixes when `name` is a single token without whitespace.
            let valid_name = !name.is_empty() && !name.chars().any(char::is_whitespace);
            let outcome = if rhs == "ok" || (valid_name && rhs.ends_with("ok")) {
                Some(TestOutcome::Ok)
            } else if rhs == "FAILED" || (valid_name && rhs.ends_with("FAILED")) {
                Some(TestOutcome::Failed)
            } else if rhs == "ignored"
                || rhs.starts_with("ignored,")
                || (valid_name && rhs.ends_with("ignored"))
            {
                Some(TestOutcome::Ignored)
            } else {
                None
            };
            if let Some(outcome) = outcome {
                let key = TestKey::new(bin_key, name);
                if is_should_panic {
                    run.should_panic.insert(key.clone());
                }
                run.outcomes.insert(key, outcome);
                return Some((name.to_owned(), outcome));
            }
            return None;
        }
    }

    if let Some(rest) = trimmed.strip_prefix("test result: ") {
        if let Some((_, counts)) = rest.split_once(". ") {
            for part in counts.split(';') {
                let p = part.trim();
                if let Some(num) = p.strip_suffix(" passed") {
                    if let Ok(n) = num.trim().parse::<usize>() {
                        run.passed += n;
                    }
                } else if let Some(num) = p.strip_suffix(" failed") {
                    if let Ok(n) = num.trim().parse::<usize>() {
                        run.failed += n;
                    }
                } else if let Some(num) = p.strip_suffix(" ignored") {
                    if let Ok(n) = num.trim().parse::<usize>() {
                        run.ignored += n;
                    }
                } else if let Some(num) = p.strip_suffix(" filtered out") {
                    if let Ok(n) = num.trim().parse::<usize>() {
                        run.filtered_out += n;
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_libtest_output_and_summary_counts() {
        let out = "\n\
running 4 tests\n\
test a::basic ... ok\n\
test a::panics - should panic ... ok\n\
test a::later ... ignored, todo\n\
test a::broken ... FAILED\n\
\n\
test result: FAILED. 2 passed; 1 failed; 1 ignored; 0 measured; 3 filtered out; finished in 0.01s\n";

        let mut run = ParsedTestRun::default();
        parse_libtest_output_into(out, "my_crate", &mut run);

        assert_eq!(run.passed, 2);
        assert_eq!(run.failed, 1);
        assert_eq!(run.ignored, 1);
        assert_eq!(run.filtered_out, 3);
        assert_eq!(
            run.outcomes.get(&TestKey::new("my_crate", "a::basic")),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            run.outcomes.get(&TestKey::new("my_crate", "a::panics")),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            run.outcomes.get(&TestKey::new("my_crate", "a::later")),
            Some(&TestOutcome::Ignored)
        );
        assert_eq!(
            run.outcomes.get(&TestKey::new("my_crate", "a::broken")),
            Some(&TestOutcome::Failed)
        );
    }

    #[test]
    fn parses_multi_binary_native_output_and_diffs_parity() {
        let stderr = "\
   Compiling demo v0.1.0\n\
     Running unittests src/lib.rs (target/debug/deps/my_crate-0123456789abcdef)\n\
     Running tests/integ.rs (target/debug/deps/integ-fedcba9876543210)\n";
        let stdout = "\n\
running 1 test\n\
test unit_ok ... ok\n\
\n\
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\
\n\
running 1 test\n\
test integ_ok ... ok\n\
\n\
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";

        let native = parse_native_cargo_test_output(stdout, stderr);
        assert_eq!(native.passed, 2);
        assert_eq!(
            native.outcomes.get(&TestKey::new("my_crate", "unit_ok")),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native.outcomes.get(&TestKey::new("integ", "integ_ok")),
            Some(&TestOutcome::Ok)
        );

        let native_res = TestRunResult {
            run: native.clone(),
            succeeded: true,
        };
        assert!(
            verify_differential_parity(&native_res, &native_res, StdoutComparison::Ignore).is_ok()
        );

        let mut broken = native;
        broken
            .outcomes
            .insert(TestKey::new("integ", "integ_ok"), TestOutcome::Failed);
        let broken_res = TestRunResult {
            run: broken,
            succeeded: false,
        };
        assert!(
            verify_differential_parity(&native_res, &broken_res, StdoutComparison::Ignore).is_err()
        );
    }

    #[test]
    fn compares_per_test_stdout_when_enabled() {
        let native_stderr =
            "     Running unittests src/lib.rs (target/debug/deps/my_crate-0123456789abcdef)\n";
        let native_stdout = concat!(
            "\n",
            "running 2 tests\n",
            "test a::prints ... ok\n",
            "test a::silent ... ok\n",
            "\n",
            "successes:\n",
            "\n",
            "---- a::prints stdout ----\n",
            "hello world\n",
            "  indented line\n",
            "\n",
            "\n",
            "successes:\n",
            "    a::prints\n",
            "    a::silent\n",
            "\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        );

        let mires_stdout_match = concat!(
            "\n",
            "running 2 tests\n",
            "hello world\n",
            "  indented line\n",
            "test a::prints ... ok\n",
            "test a::silent ... ok\n",
            "\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        );

        let mires_stdout_diff = concat!(
            "\n",
            "running 2 tests\n",
            "hello DIFFERENT\n",
            "  indented line\n",
            "test a::prints ... ok\n",
            "test a::silent ... ok\n",
            "\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        );

        let native = parse_native_cargo_test_output(native_stdout, native_stderr);
        let mut mires_ok = ParsedTestRun::default();
        parse_libtest_output_into(mires_stdout_match, "my_crate", &mut mires_ok);
        let mut mires_diff = ParsedTestRun::default();
        parse_libtest_output_into(mires_stdout_diff, "my_crate", &mut mires_diff);

        assert_eq!(
            native
                .test_stdout
                .get(&TestKey::new("my_crate", "a::prints"))
                .map(String::as_str),
            Some("hello world\n  indented line")
        );
        assert_eq!(
            mires_ok
                .test_stdout
                .get(&TestKey::new("my_crate", "a::prints"))
                .map(String::as_str),
            Some("hello world\n  indented line")
        );

        let native_res = TestRunResult {
            run: native,
            succeeded: true,
        };
        let mires_ok_res = TestRunResult {
            run: mires_ok,
            succeeded: true,
        };
        let mires_diff_res = TestRunResult {
            run: mires_diff,
            succeeded: true,
        };

        assert!(
            verify_differential_parity(&native_res, &mires_ok_res, StdoutComparison::Exact).is_ok()
        );
        // With StdoutComparison::Ignore, stdout difference is ignored.
        assert!(
            verify_differential_parity(&native_res, &mires_diff_res, StdoutComparison::Ignore)
                .is_ok()
        );
        // With StdoutComparison::Exact, stdout difference is reported and fails.
        let err = verify_differential_parity(&native_res, &mires_diff_res, StdoutComparison::Exact)
            .unwrap_err()
            .to_string();
        assert!(err.contains("stdout mismatch"), "unexpected error: {err}");
        assert!(
            err.contains("-native[1]: hello world"),
            "missing diff: {err}"
        );
        assert!(
            err.contains("+mires [1]: hello DIFFERENT"),
            "missing diff: {err}"
        );
    }

    #[test]
    fn stdout_comparison_ignores_native_panic_hook_noise_on_should_panic_tests() {
        let native_stderr =
            "     Running tests/doctests.rs (target/debug/deps/doctests-0123456789abcdef)\n";
        let native_stdout = concat!(
            "\n",
            "running 2 tests\n",
            "test a::prints ... ok\n",
            "test a::panics - should panic ... ok\n",
            "\n",
            "successes:\n",
            "\n",
            "---- a::prints stdout ----\n",
            "ok-line\n",
            "\n",
            "---- a::panics stdout ----\n",
            "\n",
            "thread 'a::panics' (12345) panicked at tests/doctests.rs:10:5:\n",
            "boom\n",
            "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n",
            "\n",
            "\n",
            "successes:\n",
            "    a::panics\n",
            "    a::prints\n",
            "\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        );
        let mires_stdout = concat!(
            "\n",
            "running 2 tests\n",
            "ok-line\n",
            "test a::prints ... ok\n",
            "test a::panics - should panic ... ok\n",
            "\n",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        );

        let native = parse_native_cargo_test_output(native_stdout, native_stderr);
        let mut mires = ParsedTestRun::default();
        parse_libtest_output_into(mires_stdout, "doctests", &mut mires);
        assert!(native
            .should_panic
            .contains(&TestKey::new("doctests", "a::panics")));
        assert!(mires
            .should_panic
            .contains(&TestKey::new("doctests", "a::panics")));

        let native_res = TestRunResult {
            run: native,
            succeeded: true,
        };
        let mires_res = TestRunResult {
            run: mires,
            succeeded: true,
        };
        assert!(
            verify_differential_parity(&native_res, &mires_res, StdoutComparison::Exact).is_ok()
        );
    }

    #[test]
    fn parses_ansi_colored_native_output_for_diff_parity() {
        let stderr = "\
\x1b[1m\x1b[32m   Compiling\x1b[0m adler2 v2.0.1\n\
\x1b[1m\x1b[32m     Running\x1b[0m unittests src/lib.rs (target/debug/deps/adler2-0123456789abcdef)\n\
\x1b[1m\x1b[32m     Running\x1b[0m tests/integ.rs (target/debug/deps/integ_suite-fedcba9876543210)\n";
        let stdout = "\n\
running 1 test\n\
test tests::bufread ... \x1b[32mok\x1b[0m\n\
\n\
test result: \x1b[32mok\x1b[0m. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\
\n\
running 1 test\n\
test integ_case ... \x1b[32mok\x1b[0m\n\
\n\
test result: \x1b[32mok\x1b[0m. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";

        let native = parse_native_cargo_test_output(stdout, stderr);
        assert_eq!(native.passed, 2);
        assert_eq!(
            native
                .outcomes
                .get(&TestKey::new("adler2", "tests::bufread")),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native
                .outcomes
                .get(&TestKey::new("integ_suite", "integ_case")),
            Some(&TestOutcome::Ok)
        );
    }

    #[test]
    fn parses_inline_unbuffered_stdout_before_libtest_status() {
        let stderr = "     Running tests/shard.rs (target/debug/deps/shard-0123456789abcdef)\n";
        let stdout = "\n\
running 3 tests\n\
test coercion_box_dyn_to_ref_dyn::run ... hellook\n\
test fail_case::run ... oopsFAILED\n\
test skip_case::run ... noteignored\n\
\n\
test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        let native = parse_native_cargo_test_output(stdout, stderr);
        assert_eq!(
            native
                .outcomes
                .get(&TestKey::new("shard", "coercion_box_dyn_to_ref_dyn::run")),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native
                .outcomes
                .get(&TestKey::new("shard", "fail_case::run")),
            Some(&TestOutcome::Failed)
        );
        assert_eq!(
            native
                .outcomes
                .get(&TestKey::new("shard", "skip_case::run")),
            Some(&TestOutcome::Ignored)
        );
    }

    #[test]
    fn test_build_fp_invalidates_on_mires_link_hash_and_link_env_overrides() {
        let make_tc = |dylib_tag: &str, mires_link_tag: &str| ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: mires_config::sha256_bytes(dylib_tag.as_bytes()),
            mires_link_path: PathBuf::from("/mires/target/release/mires-link"),
            mires_link_sha256: mires_config::sha256_bytes(mires_link_tag.as_bytes()),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc"),
            target: sysroot::TargetSpec::Json {
                spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
                name: "mires32-unwind".to_owned(),
            },
        };

        let emit_args = vec!["js-profile=dev".to_owned()];
        let link_args = [
            "js-modules=esm",
            "js-runtime=inline",
            "js-dts=off",
            "js-source-map=off",
        ];

        let base = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
            16,
        );
        let new_linker = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-2"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
            16,
        );
        let new_dylib = compute_test_build_fp(
            &make_tc("dylib-2", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
            16,
        );
        let with_str_prov = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("MIRES_STR_PROVENANCE".to_owned(), "fat".to_owned())],
            16,
        );
        let with_witness = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("MIRES_WITNESS_CHECK".to_owned(), "1".to_owned())],
            16,
        );
        let with_disable_passes = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("MIRES_DISABLE_PASSES".to_owned(), "loop_opt".to_owned())],
            16,
        );

        let with_cfgs = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[CfgSpec::parse("getrandom_backend=\"custom\"").unwrap()],
            &[],
            16,
        );
        let with_different_cgu = compute_test_build_fp(
            &make_tc("dylib-1", "mires-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
            8,
        );

        assert_ne!(base, new_linker);
        assert_ne!(base, new_dylib);
        assert_ne!(base, with_str_prov);
        assert_ne!(base, with_witness);
        assert_ne!(base, with_disable_passes);
        assert_ne!(base, with_cfgs);
        assert_ne!(base, with_different_cgu);
        assert_ne!(with_str_prov, with_witness);
        assert_ne!(with_witness, with_disable_passes);
    }

    #[test]
    fn test_settings_default_to_full_panic_fmt_even_in_release() {
        let dev = TestCliOptions {
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::Dev,
                cargo_release: false,
            }),
            panic: Some(PanicMode::Unwind),
            ..Default::default()
        };
        let s = resolve_test_settings(&dev).unwrap();
        assert_eq!(
            (s.profile, s.ecma_target, s.panic, s.panic_fmt),
            (
                Profile::Dev,
                EcmaTarget::Latest,
                PanicMode::Unwind,
                PanicFmt::Full
            )
        );

        let release = TestCliOptions {
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSpeed,
                cargo_release: true,
            }),
            panic: Some(PanicMode::Unwind),
            ..Default::default()
        };
        let s = resolve_test_settings(&release).unwrap();
        assert_eq!(
            (s.profile, s.ecma_target, s.panic, s.panic_fmt),
            (
                Profile::ReleaseSpeed,
                EcmaTarget::Es2020,
                PanicMode::Unwind,
                PanicFmt::Full
            )
        );

        let explicit_minimal = TestCliOptions {
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            }),
            ecma_target: Some(EcmaTarget::Es2020),
            panic: Some(PanicMode::Unwind),
            panic_fmt: Some(PanicFmt::Minimal),
            ..Default::default()
        };
        let s = resolve_test_settings(&explicit_minimal).unwrap();
        assert_eq!(
            (s.profile, s.ecma_target, s.panic, s.panic_fmt),
            (
                Profile::ReleaseSize,
                EcmaTarget::Es2020,
                PanicMode::Unwind,
                PanicFmt::Minimal
            )
        );
    }

    #[test]
    fn resolve_fixture_roots_handles_cli_env_dedup_and_errors() {
        let base = env::temp_dir().join(format!("mires-cargo-test-rofs-{}", std::process::id()));
        let dir_a = base.join("crate_a");
        let dir_b = base.join("crate_b");
        let file_c = dir_a.join("file.txt");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::write(&file_c, b"hello").unwrap();

        // Disabled by default and when MIRES_FIXTURE_FS is falsy.
        assert!(resolve_fixture_roots(&[], None, Some(&dir_a), &base)
            .unwrap()
            .is_empty());
        for off in ["", "0", "false", "OFF"] {
            assert!(
                resolve_fixture_roots(&[], Some(OsStr::new(off)), Some(&dir_a), &base)
                    .unwrap()
                    .is_empty(),
                "expected `{off}` to disable fixture-fs"
            );
        }

        // MIRES_FIXTURE_FS=1 mounts manifest_dir (or cwd if none).
        for on in ["1", "true", "ON"] {
            assert_eq!(
                resolve_fixture_roots(&[], Some(OsStr::new(on)), Some(&dir_a), &base).unwrap(),
                vec![dir_a.clone()],
                "expected `{on}` to mount manifest_dir"
            );
        }
        assert_eq!(
            resolve_fixture_roots(&[], Some(OsStr::new("1")), None, &base).unwrap(),
            vec![base.clone()]
        );

        // MIRES_FIXTURE_FS with platform path-list separator mounts multiple roots and deduplicates.
        let joined = env::join_paths([&dir_a, &dir_b, &dir_a]).unwrap();
        assert_eq!(
            resolve_fixture_roots(&[], Some(joined.as_os_str()), None, &base).unwrap(),
            vec![dir_a.clone(), dir_b.clone()]
        );

        // Explicit --fixture-fs overrides env and resolves relative paths against cwd.
        let rel_b = PathBuf::from("crate_b");
        assert_eq!(
            resolve_fixture_roots(
                &[rel_b, dir_a.clone()],
                Some(OsStr::new("0")),
                Some(&dir_a),
                &base,
            )
            .unwrap(),
            vec![dir_b, dir_a]
        );

        // Rejects missing directories and regular files.
        assert!(resolve_fixture_roots(&[base.join("does_not_exist")], None, None, &base).is_err());
        assert!(resolve_fixture_roots(&[file_c], None, None, &base).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn collect_forwarded_test_env_forwards_user_vars_and_filters_internal_harness_keys() {
        let manifest_dir = PathBuf::from("workspace").join("crates").join("demo");
        let host = vec![
            ("PROPTEST_CASES".to_owned(), "32".to_owned()),
            ("QUICKCHECK_TESTS".to_owned(), "64".to_owned()),
            ("CARGO_PKG_NAME".to_owned(), "demo".to_owned()),
            ("MY_APP_FLAG".to_owned(), "enabled".to_owned()),
            ("RUST_BACKTRACE".to_owned(), "1".to_owned()),
            ("MIRES_WRAPPER_CONFIG".to_owned(), "internal".to_owned()),
            ("MIRES_TEST_ARGS".to_owned(), "internal".to_owned()),
            ("RUSTC_WRAPPER".to_owned(), "/bin/wrapper".to_owned()),
        ];

        let env_map = collect_forwarded_test_env(Some(&manifest_dir), host);
        assert_eq!(
            env_map.get("PROPTEST_CASES").map(String::as_str),
            Some("32")
        );
        assert_eq!(
            env_map.get("QUICKCHECK_TESTS").map(String::as_str),
            Some("64")
        );
        assert_eq!(
            env_map.get("CARGO_PKG_NAME").map(String::as_str),
            Some("demo")
        );
        assert_eq!(
            env_map.get("MY_APP_FLAG").map(String::as_str),
            Some("enabled")
        );
        assert_eq!(env_map.get("RUST_BACKTRACE").map(String::as_str), Some("1"));
        assert_eq!(
            env_map.get("CARGO_MANIFEST_DIR").map(String::as_str),
            Some("workspace/crates/demo")
        );
        assert!(!env_map.contains_key("MIRES_WRAPPER_CONFIG"));
        assert!(!env_map.contains_key("MIRES_TEST_ARGS"));
        assert!(!env_map.contains_key("RUSTC_WRAPPER"));
    }

    #[test]
    fn test_settings_ignore_metadata_panic_abort_and_merge_workspace_metadata_and_cli_cfgs() {
        let members = vec![
            (
                "client".to_owned(),
                metadata::MiresMetadata {
                    profile: Some(Profile::ReleaseSize),
                    ecma_target: Some(EcmaTarget::Es2020),
                    panic: Some(PanicMode::Abort),
                    cfgs: vec![CfgSpec::parse("feature_a").unwrap()],
                    ..Default::default()
                },
            ),
            (
                "worker".to_owned(),
                metadata::MiresMetadata {
                    ecma_target: Some(EcmaTarget::Es2018),
                    cfgs: vec![
                        CfgSpec::parse("feature_a").unwrap(),
                        CfgSpec::parse("mode=\"fast\"").unwrap(),
                    ],
                    ..Default::default()
                },
            ),
        ];
        let (profile, ecma, cfgs) = merge_workspace_test_metadata(&members);
        assert_eq!(profile, Some(Profile::ReleaseSize));
        assert_eq!(ecma, Some(EcmaTarget::Es2018));
        assert_eq!(cfgs.len(), 2);

        let merged = metadata::merge_cfgs(
            &cfgs,
            &[
                CfgSpec::parse("mode=\"debug\"").unwrap(),
                CfgSpec::parse("extra_flag").unwrap(),
            ],
        );
        assert_eq!(merged.len(), 3);
        assert_eq!(
            merged
                .iter()
                .find(|c| c.key() == "mode")
                .and_then(|c| c.value()),
            Some("\"debug\"")
        );

        // Verify a real crate with `panic = "abort"` in `[package.metadata.mires]` still resolves
        // to `PanicMode::Unwind` unless `--panic abort` is explicitly passed.
        let dir = env::temp_dir().join(format!("mires-test-panic-meta-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src").join("lib.rs"), "").unwrap();
        let manifest = dir.join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "abort-meta-demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
panic = "abort"
cfgs = ["from_meta"]
"#,
        )
        .unwrap();

        let default_opts = TestCliOptions {
            manifest_path: Some(manifest.clone()),
            cfgs: vec![CfgSpec::parse("from_cli").unwrap()],
            ..Default::default()
        };
        let resolved = resolve_test_settings(&default_opts).unwrap();
        assert_eq!(resolved.panic, PanicMode::Unwind);
        assert!(resolved.meta_cfgs.iter().any(|c| c.key() == "from_meta"));
        assert!(resolved.meta_cfgs.iter().any(|c| c.key() == "from_cli"));

        let explicit_abort = TestCliOptions {
            manifest_path: Some(manifest),
            panic: Some(PanicMode::Abort),
            ..Default::default()
        };
        assert_eq!(
            resolve_test_settings(&explicit_abort).unwrap().panic,
            PanicMode::Abort
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_commands_enable_source_maps_and_support_node_bun_deno() {
        let mjs = PathBuf::from("target").join("demo.mjs");
        let runner = PathBuf::from("target").join("demo.mjs.runner.mjs");

        let node_cmd = build_test_runtime_command(TestJsRuntime::Node, &mjs, None);
        assert_eq!(node_cmd.get_program(), "node");
        let node_args: Vec<String> = node_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(node_args.iter().any(|a| a == "--enable-source-maps"));
        assert!(node_args.iter().any(|a| a == "--input-type=module"));

        let bun_cmd = build_test_runtime_command(TestJsRuntime::Bun, &mjs, Some(&runner));
        assert_eq!(bun_cmd.get_program(), "bun");
        let bun_args: Vec<String> = bun_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(bun_args[0], "run");

        let deno_cmd = build_test_runtime_command(TestJsRuntime::Deno, &mjs, Some(&runner));
        assert_eq!(deno_cmd.get_program(), "deno");
        let deno_args: Vec<String> = deno_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(deno_args[0], "run");
        assert!(deno_args.iter().any(|a| a == "--allow-read"));
        assert!(deno_args.iter().any(|a| a == "--allow-env"));

        assert!(NODE_TEST_RUNNER_JS.contains("await mod.main()"));
        assert!(NODE_TEST_RUNNER_JS.contains("happy-dom"));
        assert!(NODE_TEST_RUNNER_JS.contains("jsdom"));
    }

    #[test]
    fn resolve_binary_manifest_dir_prefers_artifact_manifest_over_cli_and_cwd() {
        let cwd = env::temp_dir().join("mires-cwd-example");
        let pkg_manifest = cwd.join("crates").join("alpha").join("Cargo.toml");
        let cli_manifest = PathBuf::from("other").join("Cargo.toml");
        let opts = TestCliOptions {
            manifest_path: Some(cli_manifest),
            ..Default::default()
        };
        let bin_with_manifest = CompiledTestBinary {
            package_id: "alpha".to_owned(),
            manifest_path: Some(pkg_manifest),
            target_name: "alpha".to_owned(),
            target_kind: "lib".to_owned(),
            src_path: None,
            executable: cwd.join("alpha.js"),
        };
        assert_eq!(
            resolve_binary_manifest_dir(&opts, &bin_with_manifest, &cwd),
            cwd.join("crates").join("alpha")
        );

        let bin_without_manifest = CompiledTestBinary {
            manifest_path: None,
            ..bin_with_manifest
        };
        assert_eq!(
            resolve_binary_manifest_dir(&opts, &bin_without_manifest, &cwd),
            cwd.join("other")
        );
    }

    #[test]
    fn node_test_runner_awaits_chained_and_pending_async_test_promises_and_sets_exit_code() {
        assert!(NODE_TEST_RUNNER_JS.contains("globalThis.__mires_test_promise"));
        assert!(NODE_TEST_RUNNER_JS.contains("globalThis.__mires_test_pending_promise"));
        assert!(NODE_TEST_RUNNER_JS.contains("globalThis.__mires_test_exit_code"));

        let dir = env::temp_dir().join(format!("mires-async-runner-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let run_case = |filename: &str, module_src: &str| {
            let mod_path = dir.join(filename);
            fs::write(&mod_path, module_src).unwrap();
            let out = Command::new("node")
                .arg("--input-type=module")
                .arg("-e")
                .arg(NODE_TEST_RUNNER_JS)
                .env("MIRES_TEST_MODULE", &mod_path)
                .output()
                .expect("node executable must be available");
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout).into_owned(),
                String::from_utf8_lossy(&out.stderr).into_owned(),
            )
        };

        // 1. Chained `globalThis.__mires_test_promise` across two async tests completes cleanly.
        let (code, stdout, stderr) = run_case(
            "chained_pass.mjs",
            r#"
export function main() {
  globalThis.__mires_test_promise = new Promise((r) => setTimeout(r, 10)).then(() => {
    console.log("step-1");
    globalThis.__mires_test_promise = new Promise((r) => setTimeout(r, 10)).then(() => {
      console.log("step-2");
      globalThis.__mires_test_exit_code = 0;
    });
  });
  return 0;
}
"#,
        );
        assert_eq!(code, Some(0), "stderr: {stderr}");
        assert!(
            stdout.contains("step-1") && stdout.contains("step-2"),
            "runner must await entire __mires_test_promise chain: {stdout}"
        );

        // 2. Failing async test propagates `__mires_test_exit_code = 101` after settlement.
        let (code, stdout, stderr) = run_case(
            "chained_fail.mjs",
            r#"
export function main() {
  globalThis.__mires_test_promise = new Promise((r) => setTimeout(r, 10)).then(() => {
    console.log("async-failed");
    globalThis.__mires_test_exit_code = 101;
  });
  return 0;
}
"#,
        );
        assert_eq!(code, Some(101), "stderr: {stderr}");
        assert!(stdout.contains("async-failed"), "{stdout}");

        // 3. Singular `globalThis.__mires_test_pending_promise` (e.g. custom harness) is awaited.
        let (code, stdout, stderr) = run_case(
            "pending_single.mjs",
            r#"
export function main() {
  globalThis.__mires_test_pending_promise = new Promise((r) => setTimeout(r, 10)).then(() => {
    console.log("pending-done");
  });
  return 0;
}
"#,
        );
        assert_eq!(code, Some(0), "stderr: {stderr}");
        assert!(stdout.contains("pending-done"), "{stdout}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cmd_preserves_repeated_cli_cfgs_while_overriding_metadata_keys() {
        let dir =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "mires-test-repeated-cfgs")
                .unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src").join("lib.rs"), "").unwrap();
        let manifest = dir.path().join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "repeated-cfg-demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
cfgs = ["from_meta", 'mode="ssr"']
"#,
        )
        .unwrap();

        let opts = TestCliOptions {
            manifest_path: Some(manifest),
            cfgs: vec![
                CfgSpec::parse("mode=\"a\"").unwrap(),
                CfgSpec::parse("mode=\"b\"").unwrap(),
            ],
            ..Default::default()
        };
        let resolved = resolve_test_settings(&opts).unwrap();
        assert_eq!(
            resolved.meta_cfgs,
            vec![
                CfgSpec::parse("from_meta").unwrap(),
                CfgSpec::parse("mode=\"a\"").unwrap(),
                CfgSpec::parse("mode=\"b\"").unwrap(),
            ]
        );
    }
}
