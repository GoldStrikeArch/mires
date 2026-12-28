//! JavaScript test runner staging, runtime command construction, and native/Mires execution.

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::cli::{DiffMode, Profile, TestCliOptions, TestJsRuntime};
use crate::error::{io_err, MiresError, Result};
use crate::util::append_ext;
use crate::wrapper;

use super::parser::{
    normalize_binary_key, parse_libtest_output_into, parse_native_cargo_test_output, ParsedTestRun,
    TestRunResult,
};
use super::{append_test_cargo_flags, CompiledTestBinary, ENV_FIXTURE_FS};

/// Maximum serialized `MIRES_TEST_ENV` JSON byte size passed via a single environment variable
/// (staying safely under Windows's 32 KiB per-variable limit; the runner also seeds from
/// `process.env` directly so all user variables remain available even on huge CI environments).
const MAX_SERIALIZED_TEST_ENV_BYTES: usize = 24_000;

/// JavaScript ESM test runner invoked by Node.js, Bun, or Deno for each compiled test binary.
pub(super) const NODE_TEST_RUNNER_JS: &str = concat!(
    "import fs from 'node:fs';\n",
    "import { createRequire } from 'node:module';\n",
    "import path from 'node:path';\n",
    "import process from 'node:process';\n",
    "import { pathToFileURL } from 'node:url';\n",
    include_str!("../rofs_provider.js"),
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

pub(super) fn resolve_fixture_roots(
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

pub(super) fn collect_forwarded_test_env<I, K, V>(
    manifest_dir: Option<&Path>,
    host_vars: I,
) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    let mut out = BTreeMap::new();
    for (raw_k, raw_v) in host_vars {
        let (Some(k), Some(v)) = (raw_k.as_ref().to_str(), raw_v.as_ref().to_str()) else {
            // Skip non-UTF-8 entries safely instead of panicking; JS runtimes inherit OS env.
            continue;
        };
        if !is_internal_harness_env_key(k) {
            out.insert(k.to_owned(), v.to_owned());
        }
    }
    if let Some(dir) = manifest_dir {
        out.insert("CARGO_MANIFEST_DIR".to_owned(), virtual_path_string(dir));
    }
    out
}

pub(super) fn build_test_runtime_command(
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

pub(super) fn resolve_binary_manifest_dir(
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

pub(super) fn execute_mires_binaries(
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
        let forwarded_env = collect_forwarded_test_env(Some(&manifest_dir), env::vars_os());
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

pub(super) fn execute_native_tests(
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
