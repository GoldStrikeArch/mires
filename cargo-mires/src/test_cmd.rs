//! `cargo mires test` implementation: compile Rust test targets to JS, execute
//! them in Node.js, and optionally diff every test outcome against native `cargo test`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::cli::{PanicFmt, PanicMode, Profile, TestCliOptions};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata;
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::wrapper::{self, WrapperConfig, WrapperMode};

/// Node.js module runner invoked for each compiled test binary.
const NODE_TEST_RUNNER_JS: &str = "\
import { pathToFileURL } from 'node:url';
globalThis.__mires_test_args = process.env.MIRES_TEST_ARGS ?? '';
const mod = await import(pathToFileURL(process.argv[1]).href);
if (typeof mod.main !== 'function') {
  console.error('cargo-mires test: compiled test module does not export `main()`');
  process.exit(2);
}
mod.main();
";

#[derive(Debug, Deserialize)]
struct CargoTestMessage {
    reason: String,
    #[serde(default)]
    package_id: String,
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

/// Parsed test results for a single test run (native or Mires).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ParsedTestRun {
    /// Map from `(normalized_binary_key, test_name)` to outcome.
    pub outcomes: BTreeMap<(String, String), TestOutcome>,
    /// Per-test captured stdout keyed by `(normalized_binary_key, test_name)`.
    pub test_stdout: BTreeMap<(String, String), String>,
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub filtered_out: usize,
}

/// Execute `cargo mires test`.
pub fn run_test(opts: &TestCliOptions) -> Result<()> {
    let started = Instant::now();
    let (profile, panic, panic_fmt, meta_cfgs) = resolve_test_settings(opts);
    let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile,
        panic,
        panic_fmt,
        clean: false,
        verbose: opts.verbose,
    })?;

    let binaries = compile_mires_tests(opts, &toolchain, profile, panic, &meta_cfgs)?;

    if opts.no_run {
        println!(
            "Compiled {} test target(s) for `{}` (profile={}) in {:.2}s:",
            binaries.len(),
            toolchain.target_name,
            profile,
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

    let (mires_run, mires_ok) = execute_mires_binaries(opts, &binaries)?;

    if opts.diff || opts.compare_stdout {
        let (native_run, native_ok) = execute_native_tests(opts, &toolchain.channel, profile)?;
        verify_differential_parity(
            &native_run,
            native_ok,
            &mires_run,
            mires_ok,
            opts.compare_stdout,
        )?;
    }

    if !mires_ok {
        return Err(MiresError::Build(format!(
            "test failed ({} passed, {} failed, {} ignored)",
            mires_run.passed, mires_run.failed, mires_run.ignored
        )));
    }

    Ok(())
}

fn resolve_test_settings(opts: &TestCliOptions) -> (Profile, PanicMode, PanicFmt, Vec<String>) {
    let meta =
        metadata::try_load_sysroot_metadata(opts.manifest_path.as_deref(), opts.package.as_deref());

    let meta_profile = meta
        .as_ref()
        .and_then(|m| m.profile.as_deref())
        .and_then(Profile::parse);
    let meta_panic = meta
        .as_ref()
        .and_then(|m| m.panic.as_deref())
        .and_then(PanicMode::parse);
    let meta_cfgs: Vec<String> = meta
        .as_ref()
        .and_then(|m| m.cfgs.as_deref())
        .map(|list| {
            list.iter()
                .filter_map(|raw| crate::cli::normalize_cfg_spec(raw).ok())
                .collect()
        })
        .unwrap_or_default();

    let profile = if let Some(explicit) = opts.profile {
        explicit
    } else if opts.release {
        match meta_profile {
            Some(p) if p.is_release() => p,
            _ => Profile::ReleaseSpeed,
        }
    } else {
        Profile::Dev
    };

    let panic = opts.panic.or(meta_panic).unwrap_or(PanicMode::Unwind);
    // Test runs always default to `full` panic formatting (even with `--release`) so
    // `#[should_panic(expected = "...")]` assertions work unless `--panic-fmt minimal`
    // is explicitly requested on the CLI.
    let panic_fmt = opts.panic_fmt.unwrap_or(PanicFmt::Full);
    (profile, panic, panic_fmt, meta_cfgs)
}

fn compute_test_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    link_args: &[&str],
    cfgs: &[String],
    link_env_overrides: &[(String, String)],
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let link_joined = link_args.join("\n");
    let cfgs_joined = cfgs.join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(8 + link_env_overrides.len());
    parts.push(toolchain.dylib_sha256.clone());
    parts.push(toolchain.jsc_link_sha256.clone());
    parts.push(sysroot.into_owned());
    parts.push(panic.as_str().to_owned());
    parts.push(emit_joined);
    parts.push(link_joined);
    parts.push(cfgs_joined);
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    parts.push("mode=test".to_owned());
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}

fn compile_mires_tests(
    opts: &TestCliOptions,
    toolchain: &ToolchainInfo,
    profile: Profile,
    panic: PanicMode,
    meta_cfgs: &[String],
) -> Result<Vec<CompiledTestBinary>> {
    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let emit_args = vec![format!("js-profile={}", profile.as_str())];
    let link_args = [
        "js-modules=esm",
        "js-runtime=inline",
        "js-dts=off",
        "js-source-map=off",
    ];

    let rustflags_env = target_rustflags_env_name(&toolchain.target_name);
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = crate::build::effective_cfgs(
        meta_cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let link_env_overrides = crate::build::collect_link_env_overrides();
    let build_fp = compute_test_build_fp(
        toolchain,
        panic,
        &emit_args,
        &link_args,
        &effective,
        &link_env_overrides,
    );

    let target_rustflags = crate::build::build_target_rustflags(
        existing_rustflags.as_deref(),
        Some(&build_fp),
        &effective,
    );

    let dev_checks = !profile.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Test,
        target: toolchain.target_arg.clone(),
        target_name: toolchain.target_name.clone(),
        is_json_target: toolchain.is_json_target,
        sysroot: toolchain.sysroot_dir.clone(),
        backend: toolchain.dylib_path.clone(),
        producer: toolchain.dylib_sha256.clone(),
        panic,
        overflow_checks: dev_checks,
        debug_assertions: dev_checks,
        emit_args,
        link_args: link_args.iter().map(|s| (*s).to_owned()).collect(),
        cfgs: effective,
        jsc_link: toolchain.jsc_link_path.clone(),
        record_file: None,
        verbose: opts.verbose,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("test");
    if toolchain.is_json_target {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--no-run")
        .arg("--target")
        .arg(&toolchain.target_arg)
        .arg("--message-format=json-render-diagnostics");

    append_test_cargo_flags(&mut cmd, opts, profile.is_release());

    cmd.env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTC_WRAPPER", &wrapper_exe)
        .env(&rustflags_env, &target_rustflags)
        .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
        .env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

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
    if opts.workspace {
        cmd.arg("--workspace");
    } else if let Some(pkg) = &opts.package {
        cmd.arg("-p").arg(pkg);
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
            target_name,
            target_kind,
            src_path,
            executable,
        });
    }
    binaries
}

fn execute_mires_binaries(
    opts: &TestCliOptions,
    binaries: &[CompiledTestBinary],
) -> Result<(ParsedTestRun, bool)> {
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

        let output = Command::new("node")
            .arg("--input-type=module")
            .arg("-e")
            .arg(NODE_TEST_RUNNER_JS)
            .arg(&mjs_path)
            .env("MIRES_TEST_ARGS", &encoded_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|err| {
                io_err(
                    format!(
                        "failed to execute Node.js for `{}` (ensure `node` is installed in PATH)",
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

    Ok((aggregate, all_ok))
}

fn stage_mjs_module(executable: &Path) -> Result<PathBuf> {
    let mut os = executable.as_os_str().to_os_string();
    os.push(".mjs");
    let mjs_path = PathBuf::from(os);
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
) -> Result<(ParsedTestRun, bool)> {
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
    let need_show_output = opts.compare_stdout && !has_output_flag;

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
    Ok((parsed, output.status.success()))
}

fn verify_differential_parity(
    native: &ParsedTestRun,
    native_ok: bool,
    mires: &ParsedTestRun,
    mires_ok: bool,
    compare_stdout: bool,
) -> Result<()> {
    let mut mismatches: Vec<String> = Vec::new();

    for (key, native_outcome) in &native.outcomes {
        match mires.outcomes.get(key) {
            Some(mires_outcome) if mires_outcome == native_outcome => {
                if compare_stdout && *native_outcome == TestOutcome::Ok {
                    let native_out = native.test_stdout.get(key).map_or("", String::as_str);
                    let mires_out = mires.test_stdout.get(key).map_or("", String::as_str);
                    if native_out != mires_out {
                        mismatches.push(format!(
                            "  {}::{}: stdout mismatch:\n{}",
                            key.0,
                            key.1,
                            format_stdout_diff(native_out, mires_out)
                        ));
                    }
                }
            }
            Some(mires_outcome) => {
                mismatches.push(format!(
                    "  {}::{}: native={} vs mires={}",
                    key.0,
                    key.1,
                    native_outcome.as_str(),
                    mires_outcome.as_str()
                ));
            }
            None => {
                mismatches.push(format!(
                    "  {}::{}: native={} vs mires=MISSING",
                    key.0,
                    key.1,
                    native_outcome.as_str()
                ));
            }
        }
    }

    for (key, mires_outcome) in &mires.outcomes {
        if !native.outcomes.contains_key(key) {
            mismatches.push(format!(
                "  {}::{}: native=MISSING vs mires={}",
                key.0,
                key.1,
                mires_outcome.as_str()
            ));
        }
    }

    if native_ok != mires_ok {
        mismatches.push(format!(
            "  exit status mismatch: native_ok={native_ok} vs mires_ok={mires_ok}"
        ));
    }

    if !mismatches.is_empty() {
        return Err(MiresError::Build(format!(
            "differential check FAILED ({} mismatch(es)):\n{}",
            mismatches.len(),
            mismatches.join("\n")
        )));
    }

    let stdout_suffix = if compare_stdout {
        " (+ stdout parity)"
    } else {
        ""
    };
    println!(
        "Differential check PASSED{stdout_suffix}: {}/{} tests matched native rustc ({} passed, {} failed, {} ignored)",
        mires.outcomes.len(),
        native.outcomes.len(),
        mires.passed,
        mires.failed,
        mires.ignored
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
            .insert((bin_key.to_owned(), test_name.to_owned()), buf.join("\n"));
    }
    buf.clear();
}

/// Parse native `cargo test` output (tracking `Running ... (<exe>)` headers from stderr/stdout).
pub fn parse_native_cargo_test_output(stdout: &str, stderr: &str) -> ParsedTestRun {
    // Cargo writes `Running ... (target/debug/deps/<name>-<hash>)` on stderr and
    // test lines on stdout; extract ordered binary keys from stderr and map each
    // `running N tests` section in stdout to its corresponding binary key.
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum SectionState {
        RunningTests,
        OutputBlocks,
        SummaryList,
    }

    let headers = extract_running_binary_keys(stderr);
    let mut run = ParsedTestRun::default();
    let mut section_idx = 0usize;
    let mut current_key = headers
        .first()
        .cloned()
        .unwrap_or_else(|| "default".to_owned());
    let mut saw_first_section = false;
    let mut state = SectionState::RunningTests;
    let mut active_output_test: Option<String> = None;
    let mut output_buf: Vec<String> = Vec::new();

    for raw_line in stdout.lines() {
        let cleaned = strip_ansi_escapes(raw_line);
        let no_cr = cleaned.strip_suffix('\r').unwrap_or(&cleaned);
        let trimmed = no_cr.trim();

        if trimmed.starts_with("running ")
            && (trimmed.ends_with(" test") || trimmed.ends_with(" tests"))
        {
            if let Some(name) = active_output_test.take() {
                flush_captured_stdout(&mut run, &current_key, &name, &mut output_buf);
            }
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
            if let Some(name) = active_output_test.take() {
                flush_captured_stdout(&mut run, &current_key, &name, &mut output_buf);
            }
            parse_single_libtest_line(trimmed, &current_key, &mut run);
            state = SectionState::SummaryList;
            continue;
        }

        if trimmed == "successes:" || trimmed == "failures:" {
            if let Some(name) = active_output_test.take() {
                flush_captured_stdout(&mut run, &current_key, &name, &mut output_buf);
            }
            state = match state {
                SectionState::RunningTests => SectionState::OutputBlocks,
                SectionState::OutputBlocks | SectionState::SummaryList => SectionState::SummaryList,
            };
            continue;
        }

        match state {
            SectionState::RunningTests => {
                parse_single_libtest_line(trimmed, &current_key, &mut run);
            }
            SectionState::OutputBlocks => {
                if let Some(rest) = trimmed
                    .strip_prefix("---- ")
                    .and_then(|s| s.strip_suffix(" stdout ----"))
                {
                    if let Some(name) = active_output_test.take() {
                        flush_captured_stdout(&mut run, &current_key, &name, &mut output_buf);
                    }
                    active_output_test = Some(rest.trim().to_owned());
                } else if active_output_test.is_some() {
                    output_buf.push(no_cr.to_owned());
                }
            }
            SectionState::SummaryList => {}
        }
    }

    if let Some(name) = active_output_test.take() {
        flush_captured_stdout(&mut run, &current_key, &name, &mut output_buf);
    }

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
            let name = lhs.strip_suffix(" - should panic").unwrap_or(lhs).trim();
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
                run.outcomes
                    .insert((bin_key.to_owned(), name.to_owned()), outcome);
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

fn target_rustflags_env_name(target_name: &str) -> String {
    let upper: String = target_name
        .chars()
        .map(|c| match c {
            '-' | '.' => '_',
            other => other.to_ascii_uppercase(),
        })
        .collect();
    format!("CARGO_TARGET_{upper}_RUSTFLAGS")
}

fn fingerprint(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_owned()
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
            run.outcomes
                .get(&("my_crate".to_owned(), "a::basic".to_owned())),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            run.outcomes
                .get(&("my_crate".to_owned(), "a::panics".to_owned())),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            run.outcomes
                .get(&("my_crate".to_owned(), "a::later".to_owned())),
            Some(&TestOutcome::Ignored)
        );
        assert_eq!(
            run.outcomes
                .get(&("my_crate".to_owned(), "a::broken".to_owned())),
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
            native
                .outcomes
                .get(&("my_crate".to_owned(), "unit_ok".to_owned())),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native
                .outcomes
                .get(&("integ".to_owned(), "integ_ok".to_owned())),
            Some(&TestOutcome::Ok)
        );

        assert!(verify_differential_parity(&native, true, &native, true, false).is_ok());

        let mut broken = native.clone();
        broken.outcomes.insert(
            ("integ".to_owned(), "integ_ok".to_owned()),
            TestOutcome::Failed,
        );
        assert!(verify_differential_parity(&native, true, &broken, false, false).is_err());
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
                .get(&("my_crate".to_owned(), "a::prints".to_owned()))
                .map(String::as_str),
            Some("hello world\n  indented line")
        );
        assert_eq!(
            mires_ok
                .test_stdout
                .get(&("my_crate".to_owned(), "a::prints".to_owned()))
                .map(String::as_str),
            Some("hello world\n  indented line")
        );

        assert!(verify_differential_parity(&native, true, &mires_ok, true, true).is_ok());
        // With compare_stdout=false, stdout difference is ignored.
        assert!(verify_differential_parity(&native, true, &mires_diff, true, false).is_ok());
        // With compare_stdout=true, stdout difference is reported and fails.
        let err = verify_differential_parity(&native, true, &mires_diff, true, true)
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
                .get(&("adler2".to_owned(), "tests::bufread".to_owned())),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native
                .outcomes
                .get(&("integ_suite".to_owned(), "integ_case".to_owned())),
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
            native.outcomes.get(&(
                "shard".to_owned(),
                "coercion_box_dyn_to_ref_dyn::run".to_owned()
            )),
            Some(&TestOutcome::Ok)
        );
        assert_eq!(
            native
                .outcomes
                .get(&("shard".to_owned(), "fail_case::run".to_owned())),
            Some(&TestOutcome::Failed)
        );
        assert_eq!(
            native
                .outcomes
                .get(&("shard".to_owned(), "skip_case::run".to_owned())),
            Some(&TestOutcome::Ignored)
        );
    }

    #[test]
    fn test_build_fp_invalidates_on_jsc_link_hash_and_link_env_overrides() {
        let make_tc = |dylib_sha: &str, jsc_link_sha: &str| ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: dylib_sha.to_owned(),
            jsc_link_path: PathBuf::from("/mires/target/release/jsc-link"),
            jsc_link_sha256: jsc_link_sha.to_owned(),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc"),
            target_arg: "mires32-unwind".to_owned(),
            target_name: "mires32-unwind".to_owned(),
            is_json_target: true,
        };

        let emit_args = vec!["js-profile=dev".to_owned()];
        let link_args = [
            "js-modules=esm",
            "js-runtime=inline",
            "js-dts=off",
            "js-source-map=off",
        ];

        let base = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
        );
        let new_linker = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-2"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
        );
        let new_dylib = compute_test_build_fp(
            &make_tc("dylib-2", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[],
        );
        let with_str_prov = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("JSC_STR_PROVENANCE".to_owned(), "fat".to_owned())],
        );
        let with_witness = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("RCGJS_WITNESS_CHECK".to_owned(), "1".to_owned())],
        );
        let with_disable_passes = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &[],
            &[("JSC_DISABLE_PASSES".to_owned(), "loop_opt".to_owned())],
        );

        let with_cfgs = compute_test_build_fp(
            &make_tc("dylib-1", "jsc-link-1"),
            PanicMode::Unwind,
            &emit_args,
            &link_args,
            &["getrandom_backend=\"custom\"".to_owned()],
            &[],
        );

        assert_ne!(base, new_linker);
        assert_ne!(base, new_dylib);
        assert_ne!(base, with_str_prov);
        assert_ne!(base, with_witness);
        assert_ne!(base, with_disable_passes);
        assert_ne!(base, with_cfgs);
        assert_ne!(with_str_prov, with_witness);
        assert_ne!(with_witness, with_disable_passes);
    }

    #[test]
    fn test_settings_default_to_full_panic_fmt_even_in_release() {
        let dev = TestCliOptions {
            profile: Some(Profile::Dev),
            panic: Some(PanicMode::Unwind),
            ..Default::default()
        };
        let (p, panic, fmt, _) = resolve_test_settings(&dev);
        assert_eq!(
            (p, panic, fmt),
            (Profile::Dev, PanicMode::Unwind, PanicFmt::Full)
        );

        let release = TestCliOptions {
            release: true,
            profile: Some(Profile::ReleaseSpeed),
            panic: Some(PanicMode::Unwind),
            ..Default::default()
        };
        let (p, panic, fmt, _) = resolve_test_settings(&release);
        assert_eq!(
            (p, panic, fmt),
            (Profile::ReleaseSpeed, PanicMode::Unwind, PanicFmt::Full)
        );

        let explicit_minimal = TestCliOptions {
            release: true,
            profile: Some(Profile::ReleaseSize),
            panic: Some(PanicMode::Unwind),
            panic_fmt: Some(PanicFmt::Minimal),
            ..Default::default()
        };
        let (p, panic, fmt, _) = resolve_test_settings(&explicit_minimal);
        assert_eq!(
            (p, panic, fmt),
            (Profile::ReleaseSize, PanicMode::Unwind, PanicFmt::Minimal)
        );
    }
}
