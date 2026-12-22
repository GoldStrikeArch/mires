//! `libtest` / `mires-test` output parsing and differential outcome/stdout parity checking.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use crate::error::{MiresError, Result};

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

pub(super) fn verify_differential_parity(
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

pub(super) fn normalize_binary_key(name: &str) -> String {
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
