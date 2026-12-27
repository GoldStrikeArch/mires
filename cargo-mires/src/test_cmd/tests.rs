use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::cli::{
    CfgSpec, EcmaTarget, PanicFmt, PanicMode, Profile, ProfileSelection, TestCliOptions,
    TestJsRuntime,
};
use crate::metadata;
use crate::sysroot::ToolchainInfo;

use super::parser::{
    parse_libtest_output_into, parse_native_cargo_test_output, verify_differential_parity,
    ParsedTestRun, StdoutComparison, TestKey, TestOutcome, TestRunResult,
};
use super::runner::{
    build_test_runtime_command, collect_forwarded_test_env, resolve_binary_manifest_dir,
    resolve_fixture_roots, NODE_TEST_RUNNER_JS,
};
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
    assert!(verify_differential_parity(&native_res, &native_res, StdoutComparison::Ignore).is_ok());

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
        verify_differential_parity(&native_res, &mires_diff_res, StdoutComparison::Ignore).is_ok()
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
    assert!(verify_differential_parity(&native_res, &mires_res, StdoutComparison::Exact).is_ok());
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

#[cfg(unix)]
#[test]
fn collect_forwarded_test_env_skips_non_utf8_vars_without_panicking() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStrExt;

    let host = vec![
        (OsString::from("VALID_KEY"), OsString::from("ok")),
        (
            OsString::from("BAD_VAL"),
            OsStr::from_bytes(b"broken-\xff-val").to_os_string(),
        ),
        (
            OsStr::from_bytes(b"BAD_KEY_\xfe").to_os_string(),
            OsString::from("val"),
        ),
    ];

    let env_map = collect_forwarded_test_env(None, host);
    assert_eq!(env_map.get("VALID_KEY").map(String::as_str), Some("ok"));
    assert!(!env_map.contains_key("BAD_VAL"));
    assert_eq!(env_map.len(), 1);
}
