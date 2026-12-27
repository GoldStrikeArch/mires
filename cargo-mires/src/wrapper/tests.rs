use std::path::PathBuf;

use crate::cli::{CfgSpec, PanicMode, Sha256Hex};
use crate::sysroot::TargetSpec;

use super::rewrite::{
    has_cfg, predict_dep_info_path, resolve_rustc_threads, rewrite_args, rewrite_args_with_threads,
    TEST_MAIN_ROOT_SENTINEL,
};
use super::*;

fn sample_codegen() -> CodegenConfig {
    CodegenConfig {
        backend: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
        producer: Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap(),
        overflow_checks: false,
        debug_assertions: false,
        codegen_units: 1,
        emit_args: vec!["js-profile=release-speed".to_owned()],
        link_args: vec![
            "js-modules=esm".to_owned(),
            "js-runtime=inline".to_owned(),
            "js-dts=on".to_owned(),
            "js-source-map=on".to_owned(),
        ],
        mires_link: PathBuf::from("/mires/target/release/mires-link"),
    }
}

fn sample_config(mode: WrapperMode) -> WrapperConfig {
    WrapperConfig {
        mode,
        target: TargetSpec::Json {
            spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
            name: "mires32-unwind".to_owned(),
        },
        sysroot: PathBuf::from("/mires/build/sysroots/abc123"),
        panic: PanicMode::Unwind,
        cfgs: Vec::new(),
        verbose: false,
        parent_env: None,
    }
}

fn sample_build_config() -> WrapperConfig {
    sample_config(WrapperMode::Build {
        codegen: sample_codegen(),
        record_file: None,
    })
}

fn sample_test_config() -> WrapperConfig {
    sample_config(WrapperMode::Test {
        codegen: sample_codegen(),
    })
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn host_probe_v_version_passes_through_without_backend() {
    let cfg = sample_build_config();
    let args = strs(&["-vV"]);
    let res = rewrite_args(&args, &cfg);
    assert_eq!(
        res,
        RewrittenAction::Passthrough {
            kind: InvocationKind::Probe {
                target_matches: false,
                prints_cfg: false
            },
            args,
        }
    );
}

#[test]
fn target_probe_adds_cfg_mires_and_unstable_options_but_no_backend() {
    let cfg = sample_build_config();
    let args = strs(&[
        "-",
        "--crate-name",
        "___",
        "--print=file-names",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--print=sysroot",
        "--print=cfg",
    ]);
    let res = rewrite_args(&args, &cfg);
    assert!(matches!(
        res,
        RewrittenAction::Passthrough {
            kind: InvocationKind::Probe {
                target_matches: true,
                prints_cfg: true
            },
            ..
        }
    ));
    assert!(res.args().contains(&"-Zunstable-options".to_owned()));
    assert!(res.args().windows(2).any(|w| w == ["--cfg", "mires"]));
    assert!(!res
        .args()
        .iter()
        .any(|a| a.starts_with("-Zcodegen-backend=")));
    assert!(!res.args().iter().any(|a| a.starts_with("--sysroot")));
}

#[test]
fn host_crate_and_proc_macro_compile_completely_unmodified() {
    let cfg = sample_build_config();
    let args = strs(&[
        "--crate-name",
        "serde_derive",
        "--crate-type",
        "proc-macro",
        "-C",
        "codegen-units=16",
        "-C",
        "debuginfo=2",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    assert_eq!(
        res,
        RewrittenAction::Passthrough {
            kind: InvocationKind::Host,
            args,
        }
    );
}

#[test]
fn target_rlib_filters_conflicting_codegen_flags_and_omits_link_only_args() {
    let cfg = sample_build_config();
    let args = strs(&[
        "--crate-name",
        "my_dep",
        "--crate-type",
        "rlib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "-C",
        "codegen-units=16",
        "-Cdebuginfo=2",
        "-C",
        "panic=abort",
        "-Coverflow-checks=on",
        "-C",
        "debug-assertions=on",
        "-Clto=thin",
        "-C",
        "lto",
        "-C",
        "metadata=deadbeef",
        "--cfg",
        "mires_build_fp=\"1234\"",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    let RewrittenAction::Codegen {
        kind,
        args: out_args,
        link,
        program_output,
    } = res
    else {
        panic!("expected Codegen action");
    };
    assert_eq!(kind, InvocationKind::Target { is_program: false });
    assert_eq!(
        link,
        LinkMode::Direct {
            mires_link: PathBuf::from("/mires/target/release/mires-link")
        }
    );
    assert_eq!(program_output, None);

    // Conflicting Cargo flags were stripped
    assert!(!out_args.iter().any(|a| a == "codegen-units=16"));
    assert!(!out_args.iter().any(|a| a == "-Cdebuginfo=2"));
    assert!(!out_args.iter().any(|a| a == "panic=abort"));
    assert!(!out_args.iter().any(|a| a == "-Coverflow-checks=on"));
    assert!(!out_args.iter().any(|a| a == "debug-assertions=on"));
    assert!(!out_args.iter().any(|a| a.contains("lto")));
    assert!(!out_args.iter().any(|a| a.starts_with("mires_build_fp=")));

    // Non-conflicting Cargo metadata preserved
    assert!(out_args
        .windows(2)
        .any(|w| w == ["-C", "metadata=deadbeef"]));

    // Required Mires flags injected
    assert!(out_args.contains(
        &"-Zcodegen-backend=/mires/target/release/librustc_codegen_mires.dylib".to_owned()
    ));
    assert!(out_args.contains(&"--sysroot=/mires/build/sysroots/abc123".to_owned()));
    assert!(out_args.contains(&"-Ccodegen-units=1".to_owned()));
    assert!(out_args.contains(&"-Cpanic=unwind".to_owned()));
    assert!(out_args.contains(&"-Coverflow-checks=off".to_owned()));
    assert!(out_args.contains(&"-Cdebug-assertions=off".to_owned()));
    assert!(out_args.contains(&"-Cdebuginfo=0".to_owned()));
    assert!(out_args.contains(&"-Cllvm-args=js-profile=release-speed".to_owned()));

    // Link-only args NOT passed to rlib
    assert!(!out_args.contains(&"-Cllvm-args=js-modules=esm".to_owned()));
    assert!(!out_args.contains(&"-Cllvm-args=js-runtime=inline".to_owned()));
}

#[test]
fn dev_mode_enables_overflow_checks_and_debug_assertions_while_release_disables_them() {
    let mut dev_cfg = sample_build_config();
    let dev_cg = dev_cfg.mode.codegen_mut().unwrap();
    dev_cg.overflow_checks = true;
    dev_cg.debug_assertions = true;
    let args = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "-Coverflow-checks=off",
        "-C",
        "debug-assertions=off",
        "src/lib.rs",
    ]);
    let dev_res = rewrite_args(&args, &dev_cfg);
    assert!(dev_res.args().contains(&"-Coverflow-checks=on".to_owned()));
    assert!(dev_res.args().contains(&"-Cdebug-assertions=on".to_owned()));
    assert!(!dev_res.args().contains(&"-Coverflow-checks=off".to_owned()));
    assert!(!dev_res
        .args()
        .contains(&"-Cdebug-assertions=off".to_owned()));

    let mut rel_cfg = sample_build_config();
    let rel_cg = rel_cfg.mode.codegen_mut().unwrap();
    rel_cg.overflow_checks = false;
    rel_cg.debug_assertions = false;
    let rel_res = rewrite_args(&args, &rel_cfg);
    assert!(rel_res.args().contains(&"-Coverflow-checks=off".to_owned()));
    assert!(rel_res
        .args()
        .contains(&"-Cdebug-assertions=off".to_owned()));
    assert!(!rel_res.args().contains(&"-Coverflow-checks=on".to_owned()));
    assert!(!rel_res.args().contains(&"-Cdebug-assertions=on".to_owned()));
}

#[test]
fn target_cdylib_receives_link_args_and_predicts_output_path() {
    let cfg = sample_build_config();
    let args = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--out-dir",
        "/ws/target/mires32-unwind/release/deps",
        "-C",
        "extra-filename=-99aa",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    let RewrittenAction::Codegen {
        kind,
        args: out_args,
        link,
        program_output,
    } = res
    else {
        panic!("expected Codegen action");
    };
    assert_eq!(kind, InvocationKind::Target { is_program: true });
    assert!(matches!(link, LinkMode::Direct { .. }));
    assert!(out_args.contains(&"-Cllvm-args=js-modules=esm".to_owned()));
    assert!(out_args.contains(&"-Cllvm-args=js-runtime=inline".to_owned()));
    assert!(out_args.contains(&"-Cllvm-args=js-dts=on".to_owned()));
    assert!(out_args.contains(&"-Cllvm-args=js-source-map=on".to_owned()));
    assert_eq!(
        program_output,
        Some(ProgramOutputPaths {
            raw_output: PathBuf::from("/ws/target/mires32-unwind/release/deps/my_app-99aa"),
            cargo_expected: PathBuf::from(
                "/ws/target/mires32-unwind/release/deps/my_app-99aa.wasm"
            ),
        })
    );
}

#[test]
fn test_mode_marks_dash_dash_test_as_program_and_injects_sentinel_root() {
    let cfg = sample_test_config();
    let args = strs(&[
        "--crate-name",
        "shared",
        "--test",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--out-dir",
        "/ws/target/mires32-unwind/debug/deps",
        "-C",
        "extra-filename=-1122",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    let RewrittenAction::Codegen {
        kind,
        args: out_args,
        link,
        ..
    } = res
    else {
        panic!("expected Codegen action");
    };
    assert_eq!(kind, InvocationKind::Target { is_program: true });
    assert_eq!(
        link,
        LinkMode::TestWrapper {
            real_mires_link: PathBuf::from("/mires/target/release/mires-link"),
            crate_name: Some("shared".to_owned()),
        }
    );
    assert!(out_args.contains(&format!("-Cllvm-args=js-root={TEST_MAIN_ROOT_SENTINEL}")));
}

#[test]
fn link_wrapper_forwards_args_and_appends_test_main_flag() {
    let base = strs(&["--manifest", "/tmp/shared.manifest"]);
    assert_eq!(
        build_link_wrapper_args(&base, Some("shared")),
        strs(&[
            "--manifest",
            "/tmp/shared.manifest",
            "--test-main",
            "shared"
        ])
    );
    assert_eq!(build_link_wrapper_args(&base, None), base);
    assert_eq!(build_link_wrapper_args(&base, Some("")), base);

    let already_split = strs(&[
        "--manifest",
        "/tmp/shared.manifest",
        "--test-main",
        "existing",
    ]);
    assert_eq!(
        build_link_wrapper_args(&already_split, Some("shared")),
        already_split
    );

    let already_inline = strs(&["--manifest", "/tmp/shared.manifest", "--test-main=existing"]);
    assert_eq!(
        build_link_wrapper_args(&already_inline, Some("shared")),
        already_inline
    );
}

#[test]
fn check_mode_omits_codegen_backend_and_keeps_sysroot_and_cfg_mires() {
    let cfg = sample_config(WrapperMode::Check);
    let args = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "lib",
        "--emit=dep-info,metadata",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    assert!(matches!(
        res,
        RewrittenAction::Passthrough {
            kind: InvocationKind::Target { is_program: false },
            ..
        }
    ));
    assert!(!res
        .args()
        .iter()
        .any(|a| a.starts_with("-Zcodegen-backend=")));
    assert!(res
        .args()
        .contains(&"--sysroot=/mires/build/sysroots/abc123".to_owned()));
    assert!(res.args().contains(&"-Cpanic=unwind".to_owned()));
    assert!(res.args().windows(2).any(|w| w == ["--cfg", "mires"]));
    assert!(res.args().contains(&"--check-cfg=cfg(mires)".to_owned()));
}

#[test]
fn custom_cfgs_forward_to_probes_check_and_build_without_duplication() {
    let mut cfg = sample_build_config();
    cfg.cfgs = vec![
        CfgSpec::parse("web_client").unwrap(),
        CfgSpec::parse("mode=\"csr\"").unwrap(),
    ];

    let probe_args = strs(&[
        "-",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--print=cfg",
    ]);
    let probe_res = rewrite_args(&probe_args, &cfg);
    assert!(probe_res
        .args()
        .windows(2)
        .any(|w| w == ["--cfg", "web_client"]));
    assert!(probe_res
        .args()
        .windows(2)
        .any(|w| w == ["--cfg", "mode=\"csr\""]));

    let target_args = strs(&[
        "--crate-name",
        "app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--cfg",
        "web_client",
        "--check-cfg=cfg(web_client)",
        "src/lib.rs",
    ]);
    let build_res = rewrite_args(&target_args, &cfg);
    assert_eq!(
        build_res
            .args()
            .windows(2)
            .filter(|w| *w == ["--cfg", "web_client"])
            .count(),
        1
    );
    assert!(build_res
        .args()
        .windows(2)
        .any(|w| w == ["--cfg", "mode=\"csr\""]));
    assert!(build_res
        .args()
        .contains(&"--check-cfg=cfg(mode,values(any()))".to_owned()));

    cfg.mode = WrapperMode::Check;
    let check_res = rewrite_args(&target_args, &cfg);
    assert!(check_res
        .args()
        .windows(2)
        .any(|w| w == ["--cfg", "mode=\"csr\""]));
    assert!(check_res
        .args()
        .contains(&"--check-cfg=cfg(mode,values(any()))".to_owned()));
}

#[test]
fn synthetic_link_and_build_fingerprint_cfgs_are_stripped_in_both_forms() {
    let cfg = sample_build_config();
    let args = strs(&[
        "--crate-name",
        "app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--cfg",
        "mires_build_fp=\"1111222233334444\"",
        "--cfg=mires_build_fp=\"5555666677778888\"",
        "--cfg",
        "mires_link_fp=\"aaaabbbbccccdddd\"",
        "--cfg=mires_link_fp=\"eeeeffff00001111\"",
        "--cfg",
        "user_feature",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&args, &cfg);
    assert_eq!(res.kind(), InvocationKind::Target { is_program: true });
    assert!(
        !res.args()
            .iter()
            .any(|arg| arg.contains("mires_build_fp") || arg.contains("mires_link_fp")),
        "synthetic fingerprint cfgs must be stripped before invoking rustc: {:?}",
        res.args()
    );
    assert!(res
        .args()
        .windows(2)
        .any(|window| window == ["--cfg", "user_feature"]));
}

#[test]
fn wrapper_config_json_round_trips_special_chars_and_validates_modes() {
    let mut cfg = sample_build_config();
    if let WrapperMode::Build {
        codegen,
        record_file,
    } = &mut cfg.mode
    {
        codegen.overflow_checks = true;
        codegen.debug_assertions = true;
        codegen
            .link_args
            .push("js-cache-dir=/tmp/cache\nline2".to_owned());
        *record_file = Some(PathBuf::from("/tmp/rec file.txt"));
    }
    cfg.sysroot = PathBuf::from("/tmp/path with spaces\nand newline/sysroot");
    cfg.cfgs = vec![
        CfgSpec::parse("client").unwrap(),
        CfgSpec::parse("mode=\"csr\"").unwrap(),
    ];
    cfg.verbose = true;

    let json = cfg.to_env_json().unwrap();
    let parsed = WrapperConfig::from_env_json(&json).unwrap();
    assert_eq!(parsed, cfg);

    // Check mode carries no backend/producer/mires_link fields at all.
    let check_cfg = WrapperConfig {
        mode: WrapperMode::Check,
        target: TargetSpec::Builtin {
            name: "wasm32-unknown-unknown".to_owned(),
        },
        sysroot: PathBuf::from("/mires/sysroot"),
        panic: PanicMode::Abort,
        cfgs: vec![CfgSpec::parse("foo").unwrap()],
        verbose: false,
        parent_env: None,
    };
    let check_json = check_cfg.to_env_json().unwrap();
    assert_eq!(
        WrapperConfig::from_env_json(&check_json).unwrap(),
        check_cfg
    );

    // Build mode rejects empty backend/mires_link.
    let invalid_build = WrapperConfig {
        mode: WrapperMode::Build {
            codegen: CodegenConfig {
                backend: PathBuf::new(),
                producer: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
                overflow_checks: false,
                debug_assertions: false,
                codegen_units: 1,
                emit_args: Vec::new(),
                link_args: Vec::new(),
                mires_link: PathBuf::new(),
            },
            record_file: None,
        },
        ..check_cfg
    };
    let bad_json = invalid_build.to_env_json().unwrap();
    assert!(WrapperConfig::from_env_json(&bad_json).is_err());

    // Malformed JSON is rejected cleanly.
    assert!(WrapperConfig::from_env_json("not-json").is_err());
}

#[test]
fn getrandom_wasm_js_feature_stripped_only_under_custom_backend() {
    let mut custom_cfg = sample_build_config();
    custom_cfg.cfgs =
        vec![CfgSpec::parse(crate::build_cmd::DEFAULT_GETRANDOM_BACKEND_CFG).unwrap()];

    let gr_args = strs(&[
        "--crate-name",
        "getrandom",
        "--crate-type",
        "lib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--cfg",
        "feature=\"wasm_js\"",
        "--cfg=feature=\"std\"",
        "src/lib.rs",
    ]);
    let res = rewrite_args(&gr_args, &custom_cfg);
    assert!(
        !has_cfg(res.args(), "feature=\"wasm_js\""),
        "getrandom wasm_js feature must be stripped when getrandom_backend=\"custom\" is active: {:?}",
        res.args()
    );
    assert!(has_cfg(res.args(), "feature=\"std\""));
    assert!(has_cfg(
        res.args(),
        crate::build_cmd::DEFAULT_GETRANDOM_BACKEND_CFG
    ));

    // Explicit user opt-in to getrandom_backend="wasm_js" keeps feature="wasm_js".
    let mut wasm_js_cfg = sample_build_config();
    wasm_js_cfg.cfgs = vec![CfgSpec::parse("getrandom_backend=\"wasm_js\"").unwrap()];
    let res_opt_in = rewrite_args(&gr_args, &wasm_js_cfg);
    assert!(has_cfg(res_opt_in.args(), "feature=\"wasm_js\""));

    // Non-getrandom crates keep their own feature="wasm_js" untouched.
    let other_args = strs(&[
        "--crate-name",
        "ahash",
        "--crate-type",
        "lib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--cfg",
        "feature=\"wasm_js\"",
        "src/lib.rs",
    ]);
    let res_other = rewrite_args(&other_args, &custom_cfg);
    assert!(has_cfg(res_other.args(), "feature=\"wasm_js\""));
}

#[test]
fn codegen_units_is_emitted_from_config_and_clamped_to_at_least_one() {
    let args = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "-C",
        "codegen-units=256",
        "src/lib.rs",
    ]);

    let mut dev_cfg = sample_build_config();
    dev_cfg.mode.codegen_mut().unwrap().codegen_units = 16;
    let dev_res = rewrite_args(&args, &dev_cfg);
    assert!(dev_res.args().contains(&"-Ccodegen-units=16".to_owned()));
    assert!(!dev_res.args().iter().any(|a| a == "codegen-units=256"));
    assert!(!dev_res.args().contains(&"-Ccodegen-units=1".to_owned()));

    let mut custom_cfg = sample_build_config();
    custom_cfg.mode.codegen_mut().unwrap().codegen_units = 8;
    let custom_res = rewrite_args(&args, &custom_cfg);
    assert!(custom_res.args().contains(&"-Ccodegen-units=8".to_owned()));

    let mut zero_cfg = sample_build_config();
    zero_cfg.mode.codegen_mut().unwrap().codegen_units = 0;
    let zero_res = rewrite_args(&args, &zero_cfg);
    assert!(zero_res.args().contains(&"-Ccodegen-units=1".to_owned()));
    assert!(!zero_res.args().contains(&"-Ccodegen-units=0".to_owned()));
}

#[test]
fn codegen_config_json_defaults_missing_codegen_units_to_one() {
    let mut cfg = sample_build_config();
    cfg.mode.codegen_mut().unwrap().codegen_units = 16;
    let mut value: serde_json::Value = serde_json::to_value(&cfg).unwrap();
    assert_eq!(value["mode"]["build"]["codegen"]["codegen_units"], 16);

    value["mode"]["build"]["codegen"]
        .as_object_mut()
        .unwrap()
        .remove("codegen_units");
    let parsed = WrapperConfig::from_env_json(&value.to_string()).unwrap();
    assert_eq!(parsed.mode.codegen().unwrap().codegen_units, 1);
}

#[test]
fn adaptive_z_threads_selects_primary_and_dep_counts_and_respects_overrides() {
    let primary_args = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "src/lib.rs",
    ]);
    let dep_split_args = strs(&[
        "--crate-name",
        "serde",
        "--crate-type",
        "lib",
        "--cap-lints",
        "allow",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "src/lib.rs",
    ]);
    let dep_inline_args = strs(&[
        "--crate-name",
        "serde",
        "--crate-type",
        "lib",
        "--cap-lints=allow",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "src/lib.rs",
    ]);

    // Single-core hosts omit `-Zthreads`.
    assert_eq!(resolve_rustc_threads(&primary_args, None, 1), None);
    assert_eq!(resolve_rustc_threads(&dep_split_args, None, 1), None);

    // Primary / local workspace crates scale up to `cpus.min(8)`.
    assert_eq!(resolve_rustc_threads(&primary_args, None, 2), Some(2));
    assert_eq!(resolve_rustc_threads(&primary_args, None, 6), Some(6));
    assert_eq!(resolve_rustc_threads(&primary_args, None, 12), Some(8));

    // Dependency crates (`--cap-lints=allow` or `--cap-lints allow`) clamp to `(cpus / 2).clamp(2, 4)`.
    assert_eq!(resolve_rustc_threads(&dep_split_args, None, 2), Some(2));
    assert_eq!(resolve_rustc_threads(&dep_split_args, None, 4), Some(2));
    assert_eq!(resolve_rustc_threads(&dep_split_args, None, 6), Some(3));
    assert_eq!(resolve_rustc_threads(&dep_split_args, None, 12), Some(4));
    assert_eq!(resolve_rustc_threads(&dep_inline_args, None, 12), Some(4));

    // `MIRES_RUSTC_THREADS` overrides: `0`, `1`, and falsy disable; `>= 2` forces exact count.
    for disabled in ["0", "1", "false", "off", "no", " 0 ", "FALSE"] {
        assert_eq!(
            resolve_rustc_threads(&primary_args, Some(disabled), 12),
            None,
            "override={disabled:?}"
        );
        assert_eq!(
            resolve_rustc_threads(&dep_split_args, Some(disabled), 12),
            None,
            "override={disabled:?}"
        );
    }
    assert_eq!(resolve_rustc_threads(&primary_args, Some("4"), 12), Some(4));
    assert_eq!(
        resolve_rustc_threads(&dep_split_args, Some("4"), 12),
        Some(4)
    );

    // Target build and check invocations inject `-Zthreads=<N>`.
    let build_cfg = sample_build_config();
    let build_primary = rewrite_args_with_threads(&primary_args, &build_cfg, None, 12);
    assert!(build_primary.args().contains(&"-Zthreads=8".to_owned()));

    let build_dep = rewrite_args_with_threads(&dep_split_args, &build_cfg, None, 12);
    assert!(build_dep.args().contains(&"-Zthreads=4".to_owned()));

    let build_disabled = rewrite_args_with_threads(&primary_args, &build_cfg, Some("0"), 12);
    assert!(!build_disabled
        .args()
        .iter()
        .any(|a| a.starts_with("-Zthreads")));

    let build_override = rewrite_args_with_threads(&primary_args, &build_cfg, Some("4"), 12);
    assert!(build_override.args().contains(&"-Zthreads=4".to_owned()));

    let check_cfg = sample_config(WrapperMode::Check);
    let check_primary = rewrite_args_with_threads(&primary_args, &check_cfg, None, 12);
    assert!(check_primary.args().contains(&"-Zthreads=8".to_owned()));

    // Explicit user `-Zthreads=...` or `-Z threads=...` is preserved without duplicating.
    let explicit_inline = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "-Zthreads=3",
        "src/lib.rs",
    ]);
    let res_inline = rewrite_args_with_threads(&explicit_inline, &build_cfg, None, 12);
    assert_eq!(
        res_inline
            .args()
            .iter()
            .filter(|a| a.starts_with("-Zthreads"))
            .count(),
        1
    );
    assert!(res_inline.args().contains(&"-Zthreads=3".to_owned()));

    let explicit_split = strs(&[
        "--crate-name",
        "my_app",
        "--crate-type",
        "cdylib",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "-Z",
        "threads=5",
        "src/lib.rs",
    ]);
    let res_split = rewrite_args_with_threads(&explicit_split, &build_cfg, Some("4"), 12);
    assert!(!res_split.args().iter().any(|a| a.starts_with("-Zthreads")));
    assert!(res_split
        .args()
        .windows(2)
        .any(|w| w == ["-Z", "threads=5"]));

    // Host proc-macros and probes NEVER receive `-Zthreads`.
    let host_args = strs(&[
        "--crate-name",
        "serde_derive",
        "--crate-type",
        "proc-macro",
        "src/lib.rs",
    ]);
    let host_res = rewrite_args_with_threads(&host_args, &build_cfg, Some("4"), 12);
    assert!(!host_res.args().iter().any(|a| a.starts_with("-Zthreads")));

    let probe_args = strs(&[
        "-",
        "--target",
        "/mires/targets/mires32-unwind.json",
        "--print=cfg",
    ]);
    let probe_res = rewrite_args_with_threads(&probe_args, &build_cfg, Some("4"), 12);
    assert!(!probe_res.args().iter().any(|a| a.starts_with("-Zthreads")));
}

#[test]
fn bridge_program_output_hard_links_and_overwrites_existing_cargo_expected() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-bridge").unwrap();
    let raw = dir.path().join("my_app-1234");
    let expected = dir.path().join("my_app-1234.wasm");
    fs::write(&raw, b"v1-js").unwrap();
    fs::write(&expected, b"stale-js").unwrap();

    let paths = ProgramOutputPaths {
        raw_output: raw.clone(),
        cargo_expected: expected.clone(),
    };
    let bridged = bridge_program_output(&paths);
    assert_eq!(bridged, Some(raw));
    assert_eq!(fs::read(&expected).unwrap(), b"v1-js");
}

#[test]
fn predicts_dep_info_paths_for_out_dir_explicit_emit_and_dash_o() {
    let out_dir_paths = ProgramOutputPaths {
        raw_output: PathBuf::from("/t/deps/my_app-99aa"),
        cargo_expected: PathBuf::from("/t/deps/my_app-99aa.wasm"),
    };
    assert_eq!(
        predict_dep_info_path(&strs(&["--emit=dep-info,link"]), &out_dir_paths),
        Some(PathBuf::from("/t/deps/my_app-99aa.d"))
    );
    assert_eq!(
        predict_dep_info_path(
            &strs(&["--emit", "dep-info=/custom/out.d,link"]),
            &out_dir_paths
        ),
        Some(PathBuf::from("/custom/out.d"))
    );
    assert_eq!(
        predict_dep_info_path(&strs(&["--emit=link"]), &out_dir_paths),
        None
    );

    let dash_o_paths = ProgramOutputPaths {
        raw_output: PathBuf::from("/t/out/app.mjs"),
        cargo_expected: PathBuf::from("/t/out/app.mjs"),
    };
    assert_eq!(
        predict_dep_info_path(&strs(&["--emit=dep-info,link"]), &dash_o_paths),
        Some(PathBuf::from("/t/out/app.d"))
    );
}

#[test]
fn captured_env_blocks_cargo_secrets_and_preserves_cargo_injected_config_env() {
    let parent_vars = vec![
        (
            OsString::from("CARGO_REGISTRY_TOKEN"),
            OsString::from("super-secret-crates-io-token"),
        ),
        (
            OsString::from("CARGO_REGISTRIES_PRIVATE_TOKEN"),
            OsString::from("super-secret-private-token"),
        ),
        (
            OsString::from("CARGO_HTTP_PROXY"),
            OsString::from("http://alice:hunter2@proxy.internal:8080"),
        ),
        (OsString::from("CARGO_NET_OFFLINE"), OsString::from("true")),
        (OsString::from("USER_SHELL_VAR"), OsString::from("outer")),
        (OsString::from("FORCED_ENV"), OsString::from("from_shell")),
        (OsString::from("PATH"), OsString::from("/usr/bin")),
    ];
    let parent_snap = ParentEnvSnapshot::from_os_vars("test-salt-123".to_owned(), parent_vars);

    // Ensure ParentEnvSnapshot JSON contains ZERO plaintext outer secrets or keys.
    let snap_json = serde_json::to_string(&parent_snap).unwrap();
    for secret in [
        "super-secret-crates-io-token",
        "super-secret-private-token",
        "hunter2",
        "CARGO_REGISTRY_TOKEN",
        "CARGO_REGISTRIES_PRIVATE_TOKEN",
    ] {
        assert!(
            !snap_json.contains(secret),
            "ParentEnvSnapshot must never contain plaintext `{secret}`: {snap_json}"
        );
    }

    // Child environment seen by RUSTC_WRAPPER after Cargo injected package vars + `.cargo/config.toml` `[env]`.
    let wrapper_vars = vec![
        (
            OsString::from("CARGO_REGISTRY_TOKEN"),
            OsString::from("super-secret-crates-io-token"),
        ),
        (
            OsString::from("CARGO_REGISTRIES_PRIVATE_TOKEN"),
            OsString::from("super-secret-private-token"),
        ),
        (
            OsString::from("CARGO_HTTP_PROXY"),
            OsString::from("http://alice:hunter2@proxy.internal:8080"),
        ),
        (OsString::from("CARGO_NET_OFFLINE"), OsString::from("true")),
        (OsString::from("USER_SHELL_VAR"), OsString::from("outer")),
        // Overridden by Cargo `[env] FORCED_ENV = { value = "from_config", force = true }`
        (OsString::from("FORCED_ENV"), OsString::from("from_config")),
        // Added by Cargo `[env] API_BASE = "https://api.example"`
        (
            OsString::from("API_BASE"),
            OsString::from("https://api.example"),
        ),
        // Runtime/loader var mutated by Cargo (must NOT be captured as `[env]`)
        (
            OsString::from("PATH"),
            OsString::from("/cargo/bin:/usr/bin"),
        ),
        (
            OsString::from("DYLD_FALLBACK_LIBRARY_PATH"),
            OsString::from("/ws/target/debug/deps"),
        ),
        // Standard non-secret Cargo build-time vars
        (OsString::from("CARGO"), OsString::from("/usr/bin/cargo")),
        (OsString::from("CARGO_PKG_NAME"), OsString::from("demo")),
        (OsString::from("CARGO_CRATE_NAME"), OsString::from("demo")),
        (
            OsString::from("CARGO_MANIFEST_DIR"),
            OsString::from("/ws/demo"),
        ),
        (OsString::from("CARGO_FEATURE_JSON"), OsString::from("1")),
        (OsString::from("MIRES_CACHE_DIR"), OsString::from("/cache")),
        (OsString::from("CARGO_MAKEFLAGS"), OsString::from("-j8")),
    ];

    let captured = collect_captured_rustc_env_from(
        Path::new("/bin/mires-link"),
        Some(&parent_snap),
        wrapper_vars,
    )
    .expect("capture should succeed");

    // Secrets & control vars MUST NEVER appear in captured env.
    for forbidden in [
        "CARGO_REGISTRY_TOKEN",
        "CARGO_REGISTRIES_PRIVATE_TOKEN",
        "CARGO_HTTP_PROXY",
        "CARGO_NET_OFFLINE",
        "CARGO_MAKEFLAGS",
        "USER_SHELL_VAR",
        "PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
    ] {
        assert!(
            !captured.env.contains_key(forbidden),
            "forbidden var `{forbidden}` leaked into captured env: {:?}",
            captured.env
        );
    }

    // Standard allowlisted build vars are preserved.
    assert_eq!(
        captured.env.get("CARGO_PKG_NAME").map(String::as_str),
        Some("demo")
    );
    assert_eq!(
        captured.env.get("CARGO_FEATURE_JSON").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        captured.env.get("MIRES_CACHE_DIR").map(String::as_str),
        Some("/cache")
    );
    assert_eq!(
        captured.env.get("MIRES_LINK_BIN").map(String::as_str),
        Some("/bin/mires-link")
    );

    // Cargo-injected `[env]` vars are captured AND tracked in `cargo_injected_keys`.
    assert_eq!(
        captured.env.get("API_BASE").map(String::as_str),
        Some("https://api.example")
    );
    assert_eq!(
        captured.env.get("FORCED_ENV").map(String::as_str),
        Some("from_config")
    );
    assert_eq!(
        captured.cargo_injected_keys,
        vec!["API_BASE".to_owned(), "FORCED_ENV".to_owned()]
    );
}

#[cfg(unix)]
#[test]
fn captured_env_ignores_unrelated_non_utf8_and_fails_closed_on_injected_non_utf8() {
    use std::os::unix::ffi::OsStrExt;

    let bad_val = OsStr::from_bytes(b"raw-\xff-bytes").to_os_string();
    let bad_key = OsStr::from_bytes(b"RAW_KEY_\xfe").to_os_string();

    let parent_snap = ParentEnvSnapshot::from_os_vars(
        "salt-non-utf8".to_owned(),
        vec![
            (OsString::from("BAD_OUTER"), bad_val.clone()),
            (bad_key.clone(), OsString::from("outer")),
        ],
    );

    // 1. Unrelated non-UTF-8 outer env vars do NOT panic or block capture.
    let ok = collect_captured_rustc_env_from(
        Path::new("/bin/mires-link"),
        Some(&parent_snap),
        vec![
            (OsString::from("BAD_OUTER"), bad_val.clone()),
            (bad_key, OsString::from("outer")),
            (OsString::from("CARGO_PKG_NAME"), OsString::from("demo")),
            (OsString::from("PATH"), bad_val.clone()),
        ],
    )
    .expect("unrelated non-UTF-8 vars must not fail capture");
    assert_eq!(
        ok.env.get("CARGO_PKG_NAME").map(String::as_str),
        Some("demo")
    );
    assert!(!ok.env.contains_key("BAD_OUTER"));

    // 2. Non-UTF-8 value injected by Cargo `[env]` MUST fail closed (`None`).
    let injected_non_utf8 = collect_captured_rustc_env_from(
        Path::new("/bin/mires-link"),
        Some(&parent_snap),
        vec![(OsString::from("INJECTED_NON_UTF8"), bad_val)],
    );
    assert!(
        injected_non_utf8.is_none(),
        "Cargo-injected non-UTF-8 env var must fail closed"
    );
}
