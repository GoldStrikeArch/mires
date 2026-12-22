use std::env;
use std::fs;
use std::path::PathBuf;

use super::env_checks::{parse_installed_components, parse_node_major_version};
use super::project::{
    analyze_project_dir, audit_generated_bindgen_files, check_project_react_version,
    count_dts_exports, detect_reachable_unsupported_stubs,
};
use super::wasm_interop::{
    analyze_wasm_interop_metadata, detect_wasm_interop_in_js, detect_wasm_interop_in_toml,
    DoctorCargoMetadata, DoctorMetadataNode, DoctorMetadataPackage, DoctorMetadataResolve,
};
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "cargo-mires-doctor-{label}-{}-{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn parses_node_versions_and_rustup_components() {
    assert_eq!(parse_node_major_version("v24.3.0"), Some(24));
    assert_eq!(parse_node_major_version("v18.19.1\n"), Some(18));
    assert_eq!(parse_node_major_version("22.0.0"), Some(22));
    assert_eq!(parse_node_major_version("invalid"), None);

    let comps = parse_installed_components(
        "cargo-aarch64-apple-darwin\nrust-src\nrustc-dev-aarch64-apple-darwin\n",
    );
    assert!(comps.rust_src);
    assert!(comps.rustc_dev);

    let minimal = parse_installed_components("rustc-x86_64-unknown-linux-gnu\n");
    assert!(!minimal.rust_src);
    assert!(!minimal.rustc_dev);
}

#[test]
fn analyzes_project_cfg_mires_and_js_companion_health() {
    let dir = temp_dir("project-health");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("lib.rs"),
        "#[cfg(mires)]\npub fn js_only() {}\n",
    )
    .unwrap();
    fs::write(
        dir.join("package.json"),
        r#"{"devDependencies": {"unplugin-mires": "^0.1.0"}}"#,
    )
    .unwrap();

    let without_check_cfg = analyze_project_dir(&dir, "[package]\nname = \"demo\"\n");
    let warn = without_check_cfg
        .check_cfg_warning
        .expect("missing check-cfg should warn");
    assert_eq!(warn.status, CheckStatus::Warn);
    assert!(warn.fix.as_deref().unwrap().contains("cfg(mires)"));

    let js_warn = without_check_cfg
        .js_project_check
        .expect("missing node_modules should warn");
    assert_eq!(js_warn.status, CheckStatus::Warn);
    assert_eq!(js_warn.fix.as_deref(), Some("npm install"));

    // Adding check-cfg in Cargo.toml + node_modules resolves both warnings.
    fs::create_dir_all(dir.join("node_modules")).unwrap();
    let with_check_cfg = analyze_project_dir(
        &dir,
        "[lints.rust]\nunexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }\n",
    );
    assert!(with_check_cfg.check_cfg_warning.is_none());
    assert_eq!(
        with_check_cfg.js_project_check.unwrap().status,
        CheckStatus::Ok
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn formats_human_and_json_reports_cleanly() {
    let report = DoctorReport::from_checks(vec![
        DoctorCheck {
            id: "a",
            category: "toolchain",
            status: CheckStatus::Ok,
            summary: "Everything ready".to_owned(),
            detail: None,
            fix: None,
        },
        DoctorCheck {
            id: "b",
            category: "rust",
            status: CheckStatus::Warn,
            summary: "Optional missing".to_owned(),
            detail: Some("Extra info".to_owned()),
            fix: Some("rustup toolchain install stable".to_owned()),
        },
    ]);
    assert_eq!(report.ok_count, 1);
    assert_eq!(report.warn_count, 1);
    assert_eq!(report.fail_count, 0);

    let text = format_human_report(&report);
    assert!(text.contains("[ok  ] Everything ready"));
    assert!(text.contains("[warn] Optional missing"));
    assert!(text.contains("fix: rustup toolchain install stable"));
    assert!(text.contains("Summary: 1 ok, 1 warning(s), 0 failed"));

    let json: serde_json::Value = serde_json::to_value(&report).unwrap();
    assert_eq!(json["ok_count"], 1);
    assert_eq!(json["warn_count"], 1);
    assert_eq!(json["fail_count"], 0);
}

#[test]
fn project_audit_helpers_detect_reachable_stubs_exports_react_version_and_bindgen_fallbacks() {
    let dir = temp_dir("project-audit");
    let js_file = dir.join("app.mjs");
    fs::write(
        &js_file,
        r#"const msg = "filesystem operations are not supported on JavaScript targets";
const thr = "spawning threads is not supported on JavaScript targets";
"#,
    )
    .unwrap();
    let hits = detect_reachable_unsupported_stubs(&[js_file]);
    let ids: Vec<&str> = hits.iter().map(|h| h.check_id).collect();
    assert_eq!(
        ids,
        vec!["project_reachability_fs", "project_reachability_thread"]
    );

    let dts = "\
export declare function greet(name: string): string;
export declare class Counter {}
export default function App(): void;
export type Helper = string;
";
    assert_eq!(count_dts_exports(dts), 3);

    // React 18 warns; React 19 passes.
    fs::write(
        dir.join("package.json"),
        r#"{"dependencies": {"react": "^18.3.1"}}"#,
    )
    .unwrap();
    let warn = check_project_react_version(&dir, &["react".to_owned()]).unwrap();
    assert_eq!(warn.status, CheckStatus::Warn);

    fs::write(
        dir.join("package.json"),
        r#"{"dependencies": {"react": "^19.0.0"}}"#,
    )
    .unwrap();
    let ok = check_project_react_version(&dir, &["react".to_owned()]).unwrap();
    assert_eq!(ok.status, CheckStatus::Ok);

    // Generated bindgen file with JsValue fallbacks warns cleanly.
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("ui.rs"),
        "//! Automatically generated by `mires-bindgen`.\npub fn f(x: JsValue, y: JsValue) {}\n",
    )
    .unwrap();
    let bindgen = audit_generated_bindgen_files(&src_dir).unwrap();
    assert_eq!(bindgen.status, CheckStatus::Warn);
    assert!(
        bindgen.summary.contains("2 `JsValue`"),
        "{}",
        bindgen.summary
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn detects_wasm_bindgen_deps_and_emits_actionable_crate_recipes() {
    let meta = DoctorCargoMetadata {
        packages: vec![
            DoctorMetadataPackage {
                id: "app#0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
            },
            DoctorMetadataPackage {
                id: "uuid#1.16.0".to_owned(),
                name: "uuid".to_owned(),
                version: "1.16.0".to_owned(),
            },
            DoctorMetadataPackage {
                id: "chrono#0.4.40".to_owned(),
                name: "chrono".to_owned(),
                version: "0.4.40".to_owned(),
            },
            DoctorMetadataPackage {
                id: "getrandom#0.3.2".to_owned(),
                name: "getrandom".to_owned(),
                version: "0.3.2".to_owned(),
            },
            DoctorMetadataPackage {
                id: "wasm-bindgen#0.2.100".to_owned(),
                name: "wasm-bindgen".to_owned(),
                version: "0.2.100".to_owned(),
            },
            DoctorMetadataPackage {
                id: "js-sys#0.3.77".to_owned(),
                name: "js-sys".to_owned(),
                version: "0.3.77".to_owned(),
            },
        ],
        resolve: Some(DoctorMetadataResolve {
            nodes: vec![
                DoctorMetadataNode {
                    id: "uuid#1.16.0".to_owned(),
                    dependencies: vec!["js-sys#0.3.77".to_owned()],
                    features: vec!["v4".to_owned(), "js".to_owned()],
                },
                DoctorMetadataNode {
                    id: "chrono#0.4.40".to_owned(),
                    dependencies: vec!["wasm-bindgen#0.2.100".to_owned()],
                    features: vec!["wasmbind".to_owned()],
                },
                DoctorMetadataNode {
                    id: "getrandom#0.3.2".to_owned(),
                    dependencies: vec!["wasm-bindgen#0.2.100".to_owned()],
                    features: vec!["wasm_js".to_owned()],
                },
            ],
        }),
    };

    let check = analyze_wasm_interop_metadata(&meta).expect("should detect wasm interop");
    assert_eq!(check.status, CheckStatus::Warn);
    assert!(check.summary.contains("wasm-bindgen"), "{}", check.summary);
    assert!(check.summary.contains("js-sys"), "{}", check.summary);
    let fix = check.fix.as_deref().unwrap();
    assert!(fix.contains("rng-getrandom"), "{fix}");
    assert!(fix.contains("features = [\"clock\", \"std\"]"), "{fix}");
    assert!(fix.contains("getrandom_backend=\"custom\""), "{fix}");

    // Clean metadata returns None.
    let clean = DoctorCargoMetadata {
        packages: vec![DoctorMetadataPackage {
            id: "app#0.1.0".to_owned(),
            name: "app".to_owned(),
            version: "0.1.0".to_owned(),
        }],
        resolve: Some(DoctorMetadataResolve { nodes: vec![] }),
    };
    assert!(analyze_wasm_interop_metadata(&clean).is_none());

    // Fallback TOML scan detects direct wasm-bindgen / uuid js / chrono wasmbind.
    let toml_hit = detect_wasm_interop_in_toml(
        r#"[dependencies]
uuid = { version = "1", features = ["v4", "js"] }
chrono = { version = "0.4", features = ["wasmbind"] }
web-sys = "0.3"
"#,
    )
    .expect("toml fallback should detect wasm crates/features");
    let toml_fix = toml_hit.fix.as_deref().unwrap();
    assert!(toml_fix.contains("rng-getrandom"), "{toml_fix}");
    assert!(toml_fix.contains("clock"), "{toml_fix}");
    assert!(toml_fix.contains("mires-web"), "{toml_fix}");

    // Emitted JS scan detects __wbindgen_ markers.
    let dir = temp_dir("wasm-js-scan");
    let js_file = dir.join("app.mjs");
    fs::write(
        &js_file,
        "export function f() { return __wbindgen_throw(); }\n",
    )
    .unwrap();
    let js_hit = detect_wasm_interop_in_js(&[js_file]).expect("should flag wasm-bindgen JS");
    assert_eq!(js_hit.status, CheckStatus::Warn);
    let _ = fs::remove_dir_all(&dir);
}
