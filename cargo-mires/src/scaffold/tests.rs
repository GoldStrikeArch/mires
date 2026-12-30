use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "cargo-mires-scaffold-{label}-{}-{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn validates_package_names() {
    assert_eq!(validate_package_name("my-app").unwrap(), "my-app");
    assert_eq!(validate_package_name("demo_123").unwrap(), "demo_123");
    assert!(validate_package_name("").is_err());
    assert!(validate_package_name("123app").is_err());
    assert!(validate_package_name("-leading").is_err());
    assert!(validate_package_name("trailing-").is_err());
    assert!(validate_package_name("bad space").is_err());
    assert!(validate_package_name("match").is_err());
    assert!(validate_package_name("async").is_err());
}

#[test]
fn scaffolds_all_templates_with_new_and_mires_path() {
    let fake_root = temp_dir("mires-root");
    fs::create_dir_all(&fake_root).unwrap();

    for (template, expected_files) in [
        (
            ScaffoldTemplate::Lib,
            vec![rel_path(&["Cargo.toml"]), rel_path(&["src", "lib.rs"])],
        ),
        (
            ScaffoldTemplate::ViteReact,
            vec![
                rel_path(&["Cargo.toml"]),
                rel_path(&["src", "lib.rs"]),
                rel_path(&["src", "App.tsx"]),
                rel_path(&["src", "main.tsx"]),
                rel_path(&["package.json"]),
                rel_path(&["tsconfig.json"]),
                rel_path(&["vite.config.ts"]),
                rel_path(&["index.html"]),
            ],
        ),
        (
            ScaffoldTemplate::Fullstack,
            vec![
                rel_path(&["Cargo.toml"]),
                rel_path(&["shared", "src", "lib.rs"]),
                rel_path(&["client", "src", "lib.rs"]),
                rel_path(&["server", "build.rs"]),
                rel_path(&["server", "src", "main.rs"]),
            ],
        ),
        (
            ScaffoldTemplate::Nextjs,
            vec![
                rel_path(&["Cargo.toml"]),
                rel_path(&["src", "lib.rs"]),
                rel_path(&["package.json"]),
                rel_path(&["next.config.mjs"]),
                rel_path(&["tsconfig.json"]),
                rel_path(&["app", "layout.tsx"]),
                rel_path(&["app", "page.tsx"]),
            ],
        ),
        (
            ScaffoldTemplate::Esbuild,
            vec![
                rel_path(&["Cargo.toml"]),
                rel_path(&["src", "lib.rs"]),
                rel_path(&["package.json"]),
                rel_path(&["build.mjs"]),
                rel_path(&["src", "index.ts"]),
                rel_path(&["tsconfig.json"]),
            ],
        ),
    ] {
        let dest = temp_dir(template.as_str()).join(format!("sample-{}", template.as_str()));
        let report = scaffold_project(&ScaffoldCliOptions {
            mode: ScaffoldMode::New,
            path: dest.clone(),
            name: None,
            template,
            mires_path: Some(fake_root.clone()),
            ssr: false,
            force: false,
        })
        .unwrap();

        assert_eq!(report.package_name, format!("sample-{}", template.as_str()));
        assert!(report.skipped.is_empty());
        for expected in expected_files {
            assert!(
                dest.join(&expected).is_file(),
                "missing {} in template {}",
                expected.display(),
                template
            );
        }

        if template == ScaffoldTemplate::ViteReact {
            let pkg_json: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(dest.join("package.json")).unwrap())
                    .expect("package.json must be valid JSON");
            let unplugin_dep = pkg_json["devDependencies"]["unplugin-mires"]
                .as_str()
                .unwrap();
            assert!(unplugin_dep.starts_with("file:"));
            assert!(unplugin_dep.ends_with("/packages/unplugin-mires"));
            assert_eq!(pkg_json["devDependencies"]["vite"], "^8.0.0");
            assert_eq!(
                pkg_json["devDependencies"]["@vitejs/plugin-react"],
                "^6.0.0"
            );
            assert_eq!(pkg_json["devDependencies"]["typescript"], "^5.8.0");
            let vite_cfg = fs::read_to_string(dest.join("vite.config.ts")).unwrap();
            assert!(vite_cfg.contains("unplugin-mires/vite"));
            assert!(vite_cfg.contains("miresRoot:"));
            let readme = fs::read_to_string(dest.join("README.md")).unwrap();
            assert!(readme.contains("unplugin-mires/vite"));
            assert!(!readme.contains("vite-plugin-mires"));
            let lib_rs = fs::read_to_string(dest.join("src").join("lib.rs")).unwrap();
            assert!(
                !lib_rs.contains("use mires::prelude::*;"),
                "client-only vite-react starter must omit unused `mires::prelude::*` import:\n{lib_rs}"
            );
            assert!(
                !lib_rs.contains("renderGreetingHtml") && !lib_rs.contains("render_to_string"),
                "default client-only vite-react starter must omit SSR export to keep react-dom/server out of browser bundles"
            );
            let cargo_toml = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
            assert!(
                !cargo_toml.contains(r#"features = ["ssr"]"#),
                "default client-only vite-react starter must not enable mires-react/ssr:\n{cargo_toml}"
            );
            let vite_env = fs::read_to_string(dest.join("src").join("vite-env.d.ts")).unwrap();
            assert!(
                !vite_env.contains("declare module \"virtual:mires\""),
                "unplugin-mires/vite auto-generates virtual:mires shim"
            );
        }

        if template == ScaffoldTemplate::Fullstack {
            let client_lib =
                fs::read_to_string(dest.join("client").join("src").join("lib.rs")).unwrap();
            assert!(!client_lib.contains("JsTask"));
            assert!(client_lib.contains("Result<Task, String>"));
            assert!(client_lib.contains("tasks: Vec<Task>"));

            let server_build = fs::read_to_string(dest.join("server").join("build.rs")).unwrap();
            assert!(server_build.contains(".emit_rust_module(\"client_assets.rs\")"));
            assert!(!server_build.contains(".out_dir("));

            let server_main =
                fs::read_to_string(dest.join("server").join("src").join("main.rs")).unwrap();
            assert!(server_main.contains("TcpListener"));
            assert!(server_main.contains("client_assets.rs"));
            assert!(server_main.contains("--check"));
            assert!(server_main.contains(&format!("sample-{}", template.as_str())));

            for member in ["shared", "client", "server"] {
                let member_toml = fs::read_to_string(dest.join(member).join("Cargo.toml")).unwrap();
                assert!(
                    member_toml.contains("check-cfg = ['cfg(mires)']"),
                    "fullstack {member}/Cargo.toml missing check-cfg"
                );
            }
        } else {
            let root_toml = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
            assert!(
                root_toml.contains("check-cfg = ['cfg(mires)']"),
                "template {template} Cargo.toml missing check-cfg"
            );
        }

        if template == ScaffoldTemplate::Nextjs {
            let next_cfg = fs::read_to_string(dest.join("next.config.mjs")).unwrap();
            assert!(next_cfg.contains("if (!dev && phase !== PHASE_PRODUCTION_BUILD)"));
            assert!(next_cfg.contains("await import(\"unplugin-mires/next\")"));
            assert!(next_cfg.contains("export default async function (phase)"));
            assert!(next_cfg.contains(r#"crateDir: ".","#));
            assert!(
                !next_cfg.contains("chunks:"),
                "Next.js starter should rely on automatic per-export RSC split instead of manual chunks:\n{next_cfg}"
            );
            assert!(
                !next_cfg.contains("Next 15"),
                "Next.js config comment should not hardcode Next 15:\n{next_cfg}"
            );
            let next_pkg: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(dest.join("package.json")).unwrap())
                    .expect("Next.js package.json must be valid JSON");
            assert_eq!(next_pkg["dependencies"]["next"], "^16.0.0");
            assert_eq!(next_pkg["devDependencies"]["typescript"], "^5.8.0");
            assert_eq!(next_pkg["scripts"]["dev"], "next dev");
            assert_eq!(next_pkg["scripts"]["build"], "next build");
            assert_eq!(next_pkg["scripts"]["dev:webpack"], "next dev --webpack");
            assert_eq!(next_pkg["scripts"]["build:webpack"], "next build --webpack");
            assert!(next_pkg["scripts"].get("dev:turbo").is_none());
            assert!(next_pkg["scripts"].get("build:turbo").is_none());
            let next_readme = fs::read_to_string(dest.join("README.md")).unwrap();
            assert!(next_readme.contains("Turbopack"));
            assert!(next_readme.contains("Webpack"));
            assert!(next_readme.contains("dev:webpack"));
            assert!(next_readme.contains("--use-client"));
            assert!(next_readme.contains("chunk = \"...\""));
            let next_lib = fs::read_to_string(dest.join("src").join("lib.rs")).unwrap();
            assert!(
                next_lib.contains(r#"#[js_export(name = "formatStatus")]"#),
                "formatStatus should export directly without requiring manual chunk split:\n{next_lib}"
            );
            assert!(
                next_lib.contains("chunk = \"...\""),
                "Next.js starter comment should note explicit chunk splitting remains available:\n{next_lib}"
            );
            let next_page = fs::read_to_string(dest.join("app").join("page.tsx")).unwrap();
            assert!(next_page
                .contains(r#"import { CounterPanel, formatStatus } from "virtual:mires";"#));
            let next_layout = fs::read_to_string(dest.join("app").join("layout.tsx")).unwrap();
            assert!(next_layout.contains(r#"import { formatStatus } from "virtual:mires";"#));
            let next_cargo = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
            assert!(next_cargo.contains(r#"use-client = "auto""#));
        }

        if matches!(
            template,
            ScaffoldTemplate::Nextjs | ScaffoldTemplate::Esbuild
        ) {
            let pkg_json: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(dest.join("package.json")).unwrap())
                    .expect("package.json must be valid JSON");
            let unplugin_dep = pkg_json["devDependencies"]["unplugin-mires"]
                .as_str()
                .unwrap();
            assert!(unplugin_dep.starts_with("file:"));
            assert!(unplugin_dep.ends_with("/packages/unplugin-mires"));
        }

        let _ = fs::remove_dir_all(dest.parent().unwrap());
    }

    // Opt-in `--ssr` adds the `renderGreetingHtml` SSR chunk export and enables `mires-react/ssr`.
    let ssr_dest = temp_dir("vite-ssr").join("sample-vite-ssr");
    scaffold_project(&ScaffoldCliOptions {
        mode: ScaffoldMode::New,
        path: ssr_dest.clone(),
        name: None,
        template: ScaffoldTemplate::ViteReact,
        mires_path: Some(fake_root.clone()),
        ssr: true,
        force: false,
    })
    .unwrap();
    let ssr_lib = fs::read_to_string(ssr_dest.join("src").join("lib.rs")).unwrap();
    assert!(ssr_lib.contains("use mires::prelude::*;"));
    assert!(ssr_lib.contains("renderGreetingHtml"));
    assert!(ssr_lib.contains("chunk = \"ssr\""));
    let ssr_cargo = fs::read_to_string(ssr_dest.join("Cargo.toml")).unwrap();
    assert!(
        ssr_cargo.contains(r#", features = ["ssr"] }"#),
        "vite-react --ssr with --mires-path must enable mires-react/ssr:\n{ssr_cargo}"
    );
    let _ = fs::remove_dir_all(ssr_dest.parent().unwrap());

    let ssr_registry_dest = temp_dir("vite-ssr-reg").join("sample-vite-ssr-reg");
    scaffold_project(&ScaffoldCliOptions {
        mode: ScaffoldMode::New,
        path: ssr_registry_dest.clone(),
        name: None,
        template: ScaffoldTemplate::ViteReact,
        mires_path: None,
        ssr: true,
        force: false,
    })
    .unwrap();
    let ssr_registry_cargo = fs::read_to_string(ssr_registry_dest.join("Cargo.toml")).unwrap();
    assert!(
        ssr_registry_cargo.contains(r#"mires-react = { version = "0.3", features = ["ssr"] }"#),
        "vite-react --ssr without --mires-path must enable mires-react/ssr:\n{ssr_registry_cargo}"
    );
    let _ = fs::remove_dir_all(ssr_registry_dest.parent().unwrap());

    let _ = fs::remove_dir_all(&fake_root);
}

#[test]
fn new_refuses_non_empty_directory_unless_forced() {
    let dest = temp_dir("non-empty").join("demo-lib");
    fs::create_dir_all(&dest).unwrap();
    fs::write(dest.join("existing.txt"), "keep").unwrap();

    let opts = ScaffoldCliOptions {
        mode: ScaffoldMode::New,
        path: dest.clone(),
        name: None,
        template: ScaffoldTemplate::Lib,
        mires_path: None,
        ssr: false,
        force: false,
    };
    assert!(scaffold_project(&opts).is_err());

    let forced = ScaffoldCliOptions {
        force: true,
        ..opts
    };
    let report = scaffold_project(&forced).unwrap();
    assert!(!report.created.is_empty());
    assert!(dest.join("Cargo.toml").is_file());

    let _ = fs::remove_dir_all(dest.parent().unwrap());
}

#[test]
fn init_preserves_existing_files_unless_forced() {
    let dest = temp_dir("init-preserve").join("demo-init");
    fs::create_dir_all(dest.join("src")).unwrap();
    let custom_readme = "# Custom README\n";
    fs::write(dest.join("README.md"), custom_readme).unwrap();

    let report = scaffold_project(&ScaffoldCliOptions {
        mode: ScaffoldMode::Init,
        path: dest.clone(),
        name: Some("custom-name".to_owned()),
        template: ScaffoldTemplate::Lib,
        mires_path: None,
        ssr: false,
        force: false,
    })
    .unwrap();

    assert_eq!(report.package_name, "custom-name");
    assert!(report.skipped.contains(&rel_path(&["README.md"])));
    assert_eq!(
        fs::read_to_string(dest.join("README.md")).unwrap(),
        custom_readme
    );
    assert!(dest.join("Cargo.toml").is_file());
    let cargo_toml = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
    assert!(cargo_toml.contains("name = \"custom-name\""));
    assert!(cargo_toml.contains("mires = \"0.3\""));

    let forced = scaffold_project(&ScaffoldCliOptions {
        mode: ScaffoldMode::Init,
        path: dest.clone(),
        name: Some("custom-name".to_owned()),
        template: ScaffoldTemplate::Lib,
        mires_path: None,
        ssr: false,
        force: true,
    })
    .unwrap();
    assert!(forced.skipped.is_empty());
    assert_ne!(
        fs::read_to_string(dest.join("README.md")).unwrap(),
        custom_readme
    );

    let _ = fs::remove_dir_all(dest.parent().unwrap());
}
