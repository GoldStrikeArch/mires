use std::fs;
use std::path::PathBuf;

use crate::cli::AddCliOptions;

use super::js_patch::{patch_plugins_array_config, patch_vite_config, PluginsConfigKind};
use super::js_project::script_runs_typecheck_cli;
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "mires-add-test-{tag}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn adds_mires_react_and_vite_to_existing_project_and_is_idempotent() {
    let root = temp_dir("existing");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"existing\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nserde = \"1\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src").join("lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
    )
    .unwrap();
    fs::write(
        root.join("package.json"),
        "{\n  \"name\": \"existing\",\n  \"private\": true,\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        root.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nimport react from \"@vitejs/plugin-react\";\n\nexport default defineConfig({\n  plugins: [\n    react(),\n  ],\n});\n",
    )
    .unwrap();

    let dry = add_to_project(&AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        dry_run: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    assert_eq!(dry.actions.len(), 4);
    assert!(dry
        .actions
        .iter()
        .all(|a| matches!(a.status, ActionStatus::Modified | ActionStatus::Created)));
    assert!(!fs::read_to_string(root.join("Cargo.toml"))
        .unwrap()
        .contains("mires ="));

    let applied = add_to_project(&AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    assert_eq!(applied.actions.len(), 4);
    assert!(!applied.has_existing_exports);

    let cargo = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("serde = \"1\""));
    assert!(cargo.contains("crate-type = [\"cdylib\", \"rlib\"]"));
    assert!(cargo.contains("mires = \"0.2\""));
    assert!(cargo.contains("mires-react = \"0.2\""));
    assert!(cargo.contains("mires-web = \"0.2\""));
    assert!(cargo.contains("[lints.rust]"));
    assert!(cargo.contains("check-cfg = ['cfg(mires)']"));
    assert!(cargo.contains("[package.metadata.mires]"));

    let pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("package.json")).unwrap()).unwrap();
    assert_eq!(pkg["dependencies"]["react"], "^19.0.0");
    assert_eq!(pkg["dependencies"]["react-dom"], "^19.0.0");
    assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    assert_eq!(pkg["devDependencies"]["@vitejs/plugin-react"], "^4.3.0");

    let vite_cfg = fs::read_to_string(root.join("vite.config.ts")).unwrap();
    assert!(vite_cfg.contains("import { miresVitePlugin } from \"unplugin-mires/vite\";"));
    assert!(vite_cfg.contains("miresVitePlugin({"));
    assert!(vite_cfg.contains("react(),"));

    let gitignore = fs::read_to_string(root.join(".gitignore")).unwrap();
    assert!(gitignore.contains("mires-env.d.ts"));

    // Second run is a complete no-op.
    let second = add_to_project(&AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn respects_framework_owned_vite_configuration() {
    let root = temp_dir("framework");
    let manifest = "[package]\nname = \"ui\"\nversion = \"0.1.0\"\n";
    fs::write(root.join("Cargo.toml"), manifest).unwrap();
    let opts = AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        ..Default::default()
    };
    for framework in ["astro", "waku", "next"] {
        fs::write(
            root.join("package.json"),
            format!(r#"{{"dependencies":{{"{framework}":"*"}}}}"#),
        )
        .unwrap();
        assert!(add_to_project(&opts)
            .unwrap_err()
            .to_string()
            .contains(framework));
        assert_eq!(
            fs::read_to_string(root.join("Cargo.toml")).unwrap(),
            manifest
        );
        assert!(!root.join("vite.config.ts").exists());
    }
    fs::write(
        root.join("package.json"),
        r#"{"devDependencies":{"vite":"^8.0.0","@react-router/dev":"^8.0.0"}}"#,
    )
    .unwrap();
    fs::write(
        root.join("vite.config.ts"),
        r#"import { reactRouter } from "@react-router/dev/vite";
export default { plugins: [reactRouter()] };"#,
    )
    .unwrap();
    add_to_project(&opts).unwrap();
    let config = fs::read_to_string(root.join("vite.config.ts")).unwrap();
    assert!(config.contains("virtual:react-router/hmr-runtime"));
    assert!(!config.contains("react()"));
    assert!(!fs::read_to_string(root.join("package.json"))
        .unwrap()
        .contains("@vitejs/plugin-react"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn add_vite_fails_atomically_on_shorthand_or_computed_plugins() {
    for (tag, vite_cfg) in [
        (
            "shorthand-only",
            "import { plugins } from \"./plugins\";\nexport default { plugins };\n",
        ),
        (
            "shorthand-with-optimize-deps",
            "import { plugins } from \"./plugins\";\nexport default { plugins, optimizeDeps: { include: [\"react\"] } };\n",
        ),
        (
            "computed-call",
            "import { makePlugins } from \"./plugins\";\nexport default { plugins: makePlugins(), resolve: { alias: [] } };\n",
        ),
    ] {
        let root = temp_dir(tag);
        fs::create_dir_all(root.join("src")).unwrap();
        let orig_cargo =
            "[package]\nname = \"existing\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
        let orig_pkg =
            "{\n  \"name\": \"existing\",\n  \"private\": true,\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n";
        fs::write(root.join("Cargo.toml"), orig_cargo).unwrap();
        fs::write(root.join("package.json"), orig_pkg).unwrap();
        fs::write(root.join("vite.config.ts"), vite_cfg).unwrap();

        let err = add_to_project(&AddCliOptions {
            path: root.clone(),
            react: true,
            vite: true,
            ..AddCliOptions::default()
        })
        .expect_err("non-literal plugins config must fail cleanly");
        assert!(
            err.to_string().contains("no files were modified"),
            "{tag}: unexpected error: {err}"
        );
        assert_eq!(
            fs::read_to_string(root.join("Cargo.toml")).unwrap(),
            orig_cargo,
            "{tag}: Cargo.toml must remain untouched on failure"
        );
        assert_eq!(
            fs::read_to_string(root.join("package.json")).unwrap(),
            orig_pkg,
            "{tag}: package.json must remain untouched on failure"
        );
        assert_eq!(
            fs::read_to_string(root.join("vite.config.ts")).unwrap(),
            vite_cfg,
            "{tag}: vite.config.ts must remain untouched on failure"
        );
        assert!(
            !root.join(".gitignore").exists(),
            "{tag}: .gitignore must not be created on failure"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

#[test]
fn patch_vite_config_skips_comments_and_strings_before_real_plugins_array() {
    let raw = r#"import { defineConfig } from "vite";
// plugins: [fakeComment()]
const note = "plugins: [fakeString()]";
export default defineConfig({
  plugins: [react()],
});
"#;
    let patched = patch_vite_config(raw, "miresVitePlugin({ crateDir: \".\" })")
        .expect("real plugins array should match");
    assert!(patched.contains("// plugins: [fakeComment()]"));
    assert!(patched.contains("const note = \"plugins: [fakeString()]\";"));
    assert!(patched
        .contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n  ],"));
}

#[test]
fn walks_up_parent_directory_for_subfolder_crate_and_adds_react_plugin() {
    let js_root = temp_dir("subfolder-walkup");
    let crate_dir = js_root.join("crates").join("ui");
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"ui\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        js_root.join("package.json"),
        r#"{"scripts":{"prebuild":"node prepare.js","build":"tsc -b && vite build"},"devDependencies":{"vite":"^8.0.0"}}"#,
    )
    .unwrap();
    fs::write(
        js_root.join("vite.config.ts"),
        "/// <reference types=\"vitest\" />\nimport { defineConfig } from \"vite\";\n\nexport default defineConfig({\n  plugins: [],\n});\n",
    )
    .unwrap();

    add_to_project(&AddCliOptions {
        path: crate_dir,
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();

    let pkg: serde_json::Value =
        serde_json::from_slice(&fs::read(js_root.join("package.json")).unwrap()).unwrap();
    assert_eq!(pkg["devDependencies"]["@vitejs/plugin-react"], "^6.0.0");
    assert_eq!(pkg["scripts"]["prebuild"], "node prepare.js");
    assert_eq!(
        pkg["scripts"]["build"],
        r#"cargo mires types --manifest-path "./crates/ui/Cargo.toml" --js-dir . && tsc -b && vite build"#
    );

    let vite_cfg = fs::read_to_string(js_root.join("vite.config.ts")).unwrap();
    assert!(
        vite_cfg.starts_with("/// <reference types=\"vitest\" />\n"),
        "triple-slash reference must stay at top:\n{vite_cfg}"
    );
    assert!(
        vite_cfg.contains("import react from \"@vitejs/plugin-react\";"),
        "{vite_cfg}"
    );
    assert!(vite_cfg.contains("react(),"), "{vite_cfg}");
    assert!(
        vite_cfg.contains("crateDir: \"./crates/ui\""),
        "expected relative POSIX crateDir:\n{vite_cfg}"
    );
    assert!(
        js_root.join(".gitignore").is_file(),
        "parent JS root .gitignore should be updated"
    );

    let _ = fs::remove_dir_all(&js_root);
}

#[test]
fn toml_patching_handles_subtables_target_deps_and_virtual_workspaces() {
    let deps = DependencySpecs::resolve(None).unwrap();
    let existing = r#"[package]
name = "demo"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["rlib"] # keep existing comment

[dependencies.mires]
version = "0.1"

[target.'cfg(mires)'.dependencies]
mires-web = "0.1"

[lints]
workspace = true
"#;
    let (patched, notes) = patch_cargo_toml(
        existing,
        &deps,
        CargoPatchOptions {
            include_react: true,
            use_client: false,
            has_src_lib: true,
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched.contains("crate-type = [\"cdylib\", \"rlib\"]"),
        "{patched}"
    );
    // Should not duplicate `mires` or `mires-web`, only add `mires-react`.
    assert!(!notes.iter().any(|n| n == "added `mires`"), "{notes:?}");
    assert!(!notes.iter().any(|n| n == "added `mires-web`"), "{notes:?}");
    assert!(
        notes.iter().any(|n| n == "added `mires-react`"),
        "{notes:?}"
    );
    // Must not add `[lints.rust]` when `[lints] workspace = true`.
    assert!(!patched.contains("[lints.rust]"), "{patched}");

    let root = temp_dir("virtual");
    fs::write(
        root.join("Cargo.toml"),
        r#"[workspace]
resolver = "2"
members = ["crates/*"]
"#,
    )
    .unwrap();
    for name in ["client", "shared"] {
        let member = root.join("crates").join(name);
        fs::create_dir_all(member.join("src")).unwrap();
        fs::write(
            member.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
        )
        .unwrap();
        fs::write(member.join("src").join("lib.rs"), "").unwrap();
    }
    let err = add_to_project(&AddCliOptions {
        path: root.clone(),
        ..Default::default()
    })
    .expect_err("virtual workspace must fail helpfully")
    .to_string();
    for name in ["client", "shared"] {
        assert!(
            err.contains(&root.join("crates").join(name).display().to_string()),
            "{err}"
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn nextjs_add_defers_plugin_loading_until_dev_or_build() {
    let root = temp_dir("next-config");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(root.join("package.json"), "{}").unwrap();
    let opts = AddCliOptions {
        path: root.clone(),
        nextjs: true,
        ..Default::default()
    };
    add_to_project(&opts).unwrap();
    let generated = root.join("next.config.mjs");
    let js = fs::read_to_string(&generated).unwrap();
    assert!(js.contains("export default async function (phase)"));
    fs::remove_file(generated).unwrap();

    let config = root.join("next.config.ts");
    let original =
        r#"const nextConfig = { turbopack: { resolveAlias: { existing: "./src/message.ts" } } };"#;
    fs::write(&config, format!("{original}\nexport default nextConfig;")).unwrap();
    add_to_project(&opts).unwrap();
    let ts = fs::read_to_string(&config).unwrap();
    assert!(ts.starts_with(original));
    assert!(ts.contains("export default async function (phase: string)"));
    for text in [&js, &ts] {
        let guard = text
            .find("if (!dev && phase !== PHASE_PRODUCTION_BUILD) return config;")
            .unwrap();
        let plugin = text.find(r#"await import("unplugin-mires/next")"#).unwrap();
        assert!(plugin > guard);
        assert!(!text.contains(r#"from "unplugin-mires/next""#));
    }
    add_to_project(&opts).unwrap();
    assert_eq!(fs::read_to_string(&config).unwrap(), ts);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn typecheck_script_detection_covers_tsgo_and_package_runners() {
    for cmd in [
        "tsc --noEmit",
        "tsgo --noEmit",
        "npx tsc --noEmit",
        "npx --no-install tsgo -b",
        "pnpm exec tsc --noEmit",
        "pnpm tsgo --noEmit",
        "yarn tsc --noEmit",
        "bunx tsgo --noEmit",
        "npm exec -- tsc --noEmit",
        "react-router typegen && tsgo && vite build",
    ] {
        assert!(script_runs_typecheck_cli(cmd), "expected match for `{cmd}`");
    }
    for cmd in ["vite build", "next build", "vitest run", "echo tsc"] {
        assert!(
            !script_runs_typecheck_cli(cmd),
            "unexpected match for `{cmd}`"
        );
    }
}

#[test]
fn rejects_cjs_configs_atomically_and_supports_nextjs_and_esbuild() {
    // CJS config fails atomically.
    let cjs_root = temp_dir("cjs");
    let orig_cargo = "[package]\nname = \"cjs-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    fs::write(cjs_root.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(
        cjs_root.join("vite.config.cjs"),
        "module.exports = { plugins: [] };\n",
    )
    .unwrap();
    let err = add_to_project(&AddCliOptions {
        path: cjs_root.clone(),
        vite: true,
        ..AddCliOptions::default()
    })
    .expect_err("CJS vite config must error cleanly")
    .to_string();
    assert!(err.contains("CommonJS"), "{err}");
    assert_eq!(
        fs::read_to_string(cjs_root.join("Cargo.toml")).unwrap(),
        orig_cargo
    );
    let _ = fs::remove_dir_all(&cjs_root);

    // Next.js patches existing next.config.mjs.
    let next_root = temp_dir("nextjs");
    fs::write(next_root.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(
        next_root.join("package.json"),
        "{\"name\": \"next-demo\", \"dependencies\": {\"next\": \"^15.0.0\"}}\n",
    )
    .unwrap();
    fs::write(
        next_root.join("next.config.mjs"),
        "/** @type {import('next').NextConfig} */\nconst nextConfig = { reactStrictMode: true };\nexport default nextConfig;\n",
    )
    .unwrap();
    add_to_project(&AddCliOptions {
        path: next_root.clone(),
        nextjs: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    let next_cfg = fs::read_to_string(next_root.join("next.config.mjs")).unwrap();
    assert!(next_cfg.contains("const miresNextConfig = nextConfig;"));
    assert!(next_cfg.contains("export default async function (phase)"));
    assert!(next_cfg.contains(r#"await import("unplugin-mires/next")"#));
    fs::remove_dir_all(&next_root).unwrap();

    // esbuild creates build.mjs when missing and updates package.json.
    let esb_root = temp_dir("esbuild");
    fs::write(esb_root.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(esb_root.join("package.json"), "{\"name\": \"esb-demo\"}\n").unwrap();
    add_to_project(&AddCliOptions {
        path: esb_root.clone(),
        esbuild: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    let build_mjs = fs::read_to_string(esb_root.join("build.mjs")).unwrap();
    assert!(build_mjs.contains("unplugin-mires/esbuild"), "{build_mjs}");
    assert!(build_mjs.contains("miresEsbuildPlugin("), "{build_mjs}");
    let pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(esb_root.join("package.json")).unwrap()).unwrap();
    assert_eq!(pkg["devDependencies"]["esbuild"], "^0.25.0");
    assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    let _ = fs::remove_dir_all(&esb_root);
}

#[test]
fn vite_config_scanner_respects_exported_top_level_plugins_and_utf8() {
    // 1. Nested `build.rollupOptions.plugins` before top-level `plugins` must leave nested untouched.
    let nested_first =
        "export default { build: { rollupOptions: { plugins: [] } }, plugins: [react()] };\n";
    let patched = patch_vite_config(nested_first, "miresVitePlugin({ crateDir: \".\" })")
        .expect("top-level plugins should match");
    assert!(
        patched.contains("build: { rollupOptions: { plugins: [] } }"),
        "nested rollupOptions.plugins must stay untouched:\n{patched}"
    );
    assert!(
        patched.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n]"),
        "top-level plugins must receive miresVitePlugin:\n{patched}"
    );

    // 2. Config with ONLY `build.rollupOptions.plugins` must fail atomically leaving all files untouched.
    let root = temp_dir("nested-only");
    fs::create_dir_all(root.join("src")).unwrap();
    let orig_cargo = "[package]\nname = \"nested-only\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    let orig_pkg =
        "{\n  \"name\": \"nested-only\",\n  \"private\": true,\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n";
    let orig_vite = "export default { build: { rollupOptions: { plugins: [] } } };\n";
    fs::write(root.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(root.join("package.json"), orig_pkg).unwrap();
    fs::write(root.join("vite.config.ts"), orig_vite).unwrap();

    let err = add_to_project(&AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .expect_err("nested-only plugins must fail closed");
    assert!(
        err.to_string().contains("no files were modified"),
        "unexpected error: {err}"
    );
    assert_eq!(
        fs::read_to_string(root.join("Cargo.toml")).unwrap(),
        orig_cargo
    );
    assert_eq!(
        fs::read_to_string(root.join("package.json")).unwrap(),
        orig_pkg
    );
    assert_eq!(
        fs::read_to_string(root.join("vite.config.ts")).unwrap(),
        orig_vite
    );
    assert!(!root.join(".gitignore").exists());
    let _ = fs::remove_dir_all(&root);

    // 3. Preceding unrelated object `{ plugins: [] }` must not be mutated.
    let preceding =
        "const other = { plugins: [] }; export default defineConfig({ plugins: [react()] });\n";
    let patched_preceding = patch_vite_config(preceding, "miresVitePlugin({ crateDir: \".\" })")
        .expect("exported defineConfig plugins should match");
    assert!(
        patched_preceding.contains("const other = { plugins: [] };"),
        "unrelated `other.plugins` must remain untouched:\n{patched_preceding}"
    );
    assert!(
        patched_preceding.contains(
            "defineConfig({ plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n] })"
        ),
        "exported defineConfig plugins should be patched:\n{patched_preceding}"
    );

    // 4. Arrow callback `defineConfig(({ mode }) => ({ build: ..., plugins: [react()] }))` + block return.
    let arrow_expr = "export default defineConfig(({ mode }) => ({ build: { rollupOptions: { plugins: [] } }, plugins: [react()] }));\n";
    let patched_arrow = patch_vite_config(arrow_expr, "miresVitePlugin({ crateDir: \".\" })")
        .expect("arrow expression Vite config should match");
    assert!(
        patched_arrow.contains("build: { rollupOptions: { plugins: [] } }"),
        "nested rollupOptions.plugins in arrow config must stay untouched:\n{patched_arrow}"
    );
    assert!(
        patched_arrow
            .contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n]"),
        "top-level plugins in arrow config should be patched:\n{patched_arrow}"
    );

    let arrow_block = "export default defineConfig(({ mode }) => {\n  const helper = { plugins: [] };\n  return { build: { rollupOptions: { plugins: [] } }, plugins: [react()] };\n});\n";
    let patched_block = patch_vite_config(arrow_block, "miresVitePlugin({ crateDir: \".\" })")
        .expect("arrow block return Vite config should match");
    assert!(patched_block.contains("const helper = { plugins: [] };"));
    assert!(patched_block.contains("rollupOptions: { plugins: [] }"));
    assert!(patched_block
        .contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n  ]"));

    // 5. Unambiguous `const config = ...; export default config;` resolves; reassigned fails closed.
    let via_ident = "const other = { plugins: [] };\nconst config: UserConfig = { plugins: [react()] };\nexport default config;\n";
    let patched_ident = patch_vite_config(via_ident, "miresVitePlugin({ crateDir: \".\" })")
        .expect("unambiguous exported binding should match");
    assert!(patched_ident.contains("const other = { plugins: [] };"));
    assert!(patched_ident
        .contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),\n    react()\n]"));

    let reassigned =
        "let config = { plugins: [react()] };\nconfig = { plugins: [] };\nexport default config;\n";
    assert!(
        patch_vite_config(reassigned, "miresVitePlugin({ crateDir: \".\" })").is_none(),
        "reassigned binding must fail closed"
    );

    // 6. Non-ASCII UTF-8 identifiers and comments must never panic anywhere in add_to_project.
    let utf8_root = temp_dir("utf8-vite");
    fs::create_dir_all(utf8_root.join("src")).unwrap();
    fs::write(
        utf8_root.join("Cargo.toml"),
        "[package]\nname = \"utf8-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        utf8_root.join("package.json"),
        "{\"name\": \"utf8-demo\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();
    fs::write(
        utf8_root.join("vite.config.ts"),
        "// café header\nconst café = 1; export default defineConfig({ plugins: [react()] });\n",
    )
    .unwrap();
    add_to_project(&AddCliOptions {
        path: utf8_root.clone(),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .expect("UTF-8 Vite config must succeed without panicking");
    let patched_utf8 = fs::read_to_string(utf8_root.join("vite.config.ts")).unwrap();
    assert!(patched_utf8.contains("const café = 1;"), "{patched_utf8}");
    assert!(patched_utf8.contains("miresVitePlugin("), "{patched_utf8}");
    let _ = fs::remove_dir_all(&utf8_root);

    // 7. esbuild config scanner also tracks depth inside build({ ... }) / context({ ... }).
    let esb_raw = "import * as esbuild from \"esbuild\";\nconst helper = { plugins: [] };\nawait esbuild.build({ define: { nested: { plugins: [] } }, plugins: [] });\n";
    let esb_patched = patch_plugins_array_config(
        esb_raw,
        PluginsConfigKind::Esbuild,
        &["import { miresEsbuildPlugin } from \"unplugin-mires/esbuild\";"],
        &["miresEsbuildPlugin({ crateDir: \".\" })"],
    )
    .expect("esbuild top-level plugins should match");
    assert!(esb_patched.contains("const helper = { plugins: [] };"));
    assert!(esb_patched.contains("nested: { plugins: [] }"));
    assert!(esb_patched.contains("plugins: [\n    miresEsbuildPlugin({ crateDir: \".\" }),\n]"));
}

#[test]
fn preserves_package_json_key_order_and_indentation() {
    // 1. Standard 2-space `package.json` with canonical non-alphabetical key order.
    let root = temp_dir("pkg-order-2sp");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"ordered\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(root.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        root.join("package.json"),
        concat!(
            "{\n",
            "  \"name\": \"ordered-app\",\n",
            "  \"version\": \"1.2.3\",\n",
            "  \"private\": true,\n",
            "  \"type\": \"module\",\n",
            "  \"scripts\": {\n",
            "    \"dev\": \"vite\",\n",
            "    \"build\": \"tsc -b && vite build\",\n",
            "    \"lint\": \"eslint .\"\n",
            "  },\n",
            "  \"dependencies\": {\n",
            "    \"zod\": \"^3.23.0\",\n",
            "    \"clsx\": \"^2.1.0\"\n",
            "  },\n",
            "  \"devDependencies\": {\n",
            "    \"vite\": \"^6.0.0\",\n",
            "    \"typescript\": \"^5.6.0\"\n",
            "  }\n",
            "}\n",
        ),
    )
    .unwrap();
    fs::write(
        root.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({ plugins: [] });\n",
    )
    .unwrap();

    add_to_project(&AddCliOptions {
        path: root.clone(),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();

    let updated = fs::read_to_string(root.join("package.json")).unwrap();
    assert!(updated.ends_with('\n'));

    // Top-level key order is strictly preserved.
    let top_keys = [
        "\"name\": \"ordered-app\"",
        "\"version\": \"1.2.3\"",
        "\"private\": true",
        "\"type\": \"module\"",
        "\"scripts\": {",
        "\"dependencies\": {",
        "\"devDependencies\": {",
    ];
    let positions: Vec<usize> = top_keys
        .iter()
        .map(|needle| {
            updated
                .find(needle)
                .unwrap_or_else(|| panic!("missing `{needle}` in:\n{updated}"))
        })
        .collect();
    assert!(
        positions.windows(2).all(|w| w[0] < w[1]),
        "top-level package.json key order must be preserved:\n{updated}"
    );

    // Nested `scripts`, `dependencies`, and `devDependencies` keep original order with additions appended.
    assert!(
        updated.find("\"dev\": \"vite\"").unwrap()
            < updated
                .find("\"build\": \"cargo mires types && tsc -b && vite build\"")
                .unwrap()
    );
    assert!(
        updated
            .find("\"build\": \"cargo mires types && tsc -b && vite build\"")
            .unwrap()
            < updated.find("\"lint\": \"eslint .\"").unwrap()
    );
    assert!(updated.find("\"zod\"").unwrap() < updated.find("\"clsx\"").unwrap());
    assert!(updated.find("\"clsx\"").unwrap() < updated.find("\"react\"").unwrap());
    assert!(updated.find("\"react\"").unwrap() < updated.find("\"react-dom\"").unwrap());
    assert!(updated.find("\"vite\"").unwrap() < updated.find("\"typescript\"").unwrap());
    assert!(updated.find("\"typescript\"").unwrap() < updated.find("\"unplugin-mires\"").unwrap());
    assert!(
        updated.find("\"unplugin-mires\"").unwrap()
            < updated.find("\"@vitejs/plugin-react\"").unwrap()
    );

    let _ = fs::remove_dir_all(&root);

    // 2. 4-space indentation + arrays/numbers/escapes are preserved losslessly.
    let root4 = temp_dir("pkg-order-4sp");
    fs::write(
        root4.join("Cargo.toml"),
        "[package]\nname = \"ordered4\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        root4.join("package.json"),
        concat!(
            "{\n",
            "    \"name\": \"ordered-4\",\n",
            "    \"version\": \"0.1.0\",\n",
            "    \"keywords\": [\n",
            "        \"rust\",\n",
            "        \"caf\\u00e9\"\n",
            "    ],\n",
            "    \"customCount\": 42.5,\n",
            "    \"nullable\": null\n",
            "}\n",
        ),
    )
    .unwrap();

    add_to_project(&AddCliOptions {
        path: root4.clone(),
        esbuild: true,
        ..AddCliOptions::default()
    })
    .unwrap();

    let updated4 = fs::read_to_string(root4.join("package.json")).unwrap();
    assert!(
        updated4.contains("\n    \"name\": \"ordered-4\","),
        "4-space indentation must be preserved:\n{updated4}"
    );
    assert!(
        updated4.contains("\n        \"unplugin-mires\":"),
        "nested 4-space indentation must be preserved:\n{updated4}"
    );
    assert!(updated4.contains("\"customCount\": 42.5,"));
    assert!(updated4.contains("\"nullable\": null,"));
    let parsed4: serde_json::Value = serde_json::from_str(&updated4).unwrap();
    assert_eq!(parsed4["keywords"], serde_json::json!(["rust", "café"]));
    assert!(
        updated4.find("\"name\"").unwrap() < updated4.find("\"version\"").unwrap()
            && updated4.find("\"version\"").unwrap() < updated4.find("\"keywords\"").unwrap()
            && updated4.find("\"keywords\"").unwrap() < updated4.find("\"customCount\"").unwrap()
            && updated4.find("\"customCount\"").unwrap() < updated4.find("\"nullable\"").unwrap()
            && updated4.find("\"nullable\"").unwrap()
                < updated4.find("\"devDependencies\"").unwrap()
    );

    let _ = fs::remove_dir_all(&root4);
}

#[test]
fn next_steps_use_package_flag_in_workspace_and_manifest_path_for_standalone_subdir() {
    let outer = temp_dir("ws-next-steps");
    let ws = outer.join("ledger");
    let rules_dir = ws.join("crates").join("rules");
    let sibling_dir = ws.join("crates").join("other");
    fs::create_dir_all(rules_dir.join("src")).unwrap();
    fs::create_dir_all(sibling_dir.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\nexclude = [\"standalone\"]\n",
    )
    .unwrap();
    fs::write(
        rules_dir.join("Cargo.toml"),
        "[package]\nname = \"rules\" # workspace crate\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(rules_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        sibling_dir.join("Cargo.toml"),
        "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();

    // 1a. Invoked from virtual workspace root -> `-p rules`.
    let rel_from_ws = PathBuf::from("crates").join("rules");
    let ws_root_opts = AddCliOptions {
        path: rel_from_ws,
        ..AddCliOptions::default()
    };
    let ws_report = add_to_project_with_cwd(&ws_root_opts, &ws).unwrap();
    assert_eq!(ws_report.package_name.as_deref(), Some("rules"));
    assert_eq!(
        ws_report.workspace_membership,
        WorkspaceMembership::SameWorkspace
    );
    assert_eq!(
        next_steps_lines(&ws_report, &ws_root_opts),
        vec![
            "cargo test -p rules",
            "cargo mires test -p rules",
            "cargo mires build -p rules --release --npm",
        ]
    );
    let vite_opts = AddCliOptions {
        vite: true,
        ..ws_root_opts.clone()
    };
    assert_eq!(
        next_steps_lines(&ws_report, &vite_opts),
        vec!["npm install", "cargo mires types -p rules", "npm run dev"]
    );
    let esbuild_opts = AddCliOptions {
        esbuild: true,
        ..ws_root_opts
    };
    assert_eq!(
        next_steps_lines(&ws_report, &esbuild_opts),
        vec![
            "npm install",
            "cargo mires types -p rules",
            "node build.mjs"
        ]
    );

    // 1b. Invoked from inside a workspace member directory (target member or sibling) -> `-p rules`.
    let member_dot_opts = AddCliOptions {
        path: PathBuf::from("."),
        ..AddCliOptions::default()
    };
    let member_report = add_to_project_with_cwd(&member_dot_opts, &rules_dir).unwrap();
    assert_eq!(
        member_report.workspace_membership,
        WorkspaceMembership::SameWorkspace
    );
    assert_eq!(
        next_steps_lines(&member_report, &member_dot_opts),
        vec![
            "cargo test -p rules",
            "cargo mires test -p rules",
            "cargo mires build -p rules --release --npm",
        ]
    );
    let sibling_rel_opts = AddCliOptions {
        path: PathBuf::from("..").join("rules"),
        ..AddCliOptions::default()
    };
    let sibling_report = add_to_project_with_cwd(&sibling_rel_opts, &sibling_dir).unwrap();
    assert_eq!(
        sibling_report.workspace_membership,
        WorkspaceMembership::SameWorkspace
    );
    assert_eq!(
        next_steps_lines(&sibling_report, &sibling_rel_opts),
        vec![
            "cargo test -p rules",
            "cargo mires test -p rules",
            "cargo mires build -p rules --release --npm",
        ]
    );

    // 1c. Invoked from outside the workspace (no Cargo project in cwd) -> `--manifest-path`.
    let rel_from_outer = PathBuf::from("ledger").join("crates").join("rules");
    let outside_opts = AddCliOptions {
        path: rel_from_outer.clone(),
        ..AddCliOptions::default()
    };
    let outside_report = add_to_project_with_cwd(&outside_opts, &outer).unwrap();
    assert_eq!(outside_report.package_name.as_deref(), Some("rules"));
    assert_eq!(
        outside_report.workspace_membership,
        WorkspaceMembership::ExternalWorkspace
    );
    let expected_rel_manifest = rel_from_outer.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&outside_report, &outside_opts),
        vec![
            format!("cargo test --manifest-path {expected_rel_manifest}"),
            format!("cargo mires test --manifest-path {expected_rel_manifest}"),
            format!("cargo mires build --manifest-path {expected_rel_manifest} --release --npm"),
        ]
    );
    let outside_vite_opts = AddCliOptions {
        vite: true,
        ..outside_opts
    };
    assert_eq!(
        next_steps_lines(&outside_report, &outside_vite_opts),
        vec![
            "npm install".to_owned(),
            format!("cargo mires types --manifest-path {expected_rel_manifest}"),
            "npm run dev".to_owned(),
        ]
    );

    // 1d. Invoked from a different Cargo workspace -> `--manifest-path`.
    let other_ws = outer.join("other-ws");
    fs::create_dir_all(&other_ws).unwrap();
    fs::write(
        other_ws.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = []\n",
    )
    .unwrap();
    let other_ws_opts = AddCliOptions {
        path: rules_dir.clone(),
        ..AddCliOptions::default()
    };
    let other_ws_report = add_to_project_with_cwd(&other_ws_opts, &other_ws).unwrap();
    assert_eq!(
        other_ws_report.workspace_membership,
        WorkspaceMembership::ExternalWorkspace
    );
    let expected_abs_manifest = rules_dir.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&other_ws_report, &other_ws_opts),
        vec![
            format!("cargo test --manifest-path {expected_abs_manifest}"),
            format!("cargo mires test --manifest-path {expected_abs_manifest}"),
            format!("cargo mires build --manifest-path {expected_abs_manifest} --release --npm"),
        ]
    );

    // 2. Excluded crate inside a workspace is treated as standalone, and running from inside
    // an excluded crate targeting a workspace member also uses `--manifest-path`.
    let excluded_dir = ws.join("standalone");
    fs::create_dir_all(excluded_dir.join("src")).unwrap();
    fs::write(
        excluded_dir.join("Cargo.toml"),
        "[package]\nname = \"standalone\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let excluded_opts = AddCliOptions {
        path: excluded_dir.clone(),
        ..AddCliOptions::default()
    };
    let excluded_report = add_to_project_with_cwd(&excluded_opts, &ws).unwrap();
    assert_eq!(excluded_report.package_name.as_deref(), Some("standalone"));
    assert_eq!(
        excluded_report.workspace_membership,
        WorkspaceMembership::Standalone
    );
    let from_excluded_opts = AddCliOptions {
        path: PathBuf::from("..").join("crates").join("rules"),
        ..AddCliOptions::default()
    };
    let from_excluded_report = add_to_project_with_cwd(&from_excluded_opts, &excluded_dir).unwrap();
    assert_eq!(
        from_excluded_report.workspace_membership,
        WorkspaceMembership::ExternalWorkspace
    );

    // 3. Standalone crate in a subdirectory -> `--manifest-path <dir>/Cargo.toml`.
    let solo = temp_dir("standalone-next-steps");
    fs::create_dir_all(solo.join("src")).unwrap();
    fs::write(
        solo.join("Cargo.toml"),
        "[package]\nname = \"solo\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let solo_opts = AddCliOptions {
        path: solo.clone(),
        ..AddCliOptions::default()
    };
    let solo_report = add_to_project_with_cwd(&solo_opts, &outer).unwrap();
    assert_eq!(solo_report.package_name.as_deref(), Some("solo"));
    assert_eq!(
        solo_report.workspace_membership,
        WorkspaceMembership::Standalone
    );
    let expected_manifest = solo.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&solo_report, &solo_opts),
        vec![
            format!("cargo test --manifest-path {expected_manifest}"),
            format!("cargo mires test --manifest-path {expected_manifest}"),
            format!("cargo mires build --manifest-path {expected_manifest} --release --npm"),
        ]
    );
    let solo_vite_opts = AddCliOptions {
        vite: true,
        ..solo_opts
    };
    assert_eq!(
        next_steps_lines(&solo_report, &solo_vite_opts),
        vec![
            "npm install".to_owned(),
            format!("cargo mires types --manifest-path {expected_manifest}"),
            "npm run dev".to_owned(),
        ]
    );

    // 4. Standalone crate at `.` -> plain commands without `-p` or `--manifest-path`.
    let cwd_report = AddReport {
        root: PathBuf::from("."),
        js_root: Some(PathBuf::from(".")),
        js_package_manager: JsPackageManager::Npm,
        package_name: Some("solo".to_owned()),
        workspace_membership: WorkspaceMembership::Standalone,
        actions: Vec::new(),
        has_existing_exports: true,
    };
    assert_eq!(
        next_steps_lines(&cwd_report, &AddCliOptions::default()),
        vec![
            "cargo test",
            "cargo mires test",
            "cargo mires build --release --npm",
        ]
    );
    assert_eq!(
        next_steps_lines(
            &cwd_report,
            &AddCliOptions {
                nextjs: true,
                ..AddCliOptions::default()
            }
        ),
        vec!["npm install", "cargo mires types", "npm run dev"]
    );

    let _ = fs::remove_dir_all(&outer);
    let _ = fs::remove_dir_all(&solo);
}

#[test]
fn add_nextjs_persists_use_client_in_cargo_metadata() {
    // 1. Fresh Cargo.toml gets `[package.metadata.mires]` with `use-client = "auto"`.
    let root = temp_dir("nextjs-use-client");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"next-app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(root.join("package.json"), "{\"name\": \"next-app\"}\n").unwrap();

    let opts = AddCliOptions {
        path: root.clone(),
        nextjs: true,
        react: true,
        ..AddCliOptions::default()
    };
    add_to_project(&opts).unwrap();
    let cargo = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    assert!(
        cargo.contains(
            "[package.metadata.mires]\nformat = \"esm\"\ndts = true\nuse-client = \"auto\"\n"
        ),
        "expected use-client = \"auto\" in [package.metadata.mires]:\n{cargo}"
    );
    // Idempotent on second run.
    let second = add_to_project(&opts).unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    // 2. Existing `[package.metadata.mires]` without `use-client` gets `use-client = "auto"` inserted.
    let deps = DependencySpecs::resolve(None).unwrap();
    let existing_meta = "[package]\nname = \"next-app\"\nversion = \"0.1.0\"\n\n[package.metadata.mires]\nformat = \"esm\"\ndts = true\n";
    let (patched, notes) = patch_cargo_toml(
        existing_meta,
        &deps,
        CargoPatchOptions {
            include_react: true,
            use_client: true,
            has_src_lib: false,
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(patched.contains("use-client = \"auto\""), "{patched}");
    assert!(
        notes.iter().any(|n| n.contains("use-client = \"auto\"")),
        "{notes:?}"
    );

    // 3. Explicit `use-client = false` is preserved and not duplicated.
    let explicit_false = "[package]\nname = \"next-app\"\nversion = \"0.1.0\"\n\n[package.metadata.mires]\nformat = \"esm\"\nuse-client = false\n";
    let (kept, _) = patch_cargo_toml(
        explicit_false,
        &deps,
        CargoPatchOptions {
            include_react: false,
            use_client: true,
            has_src_lib: false,
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(kept.contains("use-client = false"), "{kept}");
    assert!(!kept.contains("use-client = \"auto\""), "{kept}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn add_with_js_bundler_ensures_target_in_gitignore() {
    // 1. Missing `.gitignore`: `--dry-run` plans without writing; apply writes `mires-env.d.ts` + `/target`; re-run is idempotent.
    let root = temp_dir("gitignore-target");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"tw-app\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(root.join("package.json"), "{\"name\": \"tw-app\"}\n").unwrap();

    let dry = add_to_project(&AddCliOptions {
        path: root.clone(),
        vite: true,
        dry_run: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    assert!(!root.join(".gitignore").exists());
    assert!(dry.actions.iter().any(|a| a.path == root.join(".gitignore")
        && a.status == ActionStatus::Created
        && a.summary.contains("/target")));

    add_to_project(&AddCliOptions {
        path: root.clone(),
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    let gi = fs::read_to_string(root.join(".gitignore")).unwrap();
    assert_eq!(gi, "mires-env.d.ts\n/target\n");

    let second = add_to_project(&AddCliOptions {
        path: root.clone(),
        vite: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));
    let _ = fs::remove_dir_all(&root);

    // 2. Existing `.gitignore` variants already ignoring `target` are left untouched for `/target`.
    for existing in ["target\n", "/target\n", "target/\n", "/target/\n"] {
        let dir = temp_dir("gitignore-already");
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"gi\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(dir.join("package.json"), "{\"name\": \"gi\"}\n").unwrap();
        fs::write(
            dir.join(".gitignore"),
            format!("mires-env.d.ts\n{existing}"),
        )
        .unwrap();

        let report = add_to_project(&AddCliOptions {
            path: dir.clone(),
            esbuild: true,
            ..AddCliOptions::default()
        })
        .unwrap();
        let gi_action = report
            .actions
            .iter()
            .find(|a| a.path == dir.join(".gitignore"))
            .unwrap();
        assert_eq!(
            gi_action.status,
            ActionStatus::Unchanged,
            "existing={existing:?}"
        );
        assert_eq!(
            fs::read_to_string(dir.join(".gitignore")).unwrap(),
            format!("mires-env.d.ts\n{existing}")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Commented `# /target` or unrelated `target-dir` does NOT count as ignoring `/target`.
    let commented = temp_dir("gitignore-comment");
    fs::write(
        commented.join("Cargo.toml"),
        "[package]\nname = \"gi-c\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(commented.join("package.json"), "{\"name\": \"gi-c\"}\n").unwrap();
    fs::write(
        commented.join(".gitignore"),
        "# /target\ntarget-dir\nmires-env.d.ts\n",
    )
    .unwrap();
    add_to_project(&AddCliOptions {
        path: commented.clone(),
        nextjs: true,
        ..AddCliOptions::default()
    })
    .unwrap();
    let updated_gi = fs::read_to_string(commented.join(".gitignore")).unwrap();
    assert_eq!(
        updated_gi,
        "# /target\ntarget-dir\nmires-env.d.ts\n/target\n"
    );
    let _ = fs::remove_dir_all(&commented);

    // 4. Subfolder crate updates BOTH `<js_root>/.gitignore` and `<crate_root>/.gitignore`.
    let js_root = temp_dir("gitignore-sub");
    let crate_dir = js_root.join("crates").join("ui");
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"ui\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(js_root.join("package.json"), "{\"name\": \"web\"}\n").unwrap();
    fs::write(js_root.join(".gitignore"), "node_modules\n").unwrap();

    let opts = AddCliOptions {
        path: crate_dir.clone(),
        vite: true,
        ..AddCliOptions::default()
    };
    add_to_project(&opts).unwrap();
    assert_eq!(
        fs::read_to_string(js_root.join(".gitignore")).unwrap(),
        "node_modules\nmires-env.d.ts\n/target\n"
    );
    assert_eq!(
        fs::read_to_string(crate_dir.join(".gitignore")).unwrap(),
        "/target\n"
    );
    let rerun = add_to_project(&opts).unwrap();
    assert!(rerun
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    let _ = fs::remove_dir_all(&js_root);
}

#[test]
fn nested_js_project_next_steps_cd_into_child_and_preserve_cwd_case() {
    // 1. `cargo mires add vite-app/rust --vite` from a parent JS project patches only `vite-app`,
    //    leaves parent `package.json` untouched, and puts `cargo mires types --manifest-path ...`
    //    before `cd vite-app`, `npm install`, `npm run dev`.
    let parent = temp_dir("nested-js-onboarding");
    let vite_app = parent.join("vite-app");
    let rust_crate = vite_app.join("rust");
    fs::create_dir_all(rust_crate.join("src")).unwrap();

    let parent_pkg = "{\"name\": \"parent-monorepo\", \"private\": true}\n";
    fs::write(parent.join("package.json"), parent_pkg).unwrap();
    fs::write(
        vite_app.join("package.json"),
        "{\"name\": \"vite-app\", \"private\": true, \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();
    fs::write(
        vite_app.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({ plugins: [] });\n",
    )
    .unwrap();
    fs::write(
        rust_crate.join("Cargo.toml"),
        "[package]\nname = \"vite-rust\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(rust_crate.join("src").join("lib.rs"), "").unwrap();

    let nested_rel = PathBuf::from("vite-app").join("rust");
    let nested_opts = AddCliOptions {
        path: nested_rel.clone(),
        vite: true,
        ..AddCliOptions::default()
    };
    let nested_report = add_to_project_with_cwd(&nested_opts, &parent).unwrap();

    assert_eq!(
        fs::read_to_string(parent.join("package.json")).unwrap(),
        parent_pkg,
        "parent package.json must remain untouched"
    );
    let child_pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(vite_app.join("package.json")).unwrap()).unwrap();
    assert_eq!(child_pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    let child_vite = fs::read_to_string(vite_app.join("vite.config.ts")).unwrap();
    assert!(child_vite.contains("crateDir: \"./rust\""), "{child_vite}");

    assert_eq!(nested_report.js_root, Some(PathBuf::from("vite-app")));
    let expected_manifest = nested_rel.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&nested_report, &nested_opts),
        vec![
            format!("cargo mires types --manifest-path {expected_manifest}"),
            "cd vite-app".to_owned(),
            "npm install".to_owned(),
            "npm run dev".to_owned(),
        ]
    );

    // 2. `cargo mires add . --vite` invoked from inside a crate living under a parent JS project
    //    emits `cd ..` after `cargo mires types`.
    let from_rust_opts = AddCliOptions {
        path: PathBuf::from("."),
        vite: true,
        ..AddCliOptions::default()
    };
    let from_rust_report = add_to_project_with_cwd(&from_rust_opts, &rust_crate).unwrap();
    assert_eq!(from_rust_report.js_root, Some(PathBuf::from("..")));
    assert_eq!(
        next_steps_lines(&from_rust_report, &from_rust_opts),
        vec!["cargo mires types", "cd ..", "npm install", "npm run dev"]
    );

    // 3. `cargo mires add . --vite` in a co-located project preserves the exact 3-line Next Steps
    //    without `cd`.
    let colocated = temp_dir("colocated-js-onboarding");
    fs::create_dir_all(colocated.join("src")).unwrap();
    fs::write(
        colocated.join("Cargo.toml"),
        "[package]\nname = \"colocated\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(colocated.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        colocated.join("package.json"),
        "{\"name\": \"colocated\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();
    let dot_opts = AddCliOptions {
        path: PathBuf::from("."),
        vite: true,
        ..AddCliOptions::default()
    };
    let dot_report = add_to_project_with_cwd(&dot_opts, &colocated).unwrap();
    assert_eq!(dot_report.js_root, Some(PathBuf::from(".")));
    assert_eq!(
        next_steps_lines(&dot_report, &dot_opts),
        vec!["npm install", "cargo mires types", "npm run dev"]
    );

    // 4. Nested JS project path containing spaces is shell-quoted and works with `--esbuild`.
    let spaced_app = parent.join("my esbuild app");
    let spaced_rust = spaced_app.join("rust");
    fs::create_dir_all(spaced_rust.join("src")).unwrap();
    fs::write(
        spaced_app.join("package.json"),
        "{\"name\": \"spaced-app\"}\n",
    )
    .unwrap();
    fs::write(
        spaced_rust.join("Cargo.toml"),
        "[package]\nname = \"spaced-rust\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(spaced_rust.join("src").join("lib.rs"), "").unwrap();

    let spaced_rel = PathBuf::from("my esbuild app").join("rust");
    let esbuild_opts = AddCliOptions {
        path: spaced_rel.clone(),
        esbuild: true,
        ..AddCliOptions::default()
    };
    let spaced_report = add_to_project_with_cwd(&esbuild_opts, &parent).unwrap();
    assert_eq!(spaced_report.js_root, Some(PathBuf::from("my esbuild app")));
    let expected_spaced_manifest = spaced_rel.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&spaced_report, &esbuild_opts),
        vec![
            format!("cargo mires types --manifest-path \"{expected_spaced_manifest}\""),
            "cd \"my esbuild app\"".to_owned(),
            "npm install".to_owned(),
            "node build.mjs".to_owned(),
        ]
    );

    fs::remove_dir_all(&parent).unwrap();
    fs::remove_dir_all(&colocated).unwrap();
}

#[test]
fn detects_js_package_manager_for_next_steps_across_lockfiles_field_and_workspace_root() {
    // 0. Exhaustive command formatting helper checks.
    assert_eq!(JsPackageManager::Npm.install_cmd(), "npm install");
    assert_eq!(JsPackageManager::Pnpm.install_cmd(), "pnpm install");
    assert_eq!(JsPackageManager::Yarn.install_cmd(), "yarn install");
    assert_eq!(JsPackageManager::Bun.install_cmd(), "bun install");
    assert_eq!(JsPackageManager::Npm.run_script_cmd("dev"), "npm run dev");
    assert_eq!(
        JsPackageManager::Npm.run_script_cmd("build"),
        "npm run build"
    );
    assert_eq!(JsPackageManager::Pnpm.run_script_cmd("dev"), "pnpm run dev");
    assert_eq!(
        JsPackageManager::Pnpm.run_script_cmd("build"),
        "pnpm run build"
    );
    assert_eq!(JsPackageManager::Yarn.run_script_cmd("dev"), "yarn dev");
    assert_eq!(JsPackageManager::Yarn.run_script_cmd("build"), "yarn build");
    assert_eq!(JsPackageManager::Bun.run_script_cmd("dev"), "bun run dev");
    assert_eq!(
        JsPackageManager::Bun.run_script_cmd("build"),
        "bun run build"
    );

    struct PmCase {
        tag: &'static str,
        pkg_json: &'static str,
        lockfile: Option<&'static str>,
        expected_pm: JsPackageManager,
        expected_install: &'static str,
        expected_dev: &'static str,
    }

    let cases = [
        PmCase {
            tag: "pm-pnpm-lock",
            pkg_json: "{\"name\": \"demo\"}\n",
            lockfile: Some("pnpm-lock.yaml"),
            expected_pm: JsPackageManager::Pnpm,
            expected_install: "pnpm install",
            expected_dev: "pnpm run dev",
        },
        PmCase {
            tag: "pm-pnpm-field-overrides-lock",
            pkg_json: "{\"name\": \"demo\", \"packageManager\": \"pnpm@9.12.0+sha256.deadbeef\"}\n",
            lockfile: Some("package-lock.json"),
            expected_pm: JsPackageManager::Pnpm,
            expected_install: "pnpm install",
            expected_dev: "pnpm run dev",
        },
        PmCase {
            tag: "pm-yarn-lock",
            pkg_json: "{\"name\": \"demo\"}\n",
            lockfile: Some("yarn.lock"),
            expected_pm: JsPackageManager::Yarn,
            expected_install: "yarn install",
            expected_dev: "yarn dev",
        },
        PmCase {
            tag: "pm-bun-lock",
            pkg_json: "{\"name\": \"demo\"}\n",
            lockfile: Some("bun.lock"),
            expected_pm: JsPackageManager::Bun,
            expected_install: "bun install",
            expected_dev: "bun run dev",
        },
        PmCase {
            tag: "pm-bun-lockb",
            pkg_json: "{\"name\": \"demo\"}\n",
            lockfile: Some("bun.lockb"),
            expected_pm: JsPackageManager::Bun,
            expected_install: "bun install",
            expected_dev: "bun run dev",
        },
        PmCase {
            tag: "pm-default-npm",
            pkg_json: "{\"name\": \"demo\"}\n",
            lockfile: None,
            expected_pm: JsPackageManager::Npm,
            expected_install: "npm install",
            expected_dev: "npm run dev",
        },
    ];

    for case in &cases {
        let root = temp_dir(case.tag);
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"pm-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(root.join("src").join("lib.rs"), "").unwrap();
        fs::write(root.join("package.json"), case.pkg_json).unwrap();
        if let Some(lock) = case.lockfile {
            fs::write(root.join(lock), "").unwrap();
        }

        let opts = AddCliOptions {
            path: PathBuf::from("."),
            vite: true,
            ..AddCliOptions::default()
        };
        let report = add_to_project_with_cwd(&opts, &root).unwrap();
        assert_eq!(report.js_package_manager, case.expected_pm, "{}", case.tag);
        assert_eq!(
            next_steps_lines(&report, &opts),
            vec![
                case.expected_install.to_owned(),
                "cargo mires types".to_owned(),
                case.expected_dev.to_owned(),
            ],
            "{}",
            case.tag
        );

        let esbuild_opts = AddCliOptions {
            path: PathBuf::from("."),
            esbuild: true,
            ..AddCliOptions::default()
        };
        assert_eq!(
            next_steps_lines(&report, &esbuild_opts),
            vec![
                case.expected_install.to_owned(),
                "cargo mires types".to_owned(),
                "node build.mjs".to_owned(),
            ],
            "{} esbuild",
            case.tag
        );

        fs::remove_dir_all(&root).unwrap();
    }

    // Workspace-root lockfile with nested JS app walks upward up to `.git`, and does not cross `.git`.
    let outer = temp_dir("pm-workspace-root");
    fs::write(outer.join("yarn.lock"), "").unwrap();
    let repo = outer.join("repo");
    let nested_js = repo.join("apps").join("web");
    let nested_crate = nested_js.join("rust");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(nested_crate.join("src")).unwrap();
    fs::write(repo.join("pnpm-lock.yaml"), "").unwrap();
    fs::write(
        nested_js.join("package.json"),
        "{\"name\": \"web\", \"private\": true}\n",
    )
    .unwrap();
    fs::write(
        nested_crate.join("Cargo.toml"),
        "[package]\nname = \"web-rust\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(nested_crate.join("src").join("lib.rs"), "").unwrap();

    let nested_rel = PathBuf::from("apps").join("web").join("rust");
    let nested_opts = AddCliOptions {
        path: nested_rel.clone(),
        vite: true,
        ..AddCliOptions::default()
    };
    let nested_report = add_to_project_with_cwd(&nested_opts, &repo).unwrap();
    assert_eq!(nested_report.js_package_manager, JsPackageManager::Pnpm);
    let expected_js_dir = PathBuf::from("apps").join("web");
    let expected_manifest = nested_rel.join("Cargo.toml").display().to_string();
    assert_eq!(
        next_steps_lines(&nested_report, &nested_opts),
        vec![
            format!("cargo mires types --manifest-path {expected_manifest}"),
            format!("cd {}", expected_js_dir.display()),
            "pnpm install".to_owned(),
            "pnpm run dev".to_owned(),
        ]
    );

    // Removing `repo/pnpm-lock.yaml` must NOT leak `outer/yarn.lock` across `repo/.git`.
    fs::remove_file(repo.join("pnpm-lock.yaml")).unwrap();
    let after_remove = add_to_project_with_cwd(&nested_opts, &repo).unwrap();
    assert_eq!(after_remove.js_package_manager, JsPackageManager::Npm);

    fs::remove_dir_all(&outer).unwrap();
}

#[test]
fn discovers_single_child_js_app_and_rejects_ambiguous_children_atomically() {
    // 1. Rust root with single child `web/` Vite app (plus ignored dirs like `target/`, `src/`, `.hidden/`).
    let root = temp_dir("child-js-single");
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("target")).unwrap();
    fs::create_dir_all(root.join(".hidden")).unwrap();
    fs::create_dir_all(root.join("web")).unwrap();

    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"my-crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(root.join("src").join("lib.rs"), "").unwrap();
    // Stray package.json in skipped directories must be ignored.
    fs::write(root.join("target").join("package.json"), "{}\n").unwrap();
    fs::write(root.join(".hidden").join("package.json"), "{}\n").unwrap();
    fs::write(root.join("pnpm-lock.yaml"), "").unwrap();
    fs::write(
        root.join("web").join("package.json"),
        "{\n  \"name\": \"web\",\n  \"private\": true,\n  \"scripts\": {\n    \"build\": \"tsc -b && vite build\"\n  },\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        root.join("web").join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\n\nexport default defineConfig({\n  plugins: [],\n});\n",
    )
    .unwrap();

    let opts = AddCliOptions {
        path: PathBuf::from("."),
        vite: true,
        react: true,
        ..AddCliOptions::default()
    };
    let report = add_to_project_with_cwd(&opts, &root).unwrap();

    assert!(
        !root.join("vite.config.ts").exists(),
        "must not create a duplicate vite.config.ts at Rust root"
    );
    let web_vite = fs::read_to_string(root.join("web").join("vite.config.ts")).unwrap();
    assert!(web_vite.contains("crateDir: \"..\""), "{web_vite}");
    assert!(web_vite.contains("miresVitePlugin("), "{web_vite}");

    let web_pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("web").join("package.json")).unwrap())
            .unwrap();
    assert_eq!(web_pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    assert_eq!(
        web_pkg["scripts"]["build"],
        r#"cargo mires types --manifest-path "../Cargo.toml" --js-dir . && tsc -b && vite build"#
    );

    let root_gi = fs::read_to_string(root.join(".gitignore")).unwrap();
    assert!(root_gi.contains("/target"), "{root_gi}");
    let web_gi = fs::read_to_string(root.join("web").join(".gitignore")).unwrap();
    assert!(web_gi.contains("mires-env.d.ts"), "{web_gi}");
    assert!(!web_gi.contains("/target"), "{web_gi}");

    assert_eq!(report.js_root, Some(PathBuf::from("web")));
    assert_eq!(report.js_package_manager, JsPackageManager::Pnpm);
    assert_eq!(
        next_steps_lines(&report, &opts),
        vec![
            "cargo mires types",
            "cd web",
            "pnpm install",
            "pnpm run dev",
        ]
    );

    // Second run is a clean no-op.
    let second = add_to_project_with_cwd(&opts, &root).unwrap();
    assert!(second
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    fs::remove_dir_all(&root).unwrap();

    // 2. Rust root with two child JS apps (`web/` and `admin/`) fails cleanly and touches zero files.
    let multi = temp_dir("child-js-ambiguous");
    fs::create_dir_all(multi.join(".git")).unwrap();
    fs::create_dir_all(multi.join("src")).unwrap();
    fs::create_dir_all(multi.join("web")).unwrap();
    fs::create_dir_all(multi.join("admin")).unwrap();

    let orig_cargo = "[package]\nname = \"multi\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    let orig_web_pkg = "{\"name\": \"web\"}\n";
    let orig_admin_pkg = "{\"name\": \"admin\"}\n";
    fs::write(multi.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(multi.join("src").join("lib.rs"), "").unwrap();
    fs::write(multi.join("web").join("package.json"), orig_web_pkg).unwrap();
    fs::write(multi.join("admin").join("package.json"), orig_admin_pkg).unwrap();

    let err = add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            vite: true,
            ..AddCliOptions::default()
        },
        &multi,
    )
    .expect_err("multiple child JS dirs must require --js-dir")
    .to_string();
    assert!(err.contains("`admin`"), "{err}");
    assert!(err.contains("`web`"), "{err}");
    assert!(err.contains("--js-dir"), "{err}");
    assert!(err.contains("no files were modified"), "{err}");
    assert_eq!(
        fs::read_to_string(multi.join("Cargo.toml")).unwrap(),
        orig_cargo
    );
    assert_eq!(
        fs::read_to_string(multi.join("web").join("package.json")).unwrap(),
        orig_web_pkg
    );
    assert_eq!(
        fs::read_to_string(multi.join("admin").join("package.json")).unwrap(),
        orig_admin_pkg
    );
    assert!(!multi.join(".gitignore").exists());
    assert!(!multi.join("web").join("vite.config.ts").exists());
    assert!(!multi.join("admin").join("vite.config.ts").exists());

    // 3. Explicit `--js-dir web` resolves the ambiguity and touches only `web/`.
    let explicit_opts = AddCliOptions {
        path: PathBuf::from("."),
        js_dir: Some(PathBuf::from("web")),
        vite: true,
        ..AddCliOptions::default()
    };
    let explicit_report = add_to_project_with_cwd(&explicit_opts, &multi).unwrap();
    assert_eq!(
        fs::read_to_string(multi.join("admin").join("package.json")).unwrap(),
        orig_admin_pkg,
        "unselected admin/ must remain untouched"
    );
    let web_vite = fs::read_to_string(multi.join("web").join("vite.config.ts")).unwrap();
    assert!(web_vite.contains("crateDir: \"..\""), "{web_vite}");
    assert_eq!(explicit_report.js_root, Some(PathBuf::from("web")));
    assert_eq!(
        next_steps_lines(&explicit_report, &explicit_opts),
        vec!["cargo mires types", "cd web", "npm install", "npm run dev"]
    );

    fs::remove_dir_all(&multi).unwrap();
}

#[test]
fn explicit_js_dir_supports_sibling_app_bundlers_and_errors_cleanly() {
    let repo = temp_dir("explicit-js-dir-sibling");
    let crate_dir = repo.join("crate");
    let frontend_dir = repo.join("frontend");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::create_dir_all(&frontend_dir).unwrap();

    let orig_cargo =
        "[package]\nname = \"sibling-crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    fs::write(crate_dir.join("Cargo.toml"), orig_cargo).unwrap();
    fs::write(crate_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        frontend_dir.join("package.json"),
        "{\n  \"name\": \"frontend\",\n  \"scripts\": {\n    \"typecheck\": \"tsc --noEmit\"\n  },\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        frontend_dir.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({ plugins: [] });\n",
    )
    .unwrap();
    fs::write(frontend_dir.join("yarn.lock"), "").unwrap();

    // Missing `--js-dir` fails atomically without modifying Cargo.toml.
    let missing_err = add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            js_dir: Some(PathBuf::from("..").join("does-not-exist")),
            vite: true,
            ..AddCliOptions::default()
        },
        &crate_dir,
    )
    .expect_err("nonexistent --js-dir must fail")
    .to_string();
    assert!(missing_err.contains("does not exist"), "{missing_err}");
    assert_eq!(
        fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap(),
        orig_cargo
    );

    // `--js-dir` without any bundler flag fails cleanly without modifying Cargo.toml.
    let no_bundler_err = add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            js_dir: Some(PathBuf::from("..").join("frontend")),
            ..AddCliOptions::default()
        },
        &crate_dir,
    )
    .expect_err("--js-dir without bundler flag must fail")
    .to_string();
    assert!(no_bundler_err.contains("--js-dir"), "{no_bundler_err}");
    assert_eq!(
        fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap(),
        orig_cargo
    );

    // Explicit `--js-dir ../frontend` with `--vite`.
    let rel_frontend = PathBuf::from("..").join("frontend");
    let vite_opts = AddCliOptions {
        path: PathBuf::from("."),
        js_dir: Some(rel_frontend.clone()),
        vite: true,
        ..AddCliOptions::default()
    };
    let vite_report = add_to_project_with_cwd(&vite_opts, &crate_dir).unwrap();
    let frontend_vite = fs::read_to_string(frontend_dir.join("vite.config.ts")).unwrap();
    assert!(
        frontend_vite.contains("crateDir: \"../crate\""),
        "{frontend_vite}"
    );
    let frontend_pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(frontend_dir.join("package.json")).unwrap())
            .unwrap();
    assert_eq!(frontend_pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    assert_eq!(
        frontend_pkg["scripts"]["typecheck"],
        r#"cargo mires types --manifest-path "../crate/Cargo.toml" --js-dir . && tsc --noEmit"#
    );
    assert_eq!(vite_report.js_root, Some(rel_frontend.clone()));
    assert_eq!(vite_report.js_package_manager, JsPackageManager::Yarn);
    assert_eq!(
        next_steps_lines(&vite_report, &vite_opts),
        vec![
            "cargo mires types".to_owned(),
            format!("cd {}", rel_frontend.display()),
            "yarn install".to_owned(),
            "yarn dev".to_owned(),
        ]
    );

    // Explicit `--js-dir ../next-app` with `--nextjs` and `--js-dir ../esb-app` with `--esbuild`.
    let next_dir = repo.join("next-app");
    fs::create_dir_all(&next_dir).unwrap();
    fs::write(next_dir.join("package.json"), "{\"name\": \"next-app\"}\n").unwrap();
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            js_dir: Some(PathBuf::from("..").join("next-app")),
            nextjs: true,
            ..AddCliOptions::default()
        },
        &crate_dir,
    )
    .unwrap();
    let next_cfg = fs::read_to_string(next_dir.join("next.config.mjs")).unwrap();
    assert!(next_cfg.contains("crateDir: \"../crate\""), "{next_cfg}");

    let esb_dir = repo.join("esb-app");
    fs::create_dir_all(&esb_dir).unwrap();
    fs::write(esb_dir.join("package.json"), "{\"name\": \"esb-app\"}\n").unwrap();
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            js_dir: Some(PathBuf::from("..").join("esb-app")),
            esbuild: true,
            ..AddCliOptions::default()
        },
        &crate_dir,
    )
    .unwrap();
    let esb_cfg = fs::read_to_string(esb_dir.join("build.mjs")).unwrap();
    assert!(esb_cfg.contains("crateDir: \"../crate\""), "{esb_cfg}");
    assert!(esb_cfg.contains("projectRoot: \".\""), "{esb_cfg}");

    // Re-running with different `--js-dir` updates `[package.metadata.mires].js-dir` in place.
    let final_cargo = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(
        final_cargo.contains("js-dir = \"../esb-app\""),
        "expected updated js-dir in Cargo.toml:\n{final_cargo}"
    );
    assert!(
        !final_cargo.contains("js-dir = \"../frontend\""),
        "old js-dir must be replaced, not duplicated:\n{final_cargo}"
    );
    assert_eq!(
        final_cargo.matches("js-dir =").count(),
        1,
        "js-dir must appear exactly once:\n{final_cargo}"
    );

    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn add_persists_and_updates_js_dir_metadata_for_sibling_and_child_apps_with_spaces() {
    // 1. Sibling JS app with spaces (`../shop ui`) persists `js-dir = "../shop ui"` in Cargo.toml,
    //    is idempotent on re-run, updates cleanly when retargeted to `../admin ui`, and does not
    //    put `mires-env.d.ts` in the crate `.gitignore`.
    let repo = temp_dir("persist-js-dir-sibling");
    let crate_dir = repo.join("crate");
    let shop_ui = repo.join("shop ui");
    let admin_ui = repo.join("admin ui");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::create_dir_all(&shop_ui).unwrap();
    fs::create_dir_all(&admin_ui).unwrap();

    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"shop-core\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        shop_ui.join("package.json"),
        "{\"name\": \"shop-ui\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();
    fs::write(
        admin_ui.join("package.json"),
        "{\"name\": \"admin-ui\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();

    let shop_opts = AddCliOptions {
        path: PathBuf::from("."),
        js_dir: Some(PathBuf::from("..").join("shop ui")),
        vite: true,
        ..AddCliOptions::default()
    };
    add_to_project_with_cwd(&shop_opts, &crate_dir).unwrap();
    let cargo_v1 = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(
        cargo_v1.contains("js-dir = \"../shop ui\"\n"),
        "expected quoted sibling js-dir in Cargo.toml:\n{cargo_v1}"
    );
    let crate_gi = fs::read_to_string(crate_dir.join(".gitignore")).unwrap();
    assert!(crate_gi.contains("/target"), "{crate_gi}");
    assert!(!crate_gi.contains("mires-env.d.ts"), "{crate_gi}");
    let shop_gi = fs::read_to_string(shop_ui.join(".gitignore")).unwrap();
    assert!(shop_gi.contains("mires-env.d.ts"), "{shop_gi}");

    // Second run with same `--js-dir` is a no-op.
    let rerun = add_to_project_with_cwd(&shop_opts, &crate_dir).unwrap();
    assert!(rerun
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    // Re-running with a different `--js-dir` updates `js-dir` in place.
    let admin_opts = AddCliOptions {
        path: PathBuf::from("."),
        js_dir: Some(PathBuf::from("..").join("admin ui")),
        vite: true,
        ..AddCliOptions::default()
    };
    add_to_project_with_cwd(&admin_opts, &crate_dir).unwrap();
    let cargo_v2 = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(
        cargo_v2.contains("js-dir = \"../admin ui\"\n"),
        "expected updated js-dir:\n{cargo_v2}"
    );
    assert!(!cargo_v2.contains("../shop ui"), "{cargo_v2}");
    assert_eq!(cargo_v2.matches("js-dir =").count(), 1);

    // Running `add` without bundler flags (e.g. `--react`) preserves existing `js-dir`.
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("."),
            react: true,
            ..AddCliOptions::default()
        },
        &crate_dir,
    )
    .unwrap();
    let cargo_v3 = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(
        cargo_v3.contains("js-dir = \"../admin ui\"\n"),
        "non-bundler add must preserve existing js-dir:\n{cargo_v3}"
    );

    fs::remove_dir_all(&repo).unwrap();

    // 2. Auto-discovered single child JS app with spaces (`shop ui`) persists `js-dir = "shop ui"`.
    let child_repo = temp_dir("persist-js-dir-child");
    let child_ui = child_repo.join("shop ui");
    fs::create_dir_all(child_repo.join(".git")).unwrap();
    fs::create_dir_all(child_repo.join("src")).unwrap();
    fs::create_dir_all(&child_ui).unwrap();
    fs::write(
        child_repo.join("Cargo.toml"),
        "[package]\nname = \"root-crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(child_repo.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        child_ui.join("package.json"),
        "{\"name\": \"shop-ui\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();

    let child_opts = AddCliOptions {
        path: PathBuf::from("."),
        vite: true,
        ..AddCliOptions::default()
    };
    add_to_project_with_cwd(&child_opts, &child_repo).unwrap();
    let child_cargo = fs::read_to_string(child_repo.join("Cargo.toml")).unwrap();
    assert!(
        child_cargo.contains("js-dir = \"shop ui\"\n"),
        "expected child js-dir in Cargo.toml:\n{child_cargo}"
    );
    let child_rerun = add_to_project_with_cwd(&child_opts, &child_repo).unwrap();
    assert!(child_rerun
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    fs::remove_dir_all(&child_repo).unwrap();

    // 3. Direct `patch_cargo_toml` preserves inline comments when updating `js_dir` and leaves
    //    co-located manifests without `js-dir`.
    let deps = DependencySpecs::resolve(None).unwrap();
    let with_comment = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[package.metadata.mires]\nformat = \"esm\"\njs_dir = '../old' # keep note\n";
    let (updated, notes) = patch_cargo_toml(
        with_comment,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("../shop ui"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        updated.contains("js_dir = \"../shop ui\" # keep note\n"),
        "expected inline comment preserved:\n{updated}"
    );
    assert!(
        notes.iter().any(|n| n.contains("updated `js_dir")),
        "{notes:?}"
    );

    let (coloc_fresh, _) = patch_cargo_toml(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Colocated,
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        !coloc_fresh.contains("js-dir"),
        "co-located project must not emit js-dir:\n{coloc_fresh}"
    );
}

#[test]
fn cargo_toml_editing_handles_all_nine_manifest_variants_with_cargo_metadata() {
    use crate::metadata::try_load_sysroot_metadata;

    let cases = [
        ("default", "", false),
        (
            "aliased",
            "[package.metadata.mires]\njs_dir = \"old\"     # durable",
            true,
        ),
        (
            "ordinary",
            "[package.metadata.mires]\njs-dir = \"old\"     # durable",
            true,
        ),
        ("dotted", "metadata.mires.js-dir = \"old\"", false),
        (
            "inline",
            "metadata.mires = { js-dir = \"old\", format = \"esm\" }",
            false,
        ),
        (
            "quoted",
            "[package.metadata.\"mires\"]\n\"js-dir\" = \"old\"",
            false,
        ),
        (
            "single",
            "[package.metadata.mires]\n'js-dir'= 'old'  # durable",
            true,
        ),
        (
            "multi",
            "[package.metadata.mires]\njs-dir = \"\"\"\nold\"\"\"",
            false,
        ),
        (
            "literal",
            "[package.metadata.mires]\njs-dir = '''\nold'''",
            false,
        ),
    ];

    let base = temp_dir("toml-nine-variants");
    for (name, extra, has_durable_comment) in cases {
        let dir = base.join(name);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("src").join("lib.rs"),
            "pub fn total() -> i32 { 42 }\n",
        )
        .unwrap();
        let initial = format!(
            "[package]\nname = \"metatest\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}\n"
        );
        let manifest = dir.join("Cargo.toml");
        fs::write(&manifest, &initial).unwrap();

        for app in [dir.clone(), dir.join("web app")] {
            fs::create_dir_all(&app).unwrap();
            fs::write(
                app.join("package.json"),
                "{\"name\":\"app\",\"private\":true,\"type\":\"module\"}\n",
            )
            .unwrap();
        }

        let add_web = AddCliOptions {
            path: PathBuf::from("."),
            esbuild: true,
            js_dir: Some(PathBuf::from("web app")),
            ..AddCliOptions::default()
        };

        // 1. Dry-run preserves Cargo.toml byte-for-byte.
        add_to_project_with_cwd(
            &AddCliOptions {
                dry_run: true,
                ..add_web.clone()
            },
            &dir,
        )
        .unwrap();
        assert_eq!(fs::read_to_string(&manifest).unwrap(), initial, "{name}");

        // 2. Apply wiring to `"web app"` and validate via real `cargo metadata`.
        add_to_project_with_cwd(&add_web, &dir).unwrap();
        let after_add = fs::read_to_string(&manifest).unwrap();
        if has_durable_comment {
            assert!(
                after_add.contains("# durable"),
                "{name}: comment lost:\n{after_add}"
            );
        }
        let meta_after = try_load_sysroot_metadata(Some(&manifest), None)
            .unwrap_or_else(|e| panic!("{name}: cargo metadata failed after add: {e}\n{after_add}"))
            .expect("expected package metadata");
        assert_eq!(
            meta_after.js_dir.as_deref(),
            Some("web app"),
            "{name}:\n{after_add}"
        );

        // 3. Repeating the exact command is byte-for-byte idempotent.
        let repeat = add_to_project_with_cwd(&add_web, &dir).unwrap();
        assert_eq!(
            fs::read_to_string(&manifest).unwrap(),
            after_add,
            "{name}: repeat mutated Cargo.toml"
        );
        assert!(
            repeat
                .actions
                .iter()
                .all(|a| a.status == ActionStatus::Unchanged),
            "{name}: expected all unchanged on repeat: {:?}",
            repeat.actions
        );

        // 4. Retargeting to `.` updates `js-dir` to `"."` and passes `cargo metadata`.
        let switch_dot = AddCliOptions {
            path: PathBuf::from("."),
            esbuild: true,
            js_dir: Some(PathBuf::from(".")),
            ..AddCliOptions::default()
        };
        add_to_project_with_cwd(&switch_dot, &dir).unwrap();
        let after_switch = fs::read_to_string(&manifest).unwrap();
        let meta_switched = try_load_sysroot_metadata(Some(&manifest), None)
            .unwrap_or_else(|e| {
                panic!("{name}: cargo metadata failed after switch: {e}\n{after_switch}")
            })
            .expect("expected package metadata");
        assert_eq!(
            meta_switched.js_dir.as_deref(),
            Some("."),
            "{name}:\n{after_switch}"
        );
    }

    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn cargo_toml_editing_handles_nested_inline_tables_dotted_inserts_and_multiline_edge_cases() {
    use super::toml_doc::TomlDoc;

    let deps = DependencySpecs::resolve(None).unwrap();

    // 1. `[package.metadata]` with inline table `mires = { 'js-dir' = 'old' }` + `--nextjs`
    //    inserts `use-client = true` inside the inline table and updates `'js-dir'` in place.
    let inline_under_meta = concat!(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n",
        "[package.metadata]\nmires = { 'js-dir' = 'old' } # inline note\n",
    );
    let (patched, _) = patch_cargo_toml(
        inline_under_meta,
        &deps,
        CargoPatchOptions {
            use_client: true,
            js_dir: CargoJsDirPatch::Set("../web"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched.contains("mires = { 'js-dir' = \"../web\", use-client = \"auto\" } # inline note"),
        "{patched}"
    );
    assert!(!patched.contains("[package.metadata.mires]"), "{patched}");
    assert!(TomlDoc::parse(&patched).is_ok(), "{patched}");

    // 2. Empty inline table `mires = {}` receives both `use-client` and `js-dir`.
    let empty_inline = concat!(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n",
        "[package.metadata]\nmires = {}\n",
    );
    let (patched_empty, _) = patch_cargo_toml(
        empty_inline,
        &deps,
        CargoPatchOptions {
            use_client: true,
            js_dir: CargoJsDirPatch::Set("web"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched_empty.contains("mires = { use-client = \"auto\", js-dir = \"web\" }"),
        "{patched_empty}"
    );
    assert!(TomlDoc::parse(&patched_empty).is_ok(), "{patched_empty}");

    // 3. Multiline TOML 1.1 inline table with trailing comma.
    let multiline_inline = concat!(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n",
        "[package.metadata]\nmires = {\n  format = \"esm\",\n}\n",
    );
    let (patched_ml_inline, _) = patch_cargo_toml(
        multiline_inline,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("web"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched_ml_inline.contains("  js-dir = \"web\","),
        "{patched_ml_inline}"
    );
    assert!(
        TomlDoc::parse(&patched_ml_inline).is_ok(),
        "{patched_ml_inline}"
    );

    // 4. Nested inline table `metadata = { mires = { 'js-dir' = 'old' } }` and ancestor inline
    //    table `metadata = { other = 1 }` without `mires` yet.
    let nested_inline = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nmetadata = { mires = { 'js-dir' = 'old' } }\n";
    let (patched_nested, _) = patch_cargo_toml(
        nested_inline,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("../app"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched_nested.contains("metadata = { mires = { 'js-dir' = \"../app\" } }"),
        "{patched_nested}"
    );
    assert!(TomlDoc::parse(&patched_nested).is_ok(), "{patched_nested}");

    let ancestor_inline =
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nmetadata = { other = 1 }\n";
    let (patched_anc, _) = patch_cargo_toml(
        ancestor_inline,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("../app"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        !patched_anc.contains("[package.metadata.mires]"),
        "{patched_anc}"
    );
    assert!(
        patched_anc.contains("mires = { format = \"esm\", dts = true, js-dir = \"../app\" }"),
        "{patched_anc}"
    );
    assert!(TomlDoc::parse(&patched_anc).is_ok(), "{patched_anc}");

    // 5. Dotted key under `[package.metadata]` without `js-dir` yet inserts dotted sibling keys.
    let dotted_missing = concat!(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n",
        "[package.metadata]\nmires.format = \"esm\"\n",
    );
    let (patched_dotted, _) = patch_cargo_toml(
        dotted_missing,
        &deps,
        CargoPatchOptions {
            use_client: true,
            js_dir: CargoJsDirPatch::Set("../web"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        patched_dotted.contains("mires.use-client = \"auto\"\n"),
        "{patched_dotted}"
    );
    assert!(
        patched_dotted.contains("mires.js-dir = \"../web\"\n"),
        "{patched_dotted}"
    );
    assert!(
        !patched_dotted.contains("[package.metadata.mires]"),
        "{patched_dotted}"
    );
    assert!(TomlDoc::parse(&patched_dotted).is_ok(), "{patched_dotted}");

    // 6. Multiline basic string with escaped newline, quotes, trailing comment, and idempotence.
    let ml_same = concat!(
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n",
        "[dependencies]\nmires = \"0.2\"\n\n",
        "[lints.rust]\nunexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }\n\n",
        "[package.metadata.mires]\njs-dir = \"\"\"\nweb \\\n  app\"\"\" # keep\n",
    );
    let (kept_same, notes_same) = patch_cargo_toml(
        ml_same,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("web app"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        kept_same, ml_same,
        "already-matching multiline string must be idempotent"
    );
    assert!(notes_same.is_empty(), "{notes_same:?}");

    let (updated_ml, _) = patch_cargo_toml(
        ml_same,
        &deps,
        CargoPatchOptions {
            js_dir: CargoJsDirPatch::Set("other app"),
            ..CargoPatchOptions::default()
        },
    )
    .unwrap();
    assert!(
        updated_ml.contains("js-dir = \"other app\" # keep\n"),
        "expected multiline value replaced cleanly keeping trailing comment:\n{updated_ml}"
    );
    assert!(TomlDoc::parse(&updated_ml).is_ok(), "{updated_ml}");
}

#[test]
fn cargo_toml_editing_fails_closed_atomically_on_malformed_and_conflicting_manifests() {
    let invalid_cases = [
        (
            "unclosed-quote",
            "[package]\nname = \"broken\nversion = \"0.1.0\"\n",
        ),
        (
            "unclosed-inline-table",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\nmetadata.mires = { js-dir = \"old\"\n",
        ),
        (
            "unclosed-array",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\n[lib]\ncrate-type = [\"rlib\"\n",
        ),
        (
            "duplicate-quoted-key",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\n[package.metadata.mires]\njs-dir = \"a\"\n'js-dir' = \"b\"\n",
        ),
        (
            "redefined-dotted-table",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\nmetadata.mires.js-dir = \"a\"\n[package.metadata.mires]\ndts = true\n",
        ),
        (
            "extended-inline-table",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\nmetadata.mires = { js-dir = \"a\" }\nmetadata.mires.dts = true\n",
        ),
        (
            "non-table-mires",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\nmetadata.mires = \"not-a-table\"\n",
        ),
        (
            "non-string-js-dir",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\n[package.metadata.mires]\njs-dir = 123\n",
        ),
        (
            "conflicting-aliases",
            "[package]\nname = \"broken\"\nversion = \"0.1.0\"\n[package.metadata.mires]\njs-dir = \"a\"\njs_dir = \"b\"\n",
        ),
    ];

    for (tag, bad_toml) in invalid_cases {
        let root = temp_dir(&format!("bad-toml-{tag}"));
        let orig_pkg = "{\"name\": \"app\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n";
        fs::write(root.join("Cargo.toml"), bad_toml).unwrap();
        fs::write(root.join("package.json"), orig_pkg).unwrap();

        let err = add_to_project(&AddCliOptions {
            path: root.clone(),
            vite: true,
            js_dir: Some(root.clone()),
            ..AddCliOptions::default()
        })
        .expect_err(&format!(
            "{tag}: malformed/conflicting Cargo.toml must fail closed"
        ))
        .to_string();
        assert!(
            err.contains("no files were modified"),
            "{tag}: unexpected error message: {err}"
        );
        assert_eq!(
            fs::read_to_string(root.join("Cargo.toml")).unwrap(),
            bad_toml,
            "{tag}: Cargo.toml must remain untouched"
        );
        assert_eq!(
            fs::read_to_string(root.join("package.json")).unwrap(),
            orig_pkg,
            "{tag}: package.json must remain untouched"
        );
        assert!(
            !root.join("vite.config.ts").exists(),
            "{tag}: vite.config.ts must not be created"
        );
        assert!(
            !root.join(".gitignore").exists(),
            "{tag}: .gitignore must not be created"
        );

        fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn two_js_apps_sharing_one_crate_emit_js_dir_dot_in_typecheck_scripts() {
    let repo = temp_dir("two-apps-shared-crate");
    let crate_dir = repo.join("price rules");
    let app_a = repo.join("app a");
    let app_b = repo.join("app b");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::create_dir_all(&app_a).unwrap();
    fs::create_dir_all(&app_b).unwrap();

    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"price-rules\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        app_a.join("package.json"),
        "{\n  \"name\": \"app-a\",\n  \"scripts\": {\n    \"build\": \"tsc --noEmit && node build.mjs\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        app_b.join("package.json"),
        "{\n  \"name\": \"app-b\",\n  \"scripts\": {\n    \"typecheck\": \"tsc -b\"\n  }\n}\n",
    )
    .unwrap();

    // Wire first app, then second app, against the same Rust crate.
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("price rules"),
            esbuild: true,
            js_dir: Some(PathBuf::from("app a")),
            ..AddCliOptions::default()
        },
        &repo,
    )
    .unwrap();
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("price rules"),
            esbuild: true,
            js_dir: Some(PathBuf::from("app b")),
            ..AddCliOptions::default()
        },
        &repo,
    )
    .unwrap();

    let pkg_a: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(app_a.join("package.json")).unwrap()).unwrap();
    let pkg_b: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(app_b.join("package.json")).unwrap()).unwrap();
    assert_eq!(
        pkg_a["scripts"]["build"],
        "cargo mires types --manifest-path \"../price rules/Cargo.toml\" --js-dir . && tsc --noEmit && node build.mjs"
    );
    assert_eq!(
        pkg_b["scripts"]["typecheck"],
        "cargo mires types --manifest-path \"../price rules/Cargo.toml\" --js-dir . && tsc -b"
    );

    // `[package.metadata.mires].js-dir` stays persisted in `Cargo.toml` for ad hoc runs.
    let cargo = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("js-dir = \"../app b\"\n"), "{cargo}");

    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn discovers_unambiguous_monorepo_sibling_js_app_and_rejects_ambiguity_atomically() {
    // 1. Monorepo with `apps/web` beside `crates/ui`: `cargo mires add crates/ui --vite` without
    //    `--js-dir` wires `apps/web` and does NOT drop a stray `vite.config.ts` in `crates/ui`.
    let repo = temp_dir("monorepo-apps-web-beside-crates-ui");
    let crate_dir = repo.join("crates").join("ui");
    let web_dir = repo.join("apps").join("web");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::create_dir_all(&web_dir).unwrap();

    fs::write(
        repo.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\n",
    )
    .unwrap();
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"ui\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_dir.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        web_dir.join("package.json"),
        "{\n  \"name\": \"web\",\n  \"scripts\": {\n    \"build\": \"tsc -b && vite build\"\n  },\n  \"devDependencies\": {\n    \"vite\": \"^6.0.0\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        web_dir.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({ plugins: [] });\n",
    )
    .unwrap();

    let opts = AddCliOptions {
        path: PathBuf::from("crates").join("ui"),
        vite: true,
        ..AddCliOptions::default()
    };
    let report = add_to_project_with_cwd(&opts, &repo).unwrap();

    assert!(
        !crate_dir.join("vite.config.ts").exists(),
        "must not create a stray vite.config.ts in crates/ui"
    );
    let web_vite = fs::read_to_string(web_dir.join("vite.config.ts")).unwrap();
    assert!(
        web_vite.contains("crateDir: \"../../crates/ui\""),
        "{web_vite}"
    );
    let web_pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(web_dir.join("package.json")).unwrap()).unwrap();
    assert_eq!(
        web_pkg["scripts"]["build"],
        "cargo mires types --manifest-path \"../../crates/ui/Cargo.toml\" --js-dir . && tsc -b && vite build"
    );
    let cargo = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("js-dir = \"../../apps/web\"\n"), "{cargo}");
    assert_eq!(report.js_root, Some(PathBuf::from("apps").join("web")));

    // Idempotent on second run.
    let rerun = add_to_project_with_cwd(&opts, &repo).unwrap();
    assert!(rerun
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    // 2. Adding a second sibling JS app (`apps/admin`) makes discovery ambiguous: fails atomically
    //    with a clear `--js-dir` prompt and touches zero files.
    let admin_dir = repo.join("apps").join("admin");
    fs::create_dir_all(&admin_dir).unwrap();
    let orig_admin_pkg = "{\"name\": \"admin\"}\n";
    fs::write(admin_dir.join("package.json"), orig_admin_pkg).unwrap();

    let err = add_to_project_with_cwd(&opts, &repo)
        .expect_err("multiple sibling JS apps must require --js-dir")
        .to_string();
    assert!(err.contains("--js-dir"), "{err}");
    assert!(err.contains("no files were modified"), "{err}");
    assert_eq!(
        fs::read_to_string(admin_dir.join("package.json")).unwrap(),
        orig_admin_pkg
    );
    assert!(!admin_dir.join("vite.config.ts").exists());

    // 3. Explicit `--js-dir apps/admin` resolves ambiguity cleanly.
    add_to_project_with_cwd(
        &AddCliOptions {
            js_dir: Some(PathBuf::from("apps").join("admin")),
            ..opts
        },
        &repo,
    )
    .unwrap();
    assert!(admin_dir.join("vite.config.ts").is_file());
    let updated_cargo = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    assert!(
        updated_cargo.contains("js-dir = \"../../apps/admin\"\n"),
        "{updated_cargo}"
    );

    fs::remove_dir_all(&repo).unwrap();

    // 4. Cargo `[workspace]` without `.git` still discovers `apps/web` beside `crates/ui`.
    let ws_only = temp_dir("monorepo-ws-only-no-git");
    let ws_crate = ws_only.join("crates").join("ui");
    let ws_web = ws_only.join("apps").join("web");
    fs::create_dir_all(ws_crate.join("src")).unwrap();
    fs::create_dir_all(&ws_web).unwrap();
    fs::write(
        ws_only.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\n",
    )
    .unwrap();
    fs::write(
        ws_crate.join("Cargo.toml"),
        "[package]\nname = \"ui\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws_crate.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        ws_web.join("package.json"),
        "{\"name\": \"web\", \"devDependencies\": {\"vite\": \"^6.0.0\"}}\n",
    )
    .unwrap();
    add_to_project_with_cwd(
        &AddCliOptions {
            path: PathBuf::from("crates").join("ui"),
            vite: true,
            ..AddCliOptions::default()
        },
        &ws_only,
    )
    .unwrap();
    assert!(!ws_crate.join("vite.config.ts").exists());
    assert!(ws_web.join("vite.config.ts").is_file());
    fs::remove_dir_all(&ws_only).unwrap();
}

#[test]
fn add_init_rust_onboards_js_only_vite_react_app_atomically_and_idempotently() {
    use crate::cli::AddInitRustOptions;

    let app = temp_dir("init-rust-vite-app");
    fs::create_dir_all(app.join("src")).unwrap();
    let orig_pkg = concat!(
        "{\n",
        "  \"name\": \"@acme/shop.web\",\n",
        "  \"private\": true,\n",
        "  \"scripts\": {\n",
        "    \"dev\": \"vite\",\n",
        "    \"build\": \"tsc -b && vite build\"\n",
        "  },\n",
        "  \"dependencies\": {\n",
        "    \"react\": \"^19.0.0\",\n",
        "    \"react-dom\": \"^19.0.0\"\n",
        "  },\n",
        "  \"devDependencies\": {\n",
        "    \"@vitejs/plugin-react\": \"^6.0.0\",\n",
        "    \"vite\": \"^8.0.0\"\n",
        "  }\n",
        "}\n",
    );
    let orig_vite = concat!(
        "import { defineConfig } from \"vite\";\n",
        "import react from \"@vitejs/plugin-react\";\n",
        "\n",
        "export default defineConfig({\n",
        "  plugins: [react()],\n",
        "});\n",
    );
    fs::write(app.join("package.json"), orig_pkg).unwrap();
    fs::write(app.join("vite.config.ts"), orig_vite).unwrap();
    fs::write(
        app.join("src").join("App.tsx"),
        "export function App() { return null; }\n",
    )
    .unwrap();

    // 1. Without `--init-rust`, missing `Cargo.toml` fails closed with an `--init-rust` hint.
    let err = add_to_project_with_cwd(
        &AddCliOptions {
            react: true,
            vite: true,
            ..AddCliOptions::default()
        },
        &app,
    )
    .expect_err("missing Cargo.toml without --init-rust must fail closed")
    .to_string();
    assert!(
        err.contains("cargo mires add --init-rust --react --vite"),
        "unexpected error hint: {err}"
    );
    assert!(!app.join("rust").exists());
    assert_eq!(
        fs::read_to_string(app.join("package.json")).unwrap(),
        orig_pkg
    );
    assert_eq!(
        fs::read_to_string(app.join("vite.config.ts")).unwrap(),
        orig_vite
    );

    // 2. `--init-rust --dry-run` plans all Rust + JS edits without touching the filesystem.
    let opts = AddCliOptions {
        init_rust: Some(AddInitRustOptions::default()),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    };
    let dry = add_to_project_with_cwd(
        &AddCliOptions {
            dry_run: true,
            ..opts.clone()
        },
        &app,
    )
    .unwrap();
    assert_eq!(dry.root, PathBuf::from("rust"));
    assert_eq!(dry.package_name.as_deref(), Some("shop-web"));
    assert!(dry.has_existing_exports);
    assert!(dry
        .actions
        .iter()
        .any(|a| a.path == PathBuf::from("rust").join("Cargo.toml")
            && a.status == ActionStatus::Created));
    assert!(dry.actions.iter().any(
        |a| a.path == PathBuf::from("rust").join("src").join("lib.rs")
            && a.status == ActionStatus::Created
    ));
    assert!(!app.join("rust").exists());
    assert_eq!(
        fs::read_to_string(app.join("package.json")).unwrap(),
        orig_pkg
    );
    assert_eq!(
        fs::read_to_string(app.join("vite.config.ts")).unwrap(),
        orig_vite
    );
    assert!(!app.join(".gitignore").exists());

    // 3. Apply `--init-rust --react --vite` creates `./rust`, sets `js-dir = ".."`, patches Vite cleanly.
    let applied = add_to_project_with_cwd(&opts, &app).unwrap();
    assert_eq!(applied.root, PathBuf::from("rust"));
    assert_eq!(applied.js_root, Some(PathBuf::from(".")));
    assert_eq!(applied.package_name.as_deref(), Some("shop-web"));
    assert!(applied.has_existing_exports);

    let cargo = fs::read_to_string(app.join("rust").join("Cargo.toml")).unwrap();
    assert!(cargo.contains("name = \"shop-web\""), "{cargo}");
    assert!(
        cargo.contains("crate-type = [\"cdylib\", \"rlib\"]"),
        "{cargo}"
    );
    assert!(cargo.contains("mires = \"0.2\""), "{cargo}");
    assert!(cargo.contains("mires-react = \"0.2\""), "{cargo}");
    assert!(cargo.contains("mires-web = \"0.2\""), "{cargo}");
    assert!(cargo.contains("js-dir = \"..\""), "{cargo}");

    let lib_rs = fs::read_to_string(app.join("rust").join("src").join("lib.rs")).unwrap();
    assert!(lib_rs.contains("use mires_react::prelude::*;"), "{lib_rs}");
    assert!(
        !lib_rs.contains("use mires::prelude::*;"),
        "starter React component must not emit unused `mires::prelude::*` import:\n{lib_rs}"
    );
    assert!(lib_rs.contains("#[component(export)]"), "{lib_rs}");
    assert!(lib_rs.contains("pub fn Counter("), "{lib_rs}");
    assert!(lib_rs.contains("on_change: Callback<i32>"), "{lib_rs}");
    assert!(
        !app.join("src").join("lib.rs").exists(),
        "JS app src/ must stay clean when defaulting to ./rust"
    );

    let pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(app.join("package.json")).unwrap()).unwrap();
    assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.2");
    assert_eq!(
        pkg["scripts"]["build"],
        "cargo mires types --manifest-path \"./rust/Cargo.toml\" --js-dir . && tsc -b && vite build"
    );

    let vite_cfg = fs::read_to_string(app.join("vite.config.ts")).unwrap();
    assert!(
        vite_cfg.contains(concat!(
            "  plugins: [\n",
            "    miresVitePlugin({\n",
            "      crateDir: \"./rust\",\n",
            "      reactRefresh: \"auto\",\n",
            "    }),\n",
            "    react()\n",
            "  ],\n",
        )),
        "expected cleanly formatted plugins array:\n{vite_cfg}"
    );
    assert!(
        !vite_cfg.contains("}),react()"),
        "must never glue plugins without separator:\n{vite_cfg}"
    );

    assert_eq!(
        next_steps_lines(&applied, &opts),
        vec![
            "npm install".to_owned(),
            format!(
                "cargo mires types --manifest-path {}",
                PathBuf::from("rust").join("Cargo.toml").display()
            ),
            "npm run dev".to_owned(),
            "Import in JS/TS: import { Counter } from \"virtual:mires\";".to_owned(),
        ]
    );

    // 4. Re-running `--init-rust` is idempotent and preserves custom edits in `rust/src/lib.rs`.
    let custom_lib = "pub fn custom_user_code() -> i32 { 42 }\n";
    fs::write(app.join("rust").join("src").join("lib.rs"), custom_lib).unwrap();
    let rerun = add_to_project_with_cwd(&opts, &app).unwrap();
    assert!(
        rerun
            .actions
            .iter()
            .all(|a| a.status == ActionStatus::Unchanged),
        "expected idempotent rerun: {:?}",
        rerun.actions
    );
    assert_eq!(
        fs::read_to_string(app.join("rust").join("src").join("lib.rs")).unwrap(),
        custom_lib
    );

    // 5. Conflicting `--name` on already-initialized crate fails closed.
    let conflict = add_to_project_with_cwd(
        &AddCliOptions {
            init_rust: Some(AddInitRustOptions {
                name: Some("other-name".to_owned()),
                example: false,
            }),
            ..opts
        },
        &app,
    )
    .expect_err("conflicting --name must fail closed")
    .to_string();
    assert!(
        conflict.contains("conflicts with `--name other-name`"),
        "{conflict}"
    );

    fs::remove_dir_all(&app).unwrap();
}

#[test]
fn add_init_rust_explicit_dot_and_explicit_subdir_and_examples() {
    use crate::cli::AddInitRustOptions;

    // 1. Explicit `.` initializes colocated crate in the JS app root without overwriting `src/App.tsx`.
    let app = temp_dir("init-rust-dot");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::write(
        app.join("package.json"),
        "{\n  \"name\": \"colocated-app\",\n  \"devDependencies\": {\n    \"vite\": \"^8.0.0\"\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        app.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({\n  plugins: [],\n});\n",
    )
    .unwrap();
    let app_tsx = "export const App = () => <div />;\n";
    fs::write(app.join("src").join("App.tsx"), app_tsx).unwrap();

    let dot_opts = AddCliOptions {
        path: PathBuf::from("."),
        init_rust: Some(AddInitRustOptions::default()),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    };
    let report = add_to_project_with_cwd(&dot_opts, &app).unwrap();
    assert_eq!(report.root, PathBuf::from("."));
    assert_eq!(report.package_name.as_deref(), Some("colocated-app"));
    assert!(app.join("Cargo.toml").is_file());
    assert!(app.join("src").join("lib.rs").is_file());
    assert_eq!(
        fs::read_to_string(app.join("src").join("App.tsx")).unwrap(),
        app_tsx
    );
    assert!(!app.join("rust").exists());

    let cargo = fs::read_to_string(app.join("Cargo.toml")).unwrap();
    assert!(cargo.contains("name = \"colocated-app\""), "{cargo}");
    assert!(
        !cargo.contains("js-dir"),
        "colocated crate should omit js-dir:\n{cargo}"
    );
    let vite_cfg = fs::read_to_string(app.join("vite.config.ts")).unwrap();
    assert!(vite_cfg.contains("crateDir: \".\""), "{vite_cfg}");
    assert!(vite_cfg.contains("react(),"), "{vite_cfg}");
    assert!(
        vite_cfg.contains("\n  ],\n"),
        "empty plugins array should close cleanly on its own indented line:\n{vite_cfg}"
    );

    fs::remove_dir_all(&app).unwrap();

    // 2. Explicit subdirectory `crates/ui --init-rust --example --react --vite`.
    let mono = temp_dir("init-rust-subdir");
    fs::write(
        mono.join("package.json"),
        "{\"name\": \"host-app\", \"devDependencies\": {\"vite\": \"^8.0.0\"}}\n",
    )
    .unwrap();
    fs::write(
        mono.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nimport react from \"@vitejs/plugin-react\";\nexport default defineConfig({\n  plugins: [react()],\n});\n",
    )
    .unwrap();
    let subdir_opts = AddCliOptions {
        path: PathBuf::from("crates").join("ui"),
        init_rust: Some(AddInitRustOptions {
            name: None,
            example: true,
        }),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    };
    add_to_project_with_cwd(&subdir_opts, &mono).unwrap();

    let ui_cargo = fs::read_to_string(mono.join("crates").join("ui").join("Cargo.toml")).unwrap();
    assert!(ui_cargo.contains("name = \"ui\""), "{ui_cargo}");
    assert!(ui_cargo.contains("js-dir = \"../..\""), "{ui_cargo}");
    let ui_lib =
        fs::read_to_string(mono.join("crates").join("ui").join("src").join("lib.rs")).unwrap();
    assert!(ui_lib.contains("pub fn CounterCard("), "{ui_lib}");
    assert!(ui_lib.contains("children: ReactNode"), "{ui_lib}");
    assert!(ui_lib.contains("on_change: Callback<i32>"), "{ui_lib}");
    assert!(!ui_lib.contains("use mires::prelude::*;"), "{ui_lib}");
    let mono_vite = fs::read_to_string(mono.join("vite.config.ts")).unwrap();
    assert!(
        mono_vite.contains("crateDir: \"./crates/ui\""),
        "{mono_vite}"
    );

    fs::remove_dir_all(&mono).unwrap();

    // 3. Non-React `--init-rust` generates clean `greet` (and with `--example`, `mapNames`),
    //    while invalid `package.json` names fail closed without writing anything.
    let lib_dir = temp_dir("init-rust-non-react");
    fs::write(lib_dir.join("package.json"), "{\"name\": \"123-bad\"}\n").unwrap();
    let bad_err = add_to_project_with_cwd(
        &AddCliOptions {
            init_rust: Some(AddInitRustOptions::default()),
            ..AddCliOptions::default()
        },
        &lib_dir,
    )
    .expect_err("invalid npm name must fail closed")
    .to_string();
    assert!(bad_err.contains("123-bad"), "{bad_err}");
    assert!(!lib_dir.join("rust").exists());

    // Explicit `--name` overrides the invalid `package.json` name.
    add_to_project_with_cwd(
        &AddCliOptions {
            init_rust: Some(AddInitRustOptions {
                name: Some("good_lib".to_owned()),
                example: false,
            }),
            ..AddCliOptions::default()
        },
        &lib_dir,
    )
    .unwrap();
    let lib_cargo = fs::read_to_string(lib_dir.join("rust").join("Cargo.toml")).unwrap();
    assert!(lib_cargo.contains("name = \"good_lib\""), "{lib_cargo}");
    assert!(lib_cargo.contains("js-dir = \"..\""), "{lib_cargo}");
    let lib_src = fs::read_to_string(lib_dir.join("rust").join("src").join("lib.rs")).unwrap();
    assert!(lib_src.contains("use mires::prelude::*;"), "{lib_src}");
    assert!(lib_src.contains("pub fn greet("), "{lib_src}");

    // Atomic failure: unpatchable Vite config leaves newly-planned crate completely uncreated.
    let atomic_dir = temp_dir("init-rust-atomic-fail");
    fs::write(
        atomic_dir.join("package.json"),
        "{\"name\": \"atomic-app\", \"devDependencies\": {\"vite\": \"^8.0.0\"}}\n",
    )
    .unwrap();
    let unpatchable = "export default { plugins: makePlugins() };\n";
    fs::write(atomic_dir.join("vite.config.ts"), unpatchable).unwrap();
    let atomic_err = add_to_project_with_cwd(
        &AddCliOptions {
            init_rust: Some(AddInitRustOptions::default()),
            react: true,
            vite: true,
            ..AddCliOptions::default()
        },
        &atomic_dir,
    )
    .expect_err("unpatchable Vite config must fail atomically")
    .to_string();
    assert!(
        atomic_err.contains("no files were modified"),
        "{atomic_err}"
    );
    assert!(
        !atomic_dir.join("rust").exists(),
        "failed --init-rust must not leave partial ./rust directory"
    );

    fs::remove_dir_all(&lib_dir).unwrap();
    fs::remove_dir_all(&atomic_dir).unwrap();
}

#[test]
fn vite_config_plugins_formatting_handles_inline_empty_multiline_and_4space_indent() {
    // 1. Inline `plugins: [react()]` -> clean multiline separation with matching 2-space closing indent.
    let inline = concat!(
        "import { defineConfig } from \"vite\";\n",
        "import react from \"@vitejs/plugin-react\";\n",
        "\n",
        "export default defineConfig({\n",
        "  plugins: [react()],\n",
        "});\n",
    );
    let patched_inline = patch_vite_config(
        inline,
        "miresVitePlugin({\n      crateDir: \".\",\n      reactRefresh: \"auto\",\n    })",
    )
    .unwrap();
    assert_eq!(
        patched_inline,
        concat!(
            "import { miresVitePlugin } from \"unplugin-mires/vite\";\n",
            "import { defineConfig } from \"vite\";\n",
            "import react from \"@vitejs/plugin-react\";\n",
            "\n",
            "export default defineConfig({\n",
            "  plugins: [\n",
            "    miresVitePlugin({\n",
            "      crateDir: \".\",\n",
            "      reactRefresh: \"auto\",\n",
            "    }),\n",
            "    react()\n",
            "  ],\n",
            "});\n",
        )
    );

    // 2. Empty `plugins: []` -> clean multiline block.
    let empty = "export default defineConfig({\n  plugins: [],\n});\n";
    let patched_empty =
        patch_vite_config(empty, "miresVitePlugin({\n      crateDir: \".\",\n    })").unwrap();
    assert_eq!(
        patched_empty,
        concat!(
            "import { miresVitePlugin } from \"unplugin-mires/vite\";\n",
            "export default defineConfig({\n",
            "  plugins: [\n",
            "    miresVitePlugin({\n",
            "      crateDir: \".\",\n",
            "    }),\n",
            "  ],\n",
            "});\n",
        )
    );

    // 3. Already-multiline `plugins: [\n    react(),\n  ]` preserves existing lines verbatim.
    let multiline = "export default defineConfig({\n  plugins: [\n    react(),\n  ],\n});\n";
    let patched_multi = patch_vite_config(
        multiline,
        "miresVitePlugin({\n      crateDir: \".\",\n    })",
    )
    .unwrap();
    assert_eq!(
        patched_multi,
        concat!(
            "import { miresVitePlugin } from \"unplugin-mires/vite\";\n",
            "export default defineConfig({\n",
            "  plugins: [\n",
            "    miresVitePlugin({\n",
            "      crateDir: \".\",\n",
            "    }),\n",
            "    react(),\n",
            "  ],\n",
            "});\n",
        )
    );

    // 4. 4-space indented config aligns inserted multi-line plugin call cleanly.
    let four_space = "export default defineConfig({\n    plugins: [react()],\n});\n";
    let patched_4sp = patch_vite_config(
        four_space,
        "miresVitePlugin({\n      crateDir: \".\",\n    })",
    )
    .unwrap();
    assert_eq!(
        patched_4sp,
        concat!(
            "import { miresVitePlugin } from \"unplugin-mires/vite\";\n",
            "export default defineConfig({\n",
            "    plugins: [\n",
            "      miresVitePlugin({\n",
            "        crateDir: \".\",\n",
            "      }),\n",
            "      react()\n",
            "    ],\n",
            "});\n",
        )
    );
}

#[test]
fn workspace_member_glob_matching_and_exclude_precedence() {
    use super::cargo_toml::{workspace_relation_for_rel_path, WorkspaceRelation};

    let ws = concat!(
        "[workspace]\n",
        "resolver = \"2\"\n",
        "members = [\"crates/*\", \"packages/**\", \"apps/app-?\", \"tools/[ab]*\"]\n",
        "exclude = [\"crates/excluded\", \"packages/legacy/*\"]\n",
    );

    assert_eq!(
        workspace_relation_for_rel_path(ws, "crates/ui"),
        WorkspaceRelation::Member
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "crates/ui/nested"),
        WorkspaceRelation::NotInMembers
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "apps/web/rust"),
        WorkspaceRelation::NotInMembers
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "packages/deep/sub/crate"),
        WorkspaceRelation::Member
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "apps/app-1"),
        WorkspaceRelation::Member
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "apps/app-10"),
        WorkspaceRelation::NotInMembers
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "tools/alpha"),
        WorkspaceRelation::Member
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "tools/gamma"),
        WorkspaceRelation::NotInMembers
    );
    // `exclude` takes precedence over `members` and applies to descendants.
    assert_eq!(
        workspace_relation_for_rel_path(ws, "crates/excluded"),
        WorkspaceRelation::Excluded
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "crates/excluded/sub"),
        WorkspaceRelation::Excluded
    );
    assert_eq!(
        workspace_relation_for_rel_path(ws, "packages/legacy/old/rust"),
        WorkspaceRelation::Excluded
    );
}

#[test]
fn add_init_rust_inside_unmatching_ancestor_workspace_emits_standalone_workspace_table() {
    use crate::cli::AddInitRustOptions;
    use std::process::Command;

    let repo = temp_dir("init-rust-unmatching-workspace");
    let crates_core = repo.join("crates").join("core");
    let web_dir = repo.join("apps").join("web");
    fs::create_dir_all(crates_core.join("src")).unwrap();
    fs::create_dir_all(&web_dir).unwrap();
    fs::write(
        repo.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\nexclude = [\"ignored/*\"]\n",
    )
    .unwrap();
    fs::write(
        crates_core.join("Cargo.toml"),
        "[package]\nname = \"core-lib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crates_core.join("src").join("lib.rs"), "").unwrap();
    fs::write(
        web_dir.join("package.json"),
        "{\n  \"name\": \"web\",\n  \"devDependencies\": { \"vite\": \"^8.0.0\" }\n}\n",
    )
    .unwrap();
    fs::write(
        web_dir.join("vite.config.ts"),
        "import { defineConfig } from \"vite\";\nexport default defineConfig({ plugins: [] });\n",
    )
    .unwrap();

    // 1. Running `cargo mires add --init-rust --vite` inside `monorepo/apps/web/` (NOT matched by
    //    `members = ["crates/*"]`) creates `apps/web/rust/Cargo.toml` WITH `[workspace]` so Cargo
    //    accepts it as a valid standalone root and Next steps uses `--manifest-path`.
    let web_opts = AddCliOptions {
        vite: true,
        init_rust: Some(AddInitRustOptions {
            name: None,
            example: false,
        }),
        ..AddCliOptions::default()
    };
    let report = add_to_project_with_cwd(&web_opts, &web_dir).unwrap();
    let rust_manifest = web_dir.join("rust").join("Cargo.toml");
    let cargo_text = fs::read_to_string(&rust_manifest).unwrap();
    assert!(
        cargo_text.contains("[workspace]\n"),
        "generated Cargo.toml outside ancestor workspace members must declare [workspace]:\n{cargo_text}"
    );
    assert_eq!(report.workspace_membership, WorkspaceMembership::Standalone);

    let steps = next_steps_lines(&report, &web_opts);
    let expected_manifest = PathBuf::from("rust")
        .join("Cargo.toml")
        .display()
        .to_string();
    assert!(
        steps.iter().any(|line| {
            line == &format!("cargo mires types --manifest-path {expected_manifest}")
        }),
        "Next steps must use --manifest-path, got: {steps:?}"
    );
    assert!(
        steps.iter().all(|line| !line.contains(" -p ")),
        "Next steps must NOT emit bogus `-p` flag, got: {steps:?}"
    );

    let meta_out = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(&rust_manifest)
        .output()
        .expect("spawn cargo metadata");
    assert!(
        meta_out.status.success(),
        "cargo metadata must succeed for generated standalone crate:\nstderr: {}",
        String::from_utf8_lossy(&meta_out.stderr)
    );

    // Re-running is idempotent and preserves Standalone membership.
    let rerun = add_to_project_with_cwd(&web_opts, &web_dir).unwrap();
    assert_eq!(rerun.workspace_membership, WorkspaceMembership::Standalone);
    assert!(rerun
        .actions
        .iter()
        .all(|a| a.status == ActionStatus::Unchanged));

    // 2. Excluded path (`ignored/demo`) also emits `[workspace]` and validates with Cargo.
    let excluded_opts = AddCliOptions {
        path: PathBuf::from("ignored").join("demo"),
        init_rust: Some(AddInitRustOptions {
            name: None,
            example: false,
        }),
        ..AddCliOptions::default()
    };
    let excluded_report = add_to_project_with_cwd(&excluded_opts, &repo).unwrap();
    let excluded_manifest = repo.join("ignored").join("demo").join("Cargo.toml");
    assert!(fs::read_to_string(&excluded_manifest)
        .unwrap()
        .contains("[workspace]\n"));
    assert_eq!(
        excluded_report.workspace_membership,
        WorkspaceMembership::Standalone
    );
    let excluded_meta = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(&excluded_manifest)
        .output()
        .expect("spawn cargo metadata");
    assert!(
        excluded_meta.status.success(),
        "cargo metadata failed for excluded crate:\n{}",
        String::from_utf8_lossy(&excluded_meta.stderr)
    );

    // 3. Path matching `members = ["crates/*"]` (`crates/web-ui`) joins the workspace cleanly
    //    WITHOUT emitting `[workspace]`, and Next steps uses `-p web-ui`.
    let member_opts = AddCliOptions {
        path: PathBuf::from("crates").join("web-ui"),
        init_rust: Some(AddInitRustOptions {
            name: None,
            example: false,
        }),
        ..AddCliOptions::default()
    };
    let member_report = add_to_project_with_cwd(&member_opts, &repo).unwrap();
    let member_manifest = repo.join("crates").join("web-ui").join("Cargo.toml");
    let member_cargo = fs::read_to_string(&member_manifest).unwrap();
    assert!(
        !member_cargo.contains("[workspace]"),
        "crate matching ancestor workspace members should join workspace:\n{member_cargo}"
    );
    assert_eq!(
        member_report.workspace_membership,
        WorkspaceMembership::SameWorkspace
    );
    assert!(
        next_steps_lines(&member_report, &member_opts)
            .iter()
            .any(|line| line.contains(" -p web-ui")),
        "workspace member Next steps should use -p web-ui"
    );
    let member_meta = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(&member_manifest)
        .output()
        .expect("spawn cargo metadata");
    assert!(
        member_meta.status.success(),
        "cargo metadata failed for new workspace member:\n{}",
        String::from_utf8_lossy(&member_meta.stderr)
    );

    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn init_rust_next_steps_includes_matching_import_snippet_and_skips_when_lib_existed() {
    let dir = temp_dir("init-rust-import-hint");
    fs::create_dir_all(dir.join(".git")).unwrap();

    // 1. `--init-rust --react --example --vite` -> `CounterCard` from `"virtual:mires"`.
    let vite_app = dir.join("vite-app");
    fs::create_dir_all(&vite_app).unwrap();
    fs::write(
        vite_app.join("package.json"),
        r#"{"name": "vite-app", "type": "module", "dependencies": {"react": "^19.0.0"}}"#,
    )
    .unwrap();
    let vite_opts = AddCliOptions {
        init_rust: Some(crate::cli::AddInitRustOptions {
            name: None,
            example: true,
        }),
        react: true,
        vite: true,
        ..AddCliOptions::default()
    };
    let vite_report = add_to_project_with_cwd(&vite_opts, &vite_app).unwrap();
    let vite_steps = next_steps_lines(&vite_report, &vite_opts);
    assert!(
        vite_steps
            .iter()
            .any(|l| l.contains(r#"import { CounterCard } from "virtual:mires";"#)),
        "expected CounterCard virtual:mires import hint, got: {vite_steps:?}"
    );

    // Re-running when `src/lib.rs` already exists must NOT emit the starter import hint.
    let rerun_report = add_to_project_with_cwd(&vite_opts, &vite_app).unwrap();
    let rerun_steps = next_steps_lines(&rerun_report, &vite_opts);
    assert!(
        rerun_steps.iter().all(|l| !l.contains("import {")),
        "existing src/lib.rs must not emit starter import hint: {rerun_steps:?}"
    );

    // 2. `--init-rust` without bundler -> `greet` from `./target/mires/<crate>.mjs`.
    let plain_app = dir.join("my-calc");
    fs::create_dir_all(&plain_app).unwrap();
    let plain_opts = AddCliOptions {
        init_rust: Some(crate::cli::AddInitRustOptions {
            name: None,
            example: false,
        }),
        ..AddCliOptions::default()
    };
    let plain_report = add_to_project_with_cwd(&plain_opts, &plain_app).unwrap();
    let plain_steps = next_steps_lines(&plain_report, &plain_opts);
    assert!(
        plain_steps
            .iter()
            .any(|l| l.contains(r#"import { greet } from "./target/mires/my_calc.mjs";"#)),
        "expected greet target/mires import hint, got: {plain_steps:?}"
    );

    fs::remove_dir_all(&dir).unwrap();
}
