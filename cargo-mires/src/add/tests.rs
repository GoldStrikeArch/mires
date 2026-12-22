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
    assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.1");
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
    assert!(patched.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()],"));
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
        r#"cargo mires types --manifest-path "./crates/ui/Cargo.toml" && tsc -b && vite build"#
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
    let (patched, notes) = patch_cargo_toml(existing, &deps, true, true);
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
    assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.1");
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
        patched.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]"),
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
            "defineConfig({ plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()] })"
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
        patched_arrow.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]"),
        "top-level plugins in arrow config should be patched:\n{patched_arrow}"
    );

    let arrow_block = "export default defineConfig(({ mode }) => {\n  const helper = { plugins: [] };\n  return { build: { rollupOptions: { plugins: [] } }, plugins: [react()] };\n});\n";
    let patched_block = patch_vite_config(arrow_block, "miresVitePlugin({ crateDir: \".\" })")
        .expect("arrow block return Vite config should match");
    assert!(patched_block.contains("const helper = { plugins: [] };"));
    assert!(patched_block.contains("rollupOptions: { plugins: [] }"));
    assert!(patched_block.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]"));

    // 5. Unambiguous `const config = ...; export default config;` resolves; reassigned fails closed.
    let via_ident = "const other = { plugins: [] };\nconst config: UserConfig = { plugins: [react()] };\nexport default config;\n";
    let patched_ident = patch_vite_config(via_ident, "miresVitePlugin({ crateDir: \".\" })")
        .expect("unambiguous exported binding should match");
    assert!(patched_ident.contains("const other = { plugins: [] };"));
    assert!(patched_ident.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]"));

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
    assert!(esb_patched.contains("plugins: [\n    miresEsbuildPlugin({ crateDir: \".\" }),]"));
}
