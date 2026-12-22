//! `package.json` and bundler (`vite`, `next`, `esbuild`) config update planners.

use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::AddCliOptions;
use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

use super::js_patch::{
    js_contains_code_token, patch_nextjs_config, patch_plugins_array_config, PluginsConfigKind,
};
use super::{ActionStatus, AddAction, JsProjectLocation, PlannedWrite};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum ViteReact {
    None,
    Plugin,
    Swc,
    Router,
}

fn has_dep_anywhere(map: &serde_json::Map<String, serde_json::Value>, name: &str) -> bool {
    ["dependencies", "devDependencies", "peerDependencies"]
        .into_iter()
        .any(|sec| map.get(sec).and_then(|d| d.get(name)).is_some())
}

fn detect_vite_react_plugin(
    obj: &serde_json::Map<String, serde_json::Value>,
    js_root: &Path,
    opts: &AddCliOptions,
) -> Result<ViteReact> {
    let mut vite_react = if opts.react && opts.vite {
        ViteReact::Plugin
    } else {
        ViteReact::None
    };

    if opts.vite && find_existing_vite_config(js_root).is_none() {
        if let Some(framework) = ["astro", "waku", "next"]
            .into_iter()
            .find(|name| has_dep_anywhere(obj, name))
        {
            let hint = if framework == "next" {
                "use `--nextjs`"
            } else {
                "register `miresVitePlugin` in the framework config or import prebuilt ESM"
            };
            return Err(MiresError::Config(format!(
                "`{framework}` manages its own Vite or bundler configuration. {hint} (no files were modified)"
            )));
        }
    }

    if vite_react == ViteReact::Plugin {
        if has_dep_anywhere(obj, "@react-router/dev")
            && find_existing_vite_config(js_root).is_some_and(|cfg| {
                fs::read_to_string(cfg).is_ok_and(|raw| raw.contains("@react-router/dev/vite"))
            })
        {
            vite_react = ViteReact::Router;
        } else if has_dep_anywhere(obj, "@vitejs/plugin-react-swc")
            && !has_dep_anywhere(obj, "@vitejs/plugin-react")
        {
            vite_react = ViteReact::Swc;
        }
    }

    Ok(vite_react)
}

fn ensure_react_dependencies(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    pkg_json_path: &Path,
    notes: &mut Vec<String>,
) {
    // Warn cleanly if an existing React < 19 range is present.
    if let Some(existing_ver) = ["dependencies", "peerDependencies", "devDependencies"]
        .into_iter()
        .find_map(|sec| {
            obj.get(sec)
                .and_then(|d| d.get("react"))
                .and_then(serde_json::Value::as_str)
        })
    {
        if parse_semver_major(existing_ver).is_some_and(|major| major < 19) {
            eprintln!(
                "warning: `{}` specifies `react` `{existing_ver}`, but `mires-react` requires React 19+ (`^19.0.0`)",
                pkg_json_path.display()
            );
        }
    }
    let has_react = has_dep_anywhere(obj, "react");
    let has_react_dom = has_dep_anywhere(obj, "react-dom");
    if has_react && has_react_dom {
        return;
    }
    let deps_val = obj
        .entry("dependencies".to_owned())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if let Some(deps_obj) = deps_val.as_object_mut() {
        if !has_react {
            deps_obj.insert(
                "react".to_owned(),
                serde_json::Value::String("^19.0.0".to_owned()),
            );
            notes.push("added `react@^19.0.0`".to_owned());
        }
        if !has_react_dom {
            deps_obj.insert(
                "react-dom".to_owned(),
                serde_json::Value::String("^19.0.0".to_owned()),
            );
            notes.push("added `react-dom@^19.0.0`".to_owned());
        }
    }
}

fn ensure_dev_dependencies(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    deps: &DependencySpecs,
    opts: &AddCliOptions,
    vite_react: ViteReact,
    notes: &mut Vec<String>,
) {
    let vite_major = ["devDependencies", "dependencies", "peerDependencies"]
        .into_iter()
        .find_map(|section| {
            obj.get(section)?
                .get("vite")?
                .as_str()
                .and_then(|v| match v.trim() {
                    "*" | "latest" => Some(8),
                    _ => parse_semver_major(v),
                })
        });
    let has_unplugin = has_dep_anywhere(obj, "unplugin-mires");
    let has_esbuild = has_dep_anywhere(obj, "esbuild");
    let has_vite_react = has_dep_anywhere(obj, "@vitejs/plugin-react")
        || has_dep_anywhere(obj, "@vitejs/plugin-react-swc");

    let need_dev_section = !has_unplugin
        || (vite_react == ViteReact::Plugin && !has_vite_react)
        || (opts.esbuild && !has_esbuild);
    if !need_dev_section {
        return;
    }
    let dev_deps = obj
        .entry("devDependencies".to_owned())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if let Some(dev_obj) = dev_deps.as_object_mut() {
        if !has_unplugin {
            dev_obj.insert(
                "unplugin-mires".to_owned(),
                serde_json::Value::String(deps.unplugin_mires.clone()),
            );
            notes.push("added `unplugin-mires`".to_owned());
        }
        if vite_react == ViteReact::Plugin && !has_vite_react {
            dev_obj.insert(
                "@vitejs/plugin-react".to_owned(),
                serde_json::Value::String(
                    match vite_major {
                        Some(8..) => "^6.0.0",
                        Some(7) => "^5.0.0",
                        _ => "^4.3.0",
                    }
                    .to_owned(),
                ),
            );
            notes.push("added `@vitejs/plugin-react`".to_owned());
        }
        if opts.esbuild && !has_esbuild {
            dev_obj.insert(
                "esbuild".to_owned(),
                serde_json::Value::String("^0.25.0".to_owned()),
            );
            notes.push("added `esbuild`".to_owned());
        }
    }
}

fn wire_typecheck_scripts(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    crate_dir_posix: &str,
    notes: &mut Vec<String>,
) -> Result<()> {
    let Some(scripts) = obj
        .get_mut("scripts")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return Ok(());
    };
    for key in ["build", "typecheck", "type-check", "check"] {
        if scripts
            .get(&format!("pre{key}"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|pre| pre.contains("cargo mires types"))
        {
            continue;
        }
        let Some(serde_json::Value::String(command)) = scripts.get_mut(key) else {
            continue;
        };
        if command.contains("cargo mires types") || !script_runs_typecheck_cli(command) {
            continue;
        }
        let manifest = if crate_dir_posix == "." {
            String::new()
        } else if crate_dir_posix
            .chars()
            .all(|c| c.is_alphanumeric() || "./_- ".contains(c))
        {
            format!(" --manifest-path \"{crate_dir_posix}/Cargo.toml\"")
        } else {
            return Err(MiresError::Config(format!(
                "cannot safely quote `{crate_dir_posix}` in {key} script, add `cargo mires types` manually before tsc"
            )));
        };
        command.insert_str(0, &format!("cargo mires types{manifest} && "));
        notes.push(format!("generate Mires declarations before `{key}`"));
    }
    Ok(())
}

pub(super) fn plan_package_json_update(
    location: &JsProjectLocation,
    deps: &DependencySpecs,
    opts: &AddCliOptions,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<ViteReact> {
    let js_root = &location.js_root;
    let default_vite_react = if opts.react && opts.vite {
        ViteReact::Plugin
    } else {
        ViteReact::None
    };
    let pkg_json_path = js_root.join("package.json");
    if !pkg_json_path.is_file() {
        return Ok(default_vite_react);
    }
    let raw = fs::read_to_string(&pkg_json_path)
        .map_err(|err| io_err(format!("failed to read `{}`", pkg_json_path.display()), err))?;
    let mut parsed: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        MiresError::Config(format!(
            "failed to parse `{}`: {err}",
            pkg_json_path.display()
        ))
    })?;
    let mut notes = Vec::new();
    let obj = parsed.as_object_mut().ok_or_else(|| {
        MiresError::Config(format!(
            "`{}` must contain a JSON object",
            pkg_json_path.display()
        ))
    })?;

    let vite_react = detect_vite_react_plugin(obj, js_root, opts)?;
    if opts.react {
        ensure_react_dependencies(obj, &pkg_json_path, &mut notes);
    }
    ensure_dev_dependencies(obj, deps, opts, vite_react, &mut notes);
    wire_typecheck_scripts(obj, &location.crate_dir_posix, &mut notes)?;

    if !notes.is_empty() {
        let mut rendered = serde_json::to_string_pretty(&parsed).map_err(|err| {
            MiresError::Config(format!("failed to serialize `package.json`: {err}"))
        })?;
        rendered.push('\n');
        planned_writes.push(PlannedWrite {
            path: pkg_json_path.clone(),
            content: rendered,
        });
        actions.push(AddAction {
            path: pkg_json_path,
            status: ActionStatus::Modified,
            summary: notes.join(", "),
        });
    } else {
        actions.push(AddAction {
            path: pkg_json_path,
            status: ActionStatus::Unchanged,
            summary: "already has Mires JS dependencies".to_owned(),
        });
    }
    Ok(vite_react)
}

pub(super) fn script_runs_typecheck_cli(command: &str) -> bool {
    command.split("&&").any(|step| {
        let mut tokens = step.split_whitespace();
        let Some(first) = tokens.next() else {
            return false;
        };
        if matches!(first, "tsc" | "tsgo") {
            return true;
        }
        if matches!(first, "npx" | "pnpm" | "yarn" | "bunx") {
            for tok in tokens {
                if tok == "exec" || tok == "--" || tok.starts_with('-') {
                    continue;
                }
                return matches!(tok, "tsc" | "tsgo");
            }
        } else if first == "npm" && tokens.next() == Some("exec") {
            for tok in tokens {
                if tok == "--" || tok.starts_with('-') {
                    continue;
                }
                return matches!(tok, "tsc" | "tsgo");
            }
        }
        false
    })
}

fn parse_semver_major(spec: &str) -> Option<u32> {
    let digits: String = spec
        .trim()
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse::<u32>().ok()
}

pub(super) fn find_existing_vite_config(dir: &Path) -> Option<PathBuf> {
    [
        "vite.config.ts",
        "vite.config.mts",
        "vite.config.js",
        "vite.config.mjs",
        "vite.config.cjs",
        "vite.config.cts",
    ]
    .iter()
    .map(|name| dir.join(name))
    .find(|p| p.is_file())
}

pub(super) fn find_existing_next_config(dir: &Path) -> Option<PathBuf> {
    [
        "next.config.ts",
        "next.config.mts",
        "next.config.mjs",
        "next.config.js",
        "next.config.cjs",
    ]
    .iter()
    .map(|name| dir.join(name))
    .find(|p| p.is_file())
}

pub(super) fn find_existing_esbuild_config(dir: &Path) -> Option<PathBuf> {
    [
        "esbuild.config.ts",
        "esbuild.config.mts",
        "esbuild.config.mjs",
        "esbuild.config.js",
        "esbuild.config.cjs",
        "build.mjs",
        "build.ts",
        "build.js",
        "build.cjs",
    ]
    .iter()
    .map(|name| dir.join(name))
    .find(|p| p.is_file())
}

fn is_commonjs_js_config(path: &Path, raw: &str) -> bool {
    if matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("cjs" | "cts")
    ) {
        return true;
    }
    let has_cjs =
        js_contains_code_token(raw, "module.exports") || js_contains_code_token(raw, "require(");
    let has_esm =
        js_contains_code_token(raw, "export default") || js_contains_code_token(raw, "import ");
    has_cjs && !has_esm
}

fn json_str(value: &str) -> String {
    serde_json::to_string(value).expect("invariant: serializing Rust &str to JSON cannot fail")
}

pub(super) fn plan_vite_config_update(
    js_root: &Path,
    crate_dir_posix: &str,
    deps: &DependencySpecs,
    react: ViteReact,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let existing_vite_cfg = find_existing_vite_config(js_root);
    let crate_dir_json = json_str(crate_dir_posix);
    let mut extra_opts = deps.js_plugin_extra_options("      ");
    if react == ViteReact::Router {
        extra_opts.push_str("\n      refreshRuntimeId: \"virtual:react-router/hmr-runtime\",");
    }
    let react_import = match react {
        ViteReact::Plugin => Some("import react from \"@vitejs/plugin-react\";"),
        ViteReact::Swc => Some("import react from \"@vitejs/plugin-react-swc\";"),
        ViteReact::None | ViteReact::Router => None,
    };
    let plugin_call = if react != ViteReact::None {
        format!("miresVitePlugin({{\n      crateDir: {crate_dir_json},\n      reactRefresh: \"auto\",{extra_opts}\n    }})")
    } else {
        format!("miresVitePlugin({{\n      crateDir: {crate_dir_json},{extra_opts}\n    }})")
    };

    match existing_vite_cfg {
        Some(cfg_path) => {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|err| io_err(format!("failed to read `{}`", cfg_path.display()), err))?;
            if is_commonjs_js_config(&cfg_path, &raw) {
                return Err(MiresError::Config(format!(
                    "`{}` uses CommonJS (`module.exports`/`require`), but `unplugin-mires/vite` is an ES module (no files were modified); rename it to `vite.config.mts` or load it dynamically via `const {{ miresVitePlugin }} = await import(\"unplugin-mires/vite\")`",
                    cfg_path.display()
                )));
            }
            let has_mires_plugin =
                raw.contains("unplugin-mires/vite") || raw.contains("vite-plugin-mires");
            let needs_react_plugin = react_import.is_some()
                && !raw.contains("@vitejs/plugin-react")
                && !raw.contains("@vitejs/plugin-react-swc")
                && !js_contains_code_token(&raw, "react(");

            if has_mires_plugin && !needs_react_plugin {
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Unchanged,
                    summary: "already registers Mires Vite plugin".to_owned(),
                });
            } else {
                let mut imports = Vec::new();
                let mut entries = Vec::new();
                let mut notes = Vec::new();
                if let Some(import) = react_import.filter(|_| needs_react_plugin) {
                    imports.push(import);
                    entries.push("react()");
                    notes.push("registered `react()`");
                }
                if !has_mires_plugin {
                    imports.push("import { miresVitePlugin } from \"unplugin-mires/vite\";");
                    entries.push(plugin_call.as_str());
                    notes.push("registered `miresVitePlugin`");
                }
                if let Some(patched) =
                    patch_plugins_array_config(&raw, PluginsConfigKind::Vite, &imports, &entries)
                {
                    planned_writes.push(PlannedWrite {
                        path: cfg_path.clone(),
                        content: patched,
                    });
                    actions.push(AddAction {
                        path: cfg_path,
                        status: ActionStatus::Modified,
                        summary: notes.join(", "),
                    });
                } else {
                    return Err(MiresError::Config(format!(
                        "could not automatically locate a literal `plugins: [...]` array in `{}` (no files were modified); add `miresVitePlugin({{ crateDir: {crate_dir_json} }})` from `\"unplugin-mires/vite\"` manually",
                        cfg_path.display()
                    )));
                }
            }
        }
        None => {
            let cfg_path = js_root.join("vite.config.ts");
            let content = if let Some(import) = react_import {
                format!(
                    "import {{ defineConfig }} from \"vite\";\n{import}\nimport {{ miresVitePlugin }} from \"unplugin-mires/vite\";\n\nexport default defineConfig({{\n  plugins: [\n    react(),\n    {plugin_call},\n  ],\n}});\n"
                )
            } else {
                format!(
                    "import {{ defineConfig }} from \"vite\";\nimport {{ miresVitePlugin }} from \"unplugin-mires/vite\";\n\nexport default defineConfig({{\n  plugins: [\n    {plugin_call},\n  ],\n}});\n"
                )
            };
            planned_writes.push(PlannedWrite {
                path: cfg_path.clone(),
                content,
            });
            actions.push(AddAction {
                path: cfg_path,
                status: ActionStatus::Created,
                summary: "created Vite config with `miresVitePlugin`".to_owned(),
            });
        }
    }

    Ok(())
}

pub(super) fn plan_nextjs_config_update(
    js_root: &Path,
    crate_dir_posix: &str,
    deps: &DependencySpecs,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let existing = find_existing_next_config(js_root);
    let crate_dir_json = json_str(crate_dir_posix);

    match existing {
        Some(cfg_path) => {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|err| io_err(format!("failed to read `{}`", cfg_path.display()), err))?;
            if raw.contains("unplugin-mires/next") || raw.contains("withMires") {
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Unchanged,
                    summary: "already wraps Next.js config with `withMires`".to_owned(),
                });
                return Ok(());
            }
            if is_commonjs_js_config(&cfg_path, &raw) {
                return Err(MiresError::Config(format!(
                    "`{}` uses CommonJS (`module.exports`), but `unplugin-mires/next` is an ES module (no files were modified); rename it to `next.config.mjs` and wrap your config with `withMires(nextConfig, {{ crateDir: {crate_dir_json} }})`",
                    cfg_path.display()
                )));
            }
            let typescript = matches!(
                cfg_path.extension().and_then(|ext| ext.to_str()),
                Some("ts" | "mts")
            );
            if let Some(patched) = patch_nextjs_config(&raw, crate_dir_posix, deps, typescript) {
                planned_writes.push(PlannedWrite {
                    path: cfg_path.clone(),
                    content: patched,
                });
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Modified,
                    summary: "wrapped Next.js config with `withMires`".to_owned(),
                });
            } else {
                return Err(MiresError::Config(format!(
                    "could not automatically wrap `export default ...` in `{}` (no files were modified); import `{{ withMires }}` from `\"unplugin-mires/next\"` and wrap your exported Next.js config manually",
                    cfg_path.display()
                )));
            }
        }
        None => {
            let cfg_path = js_root.join("next.config.mjs");
            let content = deps.nextjs_config(crate_dir_posix, "{ reactStrictMode: true }", false);
            planned_writes.push(PlannedWrite {
                path: cfg_path.clone(),
                content,
            });
            actions.push(AddAction {
                path: cfg_path,
                status: ActionStatus::Created,
                summary: "created `next.config.mjs` with `withMires`".to_owned(),
            });
        }
    }
    Ok(())
}

pub(super) fn plan_esbuild_config_update(
    js_root: &Path,
    crate_dir_posix: &str,
    deps: &DependencySpecs,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let existing = find_existing_esbuild_config(js_root);
    let crate_dir_json = json_str(crate_dir_posix);
    let extra_opts = deps.js_plugin_extra_options("      ");
    let plugin_call =
        format!("miresEsbuildPlugin({{\n      crateDir: {crate_dir_json},{extra_opts}\n    }})");

    match existing {
        Some(cfg_path) => {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|err| io_err(format!("failed to read `{}`", cfg_path.display()), err))?;
            if raw.contains("unplugin-mires/esbuild") || raw.contains("miresEsbuildPlugin") {
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Unchanged,
                    summary: "already registers `miresEsbuildPlugin`".to_owned(),
                });
                return Ok(());
            }
            if is_commonjs_js_config(&cfg_path, &raw) {
                return Err(MiresError::Config(format!(
                    "`{}` uses CommonJS (`module.exports`/`require`), but `unplugin-mires/esbuild` is an ES module (no files were modified); rename it to `.mjs` and register `miresEsbuildPlugin({{ crateDir: {crate_dir_json} }})`",
                    cfg_path.display()
                )));
            }
            if let Some(patched) = patch_plugins_array_config(
                &raw,
                PluginsConfigKind::Esbuild,
                &["import { miresEsbuildPlugin } from \"unplugin-mires/esbuild\";"],
                &[plugin_call.as_str()],
            ) {
                planned_writes.push(PlannedWrite {
                    path: cfg_path.clone(),
                    content: patched,
                });
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Modified,
                    summary: "registered `miresEsbuildPlugin`".to_owned(),
                });
            } else {
                return Err(MiresError::Config(format!(
                    "could not automatically locate a literal `plugins: [...]` array in `{}` (no files were modified); add `miresEsbuildPlugin({{ crateDir: {crate_dir_json} }})` from `\"unplugin-mires/esbuild\"` manually",
                    cfg_path.display()
                )));
            }
        }
        None => {
            let cfg_path = js_root.join("build.mjs");
            let content = format!(
                "import * as esbuild from \"esbuild\";\nimport {{ miresEsbuildPlugin }} from \"unplugin-mires/esbuild\";\n\nawait esbuild.build({{\n  entryPoints: [\"src/index.ts\"],\n  bundle: true,\n  format: \"esm\",\n  sourcemap: true,\n  outfile: \"dist/bundle.mjs\",\n  plugins: [\n    {plugin_call},\n  ],\n}});\n"
            );
            planned_writes.push(PlannedWrite {
                path: cfg_path.clone(),
                content,
            });
            actions.push(AddAction {
                path: cfg_path,
                status: ActionStatus::Created,
                summary: "created `build.mjs` with `miresEsbuildPlugin`".to_owned(),
            });
        }
    }
    Ok(())
}
