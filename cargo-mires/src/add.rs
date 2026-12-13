//! `cargo mires add`: safely integrate Mires into an existing Rust and/or Vite/React project.

use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::AddCliOptions;
use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

/// Summary of one planned or applied file edit during `cargo mires add`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddAction {
    pub path: PathBuf,
    pub status: ActionStatus,
    pub summary: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActionStatus {
    Created,
    Modified,
    Unchanged,
}

impl ActionStatus {
    const fn label(self, dry_run: bool) -> &'static str {
        match (self, dry_run) {
            (Self::Created, false) => "create  ",
            (Self::Created, true) => "would create",
            (Self::Modified, false) => "modify  ",
            (Self::Modified, true) => "would modify",
            (Self::Unchanged, _) => "unchanged",
        }
    }
}

/// Complete report returned by [`add_to_project`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddReport {
    pub root: PathBuf,
    pub actions: Vec<AddAction>,
    pub has_existing_exports: bool,
}

/// Execute `cargo mires add` and print a human-readable summary.
pub fn run(opts: &AddCliOptions) -> Result<()> {
    let report = add_to_project(opts)?;

    if opts.dry_run {
        println!(
            "Dry run — planned Mires integration for {}:",
            report.root.display()
        );
    } else {
        println!("Configured Mires in {}:", report.root.display());
    }
    for action in &report.actions {
        let display = action
            .path
            .strip_prefix(&report.root)
            .unwrap_or(&action.path);
        println!(
            "  {} {} ({})",
            action.status.label(opts.dry_run),
            display.display(),
            action.summary
        );
    }

    if !report.has_existing_exports {
        println!();
        println!("Export a Rust function or React component to get started:");
        if opts.react {
            println!("  use mires::prelude::*;");
            println!("  use mires_react::prelude::*;");
            println!();
            println!("  #[component(export)]");
            println!("  pub fn HelloCard(title: String) -> Element {{");
            println!("      rsx! {{ <section><h2>{{title}}</h2></section> }}");
            println!("  }}");
        } else {
            println!("  use mires::prelude::*;");
            println!();
            println!("  #[js_export]");
            println!("  pub fn greet(name: &str) -> String {{");
            println!("      format!(\"Hello, {{name}}!\")");
            println!("  }}");
        }
    }

    println!();
    println!("Next steps:");
    if opts.vite {
        println!("  npm install");
        println!("  cargo mires types");
        println!("  npm run dev");
    } else {
        println!("  cargo test");
        println!("  cargo mires test");
        println!("  cargo mires build --release --npm");
    }

    Ok(())
}

/// Plan and optionally apply Mires configuration edits to an existing project directory.
pub fn add_to_project(opts: &AddCliOptions) -> Result<AddReport> {
    let root = if opts.path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        opts.path.clone()
    };
    if !root.is_dir() {
        return Err(MiresError::Cli(format!(
            "directory `{}` does not exist (use `cargo mires new` to create a new project)",
            root.display()
        )));
    }

    let cargo_toml_path = root.join("Cargo.toml");
    if !cargo_toml_path.is_file() {
        return Err(MiresError::Config(format!(
            "no `Cargo.toml` found in `{}` (run `cargo init --lib` or `cargo mires new` first)",
            root.display()
        )));
    }

    let deps = DependencySpecs::resolve(opts.mires_path.as_deref())?;
    let mut actions = Vec::new();

    // 1. Update `Cargo.toml` with Mires dependencies & metadata.
    let old_cargo = fs::read_to_string(&cargo_toml_path).map_err(|err| {
        io_err(
            format!("failed to read `{}`", cargo_toml_path.display()),
            err,
        )
    })?;
    let (new_cargo, cargo_notes) = patch_cargo_toml(&old_cargo, &deps, opts.react)?;
    if new_cargo != old_cargo {
        if !opts.dry_run {
            fs::write(&cargo_toml_path, new_cargo.as_bytes()).map_err(|err| {
                io_err(
                    format!("failed to write `{}`", cargo_toml_path.display()),
                    err,
                )
            })?;
        }
        actions.push(AddAction {
            path: cargo_toml_path,
            status: ActionStatus::Modified,
            summary: cargo_notes.join(", "),
        });
    } else {
        actions.push(AddAction {
            path: cargo_toml_path,
            status: ActionStatus::Unchanged,
            summary: "already configured".to_owned(),
        });
    }

    // 2. Wire JS/Vite integration when `--vite` is requested.
    if opts.vite {
        apply_vite_integration(&root, &deps, opts.react, opts.dry_run, &mut actions)?;
    }

    let has_existing_exports = crate_has_mires_exports(&root);
    Ok(AddReport {
        root,
        actions,
        has_existing_exports,
    })
}

fn patch_cargo_toml(
    raw: &str,
    deps: &DependencySpecs,
    include_react: bool,
) -> Result<(String, Vec<String>)> {
    if has_toml_section(raw, "[workspace]") && !has_toml_section(raw, "[package]") {
        return Err(MiresError::Config(
            "`Cargo.toml` is a virtual workspace root without `[package]`; pass the crate directory (e.g. `cargo mires add crates/client`)"
                .to_owned(),
        ));
    }

    let mut content = raw.to_owned();
    let mut notes = Vec::new();

    let mut needed_deps: Vec<(&str, &str)> = vec![("mires", deps.mires.as_str())];
    if include_react {
        needed_deps.push(("mires-react", deps.mires_react.as_str()));
        needed_deps.push(("mires-web", deps.mires_web.as_str()));
    }

    let mut missing_deps = Vec::new();
    for (name, spec) in needed_deps {
        if !toml_section_has_key(&content, "[dependencies]", name) {
            missing_deps.push(format!("{name} = {spec}"));
            notes.push(format!("added `{name}`"));
        }
    }
    if !missing_deps.is_empty() {
        content = insert_into_toml_section(&content, "[dependencies]", &missing_deps);
    }

    if !has_toml_section(&content, "[package.metadata.mires]") {
        if !content.ends_with('\n') {
            content.push('\n');
        }
        content.push_str("\n[package.metadata.mires]\nformat = \"esm\"\ndts = true\n");
        notes.push("added `[package.metadata.mires]`".to_owned());
    }

    Ok((content, notes))
}

fn has_toml_section(content: &str, header: &str) -> bool {
    content.lines().any(|line| {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        trimmed == header
    })
}

fn toml_section_has_key(content: &str, section_header: &str, key: &str) -> bool {
    let mut in_section = false;
    for line in content.lines() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.starts_with('[') && stripped.ends_with(']') {
            in_section = stripped == section_header;
            continue;
        }
        if in_section {
            if let Some((lhs, _)) = stripped.split_once('=') {
                if lhs.trim() == key {
                    return true;
                }
            }
        }
    }
    false
}

fn insert_into_toml_section(content: &str, section_header: &str, entries: &[String]) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let mut section_start = None;
    let mut section_end = lines.len();

    for (idx, line) in lines.iter().enumerate() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.starts_with('[') && stripped.ends_with(']') {
            if stripped == section_header {
                section_start = Some(idx);
            } else if section_start.is_some() {
                section_end = idx;
                break;
            }
        }
    }

    let Some(start) = section_start else {
        let mut out = content.to_owned();
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        out.push_str(section_header);
        out.push('\n');
        for entry in entries {
            out.push_str(entry);
            out.push('\n');
        }
        return out;
    };

    // Insert right after the last non-blank line inside the existing section.
    let mut insert_at = start + 1;
    for (idx, line) in lines.iter().enumerate().take(section_end).skip(start + 1) {
        if !line.trim().is_empty() {
            insert_at = idx + 1;
        }
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + entries.len());
    for line in &lines[..insert_at] {
        out_lines.push((*line).to_owned());
    }
    for entry in entries {
        out_lines.push(entry.clone());
    }
    for line in &lines[insert_at..] {
        out_lines.push((*line).to_owned());
    }
    let mut joined = out_lines.join("\n");
    if content.ends_with('\n') || !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn apply_vite_integration(
    root: &Path,
    deps: &DependencySpecs,
    react: bool,
    dry_run: bool,
    actions: &mut Vec<AddAction>,
) -> Result<()> {
    let pkg_json_path = root.join("package.json");
    if pkg_json_path.is_file() {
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
        let has_unplugin = obj
            .get("dependencies")
            .and_then(|d| d.get("unplugin-mires"))
            .is_some()
            || obj
                .get("devDependencies")
                .and_then(|d| d.get("unplugin-mires"))
                .is_some();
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
            if react
                && !dev_obj.contains_key("@vitejs/plugin-react")
                && !dev_obj.contains_key("@vitejs/plugin-react-swc")
            {
                dev_obj.insert(
                    "@vitejs/plugin-react".to_owned(),
                    serde_json::Value::String("^4.3.0".to_owned()),
                );
                notes.push("added `@vitejs/plugin-react`".to_owned());
            }
        }
        if !notes.is_empty() {
            let mut rendered = serde_json::to_string_pretty(&parsed).map_err(|err| {
                MiresError::Config(format!("failed to serialize `package.json`: {err}"))
            })?;
            rendered.push('\n');
            if !dry_run {
                fs::write(&pkg_json_path, rendered.as_bytes()).map_err(|err| {
                    io_err(
                        format!("failed to write `{}`", pkg_json_path.display()),
                        err,
                    )
                })?;
            }
            actions.push(AddAction {
                path: pkg_json_path,
                status: ActionStatus::Modified,
                summary: notes.join(", "),
            });
        } else {
            actions.push(AddAction {
                path: pkg_json_path,
                status: ActionStatus::Unchanged,
                summary: "already has `unplugin-mires`".to_owned(),
            });
        }
    }

    let existing_vite_cfg = [
        "vite.config.ts",
        "vite.config.mts",
        "vite.config.js",
        "vite.config.mjs",
    ]
    .iter()
    .map(|name| root.join(name))
    .find(|p| p.is_file());

    let extra_opts = deps.js_plugin_extra_options("      ");
    let plugin_call = if react {
        format!("miresVitePlugin({{\n      crateDir: \".\",\n      reactRefresh: \"auto\",{extra_opts}\n    }})")
    } else {
        format!("miresVitePlugin({{\n      crateDir: \".\",{extra_opts}\n    }})")
    };

    match existing_vite_cfg {
        Some(cfg_path) => {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|err| io_err(format!("failed to read `{}`", cfg_path.display()), err))?;
            if raw.contains("unplugin-mires/vite") || raw.contains("vite-plugin-mires") {
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Unchanged,
                    summary: "already registers Mires Vite plugin".to_owned(),
                });
            } else if let Some(patched) = patch_vite_config(&raw, &plugin_call) {
                if !dry_run {
                    fs::write(&cfg_path, patched.as_bytes()).map_err(|err| {
                        io_err(format!("failed to write `{}`", cfg_path.display()), err)
                    })?;
                }
                actions.push(AddAction {
                    path: cfg_path,
                    status: ActionStatus::Modified,
                    summary: "registered `miresVitePlugin`".to_owned(),
                });
            } else {
                return Err(MiresError::Config(format!(
                    "could not automatically locate `plugins: [...]` in `{}`; add `miresVitePlugin({{ crateDir: \".\" }})` from `\"unplugin-mires/vite\"` manually",
                    cfg_path.display()
                )));
            }
        }
        None => {
            let cfg_path = root.join("vite.config.ts");
            let content = if react {
                format!(
                    "import {{ defineConfig }} from \"vite\";\nimport react from \"@vitejs/plugin-react\";\nimport {{ miresVitePlugin }} from \"unplugin-mires/vite\";\n\nexport default defineConfig({{\n  plugins: [\n    react(),\n    {plugin_call},\n  ],\n}});\n"
                )
            } else {
                format!(
                    "import {{ defineConfig }} from \"vite\";\nimport {{ miresVitePlugin }} from \"unplugin-mires/vite\";\n\nexport default defineConfig({{\n  plugins: [\n    {plugin_call},\n  ],\n}});\n"
                )
            };
            if !dry_run {
                fs::write(&cfg_path, content.as_bytes()).map_err(|err| {
                    io_err(format!("failed to write `{}`", cfg_path.display()), err)
                })?;
            }
            actions.push(AddAction {
                path: cfg_path,
                status: ActionStatus::Created,
                summary: "created Vite config with `miresVitePlugin`".to_owned(),
            });
        }
    }

    Ok(())
}

fn patch_vite_config(raw: &str, plugin_call: &str) -> Option<String> {
    let plugins_idx = raw.find("plugins")?;
    let bracket_offset = raw[plugins_idx..].find('[')?;
    let insert_pos = plugins_idx + bracket_offset + 1;

    let mut out = String::with_capacity(raw.len() + plugin_call.len() + 96);
    out.push_str("import { miresVitePlugin } from \"unplugin-mires/vite\";\n");
    out.push_str(&raw[..insert_pos]);
    out.push('\n');
    out.push_str("    ");
    out.push_str(plugin_call);
    out.push(',');
    out.push_str(&raw[insert_pos..]);
    Some(out)
}

fn crate_has_mires_exports(root: &Path) -> bool {
    let src_dir = root.join("src");
    let Ok(entries) = fs::read_dir(&src_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            if let Ok(text) = fs::read_to_string(&path) {
                if text.contains("js_export") || text.contains("component(export") {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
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
            mires_path: None,
            dry_run: true,
        })
        .unwrap();
        assert!(dry
            .actions
            .iter()
            .all(|a| a.status == ActionStatus::Modified));
        assert!(!fs::read_to_string(root.join("Cargo.toml"))
            .unwrap()
            .contains("mires ="));

        let applied = add_to_project(&AddCliOptions {
            path: root.clone(),
            react: true,
            vite: true,
            mires_path: None,
            dry_run: false,
        })
        .unwrap();
        assert_eq!(applied.actions.len(), 3);
        assert!(!applied.has_existing_exports);

        let cargo = fs::read_to_string(root.join("Cargo.toml")).unwrap();
        assert!(cargo.contains("serde = \"1\""));
        assert!(cargo.contains("mires = \"0.1\""));
        assert!(cargo.contains("mires-react = \"0.1\""));
        assert!(cargo.contains("mires-web = \"0.1\""));
        assert!(cargo.contains("[package.metadata.mires]"));

        let pkg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(root.join("package.json")).unwrap()).unwrap();
        assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.1.0");
        assert_eq!(pkg["devDependencies"]["@vitejs/plugin-react"], "^4.3.0");

        let vite_cfg = fs::read_to_string(root.join("vite.config.ts")).unwrap();
        assert!(vite_cfg.contains("import { miresVitePlugin } from \"unplugin-mires/vite\";"));
        assert!(vite_cfg.contains("miresVitePlugin({"));
        assert!(vite_cfg.contains("react(),"));

        // Second run is a complete no-op.
        let second = add_to_project(&AddCliOptions {
            path: root.clone(),
            react: true,
            vite: true,
            mires_path: None,
            dry_run: false,
        })
        .unwrap();
        assert!(second
            .actions
            .iter()
            .all(|a| a.status == ActionStatus::Unchanged));

        let _ = fs::remove_dir_all(&root);
    }
}
