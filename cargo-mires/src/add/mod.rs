//! `cargo mires add`: safely integrate Mires into an existing Rust and/or JS bundler project.

mod cargo_toml;
mod js_lexer;
mod js_patch;
mod js_project;
mod ordered_json;

#[cfg(test)]
mod tests;

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::cli::AddCliOptions;
use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

use cargo_toml::{
    has_toml_table, parse_package_name, patch_cargo_toml, plan_gitignore_update,
    workspace_excludes_rel_path, CargoPatchOptions, GitignoreRequirements,
};
use js_project::{
    find_existing_esbuild_config, find_existing_next_config, find_existing_vite_config,
    plan_esbuild_config_update, plan_nextjs_config_update, plan_package_json_update,
    plan_vite_config_update,
};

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
    pub package_name: Option<String>,
    pub in_workspace: bool,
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
    for line in next_steps_lines(&report, opts) {
        println!("  {line}");
    }

    Ok(())
}

pub(super) fn next_steps_lines(report: &AddReport, opts: &AddCliOptions) -> Vec<String> {
    let target = cargo_target_flag(report);
    if opts.vite || opts.nextjs {
        vec![
            "npm install".to_owned(),
            format!("cargo mires types{target}"),
            "npm run dev".to_owned(),
        ]
    } else if opts.esbuild {
        vec![
            "npm install".to_owned(),
            format!("cargo mires types{target}"),
            "node build.mjs".to_owned(),
        ]
    } else {
        vec![
            format!("cargo test{target}"),
            format!("cargo mires test{target}"),
            format!("cargo mires build{target} --release --npm"),
        ]
    }
}

fn cargo_target_flag(report: &AddReport) -> String {
    if report.in_workspace {
        if let Some(pkg) = &report.package_name {
            return format!(" -p {pkg}");
        }
    }
    if is_current_dir_path(&report.root) {
        return String::new();
    }
    let manifest = report.root.join("Cargo.toml");
    format!(" --manifest-path {}", format_shell_path(&manifest))
}

fn is_current_dir_path(path: &Path) -> bool {
    path.as_os_str().is_empty() || path == Path::new(".") || path == Path::new("./")
}

fn format_shell_path(path: &Path) -> String {
    let raw = path.display().to_string();
    if raw
        .chars()
        .any(|c| c.is_whitespace() || c == '"' || c == '\'')
    {
        format!("\"{}\"", raw.replace('"', "\\\""))
    } else {
        raw
    }
}

pub(super) struct PlannedWrite {
    pub(super) path: PathBuf,
    pub(super) content: String,
}

/// Plan and optionally apply Mires configuration edits to an existing project directory.
///
/// All edits are validated and computed in memory before writing any file so a configuration error
/// (such as a computed `vite.config.*` plugins list or CommonJS config) leaves every manifest
/// untouched.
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
    let mut planned_writes = Vec::new();

    // 1. Plan `Cargo.toml` update with Mires dependencies, `[lib]`, `[lints.rust]`, and metadata.
    let old_cargo = fs::read_to_string(&cargo_toml_path).map_err(|err| {
        io_err(
            format!("failed to read `{}`", cargo_toml_path.display()),
            err,
        )
    })?;
    if has_toml_table(&old_cargo, &["workspace"]) && !has_toml_table(&old_cargo, &["package"]) {
        let members = crate::metadata::workspace_member_dirs(&cargo_toml_path);
        let paths = members
            .iter()
            .map(|m| format!("`{}`", root.join(m).display()))
            .collect::<Vec<_>>();
        let hint = match members.first() {
            Some(first) => format!(
                "For example, run `cargo mires add \"{}\"`. Members: {}",
                root.join(first).display(),
                paths.join(", ")
            ),
            None => "Pass the path to a member crate, for example `cargo mires add crates/client`."
                .to_owned(),
        };
        return Err(MiresError::Config(format!(
            "`Cargo.toml` is a virtual workspace root without `[package]`. {hint}"
        )));
    }

    let package_name = parse_package_name(&old_cargo);
    let in_workspace = find_enclosing_workspace_root(&root, &old_cargo)?.is_some();

    let has_src_lib = root.join("src").join("lib.rs").is_file();
    let (new_cargo, cargo_notes) = patch_cargo_toml(
        &old_cargo,
        &deps,
        CargoPatchOptions {
            include_react: opts.react,
            use_client: opts.nextjs,
            has_src_lib,
        },
    );
    if new_cargo != old_cargo {
        planned_writes.push(PlannedWrite {
            path: cargo_toml_path.clone(),
            content: new_cargo,
        });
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

    // 2. Plan JS bundler integration (walking up parent directories when the Rust crate lives in a
    // subfolder of an existing JS app).
    let wants_js_bundler = opts.vite || opts.nextjs || opts.esbuild;
    let js_location = if wants_js_bundler {
        Some(locate_js_project_root(&root, opts)?)
    } else {
        None
    };

    if let Some(js_loc) = &js_location {
        let vite_react =
            plan_package_json_update(js_loc, &deps, opts, &mut actions, &mut planned_writes)?;
        if opts.vite {
            plan_vite_config_update(
                &js_loc.js_root,
                &js_loc.crate_dir_posix,
                &deps,
                vite_react,
                &mut actions,
                &mut planned_writes,
            )?;
        }
        if opts.nextjs {
            plan_nextjs_config_update(
                &js_loc.js_root,
                &js_loc.crate_dir_posix,
                &deps,
                &mut actions,
                &mut planned_writes,
            )?;
        }
        if opts.esbuild {
            plan_esbuild_config_update(
                &js_loc.js_root,
                &js_loc.crate_dir_posix,
                &deps,
                &mut actions,
                &mut planned_writes,
            )?;
        }
    }

    // 3. Plan `.gitignore` update (`mires-env.d.ts`, plus `/target` when a JS bundler is wired so
    // Tailwind CSS v4 and bundler watchers do not reload on Cargo rebuilds).
    if let Some(js_loc) = &js_location {
        plan_gitignore_update(
            &js_loc.js_root,
            GitignoreRequirements {
                mires_env_dts: true,
                target_dir: true,
            },
            &mut actions,
            &mut planned_writes,
        )?;
        if js_loc.crate_dir_posix != "." {
            plan_gitignore_update(
                &root,
                GitignoreRequirements {
                    mires_env_dts: false,
                    target_dir: true,
                },
                &mut actions,
                &mut planned_writes,
            )?;
        }
    } else {
        plan_gitignore_update(
            &root,
            GitignoreRequirements {
                mires_env_dts: true,
                target_dir: false,
            },
            &mut actions,
            &mut planned_writes,
        )?;
    }

    // 4. Commit all validated edits only once the full plan succeeds.
    if !opts.dry_run {
        for edit in &planned_writes {
            if let Some(parent) = edit.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|err| {
                        io_err(
                            format!("failed to create directory `{}`", parent.display()),
                            err,
                        )
                    })?;
                }
            }
            fs::write(&edit.path, edit.content.as_bytes())
                .map_err(|err| io_err(format!("failed to write `{}`", edit.path.display()), err))?;
        }
    }

    let has_existing_exports = crate_has_mires_exports(&root);
    Ok(AddReport {
        root,
        package_name,
        in_workspace,
        actions,
        has_existing_exports,
    })
}

fn find_enclosing_workspace_root(
    crate_root: &Path,
    crate_cargo_toml: &str,
) -> Result<Option<PathBuf>> {
    if has_toml_table(crate_cargo_toml, &["workspace"]) {
        return Ok(None);
    }
    let abs_crate = resolve_lexical_abs(crate_root)?;
    for ancestor in abs_crate.ancestors().skip(1) {
        let candidate = ancestor.join("Cargo.toml");
        if candidate.is_file() {
            if let Ok(text) = fs::read_to_string(&candidate) {
                if has_toml_table(&text, &["workspace"]) {
                    let rel_posix = abs_crate
                        .strip_prefix(ancestor)
                        .ok()
                        .map(path_to_posix_rel)
                        .unwrap_or_default();
                    if workspace_excludes_rel_path(&text, &rel_posix) {
                        return Ok(None);
                    }
                    return Ok(Some(ancestor.to_path_buf()));
                }
            }
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    Ok(None)
}

fn resolve_lexical_abs(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(normalize_lexical(path))
    } else {
        let cwd =
            env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
        Ok(normalize_lexical(&cwd.join(path)))
    }
}

fn path_to_posix_rel(rel: &Path) -> String {
    let mut segs = Vec::new();
    for comp in rel.components() {
        if let Component::Normal(s) = comp {
            segs.push(s.to_string_lossy().into_owned());
        }
    }
    segs.join("/")
}

pub(super) struct JsProjectLocation {
    pub(super) js_root: PathBuf,
    pub(super) crate_dir_posix: String,
}

fn locate_js_project_root(crate_root: &Path, opts: &AddCliOptions) -> Result<JsProjectLocation> {
    let abs_crate = resolve_lexical_abs(crate_root)?;

    let mut found_js_root: Option<PathBuf> = None;
    for ancestor in abs_crate.ancestors() {
        if dir_has_js_project_markers(ancestor, opts) {
            found_js_root = Some(ancestor.to_path_buf());
            break;
        }
        // Never walk above the repository root.
        if ancestor.join(".git").exists() {
            break;
        }
    }

    match found_js_root {
        Some(js_abs) if js_abs == abs_crate => Ok(JsProjectLocation {
            js_root: crate_root.to_path_buf(),
            crate_dir_posix: ".".to_owned(),
        }),
        Some(js_abs) => {
            let rel = abs_crate
                .strip_prefix(&js_abs)
                .expect("invariant: js_abs is an ancestor of abs_crate");
            let posix = path_to_posix_rel(rel);
            let crate_dir_posix = if posix.is_empty() {
                ".".to_owned()
            } else {
                format!("./{posix}")
            };
            Ok(JsProjectLocation {
                js_root: js_abs,
                crate_dir_posix,
            })
        }
        None => Ok(JsProjectLocation {
            js_root: crate_root.to_path_buf(),
            crate_dir_posix: ".".to_owned(),
        }),
    }
}

fn dir_has_js_project_markers(dir: &Path, opts: &AddCliOptions) -> bool {
    if opts.vite && find_existing_vite_config(dir).is_some() {
        return true;
    }
    if opts.nextjs && find_existing_next_config(dir).is_some() {
        return true;
    }
    if opts.esbuild && find_existing_esbuild_config(dir).is_some() {
        return true;
    }
    dir.join("package.json").is_file()
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn crate_has_mires_exports(root: &Path) -> bool {
    let src_dir = root.join("src");
    if !src_dir.is_dir() {
        return false;
    }
    let mut stack = vec![src_dir];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                if let Ok(text) = fs::read_to_string(&path) {
                    if text.contains("js_export") || text.contains("component(export") {
                        return true;
                    }
                }
            }
        }
    }
    false
}
