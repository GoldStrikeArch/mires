//! `cargo mires add`: safely integrate Mires into an existing Rust and/or JS bundler project.

mod cargo_toml;
mod js_lexer;
mod js_patch;
mod js_project;
mod ordered_json;
pub(crate) mod toml_doc;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::cli::AddCliOptions;
use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

use cargo_toml::{
    has_toml_table, parse_package_name, patch_cargo_toml, plan_gitignore_update,
    validate_cargo_toml, workspace_excludes_rel_path, workspace_relation_for_rel_path,
    CargoJsDirPatch, CargoPatchOptions, GitignoreRequirements, WorkspaceRelation,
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

/// How the target crate relates to a Cargo workspace and the caller's current directory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkspaceMembership {
    /// Standalone crate (or workspace root itself / excluded from any enclosing workspace).
    Standalone,
    /// Member of an enclosing workspace, and the invocation directory is inside that same
    /// workspace (so `cargo ... -p <pkg>` resolves directly).
    SameWorkspace,
    /// Member of an enclosing workspace, but invoked from outside it (no Cargo project, a
    /// different workspace, or an excluded/nested sub-workspace), so `--manifest-path` is needed.
    ExternalWorkspace,
}

/// JavaScript package manager detected for `cargo mires add` next-step commands.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum JsPackageManager {
    #[default]
    Npm,
    Pnpm,
    Yarn,
    Bun,
}

impl JsPackageManager {
    /// Command to install dependencies inside the JS project directory.
    #[must_use]
    pub const fn install_cmd(self) -> &'static str {
        match self {
            Self::Npm => "npm install",
            Self::Pnpm => "pnpm install",
            Self::Yarn => "yarn install",
            Self::Bun => "bun install",
        }
    }

    /// Command to invoke a `package.json` script (such as `"dev"` or `"build"`).
    #[must_use]
    pub fn run_script_cmd(self, script: &str) -> String {
        match self {
            Self::Npm => format!("npm run {script}"),
            Self::Pnpm => format!("pnpm run {script}"),
            Self::Yarn => format!("yarn {script}"),
            Self::Bun => format!("bun run {script}"),
        }
    }
}

/// Complete report returned by [`add_to_project`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddReport {
    pub root: PathBuf,
    pub js_root: Option<PathBuf>,
    pub js_package_manager: JsPackageManager,
    pub package_name: Option<String>,
    pub workspace_membership: WorkspaceMembership,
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
    let js_run_cmd = if opts.vite || opts.nextjs {
        Some(report.js_package_manager.run_script_cmd("dev"))
    } else if opts.esbuild {
        Some("node build.mjs".to_owned())
    } else {
        None
    };
    let mut lines = if let Some(run_cmd) = js_run_cmd {
        let install_cmd = report.js_package_manager.install_cmd().to_owned();
        if let Some(js_dir) = report
            .js_root
            .as_deref()
            .filter(|dir| !is_current_dir_path(dir))
        {
            vec![
                format!("cargo mires types{target}"),
                format!("cd {}", format_shell_path(js_dir)),
                install_cmd,
                run_cmd,
            ]
        } else {
            vec![install_cmd, format!("cargo mires types{target}"), run_cmd]
        }
    } else {
        vec![
            format!("cargo test{target}"),
            format!("cargo mires test{target}"),
            format!("cargo mires build{target} --release --npm"),
        ]
    };

    if let Some(symbol) = scaffolded_init_rust_symbol(report, opts) {
        if opts.vite || opts.nextjs || opts.esbuild {
            lines.push(format!(
                "Import in JS/TS: import {{ {symbol} }} from \"virtual:mires\";"
            ));
        } else {
            let crate_stem = report
                .package_name
                .as_deref()
                .unwrap_or("app")
                .replace('-', "_");
            lines.push(format!(
                "Import in JS/TS: import {{ {symbol} }} from \"./target/mires/{crate_stem}.mjs\";"
            ));
        }
    }

    lines
}

fn scaffolded_init_rust_symbol(report: &AddReport, opts: &AddCliOptions) -> Option<&'static str> {
    let init = opts.init_rust.as_ref()?;
    let lib_rel = Path::new("src").join("lib.rs");
    let created_lib = report
        .actions
        .iter()
        .any(|action| action.status == ActionStatus::Created && action.path.ends_with(&lib_rel));
    if !created_lib {
        return None;
    }
    Some(match (opts.react, init.example) {
        (true, false) => "Counter",
        (true, true) => "CounterCard",
        (false, _) => "greet",
    })
}

fn cargo_target_flag(report: &AddReport) -> String {
    match report.workspace_membership {
        WorkspaceMembership::SameWorkspace => {
            if let Some(pkg) = &report.package_name {
                return format!(" -p {pkg}");
            }
        }
        WorkspaceMembership::Standalone | WorkspaceMembership::ExternalWorkspace => {}
    }
    if is_current_dir_path(&report.root) {
        return String::new();
    }
    let manifest = report.root.join("Cargo.toml");
    format!(" --manifest-path {}", format_shell_path(&manifest))
}

fn is_current_dir_path(path: &Path) -> bool {
    path.components().all(|c| matches!(c, Component::CurDir))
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
    let cwd = env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
    add_to_project_with_cwd(opts, &cwd)
}

pub(crate) fn add_to_project_with_cwd(opts: &AddCliOptions, cwd: &Path) -> Result<AddReport> {
    let (display_root, defaulted_to_rust) = if opts.path.as_os_str().is_empty() {
        if opts.init_rust.is_some() && is_js_only_dir(cwd) {
            (PathBuf::from("rust"), true)
        } else {
            (PathBuf::from("."), false)
        }
    } else {
        (opts.path.clone(), false)
    };
    let fs_root = resolve_lexical_abs_with_cwd(&display_root, cwd);
    if opts.init_rust.is_some() {
        if fs_root.exists() && !fs_root.is_dir() {
            return Err(MiresError::Cli(format!(
                "destination `{}` already exists and is not a directory",
                display_root.display()
            )));
        }
    } else if !fs_root.is_dir() {
        return Err(MiresError::Cli(format!(
            "directory `{}` does not exist (use `cargo mires new` to create a new project)",
            display_root.display()
        )));
    }

    let cargo_toml_path = fs_root.join("Cargo.toml");
    if cargo_toml_path.exists() && !cargo_toml_path.is_file() {
        return Err(MiresError::Config(format!(
            "`{}` exists and is not a file (no files were modified)",
            cargo_toml_path.display()
        )));
    }

    let deps = DependencySpecs::resolve(opts.mires_path.as_deref())?;
    let mut actions = Vec::new();
    let mut planned_writes = Vec::new();

    // 1. Load or initialize `Cargo.toml` before locating any JS project and patching metadata.
    let (old_cargo, creating_cargo_toml) = load_or_init_cargo_toml(
        &cargo_toml_path,
        &fs_root,
        &display_root,
        cwd,
        defaulted_to_rust,
        opts,
    )?;

    let package_name = parse_package_name(&old_cargo);
    let workspace_membership = inspect_workspace_membership(&fs_root, &old_cargo, cwd);

    // Resolve any JS project root before patching `Cargo.toml` so non-colocated JS apps persist
    // `[package.metadata.mires].js-dir` atomically with bundler wiring.
    let wants_js_bundler = opts.vite || opts.nextjs || opts.esbuild;
    if !wants_js_bundler && opts.js_dir.is_some() {
        return Err(MiresError::Cli(
            "`--js-dir` requires a JS bundler flag (`--vite`, `--nextjs`, or `--esbuild`)"
                .to_owned(),
        ));
    }
    let js_location = if wants_js_bundler {
        Some(locate_js_project_root(
            &fs_root,
            &display_root,
            &old_cargo,
            opts,
            cwd,
        )?)
    } else {
        None
    };

    let js_dir_rel = js_location
        .as_ref()
        .and_then(|loc| compute_js_dir_posix(&fs_root, &loc.js_root));
    let js_dir_patch = match (&js_location, js_dir_rel.as_deref()) {
        (None, _) if creating_cargo_toml && defaulted_to_rust => CargoJsDirPatch::Set(".."),
        (None, _) => CargoJsDirPatch::Keep,
        (Some(_), None) => CargoJsDirPatch::Colocated,
        (Some(_), Some(rel)) => CargoJsDirPatch::Set(rel),
    };

    let has_src_lib = plan_init_rust_lib_rs(
        &fs_root,
        creating_cargo_toml,
        opts,
        &mut actions,
        &mut planned_writes,
    )?;

    let (new_cargo, cargo_notes) = patch_cargo_toml(
        &old_cargo,
        &deps,
        CargoPatchOptions {
            include_react: opts.react,
            use_client: opts.nextjs,
            has_src_lib,
            js_dir: js_dir_patch,
        },
    )?;
    if creating_cargo_toml {
        let pkg_label = package_name.as_deref().unwrap_or("crate");
        planned_writes.push(PlannedWrite {
            path: cargo_toml_path.clone(),
            content: new_cargo,
        });
        actions.insert(
            0,
            AddAction {
                path: cargo_toml_path,
                status: ActionStatus::Created,
                summary: format!("created crate `{pkg_label}` ({})", cargo_notes.join(", ")),
            },
        );
    } else if new_cargo != old_cargo {
        planned_writes.push(PlannedWrite {
            path: cargo_toml_path.clone(),
            content: new_cargo,
        });
        actions.insert(
            0,
            AddAction {
                path: cargo_toml_path,
                status: ActionStatus::Modified,
                summary: cargo_notes.join(", "),
            },
        );
    } else {
        actions.insert(
            0,
            AddAction {
                path: cargo_toml_path,
                status: ActionStatus::Unchanged,
                summary: "already configured".to_owned(),
            },
        );
    }

    // 2. Plan JS bundler integration (using explicit `--js-dir`, walking up parent directories
    // when the Rust crate lives in a subfolder of an existing JS app, or discovering a unique
    // child JS app directory).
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
                target_dir: !js_loc.crate_dir_posix.starts_with(".."),
            },
            &mut actions,
            &mut planned_writes,
        )?;
        if js_loc.crate_dir_posix != "." {
            plan_gitignore_update(
                &fs_root,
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
            &fs_root,
            GitignoreRequirements {
                mires_env_dts: true,
                target_dir: creating_cargo_toml,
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

    if display_root != fs_root {
        for action in &mut actions {
            if let Ok(rel) = action.path.strip_prefix(&fs_root) {
                action.path = display_root.join(rel);
            }
        }
    }

    let planned_rs_exports = planned_writes.iter().any(|edit| {
        edit.path.extension().and_then(|e| e.to_str()) == Some("rs")
            && (edit.content.contains("js_export") || edit.content.contains("component(export"))
    });
    let has_existing_exports = planned_rs_exports || crate_has_mires_exports(&fs_root);
    let js_package_manager = js_location.as_ref().map_or(JsPackageManager::Npm, |loc| {
        detect_js_package_manager(&loc.js_root)
    });
    let prefer_abs_js_root = opts
        .js_dir
        .as_deref()
        .map_or(display_root.is_absolute(), Path::is_absolute);
    let js_root = js_location
        .as_ref()
        .map(|loc| display_js_root(&loc.js_root, cwd, prefer_abs_js_root));
    Ok(AddReport {
        root: display_root,
        js_root,
        js_package_manager,
        package_name,
        workspace_membership,
        actions,
        has_existing_exports,
    })
}

fn inspect_workspace_membership(
    abs_crate: &Path,
    crate_cargo_toml: &str,
    cwd: &Path,
) -> WorkspaceMembership {
    let Some((ws_root, ws_toml)) = find_enclosing_workspace_root(abs_crate, crate_cargo_toml)
    else {
        return WorkspaceMembership::Standalone;
    };
    if is_cwd_in_workspace(cwd, &ws_root, &ws_toml) {
        WorkspaceMembership::SameWorkspace
    } else {
        WorkspaceMembership::ExternalWorkspace
    }
}

fn find_enclosing_workspace_root(
    abs_crate: &Path,
    crate_cargo_toml: &str,
) -> Option<(PathBuf, String)> {
    if has_toml_table(crate_cargo_toml, &["workspace"]) {
        return None;
    }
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
                    return match workspace_relation_for_rel_path(&text, &rel_posix) {
                        WorkspaceRelation::Member => Some((ancestor.to_path_buf(), text)),
                        WorkspaceRelation::Excluded | WorkspaceRelation::NotInMembers => None,
                    };
                }
            }
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    None
}

/// Returns `true` if the nearest ancestor Cargo `[workspace]` does not include `abs_crate` in its
/// `members` (or explicitly excludes it), meaning a newly initialized `Cargo.toml` at `abs_crate`
/// must emit an empty `[workspace]` table so Cargo treats it as a valid standalone root.
fn has_enclosing_non_member_workspace(abs_crate: &Path) -> bool {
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
                    return !matches!(
                        workspace_relation_for_rel_path(&text, &rel_posix),
                        WorkspaceRelation::Member
                    );
                }
            }
        }
    }
    false
}

fn is_cwd_in_workspace(cwd: &Path, ws_root: &Path, ws_cargo_toml: &str) -> bool {
    let canon_ws = canonicalize_or_lexical(ws_root);
    let canon_cwd = canonicalize_or_lexical(cwd);
    if !canon_cwd.starts_with(&canon_ws) {
        return false;
    }
    for ancestor in canon_cwd.ancestors() {
        if ancestor == canon_ws {
            break;
        }
        let candidate = ancestor.join("Cargo.toml");
        if candidate.is_file() {
            if let Ok(text) = fs::read_to_string(&candidate) {
                if has_toml_table(&text, &["workspace"]) {
                    return false;
                }
            }
            let rel_posix = ancestor
                .strip_prefix(&canon_ws)
                .ok()
                .map(path_to_posix_rel)
                .unwrap_or_default();
            if workspace_excludes_rel_path(ws_cargo_toml, &rel_posix) {
                return false;
            }
        }
    }
    true
}

fn load_or_init_cargo_toml(
    cargo_toml_path: &Path,
    fs_root: &Path,
    display_root: &Path,
    cwd: &Path,
    defaulted_to_rust: bool,
    opts: &AddCliOptions,
) -> Result<(String, bool)> {
    if !cargo_toml_path.is_file() {
        let Some(init_opts) = &opts.init_rust else {
            return Err(missing_cargo_toml_error(display_root, opts));
        };
        let pkg =
            derive_init_crate_name(fs_root, cwd, defaulted_to_rust, init_opts.name.as_deref())?;
        let standalone_workspace = has_enclosing_non_member_workspace(fs_root);
        return Ok((build_minimal_cargo_toml(&pkg, standalone_workspace), true));
    }

    let raw = fs::read_to_string(cargo_toml_path).map_err(|err| {
        io_err(
            format!("failed to read `{}`", cargo_toml_path.display()),
            err,
        )
    })?;
    validate_cargo_toml(&raw)?;
    if has_toml_table(&raw, &["workspace"]) && !has_toml_table(&raw, &["package"]) {
        return Err(virtual_workspace_error(cargo_toml_path, display_root));
    }
    if let Some(explicit_name) = opts
        .init_rust
        .as_ref()
        .and_then(|init| init.name.as_deref())
    {
        let validated = crate::scaffold::validate_package_name(explicit_name)?;
        if let Some(existing_name) = parse_package_name(&raw) {
            if existing_name != validated {
                return Err(MiresError::Config(format!(
                    "existing `Cargo.toml` already defines package `{existing_name}`, which conflicts with `--name {validated}` (no files were modified)"
                )));
            }
        }
    }
    Ok((raw, false))
}

fn plan_init_rust_lib_rs(
    fs_root: &Path,
    creating_cargo_toml: bool,
    opts: &AddCliOptions,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<bool> {
    let lib_rs_path = fs_root.join("src").join("lib.rs");
    let Some(init_opts) = &opts.init_rust else {
        return Ok(lib_rs_path.is_file());
    };
    if lib_rs_path.exists() && !lib_rs_path.is_file() {
        return Err(MiresError::Config(format!(
            "`{}` exists and is not a file (no files were modified)",
            lib_rs_path.display()
        )));
    }
    if lib_rs_path.is_file() {
        actions.push(AddAction {
            path: lib_rs_path,
            status: ActionStatus::Unchanged,
            summary: "already exists (preserved)".to_owned(),
        });
        return Ok(true);
    }
    if creating_cargo_toml || !fs_root.join("src").join("main.rs").is_file() {
        let (content, summary) = build_init_rust_lib_rs(opts.react, init_opts.example);
        planned_writes.push(PlannedWrite {
            path: lib_rs_path.clone(),
            content,
        });
        actions.push(AddAction {
            path: lib_rs_path,
            status: ActionStatus::Created,
            summary: summary.to_owned(),
        });
        return Ok(true);
    }
    Ok(false)
}

fn is_js_only_dir(dir: &Path) -> bool {
    dir.join("package.json").is_file() && !dir.join("Cargo.toml").is_file()
}

fn missing_cargo_toml_error(display_root: &Path, opts: &AddCliOptions) -> MiresError {
    let mut init_cmd = String::from("cargo mires add");
    if !opts.path.as_os_str().is_empty() && !is_current_dir_path(display_root) {
        init_cmd.push(' ');
        init_cmd.push_str(&format_shell_path(display_root));
    }
    init_cmd.push_str(" --init-rust");
    if opts.react {
        init_cmd.push_str(" --react");
    }
    if opts.vite {
        init_cmd.push_str(" --vite");
    }
    if opts.nextjs {
        init_cmd.push_str(" --nextjs");
    }
    if opts.esbuild {
        init_cmd.push_str(" --esbuild");
    }
    MiresError::Config(format!(
        "no `Cargo.toml` found in `{}` (run `{init_cmd}`, `cargo init --lib`, or `cargo mires new` first)",
        display_root.display()
    ))
}

fn virtual_workspace_error(cargo_toml_path: &Path, display_root: &Path) -> MiresError {
    let members = crate::metadata::workspace_member_dirs(cargo_toml_path);
    let paths = members
        .iter()
        .map(|m| format!("`{}`", display_root.join(m).display()))
        .collect::<Vec<_>>();
    let hint = match members.first() {
        Some(first) => format!(
            "For example, run `cargo mires add \"{}\"`. Members: {}",
            display_root.join(first).display(),
            paths.join(", ")
        ),
        None => "Pass the path to a member crate, for example `cargo mires add crates/client`."
            .to_owned(),
    };
    MiresError::Config(format!(
        "`Cargo.toml` is a virtual workspace root without `[package]`. {hint}"
    ))
}

fn build_minimal_cargo_toml(pkg: &str, standalone_workspace: bool) -> String {
    if standalone_workspace {
        format!(
            "[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n"
        )
    } else {
        format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n")
    }
}

fn derive_init_crate_name(
    fs_root: &Path,
    cwd: &Path,
    defaulted_to_rust: bool,
    explicit_name: Option<&str>,
) -> Result<String> {
    if let Some(name) = explicit_name {
        return crate::scaffold::validate_package_name(name);
    }

    let pkg_json_dir = if fs_root.join("package.json").is_file() {
        Some(fs_root)
    } else if defaulted_to_rust && cwd.join("package.json").is_file() {
        Some(cwd)
    } else {
        None
    };

    if let Some(dir) = pkg_json_dir {
        if let Some(npm_name) = read_package_json_name(&dir.join("package.json"))? {
            return sanitize_npm_package_name(&npm_name);
        }
    }

    let name_source_dir = if defaulted_to_rust { cwd } else { fs_root };
    let raw_dir_name = name_source_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            MiresError::Cli(format!(
                "could not derive a package name from `{}` (pass `--name <PKG>`)",
                name_source_dir.display()
            ))
        })?;
    crate::scaffold::validate_package_name(raw_dir_name)
}

fn read_package_json_name(pkg_json_path: &Path) -> Result<Option<String>> {
    let raw = fs::read_to_string(pkg_json_path)
        .map_err(|err| io_err(format!("failed to read `{}`", pkg_json_path.display()), err))?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        MiresError::Config(format!(
            "failed to parse `{}`: {err}",
            pkg_json_path.display()
        ))
    })?;
    let Some(name) = parsed.get("name") else {
        return Ok(None);
    };
    if name.is_null() {
        return Ok(None);
    }
    let Some(name_str) = name.as_str() else {
        return Err(MiresError::Config(format!(
            "`{}` field `name` must be a string (override with `--name <PKG>`)",
            pkg_json_path.display()
        )));
    };
    Ok(Some(name_str.to_owned()))
}

fn sanitize_npm_package_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let unscoped = if let Some(rest) = trimmed.strip_prefix('@') {
        match rest.split_once('/') {
            Some((scope, pkg)) if !scope.is_empty() => pkg,
            _ => {
                return Err(MiresError::Cli(format!(
                    "invalid package name `{trimmed}` from `package.json` (override with `--name <PKG>`)"
                )));
            }
        }
    } else {
        trimmed
    };
    let normalized = unscoped.replace(['.', '~'], "-");
    crate::scaffold::validate_package_name(&normalized)
}

fn build_init_rust_lib_rs(react: bool, example: bool) -> (String, &'static str) {
    match (react, example) {
        (true, false) => (
            r#"#![forbid(unsafe_code)]

use mires_react::prelude::*;

pub fn format_count(count: i32) -> String {
    format!("Count: {count}")
}

#[component(export)]
pub fn Counter(initial: i32, on_change: Callback<i32>) -> Element {
    let (count, set_count) = use_state(move || initial);

    rsx! {
        <button
            type="button"
            on_click={move |_| {
                let next = count.get() + 1;
                set_count.set(next);
                on_change.emit(next);
            }}
        >
            {format_count(count.get())}
        </button>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_count_label() {
        assert_eq!(format_count(0), "Count: 0");
        assert_eq!(format_count(3), "Count: 3");
    }
}
"#
            .to_owned(),
            "created starter React `Counter` component",
        ),
        (true, true) => (
            r#"#![forbid(unsafe_code)]

use mires_react::prelude::*;

pub fn format_count(count: i32) -> String {
    if count == 1 {
        "Clicked 1 time".to_owned()
    } else {
        format!("Clicked {count} times")
    }
}

#[component(export)]
pub fn CounterCard(
    title: String,
    initial: i32,
    on_change: Callback<i32>,
    children: ReactNode,
) -> Element {
    let (count, set_count) = use_state(move || initial);
    let card_style = Style::new()
        .set("padding", "1.25rem")
        .set("borderRadius", "12px")
        .set("border", "1px solid #d0d7de")
        .set("maxWidth", "440px");

    rsx! {
        <section class="counter-card" style={card_style}>
            <h2>{title}</h2>
            <div class="card-body">{children}</div>
            <div class="card-actions">
                <button
                    type="button"
                    on_click={move |_| {
                        let next = count.get() + 1;
                        set_count.set(next);
                        on_change.emit(next);
                    }}
                >
                    {format_count(count.get())}
                </button>
                <button
                    type="button"
                    on_click={move |_| {
                        set_count.set(initial);
                        on_change.emit(initial);
                    }}
                >
                    "Reset"
                </button>
            </div>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_count_summary() {
        assert_eq!(format_count(0), "Clicked 0 times");
        assert_eq!(format_count(1), "Clicked 1 time");
        assert_eq!(format_count(4), "Clicked 4 times");
    }
}
"#
            .to_owned(),
            "created starter React `CounterCard` example",
        ),
        (false, false) => (
            r#"#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
pub fn greet(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        "Hello from Rust!".to_owned()
    } else {
        format!("Hello, {trimmed}!")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greets_user() {
        assert_eq!(greet("Mires"), "Hello, Mires!");
        assert_eq!(greet("   "), "Hello from Rust!");
    }
}
"#
            .to_owned(),
            "created starter `greet` export",
        ),
        (false, true) => (
            r#"#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Greeting {
    pub message: String,
    pub length: usize,
}

#[js_export]
pub fn greet(name: &str) -> Result<Greeting, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("name must not be empty".to_owned());
    }
    let message = format!("Hello, {trimmed}!");
    let length = message.chars().count();
    Ok(Greeting { message, length })
}

#[js_export(name = "mapNames")]
pub fn map_names(names: Vec<String>, format_name: JsCallback<(String,), String>) -> Vec<String> {
    names
        .into_iter()
        .map(|name| format_name.call((name,)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greets_valid_name() {
        let greeting = greet("Mires").expect("valid name should succeed");
        assert_eq!(greeting.message, "Hello, Mires!");
        assert_eq!(greeting.length, 13);
        assert!(greet("   ").is_err());
    }
}
"#
            .to_owned(),
            "created starter `greet` and `mapNames` example",
        ),
    }
}

fn canonicalize_or_lexical(path: &Path) -> PathBuf {
    let norm = normalize_lexical(path);
    if let Ok(canon) = fs::canonicalize(&norm) {
        return canon;
    }
    let mut tail = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return norm;
        };
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for part in tail.into_iter().rev() {
                canon.push(part);
            }
            return canon;
        }
        cur = parent;
    }
    norm
}

fn resolve_lexical_abs_with_cwd(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        normalize_lexical(path)
    } else {
        normalize_lexical(&cwd.join(path))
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

const SKIP_CHILD_JS_DIRS: &[&str] = &[
    "target",
    "src",
    "tests",
    "benches",
    "examples",
    "node_modules",
];

fn ancestors_up_to_git(start: &Path) -> Vec<&Path> {
    let mut dirs = Vec::new();
    for ancestor in start.ancestors() {
        dirs.push(ancestor);
        if ancestor.join(".git").exists() {
            break;
        }
    }
    dirs
}

fn parse_package_manager_field(raw: &str) -> Option<JsPackageManager> {
    let trimmed = raw.trim();
    if trimmed.starts_with("pnpm@") || trimmed == "pnpm" {
        Some(JsPackageManager::Pnpm)
    } else if trimmed.starts_with("yarn@") || trimmed == "yarn" {
        Some(JsPackageManager::Yarn)
    } else if trimmed.starts_with("bun@") || trimmed == "bun" {
        Some(JsPackageManager::Bun)
    } else if trimmed.starts_with("npm@") || trimmed == "npm" {
        Some(JsPackageManager::Npm)
    } else {
        None
    }
}

fn detect_js_package_manager(js_root: &Path) -> JsPackageManager {
    let search_dirs = ancestors_up_to_git(js_root);

    // 1. Explicit `package.json` `"packageManager"` field (nearest first, up to `.git`).
    for dir in &search_dirs {
        let pkg_path = dir.join("package.json");
        if !pkg_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&pkg_path) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if let Some(pm_str) = parsed
            .get("packageManager")
            .and_then(serde_json::Value::as_str)
        {
            if let Some(pm) = parse_package_manager_field(pm_str) {
                return pm;
            }
        }
    }

    // 2. Lockfiles (nearest first, up to `.git`).
    for dir in &search_dirs {
        if dir.join("pnpm-lock.yaml").is_file() {
            return JsPackageManager::Pnpm;
        }
        if dir.join("yarn.lock").is_file() {
            return JsPackageManager::Yarn;
        }
        if dir.join("bun.lock").is_file() || dir.join("bun.lockb").is_file() {
            return JsPackageManager::Bun;
        }
        if dir.join("package-lock.json").is_file() {
            return JsPackageManager::Npm;
        }
    }

    JsPackageManager::Npm
}

fn format_relative_crate_dir_posix(rel: &Path) -> String {
    let mut segs = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::ParentDir => segs.push("..".to_owned()),
            Component::Normal(s) => segs.push(s.to_string_lossy().into_owned()),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    if segs.is_empty() {
        ".".to_owned()
    } else if segs[0] == ".." {
        segs.join("/")
    } else {
        format!("./{}", segs.join("/"))
    }
}

fn compute_crate_dir_posix(js_root: &Path, abs_crate: &Path) -> String {
    if let Some(rel) = best_relative_path(js_root, abs_crate) {
        return format_relative_crate_dir_posix(&rel);
    }
    let raw = normalize_lexical(abs_crate).to_string_lossy().into_owned();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/")
}

fn format_relative_posix(rel: &Path) -> String {
    let mut segs = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::ParentDir => segs.push("..".to_owned()),
            Component::Normal(s) => segs.push(s.to_string_lossy().into_owned()),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    if segs.is_empty() {
        ".".to_owned()
    } else {
        segs.join("/")
    }
}

fn compute_js_dir_posix(abs_crate: &Path, js_root: &Path) -> Option<String> {
    if let Some(rel) = best_relative_path(abs_crate, js_root) {
        let formatted = format_relative_posix(&rel);
        return (formatted != ".").then_some(formatted);
    }
    let raw = normalize_lexical(js_root).to_string_lossy().into_owned();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    Some(stripped.replace('\\', "/"))
}

fn child_display_path(display_root: &Path, child_name: &str) -> PathBuf {
    if is_current_dir_path(display_root) {
        PathBuf::from(child_name)
    } else {
        display_root.join(child_name)
    }
}

const MONOREPO_JS_CONTAINERS: &[&str] = &["apps", "web", "packages"];

fn locate_js_project_root(
    abs_crate: &Path,
    display_root: &Path,
    crate_cargo_toml: &str,
    opts: &AddCliOptions,
    cwd: &Path,
) -> Result<JsProjectLocation> {
    if let Some(raw_js_dir) = &opts.js_dir {
        if raw_js_dir.as_os_str().is_empty() {
            return Err(MiresError::Cli(
                "`--js-dir` requires a non-empty directory path".to_owned(),
            ));
        }
        let js_abs = resolve_lexical_abs_with_cwd(raw_js_dir, cwd);
        if !js_abs.is_dir() {
            return Err(MiresError::Cli(format!(
                "JS project directory `{}` does not exist (no files were modified)",
                raw_js_dir.display()
            )));
        }
        let crate_dir_posix = compute_crate_dir_posix(&js_abs, abs_crate);
        return Ok(JsProjectLocation {
            js_root: js_abs,
            crate_dir_posix,
        });
    }

    // 1. Check `abs_crate` and its ancestors up to `.git`.
    for ancestor in ancestors_up_to_git(abs_crate) {
        if dir_has_js_project_markers(ancestor, opts) {
            let js_abs = ancestor.to_path_buf();
            let crate_dir_posix = compute_crate_dir_posix(&js_abs, abs_crate);
            return Ok(JsProjectLocation {
                js_root: js_abs,
                crate_dir_posix,
            });
        }
    }

    // 2. Scan immediate child directories of `abs_crate` in deterministic sorted order.
    let mut child_candidates: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Ok(entries) = fs::read_dir(abs_crate) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || SKIP_CHILD_JS_DIRS.contains(&name.as_str()) {
                continue;
            }
            if dir_has_js_project_markers(&path, opts) {
                child_candidates.insert(name, path);
            }
        }
    }

    match child_candidates.len() {
        0 => {}
        1 => {
            let (_, child_abs) = child_candidates
                .into_iter()
                .next()
                .expect("invariant: child_candidates has length 1");
            let crate_dir_posix = compute_crate_dir_posix(&child_abs, abs_crate);
            return Ok(JsProjectLocation {
                js_root: child_abs,
                crate_dir_posix,
            });
        }
        _ => {
            let formatted: Vec<String> = child_candidates
                .keys()
                .map(|name| {
                    let p = child_display_path(display_root, name);
                    format!("`{}`", p.display())
                })
                .collect();
            let first_name = child_candidates
                .keys()
                .next()
                .expect("invariant: child_candidates has length > 1");
            let first_path = child_display_path(display_root, first_name);
            return Err(MiresError::Config(format!(
                "multiple child JS projects found in `{}` ({}); pass `--js-dir <DIR>` to select one, for example `--js-dir {}` (no files were modified)",
                display_root.display(),
                formatted.join(", "),
                format_shell_path(&first_path),
            )));
        }
    }

    // 3. When no ancestor or child JS project exists, scan sibling/monorepo JS apps under an
    //    enclosing `.git` or Cargo `[workspace]` root (e.g. `apps/web` beside `crates/ui`).
    if let Some(repo_root) = find_enclosing_monorepo_root(abs_crate, crate_cargo_toml) {
        let sibling_candidates = discover_monorepo_js_projects(&repo_root, abs_crate, opts);
        match sibling_candidates.len() {
            0 => {}
            1 => {
                let (_, js_abs) = sibling_candidates
                    .into_iter()
                    .next()
                    .expect("invariant: sibling_candidates has length 1");
                let crate_dir_posix = compute_crate_dir_posix(&js_abs, abs_crate);
                return Ok(JsProjectLocation {
                    js_root: js_abs,
                    crate_dir_posix,
                });
            }
            _ => {
                let display_paths: Vec<PathBuf> = sibling_candidates
                    .values()
                    .map(|p| display_js_root(p, cwd, false))
                    .collect();
                let formatted: Vec<String> = display_paths
                    .iter()
                    .map(|p| format!("`{}`", p.display()))
                    .collect();
                let first_path = display_paths
                    .first()
                    .expect("invariant: sibling_candidates has length > 1");
                return Err(MiresError::Config(format!(
                    "multiple sibling JS projects found in `{}` ({}); pass `--js-dir <DIR>` to select one, for example `--js-dir {}` (no files were modified)",
                    repo_root.display(),
                    formatted.join(", "),
                    format_shell_path(first_path),
                )));
            }
        }
    }

    Ok(JsProjectLocation {
        js_root: abs_crate.to_path_buf(),
        crate_dir_posix: ".".to_owned(),
    })
}

fn find_enclosing_monorepo_root(abs_crate: &Path, crate_cargo_toml: &str) -> Option<PathBuf> {
    if abs_crate.join(".git").exists() {
        return None;
    }
    if let Some(git_root) = ancestors_up_to_git(abs_crate)
        .into_iter()
        .skip(1)
        .find(|anc| anc.join(".git").exists())
    {
        return Some(git_root.to_path_buf());
    }
    find_enclosing_workspace_root(abs_crate, crate_cargo_toml).map(|(ws_root, _)| ws_root)
}

fn discover_monorepo_js_projects(
    repo_root: &Path,
    abs_crate: &Path,
    opts: &AddCliOptions,
) -> BTreeMap<String, PathBuf> {
    let mut candidates = BTreeMap::new();
    let Ok(entries) = fs::read_dir(repo_root) else {
        return candidates;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || SKIP_CHILD_JS_DIRS.contains(&name.as_str()) {
            continue;
        }
        let is_crate_or_ancestor = abs_crate.starts_with(&path);
        if !is_crate_or_ancestor && dir_has_js_project_markers(&path, opts) {
            candidates.insert(name, path);
            continue;
        }
        if MONOREPO_JS_CONTAINERS.contains(&name.as_str()) {
            let Ok(sub_entries) = fs::read_dir(&path) else {
                continue;
            };
            for sub in sub_entries.flatten() {
                let sub_path = sub.path();
                if !sub_path.is_dir() {
                    continue;
                }
                let sub_name = sub.file_name().to_string_lossy().into_owned();
                if sub_name.starts_with('.')
                    || SKIP_CHILD_JS_DIRS.contains(&sub_name.as_str())
                    || abs_crate.starts_with(&sub_path)
                {
                    continue;
                }
                if dir_has_js_project_markers(&sub_path, opts) {
                    candidates.insert(format!("{name}/{sub_name}"), sub_path);
                }
            }
        }
    }
    candidates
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

fn display_js_root(js_root: &Path, cwd: &Path, prefer_abs: bool) -> PathBuf {
    let norm_js = normalize_lexical(js_root);
    let norm_cwd = normalize_lexical(cwd);
    if norm_js == norm_cwd {
        return PathBuf::from(".");
    }
    if let Some(rel) = relative_if_ancestor_or_descendant(&norm_cwd, &norm_js) {
        return rel;
    }
    let canon_js = canonicalize_or_lexical(&norm_js);
    let canon_cwd = canonicalize_or_lexical(&norm_cwd);
    if canon_js == canon_cwd {
        return PathBuf::from(".");
    }
    if let Some(rel) = relative_if_ancestor_or_descendant(&canon_cwd, &canon_js) {
        return rel;
    }
    if !prefer_abs {
        if let Some(rel) = best_relative_path(&norm_cwd, &norm_js) {
            return rel;
        }
    }
    norm_js
}

fn best_relative_path(from: &Path, to: &Path) -> Option<PathBuf> {
    let norm_from = normalize_lexical(from);
    let norm_to = normalize_lexical(to);
    if norm_from == norm_to {
        return Some(PathBuf::from("."));
    }
    if let Some(rel) = relative_if_ancestor_or_descendant(&norm_from, &norm_to) {
        return Some(rel);
    }
    let canon_from = canonicalize_or_lexical(&norm_from);
    let canon_to = canonicalize_or_lexical(&norm_to);
    if canon_from == canon_to {
        return Some(PathBuf::from("."));
    }
    if let Some(rel) = relative_if_ancestor_or_descendant(&canon_from, &canon_to) {
        return Some(rel);
    }
    let lex = relative_path_between(&norm_from, &norm_to);
    let canon = relative_path_between(&canon_from, &canon_to);
    match (lex, canon) {
        (Some(l), Some(c)) => {
            if c.components().count() < l.components().count() {
                Some(c)
            } else {
                Some(l)
            }
        }
        (Some(l), None) => Some(l),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

fn relative_if_ancestor_or_descendant(from: &Path, to: &Path) -> Option<PathBuf> {
    if let Ok(rel) = to.strip_prefix(from) {
        return Some(if rel.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            rel.to_path_buf()
        });
    }
    if let Ok(up) = from.strip_prefix(to) {
        let mut rel = PathBuf::new();
        for comp in up.components() {
            if matches!(comp, Component::Normal(_)) {
                rel.push(Component::ParentDir);
            }
        }
        return Some(if rel.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            rel
        });
    }
    None
}

fn relative_path_between(from: &Path, to: &Path) -> Option<PathBuf> {
    let from_comps: Vec<Component<'_>> = from.components().collect();
    let to_comps: Vec<Component<'_>> = to.components().collect();
    let common = from_comps
        .iter()
        .zip(to_comps.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if common == 0 {
        return None;
    }
    if from_comps[common..]
        .iter()
        .chain(to_comps[common..].iter())
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return None;
    }
    let mut rel = PathBuf::new();
    for _ in &from_comps[common..] {
        rel.push(Component::ParentDir);
    }
    for comp in &to_comps[common..] {
        rel.push(comp.as_os_str());
    }
    Some(if rel.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        rel
    })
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
