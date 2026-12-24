//! `cargo mires add`: safely integrate Mires into an existing Rust and/or JS bundler project.

mod cargo_toml;
mod js_lexer;
mod js_patch;
mod js_project;
mod ordered_json;
mod toml_doc;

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
    validate_cargo_toml, workspace_excludes_rel_path, CargoJsDirPatch, CargoPatchOptions,
    GitignoreRequirements,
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
    let js_run_cmd = if opts.vite || opts.nextjs {
        Some(report.js_package_manager.run_script_cmd("dev"))
    } else if opts.esbuild {
        Some("node build.mjs".to_owned())
    } else {
        None
    };
    if let Some(run_cmd) = js_run_cmd {
        let install_cmd = report.js_package_manager.install_cmd().to_owned();
        if let Some(js_dir) = report
            .js_root
            .as_deref()
            .filter(|dir| !is_current_dir_path(dir))
        {
            return vec![
                format!("cargo mires types{target}"),
                format!("cd {}", format_shell_path(js_dir)),
                install_cmd,
                run_cmd,
            ];
        }
        return vec![install_cmd, format!("cargo mires types{target}"), run_cmd];
    }
    vec![
        format!("cargo test{target}"),
        format!("cargo mires test{target}"),
        format!("cargo mires build{target} --release --npm"),
    ]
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
    let display_root = if opts.path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        opts.path.clone()
    };
    let fs_root = resolve_lexical_abs_with_cwd(&display_root, cwd);
    if !fs_root.is_dir() {
        return Err(MiresError::Cli(format!(
            "directory `{}` does not exist (use `cargo mires new` to create a new project)",
            display_root.display()
        )));
    }

    let cargo_toml_path = fs_root.join("Cargo.toml");
    if !cargo_toml_path.is_file() {
        return Err(MiresError::Config(format!(
            "no `Cargo.toml` found in `{}` (run `cargo init --lib` or `cargo mires new` first)",
            display_root.display()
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
    validate_cargo_toml(&old_cargo)?;
    if has_toml_table(&old_cargo, &["workspace"]) && !has_toml_table(&old_cargo, &["package"]) {
        let members = crate::metadata::workspace_member_dirs(&cargo_toml_path);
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
        return Err(MiresError::Config(format!(
            "`Cargo.toml` is a virtual workspace root without `[package]`. {hint}"
        )));
    }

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
        (None, _) => CargoJsDirPatch::Keep,
        (Some(_), None) => CargoJsDirPatch::Colocated,
        (Some(_), Some(rel)) => CargoJsDirPatch::Set(rel),
    };

    let has_src_lib = fs_root.join("src").join("lib.rs").is_file();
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

    if display_root != fs_root {
        for action in &mut actions {
            if let Ok(rel) = action.path.strip_prefix(&fs_root) {
                action.path = display_root.join(rel);
            }
        }
    }

    let has_existing_exports = crate_has_mires_exports(&fs_root);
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
                    if workspace_excludes_rel_path(&text, &rel_posix) {
                        return None;
                    }
                    return Some((ancestor.to_path_buf(), text));
                }
            }
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    None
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

fn canonicalize_or_lexical(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical(path))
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
