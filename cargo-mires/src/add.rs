//! `cargo mires add`: safely integrate Mires into an existing Rust and/or JS bundler project.

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::cli::AddCliOptions;
use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

const CHECK_CFG_LINE: &str = "unexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }";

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
    if opts.vite || opts.nextjs {
        println!("  npm install");
        println!("  cargo mires types");
        println!("  npm run dev");
    } else if opts.esbuild {
        println!("  npm install");
        println!("  cargo mires types");
        println!("  node build.mjs");
    } else {
        println!("  cargo test");
        println!("  cargo mires test");
        println!("  cargo mires build --release --npm");
    }

    Ok(())
}

struct PlannedWrite {
    path: PathBuf,
    content: String,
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

    let has_src_lib = root.join("src").join("lib.rs").is_file();
    let (new_cargo, cargo_notes) = patch_cargo_toml(&old_cargo, &deps, opts.react, has_src_lib);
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

    // 3. Plan `.gitignore` update with `mires-env.d.ts` (in JS project root when present, else crate root).
    let gitignore_dir = js_location
        .as_ref()
        .map_or(root.as_path(), |loc| loc.js_root.as_path());
    plan_gitignore_update(gitignore_dir, &mut actions, &mut planned_writes)?;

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
        actions,
        has_existing_exports,
    })
}

struct JsProjectLocation {
    js_root: PathBuf,
    crate_dir_posix: String,
}

fn locate_js_project_root(crate_root: &Path, opts: &AddCliOptions) -> Result<JsProjectLocation> {
    let abs_crate = if crate_root.is_absolute() {
        normalize_lexical(crate_root)
    } else {
        let cwd =
            env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
        normalize_lexical(&cwd.join(crate_root))
    };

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
            let mut segs = Vec::new();
            for comp in rel.components() {
                if let Component::Normal(s) = comp {
                    segs.push(s.to_string_lossy().into_owned());
                }
            }
            let crate_dir_posix = if segs.is_empty() {
                ".".to_owned()
            } else {
                format!("./{}", segs.join("/"))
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

fn patch_cargo_toml(
    raw: &str,
    deps: &DependencySpecs,
    include_react: bool,
    has_src_lib: bool,
) -> (String, Vec<String>) {
    let mut content = raw.to_owned();
    let mut notes = Vec::new();

    if has_src_lib {
        if let Some((updated, note)) = ensure_lib_cdylib_crate_type(&content) {
            content = updated;
            notes.push(note);
        }
    }

    let mut needed_deps: Vec<(&str, &str)> = vec![("mires", deps.mires.as_str())];
    if include_react {
        needed_deps.push(("mires-react", deps.mires_react.as_str()));
        needed_deps.push(("mires-web", deps.mires_web.as_str()));
    }

    let mut missing_deps = Vec::new();
    for (name, spec) in needed_deps {
        if !toml_has_dependency(&content, name) {
            missing_deps.push(format!("{name} = {spec}"));
            notes.push(format!("added `{name}`"));
        }
    }
    if !missing_deps.is_empty() {
        content =
            insert_into_toml_table(&content, &["dependencies"], "[dependencies]", &missing_deps);
    }

    if let Some((updated, note)) = ensure_unexpected_cfgs_lint(&content) {
        content = updated;
        notes.push(note);
    }

    if !has_toml_table(&content, &["package", "metadata", "mires"]) {
        if !content.ends_with('\n') {
            content.push('\n');
        }
        content.push_str("\n[package.metadata.mires]\nformat = \"esm\"\ndts = true\n");
        notes.push("added `[package.metadata.mires]`".to_owned());
    }

    (content, notes)
}

fn ensure_lib_cdylib_crate_type(content: &str) -> Option<(String, String)> {
    let lines: Vec<&str> = content.lines().collect();
    if let Some((start, end)) = find_toml_table_range(&lines, &["lib"]) {
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "crate-type" || lhs == "crate_type" {
                    if rhs.contains("\"cdylib\"") || rhs.contains("'cdylib'") {
                        return None;
                    }
                    // Single-line array: inject `"cdylib"` cleanly.
                    if let Some(open) = line.find('[') {
                        let insert_at = open + 1;
                        let rest_trimmed = line[insert_at..].trim_start();
                        let updated_line = if rest_trimmed.starts_with(']') {
                            format!("{}\"cdylib\"{}", &line[..insert_at], &line[insert_at..])
                        } else {
                            format!("{}\"cdylib\", {}", &line[..insert_at], &line[insert_at..])
                        };
                        let mut out_lines: Vec<String> =
                            lines.iter().map(|l| (*l).to_owned()).collect();
                        out_lines[idx] = updated_line;
                        return Some((
                            rejoin_lines(&out_lines, content.ends_with('\n')),
                            "added `\"cdylib\"` to `[lib].crate-type`".to_owned(),
                        ));
                    }
                    return None;
                }
            }
        }
        let updated = insert_into_toml_table(
            content,
            &["lib"],
            "[lib]",
            &["crate-type = [\"cdylib\", \"rlib\"]".to_owned()],
        );
        return Some((
            updated,
            "added `crate-type = [\"cdylib\", \"rlib\"]` to `[lib]`".to_owned(),
        ));
    }

    let updated = insert_into_toml_table(
        content,
        &["lib"],
        "[lib]",
        &["crate-type = [\"cdylib\", \"rlib\"]".to_owned()],
    );
    Some((
        updated,
        "added `[lib]` `crate-type = [\"cdylib\", \"rlib\"]`".to_owned(),
    ))
}

fn ensure_unexpected_cfgs_lint(content: &str) -> Option<(String, String)> {
    // Respect workspace-inherited lints (`[lints]\nworkspace = true` or `lints.workspace = true`).
    let lines: Vec<&str> = content.lines().collect();
    if let Some((start, end)) = find_toml_table_range(&lines, &["lints"]) {
        for line in lines.iter().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "workspace" && rhs.trim() == "true" {
                    return None;
                }
                if lhs == "rust.unexpected_cfgs" && rhs.contains("cfg(mires)") {
                    return None;
                }
            }
        }
    }

    if has_toml_table(content, &["lints", "rust", "unexpected_cfgs"]) {
        return None;
    }

    if let Some((start, end)) = find_toml_table_range(&lines, &["lints", "rust"]) {
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let stripped = strip_toml_comment(line).trim();
            if let Some((lhs, rhs)) = split_toml_key_value(stripped) {
                if lhs == "unexpected_cfgs" {
                    if rhs.contains("cfg(mires)") {
                        return None;
                    }
                    if let Some(check_cfg_pos) = line.find("check-cfg") {
                        if let Some(rel_open) = line[check_cfg_pos..].find('[') {
                            let insert_at = check_cfg_pos + rel_open + 1;
                            let rest_trimmed = line[insert_at..].trim_start();
                            let updated_line = if rest_trimmed.starts_with(']') {
                                format!("{}'cfg(mires)'{}", &line[..insert_at], &line[insert_at..])
                            } else {
                                format!(
                                    "{}'cfg(mires)', {}",
                                    &line[..insert_at],
                                    &line[insert_at..]
                                )
                            };
                            let mut out_lines: Vec<String> =
                                lines.iter().map(|l| (*l).to_owned()).collect();
                            out_lines[idx] = updated_line;
                            return Some((
                                rejoin_lines(&out_lines, content.ends_with('\n')),
                                "added `cfg(mires)` to `[lints.rust]`".to_owned(),
                            ));
                        }
                    }
                    return None;
                }
            }
        }
        let updated = insert_into_toml_table(
            content,
            &["lints", "rust"],
            "[lints.rust]",
            &[CHECK_CFG_LINE.to_owned()],
        );
        return Some((updated, "added `cfg(mires)` to `[lints.rust]`".to_owned()));
    }

    let updated = insert_into_toml_table(
        content,
        &["lints", "rust"],
        "[lints.rust]",
        &[CHECK_CFG_LINE.to_owned()],
    );
    Some((updated, "added `[lints.rust]` `cfg(mires)`".to_owned()))
}

/// Strip `# ...` comments from a single TOML line while respecting single- and double-quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => {
                in_double = !in_double;
            }
            b'\'' if !in_double => {
                in_single = !in_single;
            }
            b'#' if !in_single && !in_double => {
                return &line[..i];
            }
            _ => {}
        }
        i += 1;
    }
    line
}

/// Parse a TOML `[table.header]` (skipping `[[array_of_tables]]`) into normalized path segments.
fn parse_toml_table_header(stripped: &str) -> Option<Vec<String>> {
    let trimmed = stripped.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    if trimmed.starts_with("[[") {
        return None;
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    parse_toml_dotted_key(inner)
}

fn parse_toml_dotted_key(raw: &str) -> Option<Vec<String>> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut parts = Vec::new();
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let seg = if bytes[i] == b'"' {
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    buf.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                buf.push(bytes[i] as char);
                i += 1;
            }
            if !closed {
                return None;
            }
            buf
        } else if bytes[i] == b'\'' {
            i += 1;
            let start = i;
            while i < len && bytes[i] != b'\'' {
                i += 1;
            }
            if i >= len {
                return None;
            }
            let s = raw[start..i].to_owned();
            i += 1;
            s
        } else {
            let start = i;
            while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'.' {
                i += 1;
            }
            raw[start..i].to_owned()
        };
        if seg.is_empty() {
            return None;
        }
        parts.push(seg);
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < len {
            if bytes[i] == b'.' {
                i += 1;
            } else {
                return None;
            }
        }
    }
    (!parts.is_empty()).then_some(parts)
}

/// Split `key = value` outside quoted keys (so `target.'cfg(mires)' = ...` splits cleanly).
fn split_toml_key_value(stripped: &str) -> Option<(&str, &str)> {
    let bytes = stripped.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'=' if !in_single && !in_double => {
                return Some((stripped[..i].trim(), stripped[i + 1..].trim()));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn has_toml_table(content: &str, expected: &[&str]) -> bool {
    content.lines().any(|line| {
        let stripped = strip_toml_comment(line);
        parse_toml_table_header(stripped).is_some_and(|segs| {
            segs.len() == expected.len() && segs.iter().zip(expected).all(|(a, b)| a == b)
        })
    })
}

fn is_toml_any_header(stripped: &str) -> bool {
    let trimmed = stripped.trim();
    trimmed.starts_with('[') && trimmed.ends_with(']')
}

fn find_toml_table_range(lines: &[&str], expected: &[&str]) -> Option<(usize, usize)> {
    let mut start = None;
    for (idx, line) in lines.iter().enumerate() {
        let stripped = strip_toml_comment(line);
        if is_toml_any_header(stripped) {
            if let Some(segs) = parse_toml_table_header(stripped) {
                if segs.len() == expected.len() && segs.iter().zip(expected).all(|(a, b)| a == b) {
                    start = Some(idx);
                    continue;
                }
            }
            if let Some(s) = start {
                return Some((s, idx));
            }
        }
    }
    start.map(|s| (s, lines.len()))
}

/// Returns `true` if `dep_name` is already declared in `[dependencies]`, `[dependencies.<name>]`,
/// `[target.<cfg>.dependencies]`, or `[target.<cfg>.dependencies.<name>]`.
fn toml_has_dependency(content: &str, dep_name: &str) -> bool {
    let mut in_dep_table = false;
    for line in content.lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if is_toml_any_header(stripped) {
            in_dep_table = false;
            if let Some(segs) = parse_toml_table_header(stripped) {
                let s: Vec<&str> = segs.iter().map(String::as_str).collect();
                match s.as_slice() {
                    ["dependencies"] => in_dep_table = true,
                    ["dependencies", name] if *name == dep_name => return true,
                    ["target", _, "dependencies"] => in_dep_table = true,
                    ["target", _, "dependencies", name] if *name == dep_name => return true,
                    _ => {}
                }
            }
            continue;
        }
        if in_dep_table {
            if let Some((lhs, _)) = split_toml_key_value(stripped) {
                if let Some(keys) = parse_toml_dotted_key(lhs) {
                    if keys.first().map(String::as_str) == Some(dep_name) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn insert_into_toml_table(
    content: &str,
    expected_path: &[&str],
    header_literal: &str,
    entries: &[String],
) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let Some((start, end)) = find_toml_table_range(&lines, expected_path) else {
        let mut out = content.to_owned();
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        out.push_str(header_literal);
        out.push('\n');
        for entry in entries {
            out.push_str(entry);
            out.push('\n');
        }
        return out;
    };

    // Insert right after the last non-blank line inside the existing section.
    let mut insert_at = start + 1;
    for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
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
    rejoin_lines(&out_lines, content.ends_with('\n'))
}

fn rejoin_lines(lines: &[String], had_trailing_newline: bool) -> String {
    let mut joined = lines.join("\n");
    if had_trailing_newline || !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn plan_gitignore_update(
    dir: &Path,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let gitignore_path = dir.join(".gitignore");
    if gitignore_path.is_file() {
        let raw = fs::read_to_string(&gitignore_path).map_err(|err| {
            io_err(
                format!("failed to read `{}`", gitignore_path.display()),
                err,
            )
        })?;
        let already_ignored = raw.lines().any(|line| {
            let trimmed = line.trim();
            !trimmed.starts_with('#') && trimmed.contains("mires-env.d.ts")
        });
        if already_ignored {
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Unchanged,
                summary: "already ignores `mires-env.d.ts`".to_owned(),
            });
        } else {
            let mut updated = raw;
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str("mires-env.d.ts\n");
            planned_writes.push(PlannedWrite {
                path: gitignore_path.clone(),
                content: updated,
            });
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Modified,
                summary: "added `mires-env.d.ts`".to_owned(),
            });
        }
    } else {
        planned_writes.push(PlannedWrite {
            path: gitignore_path.clone(),
            content: "mires-env.d.ts\n".to_owned(),
        });
        actions.push(AddAction {
            path: gitignore_path,
            status: ActionStatus::Created,
            summary: "created `.gitignore` with `mires-env.d.ts`".to_owned(),
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ViteReact {
    None,
    Plugin,
    Swc,
    Router,
}

fn plan_package_json_update(
    location: &JsProjectLocation,
    deps: &DependencySpecs,
    opts: &AddCliOptions,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<ViteReact> {
    let js_root = &location.js_root;
    let mut vite_react = if opts.react && opts.vite {
        ViteReact::Plugin
    } else {
        ViteReact::None
    };
    let pkg_json_path = js_root.join("package.json");
    if !pkg_json_path.is_file() {
        return Ok(vite_react);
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

    let has_dep_anywhere = |map: &serde_json::Map<String, serde_json::Value>, name: &str| {
        ["dependencies", "devDependencies", "peerDependencies"]
            .into_iter()
            .any(|sec| map.get(sec).and_then(|d| d.get(name)).is_some())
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
    let has_react = has_dep_anywhere(obj, "react");
    let has_react_dom = has_dep_anywhere(obj, "react-dom");
    let has_esbuild = has_dep_anywhere(obj, "esbuild");
    let has_vite_react = has_dep_anywhere(obj, "@vitejs/plugin-react")
        || has_dep_anywhere(obj, "@vitejs/plugin-react-swc");

    if opts.react {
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
        if !has_react || !has_react_dom {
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
    }

    let need_dev_section = !has_unplugin
        || (vite_react == ViteReact::Plugin && !has_vite_react)
        || (opts.esbuild && !has_esbuild);
    if need_dev_section {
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

    if let Some(scripts) = obj
        .get_mut("scripts")
        .and_then(serde_json::Value::as_object_mut)
    {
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
            let dir = &location.crate_dir_posix;
            let manifest = if dir == "." {
                String::new()
            } else if dir
                .chars()
                .all(|c| c.is_alphanumeric() || "./_- ".contains(c))
            {
                format!(" --manifest-path \"{dir}/Cargo.toml\"")
            } else {
                return Err(MiresError::Config(format!("cannot safely quote `{dir}` in {key} script, add `cargo mires types` manually before tsc")));
            };
            command.insert_str(0, &format!("cargo mires types{manifest} && "));
            notes.push(format!("generate Mires declarations before `{key}`"));
        }
    }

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

fn script_runs_typecheck_cli(command: &str) -> bool {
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

fn find_existing_vite_config(dir: &Path) -> Option<PathBuf> {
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

fn find_existing_next_config(dir: &Path) -> Option<PathBuf> {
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

fn find_existing_esbuild_config(dir: &Path) -> Option<PathBuf> {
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

fn plan_vite_config_update(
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

fn plan_nextjs_config_update(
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

fn plan_esbuild_config_update(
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

/// Find byte offset right after leading BOM, shebang, `/// <reference ... />`, header comments,
/// and `'use strict'` directives so inserted ESM `import` lines stay valid TypeScript/JS.
fn find_esm_import_insert_offset(raw: &str) -> usize {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    // UTF-8 BOM
    if bytes.starts_with(b"\xef\xbb\xbf") {
        pos = 3;
    }
    // Shebang
    if bytes[pos..].starts_with(b"#!") {
        pos = advance_past_line(bytes, pos);
    }

    loop {
        let before = pos;
        // Skip horizontal whitespace and empty lines.
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= len {
            return before;
        }
        // Single-line comment (including `/// <reference ... />` triple-slash directives).
        if bytes[pos] == b'/' && pos + 1 < len && bytes[pos + 1] == b'/' {
            pos = advance_past_line(bytes, pos);
            continue;
        }
        // Block comment.
        if bytes[pos] == b'/' && pos + 1 < len && bytes[pos + 1] == b'*' {
            if let Some(end) = skip_block_comment(bytes, pos) {
                pos = end;
                if pos < len && bytes[pos] == b'\r' {
                    pos += 1;
                }
                if pos < len && bytes[pos] == b'\n' {
                    pos += 1;
                }
                continue;
            }
            return before;
        }
        // Directive prologue (`"use strict";` / `'use strict';`).
        if bytes[pos..].starts_with(b"\"use strict\"") || bytes[pos..].starts_with(b"'use strict'")
        {
            pos = advance_past_line(bytes, pos);
            continue;
        }
        return before;
    }
}

fn advance_past_line(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += 1;
    }
    if pos < bytes.len() && bytes[pos] == b'\n' {
        pos += 1;
    }
    pos
}

fn insert_esm_imports(raw: &str, imports: &[&str]) -> (String, usize) {
    let offset = find_esm_import_insert_offset(raw);
    let mut block = String::new();
    for imp in imports {
        block.push_str(imp);
        block.push('\n');
    }
    let mut out = String::with_capacity(raw.len() + block.len());
    out.push_str(&raw[..offset]);
    out.push_str(&block);
    out.push_str(&raw[offset..]);
    (out, block.len())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PluginsConfigKind {
    Vite,
    Esbuild,
}

fn patch_plugins_array_config(
    raw: &str,
    kind: PluginsConfigKind,
    imports: &[&str],
    entries: &[&str],
) -> Option<String> {
    let bracket_pos = match kind {
        PluginsConfigKind::Vite => find_vite_plugins_array_open(raw)?,
        PluginsConfigKind::Esbuild => find_esbuild_plugins_array_open(raw)?,
    };
    let (with_imports, shift) = insert_esm_imports(raw, imports);
    let insert_pos = bracket_pos + shift + 1;

    let mut out = String::with_capacity(with_imports.len() + 128);
    out.push_str(&with_imports[..insert_pos]);
    for entry in entries {
        out.push('\n');
        out.push_str("    ");
        out.push_str(entry);
        out.push(',');
    }
    out.push_str(&with_imports[insert_pos..]);
    Some(out)
}

#[cfg(test)]
fn patch_vite_config(raw: &str, plugin_call: &str) -> Option<String> {
    patch_plugins_array_config(
        raw,
        PluginsConfigKind::Vite,
        &["import { miresVitePlugin } from \"unplugin-mires/vite\";"],
        &[plugin_call],
    )
}

fn patch_nextjs_config(
    raw: &str,
    crate_dir: &str,
    deps: &DependencySpecs,
    typescript: bool,
) -> Option<String> {
    let (export_pos, expr_start) = find_export_default_span(raw)?;
    let tail = raw[expr_start..].trim();
    let expr = tail.strip_suffix(';').unwrap_or(tail).trim();
    if expr.is_empty() || js_contains_code_token(raw, "miresNextConfig") {
        return None;
    }

    let mut rewritten = raw[..export_pos].to_owned();
    rewritten.push_str(&deps.nextjs_config(crate_dir, expr, typescript));
    Some(rewritten)
}

/// Find `(export_start, default_end)` byte offsets of top-level `export default` outside comments
/// and strings.
fn find_export_default_span(raw: &str) -> Option<(usize, usize)> {
    let b = raw.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    let mut depth = 0usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
            }
            b'{' | b'(' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b')' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                if depth == 0 && &b[start..i] == b"export" {
                    let after_ws = skip_ws_and_comments(b, i)?;
                    if starts_with_keyword(b, after_ws, b"default") {
                        return Some((start, after_ws + b"default".len()));
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

/// Checks whether a literal code pattern (e.g. `module.exports`, `require(`, `react(`) occurs
/// outside comments and string/template literals.
fn js_contains_code_token(raw: &str, needle: &str) -> bool {
    let b = raw.as_bytes();
    let needle_bytes = needle.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                let Some(end) = skip_block_comment(b, i) else {
                    return false;
                };
                i = end;
            }
            b'\'' | b'"' => {
                let q = b[i];
                let Some(end) = skip_quoted(b, i + 1, q) else {
                    return false;
                };
                i = end;
            }
            b'`' => {
                let Some(end) = skip_template(b, i + 1) else {
                    return false;
                };
                i = end;
            }
            _ => {
                if b[i..].starts_with(needle_bytes) {
                    let prev_ok = i == 0 || !is_js_ident_continue(b[i - 1]);
                    if prev_ok {
                        return true;
                    }
                }
                i += 1;
            }
        }
    }
    false
}

/// Locates the `[` byte index of the top-level `plugins: [...]` property inside the exported Vite
/// config object literal (`export default { ... }`, `defineConfig({ ... })`, arrow/function
/// wrappers, or an unambiguous top-level binding `export default config`).
///
/// Only matches `plugins` at depth 1 of the exported config object so nested `plugins` arrays
/// (such as `build.rollupOptions.plugins`) and unrelated bindings are never mutated.
fn find_vite_plugins_array_open(raw: &str) -> Option<usize> {
    let b = raw.as_bytes();
    let (_, expr_start) = find_export_default_span(raw)?;
    let obj_brace = resolve_config_object_brace(b, expr_start, true, 3)?;
    find_plugins_array_in_object_literal(b, obj_brace)
}

/// Locates the `[` byte index of the top-level `plugins: [...]` property inside an esbuild
/// `build({ ... })` / `buildSync({ ... })` / `context({ ... })` options object literal (falling
/// back to an `export default { ... }` config object for `esbuild.config.*`).
fn find_esbuild_plugins_array_open(raw: &str) -> Option<usize> {
    let b = raw.as_bytes();
    let len = b.len();
    let mut i = skip_bom(b);
    let mut prev_word_was_function = false;
    let mut matches = Vec::new();

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_word_was_function = false;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_word_was_function = false;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if !prev_word_was_function && matches!(ident, b"build" | b"buildSync" | b"context")
                {
                    let after = skip_ws_and_comments(b, i)?;
                    if b.get(after).copied() == Some(b'(') {
                        let arg_start = skip_ws_and_comments(b, after + 1)?;
                        if let Some(obj_brace) = resolve_config_object_brace(b, arg_start, false, 3)
                        {
                            if let Some(open) = find_plugins_array_in_object_literal(b, obj_brace) {
                                matches.push(open);
                            }
                        }
                    }
                }
                prev_word_was_function = ident == b"function";
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            _ => {
                prev_word_was_function = false;
                i += 1;
            }
        }
    }

    match matches.as_slice() {
        [single] => Some(*single),
        [] => find_vite_plugins_array_open(raw),
        _ => None,
    }
}

/// Resolves an expression starting at `expr_start` to the `{` byte index of its config object
/// literal, unwrapping parentheses, TypeScript angle-bracket casts, optional `defineConfig(...)`
/// and function/arrow wrappers (when `allow_vite_wrappers` is `true`), and unambiguous top-level
/// variable bindings.
fn resolve_config_object_brace(
    b: &[u8],
    expr_start: usize,
    allow_vite_wrappers: bool,
    mut ident_fuel: usize,
) -> Option<usize> {
    let mut i = expr_start;
    for _ in 0..16 {
        i = skip_ws_and_comments(b, i)?;
        let cur = *b.get(i)?;
        if cur == b'{' {
            return Some(i);
        }
        if cur == b'<' {
            i = skip_ts_angle_type(b, i)?;
            continue;
        }
        if cur == b'(' {
            let close = find_matching_delim(b, i, b'(', b')')?;
            let after = skip_ws_and_comments(b, close + 1)?;
            if allow_vite_wrappers {
                if let Some(arrow_end) = match_arrow_after_params(b, after) {
                    let body = skip_ws_and_comments(b, arrow_end)?;
                    if b.get(body).copied() == Some(b'{') {
                        let ret_expr = find_unique_return_expr_in_block(b, body)?;
                        i = ret_expr;
                        continue;
                    }
                    i = body;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if is_js_ident_start(cur) {
            let ident_end = advance_js_ident(b, i);
            let ident = &b[i..ident_end];
            if allow_vite_wrappers && ident == b"async" {
                i = ident_end;
                continue;
            }
            if allow_vite_wrappers && ident == b"function" {
                let body_brace = find_function_body_brace(b, ident_end)?;
                i = find_unique_return_expr_in_block(b, body_brace)?;
                continue;
            }
            let after = skip_ws_and_comments(b, ident_end)?;
            if allow_vite_wrappers && b[after..].starts_with(b"=>") {
                let body = skip_ws_and_comments(b, after + 2)?;
                if b.get(body).copied() == Some(b'{') {
                    i = find_unique_return_expr_in_block(b, body)?;
                    continue;
                }
                i = body;
                continue;
            }
            // Optional member chain (e.g. `vite.defineConfig(...)`).
            let mut last_ident = ident;
            let mut chain_end = after;
            let mut has_member_chain = false;
            while b.get(chain_end).copied() == Some(b'.') {
                has_member_chain = true;
                let next = skip_ws_and_comments(b, chain_end + 1)?;
                if !b.get(next).copied().is_some_and(is_js_ident_start) {
                    return None;
                }
                let next_end = advance_js_ident(b, next);
                last_ident = &b[next..next_end];
                chain_end = skip_ws_and_comments(b, next_end)?;
            }
            if allow_vite_wrappers
                && last_ident == b"defineConfig"
                && b.get(chain_end).copied() == Some(b'(')
            {
                i = chain_end + 1;
                continue;
            }
            if !has_member_chain && is_expr_terminator(b, after) {
                ident_fuel = ident_fuel.checked_sub(1)?;
                i = find_unique_top_level_binding_rhs(b, ident)?;
                continue;
            }
            return None;
        }
        return None;
    }
    None
}

/// Matches `=>` or `: <ReturnType> =>` immediately after a function/arrow parameter list `)`,
/// returning the byte index right after `=>`.
fn match_arrow_after_params(b: &[u8], start: usize) -> Option<usize> {
    if b[start..].starts_with(b"=>") {
        return Some(start + 2);
    }
    if b.get(start).copied() != Some(b':') {
        return None;
    }
    let len = b.len();
    let mut i = start + 1;
    let mut delim_depth = 0usize;
    let mut angle_depth = 0usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < len && b[i + 1] == b'>' => {
                if delim_depth == 0 && angle_depth == 0 {
                    return Some(i + 2);
                }
                i += 2;
            }
            b'(' | b'[' | b'{' => {
                delim_depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                if delim_depth == 0 {
                    return None;
                }
                delim_depth -= 1;
                i += 1;
            }
            b'<' => {
                angle_depth += 1;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                i += 1;
            }
            b';' if delim_depth == 0 && angle_depth == 0 => return None,
            _ => i += 1,
        }
    }
    None
}

/// Advances from immediately after `function` to the opening `{` of its body block.
fn find_function_body_brace(b: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_ws_and_comments(b, start)?;
    if b.get(i).copied() == Some(b'*') {
        i = skip_ws_and_comments(b, i + 1)?;
    }
    if b.get(i).copied().is_some_and(is_js_ident_start) {
        i = advance_js_ident(b, i);
        i = skip_ws_and_comments(b, i)?;
    }
    if b.get(i).copied() == Some(b'<') {
        i = skip_ts_angle_type(b, i)?;
        i = skip_ws_and_comments(b, i)?;
    }
    if b.get(i).copied() != Some(b'(') {
        return None;
    }
    let close = find_matching_delim(b, i, b'(', b')')?;
    let mut cur = skip_ws_and_comments(b, close + 1)?;
    if b.get(cur).copied() == Some(b'{') {
        return Some(cur);
    }
    if b.get(cur).copied() != Some(b':') {
        return None;
    }
    // Skip TS return type annotation until the function body `{` at depth 0.
    cur += 1;
    let mut paren_bracket_depth = 0usize;
    let mut angle_depth = 0usize;
    let mut prev_sig: u8 = b':';
    while cur < b.len() {
        match b[cur] {
            b'/' if cur + 1 < b.len() && b[cur + 1] == b'/' => cur = skip_line_comment(b, cur),
            b'/' if cur + 1 < b.len() && b[cur + 1] == b'*' => cur = skip_block_comment(b, cur)?,
            b'\'' | b'"' => {
                let q = b[cur];
                cur = skip_quoted(b, cur + 1, q)?;
                prev_sig = q;
            }
            b'`' => {
                cur = skip_template(b, cur + 1)?;
                prev_sig = b'`';
            }
            b'=' if cur + 1 < b.len() && b[cur + 1] == b'>' => {
                prev_sig = b'>';
                cur += 2;
            }
            b'(' | b'[' => {
                paren_bracket_depth += 1;
                prev_sig = b[cur];
                cur += 1;
            }
            b')' | b']' => {
                paren_bracket_depth = paren_bracket_depth.saturating_sub(1);
                prev_sig = b[cur];
                cur += 1;
            }
            b'<' => {
                angle_depth += 1;
                prev_sig = b'<';
                cur += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                prev_sig = b'>';
                cur += 1;
            }
            b'{' if paren_bracket_depth == 0 && angle_depth == 0 => {
                // Distinguish a type literal `{ a: number }` (immediately after `:`, `|`, `&`, `=>`)
                // from the function body `{` (after a type name, `>`, `)`, `]`, or `}`).
                if matches!(prev_sig, b':' | b'|' | b'&') {
                    cur = find_matching_delim(b, cur, b'{', b'}')? + 1;
                    prev_sig = b'}';
                } else {
                    return Some(cur);
                }
            }
            b'{' => {
                cur = find_matching_delim(b, cur, b'{', b'}')? + 1;
                prev_sig = b'}';
            }
            b';' if paren_bracket_depth == 0 && angle_depth == 0 => return None,
            c if c.is_ascii_whitespace() => cur += 1,
            c => {
                prev_sig = c;
                cur += 1;
            }
        }
    }
    None
}

/// Finds the expression start of a unique `return <expr>` statement inside a function body `{ ... }`.
///
/// Fails closed (`None`) if the block has zero or multiple returns, or contains a `return` inside
/// a control-flow branch (`if`/`else`/`switch`/`try`/`catch`).
fn find_unique_return_expr_in_block(b: &[u8], block_open: usize) -> Option<usize> {
    let block_close = find_matching_delim(b, block_open, b'{', b'}')?;
    let mut i = block_open + 1;
    let mut depth = 0usize;
    let mut paren_depth = 0usize;
    let mut returns = Vec::new();
    let mut prev_byte: u8 = b'{';
    let mut pending_control_block = false;
    let mut control_stack: Vec<usize> = Vec::new();

    while i < block_close {
        match b[i] {
            b'/' if i + 1 < block_close && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < block_close && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_byte = q;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_byte = b'`';
            }
            b'(' => {
                depth += 1;
                paren_depth += 1;
                prev_byte = b'(';
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                paren_depth = paren_depth.saturating_sub(1);
                prev_byte = b')';
                i += 1;
            }
            b'[' => {
                depth += 1;
                prev_byte = b'[';
                i += 1;
            }
            b']' => {
                depth = depth.saturating_sub(1);
                prev_byte = b']';
                i += 1;
            }
            b'{' => {
                depth += 1;
                if pending_control_block && paren_depth == 0 {
                    control_stack.push(depth);
                    pending_control_block = false;
                }
                prev_byte = b'{';
                i += 1;
            }
            b'}' => {
                if control_stack.last().copied() == Some(depth) {
                    control_stack.pop();
                }
                depth = depth.saturating_sub(1);
                prev_byte = b'}';
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if prev_byte != b'.' {
                    if ident == b"return" {
                        if depth == 0 {
                            returns.push(skip_ws_and_comments(b, i)?);
                        } else if control_stack.last().copied() == Some(depth) {
                            return None;
                        }
                    } else if (depth == 0 || control_stack.last().copied() == Some(depth))
                        && matches!(
                            ident,
                            b"if" | b"else" | b"switch" | b"try" | b"catch" | b"for" | b"while"
                        )
                    {
                        pending_control_block = true;
                    }
                }
                prev_byte = b'a';
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            c => {
                if c == b';' {
                    pending_control_block = false;
                }
                prev_byte = c;
                i += 1;
            }
        }
    }

    match returns.as_slice() {
        [single] => Some(*single),
        _ => None,
    }
}

/// Locates the RHS start of a unique, never-reassigned top-level `const|let|var <target> = <rhs>`
/// declaration. Returns `None` if missing, declared more than once, or reassigned.
fn find_unique_top_level_binding_rhs(b: &[u8], target: &[u8]) -> Option<usize> {
    let len = b.len();
    let mut i = skip_bom(b);
    let mut depth = 0usize;
    let mut decl_rhs: Vec<usize> = Vec::new();
    let mut decl_ident_positions: Vec<usize> = Vec::new();
    let mut prev_sig: u8 = b';';

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
                prev_sig = q;
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                prev_sig = b'`';
            }
            b'{' | b'(' | b'[' => {
                depth += 1;
                prev_sig = b[i];
                i += 1;
            }
            b'}' | b')' | b']' => {
                depth = depth.saturating_sub(1);
                prev_sig = b[i];
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                let ident = &b[start..i];
                if depth == 0 && prev_sig != b'.' && matches!(ident, b"const" | b"let" | b"var") {
                    let name_start = skip_ws_and_comments(b, i)?;
                    if b.get(name_start).copied().is_some_and(is_js_ident_start) {
                        let name_end = advance_js_ident(b, name_start);
                        if &b[name_start..name_end] == target {
                            decl_ident_positions.push(name_start);
                            let eq_pos = find_binding_equals(b, name_end)?;
                            decl_rhs.push(eq_pos + 1);
                            i = eq_pos + 1;
                            prev_sig = b'=';
                            continue;
                        }
                    }
                } else if ident == target
                    && prev_sig != b'.'
                    && !decl_ident_positions.contains(&start)
                {
                    let after = skip_ws_and_comments(b, i)?;
                    if b.get(after).copied() == Some(b'=')
                        && !matches!(b.get(after + 1).copied(), Some(b'=' | b'>'))
                    {
                        return None;
                    }
                }
                prev_sig = b'a';
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            c => {
                prev_sig = c;
                i += 1;
            }
        }
    }

    match decl_rhs.as_slice() {
        [single] => Some(*single),
        _ => None,
    }
}

/// Scans past an optional TypeScript type annotation (`: UserConfig`) after a variable name to the
/// initializer `=` sign.
fn find_binding_equals(b: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_ws_and_comments(b, start)?;
    if b.get(i).copied() == Some(b'=') && !matches!(b.get(i + 1).copied(), Some(b'=' | b'>')) {
        return Some(i);
    }
    if b.get(i).copied() != Some(b':') {
        return None;
    }
    i += 1;
    let mut delim_depth = 0usize;
    let mut angle_depth = 0usize;
    while i < b.len() {
        match b[i] {
            b'/' if i + 1 < b.len() && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < b.len() && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < b.len() && matches!(b[i + 1], b'=' | b'>') => i += 2,
            b'=' if delim_depth == 0 && angle_depth == 0 => return Some(i),
            b'(' | b'[' | b'{' => {
                delim_depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                delim_depth = delim_depth.saturating_sub(1);
                i += 1;
            }
            b'<' => {
                angle_depth += 1;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                i += 1;
            }
            b';' if delim_depth == 0 && angle_depth == 0 => return None,
            _ => i += 1,
        }
    }
    None
}

/// Scans an object literal starting at `brace_open` (`{`) and locates `[` of a literal
/// `plugins: [...]` / `"plugins": [...]` / `'plugins': [...]` property at depth 1 (immediate
/// properties of that object literal only).
fn find_plugins_array_in_object_literal(b: &[u8], brace_open: usize) -> Option<usize> {
    if b.get(brace_open).copied() != Some(b'{') {
        return None;
    }
    let len = b.len();
    let mut i = brace_open + 1;
    let mut depth = 0usize;
    let mut expect_prop_key = true;

    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => {
                i = skip_line_comment(b, i);
            }
            b'/' if i + 1 < len && b[i + 1] == b'*' => {
                i = skip_block_comment(b, i)?;
            }
            b'\'' | b'"' => {
                let q = b[i];
                let start = i;
                i = skip_quoted(b, i + 1, q)?;
                if depth == 0 && expect_prop_key {
                    if &b[start + 1..i - 1] == b"plugins" {
                        if let Some(open) = match_colon_then_open_bracket(b, i) {
                            return Some(open);
                        }
                    }
                    expect_prop_key = false;
                }
            }
            b'`' => {
                i = skip_template(b, i + 1)?;
                if depth == 0 {
                    expect_prop_key = false;
                }
            }
            b'{' | b'(' | b'[' => {
                if depth == 0 {
                    expect_prop_key = false;
                }
                depth += 1;
                i += 1;
            }
            b'}' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                i += 1;
            }
            b')' | b']' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                i += 1;
            }
            b',' if depth == 0 => {
                expect_prop_key = true;
                i += 1;
            }
            c if is_js_ident_start(c) => {
                let start = i;
                i = advance_js_ident(b, i);
                if depth == 0 && expect_prop_key {
                    if &b[start..i] == b"plugins" {
                        if let Some(open) = match_colon_then_open_bracket(b, i) {
                            return Some(open);
                        }
                    }
                    expect_prop_key = false;
                }
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
            }
            _ => {
                if depth == 0 {
                    expect_prop_key = false;
                }
                i += 1;
            }
        }
    }
    None
}

fn find_matching_delim(b: &[u8], open_pos: usize, open: u8, close: u8) -> Option<usize> {
    if b.get(open_pos).copied() != Some(open) {
        return None;
    }
    let len = b.len();
    let mut i = open_pos + 1;
    let mut depth = 1usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            c if c == open => {
                depth += 1;
                i += 1;
            }
            c if c == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn skip_ts_angle_type(b: &[u8], open_pos: usize) -> Option<usize> {
    if b.get(open_pos).copied() != Some(b'<') {
        return None;
    }
    let len = b.len();
    let mut i = open_pos + 1;
    let mut depth = 1usize;
    while i < len {
        match b[i] {
            b'/' if i + 1 < len && b[i + 1] == b'/' => i = skip_line_comment(b, i),
            b'/' if i + 1 < len && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
            b'\'' | b'"' => {
                let q = b[i];
                i = skip_quoted(b, i + 1, q)?;
            }
            b'`' => i = skip_template(b, i + 1)?,
            b'=' if i + 1 < len && b[i + 1] == b'>' => i += 2,
            b'<' => {
                depth += 1;
                i += 1;
            }
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn is_expr_terminator(b: &[u8], i: usize) -> bool {
    match b.get(i).copied() {
        None | Some(b';' | b')' | b',' | b'}') => true,
        Some(_) => starts_with_keyword(b, i, b"satisfies") || starts_with_keyword(b, i, b"as"),
    }
}

fn starts_with_keyword(b: &[u8], i: usize, kw: &[u8]) -> bool {
    b[i..].starts_with(kw)
        && b.get(i + kw.len())
            .is_none_or(|c| !is_js_ident_continue(*c))
}

fn skip_bom(b: &[u8]) -> usize {
    if b.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    }
}

fn advance_js_ident(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() && is_js_ident_continue(b[i]) {
        i += 1;
    }
    i
}

fn match_colon_then_open_bracket(b: &[u8], mut i: usize) -> Option<usize> {
    i = skip_ws_and_comments(b, i)?;
    if b.get(i).copied() != Some(b':') {
        return None;
    }
    i = skip_ws_and_comments(b, i + 1)?;
    (b.get(i).copied() == Some(b'[')).then_some(i)
}

fn skip_ws_and_comments(b: &[u8], mut i: usize) -> Option<usize> {
    let len = b.len();
    if i == 0 && b.starts_with(b"\xef\xbb\xbf") {
        i = 3;
    }
    while i < len {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if b[i] == b'/' && i + 1 < len && b[i + 1] == b'/' {
            i = skip_line_comment(b, i);
        } else if b[i] == b'/' && i + 1 < len && b[i + 1] == b'*' {
            i = skip_block_comment(b, i)?;
        } else {
            break;
        }
    }
    Some(i)
}

fn skip_line_comment(b: &[u8], mut i: usize) -> usize {
    i += 2;
    while i < b.len() && b[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_block_comment(b: &[u8], mut i: usize) -> Option<usize> {
    i += 2;
    while i + 1 < b.len() {
        if b[i] == b'*' && b[i + 1] == b'/' {
            return Some(i + 2);
        }
        i += 1;
    }
    None
}

fn skip_quoted(b: &[u8], mut i: usize, quote: u8) -> Option<usize> {
    while i < b.len() {
        if b[i] == b'\\' {
            i += 2;
            continue;
        }
        if b[i] == quote {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn skip_template(b: &[u8], mut i: usize) -> Option<usize> {
    enum TemplateFrame {
        Text,
        Interp(usize),
    }

    let mut stack = vec![TemplateFrame::Text];
    while i < b.len() {
        match stack.last_mut()? {
            TemplateFrame::Text => match b[i] {
                b'\\' => i += 2,
                b'`' => {
                    stack.pop();
                    i += 1;
                    if stack.is_empty() {
                        return Some(i);
                    }
                }
                b'$' if i + 1 < b.len() && b[i + 1] == b'{' => {
                    stack.push(TemplateFrame::Interp(1));
                    i += 2;
                }
                _ => i += 1,
            },
            TemplateFrame::Interp(braces) => match b[i] {
                b'/' if i + 1 < b.len() && b[i + 1] == b'/' => i = skip_line_comment(b, i),
                b'/' if i + 1 < b.len() && b[i + 1] == b'*' => i = skip_block_comment(b, i)?,
                b'\'' | b'"' => {
                    let q = b[i];
                    i = skip_quoted(b, i + 1, q)?;
                }
                b'`' => {
                    stack.push(TemplateFrame::Text);
                    i += 1;
                }
                b'{' => {
                    *braces += 1;
                    i += 1;
                }
                b'}' => {
                    *braces -= 1;
                    i += 1;
                    if *braces == 0 {
                        stack.pop();
                    }
                }
                _ => i += 1,
            },
        }
    }
    None
}

const fn is_js_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'$' || c >= 0x80
}

const fn is_js_ident_continue(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'$' || c >= 0x80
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
        assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.0");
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
        let original = r#"const nextConfig = { turbopack: { resolveAlias: { existing: "./src/message.ts" } } };"#;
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
        let orig_cargo =
            "[package]\nname = \"cjs-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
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
            serde_json::from_str(&fs::read_to_string(esb_root.join("package.json")).unwrap())
                .unwrap();
        assert_eq!(pkg["devDependencies"]["esbuild"], "^0.25.0");
        assert_eq!(pkg["devDependencies"]["unplugin-mires"], "^0.2.0");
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
        let orig_cargo =
            "[package]\nname = \"nested-only\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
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
        let patched_preceding =
            patch_vite_config(preceding, "miresVitePlugin({ crateDir: \".\" })")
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
        assert!(
            patched_block.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]")
        );

        // 5. Unambiguous `const config = ...; export default config;` resolves; reassigned fails closed.
        let via_ident = "const other = { plugins: [] };\nconst config: UserConfig = { plugins: [react()] };\nexport default config;\n";
        let patched_ident = patch_vite_config(via_ident, "miresVitePlugin({ crateDir: \".\" })")
            .expect("unambiguous exported binding should match");
        assert!(patched_ident.contains("const other = { plugins: [] };"));
        assert!(
            patched_ident.contains("plugins: [\n    miresVitePlugin({ crateDir: \".\" }),react()]")
        );

        let reassigned = "let config = { plugins: [react()] };\nconfig = { plugins: [] };\nexport default config;\n";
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
}
