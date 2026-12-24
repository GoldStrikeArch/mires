//! `Cargo.toml` and `.gitignore` editing helpers for `cargo mires add`.

use std::fs;
use std::path::Path;

use crate::error::{io_err, MiresError, Result};
use crate::scaffold::DependencySpecs;

use super::toml_doc::{
    format_toml_string_literal, insert_into_array, replace_span, ArrayElementKind, Node,
    TableState, TomlDoc, TomlValue,
};
use super::{ActionStatus, AddAction, PlannedWrite};

const CHECK_CFG_VALUE: &str = "{ level = \"warn\", check-cfg = ['cfg(mires)'] }";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum CargoJsDirPatch<'a> {
    /// Leave any existing `[package.metadata.mires].js-dir` untouched.
    #[default]
    Keep,
    /// JS app is co-located with the Rust crate: omit `js-dir` when absent, or update a stale
    /// existing `js-dir` entry to `"."`.
    Colocated,
    /// Persist `js-dir = "<rel_posix>"` in `[package.metadata.mires]`.
    Set(&'a str),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct CargoPatchOptions<'a> {
    pub(super) include_react: bool,
    pub(super) use_client: bool,
    pub(super) has_src_lib: bool,
    pub(super) js_dir: CargoJsDirPatch<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct GitignoreRequirements {
    pub(super) mires_env_dts: bool,
    pub(super) target_dir: bool,
}

struct StringKeyUpsert<'a> {
    table: &'a [&'a str],
    header_literal: &'a str,
    canonical_key: &'a str,
    aliases: &'a [&'a str],
    new_value: &'a str,
    insert_if_missing: bool,
}

/// Validate that `content` is syntactically and structurally valid TOML.
pub(super) fn validate_cargo_toml(content: &str) -> Result<()> {
    parse_validated(content).map(|_| ())
}

fn parse_validated(content: &str) -> Result<TomlDoc> {
    TomlDoc::parse(content).map_err(|err| {
        MiresError::Config(format!(
            "invalid `Cargo.toml` TOML ({err}); no files were modified"
        ))
    })
}

fn insert_entries_checked(
    doc: &TomlDoc,
    content: &str,
    table: &[&str],
    header_literal: &str,
    entries: &[(&str, String)],
) -> Result<String> {
    doc.insert_entries_into_table(content, table, header_literal, entries)
        .map_err(|msg| MiresError::Config(format!("{msg} (no files were modified)")))
}

pub(super) fn patch_cargo_toml(
    raw: &str,
    deps: &DependencySpecs,
    opts: CargoPatchOptions<'_>,
) -> Result<(String, Vec<String>)> {
    // Fail closed if the existing manifest is not valid TOML.
    let _ = parse_validated(raw)?;

    let mut content = raw.to_owned();
    let mut notes = Vec::new();

    if opts.has_src_lib {
        if let Some((updated, note)) = ensure_lib_cdylib_crate_type(&content)? {
            content = updated;
            notes.push(note);
        }
    }

    let mut needed_deps: Vec<(&str, &str)> = vec![("mires", deps.mires.as_str())];
    if opts.include_react {
        needed_deps.push(("mires-react", deps.mires_react.as_str()));
        needed_deps.push(("mires-web", deps.mires_web.as_str()));
    }

    let doc = parse_validated(&content)?;
    let mut missing_deps: Vec<(&str, String)> = Vec::new();
    for (name, spec) in needed_deps {
        if !toml_has_dependency(&doc, name) {
            missing_deps.push((name, spec.to_owned()));
            notes.push(format!("added `{name}`"));
        }
    }
    if !missing_deps.is_empty() {
        content = insert_entries_checked(
            &doc,
            &content,
            &["dependencies"],
            "[dependencies]",
            &missing_deps,
        )?;
    }

    if let Some((updated, note)) = ensure_unexpected_cfgs_lint(&content)? {
        content = updated;
        notes.push(note);
    }

    patch_mires_metadata(&mut content, opts, &mut notes)?;

    // Validate the final proposed manifest before returning so malformed output can never be
    // written to disk.
    TomlDoc::parse(&content).map_err(|err| {
        MiresError::Config(format!(
            "proposed `Cargo.toml` edit produced invalid TOML ({err}); no files were modified"
        ))
    })?;

    Ok((content, notes))
}

fn patch_mires_metadata(
    content: &mut String,
    opts: CargoPatchOptions<'_>,
    notes: &mut Vec<String>,
) -> Result<()> {
    const MIRES_TABLE: &[&str] = &["package", "metadata", "mires"];
    const MIRES_HEADER: &str = "[package.metadata.mires]";

    let doc = parse_validated(content)?;
    match doc.table_state(MIRES_TABLE) {
        TableState::NonTable => Err(MiresError::Config(
            "`[package.metadata.mires]` must be a TOML table (no files were modified)".to_owned(),
        )),
        TableState::Missing | TableState::ImplicitSuper => {
            let mut entries: Vec<(&str, String)> =
                vec![("format", "\"esm\"".to_owned()), ("dts", "true".to_owned())];
            let mut extras = Vec::new();
            if opts.use_client {
                entries.push(("use-client", "true".to_owned()));
                extras.push("`use-client = true`".to_owned());
            }
            if let CargoJsDirPatch::Set(js_dir) = opts.js_dir {
                let quoted = format_toml_string_literal(js_dir);
                entries.push(("js-dir", quoted.clone()));
                extras.push(format!("`js-dir = {quoted}`"));
            }
            *content = insert_entries_checked(&doc, content, MIRES_TABLE, MIRES_HEADER, &entries)?;
            if extras.is_empty() {
                notes.push(format!("added `{MIRES_HEADER}`"));
            } else {
                notes.push(format!("added `{MIRES_HEADER}` ({})", extras.join(", ")));
            }
            Ok(())
        }
        TableState::Defined(mires_tid) => {
            if opts.use_client
                && !doc.table(mires_tid).children.contains_key("use-client")
                && !doc.table(mires_tid).children.contains_key("use_client")
            {
                *content = insert_entries_checked(
                    &doc,
                    content,
                    MIRES_TABLE,
                    MIRES_HEADER,
                    &[("use-client", "true".to_owned())],
                )?;
                notes.push(format!("added `use-client = true` to `{MIRES_HEADER}`"));
            }

            let js_dir_upsert = match opts.js_dir {
                CargoJsDirPatch::Keep => None,
                CargoJsDirPatch::Colocated => Some(StringKeyUpsert {
                    table: MIRES_TABLE,
                    header_literal: MIRES_HEADER,
                    canonical_key: "js-dir",
                    aliases: &["js-dir", "js_dir"],
                    new_value: ".",
                    insert_if_missing: false,
                }),
                CargoJsDirPatch::Set(js_dir) => Some(StringKeyUpsert {
                    table: MIRES_TABLE,
                    header_literal: MIRES_HEADER,
                    canonical_key: "js-dir",
                    aliases: &["js-dir", "js_dir"],
                    new_value: js_dir,
                    insert_if_missing: true,
                }),
            };
            if let Some(spec) = js_dir_upsert {
                if let Some((updated, note)) = upsert_toml_table_string_key(content, &spec)? {
                    *content = updated;
                    notes.push(note);
                }
            }
            Ok(())
        }
    }
}

/// Extract `[package] name = "..."` from a `Cargo.toml` manifest.
pub(super) fn parse_package_name(content: &str) -> Option<String> {
    let doc = TomlDoc::parse(content).ok()?;
    match &doc.get_value(&["package", "name"])?.value {
        TomlValue::String(name) if !name.is_empty() => Some(name.clone()),
        _ => None,
    }
}

/// Returns `true` if `content` parses as TOML and contains a table at `expected`.
pub(super) fn has_toml_table(content: &str, expected: &[&str]) -> bool {
    TomlDoc::parse(content).is_ok_and(|doc| doc.has_table(expected))
}

/// Returns `true` if `[workspace]` in `workspace_toml` excludes `rel_posix` (a POSIX path
/// relative to the workspace root).
pub(super) fn workspace_excludes_rel_path(workspace_toml: &str, rel_posix: &str) -> bool {
    let Ok(doc) = TomlDoc::parse(workspace_toml) else {
        return false;
    };
    let Some(TomlValue::Array(arr)) = doc.get_value(&["workspace", "exclude"]).map(|e| &e.value)
    else {
        return false;
    };

    let rel_norm = rel_posix.trim_start_matches("./").trim_end_matches('/');
    arr.elements.iter().any(|elem| {
        let ArrayElementKind::String(pat) = &elem.value else {
            return false;
        };
        let pat_norm = pat.trim_start_matches("./").trim_end_matches('/');
        if let Some(prefix) = pat_norm.strip_suffix("/*") {
            !prefix.is_empty() && rel_norm.starts_with(&format!("{prefix}/"))
        } else {
            !pat_norm.is_empty()
                && (rel_norm == pat_norm || rel_norm.starts_with(&format!("{pat_norm}/")))
        }
    })
}

fn upsert_toml_table_string_key(
    content: &str,
    spec: &StringKeyUpsert<'_>,
) -> Result<Option<(String, String)>> {
    let doc = parse_validated(content)?;
    let TableState::Defined(tid) = doc.table_state(spec.table) else {
        return Ok(None);
    };

    let children = &doc.table(tid).children;
    let matches: Vec<(&str, &Node)> = spec
        .aliases
        .iter()
        .filter_map(|&alias| children.get(alias).map(|node| (alias, node)))
        .collect();

    if matches.len() > 1 {
        let names = matches
            .iter()
            .map(|(k, _)| format!("`{k}`"))
            .collect::<Vec<_>>()
            .join(" and ");
        return Err(MiresError::Config(format!(
            "conflicting keys {names} in `{}` (no files were modified)",
            spec.header_literal
        )));
    }

    let quoted = format_toml_string_literal(spec.new_value);

    if let Some(&(matched_key, node)) = matches.first() {
        let Node::Value(entry) = node else {
            return Err(MiresError::Config(format!(
                "`{}.{matched_key}` must be a string, not a table (no files were modified)",
                spec.header_literal
            )));
        };
        let TomlValue::String(existing) = &entry.value else {
            return Err(MiresError::Config(format!(
                "`{}.{matched_key}` must be a string (no files were modified)",
                spec.header_literal
            )));
        };
        if existing == spec.new_value {
            return Ok(None);
        }
        let updated = replace_span(content, entry.value_span, &quoted);
        return Ok(Some((
            updated,
            format!(
                "updated `{matched_key} = {quoted}` in `{}`",
                spec.header_literal
            ),
        )));
    }

    if !spec.insert_if_missing {
        return Ok(None);
    }

    let updated = insert_entries_checked(
        &doc,
        content,
        spec.table,
        spec.header_literal,
        &[(spec.canonical_key, quoted.clone())],
    )?;
    Ok(Some((
        updated,
        format!(
            "added `{} = {quoted}` to `{}`",
            spec.canonical_key, spec.header_literal
        ),
    )))
}

fn ensure_lib_cdylib_crate_type(content: &str) -> Result<Option<(String, String)>> {
    let doc = parse_validated(content)?;
    match doc.table_state(&["lib"]) {
        TableState::NonTable => Err(MiresError::Config(
            "`[lib]` must be a TOML table (no files were modified)".to_owned(),
        )),
        TableState::Defined(lib_tid) => {
            let children = &doc.table(lib_tid).children;
            if let Some((key, node)) = ["crate-type", "crate_type"]
                .into_iter()
                .find_map(|k| children.get(k).map(|n| (k, n)))
            {
                let Node::Value(entry) = node else {
                    return Err(MiresError::Config(format!(
                        "`[lib].{key}` must be an array of strings (no files were modified)"
                    )));
                };
                let TomlValue::Array(arr) = &entry.value else {
                    return Err(MiresError::Config(format!(
                        "`[lib].{key}` must be an array of strings (no files were modified)"
                    )));
                };
                if arr
                    .elements
                    .iter()
                    .any(|e| matches!(&e.value, ArrayElementKind::String(s) if s == "cdylib"))
                {
                    return Ok(None);
                }
                let updated = insert_into_array(content, arr, "\"cdylib\"");
                return Ok(Some((
                    updated,
                    "added `\"cdylib\"` to `[lib].crate-type`".to_owned(),
                )));
            }

            let updated = insert_entries_checked(
                &doc,
                content,
                &["lib"],
                "[lib]",
                &[("crate-type", "[\"cdylib\", \"rlib\"]".to_owned())],
            )?;
            Ok(Some((
                updated,
                "added `crate-type = [\"cdylib\", \"rlib\"]` to `[lib]`".to_owned(),
            )))
        }
        TableState::Missing | TableState::ImplicitSuper => {
            let updated = insert_entries_checked(
                &doc,
                content,
                &["lib"],
                "[lib]",
                &[("crate-type", "[\"cdylib\", \"rlib\"]".to_owned())],
            )?;
            Ok(Some((
                updated,
                "added `[lib]` `crate-type = [\"cdylib\", \"rlib\"]`".to_owned(),
            )))
        }
    }
}

fn ensure_unexpected_cfgs_lint(content: &str) -> Result<Option<(String, String)>> {
    let doc = parse_validated(content)?;

    // Respect workspace-inherited lints (`[lints]\nworkspace = true` or `lints.workspace = true`).
    if matches!(
        doc.get_value(&["lints", "workspace"]).map(|e| &e.value),
        Some(TomlValue::Bool(true))
    ) {
        return Ok(None);
    }

    if let Some(node) = doc.get_node(&["lints", "rust", "unexpected_cfgs"]) {
        if let Node::Table(uc_tid) = node {
            let children = &doc.table(*uc_tid).children;
            if let Some(Node::Value(entry)) = children
                .get("check-cfg")
                .or_else(|| children.get("check_cfg"))
            {
                if let TomlValue::Array(arr) = &entry.value {
                    let already_has = arr.elements.iter().any(|e| {
                        matches!(&e.value, ArrayElementKind::String(s) if s.contains("cfg(mires)"))
                    });
                    if already_has {
                        return Ok(None);
                    }
                    let updated = insert_into_array(content, arr, "'cfg(mires)'");
                    return Ok(Some((
                        updated,
                        "added `cfg(mires)` to `[lints.rust]`".to_owned(),
                    )));
                }
            }
        }
        return Ok(None);
    }

    let existed = matches!(doc.table_state(&["lints", "rust"]), TableState::Defined(_));
    let updated = insert_entries_checked(
        &doc,
        content,
        &["lints", "rust"],
        "[lints.rust]",
        &[("unexpected_cfgs", CHECK_CFG_VALUE.to_owned())],
    )?;
    let note = if existed {
        "added `cfg(mires)` to `[lints.rust]`".to_owned()
    } else {
        "added `[lints.rust]` `cfg(mires)`".to_owned()
    };
    Ok(Some((updated, note)))
}

/// Returns `true` if `dep_name` is already declared in `[dependencies]`, `[dependencies.<name>]`,
/// `[target.<cfg>.dependencies]`, or `[target.<cfg>.dependencies.<name>]` (in any TOML spelling).
fn toml_has_dependency(doc: &TomlDoc, dep_name: &str) -> bool {
    if doc
        .get_table_id(&["dependencies"])
        .is_some_and(|tid| doc.table(tid).children.contains_key(dep_name))
    {
        return true;
    }
    let Some(target_tid) = doc.get_table_id(&["target"]) else {
        return false;
    };
    doc.table(target_tid).children.values().any(|cfg_node| {
        let Node::Table(cfg_tid) = cfg_node else {
            return false;
        };
        let Some(Node::Table(deps_tid)) = doc.table(*cfg_tid).children.get("dependencies") else {
            return false;
        };
        doc.table(*deps_tid).children.contains_key(dep_name)
    })
}

fn gitignore_ignores_mires_env(raw: &str) -> bool {
    raw.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with('#') && !trimmed.starts_with('!') && trimmed.contains("mires-env.d.ts")
    })
}

fn gitignore_ignores_target(raw: &str) -> bool {
    raw.lines().any(|line| {
        let trimmed = line.trim();
        !trimmed.starts_with('#')
            && !trimmed.starts_with('!')
            && matches!(
                trimmed,
                "target"
                    | "/target"
                    | "target/"
                    | "/target/"
                    | "**/target"
                    | "**/target/"
                    | "target/**"
                    | "/target/**"
            )
    })
}

fn format_gitignore_items(items: &[&str]) -> String {
    items
        .iter()
        .map(|entry| format!("`{entry}`"))
        .collect::<Vec<_>>()
        .join(" and ")
}

pub(super) fn plan_gitignore_update(
    dir: &Path,
    reqs: GitignoreRequirements,
    actions: &mut Vec<AddAction>,
    planned_writes: &mut Vec<PlannedWrite>,
) -> Result<()> {
    let mut required_entries = Vec::new();
    if reqs.mires_env_dts {
        required_entries.push("mires-env.d.ts");
    }
    if reqs.target_dir {
        required_entries.push("/target");
    }
    if required_entries.is_empty() {
        return Ok(());
    }

    let gitignore_path = dir.join(".gitignore");
    if gitignore_path.is_file() {
        let raw = fs::read_to_string(&gitignore_path).map_err(|err| {
            io_err(
                format!("failed to read `{}`", gitignore_path.display()),
                err,
            )
        })?;
        let mut missing = Vec::new();
        if reqs.mires_env_dts && !gitignore_ignores_mires_env(&raw) {
            missing.push("mires-env.d.ts");
        }
        if reqs.target_dir && !gitignore_ignores_target(&raw) {
            missing.push("/target");
        }
        if missing.is_empty() {
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Unchanged,
                summary: format!(
                    "already ignores {}",
                    format_gitignore_items(&required_entries)
                ),
            });
        } else {
            let mut updated = raw;
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            for entry in &missing {
                updated.push_str(entry);
                updated.push('\n');
            }
            planned_writes.push(PlannedWrite {
                path: gitignore_path.clone(),
                content: updated,
            });
            actions.push(AddAction {
                path: gitignore_path,
                status: ActionStatus::Modified,
                summary: format!("added {}", format_gitignore_items(&missing)),
            });
        }
    } else {
        let mut content = String::new();
        for entry in &required_entries {
            content.push_str(entry);
            content.push('\n');
        }
        planned_writes.push(PlannedWrite {
            path: gitignore_path.clone(),
            content,
        });
        actions.push(AddAction {
            path: gitignore_path,
            status: ActionStatus::Created,
            summary: format!(
                "created `.gitignore` with {}",
                format_gitignore_items(&required_entries)
            ),
        });
    }
    Ok(())
}
