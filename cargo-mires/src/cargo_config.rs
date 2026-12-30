//! Fail-closed `.cargo/config(.toml)` parser and recursive `include` graph traversal.
//!
//! Shared by both `metadata::cache` and `build_cmd::leaf_replay` so Cargo configuration
//! discovery, `include` expansion, cycle/depth/visit limits, and `[env]` key extraction
//! follow one single source of truth.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::util::{canonicalize_clean, strip_windows_verbatim_prefix};

/// Maximum nesting depth allowed for Cargo config `include` directives.
pub(crate) const MAX_CARGO_CONFIG_INCLUDE_DEPTH: usize = 16;

/// Maximum total `include` edges traversed per config graph walk.
pub(crate) const MAX_CARGO_CONFIG_INCLUDE_VISITS: usize = 256;

/// A single Cargo config `include` directive entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CargoConfigInclude {
    pub(crate) path: String,
    pub(crate) optional: bool,
}

/// Extracted `[env]` keys and top-level `include` directives from one `.cargo/config(.toml)` file.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ParsedCargoConfig {
    pub(crate) env_keys: BTreeSet<String>,
    pub(crate) includes: Vec<CargoConfigInclude>,
}

/// Presence reported by a caller's visitor callback for a config file in the include graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ConfigPresence {
    File,
    Absent,
}

struct PendingIncludeItem {
    path: Option<String>,
    optional: Option<bool>,
}

struct IncludeWalkFrame {
    stamp_path: PathBuf,
    cycle_id: PathBuf,
    depth: usize,
    next_idx: usize,
}

fn is_valid_cargo_include_path(path: &str) -> bool {
    !path.is_empty() && !path.contains('\0') && !path.ends_with('/') && !path.ends_with('\\')
}

fn finish_pending_include(
    pending: &mut Option<PendingIncludeItem>,
    includes: &mut Vec<CargoConfigInclude>,
) -> Option<()> {
    if let Some(item) = pending.take() {
        let path = item.path?;
        if !is_valid_cargo_include_path(&path) {
            return None;
        }
        includes.push(CargoConfigInclude {
            path,
            optional: item.optional.unwrap_or(false),
        });
    }
    Some(())
}

fn resolve_against_base(path: &Path, base: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

/// Canonicalize `path` when it exists, or canonicalize its longest existing ancestor and re-join
/// trailing path components so absent optional `include` paths (including `../opt.toml`) resolve
/// to the exact same `PathBuf` before and after creation or deletion.
pub(crate) fn canonicalize_cargo_config_path(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return strip_windows_verbatim_prefix(canon);
    }
    let mut tail = Vec::new();
    let mut cursor = path;
    while let (Some(name), Some(parent)) = (cursor.file_name(), cursor.parent()) {
        tail.push(name.to_os_string());
        cursor = parent;
        if let Ok(canon_ancestor) = fs::canonicalize(cursor) {
            let mut out = strip_windows_verbatim_prefix(canon_ancestor);
            for seg in tail.into_iter().rev() {
                out.push(seg);
            }
            return out;
        }
    }
    path.to_path_buf()
}

/// Resolve a Cargo config path by canonicalizing its parent directory (or longest existing
/// ancestor) while preserving the final filename so symlinked config files remain tracked at
/// their link path.
pub(crate) fn resolve_cargo_config_stamp_path(resolved: &Path) -> PathBuf {
    if let (Some(name), Some(parent)) = (resolved.file_name(), resolved.parent()) {
        return canonicalize_cargo_config_path(parent).join(name);
    }
    canonicalize_cargo_config_path(resolved)
}

/// Append `<ancestor>/.cargo/config.toml` and `<ancestor>/.cargo/config` for `start_dir` and
/// every ancestor directory up to the filesystem root.
pub(crate) fn collect_cargo_config_ancestor_candidates(
    start_dir: &Path,
    out: &mut BTreeSet<PathBuf>,
) {
    let mut cursor = canonicalize_clean(start_dir);
    loop {
        let cargo_dir = cursor.join(".cargo");
        out.insert(cargo_dir.join("config.toml"));
        out.insert(cargo_dir.join("config"));
        if !cursor.pop() {
            break;
        }
    }
}

/// Best-effort iterative traversal of `include` directives from existing root Cargo config files
/// so pre-build snapshots can capture stamps for recently edited or absent optional included
/// config files before `cargo rustc` starts.
pub(crate) fn collect_cargo_config_include_paths_best_effort(
    root_configs: &BTreeSet<PathBuf>,
    out: &mut BTreeSet<PathBuf>,
) {
    let mut parsed_cache: BTreeMap<PathBuf, Vec<CargoConfigInclude>> = BTreeMap::new();
    let mut active_set: BTreeSet<PathBuf> = BTreeSet::new();
    let mut stack: Vec<IncludeWalkFrame> = Vec::new();
    let mut visits = 0usize;

    for root_cfg in root_configs {
        if !root_cfg.is_file() {
            continue;
        }
        let Ok(text) = fs::read_to_string(root_cfg) else {
            continue;
        };
        let Some(parsed) = parse_cargo_config(&text) else {
            continue;
        };
        if parsed.includes.is_empty() {
            continue;
        }
        let root_cycle_id = canonicalize_cargo_config_path(root_cfg);
        parsed_cache.insert(root_cycle_id.clone(), parsed.includes);
        active_set.insert(root_cycle_id.clone());
        stack.push(IncludeWalkFrame {
            stamp_path: root_cfg.clone(),
            cycle_id: root_cycle_id,
            depth: 0,
            next_idx: 0,
        });

        while let Some(top) = stack.last_mut() {
            let next_inc = parsed_cache
                .get(&top.cycle_id)
                .and_then(|list| list.get(top.next_idx))
                .cloned();
            let Some(inc) = next_inc else {
                if let Some(frame) = stack.pop() {
                    active_set.remove(&frame.cycle_id);
                }
                continue;
            };
            top.next_idx += 1;
            let next_depth = top.depth + 1;
            if next_depth > MAX_CARGO_CONFIG_INCLUDE_DEPTH {
                continue;
            }
            visits += 1;
            if visits > MAX_CARGO_CONFIG_INCLUDE_VISITS {
                return;
            }
            let Some(base_dir) = top.stamp_path.parent() else {
                continue;
            };
            let resolved = resolve_against_base(Path::new(&inc.path), base_dir);
            let stamp_path = resolve_cargo_config_stamp_path(&resolved);
            let cycle_id = canonicalize_cargo_config_path(&stamp_path);
            if active_set.contains(&cycle_id) {
                continue;
            }
            out.insert(stamp_path.clone());
            if !stamp_path.is_file() {
                continue;
            }
            if !parsed_cache.contains_key(&cycle_id) {
                let Ok(text) = fs::read_to_string(&stamp_path) else {
                    continue;
                };
                let Some(parsed) = parse_cargo_config(&text) else {
                    continue;
                };
                parsed_cache.insert(cycle_id.clone(), parsed.includes);
            }
            active_set.insert(cycle_id.clone());
            stack.push(IncludeWalkFrame {
                stamp_path,
                cycle_id,
                depth: next_depth,
                next_idx: 0,
            });
        }
    }
}

/// Fail-closed iterative traversal of root Cargo config candidates and all transitive `include`
/// directives.
///
/// Calls `visit(path, optional)` for every root candidate (with `optional = true`) and every
/// included target (with `inc.optional`). Fails closed (`None`) if `visit` declines any entry,
/// if a required include is absent, or on cycles, depth/visit cap overflows, unreadable files,
/// or malformed TOML. Returns the union of all `[env]` keys defined across visited config files.
pub(crate) fn walk_cargo_config_includes_fail_closed<F>(
    root_configs: &BTreeSet<PathBuf>,
    mut visit: F,
) -> Option<BTreeSet<String>>
where
    F: FnMut(&Path, bool) -> Option<ConfigPresence>,
{
    let mut config_env_keys = BTreeSet::new();
    let mut parsed_cache: BTreeMap<PathBuf, ParsedCargoConfig> = BTreeMap::new();
    let mut active_set: BTreeSet<PathBuf> = BTreeSet::new();
    let mut stack: Vec<IncludeWalkFrame> = Vec::new();
    let mut visits = 0usize;

    for cfg_path in root_configs {
        let stamp_path = resolve_cargo_config_stamp_path(cfg_path);
        match visit(&stamp_path, true)? {
            ConfigPresence::Absent => continue,
            ConfigPresence::File => {}
        }
        let root_cycle_id = canonicalize_cargo_config_path(&stamp_path);
        if !parsed_cache.contains_key(&root_cycle_id) {
            let text = fs::read_to_string(&stamp_path).ok()?;
            let parsed = parse_cargo_config(&text)?;
            config_env_keys.extend(parsed.env_keys.iter().cloned());
            parsed_cache.insert(root_cycle_id.clone(), parsed);
        }
        active_set.insert(root_cycle_id.clone());
        stack.push(IncludeWalkFrame {
            stamp_path,
            cycle_id: root_cycle_id,
            depth: 0,
            next_idx: 0,
        });

        while let Some(top) = stack.last_mut() {
            let next_inc = parsed_cache
                .get(&top.cycle_id)
                .and_then(|cfg| cfg.includes.get(top.next_idx))
                .cloned();
            let Some(inc) = next_inc else {
                if let Some(frame) = stack.pop() {
                    active_set.remove(&frame.cycle_id);
                }
                continue;
            };
            top.next_idx += 1;
            let next_depth = top.depth + 1;
            if next_depth > MAX_CARGO_CONFIG_INCLUDE_DEPTH {
                return None;
            }
            visits += 1;
            if visits > MAX_CARGO_CONFIG_INCLUDE_VISITS {
                return None;
            }
            let base_dir = top.stamp_path.parent()?;
            let resolved = resolve_against_base(Path::new(&inc.path), base_dir);
            let stamp_path = resolve_cargo_config_stamp_path(&resolved);
            let cycle_id = canonicalize_cargo_config_path(&stamp_path);
            if active_set.contains(&cycle_id) {
                return None;
            }

            match visit(&stamp_path, inc.optional)? {
                ConfigPresence::Absent => {
                    if inc.optional {
                        continue;
                    }
                    return None;
                }
                ConfigPresence::File => {}
            }

            if !parsed_cache.contains_key(&cycle_id) {
                let text = fs::read_to_string(&stamp_path).ok()?;
                let parsed = parse_cargo_config(&text)?;
                config_env_keys.extend(parsed.env_keys.iter().cloned());
                parsed_cache.insert(cycle_id.clone(), parsed);
            }
            active_set.insert(cycle_id.clone());
            stack.push(IncludeWalkFrame {
                stamp_path,
                cycle_id,
                depth: next_depth,
                next_idx: 0,
            });
        }
    }

    Some(config_env_keys)
}

/// Fail-closed TOML `[env]` key and top-level `include` extractor for `.cargo/config(.toml)`
/// files.
///
/// Parses standard `[env]`, `[ env ]`, `["env"]`, `['env']`, `[env.KEY]`, `[[env.KEY]]`,
/// top-level dotted `env.KEY = ...`, top-level inline table `env = { ... }`, and Cargo's
/// top-level `include` forms (`include = "..."`, `include = [...]`, `include = { ... }`, and
/// `[[include]]`) while respecting TOML basic/literal/multiline strings and `#` comments.
/// Returns `None` (fail closed) on any malformed, unclosed, unrecognized `include`, or deeply
/// nested TOML construct.
pub(crate) fn parse_cargo_config(text: &str) -> Option<ParsedCargoConfig> {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Section {
        Root,
        EnvTable,
        EnvSubtable,
        IncludeArrayItem,
        Other,
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum IncludeDefinitionKind {
        None,
        RootValue,
        ArrayOfTables,
    }

    let mut scanner = TomlScanner::new(text);
    let mut section = Section::Root;
    let mut include_kind = IncludeDefinitionKind::None;
    let mut pending_include: Option<PendingIncludeItem> = None;
    let mut env_keys = BTreeSet::new();
    let mut includes = Vec::new();

    loop {
        scanner.skip_ws_and_comments();
        let Some(next) = scanner.peek() else {
            break;
        };
        if next == b'[' {
            finish_pending_include(&mut pending_include, &mut includes)?;
            scanner.pos += 1;
            let is_array = scanner.peek() == Some(b'[');
            if is_array {
                scanner.pos += 1;
            }
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if scanner.peek() != Some(b']') {
                return None;
            }
            scanner.pos += 1;
            if is_array {
                if scanner.peek() != Some(b']') {
                    return None;
                }
                scanner.pos += 1;
            }
            scanner.skip_line_tail()?;

            if !is_array && path.len() == 1 && path[0] == "env" {
                section = Section::EnvTable;
            } else if path.len() >= 2 && path[0] == "env" {
                env_keys.insert(path[1].clone());
                section = Section::EnvSubtable;
            } else if is_array && path.len() == 1 && path[0] == "env" {
                // `[[env]]` is not valid Cargo `[env]` syntax; fail closed.
                return None;
            } else if is_array && path.len() == 1 && path[0] == "include" {
                if include_kind == IncludeDefinitionKind::RootValue {
                    return None;
                }
                include_kind = IncludeDefinitionKind::ArrayOfTables;
                pending_include = Some(PendingIncludeItem {
                    path: None,
                    optional: None,
                });
                section = Section::IncludeArrayItem;
            } else if path[0] == "include" {
                // `[include]`, `[include.foo]`, or `[[include.foo]]`: fail closed.
                return None;
            } else {
                section = Section::Other;
            }
        } else {
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if scanner.peek() != Some(b'=') {
                return None;
            }
            scanner.pos += 1;

            match section {
                Section::EnvTable => {
                    env_keys.insert(path[0].clone());
                    scanner.skip_value(0)?;
                }
                Section::Root => {
                    if path.len() == 1 && path[0] == "env" {
                        scanner.parse_env_inline_table(&mut env_keys)?;
                    } else if path.len() >= 2 && path[0] == "env" {
                        env_keys.insert(path[1].clone());
                        scanner.skip_value(0)?;
                    } else if path.len() == 1 && path[0] == "include" {
                        if include_kind != IncludeDefinitionKind::None {
                            return None;
                        }
                        include_kind = IncludeDefinitionKind::RootValue;
                        scanner.parse_include_value(&mut includes)?;
                    } else if path.len() >= 2 && path[0] == "include" {
                        return None;
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::IncludeArrayItem => {
                    let item = pending_include.as_mut()?;
                    if path.len() != 1 {
                        return None;
                    }
                    match path[0].as_str() {
                        "path" => {
                            if item.path.is_some() {
                                return None;
                            }
                            let parsed = scanner.parse_string()?;
                            if !is_valid_cargo_include_path(&parsed) {
                                return None;
                            }
                            item.path = Some(parsed);
                        }
                        "optional" => {
                            if item.optional.is_some() {
                                return None;
                            }
                            item.optional = Some(scanner.parse_bool()?);
                        }
                        _ => return None,
                    }
                }
                Section::EnvSubtable | Section::Other => {
                    scanner.skip_value(0)?;
                }
            }
            scanner.skip_line_tail()?;
        }
    }

    finish_pending_include(&mut pending_include, &mut includes)?;
    Some(ParsedCargoConfig { env_keys, includes })
}

/// Minimal workspace metadata extracted fail-closed from a `Cargo.toml` manifest.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ParsedWorkspaceManifest {
    pub(crate) has_workspace: bool,
    pub(crate) members: Vec<String>,
}

/// Fail-closed TOML parser for `[workspace]` presence and `[workspace] members = [...]` patterns
/// in `Cargo.toml`. Uses the full [`TomlScanner`] so multiline strings, inline tables, quoted
/// keys, and dotted keys (`workspace.members = [...]`) are handled accurately, returning `None`
/// on malformed or unsupported syntax so the metadata cache fails closed.
pub(crate) fn parse_workspace_manifest_toml(toml_text: &str) -> Option<ParsedWorkspaceManifest> {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Section {
        Root,
        Workspace,
        Other,
    }

    let mut scanner = TomlScanner::new(toml_text);
    let mut section = Section::Root;
    let mut has_workspace = false;
    let mut members: Option<Vec<String>> = None;

    loop {
        scanner.skip_ws_and_comments();
        let Some(b) = scanner.peek() else {
            break;
        };

        if b == b'[' {
            let is_array = scanner.starts_with(b"[[");
            scanner.pos += if is_array { 2 } else { 1 };
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if is_array {
                if !scanner.starts_with(b"]]") {
                    return None;
                }
                scanner.pos += 2;
            } else {
                if scanner.peek() != Some(b']') {
                    return None;
                }
                scanner.pos += 1;
            }
            scanner.skip_line_tail()?;

            if path[0] == "workspace" {
                if is_array && path.len() == 1 {
                    return None;
                }
                has_workspace = true;
                section = if !is_array && path.len() == 1 {
                    Section::Workspace
                } else {
                    Section::Other
                };
            } else {
                section = Section::Other;
            }
        } else {
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if scanner.peek() != Some(b'=') {
                return None;
            }
            scanner.pos += 1;

            match section {
                Section::Workspace => {
                    if path.len() == 1 && path[0] == "members" {
                        if members.is_some() {
                            return None;
                        }
                        members = Some(scanner.parse_string_array()?);
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::Root => {
                    if path.len() == 1 && path[0] == "workspace" {
                        has_workspace = true;
                        let inline_members = scanner.parse_workspace_inline_table()?;
                        if let Some(m) = inline_members {
                            if members.is_some() {
                                return None;
                            }
                            members = Some(m);
                        }
                    } else if path.len() == 2 && path[0] == "workspace" && path[1] == "members" {
                        has_workspace = true;
                        if members.is_some() {
                            return None;
                        }
                        members = Some(scanner.parse_string_array()?);
                    } else if path[0] == "workspace" {
                        has_workspace = true;
                        scanner.skip_value(0)?;
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::Other => {
                    scanner.skip_value(0)?;
                }
            }
            scanner.skip_line_tail()?;
        }
    }

    Some(ParsedWorkspaceManifest {
        has_workspace,
        members: members.unwrap_or_default(),
    })
}

/// Minimal package/lib metadata extracted fail-closed from a `Cargo.toml` manifest for
/// `--bin` leaf-replay dependency stamping.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ParsedPackageManifestSummary {
    pub(crate) saw_package: bool,
    pub(crate) package_name: Option<String>,
    pub(crate) lib_name: Option<String>,
    pub(crate) explicit_build_script: bool,
}

/// Fail-closed TOML parser for `[package]` (`name`, `build`) and `[lib]` (`name`) in `Cargo.toml`,
/// supporting quoted keys (`"name" = "domain"`, `'name' = 'domain'`), quoted/spaced headers,
/// dotted keys (`lib."name" = "domain"`), inline tables (`lib = { "name" = "domain" }`), and
/// multiline strings.
pub(crate) fn parse_package_manifest_summary_toml(
    toml_text: &str,
) -> Option<ParsedPackageManifestSummary> {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Section {
        Root,
        Package,
        Lib,
        Other,
    }

    let mut scanner = TomlScanner::new(toml_text);
    let mut section = Section::Root;
    let mut out = ParsedPackageManifestSummary::default();

    let parse_table_inline_fields = |scanner: &mut TomlScanner<'_>,
                                     target_is_package: bool,
                                     out: &mut ParsedPackageManifestSummary|
     -> Option<()> {
        scanner.skip_hws();
        if scanner.peek() != Some(b'{') {
            return None;
        }
        scanner.pos += 1;
        loop {
            scanner.skip_ws_and_comments();
            if scanner.peek() == Some(b'}') {
                scanner.pos += 1;
                return Some(());
            }
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if scanner.peek() != Some(b'=') {
                return None;
            }
            scanner.pos += 1;
            scanner.skip_hws();
            if path.len() == 1 && path[0] == "name" {
                let s = scanner.parse_string()?;
                if target_is_package {
                    out.saw_package = true;
                    out.package_name = Some(s);
                } else {
                    out.lib_name = Some(s);
                }
            } else if target_is_package && path.len() == 1 && path[0] == "build" {
                if scanner.starts_with(b"false") {
                    scanner.skip_value(0)?;
                } else {
                    out.explicit_build_script = true;
                    scanner.skip_value(0)?;
                }
            } else {
                scanner.skip_value(0)?;
            }
            scanner.skip_ws_and_comments();
            match scanner.peek() {
                Some(b',') => scanner.pos += 1,
                Some(b'}') => {
                    scanner.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    };

    loop {
        scanner.skip_ws_and_comments();
        let Some(b) = scanner.peek() else {
            break;
        };

        if b == b'[' {
            let is_array = scanner.starts_with(b"[[");
            scanner.pos += if is_array { 2 } else { 1 };
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if is_array {
                if !scanner.starts_with(b"]]") {
                    return None;
                }
                scanner.pos += 2;
            } else {
                if scanner.peek() != Some(b']') {
                    return None;
                }
                scanner.pos += 1;
            }
            scanner.skip_line_tail()?;

            section = if !is_array && path.len() == 1 && path[0] == "package" {
                out.saw_package = true;
                Section::Package
            } else if !is_array && path.len() == 1 && path[0] == "lib" {
                Section::Lib
            } else {
                Section::Other
            };
        } else {
            let path = scanner.parse_dotted_key()?;
            scanner.skip_hws();
            if scanner.peek() != Some(b'=') {
                return None;
            }
            scanner.pos += 1;
            scanner.skip_hws();

            match section {
                Section::Package => {
                    if path.len() == 1 && path[0] == "name" {
                        out.package_name = Some(scanner.parse_string()?);
                    } else if path.len() == 1 && path[0] == "build" {
                        let start = scanner.pos;
                        scanner.skip_value(0)?;
                        if scanner.bytes[start..scanner.pos].trim_ascii() != b"false" {
                            out.explicit_build_script = true;
                        }
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::Lib => {
                    if path.len() == 1 && path[0] == "name" {
                        out.lib_name = Some(scanner.parse_string()?);
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::Root => {
                    if path.len() == 1 && path[0] == "package" {
                        out.saw_package = true;
                        parse_table_inline_fields(&mut scanner, true, &mut out)?;
                    } else if path.len() == 1 && path[0] == "lib" {
                        parse_table_inline_fields(&mut scanner, false, &mut out)?;
                    } else if path.len() == 2 && path[0] == "package" && path[1] == "name" {
                        out.saw_package = true;
                        out.package_name = Some(scanner.parse_string()?);
                    } else if path.len() == 2 && path[0] == "package" && path[1] == "build" {
                        out.saw_package = true;
                        let start = scanner.pos;
                        scanner.skip_value(0)?;
                        if scanner.bytes[start..scanner.pos].trim_ascii() != b"false" {
                            out.explicit_build_script = true;
                        }
                    } else if path.len() == 2 && path[0] == "lib" && path[1] == "name" {
                        out.lib_name = Some(scanner.parse_string()?);
                    } else {
                        scanner.skip_value(0)?;
                    }
                }
                Section::Other => {
                    scanner.skip_value(0)?;
                }
            }
            scanner.skip_line_tail()?;
        }
    }

    Some(out)
}

struct TomlScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> TomlScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn skip_hws(&mut self) {
        while let Some(b' ' | b'\t') = self.peek() {
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => self.pos += 1,
                Some(b'#') => {
                    while let Some(ch) = self.peek() {
                        self.pos += 1;
                        if ch == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn skip_line_tail(&mut self) -> Option<()> {
        self.skip_hws();
        match self.peek() {
            None => Some(()),
            Some(b'\n') => {
                self.pos += 1;
                Some(())
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                Some(())
            }
            Some(b'#') => {
                while let Some(ch) = self.peek() {
                    self.pos += 1;
                    if ch == b'\n' {
                        break;
                    }
                }
                Some(())
            }
            Some(_) => None,
        }
    }

    fn parse_basic_escape(&mut self, out: &mut String) -> Option<()> {
        let esc = self.peek()?;
        self.pos += 1;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'b' => out.push('\u{0008}'),
            b'e' => out.push('\u{001B}'),
            b'f' => out.push('\u{000C}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'x' | b'u' | b'U' => {
                let n = match esc {
                    b'x' => 2,
                    b'u' => 4,
                    _ => 8,
                };
                if self.pos + n > self.bytes.len() {
                    return None;
                }
                let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + n]).ok()?;
                if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                self.pos += n;
                let code = u32::from_str_radix(hex, 16).ok()?;
                out.push(char::from_u32(code)?);
            }
            _ => return None,
        }
        Some(())
    }

    fn parse_basic_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Some(out),
                b'\n' | b'\r' => return None,
                b'\\' => self.parse_basic_escape(&mut out)?,
                _ => {
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..]).ok()?;
                    let ch = s.chars().next()?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        None
    }

    fn parse_literal_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'\'') {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'\'' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                self.pos += 1;
                return Some(s.to_owned());
            }
            if b == b'\n' || b == b'\r' {
                return None;
            }
            self.pos += 1;
        }
        None
    }

    fn parse_multiline_basic_string(&mut self) -> Option<String> {
        if !self.starts_with(b"\"\"\"") {
            return None;
        }
        self.pos += 3;
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        } else if self.starts_with(b"\r\n") {
            self.pos += 2;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            if self.starts_with(b"\"\"\"") {
                self.pos += 3;
                let mut extra = 0usize;
                while self.peek() == Some(b'"') {
                    self.pos += 1;
                    extra += 1;
                }
                if extra > 2 {
                    return None;
                }
                for _ in 0..extra {
                    out.push('"');
                }
                return Some(out);
            }
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'\\' {
                let next = self.peek()?;
                if matches!(next, b' ' | b'\t' | b'\r' | b'\n') {
                    let mut saw_newline = false;
                    while let Some(ws) = self.peek() {
                        match ws {
                            b' ' | b'\t' => self.pos += 1,
                            b'\n' => {
                                saw_newline = true;
                                self.pos += 1;
                            }
                            b'\r' => {
                                if self.bytes.get(self.pos + 1) == Some(&b'\n') {
                                    saw_newline = true;
                                    self.pos += 2;
                                } else {
                                    return None;
                                }
                            }
                            _ => break,
                        }
                    }
                    if !saw_newline {
                        return None;
                    }
                } else {
                    self.parse_basic_escape(&mut out)?;
                }
            } else {
                let start = self.pos - 1;
                let s = std::str::from_utf8(&self.bytes[start..]).ok()?;
                let ch = s.chars().next()?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        None
    }

    fn parse_multiline_literal_string(&mut self) -> Option<String> {
        if !self.starts_with(b"'''") {
            return None;
        }
        self.pos += 3;
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        } else if self.starts_with(b"\r\n") {
            self.pos += 2;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            if self.starts_with(b"'''") {
                let end = self.pos;
                self.pos += 3;
                let mut extra = 0usize;
                while self.peek() == Some(b'\'') {
                    self.pos += 1;
                    extra += 1;
                }
                if extra > 2 {
                    return None;
                }
                let mut out = std::str::from_utf8(&self.bytes[start..end])
                    .ok()?
                    .to_owned();
                for _ in 0..extra {
                    out.push('\'');
                }
                return Some(out);
            }
            self.pos += 1;
        }
        None
    }

    fn parse_string(&mut self) -> Option<String> {
        self.skip_hws();
        if self.starts_with(b"\"\"\"") {
            return self.parse_multiline_basic_string();
        }
        if self.starts_with(b"'''") {
            return self.parse_multiline_literal_string();
        }
        match self.peek()? {
            b'"' => self.parse_basic_string(),
            b'\'' => self.parse_literal_string(),
            _ => None,
        }
    }

    fn parse_bool(&mut self) -> Option<bool> {
        self.skip_hws();
        let (val, len) = if self.starts_with(b"true") {
            (true, 4)
        } else if self.starts_with(b"false") {
            (false, 5)
        } else {
            return None;
        };
        let next = self.bytes.get(self.pos + len).copied();
        if !matches!(
            next,
            None | Some(b' ' | b'\t' | b'\r' | b'\n' | b'#' | b',' | b'}' | b']')
        ) {
            return None;
        }
        self.pos += len;
        Some(val)
    }

    fn skip_multiline_basic_string(&mut self) -> Option<()> {
        if !self.starts_with(b"\"\"\"") {
            return None;
        }
        self.pos += 3;
        while self.pos < self.bytes.len() {
            if self.starts_with(b"\"\"\"") {
                self.pos += 3;
                // TOML allows up to 2 extra quotes at the end of a multiline basic string.
                let mut extra = 0;
                while extra < 2 && self.peek() == Some(b'"') {
                    self.pos += 1;
                    extra += 1;
                }
                return Some(());
            }
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'\\' {
                let next = self.peek()?;
                if matches!(next, b' ' | b'\t' | b'\r' | b'\n') {
                    while let Some(b' ' | b'\t' | b'\r' | b'\n') = self.peek() {
                        self.pos += 1;
                    }
                } else {
                    self.pos += 1;
                }
            }
        }
        None
    }

    fn skip_multiline_literal_string(&mut self) -> Option<()> {
        if !self.starts_with(b"'''") {
            return None;
        }
        self.pos += 3;
        while self.pos < self.bytes.len() {
            if self.starts_with(b"'''") {
                self.pos += 3;
                let mut extra = 0;
                while extra < 2 && self.peek() == Some(b'\'') {
                    self.pos += 1;
                    extra += 1;
                }
                return Some(());
            }
            self.pos += 1;
        }
        None
    }

    fn parse_key_segment(&mut self) -> Option<String> {
        self.skip_hws();
        match self.peek()? {
            b'"' => self.parse_basic_string(),
            b'\'' => self.parse_literal_string(),
            _ => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return None;
                }
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .ok()
                    .map(str::to_owned)
            }
        }
    }

    fn parse_dotted_key(&mut self) -> Option<Vec<String>> {
        let mut segs = vec![self.parse_key_segment()?];
        loop {
            self.skip_hws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
                segs.push(self.parse_key_segment()?);
            } else {
                break;
            }
        }
        Some(segs)
    }

    fn skip_value(&mut self, depth: usize) -> Option<()> {
        if depth > 64 {
            return None;
        }
        self.skip_hws();
        if self.starts_with(b"\"\"\"") {
            return self.skip_multiline_basic_string();
        }
        if self.starts_with(b"'''") {
            return self.skip_multiline_literal_string();
        }
        match self.peek()? {
            b'"' => self.parse_basic_string().map(|_| ()),
            b'\'' => self.parse_literal_string().map(|_| ()),
            b'[' => {
                self.pos += 1;
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Some(());
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws_and_comments();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Some(());
                }
                loop {
                    self.skip_ws_and_comments();
                    let _ = self.parse_dotted_key()?;
                    self.skip_hws();
                    if self.peek() != Some(b'=') {
                        return None;
                    }
                    self.pos += 1;
                    self.skip_value(depth + 1)?;
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_ws_and_comments();
                            if self.peek() == Some(b'}') {
                                self.pos += 1;
                                return Some(());
                            }
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'\n' | b'\r' | b'#' | b',' | b']' | b'}' => None,
            _ => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if matches!(b, b'\n' | b'\r' | b'#' | b',' | b']' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
                (self.pos > start).then_some(())
            }
        }
    }

    fn parse_env_inline_table(&mut self, env_keys: &mut BTreeSet<String>) -> Option<()> {
        self.skip_hws();
        if self.peek() != Some(b'{') {
            return None;
        }
        self.pos += 1;
        self.skip_ws_and_comments();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(());
        }
        loop {
            self.skip_ws_and_comments();
            let key = self.parse_dotted_key()?;
            env_keys.insert(key[0].clone());
            self.skip_hws();
            if self.peek() != Some(b'=') {
                return None;
            }
            self.pos += 1;
            self.skip_value(1)?;
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Some(());
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn parse_include_inline_table(&mut self) -> Option<CargoConfigInclude> {
        self.skip_hws();
        if self.peek() != Some(b'{') {
            return None;
        }
        self.pos += 1;
        self.skip_ws_and_comments();
        if self.peek() == Some(b'}') {
            return None;
        }
        let mut path: Option<String> = None;
        let mut optional: Option<bool> = None;
        loop {
            self.skip_ws_and_comments();
            let key = self.parse_dotted_key()?;
            if key.len() != 1 {
                return None;
            }
            self.skip_hws();
            if self.peek() != Some(b'=') {
                return None;
            }
            self.pos += 1;
            match key[0].as_str() {
                "path" => {
                    if path.is_some() {
                        return None;
                    }
                    let parsed = self.parse_string()?;
                    if !is_valid_cargo_include_path(&parsed) {
                        return None;
                    }
                    path = Some(parsed);
                }
                "optional" => {
                    if optional.is_some() {
                        return None;
                    }
                    optional = Some(self.parse_bool()?);
                }
                _ => return None,
            }
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        break;
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return None,
            }
        }
        Some(CargoConfigInclude {
            path: path?,
            optional: optional.unwrap_or(false),
        })
    }

    fn parse_string_array(&mut self) -> Option<Vec<String>> {
        self.skip_hws();
        if self.peek() != Some(b'[') {
            return None;
        }
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Some(out);
            }
            out.push(self.parse_string()?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Some(out);
                }
                _ => return None,
            }
        }
    }

    fn parse_workspace_inline_table(&mut self) -> Option<Option<Vec<String>>> {
        self.skip_hws();
        if self.peek() != Some(b'{') {
            return None;
        }
        self.pos += 1;
        self.skip_ws_and_comments();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(None);
        }
        let mut members: Option<Vec<String>> = None;
        loop {
            self.skip_ws_and_comments();
            let key = self.parse_dotted_key()?;
            self.skip_hws();
            if self.peek() != Some(b'=') {
                return None;
            }
            self.pos += 1;
            if key.len() == 1 && key[0] == "members" {
                if members.is_some() {
                    return None;
                }
                members = Some(self.parse_string_array()?);
            } else {
                self.skip_value(1)?;
            }
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Some(members);
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Some(members);
                }
                _ => return None,
            }
        }
    }

    fn parse_include_value(&mut self, includes: &mut Vec<CargoConfigInclude>) -> Option<()> {
        self.skip_hws();
        match self.peek()? {
            b'"' | b'\'' => {
                let path = self.parse_string()?;
                if !is_valid_cargo_include_path(&path) {
                    return None;
                }
                includes.push(CargoConfigInclude {
                    path,
                    optional: false,
                });
                Some(())
            }
            b'{' => {
                includes.push(self.parse_include_inline_table()?);
                Some(())
            }
            b'[' => {
                self.pos += 1;
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Some(());
                    }
                    let entry = match self.peek()? {
                        b'"' | b'\'' => {
                            let path = self.parse_string()?;
                            if !is_valid_cargo_include_path(&path) {
                                return None;
                            }
                            CargoConfigInclude {
                                path,
                                optional: false,
                            }
                        }
                        b'{' => self.parse_include_inline_table()?,
                        _ => return None,
                    };
                    includes.push(entry);
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            _ => None,
        }
    }
}
