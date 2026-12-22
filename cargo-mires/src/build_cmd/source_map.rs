//! Source map and dev-ESM parts URL rewriting for published JavaScript outputs.

use std::fs;
use std::path::Path;

use crate::error::{MiresError, Result};

/// Rewrite `./<from_dir>/` specifiers inside a dev-ESM entry barrel to `./<to_dir>/`.
pub fn rewrite_dev_parts_dir_imports(js: &str, from_dir: &str, to_dir: &str) -> String {
    if from_dir == to_dir {
        return js.to_owned();
    }
    let dq_from = format!("\"./{from_dir}/");
    let dq_to = format!("\"./{to_dir}/");
    let sq_from = format!("'./{from_dir}/");
    let sq_to = format!("'./{to_dir}/");
    js.replace(&dq_from, &dq_to).replace(&sq_from, &sq_to)
}

/// Rewrite a trailing `//# sourceMappingURL=...` comment to point at `new_map_name`.
pub fn rewrite_source_mapping_url(js: &str, new_map_name: &str) -> String {
    const PREFIX: &str = "//# sourceMappingURL=";
    let trimmed = js.trim_end_matches(['\r', '\n']);
    let trailing_newlines = &js[trimmed.len()..];

    let Some(last_line_start) = trimmed.rfind('\n').map_or(Some(0), |pos| Some(pos + 1)) else {
        return js.to_owned();
    };
    let last_line = &trimmed[last_line_start..];
    if !last_line.starts_with(PREFIX) {
        return js.to_owned();
    }

    let mut out = String::with_capacity(js.len() + new_map_name.len());
    out.push_str(&trimmed[..last_line_start]);
    out.push_str(PREFIX);
    out.push_str(new_map_name);
    out.push_str(trailing_newlines);
    out
}

/// Rewrite a source map for publication into `out_dir`: updates `"file"`, resolves workspace
/// `"sources"` relative to `out_dir` (and redacts external absolute local paths), and optionally
/// strips `sourcesContent` for npm packages.
pub fn rewrite_source_map_for_publish(
    map_json: &str,
    new_js_file: &str,
    out_dir: &Path,
    workspace_root: &Path,
    strip_sources_content: bool,
) -> Result<String> {
    let mut value: serde_json::Value = serde_json::from_str(map_json)
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "file".to_owned(),
            serde_json::Value::String(new_js_file.to_owned()),
        );
        if let Some(sources) = obj.get_mut("sources").and_then(|v| v.as_array_mut()) {
            for entry in sources.iter_mut() {
                if let Some(raw) = entry.as_str() {
                    let normalized = normalize_source_map_entry(raw, out_dir, workspace_root);
                    *entry = serde_json::Value::String(normalized);
                }
            }
        }
        if strip_sources_content {
            obj.remove("sourcesContent");
        }
    }
    serde_json::to_string(&value).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

pub(super) fn shift_source_map_lines(map_json: &str, lines: usize) -> Result<String> {
    if lines == 0 {
        return Ok(map_json.to_owned());
    }
    let mut value: serde_json::Value = serde_json::from_str(map_json)
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    if let Some(mappings) = value
        .as_object()
        .and_then(|obj| obj.get("mappings"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
    {
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "mappings".to_owned(),
                serde_json::Value::String(format!("{}{mappings}", ";".repeat(lines))),
            );
        }
    }
    serde_json::to_string(&value).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

fn normalize_source_map_entry(raw: &str, out_dir: &Path, workspace_root: &Path) -> String {
    if raw.starts_with('<') || raw.contains("://") {
        return raw.to_owned();
    }
    let posix_raw = raw.replace('\\', "/");
    let candidate = Path::new(raw);
    let looks_windows_abs = posix_raw.len() >= 3
        && posix_raw.as_bytes()[0].is_ascii_alphabetic()
        && posix_raw.as_bytes()[1] == b':'
        && posix_raw.as_bytes()[2] == b'/';
    let is_abs = candidate.is_absolute() || posix_raw.starts_with('/') || looks_windows_abs;
    let abs_path = if is_abs {
        candidate.to_path_buf()
    } else {
        workspace_root.join(candidate)
    };
    let canon_ws =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let canon_out = fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
    let canon_src = fs::canonicalize(&abs_path).unwrap_or(abs_path);

    if canon_src.starts_with(&canon_ws) {
        if let Some(rel) = relative_posix_path(&canon_out, &canon_src) {
            return rel;
        }
    }
    if is_abs {
        // Avoid leaking local user home directories / absolute filesystem paths.
        if let Some(marker_pos) = posix_raw.find("/registry/src/") {
            let tail = &posix_raw[marker_pos + "/registry/src/".len()..];
            if let Some((_, crate_rel)) = tail.split_once('/') {
                return format!("cargo://{crate_rel}");
            }
        }
        if let Some(marker_pos) = posix_raw.find("/library/") {
            return format!("rustc://{}", &posix_raw[marker_pos + 1..]);
        }
        if let Some(name) = posix_raw.rsplit('/').next().filter(|s| !s.is_empty()) {
            return format!("<external>/{name}");
        }
    }
    posix_raw
}

fn relative_posix_path(from_dir: &Path, to_file: &Path) -> Option<String> {
    use std::path::Component;

    let from_comps: Vec<Component<'_>> = from_dir.components().collect();
    let to_comps: Vec<Component<'_>> = to_file.components().collect();
    if from_comps.first() != to_comps.first() {
        return None;
    }
    let mut common = 0usize;
    while common < from_comps.len()
        && common < to_comps.len()
        && from_comps[common] == to_comps[common]
    {
        common += 1;
    }
    let mut parts: Vec<String> = Vec::new();
    for comp in &from_comps[common..] {
        if matches!(comp, Component::Normal(_)) {
            parts.push("..".to_owned());
        }
    }
    for comp in &to_comps[common..] {
        if let Component::Normal(seg) = comp {
            parts.push(seg.to_string_lossy().into_owned());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}
