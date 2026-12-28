//! Source map and dev-ESM parts URL rewriting for published JavaScript outputs.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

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

/// Zero-copy string wrapper that borrows unescaped JSON strings directly from the source map input.
struct BorrowedStr<'a>(Cow<'a, str>);

impl<'de> Deserialize<'de> for BorrowedStr<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct StrVisitor;
        impl<'de> Visitor<'de> for StrVisitor {
            type Value = BorrowedStr<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                v: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(StrVisitor)
    }
}

impl Serialize for BorrowedStr<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_ref())
    }
}

enum SourceEntry<'a> {
    Str(BorrowedStr<'a>),
    Null,
}

impl<'de> Deserialize<'de> for SourceEntry<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct EntryVisitor;
        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = SourceEntry<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or null")
            }

            fn visit_none<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(SourceEntry::Null)
            }

            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(SourceEntry::Null)
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(SourceEntry::Str(BorrowedStr(Cow::Borrowed(v))))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(SourceEntry::Str(BorrowedStr(Cow::Owned(v.to_owned()))))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                v: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(SourceEntry::Str(BorrowedStr(Cow::Owned(v))))
            }
        }
        deserializer.deserialize_any(EntryVisitor)
    }
}

impl Serialize for SourceEntry<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Str(s) => s.serialize(serializer),
            Self::Null => serializer.serialize_none(),
        }
    }
}

struct BorrowedStrList<'a>(Vec<BorrowedStr<'a>>);

impl<'de> Deserialize<'de> for BorrowedStrList<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ListVisitor;
        impl<'de> Visitor<'de> for ListVisitor {
            type Value = BorrowedStrList<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an array of strings")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element::<BorrowedStr<'de>>()? {
                    out.push(item);
                }
                Ok(BorrowedStrList(out))
            }
        }
        deserializer.deserialize_seq(ListVisitor)
    }
}

impl Serialize for BorrowedStrList<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

struct SourceEntryList<'a>(Vec<SourceEntry<'a>>);

impl<'de> Deserialize<'de> for SourceEntryList<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ListVisitor;
        impl<'de> Visitor<'de> for ListVisitor {
            type Value = SourceEntryList<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an array of strings or nulls")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element::<SourceEntry<'de>>()? {
                    out.push(item);
                }
                Ok(SourceEntryList(out))
            }
        }
        deserializer.deserialize_seq(ListVisitor)
    }
}

impl Serialize for SourceEntryList<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

/// Typed Source Map v3 representation that borrows `"mappings"`, `"names"`, `"sources"`, and
/// `"sourcesContent"` zero-copy from the input JSON string and skips `"sourcesContent"` entirely
/// when `strip_sources_content` is set.
struct SourceMapDoc<'a> {
    version: Option<u32>,
    file: Option<BorrowedStr<'a>>,
    source_root: Option<BorrowedStr<'a>>,
    sources: Option<SourceEntryList<'a>>,
    sources_content: Option<SourceEntryList<'a>>,
    names: Option<BorrowedStrList<'a>>,
    mappings: Option<BorrowedStr<'a>>,
    extra: BTreeMap<String, serde_json::Value>,
}

struct SourceMapSeed {
    strip_sources_content: bool,
}

impl<'de> DeserializeSeed<'de> for SourceMapSeed {
    type Value = SourceMapDoc<'de>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct DocVisitor {
            strip_sources_content: bool,
        }
        impl<'de> Visitor<'de> for DocVisitor {
            type Value = SourceMapDoc<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a source map JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut doc = SourceMapDoc {
                    version: None,
                    file: None,
                    source_root: None,
                    sources: None,
                    sources_content: None,
                    names: None,
                    mappings: None,
                    extra: BTreeMap::new(),
                };
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "version" => doc.version = Some(map.next_value()?),
                        "file" => doc.file = map.next_value()?,
                        "sourceRoot" => doc.source_root = map.next_value()?,
                        "sources" => doc.sources = map.next_value()?,
                        "sourcesContent" => {
                            if self.strip_sources_content {
                                let _: IgnoredAny = map.next_value()?;
                            } else {
                                doc.sources_content = map.next_value()?;
                            }
                        }
                        "names" => doc.names = map.next_value()?,
                        "mappings" => doc.mappings = map.next_value()?,
                        other => {
                            doc.extra.insert(other.to_owned(), map.next_value()?);
                        }
                    }
                }
                Ok(doc)
            }
        }
        deserializer.deserialize_map(DocVisitor {
            strip_sources_content: self.strip_sources_content,
        })
    }
}

struct ShiftedMappings<'a> {
    shift_lines: usize,
    raw: &'a str,
}

impl Serialize for ShiftedMappings<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if self.shift_lines == 0 {
            serializer.serialize_str(self.raw)
        } else {
            let mut shifted = String::with_capacity(self.shift_lines + self.raw.len());
            for _ in 0..self.shift_lines {
                shifted.push(';');
            }
            shifted.push_str(self.raw);
            serializer.serialize_str(&shifted)
        }
    }
}

struct PublishableSourceMap<'a> {
    doc: &'a SourceMapDoc<'a>,
    shift_lines: usize,
}

impl Serialize for PublishableSourceMap<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let doc = self.doc;
        let len = usize::from(doc.version.is_some())
            + usize::from(doc.file.is_some())
            + usize::from(doc.source_root.is_some())
            + usize::from(doc.sources.is_some())
            + usize::from(doc.sources_content.is_some())
            + usize::from(doc.names.is_some())
            + usize::from(doc.mappings.is_some())
            + doc.extra.len();
        let mut map = serializer.serialize_map(Some(len))?;
        if let Some(version) = doc.version {
            map.serialize_entry("version", &version)?;
        }
        if let Some(ref file) = doc.file {
            map.serialize_entry("file", file)?;
        }
        if let Some(ref source_root) = doc.source_root {
            map.serialize_entry("sourceRoot", source_root)?;
        }
        if let Some(ref sources) = doc.sources {
            map.serialize_entry("sources", sources)?;
        }
        if let Some(ref sources_content) = doc.sources_content {
            map.serialize_entry("sourcesContent", sources_content)?;
        }
        if let Some(ref names) = doc.names {
            map.serialize_entry("names", names)?;
        }
        if let Some(ref mappings) = doc.mappings {
            map.serialize_entry(
                "mappings",
                &ShiftedMappings {
                    shift_lines: self.shift_lines,
                    raw: mappings.0.as_ref(),
                },
            )?;
        }
        for (k, v) in &doc.extra {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Rewrite a source map for publication into `out_dir`: updates `"file"`, resolves workspace
/// `"sources"` relative to `out_dir` (and redacts external absolute local paths), and optionally
/// strips `sourcesContent` for npm packages.
#[cfg(test)]
pub fn rewrite_source_map_for_publish(
    map_json: &str,
    new_js_file: &str,
    out_dir: &Path,
    workspace_root: &Path,
    strip_sources_content: bool,
) -> Result<String> {
    rewrite_source_map_for_publish_shifted(
        map_json,
        new_js_file,
        out_dir,
        workspace_root,
        strip_sources_content,
        0,
    )
}

/// Rewrite a source map for publication into `out_dir` in a single parse/serialize pass:
/// updates `"file"`, resolves workspace `"sources"` relative to `out_dir` (redacting external
/// absolute paths), optionally strips `"sourcesContent"`, and shifts `"mappings"` down by
/// `shift_lines` (e.g. when `"use client";\n` was prepended to the JS output).
pub(super) fn rewrite_source_map_for_publish_shifted(
    map_json: &str,
    new_js_file: &str,
    out_dir: &Path,
    workspace_root: &Path,
    strip_sources_content: bool,
    shift_lines: usize,
) -> Result<String> {
    let mut de = serde_json::Deserializer::from_str(map_json);
    let mut doc = SourceMapSeed {
        strip_sources_content,
    }
    .deserialize(&mut de)
    .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    de.end()
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;

    doc.file = Some(BorrowedStr(Cow::Borrowed(new_js_file)));
    if let Some(ref mut sources) = doc.sources {
        let canon_ws =
            fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
        let canon_out = fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
        for entry in &mut sources.0 {
            if let SourceEntry::Str(raw) = entry {
                let normalized = normalize_source_map_entry(
                    raw.0.as_ref(),
                    workspace_root,
                    &canon_ws,
                    &canon_out,
                );
                *raw = BorrowedStr(Cow::Owned(normalized));
            }
        }
    }

    let publishable = PublishableSourceMap {
        doc: &doc,
        shift_lines,
    };
    serde_json::to_string(&publishable).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

fn normalize_source_map_entry(
    raw: &str,
    workspace_root: &Path,
    canon_ws: &Path,
    canon_out: &Path,
) -> String {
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

    // Fast path for external cargo registry and rustc stdlib sources outside the workspace:
    // avoid per-entry `fs::canonicalize` syscalls when the path clearly lies outside `workspace_root`.
    let skip_canonicalize = is_abs
        && !abs_path.starts_with(canon_ws)
        && !abs_path.starts_with(workspace_root)
        && (posix_raw.contains("/registry/src/") || posix_raw.contains("/library/"));

    if !skip_canonicalize {
        let canon_src = fs::canonicalize(&abs_path).unwrap_or(abs_path);
        if canon_src.starts_with(canon_ws) {
            if let Some(rel) = relative_posix_path(canon_out, &canon_src) {
                return rel;
            }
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
