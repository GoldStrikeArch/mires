//! Source maps, version 3: the `.map` file that lets a browser step through the Rust.
//!
//! The map is assembled at link time, from the per item entries `item.rs` stores in each object
//! file. That is the only place it can be assembled: an item's line number in the finished program
//! is not known until the reachability walk has decided what is in it, and an item that came out of
//! an rlib was printed in a different compilation altogether. Rebasing is a single addition —
//! every item's JavaScript starts at the beginning of a line — so the entries an object carries are
//! line-relative and the columns are already final.
//!
//! # What the map says
//!
//! * `sources` are file names as rustc spells them in a diagnostic, so `--remap-path-prefix`
//!   applies. `sourcesContent` carries the text of every one this compilation still has in its
//!   source map and the source text retained in dependency objects. Unavailable legacy sources
//!   remain `null`.
//! * `names` is the Rust name behind an emitted one: the function's def path, and every local whose
//!   spelling had to change (`self$1` for the second inlined `self`). Chrome reads the name off the
//!   mapping covering the identifier, which is why `jsast.rs` opens a fresh mapping right after
//!   one.
//! * every generated line gets a mapping at column 0. Firefox stops a mapping at the end of its
//!   line, so a run of lines from one Rust statement needs the mapping repeated (js_of_ocaml does
//!   the same, `js_output.ml`); and a line with nothing to say maps to `GENERATED`, a source that
//!   exists only to be named in `ignoreList`. That is the blackboxing trick: the prologue, the
//!   dispatch scaffolding and the stubs are code no Rust programmer wrote, and a debugger that is
//!   told so steps over them instead of into them.

use std::collections::{BTreeMap, HashMap};

use rcgjs_object::ident::push_json_string as push_string;
use rcgjs_object::item::{ItemMap, LinkItem, MapSegment};

use crate::jsast::Mapping;

/// Interns the sources and names of `mappings` into the compact [`ItemMap`] the object stores.
///
/// Used when lowering or synthesizing declarations at link time so every item's source map uses
/// one canonical table interning order.
pub fn item_map(mappings: Vec<Mapping>) -> ItemMap {
    let mut map = ItemMap {
        sources: Vec::new(),
        names: Vec::new(),
        segments: Vec::with_capacity(mappings.len()),
    };
    let mut source_index: HashMap<String, u32> = HashMap::new();
    let mut name_index: HashMap<String, u32> = HashMap::new();
    for mapping in mappings {
        let source = intern_table(&mut map.sources, &mut source_index, mapping.loc.file);
        let name = mapping
            .name
            .map(|name| intern_table(&mut map.names, &mut name_index, name));
        map.segments.push(MapSegment {
            line: mapping.gen_line,
            col: mapping.gen_col,
            source,
            src_line: mapping.loc.line,
            src_col: mapping.loc.col,
            name,
        });
    }
    map
}

fn intern_table(list: &mut Vec<String>, index: &mut HashMap<String, u32>, value: String) -> u32 {
    if let Some(&id) = index.get(&value) {
        return id;
    }
    let id = list.len() as u32;
    list.push(value.clone());
    index.insert(value, id);
    id
}

/// The stand-in source for generated glue: mapped so that no line is unattributed, and named in
/// `ignoreList` so that a debugger steps over it.
const GENERATED: &str = "<rustc_codegen_js generated>";

/// Builds the JSON of the map for a finished program.
///
/// `starts` is the line each item begins on, as [`rcgjs_object::item::write_program`] reported it, and
/// `file` is the name of the JavaScript the map describes.
pub fn build(
    sources_text: &BTreeMap<String, String>,
    program: &str,
    items: &[&LinkItem],
    starts: &[u32],
    file: &str,
) -> String {
    let mut sources: Vec<String> = vec![GENERATED.to_owned()];
    let mut names: Vec<String> = Vec::new();
    let mut segments: Vec<MapSegment> = Vec::new();

    for (item, start) in items.iter().zip(starts) {
        let map = &item.map;
        // Both tables are per item and tiny; the global index of each entry is looked up once.
        let source_index: Vec<u32> = map
            .sources
            .iter()
            .map(|source| intern(&mut sources, source))
            .collect();
        let name_index: Vec<u32> = map
            .names
            .iter()
            .map(|name| intern(&mut names, name))
            .collect();

        for &segment in &map.segments {
            // An entry pointing outside its own item's tables is a corrupt object; skipping it
            // costs a stepping stop, where trusting it would put the whole map out of step.
            let Some(&source) = source_index.get(segment.source as usize) else {
                continue;
            };
            let name = match segment.name {
                Some(index) => match name_index.get(index as usize) {
                    Some(&index) => Some(index),
                    None => continue,
                },
                None => None,
            };
            segments.push(MapSegment {
                line: segment.line + start,
                col: segment.col,
                source,
                // A `Loc`'s line is 1 based, as a diagnostic prints it; a map's is 0 based.
                src_line: segment.src_line.saturating_sub(1),
                src_col: segment.src_col,
                name,
            });
        }
    }

    // The entries of one item are in printing order and the items are in program order, so this
    // sort has nothing to do; it is what makes that an observation rather than an assumption.
    segments.sort_by_key(|segment| (segment.line, segment.col));

    let mappings = encode(program, &segments, starts);
    let contents = source_contents(sources_text, &sources);

    let mut json = String::with_capacity(mappings.len() + 4096);
    json.push_str("{\"version\":3,\"file\":");
    push_string(&mut json, file);
    json.push_str(",\"sources\":[");
    for (i, source) in sources.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_string(&mut json, source);
    }
    json.push_str("],\"sourcesContent\":[");
    for (i, content) in contents.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        match content {
            Some(text) => push_string(&mut json, text),
            None => json.push_str("null"),
        }
    }
    json.push_str("],\"names\":[");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_string(&mut json, name);
    }
    // The generated source is always index 0, and always the one to step over.
    json.push_str("],\"ignoreList\":[0],\"mappings\":");
    push_string(&mut json, &mappings);
    json.push_str("}\n");
    json
}

/// The index of `value` in `list`, appending it if it is not there yet.
fn intern(list: &mut Vec<String>, value: &str) -> u32 {
    match list.iter().position(|entry| entry == value) {
        Some(index) => index as u32,
        None => {
            list.push(value.to_owned());
            (list.len() - 1) as u32
        }
    }
}

/// The text of each source, for the ones this compilation still holds.
///
/// The lookup is by the name the entry was recorded under, which is the name rustc would print in a
/// diagnostic — the same spelling on both sides, remapping included. Embedding the text is what
/// makes stepping work from a `file://` page and from a build directory that is nowhere near the
/// sources. A source unavailable from the current session and dependency objects remains `null`.
fn source_contents(by_name: &BTreeMap<String, String>, sources: &[String]) -> Vec<Option<String>> {
    sources
        .iter()
        .map(|source| {
            if source == GENERATED {
                Some("// generated by rustc_codegen_js\n".to_owned())
            } else {
                by_name.get(source).cloned()
            }
        })
        .collect()
}

/// A single VLQ-encodable source-map segment on a generated line (Source Map v3 / ECMA-426).
///
/// Source Map v3 allows only 1-field (unmapped generated column), 4-field (mapped source
/// position), or 5-field (mapped source position + original identifier name) segments; invalid
/// combinations such as a symbol name without a source coordinate are unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodedSegment {
    /// 1-field segment carrying only a 0-based generated column with no source attribution.
    GeneratedOnly {
        /// 0-based column in the generated line.
        gen_col: u32,
    },
    /// 4- or 5-field segment mapping a generated column to an original source coordinate (and
    /// optional interned original identifier name).
    Mapped {
        /// 0-based column in the generated line.
        gen_col: u32,
        /// Index into the map's `sources` table (`0` is the blackboxed generated source).
        source: u32,
        /// 0-based line in the original source.
        src_line: u32,
        /// 0-based column in the original source.
        src_col: u32,
        /// Optional index into the map's `names` table.
        name: Option<u32>,
    },
}

impl EncodedSegment {
    /// Segment attributed to the blackboxed `<rustc_codegen_js generated>` source at 0:0.
    #[must_use]
    pub const fn generated_glue(gen_col: u32) -> Self {
        Self::Mapped {
            gen_col,
            source: 0,
            src_line: 0,
            src_col: 0,
            name: None,
        }
    }

    /// Converts an interned [`MapSegment`] (whose `src_line` is already 0-based) into a mapped
    /// [`EncodedSegment`].
    #[must_use]
    pub const fn from_map_segment(segment: &MapSegment) -> Self {
        Self::Mapped {
            gen_col: segment.col,
            source: segment.source,
            src_line: segment.src_line,
            src_col: segment.src_col,
            name: segment.name,
        }
    }

    /// Returns this segment anchored at a different generated column on the current line.
    #[must_use]
    pub const fn at_col(self, gen_col: u32) -> Self {
        match self {
            Self::GeneratedOnly { .. } => Self::GeneratedOnly { gen_col },
            Self::Mapped {
                source,
                src_line,
                src_col,
                name,
                ..
            } => Self::Mapped {
                gen_col,
                source,
                src_line,
                src_col,
                name,
            },
        }
    }
}

/// VLQ-encodes the segments, giving every generated line a mapping at column 0.
fn encode(program: &str, segments: &[MapSegment], starts: &[u32]) -> String {
    let total = line_count(program);
    let boundaries: std::collections::HashSet<u32> = starts.iter().copied().collect();

    let generated = EncodedSegment::generated_glue(0);

    let mut out = String::new();
    let mut next = 0usize;
    let mut cursor = VlqCursor::default();
    // The mapping in effect at the end of the line before: what a line with nothing of its own
    // repeats, which is the Firefox workaround and the blackboxing rule in one.
    let mut carry = generated;

    for line in 0..total {
        if line > 0 {
            out.push(';');
        }
        // An item's first line starts afresh: the blank line and the header comment above it are
        // not a continuation of the item before, they are glue.
        if boundaries.contains(&line) {
            carry = generated;
        }

        let first = next;
        while next < segments.len() && segments[next].line == line {
            next += 1;
        }
        let on_line = &segments[first..next];

        cursor.reset_col();
        let mut wrote = false;
        // A line with nothing of its own repeats what was in effect, at column 0. A line that has
        // a mapping needs no filler: everything before its first column already resolves to the
        // mapping before it, and the indentation is not somewhere a debugger stops.
        if on_line.is_empty() {
            cursor.write_segment(&mut out, carry.at_col(0));
            wrote = true;
        }
        for segment in on_line {
            if wrote {
                out.push(',');
            }
            cursor.write_segment(&mut out, EncodedSegment::from_map_segment(segment));
            wrote = true;
        }
        if let Some(last) = on_line.last() {
            carry = EncodedSegment::from_map_segment(last);
        }
    }

    out
}

/// Running VLQ delta state across encoded source-map segments.
#[derive(Default)]
struct VlqCursor {
    col: i64,
    source: i64,
    src_line: i64,
    src_col: i64,
    name: i64,
}

impl VlqCursor {
    fn reset_col(&mut self) {
        self.col = 0;
    }

    fn write_segment(&mut self, out: &mut String, segment: EncodedSegment) {
        match segment {
            EncodedSegment::GeneratedOnly { gen_col } => {
                let col = i64::from(gen_col);
                vlq(out, col - self.col);
                self.col = col;
            }
            EncodedSegment::Mapped {
                gen_col,
                source,
                src_line,
                src_col,
                name,
            } => {
                let col = i64::from(gen_col);
                let source = i64::from(source);
                let src_line = i64::from(src_line);
                let src_col = i64::from(src_col);
                vlq(out, col - self.col);
                vlq(out, source - self.source);
                vlq(out, src_line - self.src_line);
                vlq(out, src_col - self.src_col);
                self.col = col;
                self.source = source;
                self.src_line = src_line;
                self.src_col = src_col;
                if let Some(name) = name {
                    let name = i64::from(name);
                    vlq(out, name - self.name);
                    self.name = name;
                }
            }
        }
    }
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Appends a base 64 VLQ: the sign in the low bit, six bits per digit, the top one a continuation.
fn vlq(out: &mut String, value: i64) {
    let mut bits = if value < 0 {
        ((-value) as u64) << 1 | 1
    } else {
        (value as u64) << 1
    };
    loop {
        let mut digit = (bits & 0x1f) as usize;
        bits >>= 5;
        if bits > 0 {
            digit |= 0x20;
        }
        out.push(BASE64[digit] as char);
        if bits == 0 {
            return;
        }
    }
}

/// How many lines the program has, counting a trailing partial one.
fn line_count(program: &str) -> u32 {
    let newlines = program.matches('\n').count() as u32;
    if program.is_empty() || program.ends_with('\n') {
        newlines
    } else {
        newlines + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_vlq(text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        let mut value = 0u64;
        let mut shift = 0;
        for ch in text.chars() {
            let digit = BASE64
                .iter()
                .position(|c| *c as char == ch)
                .expect("base 64") as u64;
            value |= (digit & 0x1f) << shift;
            shift += 5;
            if digit & 0x20 == 0 {
                let signed = if value & 1 == 1 {
                    -((value >> 1) as i64)
                } else {
                    (value >> 1) as i64
                };
                out.push(signed);
                value = 0;
                shift = 0;
            }
        }
        out
    }

    #[test]
    fn vlq_round_trips_the_values_a_map_holds() {
        for value in [
            0i64, 1, -1, 15, 16, -16, 17, 511, -511, 1_000_000, -1_000_000,
        ] {
            let mut text = String::new();
            vlq(&mut text, value);
            assert_eq!(decode_vlq(&text), vec![value], "for {value}");
        }
        // The spelling the format is usually shown with.
        let mut text = String::new();
        vlq(&mut text, 0);
        assert_eq!(text, "A");
        text.clear();
        vlq(&mut text, 1);
        assert_eq!(text, "C");
        text.clear();
        vlq(&mut text, -1);
        assert_eq!(text, "D");
        text.clear();
        vlq(&mut text, 16);
        assert_eq!(text, "gB");
    }

    #[test]
    fn every_generated_line_gets_a_mapping() {
        let program = "a\nb\nc\n";
        let segments = vec![MapSegment {
            line: 1,
            col: 0,
            source: 1,
            src_line: 4,
            src_col: 2,
            name: None,
        }];
        let mappings = encode(program, &segments, &[]);
        let lines: Vec<&str> = mappings.split(';').collect();
        assert_eq!(lines.len(), 3, "{mappings}");
        // Line 0 has nothing of its own, so it is the generated source at 0:0.
        assert_eq!(decode_vlq(lines[0]), vec![0, 0, 0, 0]);
        // Line 1 is the real entry, and line 2 repeats it: Firefox stops a mapping at end of line.
        assert_eq!(decode_vlq(lines[1]), vec![0, 1, 4, 2]);
        assert_eq!(decode_vlq(lines[2]), vec![0, 0, 0, 0]);
    }

    #[test]
    fn an_item_boundary_resets_to_the_generated_source() {
        let program = "a\nb\nc\nd\n";
        let segments = vec![MapSegment {
            line: 0,
            col: 0,
            source: 1,
            src_line: 9,
            src_col: 0,
            name: None,
        }];
        // The item starting at line 2 does not inherit the line above it.
        let mappings = encode(program, &segments, &[0, 2]);
        let lines: Vec<&str> = mappings.split(';').collect();
        assert_eq!(decode_vlq(lines[0]), vec![0, 1, 9, 0]);
        // Still inside the first item: the mapping repeats.
        assert_eq!(decode_vlq(lines[1]), vec![0, 0, 0, 0]);
        // The boundary: back to the generated source, which is index 0 and line 0.
        assert_eq!(decode_vlq(lines[2]), vec![0, -1, -9, 0]);
    }

    #[test]
    fn encoded_segment_emits_1_4_and_5_field_vlq_deltas() {
        let mut cursor = VlqCursor::default();
        let mut seg1 = String::new();
        cursor.write_segment(&mut seg1, EncodedSegment::GeneratedOnly { gen_col: 4 });
        assert_eq!(decode_vlq(&seg1), vec![4]);

        let mut seg2 = String::new();
        cursor.write_segment(
            &mut seg2,
            EncodedSegment::Mapped {
                gen_col: 10,
                source: 2,
                src_line: 7,
                src_col: 3,
                name: None,
            },
        );
        // Column delta is 10 - 4 = 6; source/line/col start from 0 because GeneratedOnly left
        // those cursors untouched.
        assert_eq!(decode_vlq(&seg2), vec![6, 2, 7, 3]);

        let mut seg3 = String::new();
        cursor.write_segment(
            &mut seg3,
            EncodedSegment::Mapped {
                gen_col: 15,
                source: 2,
                src_line: 9,
                src_col: 1,
                name: Some(5),
            },
        );
        assert_eq!(decode_vlq(&seg3), vec![5, 0, 2, -2, 5]);
    }

    #[test]
    fn json_strings_escape_what_json_requires() {
        let mut out = String::new();
        push_string(&mut out, "a\"b\\c\nd\u{1}e");
        assert_eq!(out, "\"a\\\"b\\\\c\\nd\\u0001e\"");
    }

    #[test]
    fn lines_are_counted_with_a_trailing_partial_one() {
        assert_eq!(line_count(""), 0);
        assert_eq!(line_count("a\n"), 1);
        assert_eq!(line_count("a\nb"), 2);
        assert_eq!(line_count("a\nb\n"), 2);
    }

    #[test]
    fn item_map_interns_sources_and_names_in_first_seen_order() {
        use crate::jsast::Loc;

        let map = item_map(vec![
            Mapping {
                gen_line: 0,
                gen_col: 0,
                loc: Loc {
                    file: "b.rs".to_owned(),
                    line: 1,
                    col: 2,
                },
                name: Some("beta".to_owned()),
            },
            Mapping {
                gen_line: 1,
                gen_col: 4,
                loc: Loc {
                    file: "a.rs".to_owned(),
                    line: 3,
                    col: 0,
                },
                name: None,
            },
            Mapping {
                gen_line: 2,
                gen_col: 2,
                loc: Loc {
                    file: "b.rs".to_owned(),
                    line: 5,
                    col: 1,
                },
                name: Some("alpha".to_owned()),
            },
            Mapping {
                gen_line: 3,
                gen_col: 0,
                loc: Loc {
                    file: "a.rs".to_owned(),
                    line: 6,
                    col: 2,
                },
                name: Some("beta".to_owned()),
            },
        ]);
        assert_eq!(map.sources, vec!["b.rs", "a.rs"]);
        assert_eq!(map.names, vec!["beta", "alpha"]);
        assert_eq!(
            map.segments,
            vec![
                MapSegment {
                    line: 0,
                    col: 0,
                    source: 0,
                    src_line: 1,
                    src_col: 2,
                    name: Some(0),
                },
                MapSegment {
                    line: 1,
                    col: 4,
                    source: 1,
                    src_line: 3,
                    src_col: 0,
                    name: None,
                },
                MapSegment {
                    line: 2,
                    col: 2,
                    source: 0,
                    src_line: 5,
                    src_col: 1,
                    name: Some(1),
                },
                MapSegment {
                    line: 3,
                    col: 0,
                    source: 1,
                    src_line: 6,
                    src_col: 2,
                    name: Some(0),
                },
            ]
        );
    }
}
