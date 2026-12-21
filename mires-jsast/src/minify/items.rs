//! Pass 2: link-time textual item renaming, `/*#__NOINLINE__*/` call-site annotation, and UTF-16
//! source-map column rebasing.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::{ItemMap, LinkItem};

use crate::str_table::{StrCountTable, StrSet};

use super::alphabet::{next_item_name_fast, ShortItemName};
use super::scan::{
    for_each_ident, for_each_ident_kind, is_ascii_space, IdentKind, ASCII_IDENT_CONT,
};

/// Single-pass lexical summary collected from one or more JS fragments for [`finalize_item_renames`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ItemRenameScan<'a> {
    properties: StrSet<'a>,
    dollar_kept: StrSet<'a>,
    counts: StrCountTable<'a>,
}

impl<'a> ItemRenameScan<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn scan_into(&mut self, js: &'a str, is_renamable: impl Fn(&str) -> bool) {
        for_each_ident_kind(js, |_, ident, kind| match kind {
            IdentKind::Property => {
                if is_renamable(ident) {
                    self.properties.insert(ident);
                }
            }
            IdentKind::Code => {
                if is_renamable(ident) {
                    self.counts.add(ident, 1);
                } else if ident.starts_with('$') {
                    self.dollar_kept.insert(ident);
                }
            }
        });
    }

    pub fn merge(&mut self, other: Self) {
        self.properties.merge(other.properties);
        self.dollar_kept.merge(other.dollar_kept);
        self.counts.merge(other.counts);
    }
}

/// Scans one JS fragment in a single lexer pass, collecting property collisions, `$`-prefixed
/// non-renamable identifiers, and renamable identifier occurrence counts.
pub fn scan_js_for_renames<'a>(
    js: &'a str,
    is_renamable: impl Fn(&str) -> bool,
) -> ItemRenameScan<'a> {
    let mut scan = ItemRenameScan::new();
    scan.scan_into(js, is_renamable);
    scan
}

/// Deterministically merges per-fragment [`ItemRenameScan`]s and assigns short `$a`, `$b`, ...
/// names to every surviving renamable item by descending occurrence count, also returning the
/// original names of surviving items whose whole-program code-position occurrence count is
/// exactly `2` (one declaration plus one call/reference site).
pub fn finalize_item_renames_with_single_use<'a>(
    mut renamable: BTreeSet<&'a str>,
    kept: BTreeSet<&'a str>,
    scans: impl IntoIterator<Item = ItemRenameScan<'a>>,
) -> (BTreeMap<String, String>, BTreeSet<String>) {
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new());
    }

    let mut iter = scans.into_iter();
    let Some(mut merged) = iter.next() else {
        return (BTreeMap::new(), BTreeSet::new());
    };
    for scan in iter {
        merged.merge(scan);
    }

    // Only `$`-prefixed exclusions can collide with `$a`, `$b`, ... item names.
    let mut kept_dollar = StrSet::default();
    for &name in &kept {
        if name.starts_with('$') {
            kept_dollar.insert(name);
        }
    }

    // An item whose name is also a property name anywhere in the program keeps its own name so
    // object-literal keys (`{ exp: e }`) cannot be rewritten out of sync with property reads.
    // If such an item starts with `$` and appeared in code position, reserve it in `kept_dollar`
    // so the `$`-prefixed allocator never hands its spelling to another item.
    for (prop, hash) in merged.properties.iter_hashed() {
        if renamable.remove(prop)
            && merged.counts.get_with_hash(prop, hash).is_some()
            && prop.starts_with('$')
        {
            kept_dollar.insert_with_hash(prop, hash);
        }
    }
    if renamable.is_empty() {
        return (BTreeMap::new(), BTreeSet::new());
    }

    for (dollar, hash) in merged.dollar_kept.iter_hashed() {
        if !renamable.contains(dollar) {
            kept_dollar.insert_with_hash(dollar, hash);
        }
    }

    // Walk `renamable` linearly and probe `merged.counts` in O(1), avoiding `BTreeSet::contains`
    // binary searches across the whole item table.
    let mut order: Vec<(&str, usize)> = Vec::with_capacity(merged.counts.len());
    let mut single_use = BTreeSet::new();
    for &name in &renamable {
        if let Some(count) = merged.counts.get(name) {
            if count == 2 {
                single_use.insert(name.to_owned());
            }
            order.push((name, count));
        }
    }
    order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut next = 0usize;
    let mut assigned: Vec<(&str, ShortItemName)> = order
        .into_iter()
        .map(|(name, _)| (name, next_item_name_fast(&mut next, &kept_dollar)))
        .collect();
    // Sort by original name so `BTreeMap` builds strictly along its rightmost edge.
    assigned.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let renames = assigned
        .into_iter()
        .map(|(name, short)| (name.to_owned(), short.as_str().to_owned()))
        .collect();
    (renames, single_use)
}

/// Deterministically merges per-fragment [`ItemRenameScan`]s and assigns short `$a`, `$b`, ...
/// names to every surviving renamable item by descending occurrence count.
pub fn finalize_item_renames<'a>(
    renamable: BTreeSet<&'a str>,
    kept: BTreeSet<&'a str>,
    scans: impl IntoIterator<Item = ItemRenameScan<'a>>,
) -> BTreeMap<String, String> {
    finalize_item_renames_with_single_use(renamable, kept, scans).0
}

/// The short name every item whose name is not fixed is renamed to: `$a`, `$b`, ...
///
/// `items` is the printed set, which is where both the names to rename and the names that must
/// survive come from, and `corpus` is the text those items were printed as. The two are separate
/// arguments because a split program is several files printed out of one item set, and one map over
/// the concatenation is what gives a name that crosses a file boundary the same spelling on both
/// sides. [`apply_renames`] does the rewriting.
pub fn item_renames(corpus: &str, items: &[&LinkItem]) -> BTreeMap<String, String> {
    let mut renamable: BTreeSet<&str> = BTreeSet::new();
    let mut kept: BTreeSet<&str> = BTreeSet::new();
    for item in items {
        let name = item.name.as_str();
        // A fixed name is one something outside the program spells out: `rust_entry`,
        // `counter_clicked`, an imported binding. It is fixed whichever crate the item came from,
        // because a dependency's `#[no_mangle]` item is called by that name from outside too.
        if item.linkage.fixed_name().is_some() {
            kept.insert(name);
        } else {
            renamable.insert(name);
        }
    }
    if renamable.is_empty() {
        return BTreeMap::new();
    }

    let scan = scan_js_for_renames(corpus, |ident| renamable.contains(ident));
    finalize_item_renames(renamable, kept, std::iter::once(scan))
}

/// Rewrites every identifier [`item_renames`] gave a short name.
///
/// An empty map leaves the text alone, byte for byte, which is what a program with nothing to
/// rename gets.
pub fn apply_renames(program: &str, renames: &BTreeMap<String, String>) -> String {
    if renames.is_empty() {
        return program.to_owned();
    }
    apply_renames_with(program, |id| renames.get(id).map(String::as_str))
}

/// Streams `program` through the identifier scanner, substituting any code-position identifier for
/// which `lookup` returns `Some(short)` without tracking UTF-16 source-map positions.
pub fn apply_renames_with<'a, F>(program: &str, lookup: F) -> String
where
    F: Fn(&str) -> Option<&'a str>,
{
    rewrite_streaming(program, lookup, |_| false)
}

/// Computes `apply_renames(program, renames).len()` in one streaming pass without allocating a
/// rewritten string or computing UTF-16 source-map column deltas.
pub fn renamed_len(program: &str, renames: &BTreeMap<String, String>) -> usize {
    if renames.is_empty() {
        return program.len();
    }
    let mut delta: isize = 0;
    for_each_ident(program, |_, ident| {
        if let Some(short) = renames.get(ident) {
            delta += short.len() as isize - ident.len() as isize;
        }
    });
    usize::try_from(program.len() as isize + delta)
        .expect("renamed program byte length stays nonnegative")
}

/// Rewrites item identifiers and rebases the item's generated source-map columns with them.
///
/// Item minification runs after an object has already recorded its mappings. Every replacement is
/// an ASCII identifier and cannot add or remove a line, so rebasing is local to the replacement's
/// generated line. Name-table entries already carry Rust names and do not change.
pub fn apply_renames_mapped(
    program: &str,
    map: &ItemMap,
    renames: &BTreeMap<String, String>,
) -> (String, ItemMap) {
    if renames.is_empty() {
        return (program.to_owned(), map.clone());
    }
    apply_renames_mapped_with(program, map, |id| renames.get(id).map(String::as_str))
}

const NOINLINE_CALL_PREFIX: &str = "/*#__NOINLINE__*/";

/// Whether `program` contains a loop keyword (`for`, `while`, `do`) in code position.
pub fn js_contains_loop_keyword(program: &str) -> bool {
    let mut found = false;
    for_each_ident(program, |_, ident| {
        if !found && matches!(ident, "for" | "while" | "do") {
            found = true;
        }
    });
    found
}

fn is_direct_noinline_call_site(program: &str, at: usize, len: usize) -> bool {
    let bytes = program.as_bytes();
    let mut after = at + len;
    while after < bytes.len() && is_ascii_space(bytes[after]) {
        after += 1;
    }
    if bytes.get(after) != Some(&b'(') {
        return false;
    }
    let mut before = at;
    while before > 0 && is_ascii_space(bytes[before - 1]) {
        before -= 1;
    }
    let prefix = &program[..before];
    if prefix.ends_with(NOINLINE_CALL_PREFIX) || prefix.ends_with('*') {
        return false;
    }
    let mut word_start = before;
    while word_start > 0 && ASCII_IDENT_CONT[bytes[word_start - 1] as usize] {
        word_start -= 1;
    }
    !matches!(&program[word_start..before], "function" | "new" | "class")
}

/// Like [`apply_renames_mapped_with`], also inserting `/*#__NOINLINE__*/` before direct calls to
/// identifiers matched by `is_noinline` (preventing downstream bundlers/Terser `reduce_funcs` from
/// turning single-use module functions into per-call anonymous IIFEs).
pub fn apply_renames_and_noinline_mapped_with<'a, F, N>(
    program: &str,
    map: &ItemMap,
    lookup: F,
    is_noinline: N,
) -> (String, ItemMap)
where
    F: Fn(&str) -> Option<&'a str>,
    N: Fn(&str) -> bool,
{
    if map.segments.is_empty() {
        return (rewrite_streaming(program, lookup, is_noinline), map.clone());
    }
    let (program, replacements) = rewrite_with_replacements(program, lookup, is_noinline);
    if replacements.is_empty() {
        return (program, map.clone());
    }
    let mut map = map.clone();
    for segment in &mut map.segments {
        segment.col = renamed_column(segment.line, segment.col, &replacements);
    }
    (program, map)
}

/// Like [`apply_renames_mapped`], taking a custom lookup closure (e.g. a borrowed O(1) map) and
/// taking a zero-source-map streaming fast path when `map.segments.is_empty()`.
pub fn apply_renames_mapped_with<'a, F>(
    program: &str,
    map: &ItemMap,
    lookup: F,
) -> (String, ItemMap)
where
    F: Fn(&str) -> Option<&'a str>,
{
    apply_renames_and_noinline_mapped_with(program, map, lookup, |_| false)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Replacement {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
}

fn rewrite_streaming<'a, F, N>(program: &str, lookup: F, is_noinline: N) -> String
where
    F: Fn(&str) -> Option<&'a str>,
    N: Fn(&str) -> bool,
{
    let mut out = String::new();
    let mut output_cursor = 0usize;
    for_each_ident(program, |at, ident| {
        let short = lookup(ident);
        let noinline = is_noinline(ident) && is_direct_noinline_call_site(program, at, ident.len());
        if short.is_some() || noinline {
            if output_cursor == 0 {
                out.reserve(
                    program.len()
                        + if noinline {
                            NOINLINE_CALL_PREFIX.len()
                        } else {
                            0
                        },
                );
            }
            out.push_str(&program[output_cursor..at]);
            if noinline {
                out.push_str(NOINLINE_CALL_PREFIX);
            }
            out.push_str(short.unwrap_or(ident));
            output_cursor = at + ident.len();
        }
    });
    if output_cursor == 0 {
        return program.to_owned();
    }
    out.push_str(&program[output_cursor..]);
    out
}

fn rewrite_with_replacements<'a, F, N>(
    program: &str,
    lookup: F,
    is_noinline: N,
) -> (String, Vec<Replacement>)
where
    F: Fn(&str) -> Option<&'a str>,
    N: Fn(&str) -> bool,
{
    let mut out = String::new();
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let mut replacements = Vec::new();
    for_each_ident(program, |at, ident| {
        let short = lookup(ident);
        let noinline = is_noinline(ident) && is_direct_noinline_call_site(program, at, ident.len());
        if short.is_some() || noinline {
            let target = short.unwrap_or(ident);
            if output_cursor == 0 {
                out.reserve(
                    program.len()
                        + if noinline {
                            NOINLINE_CALL_PREFIX.len()
                        } else {
                            0
                        },
                );
            }
            advance_position(&program[scan_cursor..at], &mut line, &mut col);
            let start = col;
            advance_position(ident, &mut line, &mut col);
            scan_cursor = at + ident.len();
            out.push_str(&program[output_cursor..at]);
            if noinline {
                out.push_str(NOINLINE_CALL_PREFIX);
            }
            out.push_str(target);
            output_cursor = at + ident.len();
            let prefix_len = if noinline {
                NOINLINE_CALL_PREFIX.len() as u32
            } else {
                0
            };
            replacements.push(Replacement {
                line,
                start,
                end: col,
                replacement_len: prefix_len + target.encode_utf16().count() as u32,
            });
        }
    });
    if output_cursor == 0 {
        return (program.to_owned(), replacements);
    }
    out.push_str(&program[output_cursor..]);
    (out, replacements)
}

fn advance_position(text: &str, line: &mut u32, col: &mut u32) {
    if text.is_ascii() {
        if let Some(last_nl) = text.as_bytes().iter().rposition(|&b| b == b'\n') {
            let newlines = text.as_bytes()[..=last_nl]
                .iter()
                .filter(|&&b| b == b'\n')
                .count() as u32;
            *line += newlines;
            *col = (text.len() - last_nl - 1) as u32;
        } else {
            *col += text.len() as u32;
        }
        return;
    }
    for character in text.chars() {
        if character == '\n' {
            *line += 1;
            *col = 0;
        } else {
            *col += character.len_utf16() as u32;
        }
    }
}

fn renamed_column(line: u32, original: u32, replacements: &[Replacement]) -> u32 {
    let first = replacements.partition_point(|replacement| replacement.line < line);
    let mut delta = 0i64;
    for replacement in &replacements[first..] {
        if replacement.line != line {
            break;
        }
        let start = i64::from(replacement.start);
        let end = i64::from(replacement.end);
        let replacement_len = i64::from(replacement.replacement_len);
        let original = i64::from(original);
        if original < start {
            break;
        }
        if original >= end {
            delta += replacement_len - (end - start);
            continue;
        }
        let within = (original - start).min(replacement_len);
        return u32::try_from(start + delta + within)
            .expect("a generated column stays nonnegative");
    }
    u32::try_from(i64::from(original) + delta).expect("a generated column stays nonnegative")
}
