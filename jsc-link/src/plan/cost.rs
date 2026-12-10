//! Runtime shim member scanning and helper closure queries.
//!
//! Runtime shim indexing and helper closure queries live in [`crate::runtime_shim`] and are
//! re-exported here for callers that still reference them via `plan::cost`.

use std::collections::BTreeSet;

#[cfg(test)]
#[expect(
    unused_imports,
    reason = "compatibility re-export for callers migrating to crate::runtime_shim"
)]
pub use crate::runtime_shim::helper_program;
pub use crate::runtime_shim::{helper_bytes, helper_closure, runtime_source_sha256};
#[expect(
    unused_imports,
    reason = "compatibility re-exports for callers migrating to crate::runtime_shim"
)]
pub(crate) use crate::runtime_shim::{shim, ShimIndex, SHIM};

/// Fast conservative pre-check for whether `source` could contain a lexical
/// `(globalThis.)?__rt.<name>` or `(globalThis.)?__rt?.<name>` runtime member access.
///
/// Guarantees zero false negatives with respect to `runtime_shim::referenced_members`: returns
/// `true` whenever `"__rt"` is followed (after optional ASCII whitespace) by `.`, `?.`, `/`
/// (possible comment), or any non-ASCII byte (possible Unicode whitespace or line terminator).
pub(crate) fn has_rt_member_candidate(source: &str) -> bool {
    let bytes = source.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = source[search..].find("__rt") {
        let after = search + rel + 4;
        let mut i = after;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
        }
        match bytes.get(i).copied() {
            Some(b'.' | b'/' | 0x80..=0xff) => return true,
            Some(b'?') if bytes.get(i + 1) == Some(&b'.') => return true,
            _ => {}
        }
        search = after;
    }
    false
}

/// Scans `source` for directly referenced `(globalThis.)?__rt.<name>` runtime helper names,
/// inserting borrowed slices into `found` without per-occurrence `String` allocations.
///
/// Mirrors `crate::runtime_shim::referenced_members` exactly while skipping sources that fail
/// [`has_rt_member_candidate`].
pub(crate) fn scan_runtime_members_borrowed<'a>(source: &'a str, found: &mut BTreeSet<&'a str>) {
    use crate::jslex::TokenKind;

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum RtState {
        None,
        Dot,
        GlobalThis,
        GlobalThisDot,
        Rt,
        RtDot,
    }

    if !has_rt_member_candidate(source) {
        return;
    }

    let mut rt_state = RtState::None;
    crate::jslex::for_each_non_trivia_token(source, |tok, text| match tok.kind {
        TokenKind::Ident => {
            let was_after_dot = matches!(
                rt_state,
                RtState::Dot | RtState::GlobalThisDot | RtState::RtDot
            );
            if rt_state == RtState::RtDot {
                if crate::jslex::is_ascii_ident(text) {
                    found.insert(text);
                }
                rt_state = RtState::None;
            } else if rt_state == RtState::GlobalThisDot && text == "__rt" {
                rt_state = RtState::Rt;
            } else if !was_after_dot {
                rt_state = match text {
                    "globalThis" => RtState::GlobalThis,
                    "__rt" => RtState::Rt,
                    _ => RtState::None,
                };
            } else {
                rt_state = RtState::None;
            }
        }
        TokenKind::Punct if matches!(text, "." | "?.") => {
            rt_state = match rt_state {
                RtState::GlobalThis => RtState::GlobalThisDot,
                RtState::Rt => RtState::RtDot,
                _ => RtState::Dot,
            };
        }
        _ => {
            rt_state = RtState::None;
        }
    });
}

/// Inserts every runtime helper directly mentioned by `source` into `found`.
pub(crate) fn runtime_members_into(source: &str, found: &mut BTreeSet<String>) {
    let mut borrowed = BTreeSet::new();
    scan_runtime_members_borrowed(source, &mut borrowed);
    for member in borrowed {
        if !found.contains(member) {
            found.insert(member.to_owned());
        }
    }
}

/// Every runtime helper directly mentioned by a compact or readable JavaScript program.
#[cfg(test)]
pub fn runtime_members(program: &str) -> BTreeSet<String> {
    let mut borrowed = BTreeSet::new();
    scan_runtime_members_borrowed(program, &mut borrowed);
    borrowed.into_iter().map(str::to_owned).collect()
}

/// Collects every runtime helper directly mentioned across independent JS slices in parallel,
/// using byte-balanced LPT chunks and borrowed per-chunk sets to avoid per-occurrence `String`
/// allocations.
pub(crate) fn runtime_members_parallel(sources: &[&str]) -> BTreeSet<String> {
    let total_bytes: usize = sources.iter().map(|s| s.len()).sum();
    let workers = crate::par::num_threads();
    if workers <= 1 || sources.len() <= 1 || total_bytes < 32 * 1024 {
        let mut borrowed = BTreeSet::new();
        for &src in sources {
            scan_runtime_members_borrowed(src, &mut borrowed);
        }
        return borrowed.into_iter().map(str::to_owned).collect();
    }

    let target_chunk_bytes = (total_bytes / (workers * 8)).max(16 * 1024);
    let mut chunks: Vec<(usize, &[&str])> = Vec::with_capacity(workers * 8 + 1);
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, &src) in sources.iter().enumerate() {
        acc += src.len();
        if acc >= target_chunk_bytes {
            chunks.push((acc, &sources[start..=i]));
            start = i + 1;
            acc = 0;
        }
    }
    if start < sources.len() {
        chunks.push((acc, &sources[start..]));
    }
    chunks.sort_by_key(|chunk| std::cmp::Reverse(chunk.0));

    let partials: Vec<BTreeSet<&str>> = crate::par::map(&chunks, |&(_, chunk)| {
        let mut local = BTreeSet::new();
        for &src in chunk {
            scan_runtime_members_borrowed(src, &mut local);
        }
        local
    });
    let mut merged: BTreeSet<&str> = BTreeSet::new();
    for partial in partials {
        merged.extend(partial);
    }
    merged.into_iter().map(str::to_owned).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_and_parallel_runtime_members_match_reference_lexer_exactly() {
        assert!(!has_rt_member_candidate(
            "function f(x) { return x + 1; }\n"
        ));
        assert!(!has_rt_member_candidate(
            "import * as __rt from \"./shim.js\";\n"
        ));
        assert!(!has_rt_member_candidate("const __rt_local = __rt2.foo;\n"));
        assert!(has_rt_member_candidate("__rt.alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt?.alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt /* c */ .alloc(8, 4)"));
        assert!(has_rt_member_candidate("__rt\u{00a0}.alloc(8, 4)"));

        let tricky_items = [
            "import * as __rt from \"./shim.js\";\n",
            "function s() { const a = \"__rt.in_double\"; const b = '__rt.in_single'; const c = \"esc \\\" __rt.esc\"; return a + b + c; }\n",
            "function t(x) { // __rt.line_comment\n /* __rt.block_comment */ return `__rt.tpl \\${__rt.esc_tpl} ${__rt.inside_tpl(x)} ${ { k: 1 } } __rt.after_obj ${`nested ${__rt.nested_tpl}`} __rt.tail`; }\n",
            "function r(s, x, y, obj) { const re = /__rt.regex/; const cls = /[a/]__rt.cls/gi; if (x) /__rt.after_if/.test(s); const d1 = (x + y) / __rt.after_div(); const d2 = obj.return / __rt.after_prop_div(); return re.test(s) && cls.test(s) ? d1 : d2; }\n",
            "function edge(obj) { foo__rt.no1(); obj.__rt.no2(); obj.globalThis.__rt.no3(); λ__rt.no4(); __rt.ok1(); globalThis.__rt.ok2(); globalThis?.__rt?.ok3(); __rt /* c */ .ok4(); __rt\u{00a0}.ok5(); }\n",
            "function plain() { return 1 + 2; }\n",
        ];

        // Pad to >64 KB so `runtime_members_parallel` exercises the parallel chunked path too.
        let mut big_items: Vec<String> = tricky_items.iter().map(|s| (*s).to_owned()).collect();
        for idx in 0..256 {
            if idx % 3 == 0 {
                big_items.push(format!(
                    "function gen_{idx}(a) {{ const pad = \"{}\"; return __rt.h_{}(a, pad.length); }}\n",
                    "x".repeat(200),
                    idx % 11
                ));
            } else {
                big_items.push(format!(
                    "function pure_{idx}(a) {{ const pad = \"{}\"; return a + pad.length; }}\n",
                    "y".repeat(200)
                ));
            }
        }
        let slices: Vec<&str> = big_items.iter().map(String::as_str).collect();
        let concatenated: String = slices.concat();

        let reference = crate::runtime_shim::runtime_members(&concatenated);
        let fast_single = runtime_members(&concatenated);
        let fast_parallel = runtime_members_parallel(&slices);

        assert_eq!(fast_single, reference);
        assert_eq!(fast_parallel, reference);
        for expected in [
            "inside_tpl",
            "nested_tpl",
            "after_div",
            "after_prop_div",
            "ok1",
            "ok2",
            "ok3",
            "ok4",
            "ok5",
            "h_0",
            "h_10",
        ] {
            assert!(reference.contains(expected), "missing {expected}");
        }
        for forbidden in [
            "in_double",
            "in_single",
            "esc",
            "line_comment",
            "block_comment",
            "tpl",
            "esc_tpl",
            "after_obj",
            "tail",
            "regex",
            "cls",
            "after_if",
            "no1",
            "no2",
            "no3",
            "no4",
        ] {
            assert!(!reference.contains(forbidden), "unexpected {forbidden}");
        }
    }
}
