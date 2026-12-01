//! Byte-string (`js-str=bytes`) const item synthesis and `Location` const rewriting.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jsast;
use crate::opts::Opts;

use super::build_synthesized_link_item_for;
use super::exclusions::decode_js_quoted_string;

/// Collects module-level immutable `ItemKind::Const` item names whose initializer is a pure-ASCII
/// string literal (`const x = "ASCII";`) or single-element pure-ASCII string array
/// (`const x = ["ASCII"];`, e.g. `$ms$h*` promoted `&str` statics).
///
/// Consumed by `lower::bstr::rewrite_with_ascii_statics` so `elide_ascii_in` and inline ASCII
/// comparisons can elide `__rt.bstr_in` across hoisted static constants.
pub(in crate::link) fn collect_ascii_const_names(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (name, item) in table {
        if item.kind != ItemKind::Const || item.order.is_some() {
            continue;
        }
        let js = item.js.trim();
        if !js.starts_with("const ") {
            continue;
        }
        let Some((_, rhs)) = js.split_once('=') else {
            continue;
        };
        let rhs = rhs.trim();
        let (inner, expect_bracket) = if let Some(rest) = rhs.strip_prefix('[') {
            (rest.trim_start(), true)
        } else {
            (rhs, false)
        };
        let mut i = 0;
        let Some((text, true)) = decode_js_quoted_string(inner, &mut i) else {
            continue;
        };
        if !text.is_ascii() {
            continue;
        }
        let mut tail = inner[i..].trim_start();
        if expect_bracket {
            let Some(rest) = tail.strip_prefix(']') else {
                continue;
            };
            tail = rest.trim_start();
        }
        if tail.is_empty() || tail == ";" {
            out.insert(name.as_str().to_owned());
        }
    }
    out
}

/// Extracts the byte-string sibling `const bs$h... = "<byte_string>";` for a non-ASCII
/// backend-hoisted `const s$h... = "<utf16>";` constant under `js-str=bytes`.
pub(in crate::link) fn synthesize_bstr_const_item(
    s_name: &str,
    js: &str,
    opts: &Opts,
) -> Option<LinkItem> {
    let (_, rhs) = js.split_once('=')?;
    let rhs = rhs.trim();
    let mut i = 0;
    let (text, true) = decode_js_quoted_string(rhs, &mut i)? else {
        return None;
    };
    let tail = rhs[i..].trim_start();
    if !(tail.is_empty() || tail.starts_with(';')) {
        return None;
    }
    if text.is_ascii() || text.len() < crate::lower::js::constant::HOIST_STRING_BYTES {
        return None;
    }
    if crate::lower::js::constant::hoisted_name("s", &text) != s_name {
        return None;
    }
    let bs_name = JsName::new(crate::lower::js::constant::hoisted_name("bs", &text));
    let encoded = crate::lower::bstr::byte_string(&text);
    Some(build_synthesized_link_item_for(
        bs_name.clone(),
        ItemKind::Const,
        jsast::const_(bs_name.as_str(), jsast::string(encoded)),
        "hoisted byte-string constant",
        opts,
    ))
}

/// Rewrites a producer-hoisted `const loc$h... = { filename: __rt.str_bytes("..."), ... };`
/// item into its `js-str=bytes` twin (`__rt.bstr_bytes_const("<byte_string>")`), keeping static
/// panic filenames off the mutable runtime `_bstr_memo` / `_bsub_prop` path.
pub(in crate::link) fn rewrite_bstr_location_const_item(js: &str) -> Option<String> {
    const NEEDLE: &str = "__rt.str_bytes(";
    let call_start = js.find(NEEDLE)?;
    let rest = &js[call_start + NEEDLE.len()..];
    let mut i = 0;
    let (text, true) = decode_js_quoted_string(rest, &mut i)? else {
        return None;
    };
    let after_quote = &rest[i..];
    if !after_quote.starts_with(')') {
        return None;
    }
    let encoded = crate::lower::bstr::byte_string(&text);
    let encoded_lit = jsast::expr_to_string(&jsast::string(encoded));
    let mut out = String::with_capacity(js.len() + encoded_lit.len() + 6);
    out.push_str(&js[..call_start]);
    out.push_str("__rt.bstr_bytes_const(");
    out.push_str(&encoded_lit);
    out.push_str(after_quote);
    Some(out)
}
