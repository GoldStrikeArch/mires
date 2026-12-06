//! Byte-string (`js-str=bytes`) const item synthesis and `Location` const rewriting.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jsast;
use crate::opts::Opts;

use super::build_synthesized_link_item_for;
use super::exclusions::decode_js_quoted_string;

/// Extracts the identifier name when a top-level JS statement is an immutable `const` initialized
/// to a pure-ASCII string literal (`const x = "ASCII";`) or single-element pure-ASCII string array
/// (`const x = ["ASCII"];`, e.g. `$ms$h*` promoted `&str` statics).
#[cfg(test)]
pub(in crate::link) fn is_ascii_const_decl(stmt: &jsast::Stmt) -> Option<&str> {
    let jsast::Stmt::Const(name, init) = stmt else {
        return None;
    };
    let is_ascii = match init {
        jsast::Expr::Str(s) => s.is_ascii(),
        jsast::Expr::Array(elems) => matches!(
            elems.as_slice(),
            [jsast::ArgOrElem::Value(jsast::Expr::Str(s))] if s.is_ascii()
        ),
        _ => false,
    };
    is_ascii.then_some(name.as_str())
}

/// Collects module-level immutable `const` item names (`ItemKind::Const` or immutable
/// `ItemKind::Static`, regardless of source order) whose initializer is a pure-ASCII string
/// literal (`const x = "ASCII";`) or single-element pure-ASCII string array
/// (`const x = ["ASCII"];`, e.g. `$ms$h*` promoted `&str` statics).
///
/// Mutable statics (`let ...`) are never collected because `js` must begin with `const `.
///
/// Consumed by `lower::bstr::rewrite_with_ascii_statics` so `elide_ascii_in` and inline ASCII
/// comparisons can elide `__rt.bstr_in` across hoisted static constants.
pub(in crate::link) fn collect_ascii_const_names(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (name, item) in table {
        if !matches!(item.kind, ItemKind::Const | ItemKind::Static) {
            continue;
        }
        let js = item.code().trim();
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use rcgjs_object::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage, SourceOrder};

    use super::{collect_ascii_const_names, is_ascii_const_decl};
    use crate::jsast;

    fn make_item(name: &str, kind: ItemKind, order: Option<SourceOrder>, js: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            crate_name: String::new(),
            debug_path: String::new(),
            order,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        }
    }

    #[test]
    fn collects_immutable_const_statics_and_ordered_consts_but_rejects_mutable_let() {
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("$H".to_owned()),
            make_item(
                "$H",
                ItemKind::Static,
                None,
                "// promoted &str\nconst $H = [\"MultiSelectHash\"];",
            ),
        );
        table.insert(
            JsName::new("$O".to_owned()),
            make_item(
                "$O",
                ItemKind::Const,
                Some(SourceOrder {
                    file: "jmespath.rs".to_owned(),
                    line: 1,
                    col: 1,
                    within: 3,
                }),
                "const $O=[\"OrExpression\"];",
            ),
        );
        table.insert(
            JsName::new("$S".to_owned()),
            make_item("$S", ItemKind::Static, None, "const $S = \"Field\";"),
        );
        table.insert(
            JsName::new("$mut".to_owned()),
            make_item(
                "$mut",
                ItemKind::Static,
                None,
                "let $mut = [\"OrExpression\"];",
            ),
        );
        table.insert(
            JsName::new("$utf8".to_owned()),
            make_item("$utf8", ItemKind::Static, None, "const $utf8 = [\"café\"];"),
        );
        table.insert(
            JsName::new("$fn".to_owned()),
            make_item("$fn", ItemKind::Fn, None, "const $fn = [\"Fake\"];"),
        );

        let names = collect_ascii_const_names(&table);
        assert!(names.contains("$H"));
        assert!(names.contains("$O"));
        assert!(names.contains("$S"));
        assert!(!names.contains("$mut"));
        assert!(!names.contains("$utf8"));
        assert!(!names.contains("$fn"));

        assert_eq!(
            is_ascii_const_decl(&jsast::const_(
                "$H",
                jsast::array(vec![jsast::string("MultiSelectHash")])
            )),
            Some("$H")
        );
        assert_eq!(
            is_ascii_const_decl(&jsast::const_("$U", jsast::array(vec![jsast::string("é")]))),
            None
        );
    }
}
