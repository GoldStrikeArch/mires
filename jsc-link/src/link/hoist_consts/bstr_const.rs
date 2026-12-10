//! ASCII-only `const` item discovery for byte-string lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
#[cfg(test)]
use crate::jsast;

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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use rcgjs_object::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};

    use super::{collect_ascii_const_names, is_ascii_const_decl};
    use crate::jsast;

    fn make_item(name: &str, kind: ItemKind, js: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            crate_name: String::new(),
            debug_path: String::new(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            synthesized: None,
            jir: Default::default(),
        }
    }

    #[test]
    fn collects_immutable_const_statics_and_consts_but_rejects_mutable_let() {
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("$H".to_owned()),
            make_item(
                "$H",
                ItemKind::Static,
                "// promoted &str\nconst $H = [\"MultiSelectHash\"];",
            ),
        );
        table.insert(
            JsName::new("$O".to_owned()),
            make_item("$O", ItemKind::Const, "const $O=[\"OrExpression\"];"),
        );
        table.insert(
            JsName::new("$S".to_owned()),
            make_item("$S", ItemKind::Static, "const $S = \"Field\";"),
        );
        table.insert(
            JsName::new("$mut".to_owned()),
            make_item("$mut", ItemKind::Static, "let $mut = [\"OrExpression\"];"),
        );
        table.insert(
            JsName::new("$utf8".to_owned()),
            make_item("$utf8", ItemKind::Static, "const $utf8 = [\"café\"];"),
        );
        table.insert(
            JsName::new("$fn".to_owned()),
            make_item("$fn", ItemKind::Fn, "const $fn = [\"Fake\"];"),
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
