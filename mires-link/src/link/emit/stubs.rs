//! Weak ecosystem fallbacks (`getrandom`), unreachable monomorphization stubs, and
//! [`is_namer_name`].

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::opts::Opts;

use super::super::SHIM_NAMESPACE;
use super::emitted::EmittedItem;
use super::runtime::{emit_wasm_bindgen_error, is_wasm_bindgen_symbol};

/// Weak fallback symbol name expected by `getrandom` 0.3 & 0.4 (`getrandom_backend="custom"`).
pub(super) const GETRANDOM_V03_CUSTOM: &str = "__getrandom_v03_custom";
/// Weak fallback symbol name expected by `getrandom` 0.2 (`features = ["custom"]`).
pub(super) const GETRANDOM_V02_CUSTOM: &str = "__getrandom_custom";

/// Canonical `debug_path` stamped onto weak `getrandom` fallback stubs installed by
/// [`insert_weak_fallbacks`].
fn weak_getrandom_debug_path(symbol: &str) -> String {
    format!("mires weak fallback for `{symbol}`")
}

/// Whether `item` is one of the link-time weak `getrandom` fallback shims synthesized by
/// [`insert_weak_fallbacks`] (`__getrandom_v03_custom` / `__getrandom_custom`).
///
/// User-defined overrides (e.g. `#[no_mangle] pub unsafe extern "Rust" fn __getrandom_v03_custom`)
/// originate from object files (`!matches!(item.jir, LinkJir::Synthesized)`) and never match.
pub(crate) fn is_weak_getrandom_fallback(item: &LinkItem) -> bool {
    matches!(
        item.name.as_str(),
        GETRANDOM_V03_CUSTOM | GETRANDOM_V02_CUSTOM
    ) && item.kind == ItemKind::Fn
        && matches!(item.jir, crate::item::LinkJir::Synthesized)
        && item.synthesized.is_none()
        && item.linkage == Linkage::internal()
        && item.crate_name == "generated"
        && item.zombies.is_empty()
        && item.debug_path == weak_getrandom_debug_path(item.name.as_str())
}

/// Installs weak fallback shims for well-known ecosystem foreign Rust hooks (`getrandom` 0.2 and
/// 0.3/0.4) when referenced in the link graph and not already defined by any linked crate.
///
/// User-defined overrides (e.g. `getrandom::register_custom_getrandom!` or an explicit
/// `#[no_mangle] pub unsafe extern "Rust" fn __getrandom_v03_custom`) always win cleanly because
/// this check only inserts when `!table.contains_key(symbol)`. Installed items have internal
/// linkage and no JIR body, so:
/// - unused hooks are tree-shaken to zero bytes;
/// - callers keep tagged `Result<(), getrandom::Error>` ABI (`EnumRepr::Tag`) at the foreign
///   boundary across all optimization levels;
/// - referencing `SHIM_NAMESPACE` (`__rt`) ensures external ESM runtime imports stay live when
///   `js_getrandom_bytes` is the only runtime helper used.
pub(in super::super) fn insert_weak_fallbacks(table: &mut BTreeMap<JsName, LinkItem>, opts: &Opts) {
    let compact = opts.minify().is_enabled();
    let specs: [(&str, &str, &str); 2] = [
        (
            GETRANDOM_V03_CUSTOM,
            "function __getrandom_v03_custom(a,b){const c=__rt.js_getrandom_bytes(a,b);return c===0?{TAG:\"Ok\",_0:void 0}:{TAG:\"Err\",_0:{_0:c}}}\n",
            "\nfunction __getrandom_v03_custom(dest, len) {\n  const err = __rt.js_getrandom_bytes(dest, len);\n  return err === 0 ? { TAG: \"Ok\", _0: undefined } : { TAG: \"Err\", _0: { _0: err } };\n}\n",
        ),
        (
            GETRANDOM_V02_CUSTOM,
            "function __getrandom_custom(a,b){return __rt.js_getrandom_bytes(a,b)}\n",
            "\nfunction __getrandom_custom(dest, len) {\n  return __rt.js_getrandom_bytes(dest, len);\n}\n",
        ),
    ];

    let mut pending: [bool; 2] = [
        !table.contains_key(specs[0].0),
        !table.contains_key(specs[1].0),
    ];
    if !pending[0] && !pending[1] {
        return;
    }
    let mut found = [false; 2];
    for item in table.values() {
        if item.refs.is_empty() {
            continue;
        }
        if pending[0] && !found[0] && item.refs.contains(specs[0].0) {
            found[0] = true;
            pending[0] = false;
        }
        if pending[1] && !found[1] && item.refs.contains(specs[1].0) {
            found[1] = true;
            pending[1] = false;
        }
        if !pending[0] && !pending[1] {
            break;
        }
    }

    for ((symbol, compact_js, readable_js), is_referenced) in specs.into_iter().zip(found) {
        if !is_referenced {
            continue;
        }
        let name = JsName::new(symbol.to_owned());
        table.insert(
            name.clone(),
            LinkItem {
                name,
                kind: ItemKind::Fn,
                js: if compact {
                    compact_js.to_owned()
                } else {
                    readable_js.to_owned()
                },
                refs: BTreeSet::from([JsName::new(SHIM_NAMESPACE.to_owned())]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: weak_getrandom_debug_path(symbol),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            },
        );
    }
}

/// Stands in for every function a reachable item calls that no item defines.
///
/// rustc's monomorphization collector walks *mono-reachable* blocks: it folds the switch conditions
/// that are constant once the instance is known and never descends into a block the fold proves
/// dead. `core` is full of those — every `assert_unsafe_precondition!` compiles to
/// `if false { precondition_check(..) }` in a release build — so the collector deliberately does
/// not produce the callee, while this backend, which emits blocks rather than pruning them, still
/// prints the call.
///
/// The call is unreachable, so any body would do; a body that throws is the one that keeps the
/// property worth having, namely that a *reachable* call to a function the collector never produced
/// says so, loudly, at the point of the mistake instead of as a bare `ReferenceError`.
fn scan_items_for_missing_stubs<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    items: &[&'a LinkItem],
    live_in_table: &HashSet<&str>,
) -> (Vec<&'a str>, Vec<&'a JsName>) {
    let mut checked: HashSet<&'a str> = HashSet::new();
    let mut wbg_found: Vec<&'a str> = Vec::new();
    let mut missing_found: Vec<&'a JsName> = Vec::new();
    for &item in items {
        for referenced in &item.refs {
            let name_str = referenced.as_str();
            if live_in_table.contains(name_str) || !checked.insert(name_str) {
                continue;
            }
            let is_wbg = is_wasm_bindgen_symbol(name_str);
            // The namer's 16-hex `$h` suffix is what makes an identifier certainly an item's
            // name rather than a local, a property or a JavaScript builtin. See `naming.rs`.
            let is_namer = !is_wbg && is_namer_name(name_str);
            if !is_wbg && !is_namer {
                continue;
            }
            if table.contains_key(referenced) {
                continue;
            }
            if is_wbg {
                wbg_found.push(name_str);
            } else {
                missing_found.push(referenced);
            }
        }
    }
    (wbg_found, missing_found)
}

fn collect_missing_stubs_from_live(
    table: &BTreeMap<JsName, LinkItem>,
    live_items: &[&LinkItem],
    live_in_table: &HashSet<&str>,
    wbg_missing: &mut BTreeSet<String>,
) -> Vec<EmittedItem> {
    let workers = crate::par::num_threads();
    let mut missing_names: BTreeSet<&JsName> = BTreeSet::new();
    if live_items.len() > 256 && workers > 1 {
        let n_chunks = (workers * 4).clamp(1, live_items.len());
        let chunk_size = live_items.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[&LinkItem]> = live_items.chunks(chunk_size).collect();
        let partials = crate::par::map(&chunks, |chunk| {
            scan_items_for_missing_stubs(table, chunk, live_in_table)
        });
        for (wbg_found, missing_found) in partials {
            wbg_missing.extend(wbg_found.into_iter().map(str::to_owned));
            missing_names.extend(missing_found);
        }
    } else {
        let (wbg_found, missing_found) =
            scan_items_for_missing_stubs(table, live_items, live_in_table);
        wbg_missing.extend(wbg_found.into_iter().map(str::to_owned));
        missing_names.extend(missing_found);
    }

    missing_names
        .into_iter()
        .map(|referenced| {
            let name_str = referenced.as_str();
            let js = format!(
                "\nfunction {name_str}() {{\n  throw new Error(\"mires: `{name_str}` was \
                 never codegenned; the monomorphization collector proved every call to it \
                 unreachable\");\n}}\n",
            );
            EmittedItem {
                name: referenced.clone(),
                kind: ItemKind::Fn,
                js,
                refs: Default::default(),
                linkage: Linkage::internal(),
                debug_path: format!("stub for `{name_str}`"),
                crate_name: "generated".to_owned(),
                map: ItemMap::default(),
                dts: None,
                root_item_id: None,
                fn_abi_params: None,
                has_jir_summary: false,
                cgu_bucket: None,
                lex_facts: None,
            }
        })
        .collect()
}

/// Resolve missing references and report unsupported wasm-bindgen imports in any unit.
pub(crate) fn stub_missing_checked(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<EmittedItem> {
    let mut live_items: Vec<&LinkItem> = Vec::with_capacity(reachable.len());
    let mut live_in_table: HashSet<&str> = HashSet::with_capacity(reachable.len());
    for name in reachable {
        if let Some(item) = table.get(name) {
            live_items.push(item);
            live_in_table.insert(item.name.as_str());
        }
    }
    stub_missing_checked_with_live(dcx, table, &live_items, &live_in_table)
}

/// Like [`stub_missing_checked`], reusing pre-resolved live items and membership set.
pub(in super::super) fn stub_missing_checked_with_live(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    live_items: &[&LinkItem],
    live_in_table: &HashSet<&str>,
) -> Vec<EmittedItem> {
    let mut wbg_missing: BTreeSet<String> = BTreeSet::new();
    let stubs = collect_missing_stubs_from_live(table, live_items, live_in_table, &mut wbg_missing);
    emit_wasm_bindgen_error(dcx, &wbg_missing);
    stubs
}

/// Whether `name` has the exact readable-name hash shape produced by `backend::naming`.
///
/// Checking for the substring `$h` is insufficient: physicalized locals such as `$v4$high` and
/// `acc$high` contain it too. Native versions retain the source hash and append `$n1`, optionally
/// followed by the collision suffix selected by `versions`.
pub(crate) fn is_namer_name(name: &str) -> bool {
    const HASH_DIGITS: usize = 16;

    if name.starts_with('$') {
        return false;
    }
    let Some((stem, rest)) = name.rsplit_once("$h") else {
        return false;
    };
    if stem.is_empty() || rest.len() < HASH_DIGITS {
        return false;
    }
    let Some(hash) = rest.as_bytes().get(..HASH_DIGITS) else {
        return false;
    };
    if !hash.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }

    let suffix = &rest[HASH_DIGITS..];
    if suffix.is_empty() {
        return true;
    }
    let Some(version_and_collision) = suffix.strip_prefix("$n") else {
        return false;
    };
    let mut parts = version_and_collision.split('$');
    let Some(version) = parts.next() else {
        return false;
    };
    if version.is_empty() || !version.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    parts.all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}
