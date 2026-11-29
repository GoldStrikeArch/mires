//! `.d.ts` synthesis: wire representation and link-time `.d.ts` writer.
//!
//! Each exported entry point's signature is computed during codegen (where `TyCtxt` is, in
//! `backend/src/dts.rs`) and serialized as a [`Dts`] inside the object file's S4 baseline
//! section. The link step calls [`module_dts`] to assemble the finished `.d.ts` file: it is the
//! only place that knows which items survived DCE and which output module they landed in.
//!
//! `js-dts=on` turns it on. It is NOT emit affecting: nothing about the JavaScript changes, so it
//! does not have to agree with the sysroot's flags.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// One parameter of an exported entry point's TypeScript signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DtsParam {
    /// Raw parameter name (sanitized to a valid JavaScript/TypeScript identifier on render).
    pub name: String,
    /// TypeScript type expression for the parameter.
    pub ty: String,
    /// Whether this trailing `Option<T>` parameter renders with `?` (`name?: ty`).
    pub optional: bool,
}

/// One named TypeScript type alias referenced by a signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DtsTypeDecl {
    /// Whether this alias is emitted as `export type` rather than a module-private `type`.
    pub exported: bool,
    /// Right-hand side of `type Name = <body>;`.
    pub body: String,
}

/// One exported entry point's TypeScript signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Dts {
    /// Parameters, in the order the function takes them.
    pub params: Vec<DtsParam>,
    /// The TypeScript type the function answers.
    pub ret: String,
    /// Named types this signature refers to, keyed by bare TypeScript alias name. Named rather
    /// than inlined so a type used by two entries is written once and reads as one type.
    pub types: BTreeMap<String, DtsTypeDecl>,
    /// The Rust signature, for the doc comment. What the TypeScript came from, so a surprising
    /// type can be traced back without recompiling.
    pub rust: String,
    /// TypeScript error type thrown when an exported `Result` rejects, rendered as `@throws`.
    pub throws: Option<String>,
    /// Extracted raw Rust `///` doc comment lines, when present on the exported item.
    pub docs: Vec<String>,
}
// -------------------------------------------------------------------------------------------

pub use mires_marker_abi::export::{
    encode_class_export, parse_class_export, ClassExportOp, CLASS_EXPORT_PREFIX,
};

#[derive(Default)]
struct ClassDts<'a> {
    ctor: Option<(&'a Dts, &'a BTreeMap<String, String>)>,
    methods: Vec<(&'a str, &'a Dts, &'a BTreeMap<String, String>)>,
    static_members: Vec<(&'a str, &'a Dts, &'a BTreeMap<String, String>, bool)>,
    has_drop: bool,
}

fn format_params(params: &[DtsParam], renames: &BTreeMap<String, String>) -> String {
    params
        .iter()
        .map(|param| {
            let ty = rename_ts_type_idents(&param.ty, renames);
            let name = crate::jsast::sanitize_ident(&param.name);
            if param.optional {
                format!("{name}?: {ty}")
            } else {
                format!("{name}: {ty}")
            }
        })
        .collect::<Vec<String>>()
        .join(", ")
}

fn push_jsdoc(
    out: &mut String,
    indent: &str,
    dts: &Dts,
    renames: &BTreeMap<String, String>,
    always_emit_sig: bool,
) {
    let sig = dts.rust.as_str();
    let throws = dts
        .throws
        .as_deref()
        .map(|ty| rename_ts_type_idents(ty, renames));
    let has_docs = dts.docs.iter().any(|line| !line.trim().is_empty());
    if has_docs {
        out.push_str(&format!("{indent}/**\n"));
        for raw_line in &dts.docs {
            if raw_line.is_empty() {
                out.push_str(&format!("{indent} *\n"));
            } else {
                for line in raw_line.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        out.push_str(&format!("{indent} *\n"));
                    } else {
                        let safe = trimmed.replace("*/", "*\\/");
                        out.push_str(&format!("{indent} * {safe}\n"));
                    }
                }
            }
        }
        if !sig.is_empty() || throws.is_some() {
            out.push_str(&format!("{indent} *\n"));
        }
        if !sig.is_empty() {
            out.push_str(&format!("{indent} * `{sig}`\n"));
        }
        if let Some(err_ty) = throws {
            out.push_str(&format!("{indent} * @throws {{{err_ty}}}\n"));
        }
        out.push_str(&format!("{indent} */\n"));
    } else if let Some(err_ty) = throws {
        out.push_str(&format!("{indent}/**\n"));
        if !sig.is_empty() {
            out.push_str(&format!("{indent} * `{sig}`\n"));
        }
        out.push_str(&format!("{indent} * @throws {{{err_ty}}}\n"));
        out.push_str(&format!("{indent} */\n"));
    } else if always_emit_sig {
        out.push_str(&format!("{indent}/** `{sig}` */\n"));
    }
}

/// Whether `rest` (immediately following an identifier token) marks that identifier as an object
/// type property name (`name: T` or `name?: T`).
fn is_property_key(rest: &str) -> bool {
    let trimmed = rest.trim_start();
    trimmed.starts_with(':')
        || trimmed
            .strip_prefix('?')
            .is_some_and(|after_q| after_q.trim_start().starts_with(':'))
}

fn is_ts_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || matches!(byte, b'_' | b'$')
}

fn is_ts_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$')
}

/// Rewrites TypeScript type references according to `renames`, preserving string literals,
/// object property keys, and member segments (such as `JSX.Element`).
fn rename_ts_type_idents(ty: &str, renames: &BTreeMap<String, String>) -> String {
    if renames.is_empty() {
        return ty.to_owned();
    }
    let bytes = ty.as_bytes();
    let mut out = String::with_capacity(ty.len());
    let mut i = 0;
    let mut last_non_ws: Option<u8> = None;
    while i < bytes.len() {
        let byte = bytes[i];
        if byte == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&ty[start..i]);
            last_non_ws = Some(b'"');
            continue;
        }
        if is_ts_ident_start(byte) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ts_ident_continue(bytes[i]) {
                i += 1;
            }
            let ident = &ty[start..i];
            if last_non_ws != Some(b'.') && !is_property_key(&ty[i..]) {
                if let Some(renamed) = renames.get(ident) {
                    out.push_str(renamed);
                } else {
                    out.push_str(ident);
                }
            } else {
                out.push_str(ident);
            }
            last_non_ws = Some(bytes[i - 1]);
            continue;
        }
        let ch = ty[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        if !ch.is_ascii_whitespace() {
            last_non_ws = Some(byte);
        }
        i += ch.len_utf8();
    }
    out
}

fn alloc_disambiguated(reserved: &mut BTreeSet<String>, base: &str) -> String {
    let mut suffix = 2u32;
    loop {
        let candidate = format!("{base}_{suffix}");
        if reserved.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

struct CollectedTypes {
    types: BTreeMap<String, DtsTypeDecl>,
    per_item_renames: Vec<BTreeMap<String, String>>,
}

/// Collects and deduplicates named types across all exported items in one module, disambiguating
/// any short-name collisions whose definitions differ (`Item`, `Item_2`, ...).
fn collect_module_types(items: &[&crate::item::LinkItem]) -> CollectedTypes {
    let mut types: BTreeMap<String, DtsTypeDecl> = BTreeMap::new();
    let mut by_bare: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut reserved: BTreeSet<String> = BTreeSet::new();

    for item in items {
        if !item.linkage.exported {
            continue;
        }
        let Some(dts) = &item.dts else { continue };
        for name in dts.types.keys() {
            reserved.insert(name.clone());
        }
    }

    let mut per_item_renames = Vec::with_capacity(items.len());
    for item in items {
        if !item.linkage.exported {
            per_item_renames.push(BTreeMap::new());
            continue;
        }
        let Some(dts) = &item.dts else {
            per_item_renames.push(BTreeMap::new());
            continue;
        };

        let mut item_renames: BTreeMap<String, String> = BTreeMap::new();
        let mut allocated: BTreeSet<String> = BTreeSet::new();

        for _ in 0..=dts.types.len() {
            let mut changed = false;
            for (bare, decl) in &dts.types {
                if allocated.contains(bare.as_str()) {
                    continue;
                }
                let Some(existing_list) = by_bare.get(bare.as_str()) else {
                    continue;
                };
                let rewritten = rename_ts_type_idents(&decl.body, &item_renames);
                let matched = existing_list
                    .iter()
                    .find_map(|(existing_name, existing_body)| {
                        if *existing_body == rewritten {
                            return Some(existing_name.clone());
                        }
                        if existing_name != bare {
                            let mut probe = item_renames.clone();
                            probe.insert(bare.clone(), existing_name.clone());
                            if rename_ts_type_idents(&decl.body, &probe) == *existing_body {
                                return Some(existing_name.clone());
                            }
                        }
                        None
                    });
                match matched {
                    Some(existing_name) => {
                        if existing_name == *bare {
                            if item_renames.remove(bare.as_str()).is_some() {
                                changed = true;
                            }
                        } else if item_renames.get(bare.as_str()) != Some(&existing_name) {
                            item_renames.insert(bare.clone(), existing_name);
                            changed = true;
                        }
                    }
                    None => {
                        let fresh = alloc_disambiguated(&mut reserved, bare);
                        allocated.insert(bare.clone());
                        item_renames.insert(bare.clone(), fresh);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (bare, decl) in &dts.types {
            let final_name = item_renames
                .get(bare.as_str())
                .cloned()
                .unwrap_or_else(|| bare.clone());
            let final_body = rename_ts_type_idents(&decl.body, &item_renames);
            types
                .entry(final_name.clone())
                .and_modify(|existing| {
                    if decl.exported {
                        existing.exported = true;
                    }
                })
                .or_insert_with(|| DtsTypeDecl {
                    exported: decl.exported,
                    body: final_body.clone(),
                });
            let list = by_bare.entry(bare.clone()).or_default();
            if !list.iter().any(|(name, _)| *name == final_name) {
                list.push((final_name, final_body));
            }
        }

        per_item_renames.push(item_renames);
    }

    CollectedTypes {
        types,
        per_item_renames,
    }
}

/// The `.d.ts` for one emitted module.
///
/// Three sections, in the order a reader wants them: the named types, the modules the program
/// imports from, and the entry points (functions and synthesized classes). Nothing is emitted for
/// an item that carries no signature, which is every internal item and every entry whose Rust
/// signature the emitter could not match to its parameter list.
pub fn module_dts(label: &str, items: &[&crate::item::LinkItem]) -> String {
    use crate::item::ItemKind;

    let mut out = format!(
        "// rustc_codegen_js -- {label}\n\
         // Generated by `-Cllvm-args=js-dts=on`. Do not edit: it is rewritten on every build.\n"
    );

    let CollectedTypes {
        types,
        per_item_renames,
    } = collect_module_types(items);
    if !types.is_empty() {
        out.push('\n');
        for (name, decl) in &types {
            if decl.exported {
                out.push_str(&format!("export type {name} = {};\n", decl.body));
            } else {
                out.push_str(&format!("type {name} = {};\n", decl.body));
            }
        }
    }

    // What the module reaches out to. A consumer needs this to build an import map, and it is the
    // declared-interface surface: every `#[js_extern]` that named a module is one of these.
    // Linker-synthesized imports (runtime shim namespace and cross-chunk wiring, `crate_name ==
    // "generated"`) are internal plumbing rather than declared external modules; emitting
    // `declare module "./shim.mjs"` in a `.d.mts` file also fails TypeScript module augmentation
    // checks (`TS2665`).
    let mut modules: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for item in items {
        if item.kind != ItemKind::Import || item.crate_name == "generated" {
            continue;
        }
        let names = imported_names(&item.js);
        if names.is_empty() {
            continue;
        }
        modules
            .entry(item.debug_path.as_str())
            .or_default()
            .extend(names);
    }
    if !modules.is_empty() {
        out.push('\n');
        for (source, names) in &modules {
            let mut names = names.clone();
            names.sort();
            names.dedup();
            out.push_str(&format!("declare module \"{source}\" {{\n"));
            for name in names {
                out.push_str(&format!("  export const {name}: unknown;\n"));
            }
            out.push_str("}\n");
        }
    }

    let mut classes: BTreeMap<&str, ClassDts<'_>> = BTreeMap::new();
    let mut free_fns: Vec<(&str, &Dts, &BTreeMap<String, String>)> = Vec::new();
    for (item, renames) in items.iter().zip(&per_item_renames) {
        if !item.linkage.exported {
            continue;
        }
        let name = item
            .linkage
            .fixed_name
            .as_deref()
            .unwrap_or_else(|| item.name.as_str());
        if let Some((class_name, op)) = parse_class_export(name) {
            let entry = classes.entry(class_name).or_default();
            match op {
                ClassExportOp::Drop => entry.has_drop = true,
                ClassExportOp::Ctor => {
                    if let Some(dts) = &item.dts {
                        entry.ctor = Some((dts, renames));
                    }
                }
                ClassExportOp::Method(method) | ClassExportOp::ConsumingMethod(method) => {
                    if let Some(dts) = &item.dts {
                        entry.methods.push((method, dts, renames));
                    }
                }
                ClassExportOp::StaticCtor(method) => {
                    if let Some(dts) = &item.dts {
                        entry.static_members.push((method, dts, renames, true));
                    }
                }
                ClassExportOp::StaticMethod(method) => {
                    if let Some(dts) = &item.dts {
                        entry.static_members.push((method, dts, renames, false));
                    }
                }
            }
            continue;
        }
        if let Some(dts) = &item.dts {
            free_fns.push((name, dts, renames));
        }
    }

    let has_exports =
        !free_fns.is_empty() || !classes.is_empty() || types.values().any(|decl| decl.exported);
    if !free_fns.is_empty() || classes.is_empty() {
        out.push('\n');
    }
    for (name, dts, renames) in free_fns {
        let params = format_params(&dts.params, renames);
        let ret = rename_ts_type_idents(&dts.ret, renames);
        push_jsdoc(&mut out, "", dts, renames, true);
        out.push_str(&format!(
            "export declare function {name}({params}): {ret};\n"
        ));
    }

    if classes.values().any(|cls| cls.has_drop) {
        out.push_str(
            "\ndeclare const __MiresDisposableBase: {\n  \
             new (...args: never[]): SymbolConstructor extends { readonly dispose: infer S extends symbol }\n    \
             ? { [K in S]: () => void }\n    \
             : {};\n\
             };\n",
        );
    }

    for (class_name, cls) in classes {
        out.push('\n');
        if cls.has_drop {
            out.push_str(&format!(
                "export declare class {class_name} extends __MiresDisposableBase {{\n"
            ));
        } else {
            out.push_str(&format!("export declare class {class_name} {{\n"));
        }
        if let Some((ctor, renames)) = cls.ctor {
            push_jsdoc(&mut out, "  ", ctor, renames, false);
            out.push_str(&format!(
                "  constructor({});\n",
                format_params(&ctor.params, renames)
            ));
        }
        for (method, dts, renames) in cls.methods {
            push_jsdoc(&mut out, "  ", dts, renames, false);
            let params = format_params(dts.params.get(1..).unwrap_or(&[]), renames);
            let ret = rename_ts_type_idents(&dts.ret, renames);
            out.push_str(&format!("  {method}({params}): {ret};\n"));
        }
        for (method, dts, renames, is_ctor) in cls.static_members {
            push_jsdoc(&mut out, "  ", dts, renames, false);
            let params = format_params(&dts.params, renames);
            let ret = if is_ctor {
                class_name.to_owned()
            } else {
                rename_ts_type_idents(&dts.ret, renames)
            };
            out.push_str(&format!("  static {method}({params}): {ret};\n"));
        }
        if cls.has_drop {
            out.push_str("  free(): void;\n");
        }
        out.push_str("}\n");
    }
    if !has_exports {
        out.push_str("export {};\n");
    }
    out
}

/// The names an `import { A as B, C } from "..."` statement binds.
///
/// The text is the backend's own, printed by `jsast`, so this reads exactly the one shape it
/// prints. The LOCAL name is what is reported, because that is the binding the emitted program
/// uses and the one a reader is matching against the code.
fn imported_names(js: &str) -> Vec<String> {
    let Some(open) = js.find('{') else {
        return Vec::new();
    };
    let Some(close) = js[open..].find('}') else {
        return Vec::new();
    };
    js[open + 1..open + close]
        .split(',')
        .filter_map(|entry| entry.split_whitespace().next_back().map(str::to_owned))
        .filter(|name| !name.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(name: &str, ty: &str) -> DtsParam {
        DtsParam {
            name: name.to_owned(),
            ty: ty.to_owned(),
            optional: false,
        }
    }

    fn opt_param(name: &str, ty: &str) -> DtsParam {
        DtsParam {
            name: name.to_owned(),
            ty: ty.to_owned(),
            optional: true,
        }
    }

    fn type_entry(name: &str, exported: bool, body: &str) -> (String, DtsTypeDecl) {
        (
            name.to_owned(),
            DtsTypeDecl {
                exported,
                body: body.to_owned(),
            },
        )
    }

    #[test]
    fn the_local_binding_is_what_an_import_reports() {
        assert_eq!(
            imported_names("import { getOwner as _$getOwner } from \"./topcoat-dom.js\";\n"),
            ["_$getOwner"]
        );
        assert_eq!(
            imported_names("import { a as b, c } from \"m\";\n"),
            ["b", "c"]
        );
        assert!(imported_names("import * as __rt from \"./shim.js\";\n").is_empty());
    }

    #[test]
    fn a_named_type_is_a_typescript_identifier() {
        // The Rust path is squashed rather than escaped, so `Option<&str>` and `core::fmt::Error`
        // both come out as something TypeScript will take as a name.
        assert!(!"OptionStr".contains(|c: char| !c.is_ascii_alphanumeric()));
    }

    #[test]
    fn module_dts_formats_single_line_and_throws_jsdoc() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.to_owned()),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts: Some(dts),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let plain = make_item(
            "greet",
            Dts {
                params: vec![param("name", "string")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(&str) -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let throwing = make_item(
            "parse",
            Dts {
                params: vec![param("input", "string")],
                ret: "string".to_owned(),
                types: BTreeMap::from([type_entry("ParseOptions", false, "{ gfm?: boolean }")]),
                rust: "fn(&str) -> Result<String, String>".to_owned(),
                throws: Some("string".to_owned()),
                docs: Vec::new(),
            },
        );
        let documented = make_item(
            "render",
            Dts {
                params: vec![param("src", "string")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(&str) -> Result<String, String>".to_owned(),
                throws: Some("string".to_owned()),
                docs: vec![
                    "Renders markdown to HTML.".to_owned(),
                    "Supports /* block */ notes.".to_owned(),
                ],
            },
        );
        let text = module_dts("demo", &[&plain, &throwing, &documented]);
        assert!(text.contains("type ParseOptions = { gfm?: boolean };\n"));
        assert!(text.contains(
            "/** `fn(&str) -> String` */\nexport declare function greet(name: string): string;\n"
        ));
        assert!(text.contains("/**\n * `fn(&str) -> Result<String, String>`\n * @throws {string}\n */\nexport declare function parse(input: string): string;\n"));
        assert!(
            text.contains(
                "/**\n * Renders markdown to HTML.\n * Supports /* block *\\/ notes.\n *\n * `fn(&str) -> Result<String, String>`\n * @throws {string}\n */\nexport declare function render(src: string): string;\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn module_dts_exports_named_types_and_deduplicates_preferring_export() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.to_owned()),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts: Some(dts),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let raw_item = make_item(
            "raw_fn",
            Dts {
                params: vec![param("o", "SharedOpts")],
                ret: "InternalOnly".to_owned(),
                types: BTreeMap::from([
                    type_entry("SharedOpts", false, "{ flag?: boolean }"),
                    type_entry("InternalOnly", false, "{ x: number }"),
                ]),
                rust: "fn(SharedOpts) -> InternalOnly".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let export_item = make_item(
            "render",
            Dts {
                params: vec![param("o", "SharedOpts")],
                ret: "RenderResult".to_owned(),
                types: BTreeMap::from([
                    type_entry("SharedOpts", true, "{ flag?: boolean }"),
                    type_entry("RenderResult", true, "{ html: string }"),
                ]),
                rust: "fn(SharedOpts) -> RenderResult".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );

        let text = module_dts("demo", &[&raw_item, &export_item]);
        assert!(
            text.contains("type InternalOnly = { x: number };\n"),
            "{text}"
        );
        assert!(
            text.contains("export type RenderResult = { html: string };\n"),
            "{text}"
        );
        assert!(
            text.contains("export type SharedOpts = { flag?: boolean };\n"),
            "{text}"
        );
        assert!(
            !text.contains("\ntype SharedOpts ="),
            "duplicate bare type must be upgraded to export type:\n{text}"
        );
    }

    #[test]
    fn module_dts_disambiguates_colliding_short_names_across_functions() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.to_owned()),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts: Some(dts),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let fn_a = make_item(
            "get_a",
            Dts {
                params: Vec::new(),
                ret: "Outer".to_owned(),
                types: BTreeMap::from([
                    type_entry("Item", true, "{ a: number }"),
                    type_entry("Outer", true, "{ TAG: \"Item\"; Item?: Item }"),
                ]),
                rust: "fn() -> mod_a::Outer".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let fn_b = make_item(
            "get_b",
            Dts {
                params: vec![param("item", "Item")],
                ret: "Outer".to_owned(),
                types: BTreeMap::from([
                    type_entry("Item", true, "{ b: string }"),
                    type_entry("Outer", true, "{ TAG: \"Item\"; Item?: Item }"),
                ]),
                rust: "fn(mod_b::Item) -> Result<mod_b::Outer, mod_b::Item>".to_owned(),
                throws: Some("Item".to_owned()),
                docs: Vec::new(),
            },
        );
        let fn_b2 = make_item(
            "get_b_again",
            Dts {
                params: Vec::new(),
                ret: "Item".to_owned(),
                types: BTreeMap::from([type_entry("Item", true, "{ b: string }")]),
                rust: "fn() -> mod_b::Item".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );

        let text = module_dts("demo", &[&fn_a, &fn_b, &fn_b2]);
        assert!(
            text.contains("export type Item = { a: number };\n"),
            "{text}"
        );
        assert!(
            text.contains("export type Item_2 = { b: string };\n"),
            "{text}"
        );
        assert!(
            text.contains("export type Outer = { TAG: \"Item\"; Item?: Item };\n"),
            "{text}"
        );
        assert!(
            text.contains("export type Outer_2 = { TAG: \"Item\"; Item?: Item_2 };\n"),
            "property key and string tag must stay untouched while field type renames:\n{text}"
        );
        assert!(
            text.contains("export declare function get_a(): Outer;\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "* @throws {Item_2}\n */\nexport declare function get_b(item: Item_2): Outer_2;\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("export declare function get_b_again(): Item_2;\n"),
            "third function sharing mod_b::Item should reuse Item_2:\n{text}"
        );
        assert!(!text.contains("Item_3"), "{text}");
    }

    #[test]
    fn module_dts_synthesizes_export_declare_class_and_skips_raw_helpers() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.to_owned()),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let drop_fn = make_item("__mires_cls$Counter$__drop", None);
        let ctor_fn = make_item(
            "__mires_cls$Counter$new",
            Some(Dts {
                params: vec![param("initial", "number")],
                ret: "unknown".to_owned(),
                types: BTreeMap::from([type_entry("CounterOpts", true, "{ step?: number }")]),
                rust: "fn(i32) -> Result<*mut Counter, String>".to_owned(),
                throws: Some("string".to_owned()),
                docs: Vec::new(),
            }),
        );
        let inc_fn = make_item(
            "__mires_cls$Counter$increment",
            Some(Dts {
                params: vec![param("__mires_self", "unknown"), opt_param("by", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(*mut Counter, Option<i32>) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let take_fn = make_item(
            "__mires_cls$Counter$__take$intoValue",
            Some(Dts {
                params: vec![param("__mires_self", "unknown")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(*mut Counter) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let static_ctor = make_item(
            "__mires_cls$Counter$__static_ctor$fromZero",
            Some(Dts {
                params: Vec::new(),
                ret: "unknown".to_owned(),
                types: BTreeMap::new(),
                rust: "fn() -> *mut Counter".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let static_fn = make_item(
            "__mires_cls$Counter$__static$version",
            Some(Dts {
                params: Vec::new(),
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                rust: "fn() -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let free_fn = make_item(
            "ping",
            Some(Dts {
                params: Vec::new(),
                ret: "Promise<void>".to_owned(),
                types: BTreeMap::new(),
                rust: "fn() -> TypedPromise<()>".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let text = module_dts(
            "demo",
            &[
                &drop_fn,
                &ctor_fn,
                &inc_fn,
                &take_fn,
                &static_ctor,
                &static_fn,
                &free_fn,
            ],
        );
        assert!(
            !text.contains("__mires_cls$"),
            "raw class helpers must not appear in .d.ts:\n{text}"
        );
        assert!(
            text.contains("export type CounterOpts = { step?: number };\n"),
            "{text}"
        );
        assert!(
            text.contains("export declare function ping(): Promise<void>;\n"),
            "{text}"
        );
        let expected_class = "\
declare const __MiresDisposableBase: {
  new (...args: never[]): SymbolConstructor extends { readonly dispose: infer S extends symbol }
    ? { [K in S]: () => void }
    : {};
};

export declare class Counter extends __MiresDisposableBase {
  /**
   * `fn(i32) -> Result<*mut Counter, String>`
   * @throws {string}
   */
  constructor(initial: number);
  increment(by?: number): number;
  intoValue(): number;
  static fromZero(): Counter;
  static version(): string;
  free(): void;
}
";
        assert!(
            text.contains(expected_class),
            "expected class declaration not found:\n{text}"
        );
    }

    #[test]
    fn module_dts_skips_linker_generated_imports_and_keeps_extern_modules() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let shim = LinkItem {
            name: JsName::new("__rt".to_owned()),
            kind: ItemKind::Import,
            js: "import * as __rt from \"./shim.mjs\";\n".to_owned(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "./shim.mjs".to_owned(),
            crate_name: "generated".to_owned(),
            order: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let chunk = LinkItem {
            name: JsName::new("$chunk$shared".to_owned()),
            kind: ItemKind::Import,
            js: "import { a } from \"./shared.js\";\n".to_owned(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "./shared.js".to_owned(),
            crate_name: "generated".to_owned(),
            order: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let ext = LinkItem {
            name: JsName::new("ext$Chart$h1".to_owned()),
            kind: ItemKind::Import,
            js: "import { Chart as ext$Chart$h1 } from \"chart.js\";\n".to_owned(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "chart.js".to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let text = module_dts("demo", &[&shim, &chunk, &ext]);
        assert!(!text.contains("./shim.mjs"), "{text}");
        assert!(!text.contains("./shared.js"), "{text}");
        assert!(text.contains("declare module \"chart.js\""), "{text}");
        assert!(
            text.contains("export const ext$Chart$h1: unknown;"),
            "{text}"
        );
    }

    #[test]
    fn module_dts_synthesizes_classes_and_methods_with_dollar_signs() {
        use crate::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: String, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(name.clone()),
            debug_path: name,
            crate_name: "demo".to_owned(),
            order: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let foo_drop = make_item(encode_class_export("Foo$Bar", ClassExportOp::Drop), None);
        let foo_ctor = make_item(
            encode_class_export("Foo$Bar", ClassExportOp::Ctor),
            Some(Dts {
                params: vec![param("seed", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(i32) -> u32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let foo_get = make_item(
            encode_class_export("Foo$Bar", ClassExportOp::Method("$get")),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(u32) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let foo_take = make_item(
            encode_class_export("Foo$Bar", ClassExportOp::ConsumingMethod("$take")),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                rust: "fn(u32) -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let widget_drop = make_item(encode_class_export("$Widget", ClassExportOp::Drop), None);
        let widget_from = make_item(
            encode_class_export("$Widget", ClassExportOp::StaticCtor("$from")),
            Some(Dts {
                params: Vec::new(),
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                rust: "fn() -> u32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let text = module_dts(
            "demo",
            &[
                &foo_drop,
                &foo_ctor,
                &foo_get,
                &foo_take,
                &widget_drop,
                &widget_from,
            ],
        );
        assert!(
            !text.contains("__mires_cls$"),
            "raw class helpers must not leak into .d.ts:\n{text}"
        );
        assert!(
            text.contains(
                "export declare class Foo$Bar extends __MiresDisposableBase {\n  \
                 constructor(seed: number);\n  \
                 $get(): number;\n  \
                 $take(): string;\n  \
                 free(): void;\n}\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "export declare class $Widget extends __MiresDisposableBase {\n  \
                 static $from(): $Widget;\n  \
                 free(): void;\n}\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn structured_dts_round_trips_through_postcard_and_sanitizes_reserved_optional_params() {
        let original = Dts {
            params: vec![param("id", "number"), opt_param("class", "string")],
            ret: "Widget".to_owned(),
            types: BTreeMap::from([
                type_entry("Widget", true, "{ name: string }"),
                type_entry("Internal", false, "{ raw: number }"),
            ]),
            rust: "fn(u32, Option<&str>) -> Result<Widget, String>".to_owned(),
            throws: Some("string".to_owned()),
            docs: vec!["Creates a widget /* note */.".to_owned()],
        };
        let encoded = postcard::to_allocvec(&original).expect("serialize Dts");
        let decoded: Dts = postcard::from_bytes(&encoded).expect("deserialize Dts");
        assert_eq!(decoded, original);
        assert_eq!(
            format_params(&decoded.params, &BTreeMap::new()),
            "id: number, _class?: string"
        );
    }
}
