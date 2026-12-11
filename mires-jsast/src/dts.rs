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

pub use mires_marker_abi::export::{
    parse_class_export, parse_default_export, try_encode_class_export, try_encode_default_export,
    ClassExportOp, ExportSymbolError, CLASS_EXPORT_PREFIX, DEFAULT_EXPORT_PREFIX,
};
pub use rcgjs_object::dts::{Dts, DtsParam, DtsTypeDecl};

/// Whether an exported function or class is emitted as a named export or the module's default
/// export.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ExportStyle {
    #[default]
    Named,
    Default,
}

impl ExportStyle {
    fn merge(&mut self, other: Self) {
        if other == Self::Default {
            *self = Self::Default;
        }
    }
}

/// Kind of static member on a synthesized TypeScript `class` declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StaticMemberKind {
    /// Static constructor (`__static_ctor$<method>`): return type is always the enclosing class.
    Ctor,
    /// Plain static method (`__static$<method>`): return type comes from its [`Dts`] signature.
    Method,
}

struct MemberSig<'a> {
    dts: &'a Dts,
    renames: &'a BTreeMap<String, String>,
}

struct NamedMember<'a> {
    name: &'a str,
    sig: MemberSig<'a>,
}

struct StaticMember<'a> {
    name: &'a str,
    sig: MemberSig<'a>,
    kind: StaticMemberKind,
}

struct FreeFnDts<'a> {
    name: &'a str,
    style: ExportStyle,
    sig: MemberSig<'a>,
}

/// Classified exported item placed into either a synthesized class or the module's free functions.
enum PlacedItem<'a> {
    ClassMember {
        class_name: &'a str,
        style: ExportStyle,
        op: ClassExportOp<'a>,
        sig: Option<MemberSig<'a>>,
    },
    FreeFn(FreeFnDts<'a>),
}

fn split_default_export(name: &str) -> (&str, ExportStyle) {
    match parse_default_export(name) {
        Some(stripped) => (stripped, ExportStyle::Default),
        None => (name, ExportStyle::Named),
    }
}

fn classify_export<'a>(
    item: &'a rcgjs_object::item::LinkItem,
    renames: &'a BTreeMap<String, String>,
) -> Option<PlacedItem<'a>> {
    if !item.linkage.is_exported() {
        return None;
    }
    let name = item
        .linkage
        .fixed_name_str()
        .unwrap_or_else(|| item.name.as_str());
    if let Some((raw_class_name, op)) = parse_class_export(name) {
        let (class_name, style) = split_default_export(raw_class_name);
        let sig = item.dts.as_ref().map(|dts| MemberSig { dts, renames });
        return Some(PlacedItem::ClassMember {
            class_name,
            style,
            op,
            sig,
        });
    }
    let dts = item.dts.as_ref()?;
    let (fn_name, style) = split_default_export(name);
    Some(PlacedItem::FreeFn(FreeFnDts {
        name: fn_name,
        style,
        sig: MemberSig { dts, renames },
    }))
}

#[derive(Default)]
struct ClassDts<'a> {
    style: ExportStyle,
    ctor: Option<MemberSig<'a>>,
    getters: Vec<NamedMember<'a>>,
    setters: Vec<NamedMember<'a>>,
    methods: Vec<NamedMember<'a>>,
    static_members: Vec<StaticMember<'a>>,
    has_drop: bool,
}

impl<'a> ClassDts<'a> {
    fn add_member(&mut self, op: ClassExportOp<'a>, sig: Option<MemberSig<'a>>) {
        match op {
            ClassExportOp::Drop => self.has_drop = true,
            ClassExportOp::Ctor => {
                if let Some(sig) = sig {
                    self.ctor = Some(sig);
                }
            }
            ClassExportOp::Method(name) | ClassExportOp::ConsumingMethod(name) => {
                if let Some(sig) = sig {
                    self.methods.push(NamedMember { name, sig });
                }
            }
            ClassExportOp::StaticCtor(name) => {
                if let Some(sig) = sig {
                    self.static_members.push(StaticMember {
                        name,
                        sig,
                        kind: StaticMemberKind::Ctor,
                    });
                }
            }
            ClassExportOp::StaticMethod(name) => {
                if let Some(sig) = sig {
                    self.static_members.push(StaticMember {
                        name,
                        sig,
                        kind: StaticMemberKind::Method,
                    });
                }
            }
            ClassExportOp::Getter(name) => {
                if let Some(sig) = sig {
                    self.getters.push(NamedMember { name, sig });
                }
            }
            ClassExportOp::Setter(name) => {
                if let Some(sig) = sig {
                    self.setters.push(NamedMember { name, sig });
                }
            }
        }
    }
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

/// Formats the single value parameter of a TypeScript `set` accessor.
///
/// TypeScript forbids optional `?` syntax on setter parameters (`TS1051`), so an optional
/// `Option<T>` parameter renders as `name: T | undefined` instead of `name?: T`.
fn format_setter_param(params: &[DtsParam], renames: &BTreeMap<String, String>) -> String {
    let Some(param) = params.first() else {
        return "value: unknown".to_owned();
    };
    let ty = rename_ts_type_idents(&param.ty, renames);
    let name = crate::jsast::sanitize_ident(&param.name);
    if param.optional {
        if ty == "undefined" || ty.ends_with(" | undefined") {
            format!("{name}: {ty}")
        } else {
            format!("{name}: {ty} | undefined")
        }
    } else {
        format!("{name}: {ty}")
    }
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
    type_imports: BTreeSet<String>,
    per_item_renames: Vec<BTreeMap<String, String>>,
}

fn is_class_drop_export(item: &rcgjs_object::item::LinkItem) -> bool {
    let name = item
        .linkage
        .fixed_name_str()
        .unwrap_or_else(|| item.name.as_str());
    matches!(parse_class_export(name), Some((_, ClassExportOp::Drop)))
}

/// Collects and deduplicates named types across all exported items in one module, disambiguating
/// any short-name collisions whose definitions differ (`Item`, `Item_2`, ...).
fn collect_module_types(items: &[&rcgjs_object::item::LinkItem]) -> CollectedTypes {
    let mut types: BTreeMap<String, DtsTypeDecl> = BTreeMap::new();
    let mut type_imports: BTreeSet<String> = BTreeSet::new();
    let mut by_bare: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut reserved: BTreeSet<String> = BTreeSet::new();

    for item in items {
        if !item.linkage.is_exported() || is_class_drop_export(item) {
            continue;
        }
        let Some(dts) = &item.dts else { continue };
        for name in dts.types.keys() {
            reserved.insert(name.clone());
        }
        for imp in &dts.type_imports {
            type_imports.insert(imp.clone());
        }
    }

    let mut per_item_renames = Vec::with_capacity(items.len());
    for item in items {
        if !item.linkage.is_exported() || is_class_drop_export(item) {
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
        type_imports,
        per_item_renames,
    }
}

/// The `.d.ts` for one emitted module.
///
/// Emits external `import type` clauses (from `#[js_opaque(ts_import = "...")]`), deduplicated
/// named type aliases, and exported entry points (functions and synthesized classes).
pub fn module_dts(label: &str, items: &[&rcgjs_object::item::LinkItem]) -> String {
    let mut out = format!(
        "// Generated by mires -- {label}\n\
         // Do not edit: it is rewritten on every build.\n"
    );

    let CollectedTypes {
        types,
        type_imports,
        per_item_renames,
    } = collect_module_types(items);
    if !type_imports.is_empty() {
        out.push('\n');
        for clause in &type_imports {
            out.push_str(&format!("import type {clause};\n"));
        }
    }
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

    let mut classes: BTreeMap<&str, ClassDts<'_>> = BTreeMap::new();
    let mut free_fns: Vec<FreeFnDts<'_>> = Vec::new();
    for (item, renames) in items.iter().zip(&per_item_renames) {
        match classify_export(item, renames) {
            Some(PlacedItem::ClassMember {
                class_name,
                style,
                op,
                sig,
            }) => {
                let entry = classes.entry(class_name).or_default();
                entry.style.merge(style);
                entry.add_member(op, sig);
            }
            Some(PlacedItem::FreeFn(free_fn)) => free_fns.push(free_fn),
            None => {}
        }
    }

    let has_exports =
        !free_fns.is_empty() || !classes.is_empty() || types.values().any(|decl| decl.exported);
    if !free_fns.is_empty() || classes.is_empty() {
        out.push('\n');
    }
    for free_fn in free_fns {
        let params = format_params(&free_fn.sig.dts.params, free_fn.sig.renames);
        let ret = rename_ts_type_idents(&free_fn.sig.dts.ret, free_fn.sig.renames);
        push_jsdoc(&mut out, "", free_fn.sig.dts, free_fn.sig.renames, true);
        let prefix = match free_fn.style {
            ExportStyle::Default => "export default function",
            ExportStyle::Named => "export declare function",
        };
        out.push_str(&format!("{prefix} {}({params}): {ret};\n", free_fn.name));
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
        let decl_prefix = match cls.style {
            ExportStyle::Default => "export default class",
            ExportStyle::Named => "export declare class",
        };
        if cls.has_drop {
            out.push_str(&format!(
                "{decl_prefix} {class_name} extends __MiresDisposableBase {{\n"
            ));
        } else {
            out.push_str(&format!("{decl_prefix} {class_name} {{\n"));
        }
        if let Some(ctor) = cls.ctor {
            push_jsdoc(&mut out, "  ", ctor.dts, ctor.renames, false);
            out.push_str(&format!(
                "  constructor({});\n",
                format_params(&ctor.dts.params, ctor.renames)
            ));
        }
        for getter in cls.getters {
            push_jsdoc(&mut out, "  ", getter.sig.dts, getter.sig.renames, false);
            let ret = rename_ts_type_idents(&getter.sig.dts.ret, getter.sig.renames);
            out.push_str(&format!("  get {}(): {ret};\n", getter.name));
        }
        for setter in cls.setters {
            push_jsdoc(&mut out, "  ", setter.sig.dts, setter.sig.renames, false);
            let param = format_setter_param(
                setter.sig.dts.params.get(1..).unwrap_or(&[]),
                setter.sig.renames,
            );
            out.push_str(&format!("  set {}({param});\n", setter.name));
        }
        for method in cls.methods {
            push_jsdoc(&mut out, "  ", method.sig.dts, method.sig.renames, false);
            let params = format_params(
                method.sig.dts.params.get(1..).unwrap_or(&[]),
                method.sig.renames,
            );
            let ret = rename_ts_type_idents(&method.sig.dts.ret, method.sig.renames);
            out.push_str(&format!("  {}({params}): {ret};\n", method.name));
        }
        for member in cls.static_members {
            push_jsdoc(&mut out, "  ", member.sig.dts, member.sig.renames, false);
            let params = format_params(&member.sig.dts.params, member.sig.renames);
            let ret = match member.kind {
                StaticMemberKind::Ctor => class_name.to_owned(),
                StaticMemberKind::Method => {
                    rename_ts_type_idents(&member.sig.dts.ret, member.sig.renames)
                }
            };
            out.push_str(&format!("  static {}({params}): {ret};\n", member.name));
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
    fn a_named_type_is_a_typescript_identifier() {
        // The Rust path is squashed rather than escaped, so `Option<&str>` and `core::fmt::Error`
        // both come out as something TypeScript will take as a name.
        assert!(!"OptionStr".contains(|c: char| !c.is_ascii_alphanumeric()));
    }

    #[test]
    fn module_dts_formats_single_line_and_throws_jsdoc() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
                rust: "fn(&str) -> Result<String, String>".to_owned(),
                throws: Some("Error".to_owned()),
                docs: Vec::new(),
            },
        );
        let documented = make_item(
            "render",
            Dts {
                params: vec![param("src", "string")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(&str) -> Result<String, String>".to_owned(),
                throws: Some("Error".to_owned()),
                docs: vec![
                    "Renders markdown to HTML.".to_owned(),
                    "Supports /* block */ notes.".to_owned(),
                ],
            },
        );
        let text = module_dts("demo", &[&plain, &throwing, &documented]);
        assert!(
            text.starts_with("// Generated by mires -- demo\n"),
            "{text}"
        );
        assert!(!text.contains("rustc_codegen_js"), "{text}");
        assert!(text.contains("type ParseOptions = { gfm?: boolean };\n"));
        assert!(text.contains(
            "/** `fn(&str) -> String` */\nexport declare function greet(name: string): string;\n"
        ));
        assert!(text.contains("/**\n * `fn(&str) -> Result<String, String>`\n * @throws {Error}\n */\nexport declare function parse(input: string): string;\n"));
        assert!(
            text.contains(
                "/**\n * Renders markdown to HTML.\n * Supports /* block *\\/ notes.\n *\n * `fn(&str) -> Result<String, String>`\n * @throws {Error}\n */\nexport declare function render(src: string): string;\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn module_dts_exports_named_types_and_deduplicates_preferring_export() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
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
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
                rust: "fn(mod_b::Item) -> Result<mod_b::Outer, mod_b::Item>".to_owned(),
                throws: Some("Error & { cause: Item }".to_owned()),
                docs: Vec::new(),
            },
        );
        let fn_b2 = make_item(
            "get_b_again",
            Dts {
                params: Vec::new(),
                ret: "Item".to_owned(),
                types: BTreeMap::from([type_entry("Item", true, "{ b: string }")]),
                type_imports: BTreeSet::new(),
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
                "* @throws {Error & { cause: Item_2 }}\n */\nexport declare function get_b(item: Item_2): Outer_2;\n"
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
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: &str, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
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
                type_imports: BTreeSet::new(),
                rust: "fn(i32) -> Result<*mut Counter, String>".to_owned(),
                throws: Some("Error".to_owned()),
                docs: Vec::new(),
            }),
        );
        let inc_fn = make_item(
            "__mires_cls$Counter$increment",
            Some(Dts {
                params: vec![param("__mires_self", "unknown"), opt_param("by", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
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
                type_imports: BTreeSet::new(),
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
   * @throws {Error}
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
    fn module_dts_omits_declare_module_and_emits_deduplicated_type_imports() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let shim = LinkItem {
            name: JsName::new("__rt".to_owned()),
            kind: ItemKind::Import,
            js: "import * as __rt from \"./shim.mjs\";\n".to_owned(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "./shim.mjs".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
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
            synthesized: None,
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
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let app_fn = LinkItem {
            name: JsName::new("App".to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new("App".to_owned())),
            debug_path: "App".to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: Some(Dts {
                params: Vec::new(),
                ret: "React.ReactElement".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::from(["* as React from \"react\"".to_owned()]),
                rust: "fn() -> Element".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let mount_fn = LinkItem {
            name: JsName::new("mountApp".to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new("mountApp".to_owned())),
            debug_path: "mountApp".to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: Some(Dts {
                params: Vec::new(),
                ret: "ReactDOM.Root".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::from([
                    "* as React from \"react\"".to_owned(),
                    "* as ReactDOM from \"react-dom/client\"".to_owned(),
                ]),
                rust: "fn() -> Root".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let text = module_dts("demo", &[&shim, &chunk, &ext, &app_fn, &mount_fn]);
        assert!(!text.contains("./shim.mjs"), "{text}");
        assert!(!text.contains("./shared.js"), "{text}");
        assert!(!text.contains("declare module"), "{text}");
        assert!(!text.contains("ext$Chart$h1"), "{text}");
        assert_eq!(
            text.matches("import type * as React from \"react\";\n")
                .count(),
            1,
            "{text}"
        );
        assert_eq!(
            text.matches("import type * as ReactDOM from \"react-dom/client\";\n")
                .count(),
            1,
            "{text}"
        );
    }

    #[test]
    fn module_dts_synthesizes_classes_and_methods_with_dollar_signs() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: String, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.clone())),
            debug_path: name,
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let foo_drop = make_item(
            try_encode_class_export("Foo$Bar", ClassExportOp::Drop).unwrap(),
            None,
        );
        let foo_ctor = make_item(
            try_encode_class_export("Foo$Bar", ClassExportOp::Ctor).unwrap(),
            Some(Dts {
                params: vec![param("seed", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(i32) -> u32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let foo_get = make_item(
            try_encode_class_export("Foo$Bar", ClassExportOp::Method("$get")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let foo_take = make_item(
            try_encode_class_export("Foo$Bar", ClassExportOp::ConsumingMethod("$take")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32) -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let widget_drop = make_item(
            try_encode_class_export("$Widget", ClassExportOp::Drop).unwrap(),
            None,
        );
        let widget_from = make_item(
            try_encode_class_export("$Widget", ClassExportOp::StaticCtor("$from")).unwrap(),
            Some(Dts {
                params: Vec::new(),
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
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
            type_imports: BTreeSet::from(["* as React from \"react\"".to_owned()]),
            rust: "fn(u32, Option<&str>) -> Result<Widget, String>".to_owned(),
            throws: Some("Error".to_owned()),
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

    #[test]
    fn module_dts_emits_export_default_for_functions_and_classes() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: String, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.clone())),
            debug_path: name,
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let default_fn = make_item(
            try_encode_default_export("renderApp").unwrap(),
            Some(Dts {
                params: vec![param("title", "string"), opt_param("dark", "boolean")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(&str, Option<bool>) -> Result<String, String>".to_owned(),
                throws: Some("Error".to_owned()),
                docs: vec!["Renders the application shell.".to_owned()],
            }),
        );
        let named_fn = make_item(
            "version".to_owned(),
            Some(Dts {
                params: Vec::new(),
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn() -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let fn_dts = module_dts("entry", &[&default_fn, &named_fn]);
        assert!(
            !fn_dts.contains(DEFAULT_EXPORT_PREFIX),
            "default wire prefix must not leak into .d.ts:\n{fn_dts}"
        );
        assert!(
            fn_dts.contains(
                "/**\n * Renders the application shell.\n *\n * `fn(&str, Option<bool>) -> Result<String, String>`\n * @throws {Error}\n */\nexport default function renderApp(title: string, dark?: boolean): string;\n"
            ),
            "{fn_dts}"
        );
        assert!(
            fn_dts.contains("export declare function version(): string;\n"),
            "{fn_dts}"
        );

        let wire_app = try_encode_default_export("App").unwrap();
        let app_drop = make_item(
            try_encode_class_export(&wire_app, ClassExportOp::Drop).unwrap(),
            None,
        );
        let app_ctor = make_item(
            try_encode_class_export(&wire_app, ClassExportOp::Ctor).unwrap(),
            Some(Dts {
                params: vec![param("initial", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(i32) -> u32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let app_render = make_item(
            try_encode_class_export(&wire_app, ClassExportOp::Method("render")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "string".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32) -> String".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let app_from_zero = make_item(
            try_encode_class_export(&wire_app, ClassExportOp::StaticCtor("fromZero")).unwrap(),
            Some(Dts {
                params: Vec::new(),
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn() -> u32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let class_dts = module_dts(
            "app",
            &[&app_drop, &app_ctor, &app_render, &app_from_zero, &named_fn],
        );
        assert!(
            !class_dts.contains(DEFAULT_EXPORT_PREFIX) && !class_dts.contains(CLASS_EXPORT_PREFIX),
            "wire prefixes must not leak into class .d.ts:\n{class_dts}"
        );
        assert!(
            class_dts.contains(
                "export default class App extends __MiresDisposableBase {\n  \
                 constructor(initial: number);\n  \
                 render(): string;\n  \
                 static fromZero(): App;\n  \
                 free(): void;\n}\n"
            ),
            "{class_dts}"
        );
        assert!(
            class_dts.contains("export declare function version(): string;\n"),
            "{class_dts}"
        );

        // Drop-less default class emits `export default class Name {`.
        let wire_bare = try_encode_default_export("Bare").unwrap();
        let bare_static = make_item(
            try_encode_class_export(&wire_bare, ClassExportOp::StaticMethod("ping")).unwrap(),
            Some(Dts {
                params: Vec::new(),
                ret: "void".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn()".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let bare_dts = module_dts("bare", &[&bare_static]);
        assert!(
            bare_dts.contains("export default class Bare {\n  static ping(): void;\n}\n"),
            "{bare_dts}"
        );
    }

    #[test]
    fn module_dts_emits_class_getters_and_setters_with_jsdoc_and_safe_params() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: String, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.clone())),
            debug_path: name,
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let drop_fn = make_item(
            try_encode_class_export("Counter", ClassExportOp::Drop).unwrap(),
            None,
        );
        let get_count = make_item(
            try_encode_class_export("Counter", ClassExportOp::Getter("count")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_self", "number")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32) -> i32".to_owned(),
                throws: None,
                docs: vec!["Current counter value.".to_owned()],
            }),
        );
        let set_count = make_item(
            try_encode_class_export("Counter", ClassExportOp::Setter("count")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_self", "number"), param("value", "number")],
                ret: "void".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32, i32)".to_owned(),
                throws: None,
                docs: vec!["Updates the counter value.".to_owned()],
            }),
        );
        let set_label = make_item(
            try_encode_class_export("Counter", ClassExportOp::Setter("label")).unwrap(),
            Some(Dts {
                params: vec![
                    param("__mires_self", "number"),
                    opt_param("class", "string"),
                ],
                ret: "void".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(u32, Option<String>)".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let text = module_dts("demo", &[&drop_fn, &get_count, &set_count, &set_label]);
        assert!(!text.contains("__mires_cls$"), "{text}");
        let expected = "\
export declare class Counter extends __MiresDisposableBase {
  /**
   * Current counter value.
   *
   * `fn(u32) -> i32`
   */
  get count(): number;
  /**
   * Updates the counter value.
   *
   * `fn(u32, i32)`
   */
  set count(value: number);
  set label(_class: string | undefined);
  free(): void;
}
";
        assert!(
            text.contains(expected),
            "expected getter/setter class .d.ts:\n{expected}\ngot:\n{text}"
        );
    }

    #[test]
    fn module_dts_strips_host_box_first_param_and_skips_drop_types() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let make_item = |name: String, dts: Option<Dts>| LinkItem {
            name: JsName::new(name.clone()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.clone())),
            debug_path: name,
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };

        let drop_fn = make_item(
            try_encode_class_export("Counter", ClassExportOp::Drop).unwrap(),
            Some(Dts {
                params: vec![param("__mires_ptr", "HostBox<Counter>")],
                ret: "void".to_owned(),
                types: BTreeMap::from([type_entry(
                    "InternalBox",
                    false,
                    "{ readonly __miresHostBox: Counter }",
                )]),
                type_imports: BTreeSet::new(),
                rust: "fn(HostBox<Counter>)".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let ctor_fn = make_item(
            try_encode_class_export("Counter", ClassExportOp::Ctor).unwrap(),
            Some(Dts {
                params: vec![param("initial", "number")],
                ret: "HostBox<Counter>".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(i32) -> HostBox<Counter>".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let get_val = make_item(
            try_encode_class_export("Counter", ClassExportOp::Getter("value")).unwrap(),
            Some(Dts {
                params: vec![param("__mires_ptr", "HostBox<Counter>")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(HostBox<Counter>) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let set_val = make_item(
            try_encode_class_export("Counter", ClassExportOp::Setter("value")).unwrap(),
            Some(Dts {
                params: vec![
                    param(
                        "__mires_ptr",
                        "{ readonly __miresHostBox: Counter, readonly kind: \"box\" }",
                    ),
                    param("next", "number"),
                ],
                ret: "void".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(HostBox<Counter>, i32)".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let add_fn = make_item(
            try_encode_class_export("Counter", ClassExportOp::Method("add")).unwrap(),
            Some(Dts {
                params: vec![
                    param("__mires_ptr", "HostBox<Counter>"),
                    param("delta", "number"),
                    opt_param("cap", "number"),
                ],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(HostBox<Counter>, i32, Option<i32>) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let take_fn = make_item(
            try_encode_class_export("Counter", ClassExportOp::ConsumingMethod("intoValue"))
                .unwrap(),
            Some(Dts {
                params: vec![param("__mires_ptr", "HostBox<Counter>")],
                ret: "number".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn(HostBox<Counter>) -> i32".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );
        let static_ctor = make_item(
            try_encode_class_export("Counter", ClassExportOp::StaticCtor("fromZero")).unwrap(),
            Some(Dts {
                params: Vec::new(),
                ret: "HostBox<Counter>".to_owned(),
                types: BTreeMap::new(),
                type_imports: BTreeSet::new(),
                rust: "fn() -> HostBox<Counter>".to_owned(),
                throws: None,
                docs: Vec::new(),
            }),
        );

        let text = module_dts(
            "demo",
            &[
                &drop_fn,
                &ctor_fn,
                &get_val,
                &set_val,
                &add_fn,
                &take_fn,
                &static_ctor,
            ],
        );
        assert!(!text.contains("__mires_ptr"), "{text}");
        assert!(!text.contains("HostBox"), "{text}");
        assert!(!text.contains("InternalBox"), "{text}");
        let expected = "\
export declare class Counter extends __MiresDisposableBase {
  constructor(initial: number);
  get value(): number;
  set value(next: number);
  add(delta: number, cap?: number): number;
  intoValue(): number;
  static fromZero(): Counter;
  free(): void;
}
";
        assert!(
            text.contains(expected),
            "expected HostBox class .d.ts:\n{expected}\ngot:\n{text}"
        );
    }

    #[test]
    fn generic_host_box_and_list_props_aliases_deduplicate_across_exports() {
        use rcgjs_object::item::{ItemKind, JsName, LinkItem, Linkage};

        let host_box_decl = || DtsTypeDecl {
            exported: true,
            body: "{ readonly __miresHostBox: T }".to_owned(),
        };
        let mut types_a = BTreeMap::new();
        types_a.insert("HostBox<T>".to_owned(), host_box_decl());
        types_a.insert(
            "ListProps<T>".to_owned(),
            DtsTypeDecl {
                exported: true,
                body: "{ items: T[] }".to_owned(),
            },
        );
        types_a.insert(
            "Item".to_owned(),
            DtsTypeDecl {
                exported: true,
                body: "{ id: number }".to_owned(),
            },
        );
        let mut types_b = BTreeMap::new();
        types_b.insert("HostBox<T>".to_owned(), host_box_decl());
        types_b.insert(
            "ListProps<T>".to_owned(),
            DtsTypeDecl {
                exported: true,
                body: "{ items: T[] }".to_owned(),
            },
        );

        let make_link_item = |name: &str, dts: Dts| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new(name.to_owned())),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: Some(dts),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let fn_a = make_link_item(
            "make_list",
            Dts {
                params: vec![DtsParam {
                    name: "props".to_owned(),
                    ty: "ListProps<Item>".to_owned(),
                    optional: false,
                }],
                ret: "HostBox<Item>".to_owned(),
                types: types_a,
                type_imports: BTreeSet::new(),
                rust: "fn(ListProps<Item>) -> HostBox<Item>".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let fn_b = make_link_item(
            "make_num_list",
            Dts {
                params: vec![DtsParam {
                    name: "props".to_owned(),
                    ty: "ListProps<number>".to_owned(),
                    optional: false,
                }],
                ret: "HostBox<number>".to_owned(),
                types: types_b,
                type_imports: BTreeSet::new(),
                rust: "fn(ListProps<i32>) -> HostBox<i32>".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let rendered = module_dts("demo", &[&fn_a, &fn_b]);
        assert_eq!(
            rendered
                .matches("export type HostBox<T> = { readonly __miresHostBox: T };\n")
                .count(),
            1,
            "{rendered}"
        );
        assert_eq!(
            rendered
                .matches("export type ListProps<T> = { items: T[] };\n")
                .count(),
            1,
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "export declare function make_list(props: ListProps<Item>): HostBox<Item>;\n"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "export declare function make_num_list(props: ListProps<number>): HostBox<number>;\n"
            ),
            "{rendered}"
        );
    }
}
