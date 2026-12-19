//! `.d.ts` synthesis, `TyCtxt` side: maps Rust function signatures to [`Dts`] records.
//!
//! The [`Dts`] wire types live in [`mires_object::dts`] and the link-time `.d.ts` writer lives
//! in `mires_jsast::dts`; the link step
//! has no `TyCtxt` to walk Rust types with, and this half writes nothing to disk.
//!
//! # Why the representation makes this worth having
//!
//! The types are readable because the value model is nameable. A fieldless enum is its variant's
//! NAME, so it is a union of string literals and TypeScript narrows it; an enum with a payload is
//! an object under [`TAG`], so it is a discriminated union and TypeScript narrows that too. Before
//! the string-tag migration both were integers, and every one of them would have been `number`.
//!
//! # What is opaque, and why that is the honest answer
//!
//! A `Sig`, a `Node`, a `JsValue` and an `Owner` are one-word handles whose contents are the
//! runtime's: a `Sig<T>` is really the `[read, write]` pair `createSignal` answered. Spelling that
//! as `number`, which is what the handle's field says, would be a lie a caller could act on. They
//! are declared as distinct opaque types instead, so TypeScript refuses to swap one for another
//! and refuses to do arithmetic on either.
//!
//! [`TAG`]: crate::value::TAG

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mires_marker_abi::export::{
    parse_class_export, ClassExportOp, ExportFieldFlags, ExportSchemaWire,
};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt};

use mires_object::dts::{DtsParam, DtsTypeDecl};
use mires_object::jir::types::{BoundaryKind, WireEnumRepr};

use crate::jir::classify::classify_boundary;
use crate::value::{jir_enum_repr, TAG};

pub(crate) use mires_object::dts::Dts;

/// Safety depth ceiling for non-nominal structural recursion; nominal structs and enums break
/// cycles immediately via `DtsState::resolved_names` before checking this ceiling.
const MAX_DEPTH: u32 = 32;

/// TypeScript spelling discovered from a `#[js_opaque]` associated constant (`__MIRES_TS_TYPE`).
enum OpaqueTs {
    /// Non-empty explicit TS type spelling (e.g. `"JSX.Element"`), emitted inline.
    Explicit(String),
    /// Empty `__MIRES_TS_TYPE`, emitted as a branded unique-symbol type alias.
    Branded(String),
}

/// Per-signature `.d.ts` synthesis state: tracks named type bodies and resolves clean short names
/// with automatic full-path disambiguation on intra-signature collisions.
struct DtsState<'tcx> {
    tcx: TyCtxt<'tcx>,
    types: BTreeMap<String, DtsTypeDecl>,
    type_imports: BTreeSet<String>,
    name_owners: BTreeMap<String, Ty<'tcx>>,
    resolved_names: FxHashMap<Ty<'tcx>, String>,
    /// True while walking function parameters; false while walking return / `@throws` types so
    /// return-only structs do not unnecessarily mark `#[js_export(default)]` fields optional.
    in_input: bool,
}

impl<'tcx> DtsState<'tcx> {
    fn new(tcx: TyCtxt<'tcx>) -> Self {
        Self {
            tcx,
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
            name_owners: BTreeMap::new(),
            resolved_names: FxHashMap::default(),
            in_input: true,
        }
    }

    /// Resolves a TypeScript alias name for `ty`, returning `(name, already_registered)`.
    fn resolve_nominal_name(&mut self, ty: Ty<'tcx>, is_js_export: bool) -> (String, bool) {
        if let Some(existing) = self.resolved_names.get(&ty) {
            return (existing.clone(), true);
        }
        let preferred = if is_js_export {
            ts_short_name(self.tcx, ty)
        } else {
            ts_name(self.tcx, ty)
        };
        let chosen = self.claim_name(ty, preferred);
        self.resolved_names.insert(ty, chosen.clone());
        (chosen, false)
    }

    fn claim_name(&mut self, ty: Ty<'tcx>, preferred: String) -> String {
        if !self.name_owners.contains_key(&preferred) {
            self.name_owners.insert(preferred.clone(), ty);
            return preferred;
        }
        let full = ts_name(self.tcx, ty);
        if !self.name_owners.contains_key(&full) {
            self.name_owners.insert(full.clone(), ty);
            return full;
        }
        let mut suffix = 2u32;
        loop {
            let candidate = format!("{full}_{suffix}");
            if !self.name_owners.contains_key(&candidate) {
                self.name_owners.insert(candidate.clone(), ty);
                return candidate;
            }
            suffix += 1;
        }
    }
}

/// The signature of `instance`, whose emitted parameters are `params`.
///
/// When `is_js_export` is `true` (`#[js_export]` / `link_section = "mires.export.v1"`), the
/// generated TypeScript describes the marshaled JavaScript boundary surface (`string` for
/// `String`, `T[]` for `Vec<T>`/`&[T]`, `T | undefined` / `field?: T` for `Option<T>`, unwrapped
/// `T` with `@throws` for top-level `Result<T, E>`, and native types for `JsValue`/`JsString`/
/// `JsArray`). When `false`, the signature reflects the raw internal value model unchanged.
///
/// Returns `None` when the emitted parameter list and the Rust signature disagree in length, which
/// is every shape that takes a hidden argument: a `#[track_caller]` callee takes a `Location`, and
/// a `"rust-call"` body takes its arguments splatted out of a tuple. Neither is an exported entry
/// point, and describing one wrongly would be worse than not describing it.
pub(crate) fn signature<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    params: &[String],
    is_js_export: bool,
) -> Option<Dts> {
    let sig = tcx.normalize_erasing_late_bound_regions(
        crate::value::typing_env(),
        instance.ty(tcx, crate::value::typing_env()).fn_sig(tcx),
    );
    if sig.inputs().len() != params.len() {
        return None;
    }

    let class_op = is_js_export
        .then(|| parse_class_export(tcx.symbol_name(instance).name).map(|(_, op)| op))
        .flatten();
    if matches!(class_op, Some(ClassExportOp::Drop)) {
        // Carry class-level `///` docs (from `#[js_export] impl Foo` or fallback `struct Foo`)
        // on the class drop marker so `mires-jsast::dts::module_dts` renders them on
        // `export declare class Foo` without emitting any duplicate type alias.
        let mut docs = extract_doc(tcx, instance);
        if docs.is_empty() {
            if let Some(&first_input) = sig.inputs().first() {
                if let ty::Adt(_, args) = first_input.kind() {
                    if let Some(self_ty) = args.types().next() {
                        if let ty::Adt(self_def, _) = self_ty.kind() {
                            docs = extract_def_docs(tcx, self_def.did());
                        }
                    }
                }
            }
        }
        if docs.is_empty() {
            return None;
        }
        return Some(Dts {
            params: Vec::new(),
            ret: "void".to_owned(),
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
            rust: String::new(),
            throws: None,
            docs,
        });
    }
    let skip_self_ptr_param = matches!(
        class_op,
        Some(
            ClassExportOp::Method(_)
                | ClassExportOp::ConsumingMethod(_)
                | ClassExportOp::Getter(_)
                | ClassExportOp::Setter(_)
        )
    );
    let skip_ctor_ret = matches!(
        class_op,
        Some(
            ClassExportOp::Ctor
                | ClassExportOp::StaticCtor(_)
                | ClassExportOp::StaticOptCtor(_)
                | ClassExportOp::AsyncStaticCtor(_)
                | ClassExportOp::AsyncStaticOptCtor(_)
        )
    );

    let mut state = DtsState::new(tcx);
    let optional_tail_start = if is_js_export {
        sig.inputs()
            .iter()
            .rposition(|ty| option_inner_ty(tcx, *ty).is_none())
            .map_or(0, |idx| idx + 1)
    } else {
        sig.inputs().len()
    };
    let named = params
        .iter()
        .zip(sig.inputs())
        .enumerate()
        .map(|(idx, (name, ty))| {
            if idx == 0 && skip_self_ptr_param {
                // Instance class helpers receive `__mires_ptr: HostBox<Self>` as param 0, which
                // `mires_jsast::dts::module_dts` strips when synthesizing `declare class`. Avoid
                // walking `HostBox<Self>` here so internal `Self` / `HostBox<T>` type aliases do
                // not collide with `export declare class Self`.
                return DtsParam {
                    name: name.clone(),
                    ty: "unknown".to_owned(),
                    optional: false,
                };
            }
            if is_js_export && idx >= optional_tail_start {
                if let Some(inner) = option_inner_ty(tcx, *ty) {
                    return DtsParam {
                        name: name.clone(),
                        ty: ts_type(&mut state, inner, 0, true),
                        optional: true,
                    };
                }
            }
            DtsParam {
                name: name.clone(),
                ty: ts_type(&mut state, *ty, 0, is_js_export),
                optional: false,
            }
        })
        .collect();
    let rust = format!("{sig}");
    state.in_input = false;
    let mut throws = None;
    let ret = if skip_ctor_ret {
        // Class constructors and static constructors return `HostBox<Self>` (or
        // `Result<HostBox<Self>, E>`); `module_dts` synthesizes the class return type directly,
        // so only extract `@throws` error metadata without emitting a duplicate `export type Self`.
        let inner_out = typed_promise_inner(tcx, sig.output()).unwrap_or(sig.output());
        if let Some((_, err_ty)) = result_type_args(tcx, inner_out) {
            throws = Some(dts_throws_type(&mut state, err_ty));
        }
        "void".to_owned()
    } else if is_js_export {
        if let Some(inner_ty) = typed_promise_inner(tcx, sig.output()) {
            if let Some((ok_ty, err_ty)) = result_type_args(tcx, inner_ty) {
                let ok_ts = if ok_ty.is_unit() {
                    "void".to_owned()
                } else {
                    ts_type(&mut state, ok_ty, 0, true)
                };
                throws = Some(dts_throws_type(&mut state, err_ty));
                format!("Promise<{ok_ts}>")
            } else if inner_ty.is_unit() {
                "Promise<void>".to_owned()
            } else {
                format!("Promise<{}>", ts_type(&mut state, inner_ty, 0, true))
            }
        } else if let Some((ok_ty, err_ty)) = result_type_args(tcx, sig.output()) {
            let ok_ts = if ok_ty.is_unit() {
                "void".to_owned()
            } else {
                ts_type(&mut state, ok_ty, 0, true)
            };
            throws = Some(dts_throws_type(&mut state, err_ty));
            ok_ts
        } else if sig.output().is_unit() {
            "void".to_owned()
        } else {
            ts_type(&mut state, sig.output(), 0, true)
        }
    } else {
        match sig.output().is_unit() {
            true => "void".to_owned(),
            false => ts_type(&mut state, sig.output(), 0, false),
        }
    };

    Some(Dts {
        params: named,
        ret,
        types: state.types,
        type_imports: state.type_imports,
        rust,
        throws,
        docs: extract_doc(tcx, instance),
    })
}

/// Formats the runtime JavaScript error type thrown by `emit_out::build_throw_error_expr` for an
/// exported `Result<T, E>` error type `err_ty`.
///
/// String errors (`String`, `&str`, `JsString`), `mires::JsError`, `Error` handles, and `JsValue`
/// emit `Error`; structured Rust error values emit `Error & { cause: E }`.
fn dts_throws_type<'tcx>(state: &mut DtsState<'tcx>, err_ty: Ty<'tcx>) -> String {
    if is_mires_js_error(state.tcx, err_ty) {
        return "Error".to_owned();
    }
    let err_ts = ts_type(state, err_ty, 0, true);
    if matches!(err_ts.as_str(), "string" | "Error" | "unknown") {
        "Error".to_owned()
    } else {
        format!("Error & {{ cause: {err_ts} }}")
    }
}

fn is_mires_js_error<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    if tcx.item_name(did).as_str() != "JsError" {
        return false;
    }
    if tcx.crate_name(did.krate).as_str() == "mires" {
        return true;
    }
    let path = tcx.def_path_str(did);
    path == "mires::error::JsError"
        || path == "mires::JsError"
        || path.ends_with("::mires::error::JsError")
}

/// Extracts cleaned `///` doc comment lines from an exported function item, if any.
fn extract_doc<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> Vec<String> {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return Vec::new();
    };
    extract_def_docs(tcx, def_id)
}

/// Extracts `///` doc comment lines from any Rust item, field, or enum variant `DefId`,
/// preserving paragraph breaks (single empty line) and cleaning Rust intra-doc links.
fn extract_def_docs(tcx: TyCtxt<'_>, def_id: DefId) -> Vec<String> {
    let mut lines = Vec::new();
    let mut prev_blank = true;
    #[expect(
        deprecated,
        reason = "collects all doc attributes on a DefId in declaration order"
    )]
    let attrs = tcx.get_all_attrs(def_id);
    for attr in attrs {
        let rustc_attr_ir::Attribute::Parsed(rustc_attr_ir::AttributeKind::DocComment {
            comment,
            ..
        }) = attr
        else {
            continue;
        };
        for raw_line in comment.as_str().lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                if !prev_blank {
                    lines.push(String::new());
                    prev_blank = true;
                }
            } else {
                lines.push(clean_rust_doc_links(trimmed));
                prev_blank = false;
            }
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// Simplifies Rust intra-doc links in a doc line into plain Markdown/JSDoc:
/// - `[`crate::foo::Bar`]` -> `` `Bar` `` (or `` `Type::item` ``)
/// - `[`Bar`]` -> `` `Bar` ``
/// - `[label](crate::foo::Bar)` (non-URL target) -> `label`
/// - `[label][`Bar`]` -> `label`
fn clean_rust_doc_links(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            // Pattern 1: `[`path`]` (optionally followed by `(...)` or `[...]`)
            if bytes.get(i + 1) == Some(&b'`') {
                if let Some(close_tick) = line[i + 2..].find("`]") {
                    let raw_target = &line[i + 2..i + 2 + close_tick];
                    let after_bracket = i + 2 + close_tick + 2;
                    let cleaned = shorten_rust_doc_path(raw_target);
                    out.push('`');
                    out.push_str(cleaned);
                    out.push('`');
                    // Skip trailing Rust intra-doc destination `(...)` or `[...]` when non-URL.
                    if let Some(rest) = line.get(after_bracket..) {
                        if let Some(skip_len) = trailing_rust_link_dest(rest) {
                            i = after_bracket + skip_len;
                            continue;
                        }
                    }
                    i = after_bracket;
                    continue;
                }
            }
            // Pattern 2: `[label](rust::path)` or `[label][`target`]`
            if let Some(close_label) = line[i + 1..].find(']') {
                let label = &line[i + 1..i + 1 + close_label];
                let after_label = i + 1 + close_label + 1;
                if let Some(rest) = line.get(after_label..) {
                    if let Some(skip_len) = trailing_rust_link_dest(rest) {
                        out.push_str(label);
                        i = after_label + skip_len;
                        continue;
                    }
                }
            }
        }
        let ch = line[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Shortens a Rust path inside `[`...`]` to its readable trailing item (preserving `Type::method`
/// when the penultimate segment is an uppercase type name).
fn shorten_rust_doc_path(path: &str) -> &str {
    let trimmed = path.trim();
    let parts: Vec<&str> = trimmed.split("::").filter(|p| !p.is_empty()).collect();
    match parts.as_slice() {
        [] => trimmed,
        [single] => single,
        [.., prev, last] if prev.chars().next().is_some_and(|c| c.is_ascii_uppercase()) => {
            let suffix_len = prev.len() + 2 + last.len();
            &trimmed[trimmed.len() - suffix_len..]
        }
        [.., last] => last,
    }
}

/// If `rest` begins with a non-URL Markdown link target `(...)` or reference `[...]` pointing at
/// a Rust item path, returns its byte length to strip. Real URLs (`http://`, `https://`, `/`, `#`)
/// are preserved untouched.
fn trailing_rust_link_dest(rest: &str) -> Option<usize> {
    if let Some(after_open) = rest.strip_prefix('(') {
        let close = after_open.find(')')?;
        let dest = after_open[..close].trim();
        let is_url = dest.starts_with("http://")
            || dest.starts_with("https://")
            || dest.starts_with("mailto:")
            || dest.starts_with('/')
            || dest.starts_with('#');
        if !is_url && !dest.is_empty() {
            return Some(1 + close + 1);
        }
    } else if let Some(after_open) = rest.strip_prefix('[') {
        let close = after_open.find(']')?;
        let dest = after_open[..close].trim();
        if dest.starts_with('`') || dest.contains("::") {
            return Some(1 + close + 1);
        }
    }
    None
}

/// Renders a slice of cleaned doc lines as a single-line or multi-line JSDoc block with `indent`,
/// escaping `*/` so it cannot terminate the block early.
fn format_jsdoc_block(docs: &[String], indent: &str) -> Option<String> {
    if !docs.iter().any(|l| !l.is_empty()) {
        return None;
    }
    if docs.len() == 1 {
        let safe = docs[0].replace("*/", "*\\/");
        return Some(format!("{indent}/** {safe} */"));
    }
    let mut out = format!("{indent}/**\n");
    for line in docs {
        if line.is_empty() {
            let _ = writeln!(out, "{indent} *");
        } else {
            let safe = line.replace("*/", "*\\/");
            let _ = writeln!(out, "{indent} * {safe}");
        }
    }
    let _ = write!(out, "{indent} */");
    Some(out)
}

/// Formats an integer enum variant discriminant for `.d.mts` numeric / bigint literal unions.
fn format_int_discriminant(
    raw: u128,
    width: mires_object::jir::types::IntWidth,
    signed: bool,
) -> String {
    let bits = width.bits();
    if bits >= 64 {
        if bits == 64 {
            if signed {
                format!("{}n", raw as i64)
            } else {
                format!("{}n", raw as u64)
            }
        } else if signed {
            format!("{}n", raw as i128)
        } else {
            format!("{raw}n")
        }
    } else if signed {
        let shift = 128 - bits;
        let val = ((raw as i128) << shift) >> shift;
        val.to_string()
    } else {
        let mask = (1u128 << bits) - 1;
        (raw & mask).to_string()
    }
}

/// Formats `inner` as a TypeScript array type, parenthesizing unions, intersections, and function
/// types.
fn ts_array_type(inner: String) -> String {
    if inner.contains(" | ") || inner.contains(" & ") || inner.contains(" => ") {
        format!("({inner})[]")
    } else {
        format!("{inner}[]")
    }
}

/// If `ty` is `Option<T>`, returns `Some(T)`.
fn option_inner_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::Option {
        return None;
    }
    let inner = args.types().next();
    inner
}

/// If `ty` is `Result<T, E>`, returns `Some((T, E))`.
fn result_type_args<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<(Ty<'tcx>, Ty<'tcx>)> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::Result {
        return None;
    }
    let mut types = args.types();
    Some((types.next()?, types.next()?))
}

/// If `ty` is `mires_js::promise::TypedPromise<R>`, returns `Some(R)`.
fn typed_promise_inner<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::TypedPromise {
        return None;
    }
    let inner = args.types().next();
    inner
}

/// Whether map key type `ty` is a string key (`String`, `&str`, or `str`), which marshals to
/// TypeScript `Record<string, V>` rather than `Map<K, V>`.
fn is_string_key_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.kind() {
        ty::Str => true,
        ty::Ref(_, pointee, mutbl) if !mutbl.is_mut() => pointee.is_str(),
        ty::Adt(def, _) => classify_boundary(tcx, def.did()) == BoundaryKind::String,
        _ => false,
    }
}

/// Whether generic allocator argument `alloc_arg` of `Box`/`Vec` is a custom (non-`Global`)
/// allocator.
fn has_custom_allocator<'tcx>(
    tcx: TyCtxt<'tcx>,
    args: ty::GenericArgs<'tcx>,
    alloc_arg: usize,
) -> bool {
    let Some(allocator) = args.types().nth(alloc_arg) else {
        return false;
    };
    let Some(global) = tcx.lang_items().global_alloc_ty() else {
        return false;
    };
    !matches!(
        allocator.kind(),
        ty::Adt(def, alloc_args) if def.did() == global && alloc_args.is_empty()
    )
}

/// Formats a map-like `(K, V)` generic type as `Record<string, V>` or `Map<K, V>`.
fn ts_map_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let mut type_args = args.types();
    let Some(key_ty) = type_args.next() else {
        return "Map<unknown, unknown>".to_owned();
    };
    let val_ts = type_args
        .next()
        .map(|val_ty| ts_type(state, val_ty, depth + 1, true))
        .unwrap_or_else(|| "unknown".to_owned());
    if is_string_key_ty(state.tcx, key_ty) {
        format!("Record<string, {val_ts}>")
    } else {
        let key_ts = ts_type(state, key_ty, depth + 1, true);
        format!("Map<{key_ts}, {val_ts}>")
    }
}

/// Formats a set-like `T` generic type as `Set<T>`.
fn ts_set_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let elem_ts = args
        .types()
        .next()
        .map(|elem_ty| ts_type(state, elem_ty, depth + 1, true))
        .unwrap_or_else(|| "unknown".to_owned());
    format!("Set<{elem_ts}>")
}

/// Registers the reusable generic `HostBox<T>` brand alias once per `.d.ts` signature.
fn register_host_box_type(types: &mut BTreeMap<String, DtsTypeDecl>) {
    types
        .entry("HostBox<T>".to_owned())
        .or_insert_with(|| DtsTypeDecl {
            exported: true,
            body: "{ readonly __miresHostBox: T }".to_owned(),
        });
}

/// Formats `mires_js::HostBox<T>` as `HostBox<T>` while ensuring the generic brand alias is
/// declared in `state.types`.
fn ts_host_box_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    register_host_box_type(&mut state.types);
    let inner = args
        .types()
        .next()
        .map(|inner| ts_type(state, inner, depth + 1, true))
        .unwrap_or_else(|| "unknown".to_owned());
    format!("HostBox<{inner}>")
}

/// Formats a callable `(Args, Ret)` generic type (`JsFn` / `DisposableCallback`) as
/// `(arg0: A, ...) => Ret`.
fn ts_fn_type<'tcx>(state: &mut DtsState<'tcx>, args: ty::GenericArgs<'tcx>, depth: u32) -> String {
    let mut type_args = args.types();
    let params_ts = match type_args.next() {
        Some(args_ty) => match args_ty.kind() {
            ty::Tuple(elems) => elems
                .iter()
                .enumerate()
                .map(|(i, elem)| format!("arg{i}: {}", ts_type(state, elem, depth + 1, true)))
                .collect::<Vec<_>>()
                .join(", "),
            _ => format!("arg0: {}", ts_type(state, args_ty, depth + 1, true)),
        },
        None => String::new(),
    };
    let ret_ts = match type_args.next() {
        Some(ret_ty) if ret_ty.is_unit() => "void".to_owned(),
        Some(ret_ty) => ts_type(state, ret_ty, depth + 1, true),
        None => "void".to_owned(),
    };
    format!("({params_ts}) => {ret_ts}")
}

/// Formats a `DisposableCallback<Args, Ret>` from its rendered callable signature.
fn format_disposable_callback_ts(fn_sig: &str) -> String {
    format!("({fn_sig}) & {{ dispose(): void }}")
}

/// Formats a canonical [`BoundaryKind`] ADT for `#[js_export]` `.d.ts` output.
///
/// Returns `None` for ordinary user ADTs (`BoundaryKind::None`) and opaque handles
/// (`BoundaryKind::Opaque`, handled uniformly for both exported and raw signatures).
fn boundary_adt_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    kind: BoundaryKind,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> Option<String> {
    let tcx = state.tcx;
    match kind {
        BoundaryKind::None | BoundaryKind::Opaque => None,
        BoundaryKind::HostAny => Some("unknown".to_owned()),
        BoundaryKind::JsObject => Some("Record<string, unknown>".to_owned()),
        BoundaryKind::HostBox => Some(ts_host_box_type(state, args, depth)),
        BoundaryKind::DisposableCallback => Some(format_disposable_callback_ts(&ts_fn_type(
            state, args, depth,
        ))),
        BoundaryKind::JsUint8Array => Some("Uint8Array".to_owned()),
        BoundaryKind::JsString | BoundaryKind::String => Some("string".to_owned()),
        BoundaryKind::JsArray => {
            let elem = args
                .types()
                .next()
                .map(|inner| ts_type(state, inner, depth + 1, true))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(ts_array_type(elem))
        }
        BoundaryKind::Vec => {
            if has_custom_allocator(tcx, args, 1) {
                return None;
            }
            if let Some(inner) = args.types().next() {
                if matches!(inner.kind(), ty::Uint(ty::UintTy::U8)) {
                    return Some("Uint8Array".to_owned());
                }
                let elem = ts_type(state, inner, depth + 1, true);
                return Some(ts_array_type(elem));
            }
            Some(ts_array_type("unknown".to_owned()))
        }
        BoundaryKind::Box => {
            if has_custom_allocator(tcx, args, 1) {
                return Some("unknown".to_owned());
            }
            let Some(inner) = args.types().next() else {
                return Some("unknown".to_owned());
            };
            if !inner.is_sized(tcx, crate::value::typing_env()) {
                return Some("unknown".to_owned());
            }
            Some(ts_type(state, inner, depth + 1, true))
        }
        BoundaryKind::Promise => Some("Promise<unknown>".to_owned()),
        BoundaryKind::TypedPromise => {
            let Some(inner_ty) = args.types().next() else {
                return Some("Promise<unknown>".to_owned());
            };
            if let Some((ok_ty, _)) = result_type_args(tcx, inner_ty) {
                let ok_ts = if ok_ty.is_unit() {
                    "void".to_owned()
                } else {
                    ts_type(state, ok_ty, depth + 1, true)
                };
                return Some(format!("Promise<{ok_ts}>"));
            }
            if inner_ty.is_unit() {
                return Some("Promise<void>".to_owned());
            }
            Some(format!(
                "Promise<{}>",
                ts_type(state, inner_ty, depth + 1, true)
            ))
        }
        BoundaryKind::JsFn | BoundaryKind::JsCallback => Some(ts_fn_type(state, args, depth)),
        BoundaryKind::StdHashMap
        | BoundaryKind::HostHashMap
        | BoundaryKind::BTreeMap
        | BoundaryKind::JsMapEntries
        | BoundaryKind::JsBTreeMapEntries => Some(ts_map_type(state, args, depth)),
        BoundaryKind::StdHashSet
        | BoundaryKind::HostHashSet
        | BoundaryKind::BTreeSet
        | BoundaryKind::JsSetEntries
        | BoundaryKind::JsBTreeSetEntries => Some(ts_set_type(state, args, depth)),
        BoundaryKind::Option => {
            let inner = args
                .types()
                .next()
                .map(|inner| ts_type(state, inner, depth + 1, true))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(if inner.contains(" => ") || inner.contains(" & ") {
                format!("({inner}) | undefined")
            } else {
                format!("{inner} | undefined")
            })
        }
        BoundaryKind::Result => {
            let mut type_args = args.types();
            let ok_ts = type_args
                .next()
                .map(|inner| ts_type(state, inner, depth + 1, true))
                .unwrap_or_else(|| "unknown".to_owned());
            let err_ts = type_args
                .next()
                .map(|inner| ts_type(state, inner, depth + 1, true))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(format!(
                "{{ {TAG}: \"Ok\"; _0: {ok_ts} }} | {{ {TAG}: \"Err\"; _0: {err_ts} }}"
            ))
        }
    }
}

/// The TypeScript for `ty`, registering any named types it needs in `state`.
fn ts_type<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> String {
    if let Some(existing) = state.resolved_names.get(&ty) {
        return existing.clone();
    }
    if depth > MAX_DEPTH {
        return "unknown".to_owned();
    }
    let tcx = state.tcx;
    match ty.kind() {
        ty::Bool => "boolean".to_owned(),
        // Across `#[js_export]` boundaries `char` marshals as a single-character JS string;
        // raw internal Rust-JS values carry the numeric Unicode scalar code point.
        ty::Char => {
            if is_js_export {
                "string".to_owned()
            } else {
                "number".to_owned()
            }
        }
        // Wider than 53 bits, so these are `BigInt`s and not numbers. Getting this wrong is the
        // one primitive mistake that survives testing: a small `u64` reads fine as a number.
        ty::Int(ty::IntTy::I64 | ty::IntTy::I128)
        | ty::Uint(ty::UintTy::U64 | ty::UintTy::U128) => "bigint".to_owned(),
        ty::Int(_) | ty::Uint(_) | ty::Float(_) => "number".to_owned(),
        ty::Str => "string".to_owned(),
        ty::Never => "never".to_owned(),
        ty::Ref(_, pointee, mutbl) => {
            if is_js_export && !mutbl.is_mut() {
                if let ty::Slice(elem) = pointee.kind() {
                    if matches!(elem.kind(), ty::Uint(ty::UintTy::U8)) {
                        return "Uint8Array".to_owned();
                    }
                    let elem_ts = ts_type(state, elem, depth + 1, true);
                    return ts_array_type(elem_ts);
                }
            }
            match crate::value::is_slot(tcx, ty)
                || (mutbl.is_mut() && matches!(pointee.kind(), ty::Str))
            {
                // A reference the model keeps in a slot record (or a mutable `str` byte slice) is
                // a pointer into a buffer, which has no useful TypeScript type: it is the model's
                // own bookkeeping.
                true => "unknown".to_owned(),
                false => ts_type(state, pointee, depth + 1, is_js_export),
            }
        }
        ty::Tuple(fields) if fields.is_empty() => "undefined".to_owned(),
        ty::Tuple(fields) => {
            let members: Vec<String> = fields
                .iter()
                .map(|field| ts_type(state, field, depth + 1, is_js_export))
                .collect();
            format!("[{}]", members.join(", "))
        }
        ty::Array(elem, len) => {
            let elem_ts = ts_type(state, elem, depth + 1, is_js_export);
            match len.try_to_target_usize(tcx) {
                Some(n) if n <= 16 => {
                    let members = vec![elem_ts; n as usize];
                    format!("[{}]", members.join(", "))
                }
                _ => ts_array_type(elem_ts),
            }
        }
        ty::RawPtr(..) => {
            if is_js_export {
                "never".to_owned()
            } else {
                "unknown".to_owned()
            }
        }
        ty::Adt(def, args) => {
            let boundary_kind = classify_boundary(tcx, def.did());
            if is_js_export {
                if let Some(ts) = boundary_adt_ts(state, boundary_kind, args, depth) {
                    return ts;
                }
            }
            if boundary_kind == BoundaryKind::Opaque {
                if let Some(ts) = render_opaque_ts(state, ty, def.did(), args, depth, is_js_export)
                {
                    return ts;
                }
            }
            if is_js_export
                && boundary_kind == BoundaryKind::None
                && crate::jir::classify::unsupported_export_boundary_reason(tcx, ty).is_some()
            {
                return "never".to_owned();
            }
            match def.is_enum() {
                true => ts_enum(state, ty, def, args, depth, is_js_export),
                false => ts_struct(state, ty, def, args, depth, is_js_export),
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// Whether an explicit `#[js_opaque]` / `#[js_interface]` `__MIRES_TS_TYPE` template represents a
/// structural object or intersection-object shape (for example `"{ items: T[] }"` or
/// `"BaseProps & { items: T[] }"`) that should be hoisted into a named exported type alias.
fn is_structural_interface_template(template: &str) -> bool {
    let trimmed = template.trim();
    if trimmed.starts_with('{') {
        if let Some((_, end)) = parse_positional_placeholder(trimmed, 0) {
            if end == trimmed.len() {
                return false;
            }
        }
        return true;
    }
    trimmed.contains(" & ")
}

/// Visits any `extends` base interfaces or nested field types recorded on a `#[js_interface]`
/// struct via its hidden `__mires_ts_deps` helper so their TypeScript aliases are emitted in
/// `.d.mts` even when not directly named in a `#[js_export]` signature.
fn register_interface_ts_deps<'tcx>(
    state: &mut DtsState<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) {
    let tcx = state.tcx;
    for &impl_id in tcx.inherent_impls(def_id) {
        for item in tcx.associated_items(impl_id).in_definition_order() {
            if matches!(item.kind, ty::AssocKind::Fn { .. })
                && item
                    .opt_name()
                    .is_some_and(|name| name.as_str() == "__mires_ts_deps")
            {
                let sig = tcx.fn_sig(item.def_id).instantiate(tcx, args).skip_binder();
                if let Some(&param_ty) = sig.inputs().first() {
                    let norm = tcx.normalize_erasing_regions(
                        crate::value::typing_env(),
                        ty::Unnormalized::new_wip(param_ty),
                    );
                    if let ty::Tuple(elems) = norm.kind() {
                        for elem in elems.iter() {
                            let _ = ts_type(state, elem, depth + 1, true);
                        }
                    }
                }
                return;
            }
        }
    }
}

/// Builds `(decl_key, body, call_ref)` for a generic structural `#[js_interface]` alias such as
/// `ListProps<T>` instantiated at `rendered_args` (e.g. `["Item"]`).
fn generic_interface_decl(
    base: &str,
    template: &str,
    param_names: &[String],
    rendered_args: &[String],
) -> (String, String, String) {
    let body = substitute_opaque_ts_with(template, param_names, |idx| param_names[idx].clone());
    let decl_key = format!("{base}<{}>", param_names.join(", "));
    let call_ref = format!("{base}<{}>", rendered_args.join(", "));
    (decl_key, body, call_ref)
}

/// Renders a `#[js_opaque]` ADT's TypeScript representation, hoisting structural `#[js_interface]`
/// shapes (including generic interfaces) into named exported aliases, substituting concrete
/// generic type arguments into inline `ts = "..."` templates, and disambiguating generic branded
/// handles.
fn render_opaque_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> Option<String> {
    let opaque = opaque_handle(state.tcx, def_id)?;
    if let Some(ts_import) = crate::naming::eval_str_const(
        state.tcx,
        def_id,
        mires_marker_abi::export::OPAQUE_TS_IMPORT_CONST_NAME,
    ) {
        if !ts_import.is_empty() {
            state.type_imports.insert(ts_import);
        }
    }
    let type_args: Vec<Ty<'tcx>> = args.types().collect();
    match opaque {
        OpaqueTs::Explicit(template) => {
            if type_args.is_empty() {
                // Structural object types (such as those synthesized by `#[js_interface]` or
                // `#[js_interface(extends = ...)]`) are emitted as named exported TypeScript
                // aliases on `#[js_export]` boundaries so TS consumers can
                // `import type { CounterProps }` cleanly instead of repeating inline object shapes
                // at every call site.
                if is_js_export && is_structural_interface_template(&template) {
                    let (name, already_registered) = state.resolve_nominal_name(ty, true);
                    if !already_registered {
                        state.types.insert(
                            name.clone(),
                            DtsTypeDecl {
                                exported: true,
                                body: template,
                            },
                        );
                        register_interface_ts_deps(state, def_id, args, depth);
                    }
                    return Some(name);
                }
                if is_js_export {
                    register_interface_ts_deps(state, def_id, args, depth);
                }
                return Some(template);
            }
            let param_names = opaque_type_param_names(state.tcx, def_id, args);
            if is_js_export
                && is_structural_interface_template(&template)
                && param_names.len() == type_args.len()
                && param_names.iter().all(|name| !name.is_empty())
            {
                if let Some(existing) = state.resolved_names.get(&ty).cloned() {
                    return Some(existing);
                }
                let raw_base = pascal_ident(state.tcx.item_name(def_id).as_str());
                let base = if raw_base.is_empty()
                    || raw_base.chars().next().is_some_and(|c| c.is_ascii_digit())
                {
                    format!("T{raw_base}")
                } else {
                    raw_base
                };
                // Visit every concrete type argument so referenced types (such as `Item` in
                // `ListProps<Item>`) are registered in `state.types`.
                let rendered_args: Vec<String> = type_args
                    .iter()
                    .map(|arg_ty| ts_type(state, *arg_ty, depth + 1, true))
                    .collect();
                let (decl_key, body, call_ref) =
                    generic_interface_decl(&base, &template, &param_names, &rendered_args);
                state.types.entry(decl_key).or_insert_with(|| DtsTypeDecl {
                    exported: true,
                    body,
                });
                state.resolved_names.insert(ty, call_ref.clone());
                register_interface_ts_deps(state, def_id, args, depth);
                return Some(call_ref);
            }
            if is_js_export {
                register_interface_ts_deps(state, def_id, args, depth);
            }
            let mut rendered: Vec<Option<String>> = vec![None; type_args.len()];
            let result = substitute_opaque_ts_with(&template, &param_names, |idx| {
                if let Some(existing) = &rendered[idx] {
                    return existing.clone();
                }
                let ts = ts_type(state, type_args[idx], depth + 1, is_js_export);
                rendered[idx] = Some(ts.clone());
                ts
            });
            Some(result)
        }
        OpaqueTs::Branded(preferred) => {
            let name = if type_args.is_empty() {
                let existing_same_def = state.name_owners.get(&preferred).is_some_and(
                    |owner| matches!(owner.kind(), ty::Adt(d, _) if d.did() == def_id),
                );
                let chosen = if existing_same_def {
                    preferred
                } else {
                    state.claim_name(ty, preferred)
                };
                state.resolved_names.insert(ty, chosen.clone());
                chosen
            } else {
                let (chosen, already_registered) = state.resolve_nominal_name(ty, is_js_export);
                if already_registered {
                    return Some(chosen);
                }
                chosen
            };
            state.types.insert(
                name.clone(),
                DtsTypeDecl {
                    exported: is_js_export,
                    body: format!("{{ readonly __{name}: unique symbol }}"),
                },
            );
            Some(name)
        }
    }
}

/// Collects the Rust generic type parameter names on `def_id`, aligned 1-to-1 with `args.types()`.
fn opaque_type_param_names<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
) -> Vec<String> {
    let generics = tcx.generics_of(def_id);
    let mut names = Vec::new();
    for (idx, arg) in args.iter().enumerate() {
        if matches!(arg.kind(), ty::GenericArgKind::Type(_)) {
            let name = if idx < generics.count() {
                let param = generics.param_at(idx, tcx);
                if matches!(param.kind, ty::GenericParamDefKind::Type { .. }) {
                    param.name.as_str().to_owned()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            names.push(name);
        }
    }
    names
}

/// Substitutes positional placeholders (`{0}`, `{1}`, …) and standalone Rust type-parameter
/// identifiers inside an explicit `#[js_opaque(ts = "...")]` template in a single lexical pass.
///
/// Identifiers inside string/template literals (`"..."`, `'...'`, `` `...` ``), member/namespace
/// segments preceded by `.` (such as `JSX.Element`), and property/parameter keys followed by `:`
/// or `?:` (outside conditional-type `? T :` branches) are left untouched.
fn substitute_opaque_ts_with<S: AsRef<str>>(
    template: &str,
    param_names: &[S],
    mut render: impl FnMut(usize) -> String,
) -> String {
    let bytes = template.as_bytes();
    let len = template.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        let ch = template[i..].chars().next().expect("i < template.len()");
        // String / template literals: copy verbatim (respecting backslash escapes).
        if matches!(ch, '"' | '\'' | '`') {
            let quote = ch as u8;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < len {
                        let escaped = template[i..].chars().next().expect("i < len");
                        i += escaped.len_utf8();
                    }
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                let next = template[i..].chars().next().expect("i < len");
                i += next.len_utf8();
            }
            out.push_str(&template[start..i]);
            continue;
        }

        // Positional placeholder `{0}`, `{1}`, ...
        if ch == '{' {
            if let Some((idx, end)) = parse_positional_placeholder(template, i) {
                if idx < param_names.len() {
                    out.push_str(&render(idx));
                    i = end;
                    continue;
                }
            }
            out.push('{');
            i += 1;
            continue;
        }

        // Numeric literal token (e.g. `1n`, `0xff`, `1e5`): copy verbatim so suffixes like `n` or
        // `x` are never misread as standalone generic parameter identifiers.
        if ch.is_ascii_digit() {
            let start = i;
            while i < len {
                let c = bytes[i];
                if c.is_ascii_alphanumeric() || c == b'_' {
                    i += 1;
                } else {
                    break;
                }
            }
            out.push_str(&template[start..i]);
            continue;
        }

        // TypeScript identifier token.
        if is_ts_ident_start(ch) {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let next = template[i..].chars().next().expect("i < len");
                if is_ts_ident_continue(next) {
                    i += next.len_utf8();
                } else {
                    break;
                }
            }
            let ident = &template[start..i];
            if !is_protected_ts_ident(template, start, i) {
                if let Some(param_idx) = param_names
                    .iter()
                    .position(|name| !name.as_ref().is_empty() && name.as_ref() == ident)
                {
                    out.push_str(&render(param_idx));
                    continue;
                }
            }
            out.push_str(ident);
            continue;
        }

        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Parses a `{<digits>}` positional placeholder starting at `open_brace`, returning `(index, end)`.
fn parse_positional_placeholder(template: &str, open_brace: usize) -> Option<(usize, usize)> {
    let bytes = template.as_bytes();
    let mut j = open_brace + 1;
    let digits_start = j;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j == digits_start || j >= bytes.len() || bytes[j] != b'}' {
        return None;
    }
    let idx = template[digits_start..j].parse::<usize>().ok()?;
    Some((idx, j + 1))
}

/// Whether the identifier token at `start..end` is in a non-type-reference position (member segment
/// after `.`, or property/parameter/label key before `:` or `?:`) and must not be substituted.
fn is_protected_ts_ident(template: &str, start: usize, end: usize) -> bool {
    let before = template[..start].trim_end();
    // Member / namespace access like `JSX.Element` or `Ns.T` (but NOT rest/spread `...T`).
    if before.ends_with('.') && !before.ends_with("..") {
        return true;
    }
    let after = template[end..].trim_start();
    // Optional property / parameter / tuple-label key like `{ T?: string }` or `(T?: number) => void`.
    if after
        .strip_prefix('?')
        .is_some_and(|rest| rest.trim_start().starts_with(':'))
    {
        return true;
    }
    // Property / parameter / tuple-label key like `{ T: string }` or `(T: number) => void`,
    // while still substituting conditional-type true branches like `Cond ? T : U`.
    if after.starts_with(':') && !before.ends_with('?') {
        return true;
    }
    false
}

fn is_ts_ident_start(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphabetic()
}

fn is_ts_ident_continue(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphanumeric()
}

/// Evaluates `#[js_opaque]`'s hidden `__MIRES_TS_TYPE: &'static str` associated constant on
/// `def_id`, if present.
///
/// Checked before [`ts_struct`] so a `#[js_opaque]` `#[repr(transparent)]` wrapper around
/// `HostHandle` never peels down to `number`.
fn opaque_handle(tcx: TyCtxt<'_>, def_id: DefId) -> Option<OpaqueTs> {
    let text =
        crate::naming::eval_str_const(tcx, def_id, mires_marker_abi::export::OPAQUE_TS_CONST_NAME)?;
    if text.is_empty() {
        let raw = pascal_ident(tcx.item_name(def_id).as_str());
        let name = if raw.is_empty() || raw.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            format!("T{raw}")
        } else {
            raw
        };
        Some(OpaqueTs::Branded(name))
    } else {
        Some(OpaqueTs::Explicit(text))
    }
}

/// Rendering mode for struct/enum fields, variant names, and discriminant tags in `.d.ts`.
#[derive(Clone, Copy)]
enum DtsRenderMode<'a> {
    /// Raw internal Rust-to-JS value model (never applies `#[js_export]` wire schemas).
    Raw,
    /// Marshaled `#[js_export]` boundary surface with its optional unified export schema.
    JsExport {
        schema: Option<&'a ExportSchemaWire>,
    },
}

/// Context shared when rendering the fields of a struct or enum variant into TypeScript object
/// members.
struct VariantFieldsCtx<'a, 'tcx> {
    def_id: DefId,
    is_enum: bool,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    mode: DtsRenderMode<'a>,
}

/// Renders all visible fields of `variant` for `.d.ts`, honoring unified `ExportSchemaWire`
/// directives (`skip`, `default`, `skip_if_none`, wire renames, and JSON-quoted keys) and
/// forwarding `///` field doc comments on `#[js_export]` boundaries.
fn render_variant_fields<'tcx>(
    state: &mut DtsState<'tcx>,
    ctx: &VariantFieldsCtx<'_, 'tcx>,
    variant: &ty::VariantDef,
) -> Vec<(Vec<String>, String)> {
    let tcx = state.tcx;
    let variant_opt = ctx.is_enum.then(|| variant.name.as_str());
    let default_is_optional = state.in_input;
    let mut members = Vec::with_capacity(variant.fields.len());
    for (field_idx, field) in variant.fields.iter_enumerated() {
        let rust_field = field.name.as_str();
        match ctx.mode {
            DtsRenderMode::JsExport { schema } => {
                let flags = schema.map_or(ExportFieldFlags::NONE, |schema| {
                    schema.field_flags(variant_opt, rust_field)
                });
                if flags.is_skip() {
                    continue;
                }
                let rust_field_ty = tcx
                    .normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
                let default_key = crate::naming::Namer::field_name(variant, field_idx);
                let (is_option, ty_ts) = if let Some(inner) = option_inner_ty(tcx, rust_field_ty) {
                    (true, ts_type(state, inner, ctx.depth + 1, true))
                } else {
                    (false, ts_type(state, rust_field_ty, ctx.depth + 1, true))
                };
                if let Some(member) = schema_field_member_with_position(
                    schema,
                    variant_opt,
                    rust_field,
                    &default_key,
                    is_option,
                    &ty_ts,
                    default_is_optional,
                ) {
                    let docs = extract_def_docs(tcx, field.did);
                    members.push((docs, member));
                }
            }
            DtsRenderMode::Raw => {
                let rust_field_ty = tcx
                    .normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
                let field_name = crate::naming::raw_internal_field_rename(
                    tcx,
                    ctx.def_id,
                    ctx.is_enum,
                    variant,
                    field_idx,
                )
                .map(|renamed| format_ts_prop_key(&renamed))
                .unwrap_or_else(|| rust_field.to_owned());
                let field_ty = ts_type(state, rust_field_ty, ctx.depth + 1, false);
                members.push((Vec::new(), format!("{field_name}: {field_ty}")));
            }
        }
    }
    members
}

/// Formats one exported struct/variant field member according to `schema` (`skip`, `default`,
/// `skip_if_none`, wire renames, and quoted non-identifier property keys).
#[cfg(test)]
fn schema_field_member(
    schema: Option<&ExportSchemaWire>,
    variant: Option<&str>,
    rust_field: &str,
    default_key: &str,
    is_option: bool,
    ty_ts: &str,
) -> Option<String> {
    schema_field_member_with_position(
        schema,
        variant,
        rust_field,
        default_key,
        is_option,
        ty_ts,
        true,
    )
}

fn schema_field_member_with_position(
    schema: Option<&ExportSchemaWire>,
    variant: Option<&str>,
    rust_field: &str,
    default_key: &str,
    is_option: bool,
    ty_ts: &str,
    default_is_optional: bool,
) -> Option<String> {
    let flags = schema.map_or(ExportFieldFlags::NONE, |s| {
        s.field_flags(variant, rust_field)
    });
    if flags.is_skip() {
        return None;
    }
    let key = schema
        .and_then(|s| s.field_js_name(variant, rust_field))
        .unwrap_or(default_key);
    let formatted_key = format_ts_prop_key(key);
    if is_option || (default_is_optional && flags.is_default()) {
        Some(format!("{formatted_key}?: {ty_ts}"))
    } else {
        Some(format!("{formatted_key}: {ty_ts}"))
    }
}

/// A struct, as an object type keyed by field name.
fn ts_struct<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> String {
    let tcx = state.tcx;
    let variant = def.non_enum_variant();
    // A `repr(transparent)` struct IS its single non-ZST field in the value model.
    if def.repr().transparent() {
        if let Some(field_ty) = crate::value::transparent_field(tcx, ty) {
            return ts_type(state, field_ty, depth + 1, is_js_export);
        }
    }
    let (name, already_registered) = state.resolve_nominal_name(ty, is_js_export);
    if already_registered {
        return name;
    }
    // Registered before the fields are walked, so a struct that mentions itself terminates.
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body: "unknown".to_owned(),
        },
    );
    let schema = is_js_export
        .then(|| crate::naming::export_schema(tcx, def.did()))
        .flatten();
    let is_tuple_struct = is_js_export
        && !variant.fields.is_empty()
        && variant
            .fields
            .iter()
            .enumerate()
            .all(|(i, f)| f.name.as_str() == i.to_string());
    let body = if is_tuple_struct {
        let mut elem_types = Vec::with_capacity(variant.fields.len());
        for field in &variant.fields {
            let rust_field = field.name.as_str();
            let flags = schema
                .as_ref()
                .map_or(ExportFieldFlags::NONE, |s| s.field_flags(None, rust_field));
            if flags.is_skip() {
                continue;
            }
            let rust_field_ty =
                tcx.normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, args));
            elem_types.push(ts_type(state, rust_field_ty, depth + 1, true));
        }
        if variant.fields.len() == 1 {
            elem_types
                .into_iter()
                .next()
                .unwrap_or_else(|| "undefined".to_owned())
        } else {
            format!("[{}]", elem_types.join(", "))
        }
    } else {
        let mode = if is_js_export {
            DtsRenderMode::JsExport {
                schema: schema.as_ref(),
            }
        } else {
            DtsRenderMode::Raw
        };
        let ctx = VariantFieldsCtx {
            def_id: def.did(),
            is_enum: false,
            args,
            depth,
            mode,
        };
        let members = render_variant_fields(state, &ctx, variant);
        object_with_docs(&members)
    };
    let body = if is_js_export {
        let struct_docs = extract_def_docs(tcx, def.did());
        match format_jsdoc_block(&struct_docs, "") {
            Some(jsdoc) => format!("{jsdoc}\n{body}"),
            None => body,
        }
    } else {
        body
    };
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body,
        },
    );
    name
}

/// Quotes an arbitrary string as a valid JSON / TypeScript string literal.
fn quote_ts_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Formats a TypeScript object property name, quoting keys that are not plain JS identifiers
/// (for example `kebab-case` names such as `"first-name"`).
fn format_ts_prop_key(name: &str) -> String {
    let mut bytes = name.bytes();
    let is_plain_ident = bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || matches!(b, b'_' | b'$'))
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$'));
    if is_plain_ident {
        name.to_owned()
    } else {
        quote_ts_string(name)
    }
}

/// An object type, written `{}` when empty, single-line `{ a: T; b: U }` when undocumented, or
/// multi-line with JSDoc comments when any field carries `///` documentation.
fn object_with_docs(members: &[(Vec<String>, String)]) -> String {
    if members.is_empty() {
        return "{}".to_owned();
    }
    let has_docs = members.iter().any(|(docs, _)| !docs.is_empty());
    if !has_docs {
        let joined: Vec<&str> = members.iter().map(|(_, m)| m.as_str()).collect();
        return format!("{{ {} }}", joined.join("; "));
    }
    let mut out = String::from("{\n");
    for (docs, member) in members {
        if let Some(jsdoc) = format_jsdoc_block(docs, "  ") {
            out.push_str(&jsdoc);
            out.push('\n');
        }
        let _ = writeln!(out, "  {member};");
    }
    out.push('}');
    out
}

/// Resolves the TypeScript discriminant literal name for an enum variant, honoring
/// `ExportSchemaWire::variant_js_name` on `#[js_export]` boundaries.
fn resolve_enum_variant_name<'a>(mode: DtsRenderMode<'a>, rust_variant: &'a str) -> &'a str {
    match mode {
        DtsRenderMode::JsExport { schema: Some(s) } => {
            s.variant_js_name(rust_variant).unwrap_or(rust_variant)
        }
        DtsRenderMode::JsExport { schema: None } | DtsRenderMode::Raw => rust_variant,
    }
}

/// An enum, as whatever its runtime representation is.
fn ts_enum<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> String {
    let tcx = state.tcx;
    let Some(repr) = jir_enum_repr(tcx, ty) else {
        return "unknown".to_owned();
    };
    if def.variants().is_empty() {
        return "never".to_owned();
    }
    let fieldless = match repr {
        // A `repr(int)` fieldless enum IS its integer discriminant. On `#[js_export]` boundaries,
        // emit a named numeric literal union (`0 | 1 | 2` or `0n | 1n` for 64-bit) so TypeScript
        // callers get exact discriminant narrowing.
        WireEnumRepr::Number { width, signed } => {
            if !is_js_export {
                return if width.bits() >= 64 {
                    "bigint".to_owned()
                } else {
                    "number".to_owned()
                };
            }
            let (name, already_registered) = state.resolve_nominal_name(ty, true);
            if already_registered {
                return name;
            }
            let arms: Vec<(Vec<String>, String)> = def
                .variants()
                .iter_enumerated()
                .map(|(v_idx, variant)| {
                    let lit = match ty.discriminant_for_variant(tcx, v_idx) {
                        Some(discr) => format_int_discriminant(discr.val, width, signed),
                        None => v_idx.as_usize().to_string(),
                    };
                    let docs = extract_def_docs(tcx, variant.def_id);
                    (docs, lit)
                })
                .collect();
            let raw_body = format_union_arms(&arms);
            let enum_docs = extract_def_docs(tcx, def.did());
            let body = match format_jsdoc_block(&enum_docs, "") {
                Some(jsdoc) => format!("{jsdoc}\n{raw_body}"),
                None => raw_body,
            };
            state.types.insert(
                name.clone(),
                DtsTypeDecl {
                    exported: true,
                    body,
                },
            );
            return name;
        }
        // A coroutine's states have no names to spell, so its tag is an index.
        WireEnumRepr::State => return format!("{{ {TAG}: number }}"),
        WireEnumRepr::Tag { fieldless } => fieldless,
    };

    let (name, already_registered) = state.resolve_nominal_name(ty, is_js_export);
    if already_registered {
        return name;
    }
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body: "unknown".to_owned(),
        },
    );

    let schema = is_js_export
        .then(|| crate::naming::export_schema(tcx, def.did()))
        .flatten();
    let mode = if is_js_export {
        DtsRenderMode::JsExport {
            schema: schema.as_ref(),
        }
    } else {
        DtsRenderMode::Raw
    };
    let ctx = VariantFieldsCtx {
        def_id: def.did(),
        is_enum: true,
        args,
        depth,
        mode,
    };
    let arms: Vec<(Vec<String>, String)> = def
        .variants()
        .iter()
        .map(|variant| {
            let variant_js = resolve_enum_variant_name(mode, variant.name.as_str());
            let v_docs = if is_js_export {
                extract_def_docs(tcx, variant.def_id)
            } else {
                Vec::new()
            };
            // A wholly fieldless enum is the bare string; a mixed one keeps the object form even
            // for its empty variants, because such a value has to have an identity to write
            // through.
            if fieldless {
                return (v_docs, quote_ts_string(variant_js));
            }
            let mut members = vec![(Vec::new(), format_enum_tag_member(mode, variant_js))];
            members.extend(render_variant_fields(state, &ctx, variant));
            (v_docs, object_with_docs(&members))
        })
        .collect();
    let raw_body = format_union_arms(&arms);
    let body = if is_js_export {
        let enum_docs = extract_def_docs(tcx, def.did());
        match format_jsdoc_block(&enum_docs, "") {
            Some(jsdoc) => format!("{jsdoc}\n{raw_body}"),
            None => raw_body,
        }
    } else {
        raw_body
    };
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body,
        },
    );
    name
}

/// Formats union arms single-line (`"A" | "B"`) when no arm carries JSDoc or multi-line blocks,
/// and multi-line with JSDoc comments above each documented variant arm otherwise.
fn format_union_arms(arms: &[(Vec<String>, String)]) -> String {
    let has_docs_or_multiline = arms
        .iter()
        .any(|(docs, arm)| !docs.is_empty() || arm.contains('\n'));
    if !has_docs_or_multiline {
        let joined: Vec<&str> = arms.iter().map(|(_, arm)| arm.as_str()).collect();
        return joined.join(" | ");
    }
    let mut out = String::new();
    for (docs, arm) in arms {
        out.push('\n');
        if let Some(jsdoc) = format_jsdoc_block(docs, "  ") {
            out.push_str(&jsdoc);
            out.push('\n');
        }
        let indented = arm.replace('\n', "\n  ");
        let _ = write!(out, "  | {indented}");
    }
    out
}

/// Formats the discriminant property member of a tagged enum variant for `.d.mts`.
///
/// On `#[js_export]` boundaries, a custom `#[js_export(tag = "..")]` / `#[js(tag = "..")]` key
/// overrides `"TAG"`; raw exports always keep `"TAG"`.
fn format_enum_tag_member(mode: DtsRenderMode<'_>, variant_name: &str) -> String {
    let tag_prop = match mode {
        DtsRenderMode::JsExport { schema: Some(s) } => s
            .tag()
            .filter(|tag| !tag.is_empty() && *tag != TAG)
            .unwrap_or(TAG),
        DtsRenderMode::JsExport { schema: None } | DtsRenderMode::Raw => TAG,
    };
    format!(
        "{}: {}",
        format_ts_prop_key(tag_prop),
        quote_ts_string(variant_name)
    )
}

/// Converts an arbitrary Rust identifier or path string into a PascalCase TypeScript fragment.
fn pascal_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut fresh = true;
    for character in raw.chars() {
        match character.is_ascii_alphanumeric() {
            true => {
                out.push(match fresh {
                    true => character.to_ascii_uppercase(),
                    false => character,
                });
                fresh = false;
            }
            false => fresh = true,
        }
    }
    out
}

/// Clean short TypeScript name for a `#[js_export]` type: the item's own ident plus PascalCase
/// generic type arguments (e.g. `shared::TaskItem` -> `TaskItem`, `Page<User>` -> `PageUser`).
fn ts_short_name<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> String {
    let out = ts_short_fragment(tcx, ty, 0);
    match out.chars().next().is_some_and(|c| c.is_ascii_digit()) || out.is_empty() {
        true => format!("T{out}"),
        false => out,
    }
}

fn ts_short_fragment<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: u32) -> String {
    if depth > MAX_DEPTH {
        return "Unknown".to_owned();
    }
    match ty.kind() {
        ty::Adt(def, args) => {
            let custom_name = crate::naming::export_schema(tcx, def.did())
                .and_then(|s| s.js_name().map(str::to_owned));
            let mut out =
                custom_name.unwrap_or_else(|| pascal_ident(tcx.item_name(def.did()).as_str()));
            for arg in args.types() {
                out.push_str(&ts_short_fragment(tcx, arg, depth + 1));
            }
            out
        }
        ty::Ref(_, pointee, _) => ts_short_fragment(tcx, pointee, depth + 1),
        ty::Slice(elem) => format!("Slice{}", ts_short_fragment(tcx, elem, depth + 1)),
        ty::Array(elem, _) => format!("Array{}", ts_short_fragment(tcx, elem, depth + 1)),
        ty::Tuple(fields) if fields.is_empty() => "Unit".to_owned(),
        ty::Tuple(fields) => {
            let mut out = String::from("Tuple");
            for field in fields.iter() {
                out.push_str(&ts_short_fragment(tcx, field, depth + 1));
            }
            out
        }
        _ => pascal_ident(&rustc_middle::ty::print::with_no_trimmed_paths!(format!(
            "{ty}"
        ))),
    }
}

/// The TypeScript name for a named type: its full Rust path, with everything TypeScript will not
/// take replaced. Used for raw exports and as the collision fallback for short names.
fn ts_name<'tcx>(_tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> String {
    let printed = rustc_middle::ty::print::with_no_trimmed_paths!(format!("{ty}"));
    let out = pascal_ident(&printed);
    match out.chars().next().is_some_and(|c| c.is_ascii_digit()) || out.is_empty() {
        true => format!("T{out}"),
        false => out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn substitute_opaque_ts(template: &str, params: &[(&str, &str)]) -> String {
        let names: Vec<&str> = params.iter().map(|(name, _)| *name).collect();
        substitute_opaque_ts_with(template, &names, |idx| params[idx].1.to_owned())
    }

    #[test]
    fn substitutes_named_and_positional_opaque_type_params() {
        assert_eq!(
            substitute_opaque_ts("Signal<T>", &[("T", "number")]),
            "Signal<number>"
        );
        assert_eq!(
            substitute_opaque_ts("Record<K, V>", &[("K", "string"), ("V", "User")]),
            "Record<string, User>"
        );
        assert_eq!(
            substitute_opaque_ts("Accessor<{0}>", &[("T", "number")]),
            "Accessor<number>"
        );
        assert_eq!(
            substitute_opaque_ts("Map<{0}, {1}>", &[("K", "string"), ("V", "boolean")]),
            "Map<string, boolean>"
        );
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, V>", &[("K", "string"), ("V", "number")]),
            "Pair<string, number>"
        );
        assert_eq!(
            substitute_opaque_ts("[() => T, (next: T) => void]", &[("T", "User")]),
            "[() => User, (next: User) => void]"
        );
    }

    #[test]
    fn preserves_longer_identifiers_member_paths_and_string_literals() {
        // Substring `T` inside `HTMLElement` or identifier-adjacent tokens must remain untouched.
        assert_eq!(
            substitute_opaque_ts("HTMLElement", &[("T", "number")]),
            "HTMLElement"
        );
        assert_eq!(
            substitute_opaque_ts("$T | T$ | _T | T_ | T1 | T", &[("T", "number")]),
            "$T | T$ | _T | T_ | T1 | number"
        );
        // Member / namespace segment after `.` must remain untouched.
        assert_eq!(
            substitute_opaque_ts("JSX.Element", &[("Element", "number")]),
            "JSX.Element"
        );
        assert_eq!(
            substitute_opaque_ts("Ns.T | T", &[("T", "string")]),
            "Ns.T | string"
        );
        // String / template literals must remain untouched, including escaped quotes.
        assert_eq!(substitute_opaque_ts("\"T\"", &[("T", "number")]), "\"T\"");
        assert_eq!(
            substitute_opaque_ts(
                "Record<\"T\", T> | 'T' | `T` | \"a\\\"T\" | \"{0}\"",
                &[("T", "number")]
            ),
            "Record<\"T\", number> | 'T' | `T` | \"a\\\"T\" | \"{0}\""
        );
        // Numeric literal suffixes must not match parameter names.
        assert_eq!(
            substitute_opaque_ts("1n | 0xff | n", &[("n", "string"), ("x", "boolean")]),
            "1n | 0xff | string"
        );
    }

    #[test]
    fn preserves_property_keys_while_substituting_types_and_conditionals() {
        assert_eq!(
            substitute_opaque_ts(
                "{ T: T; K?: V; readonly V: K }",
                &[("T", "number"), ("K", "string"), ("V", "boolean")]
            ),
            "{ T: number; K?: boolean; readonly V: string }"
        );
        assert_eq!(
            substitute_opaque_ts("(T: T, K?: K) => T", &[("T", "number"), ("K", "string")]),
            "(T: number, K?: string) => number"
        );
        assert_eq!(
            substitute_opaque_ts(
                "T extends string ? T : U",
                &[("T", "string"), ("U", "number")]
            ),
            "string extends string ? string : number"
        );
        assert_eq!(
            substitute_opaque_ts("[...T]", &[("T", "string[]")]),
            "[...string[]]"
        );
    }

    #[test]
    fn single_pass_prevents_double_substitution_and_keeps_out_of_bounds_placeholders() {
        // Substituting `T` -> `U` must not subsequently replace that `U` with `number`.
        assert_eq!(
            substitute_opaque_ts("Foo<T, U>", &[("T", "U"), ("U", "number")]),
            "Foo<U, number>"
        );
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, U>", &[("T", "U"), ("U", "number")]),
            "Pair<U, number>"
        );
        // Out-of-bounds positional placeholders stay verbatim; object `{0: T}` is not a placeholder.
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, {2}>", &[("T", "string"), ("U", "number")]),
            "Pair<string, {2}>"
        );
        assert_eq!(
            substitute_opaque_ts("{0: T}", &[("T", "number")]),
            "{0: number}"
        );
    }

    #[test]
    fn lazy_renderer_only_evaluates_referenced_params() {
        let mut calls = Vec::new();
        let out = substitute_opaque_ts_with("HTMLElement", &["T"], |idx| {
            calls.push(idx);
            "number".to_owned()
        });
        assert_eq!(out, "HTMLElement");
        assert!(calls.is_empty());
    }

    #[test]
    fn custom_enum_tag_applies_only_to_js_exports() {
        let with_tag =
            |tag: &str| ExportSchemaWire::for_enum(Some(tag.to_owned()), Vec::new(), Vec::new());
        let kind_schema = with_tag("kind");
        let type_schema = with_tag("type");
        let empty_schema = with_tag("");
        let default_schema = with_tag("TAG");

        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport {
                    schema: Some(&kind_schema),
                },
                "Submitted",
            ),
            "kind: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport {
                    schema: Some(&type_schema),
                },
                "Cancelled",
            ),
            "type: \"Cancelled\""
        );
        // Default / absent / empty / "TAG" fall back to `"TAG"`.
        assert_eq!(
            format_enum_tag_member(DtsRenderMode::JsExport { schema: None }, "Submitted"),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport {
                    schema: Some(&empty_schema),
                },
                "Submitted",
            ),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport {
                    schema: Some(&default_schema),
                },
                "Submitted",
            ),
            "TAG: \"Submitted\""
        );
        // Raw exports always keep `"TAG"`, and cannot carry a schema at all.
        assert_eq!(
            format_enum_tag_member(DtsRenderMode::Raw, "Submitted"),
            "TAG: \"Submitted\""
        );
    }

    #[test]
    fn ts_prop_key_quotes_kebab_case_and_keeps_plain_identifiers_bare() {
        assert_eq!(format_ts_prop_key("count"), "count");
        assert_eq!(format_ts_prop_key("$val_0"), "$val_0");
        assert_eq!(format_ts_prop_key("first-name"), "\"first-name\"");
        assert_eq!(format_ts_prop_key("x-api-key"), "\"x-api-key\"");
        assert_eq!(format_ts_prop_key("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
    }

    #[test]
    fn wave4_host_box_disposable_callback_and_array_parenthesization() {
        let mut types = BTreeMap::new();
        register_host_box_type(&mut types);
        register_host_box_type(&mut types);
        assert_eq!(types.len(), 1);
        assert_eq!(
            types.get("HostBox<T>"),
            Some(&DtsTypeDecl {
                exported: true,
                body: "{ readonly __miresHostBox: T }".to_owned(),
            })
        );

        let cb = format_disposable_callback_ts("(arg0: number, arg1: string) => boolean");
        assert_eq!(
            cb,
            "((arg0: number, arg1: string) => boolean) & { dispose(): void }"
        );
        assert_eq!(
            ts_array_type(cb),
            "(((arg0: number, arg1: string) => boolean) & { dispose(): void })[]"
        );
        assert_eq!(
            ts_array_type("Base & { x: number }".to_owned()),
            "(Base & { x: number })[]"
        );
    }

    #[test]
    fn export_schema_controls_skip_default_variant_renames_and_quoted_keys() {
        use mires_marker_abi::export::{ExportFieldWire, ExportVariantWire};

        let struct_schema = ExportSchemaWire::for_struct(vec![
            ExportFieldWire {
                rust_field: "internal".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Skip,
            },
            ExportFieldWire {
                rust_field: "view_width".to_owned(),
                js_name: Some("view-width".to_owned()),
                flags: ExportFieldFlags::NONE,
            },
            ExportFieldWire {
                rust_field: "kebab_key".to_owned(),
                js_name: Some("kebab-key".to_owned()),
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            },
            ExportFieldWire {
                rust_field: "label".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Include {
                    default: false,
                    skip_if_none: true,
                },
            },
        ]);
        let enum_schema = ExportSchemaWire::for_enum(
            Some("event-type".to_owned()),
            vec![ExportVariantWire {
                rust_variant: "ResizeView".to_owned(),
                js_name: "resize-view".to_owned(),
            }],
            Vec::new(),
        );

        // Skipped field is omitted.
        assert_eq!(
            schema_field_member(
                Some(&struct_schema),
                None,
                "internal",
                "internal",
                false,
                "number"
            ),
            None
        );
        // Non-ident key is JSON-quoted.
        assert_eq!(
            schema_field_member(
                Some(&struct_schema),
                None,
                "view_width",
                "view_width",
                false,
                "number"
            ),
            Some("\"view-width\": number".to_owned())
        );
        // `default` marks non-Option field optional with quoted key.
        assert_eq!(
            schema_field_member(
                Some(&struct_schema),
                None,
                "kebab_key",
                "kebab_key",
                false,
                "string"
            ),
            Some("\"kebab-key\"?: string".to_owned())
        );
        // `Option<T>` (including with `skip_if_none`) renders optional.
        assert_eq!(
            schema_field_member(Some(&struct_schema), None, "label", "label", true, "string"),
            Some("label?: string".to_owned())
        );
        // Enum variant rename and custom non-identifier tag key.
        let export_mode = DtsRenderMode::JsExport {
            schema: Some(&enum_schema),
        };
        let variant_js = resolve_enum_variant_name(export_mode, "ResizeView");
        assert_eq!(variant_js, "resize-view");
        assert_eq!(
            resolve_enum_variant_name(DtsRenderMode::Raw, "ResizeView"),
            "ResizeView"
        );
        assert_eq!(
            format_enum_tag_member(export_mode, variant_js),
            "\"event-type\": \"resize-view\""
        );
    }

    #[test]
    fn generic_js_interface_hoists_structural_and_extended_aliases() {
        assert!(is_structural_interface_template(
            "{ items: T[]; onSelect: (arg0: T) => void }"
        ));
        assert!(is_structural_interface_template(
            "BaseProps & { items: T[] }"
        ));
        assert!(!is_structural_interface_template("Signal<T>"));
        assert!(!is_structural_interface_template("{0}"));
        assert!(!is_structural_interface_template("HTMLElement"));

        let (key, body, call_ref) = generic_interface_decl(
            "ListProps",
            "{ items: T[]; onSelect: (arg0: T) => void }",
            &["T".to_owned()],
            &["Item".to_owned()],
        );
        assert_eq!(key, "ListProps<T>");
        assert_eq!(body, "{ items: T[]; onSelect: (arg0: T) => void }");
        assert_eq!(call_ref, "ListProps<Item>");

        let (key, body, call_ref) = generic_interface_decl(
            "ChildProps",
            "BaseProps & { items: {0}[]; key: K }",
            &["T".to_owned(), "K".to_owned()],
            &["number".to_owned(), "string".to_owned()],
        );
        assert_eq!(key, "ChildProps<T, K>");
        assert_eq!(body, "BaseProps & { items: T[]; key: K }");
        assert_eq!(call_ref, "ChildProps<number, string>");

        // Verify `register_host_box_type` registers the generic `HostBox<T>` alias identically.
        let mut types = BTreeMap::new();
        register_host_box_type(&mut types);
        assert_eq!(
            types.get("HostBox<T>"),
            Some(&DtsTypeDecl {
                exported: true,
                body: "{ readonly __miresHostBox: T }".to_owned(),
            })
        );
    }

    #[test]
    fn doc_cleaning_jsdoc_formatting_int_discriminants_and_output_defaults() {
        assert_eq!(
            clean_rust_doc_links(
                "See [`crate::auth::User`] and [`User::new`] for [details](crate::auth)."
            ),
            "See `User` and `User::new` for details."
        );
        assert_eq!(
            clean_rust_doc_links("Visit [docs](https://example.com) and [`Foo`]."),
            "Visit [docs](https://example.com) and `Foo`."
        );
        assert_eq!(
            format_jsdoc_block(
                &[
                    "First para.".to_owned(),
                    String::new(),
                    "Second para.".to_owned()
                ],
                "  "
            ),
            Some("  /**\n   * First para.\n   *\n   * Second para.\n   */".to_owned())
        );

        use mires_object::jir::types::IntWidth;
        assert_eq!(format_int_discriminant(0, IntWidth::W8, false), "0");
        assert_eq!(format_int_discriminant(255, IntWidth::W8, true), "-1");
        assert_eq!(format_int_discriminant(255, IntWidth::W8, false), "255");
        assert_eq!(
            format_int_discriminant(u64::MAX as u128, IntWidth::W64, true),
            "-1n"
        );
        assert_eq!(format_int_discriminant(42, IntWidth::W64, false), "42n");

        // Return-only structs do not mark `#[js_export(default)]` non-Option fields optional.
        let struct_schema =
            ExportSchemaWire::for_struct(vec![mires_marker_abi::export::ExportFieldWire {
                rust_field: "retries".to_owned(),
                js_name: Some("retries".to_owned()),
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            }]);
        assert_eq!(
            schema_field_member_with_position(
                Some(&struct_schema),
                None,
                "retries",
                "retries",
                false,
                "number",
                true,
            ),
            Some("retries?: number".to_owned())
        );
        assert_eq!(
            schema_field_member_with_position(
                Some(&struct_schema),
                None,
                "retries",
                "retries",
                false,
                "number",
                false,
            ),
            Some("retries: number".to_owned())
        );
    }
}
