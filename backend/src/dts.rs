//! `.d.ts` synthesis, `TyCtxt` side: maps Rust function signatures to [`Dts`] records.
//!
//! The [`Dts`] wire types and the link-time writer live in [`rcgjs_object::dts`]; the link step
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

use std::collections::BTreeMap;
use std::fmt::Write as _;

use mires_marker_abi::export::{
    parse_class_export, ClassExportOp, ExportFieldFlags, ExportSchemaWire,
};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt};

use rcgjs_object::dts::{DtsParam, DtsTypeDecl};
use rcgjs_object::jir::types::BoundaryKind;

use crate::jir::classify::classify_boundary;
use crate::value::{enum_repr, EnumRepr, TAG};

pub(crate) use rcgjs_object::dts::Dts;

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
    name_owners: BTreeMap<String, Ty<'tcx>>,
    resolved_names: FxHashMap<Ty<'tcx>, String>,
}

impl<'tcx> DtsState<'tcx> {
    fn new(tcx: TyCtxt<'tcx>) -> Self {
        Self {
            tcx,
            types: BTreeMap::new(),
            name_owners: BTreeMap::new(),
            resolved_names: FxHashMap::default(),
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
/// When `is_js_export` is `true` (`#[js_export]` / `link_section = "rcgjs.export.v1"`), the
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
        return None;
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
        Some(ClassExportOp::Ctor | ClassExportOp::StaticCtor(_))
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
                // `rcgjs_object::dts::module_dts` strips when synthesizing `declare class`. Avoid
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
    let mut throws = None;
    let ret = if skip_ctor_ret {
        // Class constructors and static constructors return `HostBox<Self>` (or
        // `Result<HostBox<Self>, E>`); `module_dts` synthesizes the class return type directly,
        // so only extract `@throws` error metadata without emitting a duplicate `export type Self`.
        let inner_out = typed_promise_inner(tcx, sig.output()).unwrap_or(sig.output());
        if let Some((_, err_ty)) = result_type_args(tcx, inner_out) {
            throws = Some(ts_type(&mut state, err_ty, 0, true));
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
                throws = Some(ts_type(&mut state, err_ty, 0, true));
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
            throws = Some(ts_type(&mut state, err_ty, 0, true));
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
        rust,
        throws,
        docs: extract_doc(tcx, instance),
    })
}

/// Extracts raw `///` doc comment lines from an exported function item, if any.
///
/// Comment-closing `*/` sequences are left unescaped here and escaped once on render in
/// [`rcgjs_object::dts`].
fn extract_doc<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> Vec<String> {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    #[allow(
        deprecated,
        reason = "collects all doc attributes on a DefId in declaration order"
    )]
    let attrs = tcx.get_all_attrs(def_id);
    for attr in attrs {
        let Some(doc) = attr.doc_str() else {
            continue;
        };
        for line in doc.as_str().lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_owned());
            }
        }
    }
    lines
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
    args.types().next()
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
    args.types().next()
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
    args: ty::GenericArgsRef<'tcx>,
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
    args: ty::GenericArgsRef<'tcx>,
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
    args: ty::GenericArgsRef<'tcx>,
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
    args: ty::GenericArgsRef<'tcx>,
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
fn ts_fn_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgsRef<'tcx>,
    depth: u32,
) -> String {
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
    args: ty::GenericArgsRef<'tcx>,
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
            let elem = args
                .types()
                .next()
                .map(|inner| ts_type(state, inner, depth + 1, true))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(ts_array_type(elem))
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
        BoundaryKind::JsFn => Some(ts_fn_type(state, args, depth)),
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
        // A `char` is a code POINT in the value model, not a one-character string.
        ty::Char => "number".to_owned(),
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
                    let elem_ts = ts_type(state, *elem, depth + 1, true);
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
                false => ts_type(state, *pointee, depth + 1, is_js_export),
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
            let elem_ts = ts_type(state, *elem, depth + 1, is_js_export);
            match len.try_to_target_usize(tcx) {
                Some(n) if n <= 16 => {
                    let members = vec![elem_ts; n as usize];
                    format!("[{}]", members.join(", "))
                }
                _ => ts_array_type(elem_ts),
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
            match def.is_enum() {
                true => ts_enum(state, ty, *def, args, depth, is_js_export),
                false => ts_struct(state, ty, *def, args, depth, is_js_export),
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
    args: ty::GenericArgsRef<'tcx>,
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
    args: ty::GenericArgsRef<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> Option<String> {
    let opaque = opaque_handle(state.tcx, def_id)?;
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
    args: ty::GenericArgsRef<'tcx>,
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

/// Context shared when rendering the fields of a struct or enum variant into TypeScript object
/// members.
struct VariantFieldsCtx<'a, 'tcx> {
    def_id: DefId,
    is_enum: bool,
    args: ty::GenericArgsRef<'tcx>,
    schema: Option<&'a ExportSchemaWire>,
    depth: u32,
    is_js_export: bool,
}

/// Renders all visible fields of `variant` for `.d.ts`, honoring unified `ExportSchemaWire`
/// directives (`skip`, `default`, `skip_if_none`, wire renames, and JSON-quoted keys) on
/// `#[js_export]` boundaries.
fn render_variant_fields<'tcx>(
    state: &mut DtsState<'tcx>,
    ctx: &VariantFieldsCtx<'_, 'tcx>,
    variant: &ty::VariantDef,
) -> Vec<String> {
    let tcx = state.tcx;
    let variant_opt = ctx.is_enum.then(|| variant.name.as_str());
    let mut members = Vec::with_capacity(variant.fields.len());
    for (field_idx, field) in variant.fields.iter_enumerated() {
        let rust_field = field.name.as_str();
        if ctx.is_js_export {
            let flags = ctx.schema.map_or(ExportFieldFlags::default(), |schema| {
                schema.field_flags(variant_opt, rust_field)
            });
            if flags.skip {
                continue;
            }
            let rust_field_ty =
                tcx.normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
            let default_key = crate::naming::Namer::field_name(variant, field_idx);
            let (is_option, ty_ts) = if let Some(inner) = option_inner_ty(tcx, rust_field_ty) {
                (true, ts_type(state, inner, ctx.depth + 1, true))
            } else {
                (false, ts_type(state, rust_field_ty, ctx.depth + 1, true))
            };
            if let Some(member) = schema_field_member(
                ctx.schema,
                variant_opt,
                rust_field,
                &default_key,
                is_option,
                &ty_ts,
            ) {
                members.push(member);
            }
        } else {
            let rust_field_ty =
                tcx.normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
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
            members.push(format!("{field_name}: {field_ty}"));
        }
    }
    members
}

/// Formats one exported struct/variant field member according to `schema` (`skip`, `default`,
/// `skip_if_none`, wire renames, and quoted non-identifier property keys).
fn schema_field_member(
    schema: Option<&ExportSchemaWire>,
    variant: Option<&str>,
    rust_field: &str,
    default_key: &str,
    is_option: bool,
    ty_ts: &str,
) -> Option<String> {
    let flags = schema.map_or(ExportFieldFlags::default(), |s| {
        s.field_flags(variant, rust_field)
    });
    if flags.skip {
        return None;
    }
    let key = schema
        .and_then(|s| s.field_js_name(variant, rust_field))
        .unwrap_or(default_key);
    let formatted_key = format_ts_prop_key(key);
    if is_option || flags.default {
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
    args: ty::GenericArgsRef<'tcx>,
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
    let ctx = VariantFieldsCtx {
        def_id: def.did(),
        is_enum: false,
        args,
        schema: schema.as_ref(),
        depth,
        is_js_export,
    };
    let members = render_variant_fields(state, &ctx, variant);
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body: object(&members),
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

/// An object type, written `{}` when it has no members rather than `{  }`.
fn object(members: &[String]) -> String {
    match members.is_empty() {
        true => "{}".to_owned(),
        false => format!("{{ {} }}", members.join("; ")),
    }
}

/// Resolves the TypeScript discriminant literal name for an enum variant, honoring
/// `ExportSchemaWire::variant_js_name` on `#[js_export]` boundaries.
fn resolve_enum_variant_name<'a>(
    schema: Option<&'a ExportSchemaWire>,
    rust_variant: &'a str,
    is_js_export: bool,
) -> &'a str {
    if is_js_export {
        if let Some(renamed) = schema.and_then(|s| s.variant_js_name(rust_variant)) {
            return renamed;
        }
    }
    rust_variant
}

/// An enum, as whatever its runtime representation is.
fn ts_enum<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgsRef<'tcx>,
    depth: u32,
    is_js_export: bool,
) -> String {
    let tcx = state.tcx;
    let Some(repr) = enum_repr(tcx, ty) else {
        return "unknown".to_owned();
    };
    match repr {
        // A `repr(int)` fieldless enum IS its discriminant, which is what makes a transmute to
        // that integer a move with no shape change. There is no narrower type for it.
        EnumRepr::Number => return "number".to_owned(),
        // A coroutine's states have no names to spell, so its tag is an index.
        EnumRepr::State => return format!("{{ {TAG}: number }}"),
        EnumRepr::Tag { .. } => {}
    }
    if def.variants().is_empty() {
        return "never".to_owned();
    }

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

    let fieldless = matches!(repr, EnumRepr::Tag { fieldless: true });
    let schema = is_js_export
        .then(|| crate::naming::export_schema(tcx, def.did()))
        .flatten();
    let custom_tag = schema
        .as_ref()
        .and_then(|s| s.tag.as_deref())
        .filter(|tag| !tag.is_empty() && *tag != TAG);
    let ctx = VariantFieldsCtx {
        def_id: def.did(),
        is_enum: true,
        args,
        schema: schema.as_ref(),
        depth,
        is_js_export,
    };
    let arms: Vec<String> = def
        .variants()
        .iter()
        .map(|variant| {
            let variant_js =
                resolve_enum_variant_name(schema.as_ref(), variant.name.as_str(), is_js_export);
            // A wholly fieldless enum is the bare string; a mixed one keeps the object form even
            // for its empty variants, because such a value has to have an identity to write
            // through.
            if fieldless {
                return quote_ts_string(variant_js);
            }
            let mut members = vec![format_enum_tag_member(custom_tag, variant_js, is_js_export)];
            members.extend(render_variant_fields(state, &ctx, variant));
            object(&members)
        })
        .collect();
    state.types.insert(
        name.clone(),
        DtsTypeDecl {
            exported: is_js_export,
            body: arms.join(" | "),
        },
    );
    name
}

/// Formats the discriminant property member of a tagged enum variant for `.d.mts`.
///
/// On `#[js_export]` boundaries (`is_js_export == true`), a custom `#[js_export(tag = "..")]` /
/// `#[js(tag = "..")]` key overrides `"TAG"`; raw exports (`is_js_export == false`) always keep
/// `"TAG"`.
fn format_enum_tag_member(
    custom_tag: Option<&str>,
    variant_name: &str,
    is_js_export: bool,
) -> String {
    let tag_prop = if is_js_export {
        custom_tag
            .filter(|tag| !tag.is_empty() && *tag != TAG)
            .unwrap_or(TAG)
    } else {
        TAG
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
            let mut out = pascal_ident(tcx.item_name(def.did()).as_str());
            for arg in args.types() {
                out.push_str(&ts_short_fragment(tcx, arg, depth + 1));
            }
            out
        }
        ty::Ref(_, pointee, _) => ts_short_fragment(tcx, *pointee, depth + 1),
        ty::Slice(elem) => format!("Slice{}", ts_short_fragment(tcx, *elem, depth + 1)),
        ty::Array(elem, _) => format!("Array{}", ts_short_fragment(tcx, *elem, depth + 1)),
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
        assert_eq!(
            format_enum_tag_member(Some("kind"), "Submitted", true),
            "kind: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(Some("type"), "Cancelled", true),
            "type: \"Cancelled\""
        );
        // Default / absent / empty / "TAG" fall back to `"TAG"`.
        assert_eq!(
            format_enum_tag_member(None, "Submitted", true),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(Some(""), "Submitted", true),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(Some("TAG"), "Submitted", true),
            "TAG: \"Submitted\""
        );
        // Raw exports always keep `"TAG"`, ignoring custom tag metadata.
        assert_eq!(
            format_enum_tag_member(Some("kind"), "Submitted", false),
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

        let schema = ExportSchemaWire {
            tag: Some("event-type".to_owned()),
            variants: vec![ExportVariantWire {
                rust_variant: "ResizeView".to_owned(),
                js_name: "resize-view".to_owned(),
            }],
            fields: vec![
                ExportFieldWire {
                    variant: None,
                    rust_field: "internal".to_owned(),
                    js_name: None,
                    flags: ExportFieldFlags {
                        skip: true,
                        default: false,
                        skip_if_none: false,
                    },
                },
                ExportFieldWire {
                    variant: None,
                    rust_field: "view_width".to_owned(),
                    js_name: Some("view-width".to_owned()),
                    flags: ExportFieldFlags::default(),
                },
                ExportFieldWire {
                    variant: None,
                    rust_field: "kebab_key".to_owned(),
                    js_name: Some("kebab-key".to_owned()),
                    flags: ExportFieldFlags {
                        skip: false,
                        default: true,
                        skip_if_none: false,
                    },
                },
                ExportFieldWire {
                    variant: None,
                    rust_field: "label".to_owned(),
                    js_name: None,
                    flags: ExportFieldFlags {
                        skip: false,
                        default: false,
                        skip_if_none: true,
                    },
                },
            ],
        };

        // Skipped field is omitted.
        assert_eq!(
            schema_field_member(Some(&schema), None, "internal", "internal", false, "number"),
            None
        );
        // Non-ident key is JSON-quoted.
        assert_eq!(
            schema_field_member(
                Some(&schema),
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
                Some(&schema),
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
            schema_field_member(Some(&schema), None, "label", "label", true, "string"),
            Some("label?: string".to_owned())
        );
        // Enum variant rename and custom non-identifier tag key.
        let variant_js = resolve_enum_variant_name(Some(&schema), "ResizeView", true);
        assert_eq!(variant_js, "resize-view");
        assert_eq!(
            resolve_enum_variant_name(Some(&schema), "ResizeView", false),
            "ResizeView"
        );
        assert_eq!(
            format_enum_tag_member(schema.tag.as_deref(), variant_js, true),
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

        // Verify `rcgjs_object::dts::module_dts` emits and deduplicates generic `HostBox<T>` and
        // `ListProps<T>` aliases cleanly across multiple exported functions.
        let mut types_a = BTreeMap::new();
        register_host_box_type(&mut types_a);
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
        register_host_box_type(&mut types_b);
        types_b.insert(
            "ListProps<T>".to_owned(),
            DtsTypeDecl {
                exported: true,
                body: "{ items: T[] }".to_owned(),
            },
        );

        let make_link_item = |name: &str, dts: Dts| rcgjs_object::item::LinkItem {
            name: rcgjs_object::item::JsName::new(name.to_owned()),
            kind: rcgjs_object::item::ItemKind::Fn,
            js: String::new(),
            refs: Default::default(),
            zombies: Vec::new(),
            linkage: rcgjs_object::item::Linkage::exported(name.to_owned()),
            debug_path: name.to_owned(),
            crate_name: "demo".to_owned(),
            order: None,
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
                rust: "fn(ListProps<i32>) -> HostBox<i32>".to_owned(),
                throws: None,
                docs: Vec::new(),
            },
        );
        let rendered = rcgjs_object::dts::module_dts("demo", &[&fn_a, &fn_b]);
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
