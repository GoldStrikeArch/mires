//! Direct GC'd JS object box lowering (`rcgjs.host.box*` markers for `mires::HostBox<T>`).

use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::repr::{Op, ValueId};
use rcgjs_object::jir::semantic::{ItemId, TypeId};
use rcgjs_object::jir::types::{EnumRepr, FieldKey, RepresentationCandidate, TypeKind, TypeTable};
use rcgjs_object::jsast::{self, Expr};
use rcgjs_object::ptr;

use super::{decline, value, JsCx, Res};

/// Maximum transparent wrapper depth inspected when checking for custom `Drop` impls.
const MAX_TRANSPARENT_DEPTH: usize = 16;

/// Whether `marker` (stripped of `rcgjs.host.`) is handled by this module.
pub(super) fn is_marker(marker: &str) -> bool {
    matches!(
        marker,
        "boxnew"
            | "boxref"
            | "boxmut"
            | "boxval"
            | "boxtake"
            | "boxdrop"
            | "boxalive"
            | "rawpack"
            | "rawunpack"
    )
}

/// Fast-path classification for `rcgjs.host.boxval(cell)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoxValMode {
    /// Zero-sized type: check liveness/borrows, yield `undefined`.
    Zst,
    /// Primitive / opaque handle / immutable ref with `!needs_clone`: return `__rt.box_val(cell)`.
    Direct,
    /// Native `{ s, cap }` `alloc::string::String`: return `__rt.box_val_nstr(cell)`.
    NativeString,
}

fn classify_box_val(cx: &JsCx<'_>, op: &Op) -> Option<BoxValMode> {
    let rcgjs_object::jir::repr::OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let result_id = op.result?;
    let result_ty = cx.ty_of(result_id).ok()?;
    if cx.table.is_zst(result_ty) {
        return Some(BoxValMode::Zst);
    }
    let desc = cx.table.get(result_ty)?;
    if cx.heap().native_string_enabled && desc.meta.candidate == RepresentationCandidate::String {
        return Some(BoxValMode::NativeString);
    }
    if cx.table.needs_clone(result_ty) {
        return None;
    }
    let peeled = cx.table.peeled(result_ty);
    match value::kind(cx.table, peeled)? {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Reference { mutable: false, .. } => Some(BoxValMode::Direct),
        _ => None,
    }
}

/// Whether `rcgjs.host.boxval` can lower directly without running the Rust `Clone::clone` fallback.
pub(super) fn can_intercept_boxval(cx: &JsCx<'_>, op: &Op) -> bool {
    classify_box_val(cx, op).is_some()
}

/// Lowers one `rcgjs.host.box*` or `rcgjs.host.raw*` marker call.
pub(super) fn lower_marker(
    cx: &mut JsCx<'_>,
    op: &Op,
    marker: &str,
    args: &[ValueId],
) -> Res<Expr> {
    match marker {
        "boxnew" => lower_box_new(cx, args),
        "boxref" | "boxmut" => lower_box_borrow(cx, marker, args),
        "boxval" => lower_box_val(cx, op, args),
        "boxtake" => lower_box_take(cx, op, args),
        "boxdrop" => lower_box_drop(cx, args),
        "boxalive" => lower_box_alive(cx, args),
        "rawpack" => lower_raw_pack(cx, args),
        "rawunpack" => lower_raw_unpack(cx, args),
        other => Err(decline(
            OpClass::Host,
            format!("`rcgjs.host.{other}` is not a HostBox marker"),
        )),
    }
}

/// Lowers `rcgjs.host.boxval(cell)` to a closure-free `__rt.box_val(cell)` / `__rt.box_val_nstr(cell)`.
fn lower_box_val(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxval` takes one box handle argument",
        ));
    };
    let Some(mode) = classify_box_val(cx, op) else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxval` result type is not eligible for direct value read",
        ));
    };
    let cell_expr = cx.expr_of(*cell)?;
    match mode {
        BoxValMode::Zst => Ok(jsast::seq(vec![
            jsast::rt_call("box_val", vec![cell_expr]),
            jsast::undefined(),
        ])),
        BoxValMode::Direct => Ok(jsast::rt_call("box_val", vec![cell_expr])),
        BoxValMode::NativeString => Ok(jsast::rt_call("box_val_nstr", vec![cell_expr])),
    }
}

/// Lowers `rcgjs.host.boxnew(val)` to `__rt.box_new(val[, drop])`.
fn lower_box_new(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [val] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxnew` takes one value argument",
        ));
    };
    let val_ty = cx.ty_of(*val)?;
    let val_expr = cx.expr_of(*val)?;
    let mut rt_args = vec![val_expr];
    if let Some(drop_cb) = box_drop_callback(cx, val_ty)? {
        rt_args.push(drop_cb);
    }
    Ok(jsast::rt_call("box_new", rt_args))
}

/// Whether any wrapper layer along `ty`'s transparent chain defines its own `Drop` impl.
fn transparent_chain_has_own_drop(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..MAX_TRANSPARENT_DEPTH {
        let Some(desc) = table.get(cur) else {
            return true;
        };
        if desc.layout.has_own_drop {
            return true;
        }
        let Some(next) = desc.js.transparent else {
            return false;
        };
        if next.ty == cur {
            return false;
        }
        cur = next.ty;
    }
    true
}

/// Builds the optional `($v) => drop_glue(ref_of_v)` callback for `rcgjs.host.boxnew`, returning
/// `Ok(None)` when `val_ty` has no observable drop effect (including native `String` / `Vec` with
/// no-op drop under the active `HeapPlan`).
fn box_drop_callback(cx: &JsCx<'_>, val_ty: TypeId) -> Res<Option<Expr>> {
    if !cx
        .table
        .get(val_ty)
        .is_some_and(|desc| desc.layout.needs_drop)
    {
        return Ok(None);
    }
    let peeled = cx.table.peeled(val_ty);
    if !transparent_chain_has_own_drop(cx.table, val_ty)
        && cx
            .table
            .get(peeled)
            .is_some_and(|desc| desc.layout.needs_drop)
    {
        let heap = cx.heap();
        let effectively_needs_drop = crate::analysis::heap::ty_effectively_needs_drop(
            cx.table,
            val_ty,
            heap.native_string_enabled,
            heap.native_vec_enabled && !heap.non_rc_raw_alloc_reachable,
        );
        if !effectively_needs_drop {
            return Ok(None);
        }
    }
    let Some(glue) = cx
        .drop_glue
        .get(&val_ty)
        .or_else(|| cx.drop_glue.get(&peeled))
    else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxnew` value needs dropping, and this program has no drop glue item \
             for its type",
        ));
    };
    if cx.table.is_zst(val_ty) {
        return Ok(Some(jsast::arrow(
            Vec::new(),
            jsast::call(jsast::id(glue.clone()), vec![jsast::undefined()]),
        )));
    }
    let arg = if cx.table.is_indirect(val_ty) {
        jsast::id("$v")
    } else {
        ptr::slot(jsast::array(vec![jsast::id("$v")]), jsast::num(0))
    };
    Ok(Some(jsast::arrow(
        vec!["$v".to_owned()],
        jsast::call(jsast::id(glue.clone()), vec![arg]),
    )))
}

/// Lowers `rcgjs.host.boxref(cell, closure)` and `rcgjs.host.boxmut(cell, closure)` to
/// `__rt.box_ref(cell, ($c) => body(env, ref_of_c))` / `__rt.box_mut(...)`.
fn lower_box_borrow(cx: &mut JsCx<'_>, marker: &str, args: &[ValueId]) -> Res<Expr> {
    let [cell, closure] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`rcgjs.host.{marker}` takes a box handle and a closure"),
        ));
    };
    let inner_ty = box_inner_ty(cx, marker, *cell, *closure)?;
    let cell_expr = cx.expr_of(*cell)?;
    let closure_peeled = cx.table.peeled(cx.ty_of(*closure)?);
    let is_closure = matches!(
        value::kind(cx.table, closure_peeled),
        Some(TypeKind::Closure { .. })
    );
    // Internal Rust `&T` / `&mut T` borrow: never apply JS boundary string conversions.
    let (setup, _arrow, call) = super::host::closure_thunk_with(cx, *closure, false, false)?;
    let Expr::Call(callee, mut call_args) = call else {
        return Err(decline(
            OpClass::Host,
            format!("`rcgjs.host.{marker}` closure thunk did not produce a direct call"),
        ));
    };
    let expected_args = if is_closure { 2 } else { 1 };
    let valid_param = matches!(call_args.last(), Some(Expr::Ident(name)) if name == "$a0");
    if call_args.len() != expected_args || !valid_param {
        return Err(decline(
            OpClass::Host,
            format!("`rcgjs.host.{marker}` closure must take exactly one reference argument"),
        ));
    }
    let cell_param = if matches!(call_args.first(), Some(Expr::Ident(name)) if name == "$c") {
        "$bc"
    } else {
        "$c"
    };
    let ref_of_cell = if cx.table.is_zst(inner_ty) {
        jsast::undefined()
    } else if cx.table.is_indirect(inner_ty) {
        jsast::member(jsast::id(cell_param), "$v")
    } else {
        ptr::slot(jsast::id(cell_param), jsast::string("$v"))
    };
    if let Some(last) = call_args.last_mut() {
        *last = ref_of_cell;
    }
    let callback = jsast::arrow(vec![cell_param.to_owned()], Expr::Call(callee, call_args));
    let rt_name = if marker == "boxref" {
        "box_ref"
    } else {
        "box_mut"
    };
    Ok(super::ptr::sequenced(
        setup,
        jsast::rt_call(rt_name, vec![cell_expr, callback]),
    ))
}

/// Resolves the boxed inner Rust type `T` for `boxref` / `boxmut`: first from the unpeeled
/// `HostBox<T>` ADT argument on `cell` (guaranteed to live in the caller's `TypeTable` across
/// CGUs), falling back to inspecting the closure's `&T` / `&mut T` parameter type.
fn box_inner_ty(cx: &JsCx<'_>, marker: &str, cell: ValueId, closure: ValueId) -> Res<TypeId> {
    let cell_ty = cx.ty_of(cell)?;
    let unwrapped_cell_ty = match cx.table.get(cell_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => cell_ty,
    };
    if let Some(TypeKind::Adt { args, .. }) = cx.table.get(unwrapped_cell_ty).map(|d| &d.kind) {
        if let Some(&inner) = args.first() {
            return Ok(inner);
        }
    }
    if let Some(inner) = inner_ty_from_closure(cx, cx.ty_of(closure)?) {
        return Ok(inner);
    }
    Err(decline(
        OpClass::Host,
        format!("`rcgjs.host.{marker}` cannot determine the boxed value type"),
    ))
}

/// Fallback extraction of `T` from a closure or `FnDef` taking `(&T,)` / `&T` / `&mut T`.
fn inner_ty_from_closure(cx: &JsCx<'_>, closure_ty: TypeId) -> Option<TypeId> {
    let peeled = cx.table.peeled(closure_ty);
    let ref_ty = match value::kind(cx.table, peeled)? {
        TypeKind::Closure { def, .. } => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let entry = cx.items.get(&item)?;
            let user_end = entry
                .arguments
                .len()
                .saturating_sub(usize::from(entry.caller_location));
            let user_args = entry.arguments.get(1..user_end)?;
            if user_args.len() != 1 {
                return None;
            }
            match value::kind(cx.table, cx.table.peeled(user_args[0])) {
                Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
                _ => user_args[0],
            }
        }
        TypeKind::FnDef { def, sig, .. } => {
            if let Some(input) = cx
                .interns
                .sigs
                .get(*sig)
                .and_then(|s| s.inputs.first().copied())
            {
                input
            } else {
                let item = ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                };
                cx.items.get(&item)?.arguments.first().copied()?
            }
        }
        _ => return None,
    };
    match value::kind(cx.table, cx.table.peeled(ref_ty)) {
        Some(TypeKind::Reference { pointee, .. }) => Some(*pointee),
        _ => None,
    }
}

/// Lowers `rcgjs.host.boxtake(cell)` to
/// `($tN = __rt.box_take(cell), $tN.ok ? <Some($tN.value)> : <None>)`, respecting the exact
/// `Option<T>` representation (`Tag`, `IntTag`, `NullNiche`, `SentinelNiche`, `Number`, and ZST).
fn lower_box_take(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxtake` takes one box handle argument",
        ));
    };
    let cell_expr = cx.expr_of(*cell)?;
    let take_call = jsast::rt_call("box_take", vec![cell_expr]);
    let Some(result) = op.result else {
        return Ok(take_call);
    };
    let peeled = cx.table.peeled(cx.ty_of(result)?);
    let variants = cx.table.variants(peeled);
    let variant_index = |name: &str| -> Option<u32> {
        variants
            .iter()
            .position(|variant| value::variant_name(cx.interns, variant) == name)
            .map(|idx| idx as u32)
    };
    let (Some(some_idx), Some(none_idx)) = (variant_index("Some"), variant_index("None")) else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxtake` result must be an `Option<T>`",
        ));
    };

    let tmp = jsast::id(cx.alloc_temp());
    let is_niche = matches!(
        cx.table.enum_repr(peeled),
        Some(EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. })
    );
    let some_fields = match variants[some_idx as usize].fields.first() {
        Some(field) if !matches!(field.key, FieldKey::Transparent) || is_niche => {
            let key = match field.key {
                FieldKey::Name(id) => cx.interns.str(id).unwrap_or("_0").to_owned(),
                FieldKey::Index(idx) => format!("_{idx}"),
                FieldKey::Transparent => "_0".to_owned(),
            };
            let payload = if cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                jsast::member(tmp.clone(), "value")
            };
            vec![(key, payload)]
        }
        _ => Vec::new(),
    };
    let some_val = value::enum_value(cx.table, cx.interns, peeled, some_idx, some_fields)
        .ok_or_else(|| {
            decline(
                OpClass::Host,
                "`rcgjs.host.boxtake` `Option` result has no enum representation",
            )
        })?;
    let none_val = value::enum_value(cx.table, cx.interns, peeled, none_idx, Vec::new())
        .ok_or_else(|| {
            decline(
                OpClass::Host,
                "`rcgjs.host.boxtake` `Option` result has no enum representation",
            )
        })?;
    let setup = Some(jsast::assign(tmp.clone(), take_call));
    let chosen = jsast::cond(jsast::member(tmp, "ok"), some_val, none_val);
    Ok(super::ptr::sequenced(setup, chosen))
}

/// Lowers `rcgjs.host.boxdrop(cell)` to `__rt.box_drop(cell)`.
fn lower_box_drop(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxdrop` takes one box handle argument",
        ));
    };
    Ok(jsast::rt_call("box_drop", vec![cx.expr_of(*cell)?]))
}

/// Lowers `rcgjs.host.boxalive(cell)` to `__rt.box_alive(cell)`.
fn lower_box_alive(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.boxalive` takes one box handle argument",
        ));
    };
    Ok(jsast::rt_call("box_alive", vec![cx.expr_of(*cell)?]))
}

/// Lowers `rcgjs.host.rawpack(props)` directly to `{ __p: props }`, or `{}` when `P` is a ZST.
///
/// Leaves `props` untouched without `host_argument` string conversion because it is an internal
/// Rust value passed straight through to `rcgjs.host.rawunpack`.
fn lower_raw_pack(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [val] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.rawpack` takes one props argument",
        ));
    };
    let val_ty = cx.ty_of(*val)?;
    if cx.table.is_zst(val_ty) {
        return Ok(jsast::object(Vec::new()));
    }
    let props_expr = cx.expr_of(*val)?;
    Ok(jsast::object(vec![("__p".to_owned(), props_expr)]))
}

/// Lowers `rcgjs.host.rawunpack(raw, closure)` to a direct call `callee([env,] ref_of_props)`,
/// eliminating `__rt.box_ref`, `try/finally`, arrow wrappers, and `Option` state machines.
fn lower_raw_unpack(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [raw, closure] = args else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.rawunpack` takes a raw props value and a closure",
        ));
    };
    let inner_ty = box_inner_ty(cx, "rawunpack", *raw, *closure)?;
    let raw_expr = cx.expr_of(*raw)?;
    let closure_peeled = cx.table.peeled(cx.ty_of(*closure)?);
    let is_closure = matches!(
        value::kind(cx.table, closure_peeled),
        Some(TypeKind::Closure { .. })
    );
    // Internal Rust `&P` borrow: never apply JS boundary string conversions.
    let (setup, _arrow, call) = super::host::closure_thunk_with(cx, *closure, false, false)?;
    let Expr::Call(callee, mut call_args) = call else {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.rawunpack` closure thunk did not produce a direct call",
        ));
    };
    let expected_args = if is_closure { 2 } else { 1 };
    let valid_param = matches!(call_args.last(), Some(Expr::Ident(name)) if name == "$a0");
    if call_args.len() != expected_args || !valid_param {
        return Err(decline(
            OpClass::Host,
            "`rcgjs.host.rawunpack` closure must take exactly one reference argument",
        ));
    }
    let ref_of_props = if cx.table.is_zst(inner_ty) {
        jsast::undefined()
    } else if cx.table.is_indirect(inner_ty) {
        jsast::member(raw_expr, "__p")
    } else {
        ptr::slot(raw_expr, jsast::string("__p"))
    };
    if let Some(last) = call_args.last_mut() {
        *last = ref_of_props;
    }
    Ok(super::ptr::sequenced(setup, Expr::Call(callee, call_args)))
}

#[cfg(test)]
mod tests {
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::CallerLocation;
    use rcgjs_object::jir::repr::{FuncBuilder, OpKind, RBlockId, RTerm};
    use rcgjs_object::jir::semantic::{
        AbiSignature, CallSemantic, Callee, DefinitionId, HostPayload, InlineHint, ItemId,
        Signature, TypeId,
    };
    use rcgjs_object::jir::types::{
        AllocatorIdentity, EnumRepr, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalForm,
        RepresentationCandidate, TransparentField, TypeDescriptor, TypeKind, TypeMeta,
        VariantDescriptor,
    };
    use rcgjs_object::jsast;
    use rcgjs_object::object::{BlobRef, ItemKind, Linkage};
    use rcgjs_object::opts::Opts;
    use test_node::Node;

    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::host::{lower_call, DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::ProgramPlans;
    use crate::lower::plan::{Plan, NO_ORIGIN};

    const RUNTIME: &str = include_str!("../../../../runtime/shim.js");

    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const I32: TypeId = TypeId(3);
    const HANDLE: TypeId = TypeId(4);
    const INDIRECT_COPY: TypeId = TypeId(5);
    const INDIRECT_DROP: TypeId = TypeId(6);
    const DIRECT_DROP: TypeId = TypeId(7);
    const ZST_DROP: TypeId = TypeId(8);
    const GUARD_WRAP: TypeId = TypeId(9);
    const NATIVE_STRING: TypeId = TypeId(10);
    const NATIVE_VEC_I32: TypeId = TypeId(11);
    const NATIVE_VEC_DROP: TypeId = TypeId(12);
    const BOX_I32: TypeId = TypeId(20);
    const BOX_INDIRECT: TypeId = TypeId(21);
    const BOX_UNIT: TypeId = TypeId(22);
    const CLOSURE_TY: TypeId = TypeId(30);
    const REF_I32: TypeId = TypeId(31);
    const TUPLE_REF_I32: TypeId = TypeId(32);
    const FN_DEF_TY: TypeId = TypeId(33);
    const OPT_TAG: TypeId = TypeId(40);
    const OPT_INT_TAG: TypeId = TypeId(41);
    const OPT_NULL_NICHE: TypeId = TypeId(42);
    const OPT_SENTINEL: TypeId = TypeId(43);
    const OPT_UNIT_TAG: TypeId = TypeId(44);

    fn def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: n,
        }
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: u128::from(n),
        }
    }

    fn base_desc(
        id: TypeId,
        kind: TypeKind,
        is_indirect: bool,
        needs_drop: bool,
        zst: bool,
    ) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(if zst { 0 } else { 4 }),
                unsized_prefix: None,
                align: Some(if zst { 1 } else { 4 }),
                sized: true,
                zst,
                one_zst: zst,
                needs_drop,
                has_own_drop: false,
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn empty_summary() -> rcgjs_object::jir::summary::ItemSummary {
        use rcgjs_object::jir::summary::{Availability, ItemClass, ItemSummary, SemanticKey};
        ItemSummary {
            key: SemanticKey {
                link_name: "test_fn".to_owned(),
                item: None,
            },
            body_hash: None,
            semantic_hash: None,
            availability: Availability::Available,
            deps: Vec::new(),
            abi: None,
            physical: None,
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            order: None,
            dts: false,
            fallback: BlobRef {
                offset: 0,
                clen: 0,
                ulen: 0,
            },
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: ItemClass::default(),
        }
    }

    fn register_option(
        interns: &mut Interns,
        id: TypeId,
        inner: TypeId,
        repr: EnumRepr,
        transparent_field: bool,
    ) {
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let field_name = interns.intern_str("_0");
        let mut desc = base_desc(
            id,
            TypeKind::Adt {
                def: def(500 + id.0 as u64),
                form: NominalForm::Enum,
                args: vec![inner],
                niche: None,
                variants: vec![
                    VariantDescriptor {
                        name: none_name,
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        fields: Vec::new(),
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: some_name,
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        fields: vec![FieldDescriptor {
                            key: if transparent_field {
                                FieldKey::Transparent
                            } else {
                                FieldKey::Name(field_name)
                            },
                            ty: inner,
                            offset: 0,
                        }],
                        saved_local_keys: Vec::new(),
                    },
                ],
            },
            matches!(
                repr,
                EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false }
            ),
            false,
            false,
        );
        desc.js.enum_repr = Some(repr);
        interns.intern_type(desc);
    }

    fn build_interns() -> Interns {
        let mut interns = Interns::default();
        interns.intern_type(base_desc(
            UNIT,
            TypeKind::Tuple(Vec::new()),
            false,
            false,
            true,
        ));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, false, false, false));
        interns.intern_type(base_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            HANDLE,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            INDIRECT_COPY,
            TypeKind::Adt {
                def: def(101),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            INDIRECT_DROP,
            TypeKind::Adt {
                def: def(102),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            true,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            DIRECT_DROP,
            TypeKind::Adt {
                def: def(103),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            false,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            ZST_DROP,
            TypeKind::Adt {
                def: def(104),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            false,
            true,
            true,
        ));
        // Transparent wrapper around non-drop `I32`, with its own `Drop` impl (`has_own_drop`).
        let mut guard = base_desc(
            GUARD_WRAP,
            TypeKind::Adt {
                def: def(105),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            false,
            true,
            false,
        );
        guard.layout.has_own_drop = true;
        guard.js.transparent = Some(TransparentField { field: 0, ty: I32 });
        guard.js.peeled = I32;
        interns.intern_type(guard);

        // Native `String` whose drop becomes a no-op when `native_string_enabled` holds.
        let mut nstr = base_desc(
            NATIVE_STRING,
            TypeKind::Adt {
                def: def(106),
                form: NominalForm::Struct,
                args: Vec::new(),
                niche: None,
                variants: Vec::new(),
            },
            true,
            true,
            false,
        );
        nstr.meta.candidate = RepresentationCandidate::String;
        nstr.meta.allocator = AllocatorIdentity::Global;
        interns.intern_type(nstr);

        for (vec_id, elem_id, d) in [
            (NATIVE_VEC_I32, I32, 107),
            (NATIVE_VEC_DROP, INDIRECT_DROP, 108),
        ] {
            let mut nvec = base_desc(
                vec_id,
                TypeKind::Adt {
                    def: def(d),
                    form: NominalForm::Struct,
                    args: vec![elem_id],
                    niche: None,
                    variants: Vec::new(),
                },
                true,
                true,
                false,
            );
            nvec.meta.candidate = RepresentationCandidate::Vec;
            nvec.meta.allocator = AllocatorIdentity::Global;
            interns.intern_type(nvec);
        }

        register_box_and_option_types(&mut interns);
        interns
    }

    fn register_box_and_option_types(interns: &mut Interns) {
        for (box_id, inner) in [
            (BOX_I32, I32),
            (BOX_INDIRECT, INDIRECT_COPY),
            (BOX_UNIT, UNIT),
        ] {
            let mut hb = base_desc(
                box_id,
                TypeKind::Adt {
                    def: def(200),
                    form: NominalForm::Struct,
                    args: vec![inner],
                    niche: None,
                    variants: Vec::new(),
                },
                false,
                false,
                false,
            );
            hb.js.transparent = Some(TransparentField {
                field: 0,
                ty: HANDLE,
            });
            hb.js.peeled = HANDLE;
            interns.intern_type(hb);
        }

        interns.intern_type(base_desc(
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            TUPLE_REF_I32,
            TypeKind::Tuple(vec![REF_I32]),
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            CLOSURE_TY,
            TypeKind::Closure {
                def: def(300),
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            true,
            false,
            false,
        ));
        let fn_sig = interns.intern_sig(rcgjs_object::jir::types::SigDescriptor {
            inputs: vec![REF_I32],
            output: I32,
            abi: rcgjs_object::jir::types::SigAbi::Rust,
            spread_arity: None,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(base_desc(
            FN_DEF_TY,
            TypeKind::FnDef {
                def: def(301),
                sig: fn_sig,
                instance: None,
            },
            false,
            false,
            true,
        ));

        register_option(
            interns,
            OPT_TAG,
            I32,
            EnumRepr::Tag { fieldless: false },
            false,
        );
        register_option(
            interns,
            OPT_INT_TAG,
            I32,
            EnumRepr::IntTag { fieldless: false },
            false,
        );
        register_option(
            interns,
            OPT_NULL_NICHE,
            INDIRECT_COPY,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
            true,
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));
        register_option(
            interns,
            OPT_SENTINEL,
            I32,
            EnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
            true,
        );
        register_option(
            interns,
            OPT_UNIT_TAG,
            UNIT,
            EnumRepr::Tag { fieldless: true },
            true,
        );
    }

    fn lower_single_call(
        interns: &mut Interns,
        marker: &str,
        arg_specs: &[(TypeId, &str)],
        result_ty: TypeId,
        items: &ItemIndex,
        drop_glue: &DropGlueIndex,
        heap: Option<&HeapPlan>,
    ) -> Res<String> {
        let section = interns.intern_str(&format!("rcgjs.host.{marker}"));
        let link_name = interns.intern_str(&format!("host_{marker}"));
        let sig = Signature {
            abi: AbiSignature {
                parameters: arg_specs.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: arg_specs.iter().map(|(ty, _)| *ty).collect(),
            result: result_ty,
        };
        let mut b = FuncBuilder::new(item(1), sig);
        let mut plan = Plan::default();
        let mut params = Vec::with_capacity(arg_specs.len());
        for (ty, name) in arg_specs {
            let v = b.param(*ty, NO_ORIGIN);
            plan.names.insert(v, (*name).to_owned());
            params.push(v);
        }
        let _call = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item(2),
                    link_name,
                },
                function: None,
                args: params,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: Some(HostPayload::Marker {
                    section,
                    def: def(2),
                    helpers: Vec::new(),
                }),
            },
            result_ty,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)]
            .all_ops()
            .next()
            .expect("host box call op");
        let summary = empty_summary();
        let opts = Opts::default();
        let mut cx = JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            ProgramPlans {
                items,
                drop_glue,
                heap,
                ..ProgramPlans::default()
            },
        );
        lower_call(&mut cx, op).map(|expr| jsast::expr_to_string(&expr))
    }

    fn closure_items(arity: usize) -> ItemIndex {
        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(300),
                instantiation: CLOSURE_TY.0,
            },
            ItemEntry {
                name: "user_cb".to_owned(),
                params: 1 + arity,
                abi_known: true,
                result: Some(I32),
                arguments: if arity == 1 {
                    vec![CLOSURE_TY, TUPLE_REF_I32]
                } else {
                    vec![CLOSURE_TY]
                },
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items
    }

    #[test]
    fn is_marker_matches_only_box_markers() {
        for m in [
            "boxnew",
            "boxref",
            "boxmut",
            "boxtake",
            "boxdrop",
            "boxalive",
            "rawpack",
            "rawunpack",
        ] {
            assert!(is_marker(m), "{m} should be recognized");
        }
        for m in ["box", "invoke", "callback0", "spawn", "objlit"] {
            assert!(!is_marker(m), "{m} should not be recognized");
        }
    }

    #[test]
    fn boxnew_lowers_with_appropriate_drop_callback() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(INDIRECT_DROP, "drop_indirect".to_owned());
        drop_glue.insert(DIRECT_DROP, "drop_direct".to_owned());
        drop_glue.insert(ZST_DROP, "drop_zst".to_owned());
        drop_glue.insert(GUARD_WRAP, "drop_guard".to_owned());
        drop_glue.insert(NATIVE_STRING, "drop_string".to_owned());
        drop_glue.insert(NATIVE_VEC_I32, "drop_vec_i32".to_owned());
        drop_glue.insert(NATIVE_VEC_DROP, "drop_vec_drop".to_owned());

        // Non-drop direct, indirect, and ZST values omit the drop argument entirely.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(I32, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(INDIRECT_COPY, "v")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(UNIT, "v")],
                BOX_UNIT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(undefined)"
        );

        // Indirect drop passes `$v` directly; direct drop wraps `$v` in a 1-element slot.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(INDIRECT_DROP, "v")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_indirect($v))"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(DIRECT_DROP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_direct({ $b: [$v], $o: 0 }))"
        );
        // Transparent drop wrapper over non-drop `i32` must keep its own drop glue.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(GUARD_WRAP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_guard({ $b: [$v], $o: 0 }))"
        );
        // ZST with Drop calls glue(undefined).
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(ZST_DROP, "v")],
                BOX_UNIT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(undefined, () => drop_zst(undefined))"
        );

        // Native String and native Vec<Copy> skip drop registration when enabled (and raw allocs
        // are absent), while Vec<DropType> retains its drop glue.
        let native_heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_STRING, "s")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(s)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_VEC_I32, "xs")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(xs)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_VEC_DROP, "ys")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(ys, ($v) => drop_vec_drop($v))"
        );

        // Missing drop glue must decline cleanly.
        let empty_glue = DropGlueIndex::new();
        let err = lower_single_call(
            &mut interns,
            "boxnew",
            &[(INDIRECT_DROP, "v")],
            BOX_INDIRECT,
            &items,
            &empty_glue,
            None,
        )
        .expect_err("missing drop glue must decline");
        assert!(err.to_string().contains("no drop glue"), "{err}");
    }

    #[test]
    fn boxref_and_boxmut_lower_for_direct_indirect_zst_and_fallback_handle() {
        let mut interns = build_interns();
        let items = closure_items(1);
        let glue = DropGlueIndex::new();

        // Direct i32 passes a slot pointing into `$c["$v"]`.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxmut",
                &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_mut(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );

        // Indirect struct passes `$c.$v` directly.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(BOX_INDIRECT, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, $c.$v))"
        );

        // ZST inner type passes `undefined`.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxmut",
                &[(BOX_UNIT, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_mut(cell, ($c) => user_cb(env, undefined))"
        );

        // Fallback when `cell` is a bare `HostHandle` resolves `T` from the closure's `(&T,)` arg.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(HANDLE, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );

        // FnDef item (such as `Clone::clone`) has no closure environment argument.
        let mut fn_items = closure_items(1);
        fn_items.insert(
            ItemId {
                definition: def(301),
                instantiation: FN_DEF_TY.0,
            },
            ItemEntry {
                name: "clone_i32".to_owned(),
                params: 1,
                abi_known: true,
                result: Some(I32),
                arguments: vec![REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(HANDLE, "cell"), (FN_DEF_TY, "f")],
                I32,
                &fn_items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => clone_i32({ $b: $c, $o: \"$v\" }))"
        );

        // Wrong closure arity must decline cleanly.
        let bad_items = closure_items(0);
        let err = lower_single_call(
            &mut interns,
            "boxref",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &bad_items,
            &glue,
            None,
        )
        .expect_err("zero-arity closure must decline");
        assert!(err.to_string().contains("exactly one"), "{err}");
    }

    #[test]
    fn boxtake_supports_all_option_enum_representations() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? { TAG: \"Some\", _0: $t0.value } : { TAG: \"None\" }"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_INT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? { TAG: 1, _0: $t0.value } : { TAG: 0 }"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_INDIRECT, "cell")],
                OPT_NULL_NICHE,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? $t0.value : null"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_SENTINEL,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? $t0.value : $sn"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_UNIT, "cell")],
                OPT_UNIT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? \"Some\" : \"None\""
        );

        let err = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            I32,
            &items,
            &glue,
            None,
        )
        .expect_err("non-Option result must decline");
        assert!(err.to_string().contains("Option<T>"), "{err}");
    }

    #[test]
    fn boxdrop_and_boxalive_lower_and_check_arity() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxdrop",
                &[(BOX_I32, "cell")],
                UNIT,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_drop(cell)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxalive",
                &[(BOX_I32, "cell")],
                BOOL,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_alive(cell)"
        );
        assert!(
            lower_single_call(&mut interns, "boxdrop", &[], UNIT, &items, &glue, None).is_err()
        );
        assert!(
            lower_single_call(&mut interns, "boxalive", &[], BOOL, &items, &glue, None).is_err()
        );
    }

    #[test]
    fn lowered_host_box_js_executes_against_runtime_shim_in_node() {
        let mut interns = build_interns();
        let items = closure_items(1);
        let mut glue = DropGlueIndex::new();
        glue.insert(DIRECT_DROP, "drop_direct".to_owned());
        glue.insert(INDIRECT_DROP, "drop_indirect".to_owned());
        glue.insert(ZST_DROP, "drop_zst".to_owned());

        let js_new_direct = lower_single_call(
            &mut interns,
            "boxnew",
            &[(DIRECT_DROP, "v")],
            BOX_I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_ref_direct = lower_single_call(
            &mut interns,
            "boxref",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_mut_direct = lower_single_call(
            &mut interns,
            "boxmut",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_tag = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            OPT_TAG,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_sentinel = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            OPT_SENTINEL,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_new_indirect = lower_single_call(
            &mut interns,
            "boxnew",
            &[(INDIRECT_DROP, "v")],
            BOX_INDIRECT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_mut_indirect = lower_single_call(
            &mut interns,
            "boxmut",
            &[(BOX_INDIRECT, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_drop = lower_single_call(
            &mut interns,
            "boxdrop",
            &[(BOX_INDIRECT, "cell")],
            UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_alive = lower_single_call(
            &mut interns,
            "boxalive",
            &[(BOX_INDIRECT, "cell")],
            BOOL,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_new_zst = lower_single_call(
            &mut interns,
            "boxnew",
            &[(ZST_DROP, "v")],
            BOX_UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_zst = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_UNIT, "cell")],
            OPT_UNIT_TAG,
            &items,
            &glue,
            None,
        )
        .unwrap();

        let script = format!(
            r#"{RUNTIME}
const $sn = {{}};
let directDrops = [];
let indirectDrops = [];
let zstDrops = 0;
function drop_direct(slot) {{ directDrops.push(slot.$b[slot.$o]); }}
function drop_indirect(obj) {{ indirectDrops.push(obj.count); }}
function drop_zst(u) {{ if (u !== undefined) throw new Error("expected undefined"); zstDrops += 1; }}
function assert(cond, msg) {{ if (!cond) throw new Error("assert failed: " + msg); }}

// 1. Direct slot box: read, nested read, mutate via slot, take, idempotent empty take.
{{
  let $t0;
  let v = 10;
  let cell = {js_new_direct};
  assert({js_alive} === true, "direct alive");
  let user_cb = (env, slot) => slot.$b[slot.$o] + env;
  let env = 5;
  assert(({js_ref_direct}) === 15, "direct ref read");
  user_cb = (env, slot) => {{ slot.$b[slot.$o] += env; return slot.$b[slot.$o]; }};
  assert(({js_mut_direct}) === 15, "direct mut write");

  // Re-entrancy throws while mutably borrowed.
  let threw = false;
  user_cb = (_env, _slot) => {{
    try {{ return {js_ref_direct}; }} catch (e) {{ threw = e.message.includes("already mutably borrowed"); return 0; }}
  }};
  {js_mut_direct};
  assert(threw, "reentrant ref inside mut must throw");

  let opt1 = ({js_take_tag});
  assert(opt1.TAG === "Some" && opt1._0 === 15, "first take Some(15)");
  assert({js_alive} === false, "dead after take");
  let opt2 = ({js_take_tag});
  assert(opt2.TAG === "None", "second take None");
  assert(directDrops.length === 0, "take must not run drop");
}}

// 2. Direct drop_now runs drop_direct with slot and is idempotent.
{{
  let v = 99;
  let cell = {js_new_direct};
  {js_drop};
  {js_drop};
  assert(directDrops.length === 1 && directDrops[0] === 99, "direct drop ran once with 99");
}}

// 3. SentinelNiche take preserves null/undefined inner values distinct from $sn.
{{
  let $t0;
  let v = null;
  let cell = {js_new_direct};
  let taken = ({js_take_sentinel});
  assert(taken === null, "Some(null) preserved");
  assert(({js_take_sentinel}) === $sn, "empty take yields $sn");
}}

// 4. Indirect struct box: mutate in place, drop_now observes mutated object.
{{
  let v = {{ count: 1 }};
  let cell = {js_new_indirect};
  let env = 41;
  let user_cb = (env, obj) => {{ obj.count += env; return obj.count; }};
  assert(({js_mut_indirect}) === 42, "indirect mut write");
  {js_drop};
  {js_drop};
  assert(indirectDrops.length === 1 && indirectDrops[0] === 42, "indirect drop ran once with 42");
  assert({js_alive} === false, "indirect dead after drop");
}}

// 5. ZST box tracks alive/take and drop cleanly.
{{
  let $t0;
  let cell = {js_new_zst};
  assert({js_alive} === true, "zst alive");
  assert(({js_take_zst}) === "Some", "zst take Some");
  assert(({js_take_zst}) === "None", "zst take None");
  assert(zstDrops === 0, "zst take does not drop");
  cell = {js_new_zst};
  {js_drop};
  {js_drop};
  assert(zstDrops === 1, "zst drop ran once");
}}
console.log("HOST_BOX_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "HOST_BOX_NODE_OK"
        );
    }

    #[test]
    fn rawpack_and_rawunpack_lower_directly_for_indirect_direct_and_zst() {
        let mut interns = build_interns();
        let mut items = closure_items(1);
        items.insert(
            ItemId {
                definition: def(301),
                instantiation: FN_DEF_TY.0,
            },
            ItemEntry {
                name: "clone_i32".to_owned(),
                params: 1,
                abi_known: true,
                result: Some(I32),
                arguments: vec![REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let glue = DropGlueIndex::new();

        // `rawpack`: indirect & direct pack into `{ __p: props }`, ZST packs into `{}`.
        let js_pack_indirect = lower_single_call(
            &mut interns,
            "rawpack",
            &[(INDIRECT_COPY, "props")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_pack_indirect, "{ __p: props }");

        let js_pack_direct = lower_single_call(
            &mut interns,
            "rawpack",
            &[(I32, "props")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_pack_direct, "{ __p: props }");

        let js_pack_zst = lower_single_call(
            &mut interns,
            "rawpack",
            &[(UNIT, "props")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_pack_zst, "{}");

        // `rawunpack`: direct call with zero `__rt.box_ref`, zero arrow wrapper, zero try/finally.
        let js_unpack_indirect = lower_single_call(
            &mut interns,
            "rawunpack",
            &[(BOX_INDIRECT, "raw"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_unpack_indirect, "user_cb(env, raw.__p)");

        let js_unpack_direct_adt = lower_single_call(
            &mut interns,
            "rawunpack",
            &[(BOX_I32, "raw"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(
            js_unpack_direct_adt,
            "user_cb(env, { $b: raw, $o: \"__p\" })"
        );

        // Bare `JsValue`/`HANDLE` resolves `P = i32` from closure's `(&i32,)` parameter.
        let js_unpack_direct_handle = lower_single_call(
            &mut interns,
            "rawunpack",
            &[(HANDLE, "raw"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(
            js_unpack_direct_handle,
            "user_cb(env, { $b: raw, $o: \"__p\" })"
        );

        let js_unpack_zst = lower_single_call(
            &mut interns,
            "rawunpack",
            &[(BOX_UNIT, "raw"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_unpack_zst, "user_cb(env, undefined)");

        let js_unpack_fndef = lower_single_call(
            &mut interns,
            "rawunpack",
            &[(HANDLE, "raw"), (FN_DEF_TY, "f")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_unpack_fndef, "clone_i32({ $b: raw, $o: \"__p\" })");

        // Wrong arity must decline cleanly.
        assert!(
            lower_single_call(&mut interns, "rawpack", &[], HANDLE, &items, &glue, None).is_err()
        );
        assert!(lower_single_call(
            &mut interns,
            "rawunpack",
            &[(HANDLE, "raw")],
            I32,
            &items,
            &glue,
            None
        )
        .is_err());

        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
const env = 10;
{{
  const props = {{ total: 32 }};
  const raw = {js_pack_indirect};
  const user_cb = (e, p) => e + p.total;
  assert.equal({js_unpack_indirect}, 42);
}}
{{
  const props = 32;
  const raw = {js_pack_direct};
  const user_cb = (e, slot) => e + slot.$b[slot.$o];
  const clone_i32 = (slot) => slot.$b[slot.$o];
  assert.equal({js_unpack_direct_handle}, 42);
  assert.equal({js_unpack_fndef}, 32);
}}
{{
  const props = undefined;
  const raw = {js_pack_zst};
  assert.deepEqual(raw, {{}});
  const user_cb = (e, p) => (p === undefined ? e : -1);
  assert.equal({js_unpack_zst}, 10);
}}
console.log("RAW_PACK_UNPACK_OK");
"#
        );
        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "RAW_PACK_UNPACK_OK"
        );
    }

    #[test]
    fn boxval_lowers_directly_for_primitives_zst_and_native_string() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();
        let heap_nstr = HeapPlan {
            native_string_enabled: true,
            ..HeapPlan::default()
        };

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                I32,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_val(cell)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                UNIT,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_val(cell), undefined"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                NATIVE_STRING,
                &items,
                &glue,
                Some(&heap_nstr),
            )
            .unwrap(),
            "__rt.box_val_nstr(cell)"
        );
        assert!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                NATIVE_STRING,
                &items,
                &glue,
                None,
            )
            .is_err(),
            "String without native_string_enabled must not intercept boxval"
        );
        assert!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                INDIRECT_COPY,
                &items,
                &glue,
                Some(&heap_nstr),
            )
            .is_err(),
            "arbitrary indirect struct must fall back to Clone::clone"
        );
    }
}
