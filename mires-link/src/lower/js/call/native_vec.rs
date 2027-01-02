//! Universal flat `Vec<T, Global>` call-site lowering (`StandardOperation::is_native_vec` and
//! `StandardOperation::VecResize`).

use mires_jir_ssa::repr::{NativeVecAction, NativeVecMeta, Op, OpKind, RCallee, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{ConstTree, StandardOperation};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntWidth, PinnedBoundary,
    PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeId, TypeKind, TypeTable,
    TypeofTag, VariantIdx, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::opt::dynamic_witness::{self, WitnessPass};
use crate::plan::vec_repr::{NativeVecArrayMode, NativeVecStorage, VecRepr};

use super::super::ast_util::{call_rt, TypedArrayKind, TypedArrayKindExt, TA_COPY_LOOP_MAX};
use super::super::{value, JsCx, Res};
use super::Lowered;

/// Whether `op` is a `Vec<T, Global>` / `[T]::to_vec` / `vec::from_elem` method lowered by
/// [`JsCx::lower_native_vec_method_call`].
pub(super) const fn is_native_vec_method_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecShrinkToFit
            | StandardOperation::VecClear
            | StandardOperation::VecTruncate
            | StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecInsert
            | StandardOperation::VecSplitOff
            | StandardOperation::VecExtendFromSlice
            | StandardOperation::VecAppend
            | StandardOperation::VecClone
            | StandardOperation::VecFromElem
            | StandardOperation::SliceToVec
    )
}

/// Resolves the `Vec<T, Global>` target type of a `NativeVec*` (or `VecAsSlice`) call from either
/// its return type, its by-value first argument, or its `&Vec` / `&mut Vec` receiver pointee.
pub(in super::super) fn resolve_vec_call_target(
    cx: &JsCx<'_>,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Res<Option<TypeId>> {
    match operation {
        StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts => {
            let Some(res) = op.result else {
                return Ok(None);
            };
            cx.ty_of(res).map(Some)
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let Some(&v0) = args.first() else {
                return Ok(None);
            };
            cx.ty_of(v0).map(Some)
        }
        _ => {
            let Some(&v0) = args.first() else {
                return Ok(None);
            };
            let arg_ty = cx.ty_of(v0)?;
            Ok(value::pointee_of(cx.table, arg_ty))
        }
    }
}

/// Inline direct `rc_counted` (`GcBox1`) element drop metadata for `Vec::clear` / `Vec::truncate`
/// / `Vec::insert` unwind paths, avoiding `{ $b, $o }` slot allocation on every element.
#[derive(Clone, Debug, Eq, PartialEq)]
struct FastVecRcDropElem {
    nullable: bool,
    indirect: bool,
    intrusive: bool,
    elem_drop_glue: Option<crate::item::JsName>,
}

/// Inline direct `NativeRc` / `NativeWeak` element drop kind for `Vec::clear` / `Vec::truncate`
/// / `Vec::insert` / `Vec::resize` loops.
#[derive(Clone, Debug, Eq, PartialEq)]
enum FastVecNativeRcDropKind {
    /// Drop-free `NativeRc` (`Sized` drop-free, `Str`, or drop-free `Slice`).
    RcDropFree { fat: bool },
    /// Droppable `Sized` `NativeRc` with a live payload drop glue.
    RcSizedDrop {
        indirect: bool,
        elem_drop_glue: crate::item::JsName,
    },
    /// `Dyn` `NativeRc` (`{ $p: cell, $m: vtable }`).
    RcDyn,
    /// `NativeWeak` (sized or fat; always unwind-free).
    Weak { fat: bool },
}

/// Inline direct `NativeRc` / `NativeWeak` (or `NullNiche Option<...>`) element drop metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
struct FastVecNativeRcDropElem {
    nullable: bool,
    kind: FastVecNativeRcDropKind,
}

impl FastVecNativeRcDropElem {
    #[inline]
    const fn may_unwind(&self) -> bool {
        matches!(
            self.kind,
            FastVecNativeRcDropKind::RcSizedDrop { .. } | FastVecNativeRcDropKind::RcDyn
        )
    }
}

/// Active non-noop drop action for one `Vec<T, Global>` element.
enum VecElemDropAction {
    /// Live element drop glue function name from `WholeProgramPlans::drop_glue`.
    Call(String),
    /// `NullNiche` `Option<P>` element dropped via `P`'s live drop glue (`if (e !== null) glue(...)`)
    /// when `drop_in_place::<Option<P>>` is absent from `WholeProgramPlans::drop_glue`.
    CallNullable {
        glue: String,
        payload_indirect: bool,
    },
    /// Direct inline `$rc` decrement (and optional payload drop glue when `$rc === 0`).
    InlineRc(FastVecRcDropElem),
    /// Direct inline `NativeRc` / `NativeWeak` drop (with `$v = undefined; $wc -= 1`).
    InlineNativeRc(FastVecNativeRcDropElem),
}

/// Resolved drop behavior for elements of a `Vec<T, Global>` during `Vec::clear` / `Vec::truncate`
/// / `Vec::insert`.
enum VecElemDrop {
    /// Zero observable drop effect (drop-free, `String` under `native_string`, `Vec` under
    /// `native_vec`, committed `rcfree`, coinductively drop-free recursive ADTs, or known no-op
    /// drop glue).
    Noop,
    /// Non-noop element drop action (direct drop glue call or inline `rc_counted` drop).
    Active(VecElemDropAction),
    /// Element requires dropping, but its drop glue is absent from `WholeProgramPlans::drop_glue`.
    Unavailable,
}

/// Precomputed layout and representation metadata for a native `Vec<T, Global>`.
pub(in super::super) struct NativeVecInfo {
    vec_ty: TypeId,
    elem_ty: TypeId,
    peeled_elem: TypeId,
    align: u64,
    min_cap: u64,
    max_elems: u64,
    storage: NativeVecStorage,
    drop_is_noop: bool,
}

impl NativeVecInfo {
    /// Builds [`NativeVecInfo`] directly from committed [`NativeVecMeta`] without re-querying
    /// `HeapPlan` or `SoaPlan`.
    pub(in super::super) fn from_meta(table: &TypeTable, meta: NativeVecMeta) -> Option<Self> {
        let elem_desc = table.get(meta.elem_ty)?;
        let elem_size = elem_desc.layout.size().unwrap_or(0);
        let align = elem_desc.layout.align().unwrap_or(1).max(1);
        let min_cap: u64 = if elem_size == 1 {
            8
        } else if elem_size <= 1024 {
            4
        } else {
            1
        };
        let max_elems: u64 = 2_147_483_647u64
            .checked_div(elem_size)
            .unwrap_or(4_294_967_295);
        let peeled_elem = table.peeled(meta.elem_ty);
        Some(Self {
            vec_ty: meta.vec_ty,
            elem_ty: meta.elem_ty,
            peeled_elem,
            align,
            min_cap,
            max_elems,
            storage: meta.storage,
            drop_is_noop: meta.drop_is_noop,
        })
    }

    fn from_vec_ty(cx: &JsCx<'_>, vec_ty: TypeId) -> Option<Self> {
        let VecRepr::Native {
            vec_ty,
            elem_ty,
            storage,
        } = cx.vec_repr(vec_ty)
        else {
            return None;
        };
        Self::from_meta(
            cx.table,
            NativeVecMeta {
                vec_ty,
                elem_ty,
                storage,
                drop_is_noop: false,
            },
        )
    }

    fn from_vec_ty_for_op(
        cx: &JsCx<'_>,
        vec_ty: TypeId,
        op: &Op,
        args: &[ValueId],
    ) -> Option<Self> {
        let mut info = Self::from_vec_ty(cx, vec_ty)?;
        if matches!(info.storage, NativeVecStorage::Utf16Str)
            && cx.is_typed_array_u16_vec_op(Some(op), args)
        {
            info.storage = NativeVecStorage::TypedArray(TypedArrayKind::U16);
        }
        Some(info)
    }

    fn from_vec_ty_for_args(cx: &JsCx<'_>, vec_ty: TypeId, args: &[ValueId]) -> Option<Self> {
        let mut info = Self::from_vec_ty(cx, vec_ty)?;
        if matches!(info.storage, NativeVecStorage::Utf16Str)
            && cx.is_typed_array_u16_vec_op(None, args)
        {
            info.storage = NativeVecStorage::TypedArray(TypedArrayKind::U16);
        }
        Some(info)
    }

    #[inline]
    const fn is_bare(&self) -> bool {
        self.storage.is_bare_array()
    }

    #[inline]
    fn buf_expr(&self, v: Expr) -> Expr {
        if self.is_bare() {
            v
        } else {
            jsast::member(v, "buf")
        }
    }

    #[inline]
    fn len_expr(&self, v: Expr) -> Expr {
        if self.is_bare() {
            jsast::member(v, "length")
        } else {
            jsast::member(v, "len")
        }
    }

    #[inline]
    fn wrap_vec_expr(&self, buf: Expr, len: Expr) -> Expr {
        if self.is_bare() {
            buf
        } else {
            jsast::object_of(vec![("buf", buf), ("len", len)])
        }
    }
}

/// Emits a dynamic shadow invariant check for a `NativeVec` storage layout.
///
/// Strictly returns `None` when `MIRES_DYNAMIC_WITNESS` is disabled. `v_expr` must be an
/// already-bound local/ident so it is never evaluated with side effects multiple times.
fn emit_native_vec_invariant_check_storage(
    storage: NativeVecStorage,
    v_expr: &Expr,
    detail: &str,
) -> Option<Stmt> {
    if !dynamic_witness::enabled() {
        return None;
    }
    let cond = match storage {
        NativeVecStorage::TypedArray(_) => {
            let len = jsast::member(v_expr.clone(), "len");
            let cap = jsast::member(jsast::member(v_expr.clone(), "buf"), "length");
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, len.clone(), jsast::num(0)),
                    jsast::binary(jsast::BinOp::Le, len.clone(), cap),
                ),
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::binary(jsast::BinOp::UShr, len.clone(), jsast::num(0)),
                    len,
                ),
            )
        }
        NativeVecStorage::JsArray {
            mode: NativeVecArrayMode::Packed,
            ..
        } => {
            let buf = jsast::member(v_expr.clone(), "buf");
            let len = jsast::member(v_expr.clone(), "len");
            jsast::binary(
                jsast::BinOp::And,
                jsast::method_call(jsast::id("Array"), "isArray", vec![buf.clone()]),
                jsast::binary(jsast::BinOp::StrictEq, jsast::member(buf, "length"), len),
            )
        }
        NativeVecStorage::JsArray {
            mode: NativeVecArrayMode::Bare,
            ..
        } => jsast::method_call(jsast::id("Array"), "isArray", vec![v_expr.clone()]),
        NativeVecStorage::JsArray {
            mode: NativeVecArrayMode::Sparse,
            ..
        } => {
            let buf = jsast::member(v_expr.clone(), "buf");
            let len = jsast::member(v_expr.clone(), "len");
            jsast::binary(
                jsast::BinOp::And,
                jsast::method_call(jsast::id("Array"), "isArray", vec![buf.clone()]),
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, len.clone(), jsast::num(0)),
                    jsast::binary(jsast::BinOp::Le, len, jsast::member(buf, "length")),
                ),
            )
        }
        NativeVecStorage::Utf16Str => {
            let buf = jsast::member(v_expr.clone(), "buf");
            let len = jsast::member(v_expr.clone(), "len");
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, buf.clone()),
                    jsast::string("string"),
                ),
                jsast::binary(jsast::BinOp::StrictEq, jsast::member(buf, "length"), len),
            )
        }
        NativeVecStorage::Zst => {
            let len = jsast::member(v_expr.clone(), "len");
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::Ge, len.clone(), jsast::num(0)),
                jsast::binary(jsast::BinOp::Le, len, jsast::num(4_294_967_295.0)),
            )
        }
    };
    Some(dynamic_witness::js_shadow_abort_stmt(
        WitnessPass::NativeVec,
        detail,
        cond,
    ))
}

fn emit_native_vec_invariant_check(
    info: &NativeVecInfo,
    v_expr: &Expr,
    detail: &str,
) -> Option<Stmt> {
    emit_native_vec_invariant_check_storage(info.storage, v_expr, detail)
}

impl JsCx<'_> {
    /// Emits a dynamic shadow invariant check after `SetField` writes `Vec::len` (e.g. `set_len`
    /// inside `drain`/`retain`), returning `None` when disabled or when `base_ty` is not a
    /// `NativeVec`.
    pub(in super::super) fn emit_native_vec_set_len_check(
        &self,
        base: ValueId,
        base_ty: TypeId,
        v_expr: &Expr,
    ) -> Option<Stmt> {
        if !dynamic_witness::enabled() {
            return None;
        }
        let mut info = NativeVecInfo::from_vec_ty(self, base_ty)?;
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            let mut cur = base;
            let mut is_ta_u16 = self.utf16_chains.typed_array_u16_values.contains(&cur);
            for _ in 0..8 {
                if is_ta_u16 {
                    break;
                }
                match self.def_of(cur).map(|op| &op.kind) {
                    Some(
                        OpKind::Deref(next)
                        | OpKind::Copy(next)
                        | OpKind::Move(next)
                        | OpKind::Cast { v: next, .. },
                    ) => {
                        cur = *next;
                        is_ta_u16 = self.utf16_chains.typed_array_u16_values.contains(&cur);
                    }
                    _ => break,
                }
            }
            if is_ta_u16 {
                info.storage = NativeVecStorage::TypedArray(TypedArrayKind::U16);
            }
        }
        emit_native_vec_invariant_check(&info, v_expr, "set_len invariant violated")
    }
    /// Lowers `Vec::resize(&mut self, new_len, value)` on:
    /// - `Copy` primitive `Vec<T, Global>` (TypedArray numerics, `Utf16Str`, `bool`, `char`,
    ///   `i64`/`u64`, and primitive enums),
    /// - any `JsArray` `Vec<T, Global>` when `value` is a statically constant immutable
    ///   non-aliased fill value (e.g. `Option::<T>::None` under `NullNiche` / `ZeroNicheU32` /
    ///   `SentinelNiche`, or a unit enum / primitive constant), and
    /// - direct `Rc<T, Global>` / `Arc<T, Global>` (or `NullNiche` `Option<Rc/Arc>`) elements
    ///   across all `Rc`/`Arc` lowering modes (`rcfree`, `rc_counted`, and uncommitted
    ///   `RcInner`/`ArcInner`), preserving exact `k - 1` grow refcount bumps and exact `value` +
    ///   tail drops (including unwind semantics) when `new_len <= old_len`.
    pub(super) fn lower_native_vec_resize(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [v_v, _, _] = args else {
            return Ok(None);
        };
        let arg_ty = self.ty_of(*v_v)?;
        let Some(vec_ty) = value::pointee_of(self.table, arg_ty) else {
            return Ok(None);
        };
        if self.soa_vec_layout(vec_ty).is_some() {
            return Ok(None);
        }
        let Some(info) = NativeVecInfo::from_vec_ty_for_args(self, vec_ty, args) else {
            return Ok(None);
        };
        self.lower_native_vec_resize_with_info(&info, args)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles all NativeVecStorage variants (Utf16Str, TypedArray, packed/unpacked/bare JsArray) with exact grow/shrink/val drop semantics"
    )]
    pub(in super::super) fn lower_native_vec_resize_with_info(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        enum JsArrayResizeMode {
            CopyPrimitive,
            ConstImmutVal,
            FastCloneElem(FastVecCloneElem),
        }

        let [v_v, new_len_v, val_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let Some(elem_desc) = table.get(info.elem_ty) else {
            return Ok(None);
        };
        let mut js_mode: Option<JsArrayResizeMode> = None;
        let mut shrink_drop = VecElemDrop::Noop;
        let mut resize_fallback_callee: Option<String> = None;
        match info.storage {
            NativeVecStorage::Zst => return Ok(None),
            NativeVecStorage::Utf16Str | NativeVecStorage::TypedArray(_) => {}
            NativeVecStorage::JsArray {
                mode,
                tracked,
                needs_drop,
            } => {
                let packed = mode.is_packed();
                if self.is_const_immutable_vec_fill_val(*val_v, info.peeled_elem, tracked) {
                    js_mode = Some(JsArrayResizeMode::ConstImmutVal);
                } else {
                    let is_copy_prim = !tracked
                        && !needs_drop
                        && !elem_desc.js.is_indirect
                        && !elem_desc.js.needs_clone
                        && table.get(info.peeled_elem).is_some_and(|pdesc| {
                            table.is_primitive_enum(info.peeled_elem)
                                || matches!(
                                    table.enum_repr(info.peeled_elem),
                                    Some(EnumRepr::Specialized(
                                        SpecializedEnumRepr::ZeroNicheU32 { .. }
                                            | SpecializedEnumRepr::TaggedInt(_)
                                    ))
                                )
                                || matches!(
                                    pdesc.kind,
                                    TypeKind::Bool
                                        | TypeKind::Char
                                        | TypeKind::Float(_)
                                        | TypeKind::Integer { .. }
                                )
                        });
                    if is_copy_prim {
                        js_mode = Some(JsArrayResizeMode::CopyPrimitive);
                    } else if let Some(clone_kind) = self.classify_fast_vec_clone_elem(info) {
                        js_mode = Some(JsArrayResizeMode::FastCloneElem(clone_kind));
                    } else {
                        return Ok(None);
                    }
                }
                if needs_drop {
                    shrink_drop = self.resolve_vec_elem_drop(info);
                    if matches!(shrink_drop, VecElemDrop::Unavailable) {
                        if packed {
                            resize_fallback_callee =
                                self.resolve_direct_vec_resize_fallback_callee(args)?;
                        }
                        if resize_fallback_callee.is_none() {
                            return Ok(None);
                        }
                    }
                }
            }
        }

        // `resize` owns its fill value even when allocation fails before the first clone.
        let drop_on_unwind = match &shrink_drop {
            VecElemDrop::Active(action)
                if self.plans.track_panic_unwind
                    && matches!(&js_mode, Some(JsArrayResizeMode::FastCloneElem(_))) =>
            {
                Some(action)
            }
            _ => None,
        };
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_atom(&mut setup, v_expr).into_expr();
        let nl_expr = self.expr_of(*new_len_v)?;
        let nl = self.bind_atom(&mut setup, nl_expr).into_expr();
        let val_expr = self.expr_of(*val_v)?;
        let val = self.bind_atom(&mut setup, val_expr).into_expr();

        let (b_ol, ol) = self.temp(info.len_expr(v.clone()));
        setup.push(b_ol);

        match info.storage {
            NativeVecStorage::Zst => unreachable!("filtered above"),
            NativeVecStorage::Utf16Str => {
                let unit_str = self
                    .try_cse_u16_from_char_code(None, *val_v, &val, false)
                    .unwrap_or_else(|| {
                        jsast::method_call(jsast::id("String"), "fromCharCode", vec![val])
                    });
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(v.clone(), "buf"),
                        jsast::method_call(
                            unit_str,
                            "repeat",
                            vec![jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone())],
                        ),
                    )),
                ];
                let shrink_body = vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "slice",
                        vec![jsast::num(0), nl.clone()],
                    ),
                )];
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol.clone()),
                    grow_body,
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::Lt, nl.clone(), ol),
                        shrink_body,
                    )],
                ));
            }
            NativeVecStorage::TypedArray(kind) => {
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            kind.reserve_helper(),
                            vec![
                                v.clone(),
                                ol.clone(),
                                jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![val, ol.clone(), nl.clone()],
                    )),
                ];
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol),
                    grow_body,
                ));
            }
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                ..
            } => {
                let bare = mode.is_bare();
                // Packed-array `NativeVec` maintains `buf.length === len` on both grow and
                // shrink. Growing pushes elements rather than extending `.length` + `.fill(...)`,
                // which would permanently transition V8's `PACKED_*` elements kind to
                // `HOLEY_ELEMENTS`.
                let mode = js_mode.as_ref().expect("JsArray resize mode classified");
                let needs_drop_val = matches!(mode, JsArrayResizeMode::FastCloneElem(_));
                let overflow = if let Some(callee) = resize_fallback_callee
                    .as_ref()
                    .filter(|_| self.plans.track_panic_unwind && needs_drop_val)
                {
                    // ThinLTO may lack the element glue. Rust's resize landing pad owns the value.
                    jsast::expr_stmt(jsast::call(
                        jsast::id(callee.as_str()),
                        vec![v.clone(), nl.clone(), val.clone()],
                    ))
                } else {
                    self.wrap_unwind_elem_drop(
                        info,
                        &val,
                        drop_on_unwind,
                        jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![])),
                    )
                };
                let mut grow_body = vec![jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        nl.clone(),
                        jsast::num(info.max_elems as f64),
                    ),
                    vec![overflow],
                )];
                if let JsArrayResizeMode::FastCloneElem(clone_kind) = mode {
                    if !matches!(clone_kind, FastVecCloneElem::SliceOnly) {
                        let (b_ex, extra) = self.temp(jsast::binary(
                            jsast::BinOp::Sub,
                            jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                            jsast::num(1),
                        ));
                        let inc_stmts =
                            self.emit_rc_inc_by_for_elem(clone_kind, val.clone(), extra.clone());
                        if !inc_stmts.is_empty() {
                            grow_body.push(b_ex);
                            grow_body.push(jsast::if_(
                                jsast::binary(jsast::BinOp::Gt, extra, jsast::num(0)),
                                inc_stmts,
                            ));
                        }
                    }
                }
                let b = if bare {
                    v.clone()
                } else {
                    let (b_buf, b) = self.temp(jsast::member(v.clone(), "buf"));
                    grow_body.push(b_buf);
                    b
                };
                let (b_i, i_name) = self.temp_var(ol.clone());
                let i = jsast::id(i_name.clone());
                grow_body.push(b_i);
                grow_body.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, i, nl.clone()),
                    vec![
                        jsast::expr_stmt(jsast::method_call(b, "push", vec![val.clone()])),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(i_name),
                            jsast::num(1),
                        )),
                    ],
                ));
                if !bare {
                    grow_body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        nl.clone(),
                    ));
                }
                let non_grow_body = match &shrink_drop {
                    VecElemDrop::Noop => {
                        let mut shrink_stmts = vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(info.buf_expr(v.clone()), "length"),
                            nl.clone(),
                        )];
                        if !bare {
                            shrink_stmts.push(jsast::assign_stmt(
                                jsast::AssignTarget::member(v.clone(), "len"),
                                nl.clone(),
                            ));
                        }
                        vec![jsast::if_(
                            jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                            shrink_stmts,
                        )]
                    }
                    VecElemDrop::Active(action) => {
                        let Some(drop_body) =
                            self.emit_vec_truncate_drop_body(info, &v, &nl, &ol, action)
                        else {
                            return Ok(None);
                        };
                        let trunc_if = jsast::if_(
                            jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                            drop_body,
                        );
                        if !needs_drop_val {
                            vec![trunc_if]
                        } else {
                            let (drop_val_stmts, val_may_unwind) =
                                self.emit_standalone_elem_drop_stmts(info, &val, action);
                            let mut stmts = Vec::new();
                            if self.plans.track_panic_unwind && val_may_unwind {
                                stmts.push(self.wrap_unwind_elem_drop(
                                    info,
                                    &val,
                                    Some(action),
                                    trunc_if,
                                ));
                            } else {
                                stmts.push(trunc_if);
                            }
                            stmts.extend(drop_val_stmts);
                            stmts
                        }
                    }
                    VecElemDrop::Unavailable => {
                        let callee_name = resize_fallback_callee
                            .as_ref()
                            .expect("Unavailable filtered above");
                        if bare {
                            let (bd, dropped) =
                                self.temp(jsast::method_call(v.clone(), "slice", vec![nl.clone()]));
                            let shrink_arm = vec![
                                bd,
                                jsast::assign_stmt(
                                    jsast::AssignTarget::member(v.clone(), "length"),
                                    nl.clone(),
                                ),
                                jsast::expr_stmt(jsast::call(
                                    jsast::id(callee_name.as_str()),
                                    vec![dropped, jsast::num(0), val.clone()],
                                )),
                            ];
                            if needs_drop_val {
                                vec![jsast::if_else(
                                    jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                                    shrink_arm,
                                    vec![jsast::expr_stmt(jsast::call(
                                        jsast::id(callee_name.as_str()),
                                        vec![jsast::array(Vec::new()), jsast::num(0), val],
                                    ))],
                                )]
                            } else {
                                vec![jsast::if_(
                                    jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                                    shrink_arm,
                                )]
                            }
                        } else {
                            let (bd, dropped_buf) = self.temp(jsast::method_call(
                                jsast::member(v.clone(), "buf"),
                                "slice",
                                vec![nl.clone()],
                            ));
                            let dropped_vec = jsast::object_of(vec![
                                ("buf", dropped_buf),
                                (
                                    "len",
                                    jsast::binary(jsast::BinOp::Sub, ol.clone(), nl.clone()),
                                ),
                            ]);
                            let shrink_arm = vec![
                                bd,
                                jsast::assign_stmt(
                                    jsast::AssignTarget::member(
                                        jsast::member(v.clone(), "buf"),
                                        "length",
                                    ),
                                    nl.clone(),
                                ),
                                jsast::assign_stmt(
                                    jsast::AssignTarget::member(v.clone(), "len"),
                                    nl.clone(),
                                ),
                                jsast::expr_stmt(jsast::call(
                                    jsast::id(callee_name.as_str()),
                                    vec![dropped_vec, jsast::num(0), val.clone()],
                                )),
                            ];
                            if needs_drop_val {
                                let empty_box = jsast::object_of(vec![
                                    ("buf", jsast::array(Vec::new())),
                                    ("len", jsast::num(0)),
                                ]);
                                vec![jsast::if_else(
                                    jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                                    shrink_arm,
                                    vec![jsast::expr_stmt(jsast::call(
                                        jsast::id(callee_name.as_str()),
                                        vec![empty_box, jsast::num(0), val],
                                    ))],
                                )]
                            } else {
                                vec![jsast::if_(
                                    jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                                    shrink_arm,
                                )]
                            }
                        }
                    }
                };
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::Gt, nl, ol),
                    grow_body,
                    non_grow_body,
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "resize post-invariant violated")
                {
                    setup.push(chk);
                }
                return Ok(Some(Lowered::Done(setup)));
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let mode = js_mode.as_ref().expect("JsArray resize mode classified");
                let needs_drop_val = matches!(mode, JsArrayResizeMode::FastCloneElem(_));
                let mut grow_body = vec![jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        nl.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![self.wrap_unwind_elem_drop(
                        info,
                        &val,
                        drop_on_unwind,
                        jsast::expr_stmt(call_rt(
                            ShimHelper::NvReserveArr,
                            vec![
                                v.clone(),
                                ol.clone(),
                                jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        )),
                    )],
                )];
                if let JsArrayResizeMode::FastCloneElem(clone_kind) = mode {
                    if !matches!(clone_kind, FastVecCloneElem::SliceOnly) {
                        let (b_ex, extra) = self.temp(jsast::binary(
                            jsast::BinOp::Sub,
                            jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                            jsast::num(1),
                        ));
                        let inc_stmts =
                            self.emit_rc_inc_by_for_elem(clone_kind, val.clone(), extra.clone());
                        if !inc_stmts.is_empty() {
                            grow_body.push(b_ex);
                            grow_body.push(jsast::if_(
                                jsast::binary(jsast::BinOp::Gt, extra, jsast::num(0)),
                                inc_stmts,
                            ));
                        }
                    }
                }
                grow_body.push(jsast::expr_stmt(jsast::method_call(
                    jsast::member(v.clone(), "buf"),
                    "fill",
                    vec![val.clone(), ol.clone(), nl.clone()],
                )));
                match &shrink_drop {
                    VecElemDrop::Active(action) => {
                        let Some(drop_body) =
                            self.emit_vec_truncate_drop_body(info, &v, &nl, &ol, action)
                        else {
                            return Ok(None);
                        };
                        grow_body.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            nl.clone(),
                        ));
                        let trunc_if = jsast::if_(
                            jsast::binary(jsast::BinOp::Lt, nl.clone(), ol.clone()),
                            drop_body,
                        );
                        let non_grow_body = if !needs_drop_val {
                            vec![trunc_if]
                        } else {
                            let (drop_val_stmts, val_may_unwind) =
                                self.emit_standalone_elem_drop_stmts(info, &val, action);
                            let mut stmts = Vec::new();
                            if self.plans.track_panic_unwind && val_may_unwind {
                                stmts.push(self.wrap_unwind_elem_drop(
                                    info,
                                    &val,
                                    Some(action),
                                    trunc_if,
                                ));
                            } else {
                                stmts.push(trunc_if);
                            }
                            stmts.extend(drop_val_stmts);
                            stmts
                        };
                        setup.push(jsast::if_else(
                            jsast::binary(jsast::BinOp::Gt, nl, ol),
                            grow_body,
                            non_grow_body,
                        ));
                        if let Some(chk) = emit_native_vec_invariant_check(
                            info,
                            &v,
                            "resize post-invariant violated",
                        ) {
                            setup.push(chk);
                        }
                        return Ok(Some(Lowered::Done(setup)));
                    }
                    VecElemDrop::Noop => {
                        setup.push(jsast::if_(
                            jsast::binary(jsast::BinOp::Gt, nl.clone(), ol),
                            grow_body,
                        ));
                    }
                    VecElemDrop::Unavailable => unreachable!("filtered above"),
                }
            }
        }
        setup.push(jsast::assign_stmt(
            jsast::AssignTarget::member(v.clone(), "len"),
            nl,
        ));
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "resize post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    /// Converts a `[T; N]` TypedArray expression of known constant length `len > 0` into a fresh
    /// `PACKED_SMI_ELEMENTS` JS `Array` (bare `arr` or `{ buf, len }`) without `new Array(n)`.
    fn lower_ta_to_packed_js_array_vec(
        &mut self,
        src_expr: Expr,
        len: u64,
        bare: bool,
    ) -> Res<Option<Lowered>> {
        let mut setup = Vec::new();
        let src = self.bind_atom(&mut setup, src_expr).into_expr();
        if len <= 8 {
            let elems = (0..len)
                .map(|i| jsast::index(src.clone(), jsast::num(i as f64)))
                .collect();
            let arr = jsast::array(elems);
            let out = if bare {
                arr
            } else {
                jsast::object_of(vec![("buf", arr), ("len", jsast::num(len as f64))])
            };
            return Ok(Some(Lowered::Value(setup, out)));
        }
        let (b_nb, nb) = self.temp(jsast::array(Vec::new()));
        let (b_i, i_name) = self.temp_var(jsast::num(0));
        let i = jsast::id(i_name.clone());
        setup.push(b_nb);
        setup.push(b_i);
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, i.clone(), jsast::num(len as f64)),
            vec![
                jsast::expr_stmt(jsast::method_call(
                    nb.clone(),
                    "push",
                    vec![jsast::index(src, i)],
                )),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
            ],
        ));
        let out = if bare {
            nb
        } else {
            jsast::object_of(vec![("buf", nb), ("len", jsast::num(len as f64))])
        };
        Ok(Some(Lowered::Value(setup, out)))
    }

    /// Emits a catchable panic (`__rt.js_panic_error`) under `panic=unwind` or a non-catchable
    /// abort (`__rt.js_abort`) under `panic=abort`.
    fn vec_panic_stmt(&self, msg: Expr) -> jsast::Stmt {
        let helper = if self.plans.track_panic_unwind {
            ShimHelper::JsPanicError
        } else {
            ShimHelper::JsAbort
        };
        jsast::expr_stmt(call_rt(helper, vec![msg]))
    }

    /// Routes a cold `Vec::{remove, swap_remove, insert, split_off}` OOB panic through stdlib's
    /// `#[cold] #[inline(never)] fn assert_failed(index: usize, len: usize) -> !` helper when
    /// available in [`crate::lower::WholeProgramPlans::vec_oob_asserts`], preserving Rust's
    /// `#[panic_handler]`, `std::panic::set_hook`, `#[track_caller]` `Location`, and panic
    /// payload formatting with zero fast-path overhead.
    pub(in crate::lower::js) fn vec_oob_panic_stmt(
        &mut self,
        op: &Op,
        idx: Expr,
        len: Expr,
        fallback_msg: Expr,
    ) -> Res<jsast::Stmt> {
        if let OpKind::Call {
            callee: RCallee::Direct { item, link_name },
            track_caller,
            ..
        } = &op.kind
        {
            if let Some(&assert_id) = self.plans.vec_oob_asserts.get(item) {
                if let Some(entry) = self.plans.items.get(&assert_id) {
                    let abi_reshaped = self
                        .abi_plan()
                        .and_then(|abi| abi.call_signature(assert_id))
                        .is_some();
                    if !abi_reshaped {
                        let assert_callee = RCallee::Direct {
                            item: assert_id,
                            link_name: *link_name,
                        };
                        let loc_arg =
                            self.caller_location_argument(&assert_callee, 2, *track_caller)?;
                        if loc_arg.is_some() == entry.caller_location {
                            let callee_name = self
                                .call_retargets
                                .get(&assert_id)
                                .map_or(entry.name.as_str(), |n| n.as_str())
                                .to_owned();
                            let mut call_args = vec![idx, len];
                            if let Some(loc) = loc_arg {
                                call_args.push(loc);
                            }
                            return Ok(jsast::expr_stmt(jsast::call(
                                jsast::id(callee_name),
                                call_args,
                            )));
                        }
                    }
                }
            }
        }
        Ok(self.vec_panic_stmt(fallback_msg))
    }

    fn vec_oob_msg(prefix: &str, idx: Expr, mid: &str, len: Expr) -> Expr {
        let p1 = jsast::binary(jsast::BinOp::Add, jsast::string(prefix), idx);
        let p2 = jsast::binary(jsast::BinOp::Add, p1, jsast::string(mid));
        let p3 = jsast::binary(jsast::BinOp::Add, p2, len);
        jsast::binary(jsast::BinOp::Add, p3, jsast::string(")"))
    }

    fn write_arr_slot_stmt(buf: Expr, idx: Expr, val: Expr, tracked: bool) -> jsast::Stmt {
        if tracked {
            jsast::expr_stmt(call_rt(ShimHelper::NvBoxTrackSlot, vec![buf, idx, val]))
        } else {
            jsast::assign_stmt(jsast::AssignTarget::index(buf, idx), val)
        }
    }

    fn unpack_vec_slice_arg(
        &mut self,
        slice_v: ValueId,
        elem_ty: TypeId,
        setup: &mut Vec<jsast::Stmt>,
    ) -> Res<Option<(Expr, Expr, Expr, bool)>> {
        if self.bstr_enabled() {
            if let Some(bv) = self.byte_view(slice_v) {
                if !value::is_u8(self.table, elem_ty) {
                    return Ok(None);
                }
                return match bv {
                    crate::lower::js::ByteView::FullSlice { .. } => {
                        let s = self.hold_str_val(slice_v, setup)?;
                        let len = jsast::member(s.clone(), "length");
                        Ok(Some((s, jsast::num(0), len, true)))
                    }
                    crate::lower::js::ByteView::VarSlice { .. } => {
                        let (s, o, l) = self.extract_byte_view_var_slice(bv, slice_v, setup)?;
                        Ok(Some((s, o, l, true)))
                    }
                    crate::lower::js::ByteView::ThinPtr { .. } => Ok(None),
                };
            }
        }
        let slice_expr = self.expr_of(slice_v)?;
        let (sb, so, sl) = self.unpack_vec_slice_triple(slice_expr, setup);
        Ok(Some((sb, so, sl, false)))
    }

    fn read_vec_slice_elem(sb: Expr, so: Expr, idx: Expr, is_bstr_view: bool) -> Expr {
        let pos = match so {
            Expr::Num(0.0) => idx,
            other => jsast::binary(jsast::BinOp::Add, other, idx),
        };
        if is_bstr_view {
            jsast::method_call(sb, "charCodeAt", vec![pos])
        } else {
            jsast::index(sb, pos)
        }
    }

    fn unpack_vec_slice_triple(
        &mut self,
        slice_expr: Expr,
        setup: &mut Vec<jsast::Stmt>,
    ) -> (Expr, Expr, Expr) {
        if let Expr::Object(entries) = &slice_expr {
            let mut buf = None;
            let mut off = None;
            let mut len = None;
            for (k, v) in entries {
                if k == ptr::BUF {
                    buf = Some(v.clone());
                } else if k == ptr::OFF {
                    off = Some(v.clone());
                } else if k == ptr::LEN {
                    len = Some(v.clone());
                }
            }
            if let (Some(b), Some(o), Some(l)) = (buf, off, len) {
                return (b, o, l);
            }
        }
        let s = self.bind_temp_if_needed(slice_expr, setup);
        (
            ptr::slot_buf(s.clone()),
            ptr::slot_off(s.clone()),
            ptr::slot_len(s),
        )
    }

    /// Lowers natively-intercepted `Vec<T, Global>` methods (`VecClear`, `VecTruncate`,
    /// `VecRemove`, `VecSwapRemove`, `VecInsert`, `VecSplitOff`, `VecExtendFromSlice`,
    /// `VecClone`, `SliceToVec`) directly at the call site without invoking Rust `alloc::vec::Vec`
    /// fallback bodies (which call `as_mut_ptr`/`ptr::copy`/`set_len` and disqualify
    /// `packed_arr_vec_types`).
    pub(super) fn lower_native_vec_method_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let vec_ty = match operation {
            StandardOperation::SliceToVec | StandardOperation::VecFromElem => {
                let Some(res) = op.result else {
                    return Ok(None);
                };
                self.ty_of(res)?
            }
            _ => {
                let Some(&v0) = args.first() else {
                    return Ok(None);
                };
                let arg_ty = self.ty_of(v0)?;
                let Some(pt) = value::pointee_of(self.table, arg_ty) else {
                    return Ok(None);
                };
                pt
            }
        };
        let Some(info) = NativeVecInfo::from_vec_ty_for_op(self, vec_ty, op, args) else {
            return Ok(None);
        };
        if !matches!(
            operation,
            StandardOperation::VecLen | StandardOperation::VecIsEmpty
        ) && self.soa_vec_layout(vec_ty).is_some()
        {
            return Ok(None);
        }
        self.lower_native_vec_method_with_info(op, &info, operation, args)
    }

    pub(in super::super) fn lower_native_vec_method_with_info(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if matches!(
            operation,
            StandardOperation::VecLen | StandardOperation::VecIsEmpty
        ) {
            let [v_v] = args else {
                return Ok(None);
            };
            let v = self.expr_of(*v_v)?;
            let len_expr = info.len_expr(v);
            let res = if operation == StandardOperation::VecIsEmpty {
                jsast::binary(jsast::BinOp::StrictEq, len_expr, jsast::num(0))
            } else {
                len_expr
            };
            return Ok(Some(Lowered::value(res)));
        }
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            return Ok(None);
        }
        match operation {
            StandardOperation::VecShrinkToFit => self.lower_native_vec_shrink_to_fit(info, args),
            StandardOperation::VecClear => self.lower_native_vec_clear(op, info, args),
            StandardOperation::VecTruncate => self.lower_native_vec_truncate(op, info, args),
            StandardOperation::VecRemove => self.lower_native_vec_remove(op, info, args),
            StandardOperation::VecSwapRemove => self.lower_native_vec_swap_remove(op, info, args),
            StandardOperation::VecInsert => self.lower_native_vec_insert(op, info, args),
            StandardOperation::VecSplitOff => self.lower_native_vec_split_off(op, info, args),
            StandardOperation::VecExtendFromSlice => {
                self.lower_native_vec_extend_from_slice(info, args)
            }
            StandardOperation::VecAppend => self.lower_native_vec_append(info, args),
            StandardOperation::VecClone => self.lower_native_vec_clone(info, args),
            StandardOperation::VecFromElem => self.lower_native_vec_from_elem(info, args),
            StandardOperation::SliceToVec => self.lower_native_slice_to_vec(info, args),
            _ => Ok(None),
        }
    }

    fn lower_native_vec_shrink_to_fit(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let v_expr = self.expr_of(*v_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let mut setup = Vec::new();
                if dynamic_witness::enabled() {
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &v,
                        "shrink_to_fit post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                } else if !jsast::is_droppable(&v_expr) {
                    setup.push(jsast::expr_stmt(v_expr));
                }
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::TypedArray(kind) => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        l.clone(),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::NvShrinkTa,
                        vec![v.clone(), l, jsast::num(f64::from(kind.raw_tag()))],
                    ))],
                ));
                if let Some(chk) = emit_native_vec_invariant_check(
                    info,
                    &v,
                    "shrink_to_fit post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        l.clone(),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::NvShrinkArr,
                        vec![v.clone(), l, jsast::num(info.align as f64)],
                    ))],
                ));
                if let Some(chk) = emit_native_vec_invariant_check(
                    info,
                    &v,
                    "shrink_to_fit post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
        }
    }

    /// Coinductive iterative check proving that dropping `elem_ty` executes zero observable drop
    /// side effects under the active heap plan and committed `rcfree` types (including recursive
    /// tree/graph ADTs such as `Node { children: Vec<Node>, items: Vec<Rc<Item>> }` once `Rc<Item>`
    /// is committed to `rcfree`).
    fn elem_is_coinductively_drop_free(&self, elem_ty: TypeId) -> bool {
        if !super::super::host::needs_observable_drop(self, elem_ty) {
            return true;
        }
        let heap = self.heap();
        let no_vec_heap;
        let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
            no_vec_heap = heap.without_native_vec();
            &no_vec_heap
        } else {
            heap
        };
        let committed_rcfree = super::super::host::committed_rcfree_types(self);
        let table = self.table;
        let mut visited = std::collections::BTreeSet::new();
        let mut work = vec![elem_ty];
        while let Some(cur) = work.pop() {
            if !visited.insert(cur) {
                continue;
            }
            let Some(desc) = table.get(cur) else {
                return false;
            };
            if !desc.layout.needs_drop()
                || (!committed_rcfree.is_empty()
                    && (committed_rcfree.contains(&cur)
                        || committed_rcfree.contains(&table.peeled(cur))))
            {
                continue;
            }
            if desc.candidate() == RepresentationCandidate::String {
                if !effective_heap.native_string_enabled() {
                    return false;
                }
                continue;
            }
            if desc.candidate() == RepresentationCandidate::Vec {
                if desc.allocator() == AllocatorIdentity::Global
                    && effective_heap.is_native_vec_ty(table, cur)
                {
                    let TypeKind::Adt { args, .. } = &desc.kind else {
                        return false;
                    };
                    let Some(&inner) = args.first() else {
                        return false;
                    };
                    work.push(inner);
                    continue;
                }
                return false;
            }
            if desc.layout.has_own_drop() {
                return false;
            }
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    if elems.is_empty() {
                        return false;
                    }
                    work.extend(elems.iter().copied());
                }
                TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                    work.push(*element);
                }
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    if fields.is_empty() {
                        return false;
                    }
                    work.extend(fields.iter().map(|f| f.ty));
                }
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    if variants.iter().all(|v| v.fields.is_empty()) {
                        return false;
                    }
                    for v in variants {
                        work.extend(v.fields.iter().map(|f| f.ty));
                    }
                }
                TypeKind::Closure { upvars, .. } => {
                    if upvars.is_empty() {
                        return false;
                    }
                    work.extend(upvars.iter().copied());
                }
                _ => return false,
            }
        }
        true
    }

    /// Whether peeling `elem_ty` to `peeled_elem` preserves exact drop semantics (no own `Drop`
    /// impl and every sibling ZST field has `!needs_drop()`).
    fn is_drop_preserving_transparent_wrapper(&self, elem_ty: TypeId, peeled_elem: TypeId) -> bool {
        let mut cur = elem_ty;
        for _ in 0..16 {
            if cur == peeled_elem {
                return true;
            }
            let Some(desc) = self.table.get(cur) else {
                return false;
            };
            if desc.layout.has_own_drop() {
                return false;
            }
            let Some(trans) = desc.js.transparent else {
                return false;
            };
            if trans.ty == cur {
                return false;
            }
            match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    for (idx, f) in fields.iter().enumerate() {
                        if idx as u32 != trans.field.0
                            && self.table.get(f.ty).is_none_or(|d| d.layout.needs_drop())
                        {
                            return false;
                        }
                    }
                }
                TypeKind::Tuple(elems) => {
                    for (idx, &f_ty) in elems.iter().enumerate() {
                        if idx as u32 != trans.field.0
                            && self.table.get(f_ty).is_none_or(|d| d.layout.needs_drop())
                        {
                            return false;
                        }
                    }
                }
                _ => return false,
            }
            cur = trans.ty;
        }
        false
    }

    fn resolve_vec_elem_drop(&self, info: &NativeVecInfo) -> VecElemDrop {
        if info.drop_is_noop || self.elem_is_coinductively_drop_free(info.elem_ty) {
            return VecElemDrop::Noop;
        }
        if let Some(rc_drop) = self.classify_fast_vec_rc_drop_elem(info) {
            return VecElemDrop::Active(VecElemDropAction::InlineRc(rc_drop));
        }
        if let Some(native_rc_drop) = self.classify_fast_vec_native_rc_drop_elem(info) {
            return VecElemDrop::Active(VecElemDropAction::InlineNativeRc(native_rc_drop));
        }
        let glue = self.plans.drop_glue.get(&info.elem_ty).or_else(|| {
            (info.peeled_elem != info.elem_ty
                && self.is_drop_preserving_transparent_wrapper(info.elem_ty, info.peeled_elem))
            .then(|| self.plans.drop_glue.get(&info.peeled_elem))
            .flatten()
        });
        if let Some(glue) = glue {
            return if super::super::host::is_known_noop_drop_glue(self, glue) {
                VecElemDrop::Noop
            } else {
                VecElemDrop::Active(VecElemDropAction::Call(glue.clone()))
            };
        }
        // Fallback for `NullNiche` `Option<P>` when `drop_in_place::<Option<P>>` was inlined away
        // in MIR and only `drop_in_place::<P>` is present in `WholeProgramPlans::drop_glue`.
        if matches!(info.storage, NativeVecStorage::JsArray { .. })
            && !self.table.is_indirect(info.elem_ty)
        {
            if let Some(payload_ty) = self.null_niche_option_payload_ty(info.elem_ty) {
                if let Some(p_glue) = self.plans.drop_glue.get(&payload_ty) {
                    return if super::super::host::is_known_noop_drop_glue(self, p_glue) {
                        VecElemDrop::Noop
                    } else {
                        VecElemDrop::Active(VecElemDropAction::CallNullable {
                            glue: p_glue.clone(),
                            payload_indirect: self.table.is_indirect(payload_ty),
                        })
                    };
                }
            }
        }
        VecElemDrop::Unavailable
    }

    /// Returns `Some(payload_ty)` iff `ty` (unpeeled) is a `NullNiche` `core::option::Option<P>`
    /// with empty `None`, 1-field `Some(P)`, and no own `Drop` impl.
    fn null_niche_option_payload_ty(&self, ty: TypeId) -> Option<TypeId> {
        let desc = self.table.get(ty)?;
        if desc.boundary_kind() != BoundaryKind::Option
            || desc.layout.has_own_drop()
            || self.table.is_indirect(ty)
        {
            return None;
        }
        let EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        }) = self.table.enum_repr(ty)?
        else {
            return None;
        };
        let TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let none_v = variants.get(none_variant)?;
        let some_v = variants.get(some_variant)?;
        if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
            return None;
        }
        Some(some_v.fields.iter().next()?.ty)
    }

    fn classify_fast_vec_rc_drop_elem(&self, info: &NativeVecInfo) -> Option<FastVecRcDropElem> {
        if !matches!(info.storage, NativeVecStorage::JsArray { .. })
            || self.table.is_indirect(info.elem_ty)
        {
            return None;
        }
        if let Some(rc) = self.direct_committed_rc_drop_kind(info.elem_ty) {
            return Some(rc);
        }
        let payload_ty = self.null_niche_option_payload_ty(info.elem_ty)?;
        let mut rc = self.direct_committed_rc_drop_kind(payload_ty)?;
        rc.nullable = true;
        Some(rc)
    }

    fn direct_committed_rc_drop_kind(&self, ty: TypeId) -> Option<FastVecRcDropElem> {
        let rc_cell_ops = self.plans.repr.rc_cell_ops?;
        let desc = self.table.get(ty)?;
        if !matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) || self.table.is_indirect(ty)
        {
            return None;
        }
        let mut found: Option<FastVecRcDropElem> = None;
        let mut counted_meta: Option<(bool, bool)> = None;
        for (&item_id, entry) in self.plans.items {
            if self.call_retargets.contains_key(&item_id) {
                continue;
            }
            let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
                continue;
            };
            let rc_ty = match inline.op {
                StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString => entry.result,
                StandardOperation::RcTryUnwrap => entry.arguments.first().copied(),
                StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut => entry
                    .arguments
                    .first()
                    .and_then(|&arg| value::pointee_of(self.table, arg)),
                _ => None,
            };
            if rc_ty != Some(ty) {
                continue;
            }
            if !inline.rc_direct {
                return None;
            }
            let Some(crate::plan::rc_cell::RcPayloadKind::Counted {
                indirect,
                intrusive,
                detail,
                ..
            }) = inline.rc_payload.as_ref()
            else {
                return None;
            };
            if let Some(prev) = counted_meta {
                if prev != (*indirect, *intrusive) {
                    return None;
                }
            } else {
                counted_meta = Some((*indirect, *intrusive));
            }
            if inline.op == StandardOperation::RcDrop {
                let crate::plan::rc_cell::RcCountedDetail::Drop { elem_drop_glue } = detail else {
                    return None;
                };
                let live_glue = elem_drop_glue
                    .as_ref()
                    .filter(|g| !super::super::host::is_known_noop_drop_glue(self, g.as_str()))
                    .cloned();
                let next = FastVecRcDropElem {
                    nullable: false,
                    indirect: *indirect,
                    intrusive: *intrusive,
                    elem_drop_glue: live_glue,
                };
                if let Some(prev) = &found {
                    if prev != &next {
                        return None;
                    }
                } else {
                    found = Some(next);
                }
            }
        }
        if found.is_some() {
            return found;
        }
        // Fallback when `ty` is committed to direct `rc_counted` (e.g. via `RcNew`/`RcStrongCount`)
        // but `RcDrop` was absent from `rc_cell_ops` (e.g. `ManuallyDrop<Vec<Rc<T>>>`): synthesize
        // the identical inline `$rc` decrement from `payload_ty`'s drop glue.
        let (indirect, intrusive) = counted_meta?;
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return None;
        };
        let &payload_ty = args.first()?;
        let elem_drop_glue = if self.elem_is_coinductively_drop_free(payload_ty) {
            None
        } else {
            let glue = self.plans.drop_glue.get(&payload_ty)?;
            (!super::super::host::is_known_noop_drop_glue(self, glue))
                .then(|| crate::item::JsName::new(glue.clone()))
        };
        Some(FastVecRcDropElem {
            nullable: false,
            indirect,
            intrusive,
            elem_drop_glue,
        })
    }

    fn emit_inline_rc_drop_stmts(&mut self, rc: &FastVecRcDropElem, val_expr: Expr) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let e_id = self.bind_temp_if_needed(val_expr, &mut stmts);
        let dec_stmt = if let Some(glue) = &rc.elem_drop_glue {
            let payload_arg =
                crate::plan::rc_cell::rc_counted_ref_to_v(rc.indirect, rc.intrusive, e_id.clone());
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    crate::plan::rc_cell::rc_counted_dec_expr(e_id.clone()),
                    jsast::num(0),
                ),
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id(glue.as_str()),
                    vec![payload_arg],
                ))],
            )
        } else {
            jsast::expr_stmt(crate::plan::rc_cell::rc_counted_dec_expr(e_id.clone()))
        };
        if rc.nullable {
            stmts.push(jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, e_id, jsast::null()),
                vec![dec_stmt],
            ));
        } else {
            stmts.push(dec_stmt);
        }
        stmts
    }

    fn classify_fast_vec_native_rc_drop_elem(
        &self,
        info: &NativeVecInfo,
    ) -> Option<FastVecNativeRcDropElem> {
        if !self.heap().native_rc_enabled()
            || !matches!(info.storage, NativeVecStorage::JsArray { .. })
            || self.table.is_indirect(info.elem_ty)
        {
            return None;
        }
        if let Some(kind) = self.direct_native_rc_drop_kind(info.elem_ty) {
            return Some(FastVecNativeRcDropElem {
                nullable: false,
                kind,
            });
        }
        let payload_ty = self.null_niche_option_payload_ty(info.elem_ty)?;
        let kind = self.direct_native_rc_drop_kind(payload_ty)?;
        Some(FastVecNativeRcDropElem {
            nullable: true,
            kind,
        })
    }

    fn direct_native_rc_drop_kind(&self, ty: TypeId) -> Option<FastVecNativeRcDropKind> {
        use super::native_rc::{
            classify_native_rc_pointee, is_rc_cell_committed, resolve_native_rc_drop_glue,
            NativeRcDropGlue, NativeRcPointee,
        };
        if self.table.is_indirect(ty) {
            return None;
        }
        if self.heap().is_native_weak_ty(self.table, ty) {
            let pt = self.heap().native_rc_or_weak_pointee(self.table, ty)?;
            let pointee =
                classify_native_rc_pointee(self.table, self.interns, self.utf16_str_enabled(), pt)?;
            return Some(FastVecNativeRcDropKind::Weak {
                fat: pointee.is_fat(),
            });
        }
        if !self.heap().is_native_rc_ty(self.table, ty)
            || is_rc_cell_committed(self.table, self.plans, ty)
        {
            return None;
        }
        let pt = self.heap().native_rc_or_weak_pointee(self.table, ty)?;
        let pointee =
            classify_native_rc_pointee(self.table, self.interns, self.utf16_str_enabled(), pt)?;
        match pointee {
            NativeRcPointee::Str => Some(FastVecNativeRcDropKind::RcDropFree { fat: true }),
            NativeRcPointee::Sized {
                ty: p_ty, indirect, ..
            } => match resolve_native_rc_drop_glue(self.table, self.plans, p_ty) {
                NativeRcDropGlue::Noop => Some(FastVecNativeRcDropKind::RcDropFree { fat: false }),
                NativeRcDropGlue::Call(glue) => Some(FastVecNativeRcDropKind::RcSizedDrop {
                    indirect,
                    elem_drop_glue: crate::item::JsName::new(glue),
                }),
                NativeRcDropGlue::Unavailable => None,
            },
            NativeRcPointee::Slice { elem_ty, .. } => {
                match resolve_native_rc_drop_glue(self.table, self.plans, elem_ty) {
                    NativeRcDropGlue::Noop => {
                        Some(FastVecNativeRcDropKind::RcDropFree { fat: true })
                    }
                    NativeRcDropGlue::Call(_) | NativeRcDropGlue::Unavailable => None,
                }
            }
            NativeRcPointee::Dyn => Some(FastVecNativeRcDropKind::RcDyn),
        }
    }

    fn emit_inline_native_rc_drop_stmts(
        &mut self,
        rc: &FastVecNativeRcDropElem,
        val_expr: Expr,
    ) -> Vec<Stmt> {
        use super::native_rc::{
            emit_native_weak_drop_stmts, native_rc_cell_dec_strong, native_rc_cell_dec_weak,
            VTABLE_DIRECT_FLAG,
        };
        let mut stmts = Vec::new();
        let e_id = self.bind_temp_if_needed(val_expr, &mut stmts);
        let release_cell = |c: &Expr| -> Vec<Stmt> {
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(c.clone(), "$v"),
                    jsast::undefined(),
                ),
                jsast::expr_stmt(native_rc_cell_dec_weak(c.clone())),
            ]
        };
        let mut inner = Vec::new();
        match &rc.kind {
            FastVecNativeRcDropKind::Weak { fat } => {
                let c_id = if *fat {
                    let (bc, cid) = self.temp(jsast::member(e_id.clone(), ptr::PTR));
                    inner.push(bc);
                    cid
                } else {
                    e_id.clone()
                };
                inner.extend(emit_native_weak_drop_stmts(c_id));
            }
            FastVecNativeRcDropKind::RcDropFree { fat } => {
                let fat_cell = if *fat {
                    let (bc, cid) = self.temp(jsast::member(e_id.clone(), ptr::PTR));
                    inner.push(bc);
                    Some(cid)
                } else {
                    None
                };
                let c_id = fat_cell.as_ref().unwrap_or(&e_id);
                inner.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        native_rc_cell_dec_strong(c_id.clone()),
                        jsast::num(0),
                    ),
                    release_cell(c_id),
                ));
            }
            FastVecNativeRcDropKind::RcSizedDrop {
                indirect,
                elem_drop_glue,
            } => {
                let arg = if *indirect {
                    jsast::member(e_id.clone(), "$v")
                } else {
                    ptr::slot(e_id.clone(), jsast::string("$v"))
                };
                let drop_stmt =
                    jsast::expr_stmt(jsast::call(jsast::id(elem_drop_glue.as_str()), vec![arg]));
                let mut zero_body = Vec::new();
                if self.plans.track_panic_unwind {
                    let err_name = self.alloc_temp();
                    let err_id = jsast::id(err_name.clone());
                    let mut handler = release_cell(&e_id);
                    handler.push(jsast::throw(err_id));
                    zero_body.push(Stmt::TryCatch {
                        body: vec![drop_stmt],
                        binding: err_name,
                        handler,
                    });
                    zero_body.extend(release_cell(&e_id));
                } else {
                    zero_body.push(drop_stmt);
                    zero_body.extend(release_cell(&e_id));
                }
                inner.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        native_rc_cell_dec_strong(e_id.clone()),
                        jsast::num(0),
                    ),
                    zero_body,
                ));
            }
            FastVecNativeRcDropKind::RcDyn => {
                let (bc, c_id) = self.temp(jsast::member(e_id.clone(), ptr::PTR));
                inner.push(bc);
                let (bm, m_id) = self.temp(jsast::member(e_id.clone(), ptr::META));
                let (bd, d_id) = self.temp(jsast::index(
                    m_id.clone(),
                    jsast::num(super::VTABLE_DROP_SLOT),
                ));
                let receiver = jsast::cond(
                    jsast::member(m_id, VTABLE_DIRECT_FLAG),
                    ptr::slot(c_id.clone(), jsast::string("$v")),
                    jsast::member(c_id.clone(), "$v"),
                );
                let call_drop = vec![
                    bm,
                    bd,
                    jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, d_id.clone(), jsast::null()),
                        vec![jsast::expr_stmt(jsast::call(d_id, vec![receiver]))],
                    ),
                ];
                let mut zero_body = Vec::new();
                if self.plans.track_panic_unwind {
                    let err_name = self.alloc_temp();
                    let err_id = jsast::id(err_name.clone());
                    let mut handler = release_cell(&c_id);
                    handler.push(jsast::throw(err_id));
                    zero_body.push(Stmt::TryCatch {
                        body: call_drop,
                        binding: err_name,
                        handler,
                    });
                    zero_body.extend(release_cell(&c_id));
                } else {
                    zero_body.extend(call_drop);
                    zero_body.extend(release_cell(&c_id));
                }
                inner.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        native_rc_cell_dec_strong(c_id),
                        jsast::num(0),
                    ),
                    zero_body,
                ));
            }
        }
        if rc.nullable {
            stmts.push(jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, e_id, jsast::null()),
                inner,
            ));
        } else {
            stmts.extend(inner);
        }
        stmts
    }

    /// Emits a `Vec::clear` / `Vec::truncate` drop loop over `[start_idx, old_len)` that sets
    /// `v.len = start_idx` BEFORE dropping elements, runs element drops in forward Rust order,
    /// clears/shrinks backing storage, and preserves Rust's exact `SliceDropGuard` unwind &
    /// double-panic-abort semantics under `track_panic_unwind`.
    fn emit_vec_truncate_drop_body(
        &mut self,
        info: &NativeVecInfo,
        v: &Expr,
        start_idx: &Expr,
        old_len: &Expr,
        action: &VecElemDropAction,
    ) -> Option<Vec<Stmt>> {
        let is_zst = match info.storage {
            NativeVecStorage::Zst => true,
            NativeVecStorage::JsArray { .. } => false,
            NativeVecStorage::TypedArray(_) | NativeVecStorage::Utf16Str => return None,
        };
        let packed_arr = info.storage.is_packed_array();
        let bare_arr = info.is_bare();
        let elem_indirect = !is_zst && self.table.is_indirect(info.elem_ty);
        let elem_may_unwind = match action {
            VecElemDropAction::Call(_) | VecElemDropAction::CallNullable { .. } => true,
            VecElemDropAction::InlineRc(rc) => rc.elem_drop_glue.is_some(),
            VecElemDropAction::InlineNativeRc(rc) => rc.may_unwind(),
        };

        let mut body = Vec::new();
        let (buf_opt, loop_start, loop_end, shrink_after_loop) = if is_zst {
            // Update `v.len` BEFORE dropping elements so `Vec`'s own drop never double-drops on unwind.
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::member(v.clone(), "len"),
                start_idx.clone(),
            ));
            (None, start_idx.clone(), old_len.clone(), false)
        } else if bare_arr {
            if self.plans.track_panic_unwind && elem_may_unwind {
                // On a bare array, shrinking `v.length = start_idx` truncates `v` in place.
                // Snapshot the dropped tail BEFORE shrinking so unwind never double-drops and
                // reentrant observers immediately see the truncated array.
                let (bd, dropped) = self.temp(jsast::method_call(
                    v.clone(),
                    "slice",
                    vec![start_idx.clone()],
                ));
                body.push(bd);
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "length"),
                    start_idx.clone(),
                ));
                let end = jsast::member(dropped.clone(), "length");
                (Some(dropped), jsast::num(0), end, false)
            } else {
                (Some(v.clone()), start_idx.clone(), old_len.clone(), true)
            }
        } else {
            let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
            body.push(bb);
            // Update `v.len` BEFORE dropping elements so `Vec`'s own drop never double-drops on unwind.
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::member(v.clone(), "len"),
                start_idx.clone(),
            ));
            (Some(b), start_idx.clone(), old_len.clone(), packed_arr)
        };

        let (bi, i_name) = self.temp_var(loop_start);
        let i = jsast::id(i_name.clone());
        body.push(bi);

        let emit_drop_elem = |cx: &mut Self, idx_expr: Expr| -> Vec<Stmt> {
            match action {
                VecElemDropAction::Call(dg) => {
                    let arg = match &buf_opt {
                        None => jsast::undefined(),
                        Some(b) if elem_indirect => jsast::index(b.clone(), idx_expr),
                        Some(b) => ptr::slot(b.clone(), idx_expr),
                    };
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(dg.as_str()),
                        vec![arg],
                    ))]
                }
                VecElemDropAction::CallNullable {
                    glue,
                    payload_indirect,
                } => {
                    let b = buf_opt
                        .as_ref()
                        .expect("CallNullable requires JsArray buffer");
                    let (be, e_id) = cx.temp(jsast::index(b.clone(), idx_expr.clone()));
                    let arg = if *payload_indirect {
                        e_id.clone()
                    } else {
                        ptr::slot(b.clone(), idx_expr)
                    };
                    vec![
                        be,
                        jsast::if_(
                            jsast::binary(jsast::BinOp::StrictNe, e_id, jsast::null()),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id(glue.as_str()),
                                vec![arg],
                            ))],
                        ),
                    ]
                }
                VecElemDropAction::InlineRc(rc) => {
                    let b = buf_opt.as_ref().expect("InlineRc requires JsArray buffer");
                    cx.emit_inline_rc_drop_stmts(rc, jsast::index(b.clone(), idx_expr))
                }
                VecElemDropAction::InlineNativeRc(rc) => {
                    let b = buf_opt
                        .as_ref()
                        .expect("InlineNativeRc requires JsArray buffer");
                    cx.emit_inline_native_rc_drop_stmts(rc, jsast::index(b.clone(), idx_expr))
                }
            }
        };

        if !self.plans.track_panic_unwind || !elem_may_unwind {
            let mut loop_body = emit_drop_elem(self, i.clone());
            // Do NOT overwrite vacated slots with `undefined` when `!packed_arr`: non-packed
            // Vecs may have spare capacity observed via `as_ptr`/`as_mut_ptr`/`set_len` (e.g.
            // `zeroize` clearing after zeroing elements and then restoring `len`), and Rust's
            // `Vec::clear`/`truncate` only drop elements in place without clobbering spare slots.
            loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident(i_name),
                jsast::num(1),
            )));
            body.push(jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i, loop_end),
                loop_body,
            ));
            if let Some(b) = buf_opt {
                if shrink_after_loop {
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(b, "length"),
                        start_idx.clone(),
                    ));
                }
            }
        } else {
            let (berr, err_name) = self.temp_var(jsast::undefined());
            let err_id = jsast::id(err_name.clone());
            let (bpan, pan_name) = self.temp_var(Expr::Bool(false));
            let pan_id = jsast::id(pan_name.clone());
            body.push(berr);
            body.push(bpan);

            let (bk, k) = self.temp(i.clone());
            let catch_name = self.alloc_temp();
            let catch_id = jsast::id(catch_name.clone());
            let drop_stmts = emit_drop_elem(self, k);
            let loop_body = vec![
                bk,
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
                Stmt::TryCatch {
                    body: drop_stmts,
                    binding: catch_name,
                    handler: vec![
                        jsast::if_(
                            call_rt(ShimHelper::IsAbort, vec![catch_id.clone()]),
                            vec![jsast::throw(catch_id.clone())],
                        ),
                        jsast::if_(
                            pan_id.clone(),
                            vec![jsast::expr_stmt(call_rt(
                                ShimHelper::JsAbort,
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        ),
                        jsast::expr_stmt(call_rt(ShimHelper::UnwindEnter, vec![catch_id.clone()])),
                        jsast::assign_stmt(jsast::AssignTarget::ident(err_name), catch_id),
                        jsast::assign_stmt(jsast::AssignTarget::ident(pan_name), Expr::Bool(true)),
                    ],
                },
            ];
            body.push(jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i, loop_end),
                loop_body,
            ));
            if let Some(b) = buf_opt {
                if shrink_after_loop {
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(b, "length"),
                        start_idx.clone(),
                    ));
                }
            }
            body.push(jsast::if_(
                pan_id,
                vec![
                    jsast::expr_stmt(call_rt(ShimHelper::UnwindExit, vec![err_id.clone()])),
                    jsast::throw(err_id),
                ],
            ));
        }
        Some(body)
    }

    /// Resolves the direct unflattened callee JS name for a non-`#[track_caller]` `Vec` fallback
    /// call (`Vec::clear`, `Vec::truncate`, `Vec::resize`), failing closed if the callee was
    /// rewritten to a multi-lane ABI signature.
    fn resolve_direct_vec_fallback_callee(&self, op: &Op) -> Res<Option<String>> {
        let OpKind::Call {
            callee: RCallee::Direct { item, link_name },
            track_caller,
            ..
        } = &op.kind
        else {
            return Ok(None);
        };
        if track_caller.is_tracked() {
            return Ok(None);
        }
        if self
            .abi_plan()
            .and_then(|abi| abi.call_signature(*item))
            .is_some()
        {
            return Ok(None);
        }
        let callee_name = self
            .call_retargets
            .get(item)
            .map(|name| name.as_str().to_owned())
            .map(Ok)
            .unwrap_or_else(|| self.link_name(*link_name))?;
        Ok(Some(callee_name))
    }

    /// Locates the direct unflattened `Vec::resize` callee in `self.func` matching `args` so
    /// `packed`/`bare` `Vec::resize` can snapshot-drop on ThinLTO scoped-index partitions where
    /// `WholeProgramPlans::drop_glue` is unpopulated.
    fn resolve_direct_vec_resize_fallback_callee(&self, args: &[ValueId]) -> Res<Option<String>> {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    args: call_args,
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::VecResize,
                        ),
                    ..
                } = &op.kind
                {
                    if call_args.as_slice() == args {
                        return self.resolve_direct_vec_fallback_callee(op);
                    }
                }
            }
        }
        Ok(None)
    }

    /// Resolves the direct unflattened `Vec::insert` callee (plus optional `#[track_caller]`
    /// location argument) so a bare-array `Vec::insert` under `panic=unwind` with
    /// `VecElemDrop::Unavailable` can delegate the bounds and capacity panic paths to Rust's
    /// unwind pad without ever mutating the bare array.
    fn resolve_direct_vec_insert_fallback_callee(
        &mut self,
        op: &Op,
        arg_count: usize,
    ) -> Res<Option<(String, Option<Expr>)>> {
        let OpKind::Call {
            callee,
            track_caller,
            ..
        } = &op.kind
        else {
            return Ok(None);
        };
        let RCallee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        if self
            .abi_plan()
            .and_then(|abi| abi.call_signature(*item))
            .is_some()
        {
            return Ok(None);
        }
        let callee_name = self
            .call_retargets
            .get(item)
            .map(|name| name.as_str().to_owned())
            .map(Ok)
            .unwrap_or_else(|| self.link_name(*link_name))?;
        let loc_arg = self.caller_location_argument(callee, arg_count, *track_caller)?;
        Ok(Some((callee_name, loc_arg)))
    }

    /// Fallback for `packed_arr_vec` `VecClear`/`VecTruncate` when `self.plans.drop_glue` lacks
    /// `elem_ty` (e.g. ThinLTO scoped index without host calls): delegates to the original Rust
    /// `Vec::clear`/`Vec::truncate` callee and restores `v.buf.length = v.len` on both normal
    /// return and unwind so the packed-array invariant is never violated.
    fn lower_packed_vec_clear_or_truncate_fallback(
        &mut self,
        op: &Op,
        v: Expr,
        extra_arg: Option<Expr>,
    ) -> Res<Option<Lowered>> {
        let Some(callee_name) = self.resolve_direct_vec_fallback_callee(op)? else {
            return Ok(None);
        };
        let mut call_args = vec![v.clone()];
        if let Some(arg) = extra_arg {
            call_args.push(arg);
        }
        let call_stmt = jsast::expr_stmt(jsast::call(jsast::id(callee_name), call_args));
        let shrink_stmt = jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::member(v.clone(), "buf"), "length"),
            jsast::member(v, "len"),
        );
        if self.plans.track_panic_unwind {
            let catch_name = self.alloc_temp();
            let catch_id = jsast::id(catch_name.clone());
            Ok(Some(Lowered::Done(vec![
                Stmt::TryCatch {
                    body: vec![call_stmt],
                    binding: catch_name,
                    handler: vec![shrink_stmt.clone(), jsast::throw(catch_id)],
                },
                shrink_stmt,
            ])))
        } else {
            Ok(Some(Lowered::Done(vec![call_stmt, shrink_stmt])))
        }
    }

    fn lower_native_vec_clear(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        match self.resolve_vec_elem_drop(info) {
            VecElemDrop::Noop => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                match info.storage {
                    NativeVecStorage::Zst | NativeVecStorage::TypedArray(_) => {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            jsast::num(0),
                        ));
                    }
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Bare,
                        ..
                    } => {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "length"),
                            jsast::num(0),
                        ));
                    }
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed,
                        ..
                    } => {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(jsast::member(v.clone(), "buf"), "length"),
                            jsast::num(0),
                        ));
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            jsast::num(0),
                        ));
                    }
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Sparse,
                        ..
                    } => {
                        // Preserve `v.buf.length === capacity()` and spare-capacity slot values
                        // (`as_ptr`/`set_len` may observe them); O(1) matches Rust `Vec::clear`.
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            jsast::num(0),
                        ));
                    }
                    NativeVecStorage::Utf16Str => unreachable!("filtered above"),
                }
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "clear post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            VecElemDrop::Active(action) => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let (bl, l) = self.temp(info.len_expr(v.clone()));
                setup.push(bl);
                let Some(body) =
                    self.emit_vec_truncate_drop_body(info, &v, &jsast::num(0), &l, &action)
                else {
                    return Ok(None);
                };
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, l, jsast::num(0)),
                    body,
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "clear post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            VecElemDrop::Unavailable => {
                if matches!(
                    info.storage,
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Bare,
                        ..
                    }
                ) {
                    let Some(callee_name) = self.resolve_direct_vec_fallback_callee(op)? else {
                        return Ok(None);
                    };
                    let mut setup = Vec::new();
                    let v_expr = self.expr_of(*v_v)?;
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    // Snapshot and empty the bare array BEFORE calling Rust's `Vec::clear` on the
                    // throwaway snapshot: `Vec::clear` runs `drop_in_place(dropped.as_mut_slice())`
                    // with exact unwind semantics while any `dropped.len = 0` write stays on the
                    // discarded copy, leaving `v` as a clean bare `[]`.
                    let (bd, dropped) =
                        self.temp(jsast::method_call(v.clone(), "slice", Vec::new()));
                    setup.push(jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::member(v.clone(), "length"),
                            jsast::num(0),
                        ),
                        vec![
                            bd,
                            jsast::assign_stmt(
                                jsast::AssignTarget::member(v.clone(), "length"),
                                jsast::num(0),
                            ),
                            jsast::expr_stmt(jsast::call(jsast::id(callee_name), vec![dropped])),
                        ],
                    ));
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, &v, "clear post-invariant violated")
                    {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                if matches!(
                    info.storage,
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed,
                        ..
                    }
                ) {
                    let mut setup = Vec::new();
                    let v_expr = self.expr_of(*v_v)?;
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    let Some(Lowered::Done(mut stmts)) =
                        self.lower_packed_vec_clear_or_truncate_fallback(op, v.clone(), None)?
                    else {
                        return Ok(None);
                    };
                    setup.append(&mut stmts);
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, &v, "clear post-invariant violated")
                    {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                Ok(None)
            }
        }
    }

    fn lower_native_vec_truncate(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, n_v] = args else {
            return Ok(None);
        };
        match self.resolve_vec_elem_drop(info) {
            VecElemDrop::Noop => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let n_expr = self.expr_of(*n_v)?;
                let n = self.bind_atom(&mut setup, n_expr).into_expr();
                let (bl, l) = self.temp(info.len_expr(v.clone()));
                setup.push(bl);
                let body = match info.storage {
                    NativeVecStorage::Zst | NativeVecStorage::TypedArray(_) => {
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            n.clone(),
                        )]
                    }
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Bare,
                        ..
                    } => vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "length"),
                        n.clone(),
                    )],
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed,
                        ..
                    } => vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(jsast::member(v.clone(), "buf"), "length"),
                            n.clone(),
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            n.clone(),
                        ),
                    ],
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Sparse,
                        ..
                    } => {
                        // Preserve `v.buf.length === capacity()` and spare-capacity slot values;
                        // O(1) matches Rust `Vec::truncate` on drop-free elements.
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "len"),
                            n.clone(),
                        )]
                    }
                    NativeVecStorage::Utf16Str => unreachable!("filtered above"),
                };
                setup.push(jsast::if_(jsast::binary(jsast::BinOp::Lt, n, l), body));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "truncate post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            VecElemDrop::Active(action) => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let n_expr = self.expr_of(*n_v)?;
                let n = self.bind_atom(&mut setup, n_expr).into_expr();
                let (bl, l) = self.temp(info.len_expr(v.clone()));
                setup.push(bl);
                let Some(body) = self.emit_vec_truncate_drop_body(info, &v, &n, &l, &action) else {
                    return Ok(None);
                };
                setup.push(jsast::if_(jsast::binary(jsast::BinOp::Lt, n, l), body));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "truncate post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            VecElemDrop::Unavailable => {
                if matches!(
                    info.storage,
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Bare,
                        ..
                    }
                ) {
                    let Some(callee_name) = self.resolve_direct_vec_fallback_callee(op)? else {
                        return Ok(None);
                    };
                    let mut setup = Vec::new();
                    let v_expr = self.expr_of(*v_v)?;
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    let n_expr = self.expr_of(*n_v)?;
                    let n = self.bind_atom(&mut setup, n_expr).into_expr();
                    let (bd, dropped) =
                        self.temp(jsast::method_call(v.clone(), "slice", vec![n.clone()]));
                    setup.push(jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Lt,
                            n.clone(),
                            jsast::member(v.clone(), "length"),
                        ),
                        vec![
                            bd,
                            jsast::assign_stmt(jsast::AssignTarget::member(v.clone(), "length"), n),
                            jsast::expr_stmt(jsast::call(
                                jsast::id(callee_name),
                                vec![dropped, jsast::num(0)],
                            )),
                        ],
                    ));
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &v,
                        "truncate post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                if matches!(
                    info.storage,
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed,
                        ..
                    }
                ) {
                    let mut setup = Vec::new();
                    let v_expr = self.expr_of(*v_v)?;
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    let n_expr = self.expr_of(*n_v)?;
                    let n = self.bind_atom(&mut setup, n_expr).into_expr();
                    let Some(Lowered::Done(mut stmts)) =
                        self.lower_packed_vec_clear_or_truncate_fallback(op, v.clone(), Some(n))?
                    else {
                        return Ok(None);
                    };
                    setup.append(&mut stmts);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &v,
                        "truncate post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                Ok(None)
            }
        }
    }

    fn lower_native_vec_remove(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, idx_v] = args else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let idx_expr = self.expr_of(*idx_v)?;
        let idx = self.bind_atom(&mut setup, idx_expr).into_expr();
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        let oob_stmt = self.vec_oob_panic_stmt(
            op,
            idx.clone(),
            l.clone(),
            Self::vec_oob_msg(
                "removal index (is ",
                idx.clone(),
                ") should be < len (is ",
                l.clone(),
            ),
        )?;
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Ge, idx.clone(), l.clone()),
            vec![oob_stmt],
        ));
        let (bnl, nl) = self.temp(jsast::binary(jsast::BinOp::Sub, l.clone(), jsast::num(1)));
        setup.push(bnl);
        let res = match info.storage {
            NativeVecStorage::Zst => {
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                value::zero_value_for_heap(
                    self.table,
                    self.interns,
                    info.elem_ty,
                    self.heap().native_string_enabled(),
                    self.heap().native_vec_enabled(),
                )
                .unwrap_or_else(jsast::undefined)
            }
            NativeVecStorage::TypedArray(_) => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), nl.clone()),
                    vec![jsast::expr_stmt(jsast::method_call(
                        b,
                        "copyWithin",
                        vec![
                            idx.clone(),
                            jsast::binary(jsast::BinOp::Add, idx, jsast::num(1)),
                            l,
                        ],
                    ))],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                elem
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                tracked: false,
                ..
            } => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), nl.clone()),
                    vec![jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "copyWithin",
                        vec![
                            idx.clone(),
                            jsast::binary(jsast::BinOp::Add, idx, jsast::num(1)),
                            l,
                        ],
                    ))],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(b, nl.clone()),
                    jsast::undefined(),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                elem
            }
            NativeVecStorage::JsArray { mode, tracked, .. } => {
                let packed = mode.is_packed();
                let bare = mode.is_bare();
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    b
                };
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                let (bi, i_name) = self.temp_var(idx);
                let i = jsast::id(i_name.clone());
                setup.push(bi);
                let next_val = jsast::index(
                    b.clone(),
                    jsast::binary(jsast::BinOp::Add, i.clone(), jsast::num(1)),
                );
                setup.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, i.clone(), nl.clone()),
                    vec![
                        Self::write_arr_slot_stmt(b.clone(), i, next_val, tracked),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(i_name),
                            jsast::num(1),
                        )),
                    ],
                ));
                if packed {
                    setup.push(jsast::expr_stmt(jsast::method_call(b, "pop", Vec::new())));
                } else {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(b, nl.clone()),
                        jsast::undefined(),
                    ));
                }
                if !bare {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        nl,
                    ));
                }
                elem
            }
            NativeVecStorage::Utf16Str => unreachable!("filtered above"),
        };
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "remove post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Value(setup, res)))
    }

    fn lower_native_vec_swap_remove(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, idx_v] = args else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let idx_expr = self.expr_of(*idx_v)?;
        let idx = self.bind_atom(&mut setup, idx_expr).into_expr();
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        let oob_stmt = self.vec_oob_panic_stmt(
            op,
            idx.clone(),
            l.clone(),
            Self::vec_oob_msg(
                "swap_remove index (is ",
                idx.clone(),
                ") should be < len (is ",
                l.clone(),
            ),
        )?;
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Ge, idx.clone(), l.clone()),
            vec![oob_stmt],
        ));
        let (bnl, nl) = self.temp(jsast::binary(jsast::BinOp::Sub, l, jsast::num(1)));
        setup.push(bnl);
        let res = match info.storage {
            NativeVecStorage::Zst => {
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                value::zero_value_for_heap(
                    self.table,
                    self.interns,
                    info.elem_ty,
                    self.heap().native_string_enabled(),
                    self.heap().native_vec_enabled(),
                )
                .unwrap_or_else(jsast::undefined)
            }
            NativeVecStorage::TypedArray(_) => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), nl.clone()),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::index(b.clone(), idx),
                        jsast::index(b, nl.clone()),
                    )],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                elem
            }
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                tracked,
                ..
            } => {
                let bare = mode.is_bare();
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    b
                };
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                let (blast, last) = self.temp(jsast::method_call(b.clone(), "pop", Vec::new()));
                setup.push(blast);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), nl.clone()),
                    vec![Self::write_arr_slot_stmt(b, idx, last, tracked)],
                ));
                if !bare {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        nl,
                    ));
                }
                elem
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                tracked,
                ..
            } => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (be, elem) = self.temp(jsast::index(b.clone(), idx.clone()));
                setup.push(be);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), nl.clone()),
                    vec![Self::write_arr_slot_stmt(
                        b.clone(),
                        idx,
                        jsast::index(b.clone(), nl.clone()),
                        tracked,
                    )],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(b, nl.clone()),
                    jsast::undefined(),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                elem
            }
            NativeVecStorage::Utf16Str => unreachable!("filtered above"),
        };
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "swap_remove post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Value(setup, res)))
    }

    /// Emits drop statements for a standalone owned element `val` (not sitting inside a `Vec`
    /// buffer) and returns `(stmts, may_unwind)`.
    fn emit_standalone_elem_drop_stmts(
        &mut self,
        info: &NativeVecInfo,
        val: &Expr,
        action: &VecElemDropAction,
    ) -> (Vec<Stmt>, bool) {
        let is_zst = matches!(info.storage, NativeVecStorage::Zst);
        let elem_indirect = !is_zst && self.table.is_indirect(info.elem_ty);
        match action {
            VecElemDropAction::Call(dg) => {
                let arg = if is_zst {
                    jsast::undefined()
                } else if elem_indirect {
                    val.clone()
                } else {
                    ptr::slot(jsast::array(vec![val.clone()]), jsast::num(0))
                };
                (
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(dg.as_str()),
                        vec![arg],
                    ))],
                    true,
                )
            }
            VecElemDropAction::CallNullable {
                glue,
                payload_indirect,
            } => {
                let mut stmts = Vec::new();
                let e_id = self.bind_temp_if_needed(val.clone(), &mut stmts);
                let arg = if *payload_indirect {
                    e_id.clone()
                } else {
                    ptr::slot(jsast::array(vec![e_id.clone()]), jsast::num(0))
                };
                stmts.push(jsast::if_(
                    jsast::binary(jsast::BinOp::StrictNe, e_id, jsast::null()),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(glue.as_str()),
                        vec![arg],
                    ))],
                ));
                (stmts, true)
            }
            VecElemDropAction::InlineRc(rc) => (
                self.emit_inline_rc_drop_stmts(rc, val.clone()),
                rc.elem_drop_glue.is_some(),
            ),
            VecElemDropAction::InlineNativeRc(rc) => (
                self.emit_inline_native_rc_drop_stmts(rc, val.clone()),
                rc.may_unwind(),
            ),
        }
    }

    fn wrap_unwind_elem_drop(
        &mut self,
        info: &NativeVecInfo,
        val: &Expr,
        drop_on_unwind: Option<&VecElemDropAction>,
        stmt: Stmt,
    ) -> Stmt {
        let Some(action) = drop_on_unwind else {
            return stmt;
        };
        let (drop_stmts, may_double_panic) =
            self.emit_standalone_elem_drop_stmts(info, val, action);
        let catch_name = self.alloc_temp();
        let catch_id = jsast::id(catch_name.clone());
        let mut handler = vec![
            jsast::if_(
                call_rt(ShimHelper::IsAbort, vec![catch_id.clone()]),
                vec![jsast::throw(catch_id.clone())],
            ),
            jsast::expr_stmt(call_rt(ShimHelper::UnwindEnter, vec![catch_id.clone()])),
        ];
        if may_double_panic {
            let inner_catch = self.alloc_temp();
            let inner_id = jsast::id(inner_catch.clone());
            handler.push(Stmt::TryCatch {
                body: drop_stmts,
                binding: inner_catch,
                handler: vec![
                    jsast::if_(
                        call_rt(ShimHelper::IsAbort, vec![inner_id.clone()]),
                        vec![jsast::throw(inner_id)],
                    ),
                    jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("panic in a destructor during cleanup")],
                    )),
                ],
            });
        } else {
            handler.extend(drop_stmts);
        }
        handler.push(jsast::expr_stmt(call_rt(
            ShimHelper::UnwindExit,
            vec![catch_id.clone()],
        )));
        handler.push(jsast::throw(catch_id));
        Stmt::TryCatch {
            body: vec![stmt],
            binding: catch_name,
            handler,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive NativeVecStorage arms for Vec::insert with exact unwind-drop and bare panic fallback"
    )]
    fn lower_native_vec_insert(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, idx_v, val_v] = args else {
            return Ok(None);
        };
        // Under `panic=abort` (`!track_panic_unwind`), panicking on `index > len` or capacity
        // overflow aborts without running destructors. Under `panic=unwind`, we must drop `val`
        // before propagating the unwind error (or delegate the panic branch to Rust's
        // `Vec::insert` unwind pad on a bare array when `drop_glue` is absent in ThinLTO).
        let mut bare_panic_fallback: Option<(String, Option<Expr>)> = None;
        let drop_on_unwind = if !self.plans.track_panic_unwind {
            None
        } else {
            match self.resolve_vec_elem_drop(info) {
                VecElemDrop::Noop => None,
                VecElemDrop::Active(action) => Some(action),
                VecElemDrop::Unavailable => {
                    if info.is_bare() {
                        bare_panic_fallback =
                            self.resolve_direct_vec_insert_fallback_callee(op, args.len())?;
                    }
                    if bare_panic_fallback.is_none() {
                        return Ok(None);
                    }
                    None
                }
            }
        };
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let idx_expr = self.expr_of(*idx_v)?;
        let idx = self.bind_atom(&mut setup, idx_expr).into_expr();
        let val_expr = self.expr_of(*val_v)?;
        let val = self.bind_temp_if_needed(val_expr, &mut setup);
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        let oob_stmt = if let Some((callee_name, loc_arg)) = bare_panic_fallback.as_ref() {
            let mut fb_args = vec![v.clone(), idx.clone(), val.clone()];
            if let Some(loc) = loc_arg {
                fb_args.push(loc.clone());
            }
            jsast::expr_stmt(jsast::call(jsast::id(callee_name.as_str()), fb_args))
        } else {
            let oob_panic = self.vec_oob_panic_stmt(
                op,
                idx.clone(),
                l.clone(),
                Self::vec_oob_msg(
                    "insertion index (is ",
                    idx.clone(),
                    ") should be <= len (is ",
                    l.clone(),
                ),
            )?;
            self.wrap_unwind_elem_drop(info, &val, drop_on_unwind.as_ref(), oob_panic)
        };
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Gt, idx.clone(), l.clone()),
            vec![oob_stmt.clone()],
        ));
        match info.storage {
            NativeVecStorage::Zst => {
                let cap_panic = jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]));
                let cap_stmt =
                    self.wrap_unwind_elem_drop(info, &val, drop_on_unwind.as_ref(), cap_panic);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Ge, l.clone(), jsast::num(4_294_967_295.0)),
                    vec![cap_stmt],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                ));
            }
            NativeVecStorage::TypedArray(kind) => {
                let grow_stmt = self.wrap_unwind_elem_drop(
                    info,
                    &val,
                    drop_on_unwind.as_ref(),
                    jsast::expr_stmt(call_rt(
                        kind.grow_helper(),
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    )),
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![grow_stmt],
                ));
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, idx.clone(), l.clone()),
                    vec![jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "copyWithin",
                        vec![
                            jsast::binary(jsast::BinOp::Add, idx.clone(), jsast::num(1)),
                            idx.clone(),
                            l.clone(),
                        ],
                    ))],
                ));
                setup.push(jsast::assign_stmt(jsast::AssignTarget::index(b, idx), val));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                ));
            }
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                tracked,
                ..
            } => {
                let bare = mode.is_bare();
                let cap_stmt = if bare_panic_fallback.is_some() {
                    // Same original call, now with a valid index and a full vector.
                    oob_stmt
                } else {
                    let cap_panic = jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]));
                    self.wrap_unwind_elem_drop(info, &val, drop_on_unwind.as_ref(), cap_panic)
                };
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Ge,
                        l.clone(),
                        jsast::num(info.max_elems as f64),
                    ),
                    vec![cap_stmt],
                ));
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    b
                };
                let append_branch = if tracked {
                    vec![Self::write_arr_slot_stmt(
                        b.clone(),
                        l.clone(),
                        val.clone(),
                        true,
                    )]
                } else {
                    vec![jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![val.clone()],
                    ))]
                };
                // Shift right via `.push(b[l - 1])` + backward copy loop so `b` stays
                // `PACKED_ELEMENTS` / `PACKED_SMI_ELEMENTS` with zero temporary splice array.
                let (bi, i_name) = self.temp_var(jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(jsast::BinOp::Sub, l.clone(), jsast::num(1)),
                    jsast::num(0),
                ));
                let i = jsast::id(i_name.clone());
                let push_last = if tracked {
                    Self::write_arr_slot_stmt(
                        b.clone(),
                        l.clone(),
                        jsast::index(b.clone(), i.clone()),
                        true,
                    )
                } else {
                    jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![jsast::index(b.clone(), i.clone())],
                    ))
                };
                let shift_branch = vec![
                    bi,
                    push_last,
                    jsast::while_(
                        jsast::binary(jsast::BinOp::Gt, i.clone(), idx.clone()),
                        vec![
                            Self::write_arr_slot_stmt(
                                b.clone(),
                                i.clone(),
                                jsast::index(
                                    b.clone(),
                                    jsast::binary(jsast::BinOp::Sub, i, jsast::num(1)),
                                ),
                                tracked,
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Sub,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    Self::write_arr_slot_stmt(b, idx.clone(), val, tracked),
                ];
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, idx, l.clone()),
                    append_branch,
                    shift_branch,
                ));
                if !bare {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                    ));
                }
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                tracked,
                ..
            } => {
                let grow_stmt = self.wrap_unwind_elem_drop(
                    info,
                    &val,
                    drop_on_unwind.as_ref(),
                    jsast::expr_stmt(call_rt(
                        ShimHelper::NvGrowOneArr,
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    )),
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![grow_stmt],
                ));
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (bi, i_name) = self.temp_var(l.clone());
                let i = jsast::id(i_name.clone());
                setup.push(bi);
                setup.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Gt, i.clone(), idx.clone()),
                    vec![
                        Self::write_arr_slot_stmt(
                            b.clone(),
                            i.clone(),
                            jsast::index(
                                b.clone(),
                                jsast::binary(jsast::BinOp::Sub, i, jsast::num(1)),
                            ),
                            tracked,
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Sub,
                            jsast::AssignTarget::ident(i_name),
                            jsast::num(1),
                        )),
                    ],
                ));
                setup.push(Self::write_arr_slot_stmt(b, idx, val, tracked));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                ));
            }
            NativeVecStorage::Utf16Str => unreachable!("filtered above"),
        }
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "insert post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    fn lower_native_vec_split_off(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, at_v] = args else {
            return Ok(None);
        };
        let empty_vec = self.empty_native_vec_expr_for_info(info);
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let at_expr = self.expr_of(*at_v)?;
        let at = self.bind_atom(&mut setup, at_expr).into_expr();
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        let oob_stmt = self.vec_oob_panic_stmt(
            op,
            at.clone(),
            l.clone(),
            Self::vec_oob_msg(
                "`at` split index (is ",
                at.clone(),
                ") should be <= len (is ",
                l.clone(),
            ),
        )?;
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Gt, at.clone(), l.clone()),
            vec![oob_stmt],
        ));
        let (btl, tail_len) = self.temp(jsast::binary(jsast::BinOp::Sub, l.clone(), at.clone()));
        setup.push(btl);
        if matches!(info.storage, NativeVecStorage::Zst) {
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::member(v.clone(), "len"),
                at,
            ));
            if let Some(chk) =
                emit_native_vec_invariant_check(info, &v, "split_off post-invariant violated")
            {
                setup.push(chk);
            }
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![("buf", jsast::undefined()), ("len", tail_len)]),
            )));
        }

        let res_name = self.alloc_temp();
        let res_id = jsast::id(res_name.clone());
        let non_empty_body = match info.storage {
            NativeVecStorage::Zst | NativeVecStorage::Utf16Str => unreachable!("handled above"),
            NativeVecStorage::TypedArray(_) => {
                let (btail, tail) = self.temp(jsast::method_call(
                    jsast::member(v.clone(), "buf"),
                    "slice",
                    vec![at.clone(), l],
                ));
                vec![
                    btail,
                    jsast::assign_stmt(jsast::AssignTarget::member(v.clone(), "len"), at),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(res_name.clone()),
                        jsast::object_of(vec![("buf", tail), ("len", tail_len.clone())]),
                    ),
                ]
            }
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                tracked,
                ..
            } => {
                let bare = mode.is_bare();
                let mut stmts = Vec::new();
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    stmts.push(bb);
                    b
                };
                let raw_tail = jsast::method_call(b.clone(), "slice", vec![at.clone()]);
                let tail_expr = if tracked {
                    call_rt(ShimHelper::NvBoxTrackArr, vec![raw_tail])
                } else {
                    raw_tail
                };
                let (btail, tail) = self.temp(tail_expr);
                stmts.push(btail);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(b, "length"),
                    at.clone(),
                ));
                if !bare {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        at,
                    ));
                }
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(res_name.clone()),
                    info.wrap_vec_expr(tail, tail_len.clone()),
                ));
                stmts
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                tracked,
                ..
            } => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                let raw_tail = jsast::method_call(b.clone(), "slice", vec![at.clone(), l.clone()]);
                let tail_expr = if tracked {
                    call_rt(ShimHelper::NvBoxTrackArr, vec![raw_tail])
                } else {
                    raw_tail
                };
                let (btail, tail) = self.temp(tail_expr);
                let (bi, i_name) = self.temp_var(at.clone());
                let i = jsast::id(i_name.clone());
                vec![
                    bb,
                    btail,
                    bi,
                    jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i.clone(), l),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::index(b, i),
                                jsast::undefined(),
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                    jsast::assign_stmt(jsast::AssignTarget::member(v.clone(), "len"), at),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(res_name.clone()),
                        jsast::object_of(vec![("buf", tail), ("len", tail_len.clone())]),
                    ),
                ]
            }
        };
        setup.push(jsast::if_else(
            jsast::binary(jsast::BinOp::StrictEq, tail_len, jsast::num(0)),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(res_name),
                empty_vec,
            )],
            non_empty_body,
        ));
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "split_off post-invariant violated")
        {
            setup.push(chk);
        }
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &res_id, "split_off tail invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Value(setup, res_id)))
    }

    fn emit_rc_inc_for_elem(&mut self, elem_kind: &FastVecCloneElem, elem_id: Expr) -> Vec<Stmt> {
        match elem_kind {
            FastVecCloneElem::SliceOnly => Vec::new(),
            FastVecCloneElem::RcCountedDirect => vec![jsast::expr_stmt(
                crate::plan::rc_cell::rc_counted_inc_expr(elem_id),
            )],
            FastVecCloneElem::OptionRcCountedDirect => vec![jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, elem_id.clone(), jsast::null()),
                vec![jsast::expr_stmt(crate::plan::rc_cell::rc_counted_inc_expr(
                    elem_id,
                ))],
            )],
            FastVecCloneElem::RcInnerDirect(meta) => {
                self.emit_uncommitted_rc_inner_inc(meta, elem_id, None)
            }
            FastVecCloneElem::NativeRcDirect { fat, nullable } => {
                let target = if *fat {
                    jsast::member(elem_id.clone(), ptr::PTR)
                } else {
                    elem_id.clone()
                };
                let inc = jsast::expr_stmt(super::native_rc::native_rc_cell_inc_strong(target));
                if *nullable {
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, elem_id, jsast::null()),
                        vec![inc],
                    )]
                } else {
                    vec![inc]
                }
            }
            FastVecCloneElem::NativeWeakDirect { fat, nullable } => {
                let mut inner = Vec::new();
                let c_id = if *fat {
                    let (bc, cid) = self.temp(jsast::member(elem_id.clone(), ptr::PTR));
                    inner.push(bc);
                    cid
                } else {
                    elem_id.clone()
                };
                inner.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::member(c_id.clone(), "$wc"),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(super::native_rc::native_rc_cell_inc_weak(
                        c_id,
                    ))],
                ));
                if *nullable {
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, elem_id, jsast::null()),
                        inner,
                    )]
                } else {
                    inner
                }
            }
        }
    }

    fn emit_rc_inc_by_for_elem(
        &mut self,
        elem_kind: &FastVecCloneElem,
        elem_id: Expr,
        delta: Expr,
    ) -> Vec<Stmt> {
        match elem_kind {
            FastVecCloneElem::SliceOnly => Vec::new(),
            FastVecCloneElem::RcCountedDirect => vec![jsast::assign_stmt(
                jsast::AssignTarget::member(elem_id.clone(), "$rc"),
                jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(jsast::BinOp::Add, jsast::member(elem_id, "$rc"), delta),
                    jsast::num(0),
                ),
            )],
            FastVecCloneElem::OptionRcCountedDirect => vec![jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, elem_id.clone(), jsast::null()),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(elem_id.clone(), "$rc"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(jsast::BinOp::Add, jsast::member(elem_id, "$rc"), delta),
                        jsast::num(0),
                    ),
                )],
            )],
            FastVecCloneElem::RcInnerDirect(meta) => {
                self.emit_uncommitted_rc_inner_inc(meta, elem_id, Some(delta))
            }
            FastVecCloneElem::NativeRcDirect { fat, nullable } => {
                let target = if *fat {
                    jsast::member(elem_id.clone(), ptr::PTR)
                } else {
                    elem_id.clone()
                };
                let inc = jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(target, "$rc"),
                    delta,
                ));
                if *nullable {
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, elem_id, jsast::null()),
                        vec![inc],
                    )]
                } else {
                    vec![inc]
                }
            }
            FastVecCloneElem::NativeWeakDirect { fat, nullable } => {
                let mut inner = Vec::new();
                let c_id = if *fat {
                    let (bc, cid) = self.temp(jsast::member(elem_id.clone(), ptr::PTR));
                    inner.push(bc);
                    cid
                } else {
                    elem_id.clone()
                };
                inner.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::member(c_id.clone(), "$wc"),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(c_id, "$wc"),
                        delta,
                    ))],
                ));
                if *nullable {
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::StrictNe, elem_id, jsast::null()),
                        inner,
                    )]
                } else {
                    inner
                }
            }
        }
    }

    /// Emits an uncommitted `RcInner<T>` / `ArcInner<T>` strong-count increment (`+ 1` when
    /// `delta` is `None`, or `+ delta` with `delta >= 1` when `Some(delta)`) matching Rust's
    /// exact overflow abort (`usize::MAX` wraparound for `Rc`, `old > isize::MAX` for `Arc`).
    fn emit_uncommitted_rc_inner_inc(
        &mut self,
        meta: &UncommittedRcCloneMeta,
        elem_id: Expr,
        delta: Option<Expr>,
    ) -> Vec<Stmt> {
        let Some((leaf, prefix)) = meta.strong_path.split_last() else {
            return Vec::new();
        };
        let mut parent = ptr::slot_element(elem_id.clone());
        for seg in prefix {
            parent = jsast::member(parent, seg.as_str());
        }
        let (b_cell, cell) = self.temp(parent);
        let mut body = vec![b_cell];
        let leaf_read = jsast::member(cell.clone(), leaf.as_str());
        match delta {
            None => {
                if !meta.is_arc {
                    let (b_n, n) = self.temp(jsast::binary(
                        jsast::BinOp::UShr,
                        jsast::binary(jsast::BinOp::Add, leaf_read, jsast::num(1)),
                        jsast::num(0),
                    ));
                    body.push(b_n);
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(cell, jsast::string(leaf.as_str())),
                        n.clone(),
                    ));
                    body.push(jsast::if_(
                        jsast::binary(jsast::BinOp::StrictEq, n, jsast::num(0)),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("rc strong count overflow")],
                        ))],
                    ));
                } else {
                    let (b_old, old) =
                        self.temp(jsast::binary(jsast::BinOp::UShr, leaf_read, jsast::num(0)));
                    body.push(b_old);
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(cell, jsast::string(leaf.as_str())),
                        jsast::binary(
                            jsast::BinOp::UShr,
                            jsast::binary(jsast::BinOp::Add, old.clone(), jsast::num(1)),
                            jsast::num(0),
                        ),
                    ));
                    body.push(jsast::if_(
                        jsast::binary(jsast::BinOp::Gt, old, jsast::num(2_147_483_647.0)),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("arc strong count overflow")],
                        ))],
                    ));
                }
            }
            Some(extra) => {
                let (b_sum, sum) = self.temp(jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(jsast::BinOp::UShr, leaf_read, jsast::num(0)),
                    extra,
                ));
                let (limit, msg) = if meta.is_arc {
                    // `Arc::clone` aborts iff any step saw `old > isize::MAX` (`2_147_483_647`);
                    // across `extra >= 1` clones, the final step sees `old + extra - 1`, so abort
                    // iff `old + extra > 2_147_483_648`.
                    (2_147_483_648.0, "arc strong count overflow")
                } else {
                    (4_294_967_295.0, "rc strong count overflow")
                };
                body.push(b_sum);
                body.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, sum.clone(), jsast::num(limit)),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string(msg)],
                    ))],
                ));
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(cell, jsast::string(leaf.as_str())),
                    jsast::binary(jsast::BinOp::UShr, sum, jsast::num(0)),
                ));
            }
        }
        if meta.nullable {
            vec![jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, elem_id, jsast::null()),
                body,
            )]
        } else {
            body
        }
    }

    // Reading a floating-point element through a JS number can change NaN bits. Keep
    // same-kind float copies on TypedArray's bit-preserving slice/set paths.
    fn use_short_vec_copy(&self, kind: TypedArrayKind) -> bool {
        self.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed)
            && match kind {
                TypedArrayKind::U8
                | TypedArrayKind::I8
                | TypedArrayKind::U16
                | TypedArrayKind::I16
                | TypedArrayKind::U32
                | TypedArrayKind::I32 => true,
                TypedArrayKind::F32 | TypedArrayKind::F64 => false,
            }
    }

    // The destination is a fresh allocation or the uninitialized tail of the vector.
    // A valid Rust source slice cannot overlap the written range.
    fn typed_vec_copy_loop(
        &mut self,
        dst: Expr,
        offset: Option<Expr>,
        len: &Expr,
        read: impl FnOnce(Expr) -> Expr,
    ) -> Vec<Stmt> {
        let (bind, i_name) = self.temp_var(jsast::num(0));
        let i = jsast::id(i_name.clone());
        let pos = match offset {
            Some(start) => jsast::binary(jsast::BinOp::Add, start, i.clone()),
            None => i.clone(),
        };
        vec![
            bind,
            jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i.clone(), len.clone()),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::index(dst, pos), read(i)),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )),
                ],
            ),
        ]
    }

    fn lower_native_vec_extend_from_slice(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, slice_v] = args else {
            return Ok(None);
        };
        let Some(elem_kind) = self.classify_fast_vec_clone_elem(info) else {
            return Ok(None);
        };
        let slice_arg_ty = self.ty_of(*slice_v)?;
        let Some(slice_pt) = value::pointee_of(self.table, slice_arg_ty) else {
            return Ok(None);
        };
        match self.table.get(self.table.peeled(slice_pt)).map(|d| &d.kind) {
            Some(TypeKind::Slice(s_elem))
                if self.table.peeled(*s_elem) == self.table.peeled(info.elem_ty) => {}
            _ => return Ok(None),
        }
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let Some((sb_raw, so_raw, sl_raw, is_bstr_view)) =
            self.unpack_vec_slice_arg(*slice_v, info.elem_ty, &mut setup)?
        else {
            return Ok(None);
        };
        let sb = self.bind_atom(&mut setup, sb_raw).into_expr();
        let so = self.bind_atom(&mut setup, so_raw).into_expr();
        let sl = self.bind_atom(&mut setup, sl_raw).into_expr();

        let (bol, ol) = self.temp(info.len_expr(v.clone()));
        let (bnl, nl) = self.temp(jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
            jsast::num(0),
        ));
        let body = match info.storage {
            NativeVecStorage::Zst | NativeVecStorage::Utf16Str => return Ok(None),
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                ..
            } => {
                let bare = mode.is_bare();
                let mut stmts = vec![
                    bol,
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::binary(jsast::BinOp::Add, ol, sl.clone()),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                    ),
                ];
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    stmts.push(bb);
                    b
                };
                let (bi, i_name) = self.temp_var(jsast::num(0));
                let i = jsast::id(i_name.clone());
                let elem_read = Self::read_vec_slice_elem(sb, so, i.clone(), is_bstr_view);
                let mut loop_body = Vec::new();
                let pushed_expr = if matches!(elem_kind, FastVecCloneElem::SliceOnly) {
                    elem_read
                } else {
                    let (be, e) = self.temp(elem_read);
                    loop_body.push(be);
                    loop_body.extend(self.emit_rc_inc_for_elem(&elem_kind, e.clone()));
                    e
                };
                loop_body.push(jsast::expr_stmt(jsast::method_call(
                    b,
                    "push",
                    vec![pushed_expr],
                )));
                loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )));
                stmts.push(bi);
                stmts.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, i, sl.clone()),
                    loop_body,
                ));
                if !bare {
                    stmts.push(bnl);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        nl,
                    ));
                }
                stmts
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                let (bi, i_name) = self.temp_var(jsast::num(0));
                let i = jsast::id(i_name.clone());
                let elem_read = Self::read_vec_slice_elem(sb, so, i.clone(), is_bstr_view);
                let mut loop_body = Vec::new();
                let stored_expr = if matches!(elem_kind, FastVecCloneElem::SliceOnly) {
                    elem_read
                } else {
                    let (be, e) = self.temp(elem_read);
                    loop_body.push(be);
                    loop_body.extend(self.emit_rc_inc_for_elem(&elem_kind, e.clone()));
                    e
                };
                loop_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(
                        b,
                        jsast::binary(jsast::BinOp::Add, ol.clone(), i.clone()),
                    ),
                    stored_expr,
                ));
                loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )));
                vec![
                    bol,
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                            jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::NvReserveArr,
                            vec![
                                v.clone(),
                                ol,
                                sl.clone(),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    bb,
                    bi,
                    jsast::while_(jsast::binary(jsast::BinOp::Lt, i, sl.clone()), loop_body),
                    bnl,
                    jsast::assign_stmt(jsast::AssignTarget::member(v.clone(), "len"), nl),
                ]
            }
            NativeVecStorage::TypedArray(kind) => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                let scalar_copy = self.typed_vec_copy_loop(b.clone(), Some(ol.clone()), &sl, |i| {
                    Self::read_vec_slice_elem(sb.clone(), so.clone(), i, is_bstr_view)
                });
                let mut stmts = vec![
                    bol,
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                            jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            kind.reserve_helper(),
                            vec![
                                v.clone(),
                                ol.clone(),
                                sl.clone(),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    bb,
                ];
                if is_bstr_view {
                    stmts.extend(scalar_copy);
                } else {
                    let is_same_ta_view = jsast::binary(
                        jsast::BinOp::And,
                        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::member(sb.clone(), "constructor"),
                            jsast::member(b.clone(), "constructor"),
                        ),
                    );
                    let subarray_end = if matches!(so, Expr::Num(n) if n == 0.0) {
                        sl.clone()
                    } else {
                        jsast::binary(jsast::BinOp::Add, so.clone(), sl.clone())
                    };
                    let fast_set = vec![jsast::expr_stmt(jsast::method_call(
                        b,
                        "set",
                        vec![
                            jsast::method_call(sb, "subarray", vec![so, subarray_end]),
                            ol,
                        ],
                    ))];
                    let use_bulk = if self.use_short_vec_copy(kind) {
                        jsast::binary(
                            jsast::BinOp::And,
                            jsast::binary(
                                jsast::BinOp::Gt,
                                sl.clone(),
                                jsast::num(TA_COPY_LOOP_MAX),
                            ),
                            is_same_ta_view,
                        )
                    } else {
                        is_same_ta_view
                    };
                    stmts.push(jsast::if_else(use_bulk, fast_set, scalar_copy));
                }
                stmts.push(bnl);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                stmts
            }
        };
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Gt, sl, jsast::num(0)),
            body,
        ));
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "extend_from_slice post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers `Vec::append(&mut self, other: &mut Vec<T, Global>)` directly as a move transfer
    /// (zero cloning closures, preserving `other`'s capacity for non-packed storage and clearing
    /// moved JS references from `other` for GC).
    fn lower_native_vec_append(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [dst_v, src_v] = args else {
            return Ok(None);
        };
        let src_arg_ty = self.ty_of(*src_v)?;
        let Some(src_pt) = value::pointee_of(self.table, src_arg_ty) else {
            return Ok(None);
        };
        if self.table.peeled(src_pt) != self.table.peeled(info.vec_ty) {
            return Ok(None);
        }
        let mut setup = Vec::new();
        let dst_expr = self.expr_of(*dst_v)?;
        let dst = self.bind_temp_if_needed(dst_expr, &mut setup);
        let src_expr = self.expr_of(*src_v)?;
        let src = self.bind_temp_if_needed(src_expr, &mut setup);
        let (bsl, sl) = self.temp(info.len_expr(src.clone()));
        setup.push(bsl);

        let body = match info.storage {
            NativeVecStorage::Utf16Str => return Ok(None),
            NativeVecStorage::Zst => {
                let (bol, ol) = self.temp(jsast::member(dst.clone(), "len"));
                let (bnl, nl) = self.temp(jsast::binary(jsast::BinOp::Add, ol, sl.clone()));
                vec![
                    bol,
                    bnl,
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                    ),
                    jsast::assign_stmt(jsast::AssignTarget::member(dst.clone(), "len"), nl),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(src.clone(), "len"),
                        jsast::num(0),
                    ),
                ]
            }
            NativeVecStorage::TypedArray(kind) => {
                let (bol, ol) = self.temp(jsast::member(dst.clone(), "len"));
                let (bnl, nl) = self.temp(jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                    jsast::num(0),
                ));
                vec![
                    bol,
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                            jsast::member(jsast::member(dst.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            kind.reserve_helper(),
                            vec![
                                dst.clone(),
                                ol.clone(),
                                sl.clone(),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(dst.clone(), "buf"),
                        "set",
                        vec![
                            jsast::method_call(
                                jsast::member(src.clone(), "buf"),
                                "subarray",
                                vec![jsast::num(0), sl.clone()],
                            ),
                            ol,
                        ],
                    )),
                    bnl,
                    jsast::assign_stmt(jsast::AssignTarget::member(dst.clone(), "len"), nl),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(src.clone(), "len"),
                        jsast::num(0),
                    ),
                ]
            }
            NativeVecStorage::JsArray { .. } => {
                self.lower_native_vec_append_js_array(info, dst.clone(), src.clone(), sl.clone())
            }
        };
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::Gt, sl, jsast::num(0)),
            body,
        ));
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &dst, "append dst post-invariant violated")
        {
            setup.push(chk);
        }
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &src, "append src post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    fn lower_native_vec_append_js_array(
        &mut self,
        info: &NativeVecInfo,
        dst: Expr,
        src: Expr,
        sl: Expr,
    ) -> Vec<Stmt> {
        let NativeVecStorage::JsArray { mode, tracked, .. } = info.storage else {
            unreachable!("lower_native_vec_append_js_array called on non-JsArray storage")
        };
        let packed = mode.is_packed();
        let bare = mode.is_bare();
        if packed {
            let (bol, ol) = self.temp(info.len_expr(dst.clone()));
            let mut stmts = vec![
                bol,
                jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                        jsast::num(info.max_elems as f64),
                    ),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ),
            ];
            let db = if bare {
                dst.clone()
            } else {
                let (bdb, db) = self.temp(jsast::member(dst.clone(), "buf"));
                stmts.push(bdb);
                db
            };
            let sb = if bare {
                src.clone()
            } else {
                let (bsb, sb) = self.temp(jsast::member(src.clone(), "buf"));
                stmts.push(bsb);
                sb
            };
            let (bi, i_name) = self.temp_var(jsast::num(0));
            let i = jsast::id(i_name.clone());
            let src_elem = jsast::index(sb.clone(), i.clone());
            let move_stmt = if tracked {
                let dst_idx = jsast::binary(jsast::BinOp::Add, ol.clone(), i.clone());
                jsast::expr_stmt(call_rt(
                    ShimHelper::NvBoxTrackSlot,
                    vec![db, dst_idx, src_elem],
                ))
            } else {
                jsast::expr_stmt(jsast::method_call(db, "push", vec![src_elem]))
            };
            stmts.push(bi);
            stmts.push(jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i, sl.clone()),
                vec![
                    move_stmt,
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )),
                ],
            ));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(sb, "length"),
                jsast::num(0),
            ));
            if !bare {
                let (bnl, nl) = self.temp(jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(jsast::BinOp::Add, ol, sl),
                    jsast::num(0),
                ));
                stmts.push(bnl);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(dst, "len"),
                    nl,
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(src, "len"),
                    jsast::num(0),
                ));
            }
            return stmts;
        }
        let (bol, ol) = self.temp(jsast::member(dst.clone(), "len"));
        let (bdb, db) = self.temp(jsast::member(dst.clone(), "buf"));
        let (bsb, sb) = self.temp(jsast::member(src.clone(), "buf"));
        let (bi, i_name) = self.temp_var(jsast::num(0));
        let i = jsast::id(i_name.clone());
        let dst_idx = jsast::binary(jsast::BinOp::Add, ol.clone(), i.clone());
        let src_elem = jsast::index(sb.clone(), i.clone());
        let store_stmt = if tracked {
            jsast::expr_stmt(call_rt(
                ShimHelper::NvBoxTrackSlot,
                vec![db, dst_idx, src_elem],
            ))
        } else {
            jsast::assign_stmt(jsast::AssignTarget::index(db, dst_idx), src_elem)
        };
        let (bnl, nl) = self.temp(jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
            jsast::num(0),
        ));
        vec![
            bol,
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::Gt,
                    jsast::binary(jsast::BinOp::Add, ol.clone(), sl.clone()),
                    jsast::member(jsast::member(dst.clone(), "buf"), "length"),
                ),
                vec![jsast::expr_stmt(call_rt(
                    ShimHelper::NvReserveArr,
                    vec![
                        dst.clone(),
                        ol,
                        sl.clone(),
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(false),
                        jsast::num(info.max_elems as f64),
                    ],
                ))],
            ),
            bdb,
            bsb,
            bi,
            jsast::while_(
                jsast::binary(jsast::BinOp::Lt, i.clone(), sl),
                vec![
                    store_stmt,
                    jsast::assign_stmt(jsast::AssignTarget::index(sb, i), jsast::undefined()),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )),
                ],
            ),
            bnl,
            jsast::assign_stmt(jsast::AssignTarget::member(dst, "len"), nl),
            jsast::assign_stmt(jsast::AssignTarget::member(src, "len"), jsast::num(0)),
        ]
    }

    fn lower_native_vec_clone(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let Some(elem_kind) = self.classify_fast_vec_clone_elem(info) else {
            return Ok(None);
        };
        let empty_vec = self.empty_native_vec_expr_for_info(info);
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        if info.is_bare() && matches!(elem_kind, FastVecCloneElem::SliceOnly) {
            return Ok(Some(Lowered::value(jsast::method_call(
                v_expr,
                "slice",
                Vec::new(),
            ))));
        }
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        match &elem_kind {
            FastVecCloneElem::SliceOnly => {
                let cloned_buf = match info.storage {
                    NativeVecStorage::TypedArray(kind) if self.use_short_vec_copy(kind) => {
                        let src = info.buf_expr(v);
                        let name = self.alloc_temp();
                        let dst = jsast::id(name.clone());
                        let mut short = vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(name.clone()),
                            kind.new_expr(l.clone()),
                        )];
                        short.extend(self.typed_vec_copy_loop(dst.clone(), None, &l, |i| {
                            jsast::index(src.clone(), i)
                        }));
                        let bulk = jsast::method_call(src, "slice", vec![jsast::num(0), l.clone()]);
                        setup.push(jsast::if_else(
                            jsast::binary(
                                jsast::BinOp::Gt,
                                l.clone(),
                                jsast::num(TA_COPY_LOOP_MAX),
                            ),
                            vec![jsast::assign_stmt(jsast::AssignTarget::ident(name), bulk)],
                            vec![jsast::if_(
                                jsast::binary(jsast::BinOp::Gt, l.clone(), jsast::num(0)),
                                short,
                            )],
                        ));
                        dst
                    }
                    NativeVecStorage::Zst | NativeVecStorage::Utf16Str => return Ok(None),
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                        ..
                    } => {
                        // Packed `buf.length === len`: 0-arg `.slice()` is V8's fastest
                        // `PACKED_SMI_ELEMENTS` / `PACKED_ELEMENTS` array clone.
                        jsast::method_call(info.buf_expr(v), "slice", Vec::new())
                    }
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Sparse,
                        ..
                    }
                    | NativeVecStorage::TypedArray(_) => jsast::method_call(
                        jsast::member(v, "buf"),
                        "slice",
                        vec![jsast::num(0), l.clone()],
                    ),
                };
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                    empty_vec,
                    info.wrap_vec_expr(cloned_buf, l),
                );
                Ok(Some(Lowered::Value(setup, res)))
            }
            FastVecCloneElem::RcCountedDirect
            | FastVecCloneElem::OptionRcCountedDirect
            | FastVecCloneElem::RcInnerDirect(_)
            | FastVecCloneElem::NativeRcDirect { .. }
            | FastVecCloneElem::NativeWeakDirect { .. } => {
                let packed = match info.storage {
                    NativeVecStorage::JsArray { mode, .. } => mode.is_packed(),
                    NativeVecStorage::Zst
                    | NativeVecStorage::Utf16Str
                    | NativeVecStorage::TypedArray(_) => return Ok(None),
                };
                if packed {
                    // Packed `buf.length === len` (`PACKED_ELEMENTS`): 0-arg `.slice()` hits V8's
                    // Torque `ExtractFastJSArray` single-allocation copy (~2.3x faster than
                    // growing `[]` via `.push()` on 16-32 element nodes), preserving `PACKED`.
                    let (bnb, nb) =
                        self.temp(jsast::method_call(info.buf_expr(v), "slice", Vec::new()));
                    let (bi, i_name) = self.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    let (be, e) = self.temp(jsast::index(nb.clone(), i.clone()));
                    let mut loop_body = vec![be];
                    loop_body.extend(self.emit_rc_inc_for_elem(&elem_kind, e));
                    loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    setup.push(bnb);
                    setup.push(bi);
                    setup.push(jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i, l.clone()),
                        loop_body,
                    ));
                    return Ok(Some(Lowered::Value(setup, info.wrap_vec_expr(nb, l))));
                }
                // Unpacked `JsArray` (`buf.length !== len`): avoid 2-arg C++ `buf.slice(0, l)`
                // on a potentially `HOLEY_ELEMENTS` buffer; build a fresh `PACKED_ELEMENTS` array
                // in a single pass.
                let res_name = self.alloc_temp();
                let res_id = jsast::id(res_name.clone());
                let (bsb, sb) = self.temp(jsast::member(v, "buf"));
                let (bnb, nb) = self.temp(jsast::array(Vec::new()));
                let (bi, i_name) = self.temp_var(jsast::num(0));
                let i = jsast::id(i_name.clone());
                let (be, e) = self.temp(jsast::index(sb, i.clone()));
                let mut loop_body = vec![be];
                loop_body.extend(self.emit_rc_inc_for_elem(&elem_kind, e.clone()));
                loop_body.push(jsast::expr_stmt(jsast::method_call(
                    nb.clone(),
                    "push",
                    vec![e],
                )));
                loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )));
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(res_name.clone()),
                        empty_vec,
                    )],
                    vec![
                        bsb,
                        bnb,
                        bi,
                        jsast::while_(jsast::binary(jsast::BinOp::Lt, i, l.clone()), loop_body),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(res_name),
                            info.wrap_vec_expr(nb, l),
                        ),
                    ],
                ));
                Ok(Some(Lowered::Value(setup, res_id)))
            }
        }
    }

    /// Peels transparent single-non-ZST-field wrapper structs (`struct Node(Rc<NodeData>)`) ONLY
    /// along links proven by `plan::native_types` to have a pure fieldwise `Clone::clone` with
    /// zero side effects (`MapInlineOp::PureTransparentClone`). Fails closed (stops peeling) for
    /// any wrapper without a verified proof or crossing a transparent union.
    fn peel_pure_transparent_clone_ty(&self, mut ty: TypeId) -> TypeId {
        let Some(inline_ops) = self.plans.repr.map_inline_ops else {
            return ty;
        };
        for _ in 0..8 {
            let Some(desc) = self.table.get(ty) else {
                break;
            };
            if desc.js.is_indirect || desc.js.crosses_transparent_union {
                break;
            }
            let Some(trans) = desc.js.transparent else {
                break;
            };
            if trans.ty == ty {
                break;
            }
            let proven = inline_ops.values().any(|op| {
                matches!(
                    *op,
                    crate::lower::semantic_ops::map::MapInlineOp::PureTransparentClone {
                        outer_ty,
                        inner_ty,
                    } if outer_ty == ty && inner_ty == trans.ty
                )
            });
            if !proven {
                break;
            }
            ty = trans.ty;
        }
        ty
    }

    fn classify_fast_vec_clone_elem(&self, info: &NativeVecInfo) -> Option<FastVecCloneElem> {
        if let Some(kind) = self.classify_fast_vec_clone_ty(info.storage, info.elem_ty) {
            return Some(kind);
        }
        let peeled = self.peel_pure_transparent_clone_ty(info.elem_ty);
        if peeled != info.elem_ty {
            return self.classify_fast_vec_clone_ty(info.storage, peeled);
        }
        None
    }

    fn classify_fast_vec_clone_ty(
        &self,
        storage: NativeVecStorage,
        elem_ty: TypeId,
    ) -> Option<FastVecCloneElem> {
        if crate::analysis::heap::is_trivial_copy_primitive_vec_elem(
            self.table,
            self.interns,
            elem_ty,
        ) {
            return Some(FastVecCloneElem::SliceOnly);
        }
        if !matches!(storage, NativeVecStorage::JsArray { tracked: false, .. })
            || self.table.is_indirect(elem_ty)
        {
            return None;
        }
        match self.direct_committed_rc_clone_kind(elem_ty) {
            DirectRcCommitStatus::Committed(kind) => return Some(kind),
            DirectRcCommitStatus::Incompatible => return None,
            DirectRcCommitStatus::Uncommitted => {}
        }
        // Check `core::option::Option<R>` with `NullNiche` representation; only peel user
        // transparent newtypes inside `Option` along verified `PureTransparentClone` proofs.
        if let Some(raw_payload_ty) = self.null_niche_option_payload_ty(elem_ty) {
            let payload_ty = self.peel_pure_transparent_clone_ty(raw_payload_ty);
            match self.direct_committed_rc_clone_kind(payload_ty) {
                DirectRcCommitStatus::Committed(FastVecCloneElem::SliceOnly) => {
                    return Some(FastVecCloneElem::SliceOnly);
                }
                DirectRcCommitStatus::Committed(FastVecCloneElem::RcCountedDirect) => {
                    return Some(FastVecCloneElem::OptionRcCountedDirect);
                }
                DirectRcCommitStatus::Committed(_) | DirectRcCommitStatus::Incompatible => {
                    return None;
                }
                DirectRcCommitStatus::Uncommitted => {}
            }
        }
        // Direct `NativeRc` / `NativeWeak` (and `NullNiche Option<...>`): increment `$rc` / `$wc`
        // inline without falling into `RcInnerDirect`'s `RcInner` slot increment.
        if self.heap().native_rc_enabled() {
            if let Some(kind) = self.classify_direct_native_rc_clone(elem_ty, false) {
                return Some(kind);
            }
            if let Some(raw_payload_ty) = self.null_niche_option_payload_ty(elem_ty) {
                let payload_ty = self.peel_pure_transparent_clone_ty(raw_payload_ty);
                if let Some(kind) = self.classify_direct_native_rc_clone(payload_ty, true) {
                    return Some(kind);
                }
            }
        }
        // Uncommitted direct `Rc<T, Global>` / `Arc<T, Global>` (or `NullNiche Option<...>`):
        // e.g. `Weak<T>` declined `rc_cell`, `native-repr=off`, or incremental ThinLTO.
        self.direct_global_rc_elem_meta(elem_ty)
            .map(FastVecCloneElem::RcInnerDirect)
    }

    fn classify_direct_native_rc_clone(
        &self,
        ty: TypeId,
        nullable: bool,
    ) -> Option<FastVecCloneElem> {
        use super::native_rc::{classify_native_rc_pointee, is_rc_cell_committed};
        if self.table.is_indirect(ty) {
            return None;
        }
        if self.heap().is_native_weak_ty(self.table, ty) {
            let pt = self.heap().native_rc_or_weak_pointee(self.table, ty)?;
            let pointee =
                classify_native_rc_pointee(self.table, self.interns, self.utf16_str_enabled(), pt)?;
            return Some(FastVecCloneElem::NativeWeakDirect {
                fat: pointee.is_fat(),
                nullable,
            });
        }
        if self.heap().is_native_rc_ty(self.table, ty)
            && !is_rc_cell_committed(self.table, self.plans, ty)
        {
            let pt = self.heap().native_rc_or_weak_pointee(self.table, ty)?;
            let pointee =
                classify_native_rc_pointee(self.table, self.interns, self.utf16_str_enabled(), pt)?;
            return Some(FastVecCloneElem::NativeRcDirect {
                fat: pointee.is_fat(),
                nullable,
            });
        }
        None
    }

    /// Walks `RcInner<T>` / `ArcInner<T>`'s offset-0 `strong` field through single-non-ZST-field
    /// wrappers (`Cell<usize>`, `AtomicUsize`, `Atomic<usize>`, `UnsafeCell<usize>`) down to a
    /// 32-bit unsigned integer leaf.
    ///
    /// Mirror of `analysis/heap/containers.rs::resolve_rc_inner_strong_path`.
    fn resolve_rc_inner_strong_path(&self, inner_ty: TypeId) -> Option<Vec<String>> {
        let table = self.table;
        let inner_peeled = table.peeled(inner_ty);
        if !table.is_indirect(inner_peeled) {
            return None;
        }
        let fields = table.struct_fields(inner_peeled)?;
        let strong_field = fields.iter().find(|f| {
            f.offset == 0
                && matches!(
                    f.key,
                    FieldKey::Name(id) if self.interns.str(id) == Some("strong")
                )
        })?;
        let mut path = vec!["strong".to_owned()];
        let mut cur = strong_field.ty;
        for _ in 0..4 {
            if table
                .get(cur)
                .is_none_or(|d| d.js.crosses_transparent_union)
            {
                return None;
            }
            let peeled = table.peeled(cur);
            let desc = table.get(peeled)?;
            if desc.js.crosses_transparent_union {
                return None;
            }
            match &desc.kind {
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                } => return Some(path),
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } if desc.js.is_indirect => {
                    let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                    let only = non_zst.next()?;
                    if non_zst.next().is_some() || only.offset != 0 {
                        return None;
                    }
                    let key = value::key_name(self.interns, only.key)?;
                    path.push(key);
                    cur = only.ty;
                }
                _ => return None,
            }
        }
        None
    }

    /// Classifies an unpeeled, uncommitted direct (`!is_indirect`) `Rc<T, Global>` /
    /// `Arc<T, Global>` (or `NullNiche Option<...>`) with sized payload `T` whose peeled raw
    /// pointer targets `RcInner<T>` / `ArcInner<T>` via `PointerForm::Slot`.
    ///
    /// Mirror of `analysis/heap/containers.rs::is_direct_global_rc_or_opt_rc_vec_elem`.
    fn direct_global_rc_elem_meta(&self, elem_ty: TypeId) -> Option<UncommittedRcCloneMeta> {
        let table = self.table;
        let elem_desc = table.get(elem_ty)?;
        if table.is_indirect(elem_ty)
            || table.is_indirect(table.peeled(elem_ty))
            || !elem_desc.layout.is_sized()
            || elem_desc.layout.is_zst()
            || elem_desc.boundary() != PinnedBoundary::None
            || elem_desc.js.crosses_transparent_union
        {
            return None;
        }
        let (rc_ty, nullable) = match elem_desc.candidate() {
            RepresentationCandidate::Rc | RepresentationCandidate::Arc => (elem_ty, false),
            _ => (self.null_niche_option_payload_ty(elem_ty)?, true),
        };
        if self.heap().is_native_rc_ty(table, rc_ty) {
            return None;
        }
        let rc_desc = table.get(rc_ty)?;
        let is_arc = match rc_desc.candidate() {
            RepresentationCandidate::Rc => false,
            RepresentationCandidate::Arc => true,
            _ => return None,
        };
        if rc_desc.allocator() != AllocatorIdentity::Global
            || rc_desc.boundary() != PinnedBoundary::None
            || rc_desc.boundary_kind() != BoundaryKind::None
            || rc_desc.js.is_indirect
            || rc_desc.js.needs_clone
            || rc_desc.js.crosses_transparent_union
            || !rc_desc.layout.is_sized()
            || rc_desc.layout.is_zst()
        {
            return None;
        }
        let TypeKind::Adt { args, .. } = &rc_desc.kind else {
            return None;
        };
        let &payload_ty = args.first()?;
        if !table.get(payload_ty).is_some_and(|d| d.layout.is_sized()) {
            return None;
        }
        let peeled_rc = table.peeled(rc_ty);
        if table.pointer_form(peeled_rc) != Some(PointerForm::Slot) {
            return None;
        }
        let Some(TypeKind::RawPointer {
            pointee: inner_ty, ..
        }) = table.get(peeled_rc).map(|d| &d.kind)
        else {
            return None;
        };
        let strong_path = self.resolve_rc_inner_strong_path(*inner_ty)?;
        Some(UncommittedRcCloneMeta {
            is_arc,
            nullable,
            strong_path,
        })
    }

    /// Classifies an exact (unpeeled) `Rc<T>` / `Arc<T>` type's `rc_cell_ops` commitment status,
    /// distinguishing committed direct (`rcfree` / `rc_counted`), incompatible committed (must fail
    /// closed), and genuinely uncommitted standard `Rc`/`Arc`.
    fn direct_committed_rc_clone_kind(&self, ty: TypeId) -> DirectRcCommitStatus {
        let Some(rc_cell_ops) = self.plans.repr.rc_cell_ops else {
            return DirectRcCommitStatus::Uncommitted;
        };
        let Some(desc) = self.table.get(ty) else {
            return DirectRcCommitStatus::Incompatible;
        };
        if !matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) || self.table.is_indirect(ty)
        {
            return DirectRcCommitStatus::Uncommitted;
        }
        let mut found: Option<FastVecCloneElem> = None;
        for entry in self.plans.items.values() {
            let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
                continue;
            };
            let rc_ty = match inline.op {
                StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString => entry.result,
                StandardOperation::RcTryUnwrap => entry.arguments.first().copied(),
                StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut => entry
                    .arguments
                    .first()
                    .and_then(|&arg| value::pointee_of(self.table, arg)),
                _ => None,
            };
            if rc_ty != Some(ty) {
                continue;
            }
            if !inline.rc_direct {
                return DirectRcCommitStatus::Incompatible;
            }
            let next = match inline.rc_payload.as_ref() {
                Some(p) if p.is_rcfree() => FastVecCloneElem::SliceOnly,
                Some(crate::plan::rc_cell::RcPayloadKind::Counted { .. }) => {
                    FastVecCloneElem::RcCountedDirect
                }
                _ => return DirectRcCommitStatus::Incompatible,
            };
            if let Some(prev) = &found {
                if prev != &next {
                    return DirectRcCommitStatus::Incompatible;
                }
            } else {
                found = Some(next);
            }
        }
        found.map_or(
            DirectRcCommitStatus::Uncommitted,
            DirectRcCommitStatus::Committed,
        )
    }

    fn lower_native_slice_to_vec(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [slice_v] = args else {
            return Ok(None);
        };
        let Some(elem_kind) = self.classify_fast_vec_clone_elem(info) else {
            return Ok(None);
        };
        let slice_arg_ty = self.ty_of(*slice_v)?;
        let Some(slice_pt) = value::pointee_of(self.table, slice_arg_ty) else {
            return Ok(None);
        };
        match self.table.get(self.table.peeled(slice_pt)).map(|d| &d.kind) {
            Some(TypeKind::Slice(s_elem))
                if self.table.peeled(*s_elem) == self.table.peeled(info.elem_ty) => {}
            _ => return Ok(None),
        }
        let empty_vec = self.empty_native_vec_expr_for_info(info);
        let mut setup = Vec::new();
        let Some((sb_raw, so_raw, sl_raw, is_bstr_view)) =
            self.unpack_vec_slice_arg(*slice_v, info.elem_ty, &mut setup)?
        else {
            return Ok(None);
        };
        let sb = self.bind_atom(&mut setup, sb_raw).into_expr();
        let so = self.bind_atom(&mut setup, so_raw).into_expr();
        let sl = self.bind_atom(&mut setup, sl_raw).into_expr();

        if let NativeVecStorage::JsArray { mode, .. } = info.storage {
            let packed = mode.is_packed();
            if !matches!(elem_kind, FastVecCloneElem::SliceOnly) {
                // Single-pass `PACKED_ELEMENTS` loop: reads `sb[so + i]` directly, increments
                // the refcount, and pushes into `[]` without `Array.isArray`/`slice` + 2nd pass.
                let emit_loop = |this: &mut Self, stmts: &mut Vec<Stmt>| -> Expr {
                    let (bnb, nb) = this.temp(jsast::array(Vec::new()));
                    let (bi, i_name) = this.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    let (be, e) = this.temp(Self::read_vec_slice_elem(
                        sb.clone(),
                        so.clone(),
                        i.clone(),
                        is_bstr_view,
                    ));
                    let mut loop_body = vec![be];
                    loop_body.extend(this.emit_rc_inc_for_elem(&elem_kind, e.clone()));
                    loop_body.push(jsast::expr_stmt(jsast::method_call(
                        nb.clone(),
                        "push",
                        vec![e],
                    )));
                    loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    stmts.push(bnb);
                    stmts.push(bi);
                    stmts.push(jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i, sl.clone()),
                        loop_body,
                    ));
                    nb
                };
                if packed {
                    let nb = emit_loop(self, &mut setup);
                    return Ok(Some(Lowered::Value(setup, info.wrap_vec_expr(nb, sl))));
                }
                let res_name = self.alloc_temp();
                let res_id = jsast::id(res_name.clone());
                let mut non_empty = Vec::new();
                let nb = emit_loop(self, &mut non_empty);
                non_empty.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(res_name.clone()),
                    info.wrap_vec_expr(nb, sl.clone()),
                ));
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, sl, jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(res_name),
                        empty_vec,
                    )],
                    non_empty,
                ));
                return Ok(Some(Lowered::Value(setup, res_id)));
            }
        }

        let res_name = self.alloc_temp();
        let res_id = jsast::id(res_name.clone());
        let non_empty_body = match info.storage {
            NativeVecStorage::Zst | NativeVecStorage::Utf16Str => return Ok(None),
            NativeVecStorage::JsArray { .. } => {
                // If `sb` is a JS Array (e.g. another `smi_arr_vec` or `Vec<Rc<T>>`),
                // `sb.slice(so, so + sl)` preserves packed array elements. Otherwise (e.g. a
                // TypedArray slice or ByteView), build a fresh JS `Array` via `[]` + `.push()`
                // so `v.buf` is NEVER a TypedArray.
                let (bnb, nb_name) = self.temp_var(jsast::undefined());
                let nb = jsast::id(nb_name.clone());
                let (bi, i_name) = self.temp_var(jsast::num(0));
                let i = jsast::id(i_name.clone());
                let from_other = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(nb_name.clone()),
                        jsast::array(Vec::new()),
                    ),
                    bi,
                    jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i.clone(), sl.clone()),
                        vec![
                            jsast::expr_stmt(jsast::method_call(
                                nb.clone(),
                                "push",
                                vec![Self::read_vec_slice_elem(
                                    sb.clone(),
                                    so.clone(),
                                    i,
                                    is_bstr_view,
                                )],
                            )),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ];
                let mut stmts = vec![bnb];
                if is_bstr_view {
                    stmts.extend(from_other);
                } else {
                    let is_js_arr =
                        jsast::method_call(jsast::id("Array"), "isArray", vec![sb.clone()]);
                    let from_arr = vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(nb_name),
                        jsast::method_call(
                            sb,
                            "slice",
                            vec![so.clone(), jsast::binary(jsast::BinOp::Add, so, sl.clone())],
                        ),
                    )];
                    stmts.push(jsast::if_else(is_js_arr, from_arr, from_other));
                }
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(res_name.clone()),
                    info.wrap_vec_expr(nb, sl.clone()),
                ));
                stmts
            }
            NativeVecStorage::TypedArray(kind) => {
                let (bnb, nb) = self.temp(kind.new_expr(sl.clone()));
                let slow_loop = self.typed_vec_copy_loop(nb.clone(), None, &sl, |i| {
                    Self::read_vec_slice_elem(sb.clone(), so.clone(), i, is_bstr_view)
                });
                let mut stmts = vec![bnb];
                if is_bstr_view {
                    stmts.extend(slow_loop);
                } else {
                    let is_same_ta_view = jsast::binary(
                        jsast::BinOp::And,
                        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![sb.clone()]),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::member(sb.clone(), "constructor"),
                            jsast::member(nb.clone(), "constructor"),
                        ),
                    );
                    let fast_set = vec![jsast::expr_stmt(jsast::method_call(
                        nb.clone(),
                        "set",
                        vec![
                            jsast::method_call(
                                sb,
                                "subarray",
                                vec![so.clone(), jsast::binary(jsast::BinOp::Add, so, sl.clone())],
                            ),
                            jsast::num(0),
                        ],
                    ))];
                    stmts.push(jsast::if_else(is_same_ta_view, fast_set, slow_loop));
                }
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(res_name.clone()),
                    jsast::object_of(vec![("buf", nb), ("len", sl.clone())]),
                ));
                stmts
            }
        };
        setup.push(jsast::if_else(
            jsast::binary(jsast::BinOp::StrictEq, sl, jsast::num(0)),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(res_name),
                empty_vec,
            )],
            non_empty_body,
        ));
        Ok(Some(Lowered::Value(setup, res_id)))
    }

    fn is_typed_array_u16_vec_op(&self, op: Option<&Op>, args: &[ValueId]) -> bool {
        if self.utf16_chains.typed_array_u16_values.is_empty() {
            return false;
        }
        op.and_then(|o| o.result)
            .is_some_and(|r| self.utf16_chains.typed_array_u16_values.contains(&r))
            || args
                .first()
                .is_some_and(|a| self.utf16_chains.typed_array_u16_values.contains(a))
    }

    fn ensure_temp_declared(&mut self, name: &str) {
        if !self.state.temps.iter().any(|t| t == name) {
            self.state.temps.push(name.to_owned());
        }
    }

    /// Peels `Copy`/`Move`/`Cast::Subtype` on a `[u16; 1]` array argument to recover the single
    /// `u16` SSA element when constructed by `Aggregate([v])` or `Repeat { v, .. }`.
    fn single_u16_array_elem(&self, mut arr_v: ValueId) -> Option<ValueId> {
        for _ in 0..8 {
            let def = self.def_of(arr_v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => arr_v = *src,
                OpKind::Aggregate {
                    variant: 0, fields, ..
                } if fields.len() == 1 => return Some(fields[0]),
                OpKind::Repeat { v, .. } => return Some(*v),
                _ => return None,
            }
        }
        None
    }

    /// Canonicalizes a `u16` SSA value for dominating `String.fromCharCode` CSE, rejecting
    /// constants and inlined `CellLoad`s (whose mutable cells could be overwritten between uses).
    fn canonical_u16_cse_root(&self, mut v: ValueId) -> Option<ValueId> {
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Const(_) => return None,
                OpKind::CellLoad(_) if self.is_inline(v) => return None,
                _ => break,
            }
        }
        Some(v)
    }

    /// Extracts `(canonical_u16_root, is_unconditional_producer)` if `cand` is a `Utf16Str` op
    /// that computes `String.fromCharCode(u16)`.
    fn u16_from_char_code_site(&self, cand: &Op) -> Option<(ValueId, bool)> {
        if let OpKind::NativeVec(nv) = &cand.kind {
            if !matches!(nv.meta.storage, NativeVecStorage::Utf16Str) {
                return None;
            }
            return match nv.action {
                NativeVecAction::Push { elem, .. } => {
                    Some((self.canonical_u16_cse_root(elem)?, true))
                }
                NativeVecAction::FromArray { array } => {
                    let arr_ty = self.ty_of(array).ok()?;
                    let Some(TypeKind::Array { element, length: 1 }) =
                        self.table.get(self.table.peeled(arr_ty)).map(|d| &d.kind)
                    else {
                        return None;
                    };
                    if !crate::analysis::utf16_str::is_u16_ty(self.table, *element) {
                        return None;
                    }
                    let u16_v = self.single_u16_array_elem(array)?;
                    Some((self.canonical_u16_cse_root(u16_v)?, true))
                }
                NativeVecAction::Resize { fill, .. } => {
                    Some((self.canonical_u16_cse_root(fill)?, false))
                }
                _ => None,
            };
        }
        let OpKind::Call {
            semantic: mires_object::jir::semantic::CallSemantic::Standard(std_op),
            args,
            ..
        } = &cand.kind
        else {
            return None;
        };
        match *std_op {
            StandardOperation::NativeVecPush => {
                let [vec_ref, val_v] = args.as_slice() else {
                    return None;
                };
                if self.utf16_chains.typed_array_u16_values.contains(vec_ref) {
                    return None;
                }
                let vec_ty = value::pointee_of(self.table, self.ty_of(*vec_ref).ok()?)?;
                if !crate::analysis::utf16_str::is_u16_vec_ty(self.table, vec_ty) {
                    return None;
                }
                Some((self.canonical_u16_cse_root(*val_v)?, true))
            }
            StandardOperation::NativeVecFromArray => {
                let [arr_v] = args.as_slice() else {
                    return None;
                };
                if cand
                    .result
                    .is_some_and(|r| self.utf16_chains.typed_array_u16_values.contains(&r))
                {
                    return None;
                }
                let arr_ty = self.ty_of(*arr_v).ok()?;
                let Some(TypeKind::Array { element, length: 1 }) =
                    self.table.get(self.table.peeled(arr_ty)).map(|d| &d.kind)
                else {
                    return None;
                };
                if !crate::analysis::utf16_str::is_u16_ty(self.table, *element) {
                    return None;
                }
                let u16_v = self.single_u16_array_elem(*arr_v)?;
                Some((self.canonical_u16_cse_root(u16_v)?, true))
            }
            StandardOperation::VecResize => {
                let [vec_ref, _, val_v] = args.as_slice() else {
                    return None;
                };
                if self.utf16_chains.typed_array_u16_values.contains(vec_ref) {
                    return None;
                }
                let vec_ty = value::pointee_of(self.table, self.ty_of(*vec_ref).ok()?)?;
                if !crate::analysis::utf16_str::is_u16_vec_ty(self.table, vec_ty) {
                    return None;
                }
                // `VecResize` only evaluates `String.fromCharCode` inside `if (nl > ol)`.
                Some((self.canonical_u16_cse_root(*val_v)?, false))
            }
            _ => None,
        }
    }

    /// Resolves `(block, op_index)` for `op` (handling inlined ops whose `cur_op_loc` points at
    /// their consumer or `None` at a terminator).
    fn locate_op_for_cse(&self, op: Option<&Op>) -> Option<(mires_jir_ssa::repr::RBlockId, u32)> {
        if let Some(res) = op.and_then(|o| o.result) {
            if let Some((bb, oi)) = self.state.cur_op_loc {
                if self.func.blocks[bb]
                    .all_ops()
                    .nth(oi as usize)
                    .is_some_and(|cand| cand.result == Some(res))
                {
                    return Some((bb, oi));
                }
            }
            for (bb, block) in self.func.blocks.iter_enumerated() {
                for (oi, cand) in block.all_ops().enumerate() {
                    if cand.result == Some(res) {
                        return Some((bb, oi as u32));
                    }
                }
            }
            return None;
        }
        self.state.cur_op_loc
    }

    /// Effective execution `(oi, is_invoke)` within `bb` for an op that is guaranteed to execute
    /// unconditionally when `bb` runs (walking single-use inlined chains through eager ops).
    fn unconditional_exec_loc_in_block(
        &self,
        bb: mires_jir_ssa::repr::RBlockId,
        oi: u32,
    ) -> Option<(u32, bool)> {
        let block = &self.func.blocks[bb];
        let mut cur_oi = oi as usize;
        let op = block.all_ops().nth(cur_oi)?;
        let Some(mut cur_val) = op.result else {
            return Some((oi, block.is_invoke_op(cur_oi)));
        };
        if !self.is_inline(cur_val) {
            return Some((oi, block.is_invoke_op(cur_oi)));
        }
        for _ in 0..16 {
            let mut op_consumer: Option<(usize, &Op)> = None;
            let mut op_use_count = 0usize;
            for (ci, cand) in block.all_ops().enumerate() {
                let mut hits = 0usize;
                cand.kind.for_each_use(|u| {
                    if u == cur_val {
                        hits += 1;
                    }
                });
                if hits > 0 {
                    op_use_count += hits;
                    op_consumer = Some((ci, cand));
                }
            }
            let mut term_use_count = 0usize;
            block.term.for_each_use(|u| {
                if u == cur_val {
                    term_use_count += 1;
                }
            });
            if op_use_count + term_use_count != 1 {
                return None;
            }
            if term_use_count == 1 {
                let term_eager = match &block.term {
                    mires_jir_ssa::repr::RTerm::Return(Some(v))
                    | mires_jir_ssa::repr::RTerm::Throw(Some(v))
                    | mires_jir_ssa::repr::RTerm::Switch { scrut: v, .. } => *v == cur_val,
                    mires_jir_ssa::repr::RTerm::Goto(t) => t.args.contains(&cur_val),
                    _ => false,
                };
                return term_eager.then_some((block.all_ops().count() as u32, false));
            }
            let (ci, cand) = op_consumer?;
            if ci <= cur_oi {
                return None;
            }
            let eager = matches!(
                &cand.kind,
                OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::CellStore { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Binary { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::Call {
                        semantic: mires_object::jir::semantic::CallSemantic::Ordinary
                            | mires_object::jir::semantic::CallSemantic::Standard(_),
                        ..
                    }
            );
            if !eager {
                return None;
            }
            cur_oi = ci;
            match cand.result {
                Some(next_v) if self.is_inline(next_v) => cur_val = next_v,
                _ => return Some((ci as u32, block.is_invoke_op(ci))),
            }
        }
        None
    }

    fn u16_cse_temp_name(&self, canon: ValueId) -> String {
        let mut name = format!("$fc{}", canon.0);
        while self.plan.names.values().any(|n| n == &name)
            || self.plan.cell_names.values().any(|n| n == &name)
        {
            name.push('_');
        }
        name
    }

    /// Common-subexpression elimination for repeated `String.fromCharCode(u16)` on the same
    /// canonical `u16` SSA value across a basic block or dominating CFG path in optimized
    /// `Utf16Str` mode. Returns either `$fcN` (dominated reuse) or `($fcN = String.fromCharCode(v))`
    /// (first dominating producer), requiring zero prelude statements so it works cleanly for both
    /// inlined and non-inlined calls.
    fn try_cse_u16_from_char_code(
        &mut self,
        op: Option<&Op>,
        val_v: ValueId,
        val_expr: &Expr,
        can_produce: bool,
    ) -> Option<Expr> {
        if !self.opts.is_optimized() || !self.utf16_str_enabled() {
            return None;
        }
        if super::super::ast_util::expr_has_side_effect(val_expr) {
            return None;
        }
        let canon = self.canonical_u16_cse_root(val_v)?;
        let (cur_bb, cur_oi) = self.locate_op_for_cse(op)?;
        let (cur_eff_oi, cur_is_invoke) = self.unconditional_exec_loc_in_block(cur_bb, cur_oi)?;
        let cfg = crate::opt::cfg::Cfg::of(self.func);
        let dominates_site = |prod_bb: mires_jir_ssa::repr::RBlockId,
                              prod_eff_oi: u32,
                              prod_is_invoke: bool,
                              use_bb: mires_jir_ssa::repr::RBlockId,
                              use_eff_oi: u32|
         -> bool {
            if prod_bb == use_bb {
                return prod_eff_oi < use_eff_oi;
            }
            if !prod_is_invoke {
                return cfg.doms.dominates(prod_bb, use_bb);
            }
            matches!(
                &self.func.blocks[prod_bb].term,
                mires_jir_ssa::repr::RTerm::Invoke { normal, unwind, .. }
                    if normal.block != unwind.block && cfg.doms.dominates(normal.block, use_bb)
            )
        };

        let temp_name = self.u16_cse_temp_name(canon);

        // 1. Check whether any strictly dominating unconditional producer already computed `$fcN`.
        let mut walk_bb = Some(cur_bb);
        while let Some(bb) = walk_bb {
            for (oi_usize, cand) in self.func.blocks[bb].all_ops().enumerate() {
                let oi = oi_usize as u32;
                let Some((cand_canon, is_prod)) = self.u16_from_char_code_site(cand) else {
                    continue;
                };
                if !is_prod || cand_canon != canon {
                    continue;
                }
                let Some((prod_eff_oi, prod_is_invoke)) =
                    self.unconditional_exec_loc_in_block(bb, oi)
                else {
                    continue;
                };
                if dominates_site(bb, prod_eff_oi, prod_is_invoke, cur_bb, cur_eff_oi) {
                    self.ensure_temp_declared(&temp_name);
                    return Some(jsast::id(temp_name));
                }
            }
            walk_bb = cfg.doms.idom[bb];
        }

        // 2. Otherwise, if THIS op is an unconditional producer and dominates at least one later
        //    `String.fromCharCode(canon)` consumer, assign `$fcN` inline.
        if !can_produce {
            return None;
        }
        let mut has_later_dominated_use = false;
        'scan: for (bb_id, block) in self.func.blocks.iter_enumerated() {
            if bb_id != cur_bb && !cfg.doms.dominates(cur_bb, bb_id) {
                continue;
            }
            for (oi_usize, cand) in block.all_ops().enumerate() {
                let oi = oi_usize as u32;
                let Some((cand_canon, _)) = self.u16_from_char_code_site(cand) else {
                    continue;
                };
                if cand_canon != canon {
                    continue;
                }
                let Some((use_eff_oi, _)) = self.unconditional_exec_loc_in_block(bb_id, oi) else {
                    continue;
                };
                if dominates_site(cur_bb, cur_eff_oi, cur_is_invoke, bb_id, use_eff_oi) {
                    has_later_dominated_use = true;
                    break 'scan;
                }
            }
        }
        if !has_later_dominated_use {
            return None;
        }
        self.ensure_temp_declared(&temp_name);
        let call = jsast::method_call(jsast::id("String"), "fromCharCode", vec![val_expr.clone()]);
        Some(jsast::assign(jsast::AssignTarget::ident(temp_name), call))
    }

    fn is_copy_of_array_val(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(_) => return true,
                OpKind::Move(src) => v = *src,
                _ => return false,
            }
        }
        false
    }

    /// Returns the shared frozen empty-array sentinel `__rt._nv_ea(align)`, hoisting it to a
    /// module-level `const $nv_ea_{align}` binding in linked optimized builds.
    fn nv_ea_expr(&mut self, align: u64) -> Expr {
        let expr = call_rt(ShimHelper::NvEa, vec![jsast::num(align as f64)]);
        if !self.plans.items.is_empty() && self.opts.is_optimized() {
            let name = format!("$nv_ea_{align}");
            self.state
                .hoisted_consts
                .entry(crate::item::JsName::from(name.as_str()))
                .or_insert(expr);
            jsast::id(name)
        } else {
            expr
        }
    }

    /// Empty native `Vec<T, Global>` literal honoring `info.storage` (including per-vec
    /// `TypedArray(U16)` overrides under `Utf16StrPlan` and hoisted `$nv_ea_{align}` sentinels).
    fn empty_native_vec_expr_for_info(&mut self, info: &NativeVecInfo) -> Expr {
        match info.storage {
            NativeVecStorage::Zst => {
                jsast::object_of(vec![("buf", jsast::undefined()), ("len", jsast::num(0))])
            }
            NativeVecStorage::Utf16Str => {
                jsast::object_of(vec![("buf", jsast::string("")), ("len", jsast::num(0))])
            }
            NativeVecStorage::TypedArray(kind) => jsast::object_of(vec![
                (
                    "buf",
                    call_rt(
                        ShimHelper::NvEt,
                        vec![jsast::num(f64::from(kind.raw_tag()))],
                    ),
                ),
                ("len", jsast::num(0)),
            ]),
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Bare,
                ..
            } => jsast::array(Vec::new()),
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed,
                ..
            } => jsast::object_of(vec![
                ("buf", jsast::array(Vec::new())),
                ("len", jsast::num(0)),
            ]),
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let buf = self.nv_ea_expr(info.align);
                jsast::object_of(vec![("buf", buf), ("len", jsast::num(0))])
            }
        }
    }

    /// Lowers universal flat `Vec<T, Global>` hooks (`StandardOperation::is_native_vec`) directly
    /// at call sites when `self.heap().native_vec_enabled` holds.
    pub(in super::super) fn lower_native_vec_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(vec_ty) = resolve_vec_call_target(self, op, operation, args)? else {
            return Ok(None);
        };
        let Some(info) = NativeVecInfo::from_vec_ty_for_op(self, vec_ty, op, args) else {
            return Ok(None);
        };
        self.lower_native_vec_call_with_info(op, &info, operation, args)
    }

    /// Mechanical lowering of universal flat `Vec<T, Global>` core hooks from pre-resolved
    /// [`NativeVecInfo`] without re-querying `HeapPlan` or `SoaPlan`.
    pub(in super::super) fn lower_native_vec_call_with_info(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecNew
            | StandardOperation::NativeVecWithCapacity
            | StandardOperation::NativeVecFromElemZeroed
            | StandardOperation::NativeVecFromArray
            | StandardOperation::NativeVecFromRawParts => {
                self.lower_native_vec_construct(op, info, operation, args)
            }
            StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::VecAsSlice
            | StandardOperation::NativeVecAsMutSlice => {
                let norm = if operation == StandardOperation::VecAsSlice {
                    StandardOperation::NativeVecAsSlice
                } else {
                    operation
                };
                self.lower_native_vec_slice_access(op, info, norm, args)
            }
            StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecTryShrinkTo
            | StandardOperation::NativeVecGrowOne => {
                self.lower_native_vec_capacity(info, operation, args)
            }
            StandardOperation::NativeVecPush | StandardOperation::NativeVecPushMut => {
                self.lower_native_vec_push(op, info, operation, args)
            }
            StandardOperation::NativeVecPop => self.lower_native_vec_pop(op, info, args),
            StandardOperation::NativeVecIntoBoxedSlice => {
                self.lower_native_vec_into_boxed_slice(info, args)
            }
            _ => Ok(None),
        }
    }

    fn lower_native_vec_construct(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecNew => {
                let empty = self.empty_native_vec_expr_for_info(info);
                Ok(Some(Lowered::value(empty)))
            }
            StandardOperation::NativeVecWithCapacity => {
                self.lower_native_vec_with_capacity(info, args)
            }
            StandardOperation::NativeVecFromElemZeroed => {
                self.lower_native_vec_from_elem_zeroed(info, args)
            }
            StandardOperation::NativeVecFromArray => {
                self.lower_native_vec_from_array(op, info, args)
            }
            StandardOperation::NativeVecFromRawParts => {
                self.lower_native_vec_from_raw_parts(info, args)
            }
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_with_capacity(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [cap_v] = args else {
            return Ok(None);
        };
        if matches!(info.storage, NativeVecStorage::Zst) {
            let cap_e = self.expr_of(*cap_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&cap_e) {
                setup.push(jsast::expr_stmt(cap_e));
            }
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![("buf", jsast::undefined()), ("len", jsast::num(0))]),
            )));
        }
        if let Some(c) = self.const_scalar_u128(*cap_v) {
            if c == 0 {
                let empty = self.empty_native_vec_expr_for_info(info);
                return Ok(Some(Lowered::value(empty)));
            }
            if c <= u128::from(info.max_elems) {
                let buf = match info.storage {
                    NativeVecStorage::Zst => unreachable!("handled above"),
                    NativeVecStorage::Utf16Str => jsast::string(""),
                    NativeVecStorage::TypedArray(kind) => kind.new_expr(jsast::num(c as f64)),
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                        ..
                    } => jsast::array(Vec::new()),
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Sparse,
                        ..
                    } if c <= 8 => jsast::array(vec![jsast::undefined(); c as usize]),
                    NativeVecStorage::JsArray {
                        mode: NativeVecArrayMode::Sparse,
                        ..
                    } => {
                        // Never emit `new Array(c)` (`HOLEY_ELEMENTS` permanently degrades V8
                        // array accesses); delegate to `__rt.nv_with_cap_arr` (`[]` + `.push`).
                        return Ok(Some(Lowered::value(call_rt(
                            ShimHelper::NvWithCapArr,
                            vec![
                                jsast::num(c as f64),
                                jsast::num(info.align as f64),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))));
                    }
                };
                return Ok(Some(Lowered::value(info.wrap_vec_expr(buf, jsast::num(0)))));
            }
        }
        let cap = self.expr_of(*cap_v)?;
        match info.storage {
            NativeVecStorage::Zst => unreachable!("handled above"),
            NativeVecStorage::Utf16Str => {
                let mut setup = Vec::new();
                let cap = self.bind_atom(&mut setup, cap).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, cap, jsast::num(info.max_elems as f64)),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", jsast::string("")), ("len", jsast::num(0))]),
                )))
            }
            NativeVecStorage::TypedArray(kind) => Ok(Some(Lowered::value(call_rt(
                kind.with_cap_helper(),
                vec![cap, jsast::num(info.max_elems as f64)],
            )))),
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let mut setup = Vec::new();
                let cap = self.bind_atom(&mut setup, cap).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, cap, jsast::num(info.max_elems as f64)),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    info.wrap_vec_expr(jsast::array(Vec::new()), jsast::num(0)),
                )))
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvWithCapArr,
                vec![
                    cap,
                    jsast::num(info.align as f64),
                    jsast::num(info.max_elems as f64),
                ],
            )))),
        }
    }

    fn const_scalar_u128_peeled(&self, mut v: ValueId) -> Option<u128> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    return Some(*bits);
                }
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return None,
            }
        }
        None
    }

    /// Returns `true` iff `variant` of enum `peeled_elem` is a unit variant (zero non-ZST fields)
    /// that lowers to a shareable, immutable JS primitive / `null` / `0` (or immutable `$sn`
    /// sentinel when `!tracked`), so repeating it across `N` `Vec` slots cannot alias mutable
    /// objects, needs no `Clone`, and has zero drop or `_boxes` tracking effect.
    ///
    /// Fails closed on tagged-object enums (`WireEnumRepr::Tag { fieldless: false }`,
    /// `IntTag { fieldless: false }`, `State`, `ErrBox`) where unit variants allocate mutable
    /// `{ TAG: ... }` objects.
    fn is_immutable_unit_enum_variant(
        &self,
        peeled_elem: TypeId,
        variant: VariantIdx,
        tracked: bool,
    ) -> bool {
        let Some(v_desc) = self.table.variants(peeled_elem).get(variant.as_usize()) else {
            return false;
        };
        if v_desc.fields.iter().any(|f| !self.table.is_zst(f.ty)) {
            return false;
        }
        match self.table.enum_repr(peeled_elem) {
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { none_variant, .. }
                | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
            )) => variant == none_variant,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
                none_variant,
                ..
            })) => !tracked && variant == none_variant,
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => tu
                .variant(variant)
                .is_some_and(|tv| tv.field_idx().is_none() && tv.tag == TypeofTag::Null),
            Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti))) => ti
                .variant(variant)
                .is_some_and(|tv| tv.field_idx().is_none()),
            Some(
                EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
                | EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true }),
            ) => true,
            _ => false,
        }
    }

    /// Returns `true` iff SSA value `val_v` is statically proven to be a constant immutable JS
    /// value (`null`, `0`, `false`, primitive scalar, or shareable unit enum variant like
    /// `Option::<T>::None` under `NullNiche`) with zero aliasing, zero clone effect, and zero
    /// drop effect when replicated across `N` `Vec` slots.
    fn is_const_immutable_vec_fill_val(
        &self,
        mut val_v: ValueId,
        peeled_elem: TypeId,
        tracked: bool,
    ) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(val_v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => val_v = *src,
                OpKind::Const(ConstTree::Variant { variant, fields }) => {
                    return fields.iter().all(|f| matches!(f, ConstTree::Unit))
                        && self.is_immutable_unit_enum_variant(peeled_elem, *variant, tracked);
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    fields,
                    ..
                } => {
                    return self.table.peeled(*ty) == peeled_elem
                        && matches!(
                            self.table.get(peeled_elem).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Enum { .. },
                                ..
                            })
                        )
                        && fields
                            .iter()
                            .all(|&f| self.ty_of(f).is_ok_and(|fty| self.table.is_zst(fty)))
                        && self.is_immutable_unit_enum_variant(
                            peeled_elem,
                            VariantIdx(*variant),
                            tracked,
                        );
                }
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    let Some(desc) = self.table.get(peeled_elem) else {
                        return false;
                    };
                    return match &desc.kind {
                        TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Float(_)
                        | TypeKind::Integer {
                            width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                            ..
                        } => true,
                        TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        } => match self.table.enum_repr(peeled_elem) {
                            Some(EnumRepr::Specialized(
                                SpecializedEnumRepr::NullNiche { none_variant, .. }
                                | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
                            )) => {
                                *bits == 0
                                    && self
                                        .table
                                        .variants(peeled_elem)
                                        .get(none_variant.as_usize())
                                        .is_some_and(|v| {
                                            v.fields.iter().all(|f| self.table.is_zst(f.ty))
                                                && v.logical_discr == 0
                                        })
                            }
                            Some(
                                EnumRepr::Specialized(SpecializedEnumRepr::IntTag {
                                    fieldless: true,
                                })
                                | EnumRepr::Wire(
                                    WireEnumRepr::Number { .. }
                                    | WireEnumRepr::Tag { fieldless: true },
                                ),
                            ) => true,
                            _ => false,
                        },
                        _ => false,
                    };
                }
                _ => return false,
            }
        }
        false
    }

    /// Builds a `PACKED_ELEMENTS` / `PACKED_SMI_ELEMENTS` bare array via `[]` + `.push(val)` loop.
    /// Never emits `new Array(n).fill(val)` (which permanently creates `HOLEY_ELEMENTS` in V8).
    fn emit_bare_packed_fill_loop(
        &mut self,
        setup: &mut Vec<Stmt>,
        count: Expr,
        val: Expr,
    ) -> Expr {
        let (bb, b) = self.temp(jsast::array(Vec::new()));
        let (bi, i_name) = self.temp_var(jsast::num(0));
        let i = jsast::id(i_name.clone());
        setup.push(bb);
        setup.push(bi);
        setup.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, i, count),
            vec![
                jsast::expr_stmt(jsast::method_call(b.clone(), "push", vec![val])),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
            ],
        ));
        b
    }

    /// Lowers `alloc::vec::from_elem(elem, n)` (`vec![elem; n]`) for trivial-clone elements
    /// directly onto native `TypedArray` / `JsArray` / `Zst` storage without invoking Rust's
    /// out-of-line `SpecFromElem` push loop.
    ///
    /// Preserves exact IEEE-754 `-0.0` vs `+0.0` semantics (only `+0.0` / zero-bit scalars skip
    /// `.fill()`), left-to-right argument evaluation (`elem` before `n`), empty-vec sentinel on
    /// `n === 0`, capacity overflow panics on `n > max_elems`, and fails closed on indirect or
    /// droppable/clonable elements so object references can never alias across slots.
    fn lower_native_vec_from_elem(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let (elem_v, n_v) = match args {
            [e, n] => (*e, *n),
            [e, n, alloc] if self.ty_of(*alloc).is_ok_and(|ty| self.table.is_zst(ty)) => (*e, *n),
            _ => return Ok(None),
        };
        if self.table.peeled(self.ty_of(elem_v)?) != info.peeled_elem {
            return Ok(None);
        }
        match info.storage {
            NativeVecStorage::Utf16Str => Ok(None),
            NativeVecStorage::Zst => {
                if self
                    .table
                    .get(info.elem_ty)
                    .is_none_or(|d| d.layout.needs_drop())
                {
                    return Ok(None);
                }
                let elem_expr = self.expr_of(elem_v)?;
                let mut setup = Vec::new();
                if !jsast::is_droppable(&elem_expr) {
                    setup.push(jsast::expr_stmt(elem_expr));
                }
                let n = self.expr_of(n_v)?;
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", jsast::undefined()), ("len", n)]),
                )))
            }
            NativeVecStorage::TypedArray(kind) => {
                let elem_expr = self.expr_of(elem_v)?;
                let is_const_pos_zero = (self.const_scalar_u128_peeled(elem_v) == Some(0)
                    || matches!(elem_expr, Expr::Num(n) if n.to_bits() == 0))
                    && jsast::is_droppable(&elem_expr)
                    && crate::analysis::heap::ta_zero_is_numeric_zero(
                        self.table,
                        self.interns,
                        info.elem_ty,
                    );
                if is_const_pos_zero {
                    if let Some(c) = self.const_scalar_u128_peeled(n_v) {
                        if c == 0 {
                            let empty = self.empty_native_vec_expr_for_info(info);
                            return Ok(Some(Lowered::value(empty)));
                        }
                        if c <= u128::from(info.max_elems) {
                            return Ok(Some(Lowered::value(jsast::object_of(vec![
                                ("buf", kind.new_expr(jsast::num(c as f64))),
                                ("len", jsast::num(c as f64)),
                            ]))));
                        }
                    }
                    let n = self.expr_of(n_v)?;
                    return Ok(Some(Lowered::value(call_rt(
                        kind.zeroed_helper(),
                        vec![n, jsast::num(info.max_elems as f64)],
                    ))));
                }
                if let Some(c) = self.const_scalar_u128_peeled(n_v) {
                    if c == 0 {
                        let empty = self.empty_native_vec_expr_for_info(info);
                        let setup = if jsast::is_droppable(&elem_expr) {
                            Vec::new()
                        } else {
                            vec![jsast::expr_stmt(elem_expr)]
                        };
                        return Ok(Some(Lowered::Value(setup, empty)));
                    }
                    if c <= u128::from(info.max_elems) {
                        let mut setup = Vec::new();
                        let elem_val = if jsast::is_droppable(&elem_expr) {
                            elem_expr
                        } else {
                            self.bind_atom(&mut setup, elem_expr).into_expr()
                        };
                        let (bind_b, b) = self.temp(kind.new_expr(jsast::num(c as f64)));
                        setup.push(bind_b);
                        setup.push(jsast::expr_stmt(jsast::method_call(
                            b.clone(),
                            "fill",
                            vec![elem_val],
                        )));
                        return Ok(Some(Lowered::Value(
                            setup,
                            jsast::object_of(vec![("buf", b), ("len", jsast::num(c as f64))]),
                        )));
                    }
                }
                let mut setup = Vec::new();
                let elem_atom = self.bind_atom(&mut setup, elem_expr).into_expr();
                let n = self.expr_of(n_v)?;
                let n_atom = self.bind_atom(&mut setup, n).into_expr();
                let (bind_v, v) = self.temp(call_rt(
                    kind.zeroed_helper(),
                    vec![n_atom.clone(), jsast::num(info.max_elems as f64)],
                ));
                setup.push(bind_v);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, n_atom, jsast::num(0)),
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![elem_atom],
                    ))],
                ));
                Ok(Some(Lowered::Value(setup, v)))
            }
            NativeVecStorage::JsArray {
                mode,
                tracked,
                needs_drop,
            } => {
                let packed = mode.is_packed();
                let bare = mode.is_bare();
                let const_immut =
                    self.is_const_immutable_vec_fill_val(elem_v, info.peeled_elem, tracked);
                if !const_immut
                    && (tracked
                        || needs_drop
                        || self.table.is_indirect(info.peeled_elem)
                        || self.table.needs_clone(info.elem_ty)
                        || self
                            .table
                            .get(info.elem_ty)
                            .is_none_or(|d| d.layout.needs_drop()))
                {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let elem_expr = self.expr_of(elem_v)?;
                if const_immut
                    && self.const_scalar_u128_peeled(n_v) == Some(0)
                    && jsast::is_droppable(&elem_expr)
                {
                    let empty = self.empty_native_vec_expr_for_info(info);
                    return Ok(Some(Lowered::value(empty)));
                }
                let elem_val = if jsast::is_droppable(&elem_expr) {
                    elem_expr
                } else {
                    self.bind_atom(&mut setup, elem_expr).into_expr()
                };
                if bare {
                    if let Some(c) = self.const_scalar_u128_peeled(n_v) {
                        if c == 0 {
                            return Ok(Some(Lowered::Value(setup, jsast::array(Vec::new()))));
                        }
                        if c <= 32
                            && (c <= 8
                                || matches!(
                                    elem_val,
                                    Expr::Null | Expr::Bool(_) | Expr::Num(_) | Expr::Undefined
                                ))
                        {
                            // Up to 32 pure literal elements: V8 compiles an array literal into a
                            // single `PACKED_ELEMENTS` / `PACKED_SMI_ELEMENTS` boilerplate copy
                            // (~8x faster than `new Array(32).fill(v)` or a `.push()` loop).
                            let val = self.bind_atom(&mut setup, elem_val).into_expr();
                            return Ok(Some(Lowered::Value(
                                setup,
                                jsast::array(vec![val; c as usize]),
                            )));
                        }
                        if c <= u128::from(info.max_elems) {
                            let val = self.bind_atom(&mut setup, elem_val).into_expr();
                            let b = self.emit_bare_packed_fill_loop(
                                &mut setup,
                                jsast::num(c as f64),
                                val,
                            );
                            return Ok(Some(Lowered::Value(setup, b)));
                        }
                    }
                    let n = self.expr_of(n_v)?;
                    let n_atom = self.bind_atom(&mut setup, n).into_expr();
                    let val = self.bind_atom(&mut setup, elem_val).into_expr();
                    setup.push(jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            n_atom.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                    ));
                    let b = self.emit_bare_packed_fill_loop(&mut setup, n_atom, val);
                    return Ok(Some(Lowered::Value(setup, b)));
                }
                let n = self.expr_of(n_v)?;
                let call = if packed {
                    call_rt(
                        ShimHelper::NvZeroedArrP,
                        vec![n, jsast::num(info.max_elems as f64), elem_val],
                    )
                } else {
                    call_rt(
                        ShimHelper::NvZeroedArr,
                        vec![
                            n,
                            jsast::num(info.align as f64),
                            jsast::num(info.max_elems as f64),
                            elem_val,
                        ],
                    )
                };
                Ok(Some(Lowered::Value(setup, call)))
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive backing-storage dispatch for NativeVecFromElemZeroed across ZST/UTF-16/TypedArray/packed/bare JsArray"
    )]
    fn lower_native_vec_from_elem_zeroed(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [n_v] = args else {
            return Ok(None);
        };
        match info.storage {
            NativeVecStorage::Zst => {
                let n = self.expr_of(*n_v)?;
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", n),
                ]))))
            }
            NativeVecStorage::Utf16Str => {
                if let Some(c) = self.const_scalar_u128(*n_v) {
                    if c == 0 {
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            ("buf", jsast::string("")),
                            ("len", jsast::num(0)),
                        ]))));
                    }
                    if c <= u128::from(info.max_elems) {
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            (
                                "buf",
                                jsast::method_call(
                                    jsast::string("\0"),
                                    "repeat",
                                    vec![jsast::num(c as f64)],
                                ),
                            ),
                            ("len", jsast::num(c as f64)),
                        ]))));
                    }
                }
                let mut setup = Vec::new();
                let n = self.expr_of(*n_v)?;
                let n_atom = self.bind_atom(&mut setup, n).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        n_atom.clone(),
                        jsast::num(info.max_elems as f64),
                    ),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        (
                            "buf",
                            jsast::method_call(jsast::string("\0"), "repeat", vec![n_atom.clone()]),
                        ),
                        ("len", n_atom),
                    ]),
                )))
            }
            NativeVecStorage::TypedArray(kind) => {
                if crate::analysis::heap::ta_zero_is_numeric_zero(
                    self.table,
                    self.interns,
                    info.elem_ty,
                ) {
                    if let Some(c) = self.const_scalar_u128(*n_v) {
                        if c == 0 {
                            let empty = self.empty_native_vec_expr_for_info(info);
                            return Ok(Some(Lowered::value(empty)));
                        }
                        if c <= u128::from(info.max_elems) {
                            return Ok(Some(Lowered::value(jsast::object_of(vec![
                                ("buf", kind.new_expr(jsast::num(c as f64))),
                                ("len", jsast::num(c as f64)),
                            ]))));
                        }
                    }
                    let n = self.expr_of(*n_v)?;
                    return Ok(Some(Lowered::value(call_rt(
                        kind.zeroed_helper(),
                        vec![n, jsast::num(info.max_elems as f64)],
                    ))));
                }
                // Non-zero numeric JS representation for all-zero bytes (e.g. a fieldless `IntTag`
                // enum whose zero-byte variant has index != 0): allocate TypedArray and `.fill(zero)`.
                let Some(zero) = self.zero_value_for_heap_plan(info.elem_ty, self.heap()) else {
                    return Ok(None);
                };
                if let Some(c) = self.const_scalar_u128(*n_v) {
                    if c == 0 {
                        let empty = self.empty_native_vec_expr_for_info(info);
                        return Ok(Some(Lowered::value(empty)));
                    }
                    if c <= u128::from(info.max_elems) {
                        let (bind_b, b) = self.temp(kind.new_expr(jsast::num(c as f64)));
                        let setup = vec![
                            bind_b,
                            jsast::expr_stmt(jsast::method_call(b.clone(), "fill", vec![zero])),
                        ];
                        return Ok(Some(Lowered::Value(
                            setup,
                            jsast::object_of(vec![("buf", b), ("len", jsast::num(c as f64))]),
                        )));
                    }
                }
                let n = self.expr_of(*n_v)?;
                let mut setup = Vec::new();
                let n_atom = self.bind_atom(&mut setup, n).into_expr();
                let (bind_v, v) = self.temp(call_rt(
                    kind.zeroed_helper(),
                    vec![n_atom.clone(), jsast::num(info.max_elems as f64)],
                ));
                setup.push(bind_v);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, n_atom, jsast::num(0)),
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![zero],
                    ))],
                ));
                Ok(Some(Lowered::Value(setup, v)))
            }
            NativeVecStorage::JsArray { mode, tracked, .. } => {
                let packed = mode.is_packed();
                let bare = mode.is_bare();
                let Some(zero) = self.zero_value_for_heap_plan(info.elem_ty, self.heap()) else {
                    return Ok(None);
                };
                if bare {
                    if !self.table.is_indirect(info.peeled_elem) {
                        if let Some(c) = self.const_scalar_u128(*n_v) {
                            if c == 0 {
                                return Ok(Some(Lowered::value(jsast::array(Vec::new()))));
                            }
                            if c <= 32
                                && (c <= 8
                                    || matches!(
                                        zero,
                                        Expr::Null | Expr::Bool(_) | Expr::Num(_) | Expr::Undefined
                                    ))
                            {
                                return Ok(Some(Lowered::value(jsast::array(vec![
                                    zero;
                                    c as usize
                                ]))));
                            }
                            if c <= u128::from(info.max_elems) {
                                let mut setup = Vec::new();
                                let val = self.bind_atom(&mut setup, zero).into_expr();
                                let b = self.emit_bare_packed_fill_loop(
                                    &mut setup,
                                    jsast::num(c as f64),
                                    val,
                                );
                                return Ok(Some(Lowered::Value(setup, b)));
                            }
                        }
                        let mut setup = Vec::new();
                        let n = self.expr_of(*n_v)?;
                        let n_atom = self.bind_atom(&mut setup, n).into_expr();
                        let val = self.bind_atom(&mut setup, zero).into_expr();
                        setup.push(jsast::if_(
                            jsast::binary(
                                jsast::BinOp::Gt,
                                n_atom.clone(),
                                jsast::num(info.max_elems as f64),
                            ),
                            vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                        ));
                        let b = self.emit_bare_packed_fill_loop(&mut setup, n_atom, val);
                        return Ok(Some(Lowered::Value(setup, b)));
                    }
                    let mut setup = Vec::new();
                    let n = self.expr_of(*n_v)?;
                    let n_atom = self.bind_atom(&mut setup, n).into_expr();
                    setup.push(jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            n_atom.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                    ));
                    let (bb, b) = self.temp(jsast::array(Vec::new()));
                    let (bi, i_name) = self.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    setup.push(bb);
                    setup.push(bi);
                    let mut loop_body = Vec::new();
                    if tracked {
                        loop_body.push(Self::write_arr_slot_stmt(b.clone(), i.clone(), zero, true));
                    } else {
                        loop_body.push(jsast::expr_stmt(jsast::method_call(
                            b.clone(),
                            "push",
                            vec![zero],
                        )));
                    }
                    loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    setup.push(jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i, n_atom),
                        loop_body,
                    ));
                    return Ok(Some(Lowered::Value(setup, b)));
                }
                let n = self.expr_of(*n_v)?;
                if !self.table.is_indirect(info.peeled_elem) {
                    if packed {
                        Ok(Some(Lowered::value(call_rt(
                            ShimHelper::NvZeroedArrP,
                            vec![n, jsast::num(info.max_elems as f64), zero],
                        ))))
                    } else {
                        Ok(Some(Lowered::value(call_rt(
                            ShimHelper::NvZeroedArr,
                            vec![
                                n,
                                jsast::num(info.align as f64),
                                jsast::num(info.max_elems as f64),
                                zero,
                            ],
                        ))))
                    }
                } else if packed {
                    let helper = if tracked {
                        ShimHelper::NvZeroedArrFnTrackedP
                    } else {
                        ShimHelper::NvZeroedArrFnP
                    };
                    Ok(Some(Lowered::value(call_rt(
                        helper,
                        vec![
                            n,
                            jsast::num(info.max_elems as f64),
                            jsast::arrow(Vec::new(), zero),
                        ],
                    ))))
                } else {
                    let helper = if tracked {
                        ShimHelper::NvZeroedArrFnTracked
                    } else {
                        ShimHelper::NvZeroedArrFn
                    };
                    Ok(Some(Lowered::value(call_rt(
                        helper,
                        vec![
                            n,
                            jsast::num(info.align as f64),
                            jsast::num(info.max_elems as f64),
                            jsast::arrow(Vec::new(), zero),
                        ],
                    ))))
                }
            }
        }
    }

    /// Unpacks a `FlatFieldsPlan::StandaloneArray` (`{ _0, _1, ... }`) argument into a JS `Array`
    /// literal `[e0, e1, ...]` so `NativeVecFromArray` populates `TypedArray` / `PACKED_SMI` /
    /// `Utf16Str` storage directly instead of passing an object literal to `new Int32Array(...)`.
    fn unpack_flat_standalone_array_arg(
        &mut self,
        arr_ty: TypeId,
        raw: Expr,
        pre_setup: &mut Vec<Stmt>,
    ) -> Expr {
        let Some(flat_arr) = self
            .flat_fields_plan()
            .and_then(|p| p.standalone_array(self.table, arr_ty))
        else {
            return raw;
        };
        let keys = flat_arr.keys.clone();
        if let Expr::Object(entries) = &raw {
            if entries.len() == keys.len()
                && entries
                    .iter()
                    .zip(keys.iter())
                    .all(|((k, _), expect)| *k == expect.as_str())
            {
                let Expr::Object(entries) = raw else {
                    unreachable!();
                };
                return jsast::array(entries.into_iter().map(|(_, v)| v).collect());
            }
        }
        let base = self.bind_atom(pre_setup, raw).into_expr();
        jsast::array(
            keys.into_iter()
                .map(|k| jsast::member(base.clone(), k))
                .collect(),
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles Zst, Utf16Str (literal + len<=8 + fallback), TypedArray, and packed/unpacked JsArray Vec::from([T; N])"
    )]
    fn lower_native_vec_from_array(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [arr_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let arr_ty = self.ty_of(*arr_v)?;
        let Some(TypeKind::Array { length, .. }) = table.get(table.peeled(arr_ty)).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        let len = *length;
        if matches!(info.storage, NativeVecStorage::Zst) {
            let arr_e = self.expr_of(*arr_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&arr_e) {
                setup.push(jsast::expr_stmt(arr_e));
            }
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", jsast::num(len as f64)),
                ]),
            )));
        }
        if len == 0 {
            let arr_e = self.expr_of(*arr_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&arr_e) {
                setup.push(jsast::expr_stmt(arr_e));
            }
            let empty = self.empty_native_vec_expr_for_info(info);
            return Ok(Some(Lowered::Value(setup, empty)));
        }
        let mut pre_setup = Vec::new();
        let raw_arr = self.expr_of(*arr_v)?;
        let arr_expr = self.unpack_flat_standalone_array_arg(arr_ty, raw_arr, &mut pre_setup);
        let strip_copy_slice = |expr: Expr, is_copy: bool| -> Expr {
            if !is_copy {
                return expr;
            }
            match expr {
                Expr::Call(callee, args) if args.is_empty() => match *callee {
                    Expr::Member(inner, prop) if prop == "slice" => *inner,
                    other => Expr::Call(Box::new(other), args),
                },
                other => other,
            }
        };
        let is_copy_arr = self.is_copy_of_array_val(*arr_v);
        let finish_val = |mut setup: Vec<Stmt>, expr: Expr| -> Lowered {
            if pre_setup.is_empty() {
                if setup.is_empty() {
                    Lowered::value(expr)
                } else {
                    Lowered::Value(setup, expr)
                }
            } else {
                let mut combined = pre_setup;
                combined.append(&mut setup);
                Lowered::Value(combined, expr)
            }
        };
        match info.storage {
            NativeVecStorage::Zst => unreachable!("handled above"),
            NativeVecStorage::Utf16Str => {
                let arr_expr = strip_copy_slice(arr_expr, is_copy_arr);
                let unwrapped_elems = match arr_expr {
                    Expr::Array(elems) => Ok(elems),
                    Expr::New(ctor, mut new_args)
                        if matches!(
                            ctor.as_ref(),
                            Expr::Ident(n) if n == "Uint16Array" || n == "Array"
                        ) && new_args.len() == 1
                            && matches!(
                                new_args.first(),
                                Some(jsast::ArgOrElem::Value(Expr::Array(_)))
                            ) =>
                    {
                        match new_args.remove(0) {
                            jsast::ArgOrElem::Value(Expr::Array(elems)) => Ok(elems),
                            _ => unreachable!("checked above"),
                        }
                    }
                    other => Err(other),
                };
                match unwrapped_elems {
                    Ok(elems) => {
                        if elems.len() <= 32
                            && elems
                                .iter()
                                .all(|e| matches!(e, jsast::ArgOrElem::Value(_)))
                        {
                            let args: Vec<Expr> = elems
                                .into_iter()
                                .map(|e| match e {
                                    jsast::ArgOrElem::Value(v) => v,
                                    _ => unreachable!("checked above"),
                                })
                                .collect();
                            let s = if args.len() == 1 {
                                self.single_u16_array_elem(*arr_v)
                                    .and_then(|u16_v| {
                                        self.try_cse_u16_from_char_code(
                                            Some(op),
                                            u16_v,
                                            &args[0],
                                            true,
                                        )
                                    })
                                    .unwrap_or_else(|| {
                                        jsast::method_call(
                                            jsast::id("String"),
                                            "fromCharCode",
                                            args,
                                        )
                                    })
                            } else {
                                jsast::method_call(jsast::id("String"), "fromCharCode", args)
                            };
                            return Ok(Some(finish_val(
                                Vec::new(),
                                jsast::object_of(vec![("buf", s), ("len", jsast::num(len as f64))]),
                            )));
                        }
                        Ok(Some(finish_val(
                            Vec::new(),
                            jsast::object_of(vec![
                                (
                                    "buf",
                                    call_rt(
                                        ShimHelper::U16Key,
                                        vec![
                                            Expr::Array(elems),
                                            jsast::num(0),
                                            jsast::num(len as f64),
                                        ],
                                    ),
                                ),
                                ("len", jsast::num(len as f64)),
                            ]),
                        )))
                    }
                    Err(arr_expr) if len <= 8 => {
                        let mut setup = Vec::new();
                        let s = if len == 1 {
                            let elem_expr = jsast::index(arr_expr, jsast::num(0));
                            self.single_u16_array_elem(*arr_v)
                                .and_then(|u16_v| {
                                    self.try_cse_u16_from_char_code(
                                        Some(op),
                                        u16_v,
                                        &elem_expr,
                                        true,
                                    )
                                })
                                .unwrap_or_else(|| {
                                    jsast::method_call(
                                        jsast::id("String"),
                                        "fromCharCode",
                                        vec![elem_expr],
                                    )
                                })
                        } else {
                            let a = self.bind_atom(&mut setup, arr_expr).into_expr();
                            let args = (0..len)
                                .map(|i| jsast::index(a.clone(), jsast::num(i as f64)))
                                .collect();
                            jsast::method_call(jsast::id("String"), "fromCharCode", args)
                        };
                        Ok(Some(finish_val(
                            setup,
                            jsast::object_of(vec![("buf", s), ("len", jsast::num(len as f64))]),
                        )))
                    }
                    Err(arr_expr) => Ok(Some(finish_val(
                        Vec::new(),
                        jsast::object_of(vec![
                            (
                                "buf",
                                call_rt(
                                    ShimHelper::U16Key,
                                    vec![arr_expr, jsast::num(0), jsast::num(len as f64)],
                                ),
                            ),
                            ("len", jsast::num(len as f64)),
                        ]),
                    ))),
                }
            }
            NativeVecStorage::TypedArray(kind) => {
                let arr_expr = strip_copy_slice(arr_expr, is_copy_arr);
                if let Expr::Array(elems) = arr_expr {
                    if elems.len() <= 8
                        && elems
                            .iter()
                            .all(|e| matches!(e, jsast::ArgOrElem::Value(_)))
                    {
                        let mut setup = Vec::with_capacity(elems.len() + 1);
                        let (bind, buf) = self.temp(kind.new_expr(jsast::num(len as f64)));
                        setup.push(bind);
                        for (i, elem) in elems.into_iter().enumerate() {
                            let jsast::ArgOrElem::Value(expr) = elem else {
                                unreachable!("checked above");
                            };
                            setup.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(buf.clone(), jsast::num(i as f64)),
                                expr,
                            ));
                        }
                        return Ok(Some(finish_val(
                            setup,
                            jsast::object_of(vec![("buf", buf), ("len", jsast::num(len as f64))]),
                        )));
                    }
                    return Ok(Some(finish_val(
                        Vec::new(),
                        jsast::object_of(vec![
                            ("buf", kind.new_expr(Expr::Array(elems))),
                            ("len", jsast::num(len as f64)),
                        ]),
                    )));
                }
                Ok(Some(finish_val(
                    Vec::new(),
                    jsast::object_of(vec![
                        ("buf", kind.new_expr(arr_expr)),
                        ("len", jsast::num(len as f64)),
                    ]),
                )))
            }
            NativeVecStorage::JsArray { mode, tracked, .. } => {
                let bare = mode.is_bare();
                // If `[T; N]` lowers as a TypedArray (e.g. `smi_arr_vec_types` `Vec<i32>`/`Vec<u32>`
                // constructed via `vec![a, b, c]`), materialize a fresh `PACKED_SMI_ELEMENTS` JS
                // `Array` instead of storing a TypedArray in `v.buf` (which lacks `.push()`).
                if TypedArrayKind::from_native_vec_elem(table, self.interns, info.elem_ty).is_some()
                {
                    if len == 0 {
                        let mut setup = Vec::new();
                        if !jsast::is_droppable(&arr_expr) {
                            setup.push(jsast::expr_stmt(arr_expr));
                        }
                        return Ok(Some(finish_val(
                            setup,
                            info.wrap_vec_expr(jsast::array(Vec::new()), jsast::num(0)),
                        )));
                    }
                    if let Expr::Array(elems) = arr_expr {
                        return Ok(Some(finish_val(
                            Vec::new(),
                            info.wrap_vec_expr(Expr::Array(elems), jsast::num(len as f64)),
                        )));
                    }
                    if let Expr::New(_, mut new_args) = arr_expr {
                        if new_args.len() == 1 {
                            if let jsast::ArgOrElem::Value(Expr::Array(elems)) = new_args.remove(0)
                            {
                                return Ok(Some(finish_val(
                                    Vec::new(),
                                    info.wrap_vec_expr(Expr::Array(elems), jsast::num(len as f64)),
                                )));
                            }
                        }
                        // Unrecognized `new` shape: re-lower safely via `expr_of`.
                        let fallback_expr = self.expr_of(*arr_v)?;
                        return match self.lower_ta_to_packed_js_array_vec(
                            fallback_expr,
                            len,
                            bare,
                        )? {
                            Some(Lowered::Value(setup, e)) => Ok(Some(finish_val(setup, e))),
                            other => Ok(other),
                        };
                    }
                    return match self.lower_ta_to_packed_js_array_vec(arr_expr, len, bare)? {
                        Some(Lowered::Value(setup, e)) => Ok(Some(finish_val(setup, e))),
                        other => Ok(other),
                    };
                }
                let fresh_owned = {
                    let mut cur = *arr_v;
                    for _ in 0..8 {
                        if let Some(OpKind::Move(inner)) = self.def_of(cur).map(|d| &d.kind) {
                            cur = *inner;
                        } else {
                            break;
                        }
                    }
                    match self.def_of(cur).map(|d| &d.kind) {
                        Some(OpKind::Aggregate { .. } | OpKind::Repeat { .. }) => true,
                        // `OpKind::Copy` already deep-clones `[T; N]` in `emit.rs` when `needs_clone` holds.
                        Some(OpKind::Copy(_)) => table.needs_clone(arr_ty),
                        _ => false,
                    }
                };
                let mut owned_arr = if fresh_owned {
                    arr_expr
                } else {
                    self.clone_value(arr_ty, arr_expr)
                };
                if tracked {
                    owned_arr = call_rt(ShimHelper::NvBoxTrackArr, vec![owned_arr]);
                }
                Ok(Some(finish_val(
                    Vec::new(),
                    info.wrap_vec_expr(owned_arr, jsast::num(len as f64)),
                )))
            }
        }
    }

    fn lower_native_vec_from_raw_parts(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [ptr_v, len_v, cap_v] = args else {
            return Ok(None);
        };
        let ptr = self.expr_of(*ptr_v)?;
        let len = self.expr_of(*len_v)?;
        let cap = self.expr_of(*cap_v)?;
        let (mut setup, res_expr) = match info.storage {
            NativeVecStorage::Zst => {
                let mut setup = Vec::new();
                if !jsast::is_droppable(&ptr) {
                    setup.push(jsast::expr_stmt(ptr));
                }
                if !jsast::is_droppable(&cap) {
                    setup.push(jsast::expr_stmt(cap));
                }
                (
                    setup,
                    jsast::object_of(vec![("buf", jsast::undefined()), ("len", len)]),
                )
            }
            NativeVecStorage::Utf16Str => {
                return Err(super::super::decline(
                    crate::jir::decline::OpClass::Call,
                    "Vec::from_raw_parts on Utf16Str Vec<u16>",
                ));
            }
            NativeVecStorage::TypedArray(kind) => (
                Vec::new(),
                call_rt(
                    ShimHelper::NvFromRawTa,
                    vec![ptr, len, cap, jsast::num(f64::from(kind.raw_tag()))],
                ),
            ),
            NativeVecStorage::JsArray { .. } => (
                Vec::new(),
                call_rt(
                    ShimHelper::NvFromRawArr,
                    vec![ptr, len, cap, jsast::num(info.align as f64)],
                ),
            ),
        };
        if dynamic_witness::enabled() {
            let v = self.bind_temp_if_needed(res_expr, &mut setup);
            if let Some(chk) =
                emit_native_vec_invariant_check(info, &v, "from_raw_parts post-invariant violated")
            {
                setup.push(chk);
            }
            return Ok(Some(Lowered::Value(setup, v)));
        }
        Ok(Some(Lowered::Value(setup, res_expr)))
    }

    fn lower_native_vec_slice_access(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            if !matches!(
                operation,
                StandardOperation::NativeVecAsSlice
                    | StandardOperation::NativeVecAsPtr
                    | StandardOperation::NativeVecAsMutPtr
                    | StandardOperation::NativeVecCapacity
            ) {
                return Err(super::super::decline(
                    crate::jir::decline::OpClass::Call,
                    "forbidden capacity/raw/mut-slice op on Utf16Str Vec<u16>",
                ));
            }
            let v_expr = self.expr_of(*v_v)?;
            let mut setup = Vec::new();
            let v = if dynamic_witness::enabled() {
                let bound = self.bind_temp_if_needed(v_expr, &mut setup);
                if let Some(chk) = emit_native_vec_invariant_check(
                    info,
                    &bound,
                    "slice_access pre-invariant violated",
                ) {
                    setup.push(chk);
                }
                bound
            } else {
                v_expr
            };
            let out = match operation {
                StandardOperation::NativeVecAsSlice => jsast::member(v, "buf"),
                StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr => {
                    ptr::slot(jsast::member(v, "buf"), jsast::num(0))
                }
                StandardOperation::NativeVecCapacity => {
                    jsast::member(jsast::member(v, "buf"), "length")
                }
                _ => unreachable!("checked above"),
            };
            return Ok(Some(Lowered::Value(setup, out)));
        }
        let is_zst = matches!(info.storage, NativeVecStorage::Zst);
        match operation {
            StandardOperation::NativeVecCapacity => {
                let ve = self.expr_of(*v_v)?;
                let mut setup = Vec::new();
                if is_zst {
                    if dynamic_witness::enabled() {
                        let v = self.bind_temp_if_needed(ve, &mut setup);
                        if let Some(chk) = emit_native_vec_invariant_check(
                            info,
                            &v,
                            "slice_access pre-invariant violated",
                        ) {
                            setup.push(chk);
                        }
                    } else if !jsast::is_droppable(&ve) {
                        setup.push(jsast::expr_stmt(ve));
                    }
                    return Ok(Some(Lowered::Value(setup, jsast::num(4_294_967_295.0))));
                }
                let v = if dynamic_witness::enabled() {
                    let bound = self.bind_temp_if_needed(ve, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &bound,
                        "slice_access pre-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    bound
                } else {
                    ve
                };
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::member(info.buf_expr(v), "length"),
                )))
            }
            StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr => {
                let ve = self.expr_of(*v_v)?;
                let mut setup = Vec::new();
                if is_zst {
                    if dynamic_witness::enabled() {
                        let v = self.bind_temp_if_needed(ve, &mut setup);
                        if let Some(chk) = emit_native_vec_invariant_check(
                            info,
                            &v,
                            "slice_access pre-invariant violated",
                        ) {
                            setup.push(chk);
                        }
                    } else if !jsast::is_droppable(&ve) {
                        setup.push(jsast::expr_stmt(ve));
                    }
                    return Ok(Some(Lowered::Value(setup, jsast::num(info.align as f64))));
                }
                let v = if dynamic_witness::enabled() {
                    let bound = self.bind_temp_if_needed(ve, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &bound,
                        "slice_access pre-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    bound
                } else {
                    ve
                };
                Ok(Some(Lowered::Value(
                    setup,
                    ptr::slot(info.buf_expr(v), jsast::num(0)),
                )))
            }
            StandardOperation::NativeVecAsSlice | StandardOperation::NativeVecAsMutSlice => {
                if operation == StandardOperation::NativeVecAsSlice
                    && self.utf16_str_enabled()
                    && crate::analysis::utf16_str::is_u16_ty(self.table, info.elem_ty)
                {
                    if op
                        .result
                        .is_some_and(|r| self.utf16_chains.typed_array_as_slice_elided.contains(&r))
                    {
                        return Ok(Some(Lowered::value(jsast::undefined())));
                    }
                    let mut setup = Vec::new();
                    let v_expr = self.expr_of(*v_v)?;
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &v,
                        "slice_access pre-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(
                        setup,
                        call_rt(
                            ShimHelper::U16Key,
                            vec![
                                jsast::member(v.clone(), "buf"),
                                jsast::num(0),
                                jsast::member(v, "len"),
                            ],
                        ),
                    )));
                }
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "slice_access pre-invariant violated")
                {
                    setup.push(chk);
                }
                let buf = if is_zst {
                    jsast::num(info.align as f64)
                } else {
                    info.buf_expr(v.clone())
                };
                let slice = ptr::fat_slice(buf, jsast::num(0), info.len_expr(v));
                Ok(Some(Lowered::Value(setup, slice)))
            }
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_capacity(
        &mut self,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecReserve | StandardOperation::NativeVecReserveExact => self
                .lower_native_vec_reserve(
                    info,
                    operation == StandardOperation::NativeVecReserveExact,
                    args,
                ),
            StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact => self.lower_native_vec_try_reserve(
                info,
                operation == StandardOperation::NativeVecTryReserveExact,
                args,
            ),
            StandardOperation::NativeVecShrinkTo | StandardOperation::NativeVecTryShrinkTo => self
                .lower_native_vec_shrink(
                    info,
                    operation == StandardOperation::NativeVecTryShrinkTo,
                    args,
                ),
            StandardOperation::NativeVecGrowOne => self.lower_native_vec_grow_one(info, args),
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_reserve(
        &mut self,
        info: &NativeVecInfo,
        exact: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, used_v, add_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        let used = self.expr_of(*used_v)?;
        let add = self.expr_of(*add_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                let mut setup = Vec::new();
                let v_chk = if dynamic_witness::enabled() {
                    Some(self.bind_temp_if_needed(v, &mut setup))
                } else {
                    if !jsast::is_droppable(&v) {
                        setup.push(jsast::expr_stmt(v));
                    }
                    None
                };
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::num(limit),
                    ),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ));
                if let Some(ref vb) = v_chk {
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, vb, "reserve post-invariant violated")
                    {
                        setup.push(chk);
                    }
                }
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::TypedArray(kind) => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v, &mut setup);
                let used = self.bind_atom(&mut setup, used).into_expr();
                let add = self.bind_atom(&mut setup, add).into_expr();
                let call = call_rt(
                    kind.reserve_helper(),
                    vec![
                        v.clone(),
                        used.clone(),
                        add.clone(),
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(info.max_elems as f64),
                    ],
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call)],
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "reserve post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v, &mut setup);
                let used = self.bind_atom(&mut setup, used).into_expr();
                let add = self.bind_atom(&mut setup, add).into_expr();
                let call = call_rt(
                    ShimHelper::NvReserveArr,
                    vec![
                        v.clone(),
                        used.clone(),
                        add.clone(),
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(info.max_elems as f64),
                    ],
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call)],
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "reserve post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
        }
    }

    fn lower_native_vec_try_reserve(
        &mut self,
        info: &NativeVecInfo,
        exact: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, used_v, add_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        let used = self.expr_of(*used_v)?;
        let add = self.expr_of(*add_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                let mut setup = Vec::new();
                if dynamic_witness::enabled() {
                    let vb = self.bind_temp_if_needed(v, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &vb,
                        "try_reserve post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                } else if !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v));
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::binary(
                        jsast::BinOp::Le,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::num(limit),
                    ),
                )))
            }
            NativeVecStorage::TypedArray(kind) => {
                if dynamic_witness::enabled() {
                    let mut setup = Vec::new();
                    let vb = self.bind_temp_if_needed(v, &mut setup);
                    let (b_ok, ok) = self.temp(call_rt(
                        ShimHelper::NvTryReserveTa,
                        vec![
                            vb.clone(),
                            used,
                            add,
                            jsast::num(info.min_cap as f64),
                            Expr::Bool(exact),
                            jsast::num(f64::from(kind.raw_tag())),
                            jsast::num(info.max_elems as f64),
                        ],
                    ));
                    setup.push(b_ok);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &vb,
                        "try_reserve post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(setup, ok)));
                }
                Ok(Some(Lowered::value(call_rt(
                    ShimHelper::NvTryReserveTa,
                    vec![
                        v,
                        used,
                        add,
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(f64::from(kind.raw_tag())),
                        jsast::num(info.max_elems as f64),
                    ],
                ))))
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                if dynamic_witness::enabled() {
                    let mut setup = Vec::new();
                    let vb = self.bind_temp_if_needed(v, &mut setup);
                    let (b_ok, ok) = self.temp(call_rt(
                        ShimHelper::NvTryReserveArr,
                        vec![
                            vb.clone(),
                            used,
                            add,
                            jsast::num(info.min_cap as f64),
                            Expr::Bool(exact),
                            jsast::num(info.max_elems as f64),
                        ],
                    ));
                    setup.push(b_ok);
                    if let Some(chk) = emit_native_vec_invariant_check(
                        info,
                        &vb,
                        "try_reserve post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(setup, ok)));
                }
                Ok(Some(Lowered::value(call_rt(
                    ShimHelper::NvTryReserveArr,
                    vec![
                        v,
                        used,
                        add,
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(info.max_elems as f64),
                    ],
                ))))
            }
        }
    }

    fn lower_native_vec_shrink(
        &mut self,
        info: &NativeVecInfo,
        is_try: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, target_v] = args else {
            return Ok(None);
        };
        let v_expr = self.expr_of(*v_v)?;
        let target = self.expr_of(*target_v)?;
        let mut setup = Vec::new();
        let v = if dynamic_witness::enabled() {
            self.bind_temp_if_needed(v_expr, &mut setup)
        } else {
            v_expr
        };
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                if !dynamic_witness::enabled() && !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v.clone()));
                }
                if !jsast::is_droppable(&target) {
                    setup.push(jsast::expr_stmt(target));
                }
            }
            NativeVecStorage::TypedArray(kind) => {
                setup.push(jsast::expr_stmt(call_rt(
                    ShimHelper::NvShrinkTa,
                    vec![v.clone(), target, jsast::num(f64::from(kind.raw_tag()))],
                )));
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                setup.push(jsast::expr_stmt(call_rt(
                    ShimHelper::NvShrinkArr,
                    vec![v.clone(), target, jsast::num(info.align as f64)],
                )));
            }
        }
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "shrink post-invariant violated")
        {
            setup.push(chk);
        }
        if is_try {
            Ok(Some(Lowered::Value(setup, Expr::Bool(true))))
        } else {
            Ok(Some(Lowered::Done(setup)))
        }
    }

    fn lower_native_vec_grow_one(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let v_expr = self.expr_of(*v_v)?;
        let mut setup = Vec::new();
        let v = if dynamic_witness::enabled() {
            self.bind_temp_if_needed(v_expr, &mut setup)
        } else {
            v_expr
        };
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Ge,
                        info.len_expr(v.clone()),
                        jsast::num(limit),
                    ),
                    vec![jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]))],
                ));
            }
            NativeVecStorage::TypedArray(kind) => {
                setup.push(jsast::expr_stmt(call_rt(
                    kind.grow_helper(),
                    vec![
                        v.clone(),
                        jsast::num(info.min_cap as f64),
                        jsast::num(info.max_elems as f64),
                    ],
                )));
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                setup.push(jsast::expr_stmt(call_rt(
                    ShimHelper::NvGrowOneArr,
                    vec![
                        v.clone(),
                        jsast::num(info.min_cap as f64),
                        jsast::num(info.max_elems as f64),
                    ],
                )));
            }
        }
        if let Some(chk) =
            emit_native_vec_invariant_check(info, &v, "grow_one post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    fn zst_push_overflow_stmt(&mut self, info: &NativeVecInfo) -> Option<Stmt> {
        let overflow = jsast::expr_stmt(call_rt(ShimHelper::CapOverflow, vec![]));
        if !self.plans.track_panic_unwind {
            return Some(overflow);
        }
        match self.resolve_vec_elem_drop(info) {
            VecElemDrop::Noop => Some(overflow),
            VecElemDrop::Unavailable => None,
            VecElemDrop::Active(action) => {
                Some(self.wrap_unwind_elem_drop(info, &jsast::undefined(), Some(&action), overflow))
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches NativeVecPush/PushMut across Zst, Utf16Str (with push-pop save), TypedArray, and packed/unpacked JsArray"
    )]
    fn lower_native_vec_push(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, val_v] = args else {
            return Ok(None);
        };
        let is_mut = operation == StandardOperation::NativeVecPushMut;
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let modular_ta_bits = if !is_mut {
            match info.storage {
                NativeVecStorage::TypedArray(TypedArrayKind::U8 | TypedArrayKind::I8) => Some(8),
                NativeVecStorage::TypedArray(TypedArrayKind::U16 | TypedArrayKind::I16) => Some(16),
                NativeVecStorage::TypedArray(TypedArrayKind::U32 | TypedArrayKind::I32) => Some(32),
                _ => None,
            }
        } else {
            None
        };
        let val_expr = if let Some(bits) = modular_ta_bits {
            self.expr_for_modular_ta_store(*val_v, bits)?
        } else {
            self.expr_of(*val_v)?
        };
        match info.storage {
            NativeVecStorage::Zst => {
                if !jsast::is_droppable(&val_expr) {
                    setup.push(jsast::expr_stmt(val_expr));
                }
                let Some(overflow) = self.zst_push_overflow_stmt(info) else {
                    return Ok(None);
                };
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::num(4_294_967_295.0),
                    ),
                    vec![overflow],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                {
                    setup.push(chk);
                }
                if is_mut {
                    Ok(Some(Lowered::Value(setup, jsast::num(info.align as f64))))
                } else {
                    Ok(Some(Lowered::Done(setup)))
                }
            }
            NativeVecStorage::Utf16Str => {
                if is_mut {
                    return Err(super::super::decline(
                        crate::jir::decline::OpClass::Call,
                        "Vec::push_mut on Utf16Str Vec<u16>",
                    ));
                }
                let val_expr = self.bind_atom(&mut setup, val_expr).into_expr();
                if let Some(pair_id) = self
                    .state
                    .cur_op_loc
                    .and_then(|loc| self.utf16_chains.push_saves.get(&loc).copied())
                {
                    let pb_name = format!("$u16pb{pair_id}");
                    let pc_name = format!("$u16pc{pair_id}");
                    self.ensure_temp_declared(&pb_name);
                    self.ensure_temp_declared(&pc_name);
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(pb_name),
                        jsast::member(v.clone(), "buf"),
                    ));
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(pc_name.clone()),
                        val_expr,
                    ));
                    let pc_expr = jsast::id(pc_name);
                    let unit_str = self
                        .try_cse_u16_from_char_code(Some(op), *val_v, &pc_expr, true)
                        .unwrap_or_else(|| {
                            jsast::method_call(jsast::id("String"), "fromCharCode", vec![pc_expr])
                        });
                    setup.push(jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(v.clone(), "buf"),
                        unit_str,
                    )));
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::binary(
                            jsast::BinOp::BitOr,
                            jsast::binary(
                                jsast::BinOp::Add,
                                jsast::member(v.clone(), "len"),
                                jsast::num(1),
                            ),
                            jsast::num(0),
                        ),
                    ));
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                    {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                let unit_str = self
                    .try_cse_u16_from_char_code(Some(op), *val_v, &val_expr, true)
                    .unwrap_or_else(|| {
                        jsast::method_call(jsast::id("String"), "fromCharCode", vec![val_expr])
                    });
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    unit_str,
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(v.clone(), "len"),
                            jsast::num(1),
                        ),
                        jsast::num(0),
                    ),
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                tracked,
                ..
            } => {
                let bare = mode.is_bare();
                let val = self.bind_atom(&mut setup, val_expr).into_expr();
                if !is_mut && !tracked {
                    if bare {
                        setup.push(jsast::expr_stmt(jsast::method_call(
                            v.clone(),
                            "push",
                            vec![val],
                        )));
                        if let Some(chk) = emit_native_vec_invariant_check(
                            info,
                            &v,
                            "push post-invariant violated",
                        ) {
                            setup.push(chk);
                        }
                        return Ok(Some(Lowered::Done(setup)));
                    }
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    setup.push(jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![val],
                    )));
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::member(b, "length"),
                    ));
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                    {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                let b = if bare {
                    v.clone()
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    b
                };
                let (bl, l) = self.temp(jsast::member(b.clone(), "length"));
                setup.push(bl);
                if tracked {
                    // `nv_box_track_slot(b, l, val)` writes `b[l] = val` (appending at `b.length`
                    // with zero holes, preserving `PACKED_ELEMENTS` and `b.length === l + 1`) and
                    // registers `_boxes`, avoiding a redundant `b.push(val)` double-write.
                    setup.push(jsast::expr_stmt(call_rt(
                        ShimHelper::NvBoxTrackSlot,
                        vec![b.clone(), l.clone(), val.clone()],
                    )));
                } else {
                    setup.push(jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![val.clone()],
                    )));
                }
                if !bare {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                    ));
                }
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                {
                    setup.push(chk);
                }
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(b, l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
            NativeVecStorage::TypedArray(kind) => {
                let val = self.bind_atom(&mut setup, val_expr).into_expr();
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        kind.grow_helper(),
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    ))],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::member(v.clone(), "buf"), l.clone()),
                    val.clone(),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                {
                    setup.push(chk);
                }
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(jsast::member(v, "buf"), l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                tracked,
                ..
            } => {
                let val = self.bind_atom(&mut setup, val_expr).into_expr();
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::NvGrowOneArr,
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    ))],
                ));
                if tracked {
                    setup.push(jsast::expr_stmt(call_rt(
                        ShimHelper::NvBoxTrackSlot,
                        vec![jsast::member(v.clone(), "buf"), l.clone(), val.clone()],
                    )));
                } else {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::member(v.clone(), "buf"), l.clone()),
                        val.clone(),
                    ));
                }
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if let Some(chk) =
                    emit_native_vec_invariant_check(info, &v, "push post-invariant violated")
                {
                    setup.push(chk);
                }
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(jsast::member(v, "buf"), l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
        }
    }

    fn lower_native_vec_pop(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        let table = self.table;
        let ret_ty = self.ty_of(res)?;
        let peeled_ret = table.peeled(ret_ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = table.get(peeled_ret).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        let mut none_idx = None;
        let mut some_info = None;
        for (i, var) in variants.iter().enumerate() {
            if var.fields.is_empty() {
                none_idx = Some(i as u32);
            } else if var.fields.len() == 1 {
                some_info = Some((
                    i as u32,
                    var.fields[mires_object::jir::types::FieldIdx(0)].key,
                ));
            }
        }
        let (Some(none_idx), Some((some_idx, some_key))) = (none_idx, some_info) else {
            return Ok(None);
        };
        let Some(none_expr) = value::enum_value(table, self.interns, ret_ty, none_idx, Vec::new())
        else {
            return Ok(None);
        };

        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            if let Some(pair_id) = self
                .state
                .cur_op_loc
                .and_then(|loc| self.utf16_chains.pop_restores.get(&loc).copied())
            {
                let pb_name = format!("$u16pb{pair_id}");
                let pc_name = format!("$u16pc{pair_id}");
                self.ensure_temp_declared(&pb_name);
                self.ensure_temp_declared(&pc_name);
                let some_fields = match value::key_name(self.interns, some_key) {
                    Some(k) => vec![(k, jsast::id(pc_name))],
                    None => Vec::new(),
                };
                if let Some(some_expr) =
                    value::enum_value(table, self.interns, ret_ty, some_idx, some_fields)
                {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::binary(
                            jsast::BinOp::BitOr,
                            jsast::binary(
                                jsast::BinOp::Sub,
                                jsast::member(v.clone(), "len"),
                                jsast::num(1),
                            ),
                            jsast::num(0),
                        ),
                    ));
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "buf"),
                        jsast::id(pb_name),
                    ));
                    if let Some(chk) =
                        emit_native_vec_invariant_check(info, &v, "pop post-invariant violated")
                    {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(setup, some_expr)));
                }
            }
        }
        let res_name = self.alloc_temp();
        let res_id = jsast::id(res_name.clone());

        let mut some_body = Vec::new();
        let elem_expr = match info.storage {
            NativeVecStorage::JsArray {
                mode: mode @ (NativeVecArrayMode::Packed | NativeVecArrayMode::Bare),
                ..
            } => {
                let bare = mode.is_bare();
                if bare {
                    let (be, e) = self.temp(jsast::method_call(v.clone(), "pop", Vec::new()));
                    some_body.push(be);
                    e
                } else {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    some_body.push(bb);
                    let (be, e) = self.temp(jsast::method_call(b.clone(), "pop", Vec::new()));
                    some_body.push(be);
                    some_body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::member(b, "length"),
                    ));
                    e
                }
            }
            storage => {
                let (bl, l) = self.temp(jsast::binary(
                    jsast::BinOp::Sub,
                    jsast::member(v.clone(), "len"),
                    jsast::num(1),
                ));
                some_body.push(bl);
                some_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    l.clone(),
                ));
                match storage {
                    NativeVecStorage::Zst => jsast::undefined(),
                    NativeVecStorage::Utf16Str => {
                        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                        some_body.push(bb);
                        let (be, e) =
                            self.temp(jsast::method_call(b.clone(), "charCodeAt", vec![l.clone()]));
                        some_body.push(be);
                        some_body.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            jsast::method_call(b, "slice", vec![jsast::num(0), l]),
                        ));
                        e
                    }
                    NativeVecStorage::JsArray {
                        needs_drop: true, ..
                    } => {
                        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                        some_body.push(bb);
                        let (be, e) = self.temp(jsast::index(b.clone(), l.clone()));
                        some_body.push(be);
                        some_body.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(b, l),
                            jsast::undefined(),
                        ));
                        e
                    }
                    NativeVecStorage::TypedArray(_)
                    | NativeVecStorage::JsArray {
                        needs_drop: false, ..
                    } => {
                        let (be, e) = self.temp(jsast::index(jsast::member(v.clone(), "buf"), l));
                        some_body.push(be);
                        e
                    }
                }
            }
        };
        let some_fields = match value::key_name(self.interns, some_key) {
            Some(k) => vec![(k, elem_expr)],
            None => Vec::new(),
        };
        let Some(some_expr) = value::enum_value(table, self.interns, ret_ty, some_idx, some_fields)
        else {
            return Ok(None);
        };
        some_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(res_name.clone()),
            some_expr,
        ));

        setup.push(jsast::if_else(
            jsast::binary(
                jsast::BinOp::StrictEq,
                info.len_expr(v.clone()),
                jsast::num(0),
            ),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(res_name),
                none_expr,
            )],
            some_body,
        ));
        if let Some(chk) = emit_native_vec_invariant_check(info, &v, "pop post-invariant violated")
        {
            setup.push(chk);
        }
        Ok(Some(Lowered::Value(setup, res_id)))
    }

    fn lower_native_vec_into_boxed_slice(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            let v_expr = self.expr_of(*v_v)?;
            return Ok(Some(Lowered::value(jsast::member(v_expr, "buf"))));
        }
        if self.utf16_str_enabled()
            && matches!(
                info.storage,
                NativeVecStorage::TypedArray(TypedArrayKind::U16)
            )
            && crate::analysis::utf16_str::is_u16_ty(self.table, info.elem_ty)
        {
            let mut setup = Vec::new();
            let v_expr = self.expr_of(*v_v)?;
            let v = self.bind_temp_if_needed(v_expr, &mut setup);
            return Ok(Some(Lowered::Value(
                setup,
                call_rt(
                    ShimHelper::U16Key,
                    vec![
                        jsast::member(v.clone(), "buf"),
                        jsast::num(0),
                        jsast::member(v, "len"),
                    ],
                ),
            )));
        }
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        if matches!(info.storage, NativeVecStorage::Zst) {
            return Ok(Some(Lowered::Value(
                setup,
                ptr::fat_slice(
                    jsast::num(info.align as f64),
                    jsast::num(0),
                    jsast::member(v, "len"),
                ),
            )));
        }
        let (bl, l) = self.temp(info.len_expr(v.clone()));
        setup.push(bl);
        let buf = match info.storage {
            NativeVecStorage::Zst | NativeVecStorage::Utf16Str => unreachable!("handled above"),
            NativeVecStorage::TypedArray(kind) => {
                let (bb, b) = self.temp(jsast::member(v, "buf"));
                setup.push(bb);
                let (bo, out) = self.temp(jsast::cond(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(b.clone(), "length"),
                        l.clone(),
                    ),
                    b.clone(),
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                        call_rt(
                            ShimHelper::NvEt,
                            vec![jsast::num(f64::from(kind.raw_tag()))],
                        ),
                        jsast::method_call(b, "slice", vec![jsast::num(0), l.clone()]),
                    ),
                ));
                setup.push(bo);
                out
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Packed | NativeVecArrayMode::Bare,
                ..
            } => {
                let empty_arr = self.nv_ea_expr(info.align);
                jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                    empty_arr,
                    info.buf_expr(v),
                )
            }
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Sparse,
                ..
            } => {
                let empty_arr = self.nv_ea_expr(info.align);
                let b_name = self.alloc_temp();
                let b_id = jsast::id(b_name.clone());
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(b_name.clone()),
                        empty_arr,
                    )],
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(b_name),
                            jsast::member(v, "buf"),
                        ),
                        jsast::if_(
                            jsast::binary(
                                jsast::BinOp::Gt,
                                jsast::member(b_id.clone(), "length"),
                                l.clone(),
                            ),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::member(b_id.clone(), "length"),
                                l.clone(),
                            )],
                        ),
                    ],
                ));
                b_id
            }
        };
        Ok(Some(Lowered::Value(
            setup,
            ptr::fat_slice(buf, jsast::num(0), l),
        )))
    }

    /// Lowers `Vec::<u16>::extend_from_slice(&mut ta_u16_vec, utf16_str_slice)` when
    /// `Utf16StrPlan` represents `&[u16]` as a JS `string` while the receiver `Vec<u16>` uses
    /// `Uint16Array` backing storage.
    pub(in super::super) fn lower_utf16_typed_array_extend_from_slice(
        &mut self,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, s_v] = args else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let v_e = self.expr_of(*v_v)?;
        let v = self.bind_atom(&mut setup, v_e).into_expr();
        let s_e = self.expr_of(*s_v)?;
        let s = self.bind_atom(&mut setup, s_e).into_expr();
        setup.push(jsast::expr_stmt(call_rt(
            ShimHelper::HstrExtendU16Vec,
            vec![
                v.clone(),
                s.clone(),
                jsast::num(0),
                jsast::member(s, "length"),
                jsast::num(0),
            ],
        )));
        if let Some(chk) = emit_native_vec_invariant_check_storage(
            NativeVecStorage::TypedArray(TypedArrayKind::U16),
            &v,
            "utf16 extend_from_slice post-invariant violated",
        ) {
            setup.push(chk);
        }
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers lossless UTF-16 JS-string `Vec<u16>` and `&[u16]` standard operations when
    /// `Utf16StrPlan` is active (`self.utf16_str_enabled()`).
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all Utf16Str Vec<u16> and &[u16] standard operations in one place"
    )]
    pub(in super::super) fn lower_utf16_str_vec_or_slice_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        use crate::analysis::utf16_str::{
            is_u16_mut_slice_ref, is_u16_shared_slice_ref, is_u16_vec_ty, Utf16ReverseRange,
        };
        let table = self.table;
        let is_u16_vec_ref = |v: ValueId| -> Res<bool> {
            let ty = self.ty_of(v)?;
            Ok(value::pointee_of(table, ty).is_some_and(|p| is_u16_vec_ty(table, p)))
        };
        match operation {
            StandardOperation::VecLen | StandardOperation::VecIsEmpty => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let v = self.expr_of(*v_v)?;
                let len_expr = jsast::member(v, "len");
                let res = if operation == StandardOperation::VecIsEmpty {
                    jsast::binary(jsast::BinOp::StrictEq, len_expr, jsast::num(0))
                } else {
                    len_expr
                };
                Ok(Some(Lowered::value(res)))
            }
            StandardOperation::VecCapacity | StandardOperation::NativeVecCapacity => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let v = self.expr_of(*v_v)?;
                Ok(Some(Lowered::value(jsast::member(
                    jsast::member(v, "buf"),
                    "length",
                ))))
            }
            StandardOperation::VecShrinkToFit => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? || self.utf16_chains.typed_array_u16_values.contains(v_v)
                {
                    return Ok(None);
                }
                let v = self.expr_of(*v_v)?;
                let mut setup = Vec::new();
                if dynamic_witness::enabled() {
                    let vb = self.bind_temp_if_needed(v, &mut setup);
                    if let Some(chk) = emit_native_vec_invariant_check_storage(
                        NativeVecStorage::Utf16Str,
                        &vb,
                        "utf16 shrink_to_fit post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                } else if !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v));
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecTruncate => {
                let [v_v, n_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? || self.utf16_chains.typed_array_u16_values.contains(v_v)
                {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let n_e = self.expr_of(*n_v)?;
                let n = self.bind_atom(&mut setup, n_e).into_expr();
                if let Some(pair_id) = self
                    .state
                    .cur_op_loc
                    .and_then(|loc| self.utf16_chains.trunc_restores.get(&loc).copied())
                {
                    let pb_name = format!("$u16pb{pair_id}");
                    self.ensure_temp_declared(&pb_name);
                    let (bl, l_id) = self.temp(jsast::member(v.clone(), "len"));
                    setup.push(bl);
                    setup.push(jsast::if_else(
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            n.clone(),
                            jsast::binary(jsast::BinOp::Sub, l_id.clone(), jsast::num(1)),
                        ),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::member(v.clone(), "buf"),
                                jsast::id(pb_name),
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::member(v.clone(), "len"),
                                n.clone(),
                            ),
                        ],
                        vec![jsast::if_(
                            jsast::binary(jsast::BinOp::Lt, n.clone(), l_id),
                            vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::member(v.clone(), "buf"),
                                    jsast::method_call(
                                        jsast::member(v.clone(), "buf"),
                                        "slice",
                                        vec![jsast::num(0), n.clone()],
                                    ),
                                ),
                                jsast::assign_stmt(
                                    jsast::AssignTarget::member(v.clone(), "len"),
                                    n,
                                ),
                            ],
                        )],
                    ));
                    if let Some(chk) = emit_native_vec_invariant_check_storage(
                        NativeVecStorage::Utf16Str,
                        &v,
                        "utf16 truncate post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, n.clone(), jsast::member(v.clone(), "len")),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            jsast::method_call(
                                jsast::member(v.clone(), "buf"),
                                "slice",
                                vec![jsast::num(0), n.clone()],
                            ),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::member(v.clone(), "len"), n),
                    ],
                ));
                if let Some(chk) = emit_native_vec_invariant_check_storage(
                    NativeVecStorage::Utf16Str,
                    &v,
                    "utf16 truncate post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecClear => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? || self.utf16_chains.typed_array_u16_values.contains(v_v)
                {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::string(""),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::num(0),
                ));
                if let Some(chk) = emit_native_vec_invariant_check_storage(
                    NativeVecStorage::Utf16Str,
                    &v,
                    "utf16 clear post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecExtendFromSlice => {
                let [v_v, s_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let s_e = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_e).into_expr();
                if self.utf16_chains.typed_array_u16_values.contains(v_v) {
                    setup.push(jsast::expr_stmt(call_rt(
                        ShimHelper::HstrExtendU16Vec,
                        vec![
                            v.clone(),
                            s.clone(),
                            jsast::num(0),
                            jsast::member(s, "length"),
                            jsast::num(0),
                        ],
                    )));
                    if let Some(chk) = emit_native_vec_invariant_check_storage(
                        NativeVecStorage::TypedArray(TypedArrayKind::U16),
                        &v,
                        "utf16 extend_from_slice post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Done(setup)));
                }
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    s.clone(),
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(v.clone(), "len"),
                            jsast::member(s, "length"),
                        ),
                        jsast::num(0),
                    ),
                ));
                if let Some(chk) = emit_native_vec_invariant_check_storage(
                    NativeVecStorage::Utf16Str,
                    &v,
                    "utf16 extend_from_slice post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecExtendFromVec => {
                let [v_v, o_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let o_ty = self.ty_of(*o_v)?;
                if !is_u16_vec_ty(table, o_ty) {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let o_e = self.expr_of(*o_v)?;
                let o = self.bind_atom(&mut setup, o_e).into_expr();
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::member(o.clone(), "buf"),
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(v.clone(), "len"),
                            jsast::member(o, "len"),
                        ),
                        jsast::num(0),
                    ),
                ));
                if let Some(chk) = emit_native_vec_invariant_check_storage(
                    NativeVecStorage::Utf16Str,
                    &v,
                    "utf16 extend_from_vec post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecClone => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        ("buf", jsast::member(v.clone(), "buf")),
                        ("len", jsast::member(v, "len")),
                    ]),
                )))
            }
            StandardOperation::SliceToVec => {
                let [s_v] = args else {
                    return Ok(None);
                };
                if !is_u16_shared_slice_ref(table, self.ty_of(*s_v)?) {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let s_e = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_e).into_expr();
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        ("buf", s.clone()),
                        ("len", jsast::member(s, "length")),
                    ]),
                )))
            }
            StandardOperation::SliceStartsWithU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::method_call(
                    a,
                    "startsWith",
                    vec![b],
                ))))
            }
            StandardOperation::SliceEndsWithU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::method_call(
                    a,
                    "endsWith",
                    vec![b],
                ))))
            }
            StandardOperation::SliceEqU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::binary(
                    jsast::BinOp::StrictEq,
                    a,
                    b,
                ))))
            }
            StandardOperation::SliceCmpU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ordering_ty = self.ty_of(res)?;
                let variant = |name: &str| -> Option<Expr> {
                    let index = table
                        .variants(table.peeled(ordering_ty))
                        .iter()
                        .position(|v| value::variant_name(self.interns, v) == name)?;
                    value::enum_value(table, self.interns, ordering_ty, index as u32, Vec::new())
                };
                let (Some(less), Some(equal), Some(greater)) =
                    (variant("Less"), variant("Equal"), variant("Greater"))
                else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let a_e = self.expr_of(*a_v)?;
                let a = self.bind_atom(&mut setup, a_e).into_expr();
                let b_e = self.expr_of(*b_v)?;
                let b = self.bind_atom(&mut setup, b_e).into_expr();
                // JS `<` compares UTF-16 code units lexicographically, matching `<[u16] as Ord>::cmp`
                // bit-for-bit (including lone surrogates and supplementary plane code units).
                let cmp = jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, a.clone(), b.clone()),
                    less,
                    jsast::cond(jsast::binary(jsast::BinOp::StrictEq, a, b), equal, greater),
                );
                Ok(Some(Lowered::Value(setup, cmp)))
            }
            StandardOperation::SliceReverse => {
                let [ms_v] = args else {
                    return Ok(None);
                };
                if !is_u16_mut_slice_ref(table, self.ty_of(*ms_v)?) {
                    return Ok(None);
                }
                let Some(chain) = self.utf16_chains.reverse_chains.get(ms_v).copied() else {
                    return Err(super::super::decline(
                        crate::jir::decline::OpClass::Call,
                        "unmatched &[mut u16] SliceReverse under Utf16StrPlan",
                    ));
                };
                let mut setup = Vec::new();
                let v_e = self.expr_of(chain.vec_ref)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                match chain.range {
                    Utf16ReverseRange::Whole => {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![
                                    jsast::member(v.clone(), "buf"),
                                    jsast::num(0),
                                    jsast::member(v.clone(), "len"),
                                ],
                            ),
                        ));
                    }
                    Utf16ReverseRange::Dynamic { start, len } => {
                        let len_e = self.expr_of(len)?;
                        let (start_expr, end_expr) = if let Some(s_v) = start {
                            let s_e = self.expr_of(s_v)?;
                            let s = self.bind_atom(&mut setup, s_e).into_expr();
                            let end = jsast::binary(
                                jsast::BinOp::BitOr,
                                jsast::binary(jsast::BinOp::Add, s.clone(), len_e),
                                jsast::num(0),
                            );
                            (s, end)
                        } else {
                            (jsast::num(0), len_e)
                        };
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![jsast::member(v.clone(), "buf"), start_expr, end_expr],
                            ),
                        ));
                    }
                    Utf16ReverseRange::ConstSubslice { from, to, from_end } => {
                        let end_expr = if from_end {
                            if to == 0 {
                                jsast::member(v.clone(), "len")
                            } else {
                                jsast::binary(
                                    jsast::BinOp::Sub,
                                    jsast::member(v.clone(), "len"),
                                    jsast::num(to as f64),
                                )
                            }
                        } else {
                            jsast::num(to as f64)
                        };
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![
                                    jsast::member(v.clone(), "buf"),
                                    jsast::num(from as f64),
                                    end_expr,
                                ],
                            ),
                        ));
                    }
                }
                if let Some(chk) = emit_native_vec_invariant_check_storage(
                    NativeVecStorage::Utf16Str,
                    &v,
                    "utf16 reverse post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            _ => Ok(None),
        }
    }
}

/// Uncommitted direct `Rc<T, Global>` / `Arc<T, Global>` (`!is_indirect`, peeled to
/// `PointerForm::Slot` `*const RcInner<T>` / `*const ArcInner<T>`) strong-count metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
struct UncommittedRcCloneMeta {
    is_arc: bool,
    nullable: bool,
    strong_path: Vec<String>,
}

/// Three-state commitment status for direct `Rc<T>` / `Arc<T>` in `WholeProgramPlans::repr`.
enum DirectRcCommitStatus {
    Committed(FastVecCloneElem),
    Incompatible,
    Uncommitted,
}

/// Element classification for fast `.slice()` `Vec::clone` / `Vec::extend_from_slice` /
/// `[T]::to_vec` / `Vec::resize` lowering.
#[derive(Clone, Debug, Eq, PartialEq)]
enum FastVecCloneElem {
    /// Shallow copy without per-element ownership changes (primitives, direct `rcfree`
    /// `Rc`/`Arc`, or `NullNiche` `Option<direct rcfree Rc/Arc>`).
    SliceOnly,
    /// Direct `rc_counted` `Rc`/`Arc` (`{ $rc, v }` or intrusive): `.slice()` + `$rc = ($rc + 1) | 0`.
    RcCountedDirect,
    /// `NullNiche` `Option<direct rc_counted Rc/Arc>`: `.slice()` + guarded `$rc = ($rc + 1) | 0`.
    OptionRcCountedDirect,
    /// Uncommitted direct `Rc<T, Global>` / `Arc<T, Global>` (or `NullNiche Option<...>`):
    /// increments `e.$b[e.$o].<strong_path>` with exact Rust overflow abort.
    RcInnerDirect(UncommittedRcCloneMeta),
    /// Direct `NativeRc` (`{ $rc, $wc, $v }` or `{ $p, $m }`) or `NullNiche Option<NativeRc>`.
    NativeRcDirect { fat: bool, nullable: bool },
    /// Direct `NativeWeak` (`{ $rc, $wc, $v }` or `{ $p, $m }`) or `NullNiche Option<NativeWeak>`.
    NativeWeakDirect { fat: bool, nullable: bool },
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeTable};
    use mires_object::opts::Opts;

    fn run_resize_lowering(
        elem_kind: TypeKind,
        is_indirect: bool,
        packed_arr: bool,
    ) -> Option<String> {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let vec_ty = TypeId(3);
        let mut_vec_ty = TypeId(4);
        let usize_ty = TypeId(5);

        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };

        let table: &mut TypeTable = &mut interns.types;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(unit_ty),
        });
        let mut elem_js = base_js(elem_ty);
        elem_js.is_indirect = is_indirect;
        elem_js.needs_clone = is_indirect;
        table.insert(TypeDescriptor {
            id: elem_ty,
            name: None,
            kind: elem_kind,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: elem_js,
        });
        let vec_meta = mires_object::jir::types::StructMeta {
            candidate: mires_object::jir::types::StructCandidate::Vec(
                mires_object::jir::types::HeapAllocator::Global,
            ),
            ..mires_object::jir::types::StructMeta::default()
        };
        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: vec_meta,
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut ref_js = base_js(mut_vec_ty);
        ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_js,
        });
        let mut usize_js = base_js(usize_ty);
        usize_js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            });
        table.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: usize_js,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![mut_vec_ty, usize_ty, elem_ty],
                result: unit_ty,
            },
        );
        let p_v = b.param(mut_vec_ty, OriginId(0));
        let p_nl = b.param(usize_ty, OriginId(0));
        let p_val = b.param(elem_ty, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut heap = HeapPlan::default().with_native_vec(true);
        if packed_arr {
            heap = heap.with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]));
        }
        let summary = ItemSummary::synthetic_available(JsName::from("test"), None);
        let _plans_1 = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let lowered = cx
            .lower_native_vec_resize(&[p_v, p_nl, p_val])
            .expect("lowering must succeed")?;
        let Lowered::Done(stmts) = lowered else {
            panic!("expected Lowered::Done");
        };
        Some(jsast::stmt_to_string(&jsast::function(
            "resize_test",
            vec!["v".into(), "nl".into(), "val".into()],
            stmts,
        )))
    }

    #[test]
    fn vec_resize_lowers_copy_primitives_to_bulk_fill_and_skips_indirect_structs() {
        // 1. `Vec<bool>` capacity-Array -> `nv_reserve_arr` + `.buf.fill(val, ol, nl)`.
        let js_bool_cap = run_resize_lowering(TypeKind::Bool, false, false)
            .expect("Vec<bool> must lower to bulk fill");
        assert!(
            js_bool_cap.contains("nv_reserve_arr") && js_bool_cap.contains(".fill("),
            "expected nv_reserve_arr + .fill for Vec<bool>:\n{js_bool_cap}"
        );

        // 2. `Vec<bool>` packed-Array -> packed `.push(val)` loop on grow + shrink truncate!
        let js_bool_packed = run_resize_lowering(TypeKind::Bool, false, true)
            .expect("packed Vec<bool> must lower to packed push loop");
        assert!(
            js_bool_packed.contains(".push(")
                && js_bool_packed.contains(".buf.length =")
                && !js_bool_packed.contains(".fill("),
            "expected packed push loop + shrink length adjust for Vec<bool>:\n{js_bool_packed}"
        );

        // 3. `Vec<Struct>` (indirect) MUST NOT be intercepted (preserves clone/drop semantics).
        let indirect = run_resize_lowering(
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            false,
        );
        assert!(
            indirect.is_none(),
            "indirect Vec<Struct> must decline resize bulk fill"
        );
    }

    #[test]
    fn packed_tracked_native_vec_push_avoids_double_write() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let vec_ty = TypeId(3);
        let mut_vec_ty = TypeId(4);

        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };

        let elem_def = DefinitionId {
            crate_id: 0,
            local_hash: 77,
        };
        let table: &mut TypeTable = &mut interns.types;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(unit_ty),
        });
        let mut elem_js = base_js(elem_ty);
        elem_js.is_indirect = true;
        elem_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: elem_ty,
            name: None,
            kind: TypeKind::Adt {
                def: elem_def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: elem_js,
        });
        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut ref_js = base_js(mut_vec_ty);
        ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_js,
        });

        let sig = Signature {
            arguments: vec![mut_vec_ty, elem_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            sig,
        );
        let entry = b.block();
        let v_arg = b.param(mut_vec_ty, OriginId(0));
        let x_arg = b.param(elem_ty, OriginId(0));
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();
        let mut plan = crate::lower::plan::Plan::default();
        plan.names.insert(v_arg, "v".to_owned());
        plan.names.insert(x_arg, "x".to_owned());
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_push_tracked"), None);
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]))
            .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(
                std::collections::BTreeSet::from([elem_def]),
            ));
        let _plans_2 = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let dummy_op = Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Copy(v_arg),
        };
        let lowered = cx
            .lower_native_vec_call(&dummy_op, StandardOperation::NativeVecPush, &[v_arg, x_arg])
            .expect("push lowering")
            .expect("must lower NativeVecPush");
        let Lowered::Done(stmts) = lowered else {
            panic!("expected Lowered::Done");
        };
        let printed = jsast::program_to_string(&stmts);
        assert!(
            printed.contains("__rt.nv_box_track_slot(") && !printed.contains(".push("),
            "tracked packed NativeVec::push must write once via nv_box_track_slot without .push():\n{printed}"
        );
    }

    #[derive(Clone, Copy)]
    enum VecMethodFixtureKind {
        PackedArr,
        CapArr,
        TypedArrayI32,
        TypedArrayF64,
        SmiArrI32,
        TrackedPackedArr,
        Zst,
        DropElem,
    }

    fn run_vec_method_test(
        kind: VecMethodFixtureKind,
        op_kind: StandardOperation,
        track_panic_unwind: bool,
    ) -> Option<String> {
        let (_, body) =
            lower_vec_method_fixture(kind, op_kind, track_panic_unwind, &Opts::default())?;
        Some(jsast::program_to_string(&body))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture covers the NativeVec storage modes and method signatures"
    )]
    fn lower_vec_method_fixture(
        kind: VecMethodFixtureKind,
        op_kind: StandardOperation,
        track_panic_unwind: bool,
        opts: &Opts,
    ) -> Option<(Vec<String>, Vec<Stmt>)> {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let vec_ty = TypeId(3);
        let mut_vec_ty = TypeId(4);
        let ref_vec_ty = TypeId(5);
        let usize_ty = TypeId(6);
        let slice_ty = TypeId(7);
        let ref_slice_ty = TypeId(8);

        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };

        let elem_def = DefinitionId {
            crate_id: 0,
            local_hash: 88,
        };
        let table: &mut TypeTable = &mut interns.types;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(unit_ty),
        });
        let (elem_desc, elem_is_indirect) = match kind {
            VecMethodFixtureKind::PackedArr | VecMethodFixtureKind::CapArr => {
                let mut js = base_js(elem_ty);
                js.is_indirect = false;
                (
                    TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Bool,
                        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
                        js,
                    },
                    false,
                )
            }
            VecMethodFixtureKind::TypedArrayF64 => (
                TypeDescriptor {
                    id: elem_ty,
                    name: None,
                    kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                    js: base_js(elem_ty),
                },
                false,
            ),
            VecMethodFixtureKind::SmiArrI32 | VecMethodFixtureKind::TypedArrayI32 => {
                let mut js = base_js(elem_ty);
                js.shape =
                    mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                        signed: true,
                        width: mires_object::jir::types::IntWidth::W32,
                    });
                (
                    TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Integer {
                            signed: true,
                            width: mires_object::jir::types::IntWidth::W32,
                        },
                        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                        js,
                    },
                    false,
                )
            }
            VecMethodFixtureKind::TrackedPackedArr => {
                let mut js = base_js(elem_ty);
                js.is_indirect = true;
                js.needs_clone = true;
                (
                    TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: elem_def,
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: mires_object::jir::types::AdtKind::Struct {
                                name: mires_object::jir::StrId(0),
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
                        js,
                    },
                    true,
                )
            }
            VecMethodFixtureKind::Zst => (
                TypeDescriptor {
                    id: elem_ty,
                    name: None,
                    kind: TypeKind::Tuple(Vec::new()),
                    layout: LayoutFacts::zst(),
                    js: base_js(elem_ty),
                },
                false,
            ),
            VecMethodFixtureKind::DropElem => {
                let mut js = base_js(elem_ty);
                js.is_indirect = true;
                js.needs_clone = true;
                (
                    TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: elem_def,
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: mires_object::jir::types::AdtKind::Struct {
                                name: mires_object::jir::StrId(0),
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap())
                            .with_drop(mires_object::jir::types::DropKind::Own),
                        js,
                    },
                    true,
                )
            }
        };
        let _ = elem_is_indirect;
        table.insert(elem_desc);

        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut mut_ref_js = base_js(mut_vec_ty);
        mut_ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: mut_ref_js,
        });
        let mut ref_js = base_js(ref_vec_ty);
        ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: ref_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_js,
        });
        let mut usize_js = base_js(usize_ty);
        usize_js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            });
        table.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: usize_js,
        });
        let mut slice_js = base_js(slice_ty);
        slice_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: slice_ty,
            name: None,
            kind: TypeKind::Slice(elem_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap()),
            js: slice_js,
        });
        let mut ref_slice_js = base_js(ref_slice_ty);
        ref_slice_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id: ref_slice_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_slice_js,
        });

        let (param_tys, ret_ty): (Vec<TypeId>, TypeId) = match op_kind {
            StandardOperation::VecClear => (vec![mut_vec_ty], unit_ty),
            StandardOperation::VecTruncate => (vec![mut_vec_ty, usize_ty], unit_ty),
            StandardOperation::VecRemove | StandardOperation::VecSwapRemove => {
                (vec![mut_vec_ty, usize_ty], elem_ty)
            }
            StandardOperation::VecInsert => (vec![mut_vec_ty, usize_ty, elem_ty], unit_ty),
            StandardOperation::VecSplitOff => (vec![mut_vec_ty, usize_ty], vec_ty),
            StandardOperation::VecExtendFromSlice => (vec![mut_vec_ty, ref_slice_ty], unit_ty),
            StandardOperation::VecClone => (vec![ref_vec_ty], vec_ty),
            StandardOperation::SliceToVec => (vec![ref_slice_ty], vec_ty),
            _ => panic!("unsupported test op"),
        };

        let sig = Signature {
            arguments: param_tys.clone(),
            result: ret_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 55,
                },
                instantiation: 0,
            },
            sig,
        );
        let entry = b.block();
        let mut arg_ids = Vec::new();
        for ty in param_tys {
            arg_ids.push(b.param(ty, OriginId(0)));
        }
        let dummy_res = if ret_ty == unit_ty {
            None
        } else {
            Some(b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                ret_ty,
                OriginId(0),
            ))
        };
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();

        let mut plan = crate::lower::plan::Plan::default();
        let names = ["a0", "a1", "a2"];
        for (i, &vid) in arg_ids.iter().enumerate() {
            plan.names.insert(vid, names[i].to_owned());
        }
        let summary = ItemSummary::synthetic_available(JsName::from("vec_method_test"), None);
        let mut heap = HeapPlan::default().with_native_vec(true);
        match kind {
            VecMethodFixtureKind::PackedArr => {
                heap = heap.with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]));
            }
            VecMethodFixtureKind::TrackedPackedArr => {
                heap = heap
                    .with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]))
                    .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(
                        std::collections::BTreeSet::from([elem_def]),
                    ));
            }
            VecMethodFixtureKind::SmiArrI32 => {
                heap = heap.with_smi_arr_vec_types(std::collections::BTreeSet::from([vec_ty]));
            }
            _ => {}
        }
        let whole_plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            track_panic_unwind,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &whole_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let op = Op {
            result: dummy_res,
            origin: OriginId(0),
            kind: OpKind::Copy(arg_ids[0]),
        };
        assert!(is_native_vec_method_op(op_kind));
        let lowered = cx
            .lower_native_vec_method_call(&op, op_kind, &arg_ids)
            .expect("lowering must not decline")?;
        let stmts = match lowered {
            Lowered::Done(s) => s,
            Lowered::Value(mut s, e) => {
                s.push(jsast::Stmt::Return(Some(e)));
                s
            }
            Lowered::Virtual(_, _) | Lowered::Pair(_, _) => {
                panic!("unexpected Virtual/Pair lowered variant for native Vec method")
            }
        };
        Some((cx.temps(), stmts))
    }

    #[test]
    fn typed_vec_short_copy_paths_preserve_offsets_and_bulk_float_copies() {
        use mires_object::opts::Profile::{ReleaseSize, ReleaseSpeed};
        use VecMethodFixtureKind::{TypedArrayF64, TypedArrayI32};

        let mut script = String::from(
            r#"'use strict';
const assert = require('node:assert/strict');
function check(T, clone, extend, cutoff) {
  const bits = a => Array.from(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  for (const n of [0, 1, 32, 33]) {
    const buf = T.from({length: n + 3}, (_, i) => -i - 1).subarray(1);
    if (T === Float64Array) {
      // A signaling NaN with a payload, in both the cloned and extended ranges.
      new BigUint64Array(buf.buffer, buf.byteOffset, 2).fill(0x7ff0000000001234n);
    }
    const expectedClone = bits(buf.subarray(0, n));
    const expectedExtend = [...bits(T.of(77)), ...bits(buf.subarray(1, n + 1))];
    let slices = 0, views = 0;
    buf.slice = (...args) => { ++slices; return T.prototype.slice.call(buf, ...args); };
    buf.subarray = (...args) => { ++views; return T.prototype.subarray.call(buf, ...args); };
    const copy = clone({buf, len: n});
    const dst = {buf: new T(n + 1), len: 1};
    dst.buf[0] = 77;
    extend(dst, {$b: buf, $o: 1, $l: n});
    buf.fill(0);
    assert.equal(copy.len, n);
    assert.deepEqual(bits(copy.buf), expectedClone);
    assert.equal(dst.len, n + 1);
    assert.deepEqual(bits(dst.buf), expectedExtend);
    assert.equal(slices, Number(n > cutoff));
    assert.equal(views, Number(n > cutoff));
  }
}
"#,
        );
        for (kind, profile, ctor, cutoff) in [
            (TypedArrayI32, ReleaseSpeed, "Int32Array", 32),
            (TypedArrayI32, ReleaseSize, "Int32Array", 0),
            (TypedArrayF64, ReleaseSpeed, "Float64Array", 0),
        ] {
            let opts = Opts::for_profile(profile);
            let emit = |op| {
                let (temps, stmts) = lower_vec_method_fixture(kind, op, false, &opts).unwrap();
                let body: Vec<_> = temps
                    .into_iter()
                    .map(jsast::let_uninit)
                    .chain(stmts)
                    .collect();
                jsast::program_to_string(&body)
            };
            let clone = emit(StandardOperation::VecClone);
            let extend = emit(StandardOperation::VecExtendFromSlice);
            script.push_str(&format!(
                "{{
                  const __rt = {{ _nv_et: () => new {ctor}(0) }};
                  check({ctor}, (a0) => {{ {clone} }}, (a0,a1) => {{ {extend} }}, {cutoff});
                }}\n"
            ));
        }
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute typed vector copies");
        assert!(
            out.status.success(),
            "{}\n{script}",
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn all_native_vec_methods_lower_cleanly_without_holey_arrays_or_splice() {
        // 1. VecClear: packed shrinks `.buf.length = 0`, cap preserves `.buf.length`, TA sets `.len = 0`.
        let clear_packed = run_vec_method_test(
            VecMethodFixtureKind::PackedArr,
            StandardOperation::VecClear,
            false,
        )
        .expect("packed VecClear");
        assert!(
            clear_packed.contains("a0.buf.length = 0") && clear_packed.contains("a0.len = 0"),
            "packed VecClear:\n{clear_packed}"
        );
        let clear_cap = run_vec_method_test(
            VecMethodFixtureKind::CapArr,
            StandardOperation::VecClear,
            false,
        )
        .expect("cap VecClear");
        assert!(
            !clear_cap.contains(".buf.length = 0")
                && clear_cap.contains("a0.len = 0")
                && !clear_cap.contains("= undefined"),
            "cap VecClear must preserve capacity and spare-capacity slots in O(1):\n{clear_cap}"
        );
        let clear_ta = run_vec_method_test(
            VecMethodFixtureKind::TypedArrayF64,
            StandardOperation::VecClear,
            false,
        )
        .expect("TA VecClear");
        assert!(
            clear_ta.contains("a0.len = 0") && !clear_ta.contains(".buf.length ="),
            "TA VecClear:\n{clear_ta}"
        );

        // 2. VecTruncate: packed vs cap vs TA.
        let trunc_packed = run_vec_method_test(
            VecMethodFixtureKind::PackedArr,
            StandardOperation::VecTruncate,
            false,
        )
        .expect("packed VecTruncate");
        assert!(
            trunc_packed.contains("a0.buf.length = a1") && trunc_packed.contains("a0.len = a1"),
            "packed VecTruncate:\n{trunc_packed}"
        );
        let trunc_ta = run_vec_method_test(
            VecMethodFixtureKind::TypedArrayF64,
            StandardOperation::VecTruncate,
            false,
        )
        .expect("TA VecTruncate");
        assert!(
            trunc_ta.contains("a0.len = a1") && !trunc_ta.contains(".buf.length ="),
            "TA VecTruncate:\n{trunc_ta}"
        );

        // 3. VecRemove: packed uses shift loop + `.pop()` (NO `.splice(`!), TA uses `.copyWithin`,
        //    unwind uses `js_panic_error`, abort uses `js_abort`.
        let rem_packed_unwind = run_vec_method_test(
            VecMethodFixtureKind::PackedArr,
            StandardOperation::VecRemove,
            true,
        )
        .expect("packed VecRemove unwind");
        assert!(
            rem_packed_unwind.contains("__rt.js_panic_error(")
                && rem_packed_unwind.contains(".pop()")
                && !rem_packed_unwind.contains(".splice("),
            "packed VecRemove unwind:\n{rem_packed_unwind}"
        );
        let rem_ta_abort = run_vec_method_test(
            VecMethodFixtureKind::TypedArrayF64,
            StandardOperation::VecRemove,
            false,
        )
        .expect("TA VecRemove abort");
        assert!(
            rem_ta_abort.contains("__rt.js_abort(") && rem_ta_abort.contains(".copyWithin("),
            "TA VecRemove abort:\n{rem_ta_abort}"
        );

        // 4. VecSwapRemove: packed pops + swaps without splice; tracked uses `nv_box_track_slot`.
        let swap_tracked = run_vec_method_test(
            VecMethodFixtureKind::TrackedPackedArr,
            StandardOperation::VecSwapRemove,
            true,
        )
        .expect("tracked VecSwapRemove");
        assert!(
            swap_tracked.contains(".pop()")
                && swap_tracked.contains("__rt.nv_box_track_slot(")
                && swap_tracked.contains("__rt.js_panic_error("),
            "tracked VecSwapRemove:\n{swap_tracked}"
        );

        // 5. VecInsert: packed grows via `.push` (ZERO `new Array`, ZERO `.splice`), cap grows via
        //    `nv_grow_one_arr`, TA uses `copyWithin`.
        let ins_packed = run_vec_method_test(
            VecMethodFixtureKind::PackedArr,
            StandardOperation::VecInsert,
            true,
        )
        .expect("packed VecInsert");
        assert!(
            ins_packed.contains(".push(")
                && !ins_packed.contains(".splice(")
                && !ins_packed.contains("new Array(")
                && ins_packed.contains("__rt.js_panic_error("),
            "packed VecInsert:\n{ins_packed}"
        );
        let ins_cap = run_vec_method_test(
            VecMethodFixtureKind::CapArr,
            StandardOperation::VecInsert,
            false,
        )
        .expect("cap VecInsert");
        assert!(
            ins_cap.contains("__rt.nv_grow_one_arr("),
            "cap VecInsert:\n{ins_cap}"
        );
        let ins_ta = run_vec_method_test(
            VecMethodFixtureKind::TypedArrayF64,
            StandardOperation::VecInsert,
            false,
        )
        .expect("TA VecInsert");
        assert!(ins_ta.contains(".copyWithin("), "TA VecInsert:\n{ins_ta}");

        // 6. VecSplitOff: packed uses `.slice(at)` + `.length = at`, tracked calls `nv_box_track_arr`.
        let split_tracked = run_vec_method_test(
            VecMethodFixtureKind::TrackedPackedArr,
            StandardOperation::VecSplitOff,
            true,
        )
        .expect("tracked VecSplitOff");
        assert!(
            split_tracked.contains(".slice(a1)")
                && split_tracked.contains("__rt.nv_box_track_arr(")
                && split_tracked.contains(".length = a1"),
            "tracked VecSplitOff:\n{split_tracked}"
        );
        let split_zst = run_vec_method_test(
            VecMethodFixtureKind::Zst,
            StandardOperation::VecSplitOff,
            false,
        )
        .expect("ZST VecSplitOff");
        assert!(
            split_zst.contains("a0.len = a1"),
            "ZST VecSplitOff:\n{split_zst}"
        );

        // 7. VecExtendFromSlice: SMI Array uses `.push()` loop; TA checks `ArrayBuffer.isView` + `.set(.subarray)`.
        let ext_smi = run_vec_method_test(
            VecMethodFixtureKind::SmiArrI32,
            StandardOperation::VecExtendFromSlice,
            false,
        )
        .expect("SMI VecExtendFromSlice");
        assert!(
            ext_smi.contains(".push(") && !ext_smi.contains("Int32Array"),
            "SMI VecExtendFromSlice:\n{ext_smi}"
        );
        let ext_ta = run_vec_method_test(
            VecMethodFixtureKind::TypedArrayF64,
            StandardOperation::VecExtendFromSlice,
            false,
        )
        .expect("TA VecExtendFromSlice");
        assert!(
            ext_ta.contains("ArrayBuffer.isView(")
                && ext_ta.contains(".set(")
                && ext_ta.contains(".subarray("),
            "TA VecExtendFromSlice:\n{ext_ta}"
        );

        // 8. VecClone & SliceToVec on SMI `Vec<i32>`: uses `PACKED_SMI` JS Array `.slice()`, never Int32Array!
        let clone_smi = run_vec_method_test(
            VecMethodFixtureKind::SmiArrI32,
            StandardOperation::VecClone,
            false,
        )
        .expect("SMI VecClone");
        assert!(
            clone_smi.contains("a0.buf.slice()") && !clone_smi.contains("Int32Array"),
            "SMI VecClone must use 0-arg packed .slice():\n{clone_smi}"
        );
        let to_vec_smi = run_vec_method_test(
            VecMethodFixtureKind::SmiArrI32,
            StandardOperation::SliceToVec,
            false,
        )
        .expect("SMI SliceToVec");
        assert!(
            to_vec_smi.contains("Array.isArray(")
                && to_vec_smi.contains(".push(")
                && to_vec_smi.contains(".slice(")
                && !to_vec_smi.contains("new Int32Array"),
            "SMI SliceToVec must handle both JS Array and TypedArray slices without producing TypedArray:\n{to_vec_smi}"
        );

        // 9. Fail-closed on `needs_drop` elements for VecClear, VecTruncate, VecInsert.
        assert!(
            run_vec_method_test(
                VecMethodFixtureKind::DropElem,
                StandardOperation::VecClear,
                false
            )
            .is_none(),
            "VecClear must fail closed on needs_drop element"
        );
        assert!(
            run_vec_method_test(
                VecMethodFixtureKind::DropElem,
                StandardOperation::VecTruncate,
                false,
            )
            .is_none(),
            "VecTruncate must fail closed on needs_drop element"
        );
        // Under panic=abort (`track_panic_unwind=false`), VecInsert never drops `val` on panic so
        // it lowers cleanly even for `needs_drop` elements without drop glue; under panic=unwind
        // (`track_panic_unwind=true`) with missing drop glue, VecInsert must still fail closed.
        assert!(
            run_vec_method_test(
                VecMethodFixtureKind::DropElem,
                StandardOperation::VecInsert,
                false
            )
            .is_some(),
            "VecInsert under panic=abort does not drop val and must lower for Drop elements"
        );
        assert!(
            run_vec_method_test(
                VecMethodFixtureKind::DropElem,
                StandardOperation::VecInsert,
                true
            )
            .is_none(),
            "VecInsert under panic=unwind must fail closed on needs_drop element with missing drop glue"
        );
        // VecRemove / VecSwapRemove / VecSplitOff DO NOT drop elements, so they still lower!
        assert!(
            run_vec_method_test(
                VecMethodFixtureKind::DropElem,
                StandardOperation::VecRemove,
                false
            )
            .is_some(),
            "VecRemove does not drop elements and must lower even for Drop elements"
        );
    }

    #[test]
    fn with_capacity_cap_array_never_emits_holey_new_array() {
        let mut interns = Interns::new();
        let elem_ty = TypeId(1);
        let vec_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };
        interns.types.insert(TypeDescriptor {
            id: elem_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: base_js(elem_ty),
        });
        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        interns.types.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut usize_js = base_js(usize_ty);
        usize_js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            });
        interns.types.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: usize_js,
        });

        let check_cap = |cap: u128| -> String {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 77,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: Vec::new(),
                    result: vec_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = b.block();
            let c_val = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: cap,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let res_v = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                vec_ty,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(Some(res_v)));
            let func = b.finish();
            let opts = Opts::default();
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
            let heap = HeapPlan::default().with_native_vec(true);
            let summary = ItemSummary::synthetic_available(JsName::from("with_cap_test"), None);
            let whole = crate::lower::WholeProgramPlans {
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &whole,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = Op {
                result: Some(res_v),
                origin: OriginId(0),
                kind: OpKind::Copy(c_val),
            };
            let lowered = cx
                .lower_native_vec_call(&op, StandardOperation::NativeVecWithCapacity, &[c_val])
                .expect("with_capacity")
                .expect("must lower");
            match lowered {
                Lowered::Value(_, e) => jsast::expr_to_string(&e),
                Lowered::Done(stmts) => jsast::program_to_string(&stmts),
                Lowered::Virtual(_, _) | Lowered::Pair(_, _) => {
                    panic!("unexpected Virtual/Pair lowered variant for NativeVecWithCapacity")
                }
            }
        };

        let small = check_cap(4);
        assert!(
            !small.contains("new Array(") && small.contains("undefined"),
            "small const cap must emit packed literal, never `new Array(4)`:\n{small}"
        );
        let large = check_cap(16);
        assert!(
            !large.contains("new Array(") && large.contains("__rt.nv_with_cap_arr(16"),
            "large const cap must delegate to nv_with_cap_arr, never `new Array(16)`:\n{large}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds self-contained drop-loop fixtures and executes Node.js verification matrix"
    )]
    fn vec_clear_and_truncate_needs_drop_and_coinductive_rcfree_execute_in_node() {
        use std::collections::BTreeMap;

        #[derive(Clone, Copy)]
        enum DropCase {
            IndirectPacked,
            IndirectCap,
            DirectSlotPacked,
            ZstDrop,
            RecursiveRcfreePacked,
            UnavailablePackedFallback,
        }

        let lower_case = |case: DropCase,
                          op_kind: StandardOperation,
                          track_panic_unwind: bool|
         -> String {
            let mut interns = Interns::new();
            let elem_ty = TypeId(1);
            let vec_ty = TypeId(2);
            let mut_vec_ty = TypeId(3);
            let usize_ty = TypeId(4);
            let unit_ty = TypeId(5);
            let rc_item_ty = TypeId(6);
            let vec_rc_ty = TypeId(7);
            let i32_ty = TypeId(8);
            let fallback_sym = interns.intern_str("rust_vec_fallback");
            let f_name = interns.intern_str("f");

            let base_js = |id: TypeId| JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            };
            let table = &mut interns.types;
            table.insert(TypeDescriptor {
                id: unit_ty,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(unit_ty),
            });
            let mut usize_js = base_js(usize_ty);
            usize_js.shape =
                mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                });
            table.insert(TypeDescriptor {
                id: usize_ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: usize_js,
            });
            table.insert(TypeDescriptor {
                id: i32_ty,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(i32_ty),
            });

            let mut items = crate::lower::js::host::ItemIndex::new();
            let mut rc_ops: BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp> =
                BTreeMap::new();
            let mut drop_glue = crate::lower::js::host::DropGlueIndex::new();

            match case {
                DropCase::IndirectPacked
                | DropCase::IndirectCap
                | DropCase::UnavailablePackedFallback => {
                    let mut layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
                    layout.drop = mires_object::jir::types::DropKind::Own;
                    let mut js = base_js(elem_ty);
                    js.is_indirect = true;
                    table.insert(TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 1,
                                local_hash: 10,
                            },
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout,
                        js,
                    });
                    if !matches!(case, DropCase::UnavailablePackedFallback) {
                        drop_glue.insert(elem_ty, "dg_elem".to_owned());
                    }
                }
                DropCase::DirectSlotPacked => {
                    let mut layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
                    layout.drop = mires_object::jir::types::DropKind::Own;
                    table.insert(TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 1,
                                local_hash: 11,
                            },
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout,
                        js: base_js(elem_ty),
                    });
                    drop_glue.insert(elem_ty, "dg_slot".to_owned());
                }
                DropCase::ZstDrop => {
                    let mut layout = LayoutFacts::zst();
                    layout.drop = mires_object::jir::types::DropKind::Own;
                    table.insert(TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 1,
                                local_hash: 12,
                            },
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout,
                        js: base_js(elem_ty),
                    });
                    drop_glue.insert(elem_ty, "dg_zst".to_owned());
                }
                DropCase::RecursiveRcfreePacked => {
                    let mut rc_layout =
                        LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
                    rc_layout.drop = mires_object::jir::types::DropKind::Own;
                    table.insert(TypeDescriptor {
                        id: rc_item_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 2,
                                local_hash: 20,
                            },
                            args: vec![i32_ty],
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta {
                                    candidate: mires_object::jir::types::StructCandidate::Rc(
                                        mires_object::jir::types::HeapAllocator::Global,
                                    ),
                                    ..mires_object::jir::types::StructMeta::default()
                                },
                            },
                        },
                        layout: rc_layout,
                        js: base_js(rc_item_ty),
                    });
                    let mut vrc_layout =
                        LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
                    vrc_layout.drop = mires_object::jir::types::DropKind::Own;
                    let mut vrc_js = base_js(vec_rc_ty);
                    vrc_js.is_indirect = true;
                    table.insert(TypeDescriptor {
                        id: vec_rc_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 2,
                                local_hash: 100,
                            },
                            args: vec![rc_item_ty],
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                meta: mires_object::jir::types::StructMeta {
                                    candidate: mires_object::jir::types::StructCandidate::Vec(
                                        mires_object::jir::types::HeapAllocator::Global,
                                    ),
                                    ..mires_object::jir::types::StructMeta::default()
                                },
                            },
                        },
                        layout: vrc_layout,
                        js: vrc_js,
                    });
                    // Recursive `Node { children: Vec<Node>, items: Vec<Rc<i32>> }`
                    let mut node_layout =
                        LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap());
                    node_layout.drop = mires_object::jir::types::DropKind::Structural;
                    let mut node_js = base_js(elem_ty);
                    node_js.is_indirect = true;
                    table.insert(TypeDescriptor {
                        id: elem_ty,
                        name: None,
                        kind: TypeKind::Adt {
                            def: DefinitionId {
                                crate_id: 1,
                                local_hash: 13,
                            },
                            args: Vec::new(),
                            abi: mires_object::jir::types::NominalAbi::Rust,
                            boundary: mires_object::jir::types::PinnedBoundary::None,
                            kind: AdtKind::Struct {
                                name: f_name,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    mires_object::jir::types::FieldDescriptor {
                                        key: mires_object::jir::types::FieldKey::Name(f_name),
                                        ty: vec_ty,
                                        offset: 0,
                                    },
                                    mires_object::jir::types::FieldDescriptor {
                                        key: mires_object::jir::types::FieldKey::Name(f_name),
                                        ty: vec_rc_ty,
                                        offset: 12,
                                    },
                                ]),
                                meta: mires_object::jir::types::StructMeta::default(),
                            },
                        },
                        layout: node_layout,
                        js: node_js,
                    });
                    // Register `rc_item_ty` as committed `rcfree` via `RcNew` in `items` + `rc_ops`.
                    items.insert(
                        ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 99,
                            },
                            instantiation: 0,
                        },
                        crate::lower::js::host::ItemEntry {
                            name: "rc_i32_new".to_owned(),
                            params: Some(1),
                            result: Some(rc_item_ty),
                            arguments: vec![i32_ty],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: false,
                            is_zst_closure_receiver: false,
                            standard: Some(StandardOperation::RcNew),
                        },
                    );
                    rc_ops.insert(
                        JsName::new("rc_i32_new".to_owned()),
                        crate::plan::rc_cell::RcCellInlineOp {
                            op: StandardOperation::RcNew,
                            payload_indirect: false,
                            payload_zst: false,
                            rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                                indirect: false,
                                zst: false,
                            }),
                            rc_direct: true,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                    drop_glue.insert(elem_ty, "dg_node_should_be_elided".to_owned());
                }
            }

            let mut vec_layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
            vec_layout.drop = mires_object::jir::types::DropKind::Own;
            let mut vec_js = base_js(vec_ty);
            vec_js.is_indirect = true;
            table.insert(TypeDescriptor {
                id: vec_ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 100,
                    },
                    args: vec![elem_ty],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: f_name,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            candidate: mires_object::jir::types::StructCandidate::Vec(
                                mires_object::jir::types::HeapAllocator::Global,
                            ),
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                layout: vec_layout,
                js: vec_js,
            });
            let mut mut_ref_js = base_js(mut_vec_ty);
            mut_ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
            table.insert(TypeDescriptor {
                id: mut_vec_ty,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vec_ty,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: mut_ref_js,
            });

            let param_tys = match op_kind {
                StandardOperation::VecClear => vec![mut_vec_ty],
                StandardOperation::VecTruncate => vec![mut_vec_ty, usize_ty],
                _ => unreachable!(),
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 88,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: param_tys.clone(),
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = b.block();
            let mut arg_ids = Vec::new();
            for ty in param_tys {
                arg_ids.push(b.param(ty, OriginId(0)));
            }
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut plan = crate::lower::plan::Plan::default();
            for (i, &vid) in arg_ids.iter().enumerate() {
                plan.names.insert(vid, format!("a{i}"));
            }
            let opts = Opts::default();
            let summary = ItemSummary::synthetic_available(JsName::from("drop_clear_test"), None);
            let mut heap = HeapPlan::test_unregistered();
            if matches!(
                case,
                DropCase::IndirectPacked
                    | DropCase::DirectSlotPacked
                    | DropCase::RecursiveRcfreePacked
                    | DropCase::UnavailablePackedFallback
            ) {
                heap = heap.with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]));
            }
            let repr = crate::lower::CommittedReprBundle {
                rc_cell_ops: (!rc_ops.is_empty()).then_some(&rc_ops),
                ..crate::lower::CommittedReprBundle::EMPTY
            };
            let whole = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                heap: &heap,
                repr,
                track_panic_unwind,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &whole,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 777,
                            },
                            instantiation: 0,
                        },
                        link_name: fallback_sym,
                    },
                    args: arg_ids.clone(),
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: mires_object::jir::semantic::CallSemantic::Standard(op_kind),
                },
            };
            let Lowered::Done(stmts) = cx
                .lower_native_vec_method_call(&op, op_kind, &arg_ids)
                .expect("must not decline")
                .expect("must lower")
            else {
                panic!("expected Lowered::Done");
            };
            jsast::program_to_string(&stmts)
        };

        // 1. Recursive Node with committed rcfree must elide the drop loop completely!
        let rcfree_clear = lower_case(
            DropCase::RecursiveRcfreePacked,
            StandardOperation::VecClear,
            true,
        );
        assert!(
            !rcfree_clear.contains("dg_node_should_be_elided")
                && rcfree_clear.contains("a0.buf.length = 0")
                && rcfree_clear.contains("a0.len = 0"),
            "coinductively drop-free recursive Node under rcfree must emit zero drop loop:\n{rcfree_clear}"
        );

        // 2. Packed fallback when drop_glue is absent preserves `v.buf.length = v.len` even on unwind!
        let unavail_unwind = lower_case(
            DropCase::UnavailablePackedFallback,
            StandardOperation::VecTruncate,
            true,
        );
        assert!(
            unavail_unwind.contains("rust_vec_fallback(a0, a1)")
                && unavail_unwind.contains("a0.buf.length = a0.len")
                && unavail_unwind.contains("catch ("),
            "packed fallback without drop_glue must preserve buf.length on normal & unwind:\n{unavail_unwind}"
        );

        // 3. Emit JS functions for all live-drop variants and verify runtime behavior in Node.js!
        let clear_packed_abort =
            lower_case(DropCase::IndirectPacked, StandardOperation::VecClear, false);
        let trunc_packed_unwind = lower_case(
            DropCase::IndirectPacked,
            StandardOperation::VecTruncate,
            true,
        );
        let trunc_cap_unwind =
            lower_case(DropCase::IndirectCap, StandardOperation::VecTruncate, true);
        let clear_slot_abort = lower_case(
            DropCase::DirectSlotPacked,
            StandardOperation::VecClear,
            false,
        );
        let trunc_zst_unwind = lower_case(DropCase::ZstDrop, StandardOperation::VecTruncate, true);

        let script = format!(
            r#"
const assert = require("assert");
const panicErrors = new WeakSet();
const abortErrors = new WeakSet();
let unwindDepth = 0;
let abortedMsg = null;
const __rt = {{
  is_abort: (e) => abortErrors.has(e),
  is_panic: (e) => panicErrors.has(e),
  unwind_enter: (e) => {{ if (panicErrors.has(e)) unwindDepth++; }},
  unwind_exit: (e) => {{ if (panicErrors.has(e) && unwindDepth > 0) unwindDepth--; }},
  js_abort: (msg) => {{
    abortedMsg = msg;
    const e = new Error("abort: " + msg);
    abortErrors.add(e);
    throw e;
  }},
}};
function makePanic(msg) {{
  const e = new Error("panic: " + msg);
  panicErrors.add(e);
  return e;
}}
function makeAbort(msg) {{
  const e = new Error("abort: " + msg);
  abortErrors.add(e);
  return e;
}}

let log = [];
let dgBehavior = null;
function dg_elem(x) {{
  log.push({{ id: x.id, depth: unwindDepth }});
  if (dgBehavior) dgBehavior(x);
}}
function dg_slot(s) {{
  log.push(s.$b[s.$o]);
  s.$b[s.$o] = -1;
}}
let zstCount = 0;
function dg_zst(u) {{
  assert.strictEqual(u, undefined);
  zstCount++;
}}
function rust_vec_fallback(v, n) {{
  v.len = n;
  throw makePanic("fallback boom");
}}

function clear_packed_abort(a0) {{ {clear_packed_abort} }}
function trunc_packed_unwind(a0, a1) {{ {trunc_packed_unwind} }}
function trunc_cap_unwind(a0, a1) {{ {trunc_cap_unwind} }}
function clear_slot_abort(a0) {{ {clear_slot_abort} }}
function trunc_zst_unwind(a0, a1) {{ {trunc_zst_unwind} }}
function unavail_unwind(a0, a1) {{ {unavail_unwind} }}

// A. Packed VecClear (abort mode): forward drop order, buf.length === 0 === len, no-op on empty.
log = []; dgBehavior = null;
const v1 = {{ buf: [{{ id: 10 }}, {{ id: 20 }}, {{ id: 30 }}], len: 3 }};
clear_packed_abort(v1);
assert.deepStrictEqual(log.map(e => e.id), [10, 20, 30]);
assert.strictEqual(v1.len, 0);
assert.strictEqual(v1.buf.length, 0);
clear_packed_abort(v1);
assert.strictEqual(log.length, 3);

// B. Direct slot VecClear: passes {{ $b, $o }} slots in forward order, then shrinks packed buf.
log = [];
const v2 = {{ buf: [101, 102, 103], len: 3 }};
clear_slot_abort(v2);
assert.deepStrictEqual(log, [101, 102, 103]);
assert.strictEqual(v2.len, 0);
assert.strictEqual(v2.buf.length, 0);

// C. ZST VecTruncate: drops exact `old_len - new_len` count; no-op when n >= len.
zstCount = 0;
const vz = {{ buf: undefined, len: 5 }};
trunc_zst_unwind(vz, 2);
assert.strictEqual(zstCount, 3);
assert.strictEqual(vz.len, 2);
trunc_zst_unwind(vz, 10);
assert.strictEqual(zstCount, 3);
assert.strictEqual(vz.len, 2);

// D. Packed VecTruncate (unwind mode): element 1 panics; elements 2 & 3 STILL drop with unwindDepth===1,
//    v.len === 1 AND v.buf.length === 1 restored, unwindDepth restored to 0, original panic rethrown!
log = []; unwindDepth = 0;
const v3 = {{ buf: [{{ id: 0 }}, {{ id: 1 }}, {{ id: 2 }}, {{ id: 3 }}], len: 4 }};
dgBehavior = (x) => {{ if (x.id === 1) throw makePanic("boom1"); }};
let caught = null;
try {{ trunc_packed_unwind(v3, 1); }} catch (e) {{ caught = e; }}
assert(caught && caught.message === "panic: boom1");
assert.deepStrictEqual(log, [
  {{ id: 1, depth: 0 }},
  {{ id: 2, depth: 1 }},
  {{ id: 3, depth: 1 }},
]);
assert.strictEqual(unwindDepth, 0);
assert.strictEqual(v3.len, 1);
assert.strictEqual(v3.buf.length, 1);
assert.strictEqual(v3.buf[0].id, 0);

// E. Unpacked CapArr VecTruncate (unwind mode): preserves capacity and spare-capacity slots!
log = []; unwindDepth = 0;
const v4 = {{ buf: [{{ id: 0 }}, {{ id: 1 }}, {{ id: 2 }}, undefined, undefined], len: 3 }};
dgBehavior = (x) => {{ if (x.id === 1) throw makePanic("boom_cap"); }};
caught = null;
try {{ trunc_cap_unwind(v4, 1); }} catch (e) {{ caught = e; }}
assert(caught && caught.message === "panic: boom_cap");
assert.deepStrictEqual(log, [{{ id: 1, depth: 0 }}, {{ id: 2, depth: 1 }}]);
assert.strictEqual(v4.len, 1);
assert.strictEqual(v4.buf.length, 5);
assert.strictEqual(v4.buf[1].id, 1);
assert.strictEqual(v4.buf[2].id, 2);

// F. Double panic during drop aborts with "panic in a destructor during cleanup"!
log = []; unwindDepth = 0; abortedMsg = null;
const v5 = {{ buf: [{{ id: 0 }}, {{ id: 1 }}, {{ id: 2 }}], len: 3 }};
dgBehavior = (x) => {{ if (x.id === 1 || x.id === 2) throw makePanic("double"); }};
caught = null;
try {{ trunc_packed_unwind(v5, 0); }} catch (e) {{ caught = e; }}
assert(caught && __rt.is_abort(caught));
assert.strictEqual(abortedMsg, "panic in a destructor during cleanup");

// G. Abort thrown by element 1 immediately propagates without dropping element 2!
log = []; unwindDepth = 0;
const v6 = {{ buf: [{{ id: 0 }}, {{ id: 1 }}, {{ id: 2 }}], len: 3 }};
dgBehavior = (x) => {{ if (x.id === 1) throw makeAbort("fatal"); }};
caught = null;
try {{ trunc_packed_unwind(v6, 1); }} catch (e) {{ caught = e; }}
assert(caught && __rt.is_abort(caught) && caught.message === "abort: fatal");
assert.deepStrictEqual(log, [{{ id: 1, depth: 0 }}]);

// H. Packed unavailable-drop_glue fallback restores buf.length even when fallback throws!
const v7 = {{ buf: [{{ id: 0 }}, {{ id: 1 }}, {{ id: 2 }}], len: 3 }};
caught = null;
try {{ unavail_unwind(v7, 1); }} catch (e) {{ caught = e; }}
assert(caught && caught.message === "panic: fallback boom");
assert.strictEqual(v7.len, 1);
assert.strictEqual(v7.buf.length, 1);
"#
        );

        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node.js verification failed:\nstdout:\n{}\nstderr:\n{}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    fn cap_arr_vec_remove_uses_copy_within_and_clears_vacated_slot() {
        let rem_cap = run_vec_method_test(
            VecMethodFixtureKind::CapArr,
            StandardOperation::VecRemove,
            false,
        )
        .expect("cap VecRemove");
        assert!(
            rem_cap.contains(".copyWithin(")
                && rem_cap.contains("= undefined")
                && !rem_cap.contains(".pop()")
                && !rem_cap.contains(".splice("),
            "non-packed untracked CapArr VecRemove must use copyWithin + undefined clear:\n{rem_cap}"
        );
        let script = format!(
            "const assert = require('assert');\n\
             const __rt = {{ js_abort: (m) => {{ throw new Error(m); }} }};\n\
             function rem(a0, a1) {{\n{rem_cap}\n}}\n\
             const v = {{ buf: [{{x:1}},{{x:2}},{{x:3}},undefined,undefined], len: 3 }};\n\
             const out = rem(v, 0);\n\
             assert.strictEqual(out.x, 1);\n\
             assert.strictEqual(v.len, 2);\n\
             assert.strictEqual(v.buf.length, 5);\n\
             assert.strictEqual(v.buf[0].x, 2);\n\
             assert.strictEqual(v.buf[1].x, 3);\n\
             assert.strictEqual(v.buf[2], undefined);\n\
             const last = rem(v, 1);\n\
             assert.strictEqual(last.x, 3);\n\
             assert.strictEqual(v.len, 1);\n\
             assert.strictEqual(v.buf[1], undefined);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "matrix test covering rc_counted, rcfree, Option<Rc>, packed/cap storage, fail-closed rejections, and Node execution"
    )]
    fn vec_clone_fast_path_for_rc_counted_rcfree_and_option_rc_and_fail_closed_cases() {
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};
        use mires_object::index_vec::Idx;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey,
            HeapAllocator, IntFacts, IntWidth, JsShape, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta, TransparentField, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };
        use std::collections::{BTreeMap, BTreeSet};

        #[derive(Clone, Copy)]
        enum CloneCase {
            RcCountedPacked,
            RcCountedCap,
            OptionRcCountedPacked,
            OptionRcCountedCap,
            RcFreePacked,
            OptionRcFreeCap,
            FailUncommittedRc,
            FailIndirectRc,
            FailTransparentNewtype,
            FailNonNullNicheOption,
            FailPlainStruct,
        }

        let mk_td = |id: u128, kind: TypeKind, size: u64| -> TypeDescriptor {
            let tid = TypeId(id);
            let shape = match &kind {
                TypeKind::Integer { signed, width } => JsShape::Int(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => JsShape::Plain,
            };
            TypeDescriptor {
                id: tid,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    peeled: tid,
                    transparent: None,
                    crosses_transparent_union: false,
                    byte_element: false,
                    shape,
                    is_freeze: false,
                },
            }
        };

        let run_case = |case: CloneCase| -> Option<String> {
            let mut interns = Interns::new();
            let u32_ty = TypeId(1);
            let node_ty = TypeId(2);
            let rc_ty = TypeId(3);
            let opt_rc_ty = TypeId(4);
            let wrap_rc_ty = TypeId(5);
            let vec_ty = TypeId(6);
            let ref_vec_ty = TypeId(7);
            let ref_rc_ty = TypeId(8);
            let global_ty = TypeId(9);

            let rc_def = DefinitionId {
                crate_id: 2,
                local_hash: 401,
            };
            let opt_def = DefinitionId {
                crate_id: 2,
                local_hash: 402,
            };
            let node_def = DefinitionId {
                crate_id: 1,
                local_hash: 403,
            };
            let wrap_def = DefinitionId {
                crate_id: 1,
                local_hash: 404,
            };

            let f_val = interns.intern_str("val");
            let f_ptr = interns.intern_str("ptr");
            let f_inner = interns.intern_str("inner");
            let v_none = interns.intern_str("None");
            let v_some = interns.intern_str("Some");
            let f_0 = interns.intern_str("0");
            let s_vec = interns.intern_str("Vec");

            interns.types.insert(mk_td(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
            ));
            let mut node_d = mk_td(
                node_ty.0,
                TypeKind::Adt {
                    def: node_def,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: f_val,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f_val),
                            ty: u32_ty,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                4,
            );
            node_d.js.is_indirect = true;
            node_d.js.needs_clone = true;
            interns.types.insert(node_d);

            let rc_direct = !matches!(case, CloneCase::FailIndirectRc);
            let mut rc_d = mk_td(
                rc_ty.0,
                TypeKind::Adt {
                    def: rc_def,
                    args: vec![node_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: f_ptr,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f_ptr),
                            ty: node_ty,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                4,
            );
            rc_d.js.is_indirect = !rc_direct;
            rc_d.js.needs_clone = !rc_direct;
            interns.types.insert(rc_d);

            let mut opt_d = mk_td(
                opt_rc_ty.0,
                TypeKind::Adt {
                    def: opt_def,
                    args: vec![rc_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: v_none,
                                fields: Vec::new().into(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: v_some,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(f_0),
                                    ty: rc_ty,
                                    offset: 0,
                                }]
                                .into(),
                                logical_discr: 1,
                            },
                        ]
                        .into(),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Option,
                        },
                    },
                },
                4,
            );
            opt_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            if matches!(case, CloneCase::FailNonNullNicheOption) {
                opt_d.js.is_indirect = true;
                opt_d.js.needs_clone = true;
                interns.types.insert(opt_d);
            } else {
                opt_d.js.is_indirect = false;
                opt_d.js.needs_clone = false;
                interns.types.insert(opt_d);
                interns.types.set_specialized_enum_repr(
                    opt_rc_ty,
                    SpecializedEnumRepr::NullNiche {
                        none_variant: VariantIdx::new(0),
                        some_variant: VariantIdx::new(1),
                    },
                );
            }

            // User-defined `#[repr(transparent)] struct CustomCloneWrap(Rc<Node>)`:
            // peeled points to `rc_ty`, MUST fail closed because `CustomCloneWrap` may have a custom `Clone`.
            let mut wrap_d = mk_td(
                wrap_rc_ty.0,
                TypeKind::Adt {
                    def: wrap_def,
                    args: Vec::new(),
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: f_inner,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f_inner),
                            ty: rc_ty,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                4,
            );
            wrap_d.js.peeled = rc_ty;
            wrap_d.js.transparent = Some(TransparentField {
                field: FieldIdx::new(0),
                ty: rc_ty,
            });
            wrap_d.js.is_indirect = false;
            interns.types.insert(wrap_d);

            let global_d = mk_td(global_ty.0, TypeKind::Tuple(Vec::new()), 0);
            interns.types.insert(global_d);

            let elem_ty = match case {
                CloneCase::RcCountedPacked
                | CloneCase::RcCountedCap
                | CloneCase::RcFreePacked
                | CloneCase::FailUncommittedRc
                | CloneCase::FailIndirectRc => rc_ty,
                CloneCase::OptionRcCountedPacked
                | CloneCase::OptionRcCountedCap
                | CloneCase::OptionRcFreeCap
                | CloneCase::FailNonNullNicheOption => opt_rc_ty,
                CloneCase::FailTransparentNewtype => wrap_rc_ty,
                CloneCase::FailPlainStruct => node_ty,
            };

            let mut vec_d = mk_td(
                vec_ty.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 405,
                    },
                    args: vec![elem_ty, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: Vec::new().into(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                12,
            );
            vec_d.js.is_indirect = true;
            interns.types.insert(vec_d);

            let mut ref_vec_d = mk_td(
                ref_vec_ty.0,
                TypeKind::Reference {
                    pointee: vec_ty,
                    mutable: false,
                },
                4,
            );
            ref_vec_d.js.shape = JsShape::Pointer(PointerForm::Thin);
            interns.types.insert(ref_vec_d);

            let mut ref_rc_d = mk_td(
                ref_rc_ty.0,
                TypeKind::Reference {
                    pointee: rc_ty,
                    mutable: false,
                },
                4,
            );
            ref_rc_d.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(ref_rc_d);

            let sig = Signature {
                arguments: vec![ref_vec_ty],
                result: vec_ty,
                abi: AbiSignature::default(),
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 406,
                    },
                    instantiation: 0,
                },
                sig,
            );
            let entry = b.block();
            let a0 = b.param(ref_vec_ty, OriginId(0));
            let dummy = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                vec_ty,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut plan = crate::lower::plan::Plan::default();
            plan.names.insert(a0, "a0".to_owned());

            let mut heap = HeapPlan::default().with_native_vec(true);
            if matches!(
                case,
                CloneCase::RcCountedPacked
                    | CloneCase::OptionRcCountedPacked
                    | CloneCase::RcFreePacked
            ) {
                heap = heap.with_packed_arr_vec_types(BTreeSet::from([vec_ty]));
            }

            let rc_clone_item = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 407,
                },
                instantiation: 0,
            };
            let rc_clone_name = JsName::from("rc_clone_item");
            let mut item_index = ItemIndex::new();
            let mut rc_ops = BTreeMap::new();
            if !matches!(case, CloneCase::FailUncommittedRc) {
                item_index.insert(
                    rc_clone_item,
                    ItemEntry {
                        name: rc_clone_name.as_str().to_owned(),
                        params: None,
                        result: Some(rc_ty),
                        arguments: vec![ref_rc_ty],
                        caller_location: false,
                        caller_location_def: None,
                        is_core: true,
                        is_zst_closure_receiver: false,
                        standard: Some(StandardOperation::RcClone),
                    },
                );
                let rc_payload = match case {
                    CloneCase::RcFreePacked | CloneCase::OptionRcFreeCap => RcPayloadKind::Sized {
                        indirect: true,
                        zst: false,
                    },
                    _ => RcPayloadKind::Counted {
                        indirect: true,
                        zst: false,
                        intrusive: false,
                        detail: RcCountedDetail::Basic,
                    },
                };
                rc_ops.insert(
                    rc_clone_name,
                    RcCellInlineOp {
                        op: StandardOperation::RcClone,
                        payload_indirect: true,
                        payload_zst: false,
                        rc_payload: Some(rc_payload),
                        rc_direct,
                        guard_direct: false,
                        lock_ok_repr: None,
                    },
                );
            }

            let opts = Opts::default();
            let summary = ItemSummary::synthetic_available(JsName::from("vec_clone_rc"), None);
            let whole_plans = crate::lower::WholeProgramPlans {
                heap: &heap,
                items: &item_index,
                repr: crate::lower::CommittedReprBundle {
                    rc_cell_ops: Some(&rc_ops),
                    ..crate::lower::CommittedReprBundle::default()
                },
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &whole_plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = Op {
                result: Some(dummy),
                origin: OriginId(0),
                kind: OpKind::Copy(a0),
            };
            let lowered = cx
                .lower_native_vec_method_call(&op, StandardOperation::VecClone, &[a0])
                .expect("must not decline")?;
            let stmts = match lowered {
                Lowered::Done(s) => s,
                Lowered::Value(mut s, e) => {
                    s.push(jsast::Stmt::Return(Some(e)));
                    s
                }
                Lowered::Virtual(_, _) | Lowered::Pair(_, _) => panic!("unexpected lowered"),
            };
            Some(jsast::program_to_string(&stmts))
        };

        // Positive cases:
        let js_rc_packed = run_case(CloneCase::RcCountedPacked).expect("RcCounted packed");
        assert!(
            js_rc_packed.contains(".slice()")
                && !js_rc_packed.contains(".slice(0,")
                && js_rc_packed.contains(".$rc"),
            "RcCounted packed must emit 0-arg .slice() + $rc++ without 2-arg slice:\n{js_rc_packed}"
        );
        let js_rc_cap = run_case(CloneCase::RcCountedCap).expect("RcCounted cap");
        assert!(
            js_rc_cap.contains(".push(")
                && !js_rc_cap.contains(".slice(")
                && js_rc_cap.contains(".$rc"),
            "RcCounted cap must emit single-pass push loop without 2-arg .slice(0, l):\n{js_rc_cap}"
        );
        let js_opt_packed =
            run_case(CloneCase::OptionRcCountedPacked).expect("Option<RcCounted> packed");
        assert!(
            js_opt_packed.contains(".slice()")
                && !js_opt_packed.contains(".slice(0,")
                && js_opt_packed.contains("!== null")
                && js_opt_packed.contains(".$rc"),
            "Option<RcCounted> packed must emit 0-arg .slice() + $rc++ without 2-arg slice:\n{js_opt_packed}"
        );
        let js_opt_cap = run_case(CloneCase::OptionRcCountedCap).expect("Option<RcCounted> cap");
        assert!(
            js_opt_cap.contains(".push(")
                && !js_opt_cap.contains(".slice(")
                && js_opt_cap.contains("!== null")
                && js_opt_cap.contains(".$rc"),
            "Option<RcCounted> cap must emit single-pass push loop without 2-arg .slice(0, l):\n{js_opt_cap}"
        );
        let js_rcfree_packed = run_case(CloneCase::RcFreePacked).expect("RcFree packed");
        assert!(
            js_rcfree_packed.contains(".slice()")
                && !js_rcfree_packed.contains("while")
                && !js_rcfree_packed.contains(".$rc"),
            "RcFree packed must be loop-free .slice():\n{js_rcfree_packed}"
        );
        let js_opt_rcfree_cap = run_case(CloneCase::OptionRcFreeCap).expect("Option<RcFree> cap");
        assert!(
            js_opt_rcfree_cap.contains(".slice(0,")
                && !js_opt_rcfree_cap.contains("while")
                && !js_opt_rcfree_cap.contains(".$rc"),
            "Option<RcFree> cap must be loop-free .slice(0, l):\n{js_opt_rcfree_cap}"
        );

        // Negative fail-closed cases:
        assert!(
            run_case(CloneCase::FailUncommittedRc).is_none(),
            "uncommitted Vec<Rc> not in rc_cell_ops must fail closed"
        );
        assert!(
            run_case(CloneCase::FailIndirectRc).is_none(),
            "indirect Rc must fail closed"
        );
        assert!(
            run_case(CloneCase::FailTransparentNewtype).is_none(),
            "transparent user wrapper around Rc must fail closed"
        );
        assert!(
            run_case(CloneCase::FailNonNullNicheOption).is_none(),
            "non-NullNiche Option<Rc> must fail closed"
        );
        assert!(
            run_case(CloneCase::FailPlainStruct).is_none(),
            "arbitrary non-Rc struct must fail closed"
        );

        // Live Node.js execution verifying refcount increments, null handling, and empty fast path.
        let script = format!(
            "const assert = require('assert');\n\
             const __rt = {{ _nv_ea: () => [] }};\n\
             function cloneRcCap(a0) {{\n{js_rc_cap}\n}}\n\
             function cloneOptCap(a0) {{\n{js_opt_cap}\n}}\n\
             function cloneRcFree(a0) {{\n{js_rcfree_packed}\n}}\n\
             const c1 = {{ $rc: 1, v: {{ val: 10 }} }};\n\
             const c2 = {{ $rc: 3, v: {{ val: 20 }} }};\n\
             const v1 = {{ buf: [c1, c2, undefined, undefined], len: 2 }};\n\
             const cl1 = cloneRcCap(v1);\n\
             assert.strictEqual(cl1.len, 2);\n\
             assert.strictEqual(cl1.buf.length, 2);\n\
             assert.notStrictEqual(cl1.buf, v1.buf);\n\
             assert.strictEqual(cl1.buf[0], c1);\n\
             assert.strictEqual(cl1.buf[1], c2);\n\
             assert.strictEqual(c1.$rc, 2);\n\
             assert.strictEqual(c2.$rc, 4);\n\
             const emp1 = cloneRcCap({{ buf: [c1], len: 0 }});\n\
             assert.strictEqual(emp1.len, 0);\n\
             assert.strictEqual(emp1.buf.length, 0);\n\
             assert.strictEqual(c1.$rc, 2);\n\
             const v2 = {{ buf: [c1, null, c2, undefined], len: 3 }};\n\
             const cl2 = cloneOptCap(v2);\n\
             assert.strictEqual(cl2.len, 3);\n\
             assert.strictEqual(cl2.buf.length, 3);\n\
             assert.strictEqual(cl2.buf[0], c1);\n\
             assert.strictEqual(cl2.buf[1], null);\n\
             assert.strictEqual(cl2.buf[2], c2);\n\
             assert.strictEqual(c1.$rc, 3);\n\
             assert.strictEqual(c2.$rc, 5);\n\
             const v3 = {{ buf: [{{ val: 7 }}, {{ val: 8 }}], len: 2 }};\n\
             const cl3 = cloneRcFree(v3);\n\
             assert.strictEqual(cl3.len, 2);\n\
             assert.notStrictEqual(cl3.buf, v3.buf);\n\
             assert.strictEqual(cl3.buf[0], v3.buf[0]);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Vec<Rc>::clone check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Node.js execution test covering Vec<Rc>::insert (abort + unwind drop), slice::to_vec, extend_from_slice, and inline Rc clear/truncate"
    )]
    fn native_vec_rc_insert_extend_to_vec_and_inline_rc_drop_node_execution() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{CommittedReprBundle, WholeProgramPlans};
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};
        use mires_jir_ssa::repr::{FuncBuilder, Op, OpKind, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
            TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let node_ty = TypeId(3);
        let rc_ty = TypeId(4);
        let ref_mut_rc = TypeId(5);
        let opt_rc_ty = TypeId(6);
        let vec_rc_ty = TypeId(7);
        let ref_mut_vec_rc = TypeId(8);
        let slice_rc_ty = TypeId(9);
        let ref_slice_rc = TypeId(10);
        let vec_opt_ty = TypeId(11);
        let ref_mut_vec_opt = TypeId(12);
        let slice_opt_ty = TypeId(13);
        let ref_slice_opt = TypeId(14);

        let s_val = interns.intern_str("val");
        let s_node = interns.intern_str("Node");
        let s_rc = interns.intern_str("Rc");
        let s_vec = interns.intern_str("Vec");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");

        let mk_ref =
            |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if form == PointerForm::Thin { 4 } else { 8 },
                    NonZeroU64::new(4).unwrap(),
                ),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            };
        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(usize_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(node_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_ty),
        });
        interns
            .types
            .insert(mk_ref(ref_mut_rc, rc_ty, true, PointerForm::Slot));
        interns.types.insert(TypeDescriptor {
            id: opt_rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Transparent,
                                ty: rc_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_rc_ty)
            },
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        for (vty, elem, hash) in [(vec_rc_ty, rc_ty, 10u64), (vec_opt_ty, opt_rc_ty, 11u64)] {
            interns.types.insert(TypeDescriptor {
                id: vty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
                    .with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(vty)
                },
            });
        }
        interns
            .types
            .insert(mk_ref(ref_mut_vec_rc, vec_rc_ty, true, PointerForm::Thin));
        interns
            .types
            .insert(mk_ref(ref_mut_vec_opt, vec_opt_ty, true, PointerForm::Thin));
        interns.types.insert(TypeDescriptor {
            id: slice_rc_ty,
            name: None,
            kind: TypeKind::Slice(rc_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(slice_rc_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: slice_opt_ty,
            name: None,
            kind: TypeKind::Slice(opt_rc_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(slice_opt_ty)
            },
        });
        interns.types.insert(mk_ref(
            ref_slice_rc,
            slice_rc_ty,
            false,
            PointerForm::FatSlice,
        ));
        interns.types.insert(mk_ref(
            ref_slice_opt,
            slice_opt_ty,
            false,
            PointerForm::FatSlice,
        ));

        let rc_drop_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 900,
            },
            instantiation: 0,
        };
        let mut items = ItemIndex::new();
        items.insert(
            rc_drop_item,
            ItemEntry {
                name: "rc_drop_glue".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcDrop),
                arguments: vec![ref_mut_rc],
                result: Some(unit_ty),
            },
        );
        let mut rc_ops = BTreeMap::new();
        rc_ops.insert(
            JsName::new("rc_drop_glue".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcDrop,
                payload_indirect: true,
                payload_zst: false,
                rc_direct: true,
                guard_direct: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: true,
                    zst: false,
                    intrusive: false,
                    detail: RcCountedDetail::Drop {
                        elem_drop_glue: Some(JsName::new("node_dg".to_owned())),
                    },
                }),
                lock_ok_repr: None,
            },
        );
        let drop_glue = BTreeMap::from([(rc_ty, "rc_drop_glue".to_owned())]);

        let lower_op = |std_op: StandardOperation,
                        arg_tys: Vec<TypeId>,
                        res_ty: TypeId,
                        packed: bool,
                        unwind: bool|
         -> String {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: arg_tys.clone(),
                    result: res_ty,
                    abi: AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = b.block();
            let params: Vec<ValueId> = arg_tys.iter().map(|&t| b.param(t, OriginId(0))).collect();
            let dummy = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
                res_ty,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();
            let mut plan = crate::lower::plan::Plan::default();
            for (idx, &p) in params.iter().enumerate() {
                plan.names.insert(p, format!("a{idx}"));
            }
            let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
            let opts = Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed));
            let mut heap = HeapPlan::test_unregistered().with_native_vec(true);
            if packed {
                heap = heap.with_packed_arr_vec_types(BTreeSet::from([vec_rc_ty, vec_opt_ty]));
            }
            let vtables = VtableIndex::new();
            let whole_plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: unwind,
                repr: CommittedReprBundle {
                    rc_cell_ops: Some(&rc_ops),
                    ..CommittedReprBundle::default()
                },
                ..WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &whole_plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = Op {
                result: (res_ty != unit_ty).then_some(dummy),
                origin: OriginId(0),
                kind: OpKind::Copy(params[0]),
            };
            let lowered = cx
                .lower_native_vec_method_call(&op, std_op, &params)
                .expect("must not decline")
                .expect("must intercept");
            let stmts = match lowered {
                Lowered::Done(s) => s,
                Lowered::Value(mut s, e) => {
                    s.push(jsast::Stmt::Return(Some(e)));
                    s
                }
                Lowered::Virtual(_, _) | Lowered::Pair(_, _) => panic!("unexpected lowered"),
            };
            jsast::program_to_string(&stmts)
        };

        let js_ins_abort = lower_op(
            StandardOperation::VecInsert,
            vec![ref_mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            false,
        );
        let js_ins_unwind = lower_op(
            StandardOperation::VecInsert,
            vec![ref_mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            true,
        );
        let js_ext_rc = lower_op(
            StandardOperation::VecExtendFromSlice,
            vec![ref_mut_vec_rc, ref_slice_rc],
            unit_ty,
            true,
            false,
        );
        let js_tovec_opt = lower_op(
            StandardOperation::SliceToVec,
            vec![ref_slice_opt],
            vec_opt_ty,
            true,
            false,
        );
        let js_clear_rc = lower_op(
            StandardOperation::VecClear,
            vec![ref_mut_vec_rc],
            unit_ty,
            true,
            false,
        );
        let js_trunc_opt = lower_op(
            StandardOperation::VecTruncate,
            vec![ref_mut_vec_opt, usize_ty],
            unit_ty,
            true,
            true,
        );

        assert!(
            js_clear_rc.contains(".$rc")
                && js_clear_rc.contains("node_dg(")
                && !js_clear_rc.contains("$b:"),
            "Vec<Rc>::clear must inline $rc drop without allocating {{ $b, $o }} slots:\n{js_clear_rc}"
        );
        assert!(
            js_trunc_opt.contains("!== null")
                && js_trunc_opt.contains(".$rc")
                && js_trunc_opt.contains("node_dg(")
                && !js_trunc_opt.contains("$b:"),
            "Vec<Option<Rc>>::truncate must inline guarded $rc drop without {{ $b, $o }} slots:\n{js_trunc_opt}"
        );
        assert!(
            js_ext_rc.contains(".$rc")
                && js_tovec_opt.contains(".push(")
                && !js_tovec_opt.contains(".slice(")
                && js_tovec_opt.contains(".$rc"),
            "extend_from_slice and slice::to_vec must increment $rc in single-pass push loop:\n{js_ext_rc}\n---\n{js_tovec_opt}"
        );
        assert!(
            js_ins_unwind.contains("try") && js_ins_unwind.contains(".$rc"),
            "Vec<Rc>::insert under panic=unwind must drop val on OOB panic:\n{js_ins_unwind}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             const dropped = [];\n\
             let unwindDepth = 0;\n\
             let abortMsg = null;\n\
             let dropThrows = false;\n\
             function node_dg(v) {{\n\
               dropped.push(v.val);\n\
               if (dropThrows) throw new Error('drop panic');\n\
             }}\n\
             const __rt = {{\n\
               _nv_ea: () => [],\n\
               js_abort(m) {{ abortMsg = m; const e = new Error(m); e.__abort = true; throw e; }},\n\
               js_panic_error(m) {{ throw new Error(m); }},\n\
               is_abort(e) {{ return !!(e && e.__abort); }},\n\
               unwind_enter() {{ unwindDepth++; }},\n\
               unwind_exit() {{ unwindDepth--; }},\n\
             }};\n\
             function insAbort(a0, a1, a2) {{\n{js_ins_abort}\n}}\n\
             function insUnwind(a0, a1, a2) {{\n{js_ins_unwind}\n}}\n\
             function extRc(a0, a1) {{\n{js_ext_rc}\n}}\n\
             function toVecOpt(a0) {{\n{js_tovec_opt}\n}}\n\
             function clearRc(a0) {{\n{js_clear_rc}\n}}\n\
             function truncOpt(a0, a1) {{\n{js_trunc_opt}\n}}\n\
             const c1 = {{ $rc: 1, v: {{ val: 10 }} }};\n\
             const c2 = {{ $rc: 2, v: {{ val: 20 }} }};\n\
             const c3 = {{ $rc: 1, v: {{ val: 30 }} }};\n\
             const v = {{ buf: [c1, c3], len: 2 }};\n\
             insAbort(v, 1, c2);\n\
             assert.strictEqual(v.len, 3);\n\
             assert.deepStrictEqual(v.buf.map(x => x.v.val), [10, 20, 30]);\n\
             // OOB insert under panic=unwind drops val cleanly!\n\
             const c_oob = {{ $rc: 1, v: {{ val: 99 }} }};\n\
             assert.throws(() => insUnwind(v, 9, c_oob), /insertion index/);\n\
             assert.strictEqual(c_oob.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [99]);\n\
             assert.strictEqual(unwindDepth, 0);\n\
             // extend_from_slice + slice::to_vec increment $rc\n\
             const dst = {{ buf: [], len: 0 }};\n\
             extRc(dst, {{ $b: [c1, c2, c3], $o: 1, $l: 2 }});\n\
             assert.strictEqual(dst.len, 2);\n\
             assert.strictEqual(c2.$rc, 3);\n\
             assert.strictEqual(c3.$rc, 2);\n\
             const optVec = toVecOpt({{ $b: [c1, null, c2], $o: 0, $l: 3 }});\n\
             assert.strictEqual(optVec.len, 3);\n\
             assert.strictEqual(optVec.buf[1], null);\n\
             assert.strictEqual(c1.$rc, 2);\n\
             assert.strictEqual(c2.$rc, 4);\n\
             // clearRc decrements $rc and only calls node_dg when $rc === 0\n\
             clearRc(v);\n\
             assert.strictEqual(v.len, 0);\n\
             assert.strictEqual(v.buf.length, 0);\n\
             assert.strictEqual(c1.$rc, 1);\n\
             assert.strictEqual(c2.$rc, 3);\n\
             assert.strictEqual(c3.$rc, 1);\n\
             assert.deepStrictEqual(dropped, [99]);\n\
             // truncOpt drops remaining elements and fires node_dg on rc->0\n\
             const c4 = {{ $rc: 1, v: {{ val: 40 }} }};\n\
             const ov2 = {{ buf: [c1, null, c4], len: 3 }};\n\
             truncOpt(ov2, 1);\n\
             assert.strictEqual(ov2.len, 1);\n\
             assert.strictEqual(ov2.buf.length, 1);\n\
             assert.strictEqual(c4.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [99, 40]);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Vec<Rc> insert/extend/to_vec/clear/truncate failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end packed Vec<intrusive Rc<Node>> and Vec<Option<intrusive Rc<Node>>> with_capacity/clone/extend/clear/truncate Node execution test"
    )]
    fn packed_vec_of_intrusive_rc_with_capacity_clone_extend_clear_truncate_executes_in_node() {
        use std::collections::{BTreeMap, BTreeSet};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::semantic::{BodySemantic, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
            IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            SpecializedEnumRepr, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};

        let mut interns = Interns::new();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let s_node = interns.intern_str("Node");
        let s_val = interns.intern_str("val");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let node_ty = TypeId(4);
        let rc_ty = TypeId(5);
        let ref_rc_ty = TypeId(6);
        let mut_rc_ty = TypeId(7);
        let opt_rc_ty = TypeId(8);
        let vec_rc_ty = TypeId(9);
        let ref_vec_rc_ty = TypeId(10);
        let mut_vec_rc_ty = TypeId(11);
        let slice_rc_ty = TypeId(12);
        let ref_slice_rc_ty = TypeId(13);
        let vec_opt_ty = TypeId(14);
        let ref_vec_opt_ty = TypeId(15);
        let mut_vec_opt_ty = TypeId(16);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        for (id, width) in [(usize_ty, IntWidth::W32), (u32_ty, IntWidth::W32)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(id),
            });
        }
        let mut node_js = JsFacts::plain(node_ty);
        node_js.is_indirect = true;
        node_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: node_ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: node_js,
        });
        interns.intern_type(TypeDescriptor {
            id: rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_ty),
        });
        let mut opt_js = JsFacts::plain(opt_rc_ty);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: opt_rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 3,
                    local_hash: 8,
                },
                args: vec![rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: rc_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        for (id, elem) in [(vec_rc_ty, rc_ty), (vec_opt_ty, opt_rc_ty)] {
            let mut vjs = JsFacts::plain(id);
            vjs.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: mires_object::jir::semantic::DefinitionId {
                        crate_id: 2,
                        local_hash: id.0 as u64,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
                js: vjs,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: slice_rc_ty,
            name: None,
            kind: TypeKind::Slice(rc_ty),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(slice_rc_ty),
        });
        for (id, pointee, mutable, form) in [
            (ref_rc_ty, rc_ty, false, PointerForm::Slot),
            (mut_rc_ty, rc_ty, true, PointerForm::Slot),
            (ref_vec_rc_ty, vec_rc_ty, false, PointerForm::Thin),
            (mut_vec_rc_ty, vec_rc_ty, true, PointerForm::Thin),
            (ref_slice_rc_ty, slice_rc_ty, false, PointerForm::FatSlice),
            (ref_vec_opt_ty, vec_opt_ty, false, PointerForm::Thin),
            (mut_vec_opt_ty, vec_opt_ty, true, PointerForm::Thin),
        ] {
            let mut pjs = JsFacts::plain(id);
            pjs.shape = JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 8 } else { 4 },
                    align4,
                ),
                js: pjs,
            });
        }

        let mut items = BTreeMap::new();
        let rc_drop_item = mires_object::jir::semantic::ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 2,
                local_hash: 99,
            },
            instantiation: 0,
        };
        items.insert(
            rc_drop_item,
            crate::lower::js::host::ItemEntry {
                name: "rc_drop_glue".to_owned(),
                params: Some(1),
                result: Some(unit_ty),
                arguments: vec![mut_rc_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcDrop),
            },
        );
        let rc_clone_item = mires_object::jir::semantic::ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 2,
                local_hash: 100,
            },
            instantiation: 0,
        };
        items.insert(
            rc_clone_item,
            crate::lower::js::host::ItemEntry {
                name: "rc_clone_fn".to_owned(),
                params: Some(1),
                result: Some(rc_ty),
                arguments: vec![ref_rc_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcClone),
            },
        );
        let mut rc_ops = BTreeMap::new();
        rc_ops.insert(
            JsName::new("rc_drop_glue".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcDrop,
                payload_indirect: true,
                payload_zst: false,
                rc_direct: true,
                guard_direct: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: true,
                    zst: false,
                    intrusive: true,
                    detail: RcCountedDetail::Drop {
                        elem_drop_glue: Some(JsName::new("node_dg".to_owned())),
                    },
                }),
                lock_ok_repr: None,
            },
        );
        rc_ops.insert(
            JsName::new("rc_clone_fn".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcClone,
                payload_indirect: true,
                payload_zst: false,
                rc_direct: true,
                guard_direct: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: true,
                    zst: false,
                    intrusive: true,
                    detail: RcCountedDetail::Basic,
                }),
                lock_ok_repr: None,
            },
        );
        let drop_glue = BTreeMap::from([(rc_ty, "rc_drop_glue".to_owned())]);

        let lower_op = |std_op: StandardOperation,
                        arg_tys: Vec<TypeId>,
                        res_ty: TypeId|
         -> String {
            let mut b = mires_jir_ssa::repr::FuncBuilder::new(
                mires_object::jir::semantic::ItemId {
                    definition: mires_object::jir::semantic::DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                mires_object::jir::semantic::Signature {
                    arguments: arg_tys.clone(),
                    result: res_ty,
                    abi: mires_object::jir::semantic::AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..Default::default()
                    },
                },
            );
            let mut params = Vec::new();
            for &t in &arg_tys {
                params.push(b.param(t, mires_object::jir::origin::OriginId(0)));
            }
            let call_kind = OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: rc_drop_item,
                    link_name: mires_object::jir::StrId(0),
                },
                args: params,
                track_caller: mires_object::jir::origin::CallerLocation::None,
                semantic: mires_object::jir::semantic::CallSemantic::Standard(std_op),
            };
            if res_ty != unit_ty {
                let r = b.op(
                    mires_jir_ssa::repr::FuncBuilder::ENTRY,
                    call_kind,
                    res_ty,
                    mires_object::jir::origin::OriginId(0),
                );
                b.terminate(
                    mires_jir_ssa::repr::FuncBuilder::ENTRY,
                    mires_jir_ssa::repr::RTerm::Return(Some(r)),
                );
            } else {
                b.effect(
                    mires_jir_ssa::repr::FuncBuilder::ENTRY,
                    call_kind,
                    mires_object::jir::origin::OriginId(0),
                );
                b.terminate(
                    mires_jir_ssa::repr::FuncBuilder::ENTRY,
                    mires_jir_ssa::repr::RTerm::Return(None),
                );
            }
            let func = b.finish();
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_native_vec(true)
                .with_packed_arr_vec_types(BTreeSet::from([vec_rc_ty, vec_opt_ty]));
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let mut plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            plans.repr.rc_cell_ops = Some(&rc_ops);
            plans.repr.has_rc_cell = true;
            let js_name = JsName::new("vec_op".to_owned());
            let summary =
                mires_object::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_with_cap = lower_op(
            StandardOperation::NativeVecWithCapacity,
            vec![usize_ty],
            vec_rc_ty,
        );
        let js_clone_opt = lower_op(
            StandardOperation::VecClone,
            vec![ref_vec_opt_ty],
            vec_opt_ty,
        );
        let js_ext_rc = lower_op(
            StandardOperation::VecExtendFromSlice,
            vec![mut_vec_rc_ty, ref_slice_rc_ty],
            unit_ty,
        );
        let js_clear_rc = lower_op(StandardOperation::VecClear, vec![mut_vec_rc_ty], unit_ty);
        let js_trunc_opt = lower_op(
            StandardOperation::VecTruncate,
            vec![mut_vec_opt_ty, usize_ty],
            unit_ty,
        );

        assert!(
            !js_with_cap.contains("nv_with_cap_arr") && !js_with_cap.contains("new Array"),
            "packed NativeVecWithCapacity must emit [] (never HOLEY_ELEMENTS):\n{js_with_cap}"
        );
        assert!(
            js_clone_opt.contains(".slice()")
                && !js_clone_opt.contains(".slice(0,")
                && js_clone_opt.contains(".$rc"),
            "packed Vec<Option<intrusive Rc>>::clone must use 0-arg .slice() + $rc++:\n{js_clone_opt}"
        );
        assert!(
            js_ext_rc.contains(".push(") && js_ext_rc.contains(".$rc"),
            "packed Vec<intrusive Rc>::extend_from_slice must use .push() + $rc++:\n{js_ext_rc}"
        );
        assert!(
            !js_clear_rc.contains(".v") && js_clear_rc.contains("node_dg("),
            "intrusive Vec<Rc>::clear must pass element directly to node_dg (no .v):\n{js_clear_rc}"
        );
        assert!(
            !js_trunc_opt.contains(".v") && js_trunc_opt.contains("node_dg("),
            "intrusive Vec<Option<Rc>>::truncate must pass element directly to node_dg (no .v):\n{js_trunc_opt}"
        );

        let rename_fn =
            |js: &str, name: &str| js.replacen("function vec_op(", &format!("function {name}("), 1);
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const dropped = [];\n\
             function node_dg(e) {{ dropped.push(e.val); }}\n\
             const __rt = {{ js_abort(m) {{ throw new Error(m); }} }};\n\
             {}\n{}\n{}\n{}\n{}\n\
             const v = withCap(16);\n\
             assert.strictEqual(v.buf.length, 0);\n\
             assert.strictEqual(v.len, 0);\n\
             const n1 = {{ $rc: 1, val: 11 }};\n\
             const n2 = {{ $rc: 1, val: 22 }};\n\
             extRc(v, {{ $b: [n1, n2], $o: 0, $l: 2 }});\n\
             assert.strictEqual(v.len, 2);\n\
             assert.strictEqual(v.buf.length, 2);\n\
             assert.strictEqual(n1.$rc, 2);\n\
             assert.strictEqual(n2.$rc, 2);\n\
             const ov = {{ buf: [n1, null, n2], len: 3 }};\n\
             const ov2 = cloneOpt(ov);\n\
             assert.strictEqual(ov2.len, 3);\n\
             assert.strictEqual(ov2.buf[1], null);\n\
             assert.strictEqual(n1.$rc, 3);\n\
             assert.strictEqual(n2.$rc, 3);\n\
             clearRc(v);\n\
             assert.strictEqual(v.len, 0);\n\
             assert.strictEqual(v.buf.length, 0);\n\
             assert.strictEqual(n1.$rc, 2);\n\
             assert.strictEqual(n2.$rc, 2);\n\
             assert.deepStrictEqual(dropped, []);\n\
             const n3 = {{ $rc: 1, val: 33 }};\n\
             const ov3 = {{ buf: [n1, null, n3], len: 3 }};\n\
             truncOpt(ov3, 1);\n\
             assert.strictEqual(ov3.len, 1);\n\
             assert.strictEqual(ov3.buf.length, 1);\n\
             assert.strictEqual(n3.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [33]);\n",
            rename_fn(&js_with_cap, "withCap"),
            rename_fn(&js_clone_opt, "cloneOpt"),
            rename_fn(&js_ext_rc, "extRc"),
            rename_fn(&js_clear_rc, "clearRc"),
            rename_fn(&js_trunc_opt, "truncOpt"),
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node packed Vec<intrusive Rc> test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Vec::from_elem Node test constructs TypedArray, packed JsArray, ZST, and indirect struct fixtures"
    )]
    fn vec_from_elem_lowers_typed_array_js_array_zst_and_preserves_neg_zero_and_aliasing() {
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        use crate::item::JsName;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::{BodySemantic, ConstTree};
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, FloatWidth, HeapAllocator, IntFacts,
            IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta, TypeDescriptor, TypeId, TypeKind,
        };

        let mut interns = Interns::new();
        let align1 = NonZeroU64::new(1).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let s_box = interns.intern_str("Boxed");
        let s_val = interns.intern_str("val");
        let s_fallback = interns.intern_str("from_elem_fallback");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let f64_ty = TypeId(3);
        let u32_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let indirect_ty = TypeId(6);
        let vec_f64_ty = TypeId(7);
        let vec_u32_ty = TypeId(8);
        let vec_bool_ty = TypeId(9);
        let vec_zst_ty = TypeId(10);
        let vec_indirect_ty = TypeId(11);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        for (id, width, signed) in [
            (usize_ty, IntWidth::W32, false),
            (u32_ty, IntWidth::W32, false),
        ] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Int(IntFacts { signed, width });
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(4, align4),
                js,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts::plain(f64_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, align1),
            js: JsFacts::plain(bool_ty),
        });
        let mut ind_js = JsFacts::plain(indirect_ty);
        ind_js.is_indirect = true;
        ind_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: indirect_ty,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: mires_object::jir::semantic::DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: ind_js,
        });
        for (id, elem) in [
            (vec_f64_ty, f64_ty),
            (vec_u32_ty, u32_ty),
            (vec_bool_ty, bool_ty),
            (vec_zst_ty, unit_ty),
            (vec_indirect_ty, indirect_ty),
        ] {
            let mut vjs = JsFacts::plain(id);
            vjs.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: mires_object::jir::semantic::DefinitionId {
                        crate_id: 2,
                        local_hash: id.0 as u64,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
                js: vjs,
            });
        }

        let fallback_item = mires_object::jir::semantic::ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 2,
                local_hash: 200,
            },
            instantiation: 0,
        };
        let lower_case = |fn_name: &str,
                          elem_ty: TypeId,
                          vec_ty: TypeId,
                          const_elem: Option<(u128, IntWidth)>,
                          const_n: Option<u128>|
         -> String {
            let mut arg_tys = Vec::new();
            if const_elem.is_none() {
                arg_tys.push(elem_ty);
            }
            if const_n.is_none() {
                arg_tys.push(usize_ty);
            }
            let mut b = mires_jir_ssa::repr::FuncBuilder::new(
                mires_object::jir::semantic::ItemId {
                    definition: mires_object::jir::semantic::DefinitionId {
                        crate_id: 9,
                        local_hash: 300,
                    },
                    instantiation: 0,
                },
                mires_object::jir::semantic::Signature {
                    arguments: arg_tys.clone(),
                    result: vec_ty,
                    abi: mires_object::jir::semantic::AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..Default::default()
                    },
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let elem_v = match const_elem {
                Some((bits, width)) => b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits, width }),
                    elem_ty,
                    mires_object::jir::origin::OriginId(0),
                ),
                None => b.param(elem_ty, mires_object::jir::origin::OriginId(0)),
            };
            let n_v = match const_n {
                Some(bits) => b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits,
                        width: IntWidth::W32,
                    }),
                    usize_ty,
                    mires_object::jir::origin::OriginId(0),
                ),
                None => b.param(usize_ty, mires_object::jir::origin::OriginId(0)),
            };
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: fallback_item,
                        link_name: s_fallback,
                    },
                    args: vec![elem_v, n_v],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: mires_object::jir::semantic::CallSemantic::Standard(
                        StandardOperation::VecFromElem,
                    ),
                },
                vec_ty,
                mires_object::jir::origin::OriginId(0),
            );
            b.terminate(e, mires_jir_ssa::repr::RTerm::Return(Some(res)));
            let func = b.finish();
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_native_vec(true)
                .with_packed_arr_vec_types(BTreeSet::from([vec_bool_ty]));
            let items = BTreeMap::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let js_name = JsName::new(fn_name.to_owned());
            let summary =
                mires_object::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_f64_pos0_const = lower_case(
            "f64_pos0_const",
            f64_ty,
            vec_f64_ty,
            Some((0.0_f64.to_bits() as u128, IntWidth::W64)),
            Some(4),
        );
        let js_f64_pos0_dyn = lower_case(
            "f64_pos0_dyn",
            f64_ty,
            vec_f64_ty,
            Some((0.0_f64.to_bits() as u128, IntWidth::W64)),
            None,
        );
        let js_f64_neg0_const = lower_case(
            "f64_neg0_const",
            f64_ty,
            vec_f64_ty,
            Some(((-0.0_f64).to_bits() as u128, IntWidth::W64)),
            Some(4),
        );
        let js_f64_dyn = lower_case("f64_dyn", f64_ty, vec_f64_ty, None, None);
        let js_u32_dyn = lower_case("u32_dyn", u32_ty, vec_u32_ty, None, None);
        let js_bool_dyn = lower_case("bool_dyn", bool_ty, vec_bool_ty, None, None);
        let js_zst_dyn = lower_case("zst_dyn", unit_ty, vec_zst_ty, None, None);
        let js_indirect = lower_case("ind_dyn", indirect_ty, vec_indirect_ty, None, None);

        assert!(
            js_f64_pos0_const.contains("new Float64Array(4)")
                && !js_f64_pos0_const.contains(".fill(")
                && !js_f64_pos0_const.contains("from_elem_fallback"),
            "vec![+0.0; 4] must emit zero-filled Float64Array(4) without .fill:\n{js_f64_pos0_const}"
        );
        assert!(
            js_f64_pos0_dyn.contains("nv_zeroed_f64") && !js_f64_pos0_dyn.contains(".fill("),
            "vec![+0.0; n] must call nv_zeroed_f64 directly without .fill:\n{js_f64_pos0_dyn}"
        );
        assert!(
            js_f64_neg0_const.contains(".fill("),
            "vec![-0.0; 4] MUST preserve IEEE-754 negative zero via .fill(-0):\n{js_f64_neg0_const}"
        );
        assert!(
            js_bool_dyn.contains("nv_zeroed_arr_p"),
            "packed Vec<bool> from_elem must call nv_zeroed_arr_p:\n{js_bool_dyn}"
        );
        assert!(
            js_zst_dyn.contains("undefined") && !js_zst_dyn.contains("from_elem_fallback"),
            "Vec<()> from_elem must emit ZST {{ buf: undefined, len: n }}:\n{js_zst_dyn}"
        );
        assert!(
            js_indirect.contains("from_elem_fallback"),
            "indirect non-Copy Vec<Boxed> from_elem MUST fail closed to fallback to prevent aliasing:\n{js_indirect}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const __rt = {{\n\
               _cap_overflow() {{ throw new Error('capacity overflow'); }},\n\
               nv_zeroed_f64(n, max) {{\n\
                 if (n === 0) return {{ buf: new Float64Array(0), len: 0 }};\n\
                 if (n > max) this._cap_overflow();\n\
                 return {{ buf: new Float64Array(n), len: n }};\n\
               }},\n\
               nv_zeroed_u32(n, max) {{\n\
                 if (n === 0) return {{ buf: new Uint32Array(0), len: 0 }};\n\
                 if (n > max) this._cap_overflow();\n\
                 return {{ buf: new Uint32Array(n), len: n }};\n\
               }},\n\
               nv_zeroed_arr_p(n, max, val) {{\n\
                 if (n > max) this._cap_overflow();\n\
                 const b = [];\n\
                 for (let i = 0; i < n; i++) b.push(val);\n\
                 return {{ buf: b, len: n }};\n\
               }},\n\
             }};\n\
             {js_f64_pos0_const}\n{js_f64_pos0_dyn}\n{js_f64_neg0_const}\n{js_f64_dyn}\n{js_u32_dyn}\n{js_bool_dyn}\n{js_zst_dyn}\n\
             const p0 = f64_pos0_const();\n\
             assert.strictEqual(p0.len, 4);\n\
             assert.strictEqual(Object.is(p0.buf[0], 0), true);\n\
             const p0d = f64_pos0_dyn(3);\n\
             assert.strictEqual(p0d.len, 3);\n\
             assert.strictEqual(Object.is(p0d.buf[2], 0), true);\n\
             const n0 = f64_neg0_const();\n\
             assert.strictEqual(n0.len, 4);\n\
             assert.strictEqual(Object.is(n0.buf[0], -0), true);\n\
             assert.strictEqual(Object.is(n0.buf[3], -0), true);\n\
             const fd = f64_dyn(3.5, 5);\n\
             assert.deepStrictEqual(Array.from(fd.buf), [3.5, 3.5, 3.5, 3.5, 3.5]);\n\
             const fd0 = f64_dyn(3.5, 0);\n\
             assert.strictEqual(fd0.len, 0);\n\
             assert.throws(() => f64_dyn(1.0, 0x3FFFFFFF), /capacity overflow/);\n\
             const ud = u32_dyn(0xFFFFFFFF, 3);\n\
             assert.deepStrictEqual(Array.from(ud.buf), [4294967295, 4294967295, 4294967295]);\n\
             const bd = bool_dyn(true, 3);\n\
             assert.deepStrictEqual(bd.buf, [true, true, true]);\n\
             const zd = zst_dyn(undefined, 9);\n\
             assert.strictEqual(zd.buf, undefined);\n\
             assert.strictEqual(zd.len, 9);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Vec::from_elem test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end const-None NullNiche Vec::from_elem + Vec::resize test with Node execution and fail-closed negatives"
    )]
    fn vec_from_elem_and_resize_const_null_niche_and_fail_closed() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::{Idx, IndexVec};
        use mires_object::jir::semantic::{BodySemantic, ConstTree, DefinitionId, ItemId};
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldKey, HeapAllocator, IntFacts, IntWidth, JsShape, NominalAbi, PinnedBoundary,
            SpecializedEnumRepr, StructCandidate, StructMeta, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };
        use std::collections::{BTreeMap, BTreeSet};

        let mut interns = Interns::default();
        let s_item = interns.intern_str("VirtualItem");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_tagged = interns.intern_str("TaggedEnum");
        let s_empty = interns.intern_str("Empty");
        let s_full = interns.intern_str("Full");
        let s_vec = interns.intern_str("Vec");
        let s_from_elem_fb = interns.intern_str("from_elem_fallback");
        let s_resize_fb = interns.intern_str("resize_fallback");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let item_ty = TypeId(3);
        let opt_nodrop_ty = TypeId(4);
        let opt_drop_ty = TypeId(5);
        let tagged_ty = TypeId(6);
        let vec_opt_nodrop_ty = TypeId(7);
        let vec_opt_drop_ty = TypeId(8);
        let vec_tagged_ty = TypeId(9);
        let mut_vec_opt_nodrop_ty = TypeId(10);
        let mut_vec_opt_drop_ty = TypeId(11);

        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let plain_js = |id: TypeId| JsFacts::plain(id);
        let indirect_js = |id: TypeId| JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(id)
        };

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                width: IntWidth::W32,
                signed: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..plain_js(usize_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 200,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, nz8),
            js: indirect_js(item_ty),
        });

        let mk_opt = |id: TypeId, hash: u64, needs_drop: bool| {
            let layout = if needs_drop {
                LayoutFacts::sized(24, nz8).with_drop(DropKind::Own)
            } else {
                LayoutFacts::sized(24, nz8)
            };
            TypeDescriptor {
                id,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![item_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: item_ty,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Option,
                        },
                    },
                },
                layout,
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..indirect_js(id)
                },
            }
        };
        interns.intern_type(mk_opt(opt_nodrop_ty, 201, false));
        interns.types.set_specialized_enum_repr(
            opt_nodrop_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx::new(0),
                some_variant: VariantIdx::new(1),
            },
        );
        interns.intern_type(mk_opt(opt_drop_ty, 202, true));
        interns.types.set_specialized_enum_repr(
            opt_drop_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx::new(0),
                some_variant: VariantIdx::new(1),
            },
        );

        // Tagged-object enum (`WireEnumRepr::Tag { fieldless: false }`): unit variant allocates
        // mutable `{ TAG: "Empty" }` object -> MUST fail closed!
        interns.intern_type(TypeDescriptor {
            id: tagged_ty,
            name: Some(s_tagged),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 203,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_empty,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_full,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: item_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, nz8),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..indirect_js(tagged_ty)
            },
        });

        let mk_vec = |id: TypeId, elem: TypeId, hash: u64| TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..plain_js(id)
            },
        };
        interns.intern_type(mk_vec(vec_opt_nodrop_ty, opt_nodrop_ty, 210));
        interns.intern_type(mk_vec(vec_opt_drop_ty, opt_drop_ty, 211));
        interns.intern_type(mk_vec(vec_tagged_ty, tagged_ty, 212));

        let mk_mut_ref = |id: TypeId, pt: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: pt,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..plain_js(id)
            },
        };
        interns.intern_type(mk_mut_ref(mut_vec_opt_nodrop_ty, vec_opt_nodrop_ty));
        interns.intern_type(mk_mut_ref(mut_vec_opt_drop_ty, vec_opt_drop_ty));

        let fallback_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 299,
            },
            instantiation: 0,
        };
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = BTreeMap::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();

        enum FillSpec {
            ConstNone,
            ParamElem,
            SomeAgg,
        }

        let lower_from_elem = |fn_name: &str,
                               elem_ty: TypeId,
                               vec_ty: TypeId,
                               fill: FillSpec,
                               packed: bool,
                               const_n: Option<u128>,
                               with_zst_alloc: bool|
         -> String {
            let mut arg_tys = Vec::new();
            match fill {
                FillSpec::ConstNone => {}
                FillSpec::ParamElem => arg_tys.push(elem_ty),
                FillSpec::SomeAgg => arg_tys.push(item_ty),
            }
            if const_n.is_none() {
                arg_tys.push(usize_ty);
            }
            let sig = Signature {
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: arg_tys,
                result: vec_ty,
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 300,
                    },
                    instantiation: 0,
                },
                sig,
            );
            let e = FuncBuilder::ENTRY;
            let elem_v = match fill {
                FillSpec::ConstNone => b.op(
                    e,
                    OpKind::Const(ConstTree::Variant {
                        variant: VariantIdx(0),
                        fields: Vec::new(),
                    }),
                    elem_ty,
                    OriginId(0),
                ),
                FillSpec::ParamElem => b.param(elem_ty, OriginId(0)),
                FillSpec::SomeAgg => {
                    let payload = b.param(item_ty, OriginId(0));
                    b.op(
                        e,
                        OpKind::Aggregate {
                            ty: elem_ty,
                            variant: 1,
                            active_field: None,
                            fields: vec![payload],
                        },
                        elem_ty,
                        OriginId(0),
                    )
                }
            };
            let n_v = match const_n {
                Some(c) => b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: c,
                        width: IntWidth::W32,
                    }),
                    usize_ty,
                    OriginId(0),
                ),
                None => b.param(usize_ty, OriginId(0)),
            };
            let mut call_args = vec![elem_v, n_v];
            if with_zst_alloc {
                let zst = b.op(e, OpKind::Const(ConstTree::Unit), unit_ty, OriginId(0));
                call_args.push(zst);
            }
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: fallback_item,
                        link_name: s_from_elem_fb,
                    },
                    args: call_args,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: mires_object::jir::semantic::CallSemantic::Standard(
                        StandardOperation::VecFromElem,
                    ),
                },
                vec_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let mut heap = HeapPlan::default().with_native_vec(true);
            if packed {
                heap = heap.with_packed_arr_vec_types(BTreeSet::from([vec_ty]));
            }
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let lower_resize = |fn_name: &str,
                            elem_ty: TypeId,
                            vec_ty: TypeId,
                            mut_vec_ty: TypeId,
                            const_none: bool,
                            packed: bool,
                            drop_fn: Option<&str>|
         -> String {
            let mut arg_tys = vec![mut_vec_ty, usize_ty];
            if !const_none {
                arg_tys.push(elem_ty);
            }
            let sig = Signature {
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: arg_tys,
                result: unit_ty,
            };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 301,
                    },
                    instantiation: 0,
                },
                sig,
            );
            let e = FuncBuilder::ENTRY;
            let v_arg = b.param(mut_vec_ty, OriginId(0));
            let nl_arg = b.param(usize_ty, OriginId(0));
            let val_arg = if const_none {
                b.op(
                    e,
                    OpKind::Const(ConstTree::Variant {
                        variant: VariantIdx(0),
                        fields: Vec::new(),
                    }),
                    elem_ty,
                    OriginId(0),
                )
            } else {
                b.param(elem_ty, OriginId(0))
            };
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: fallback_item,
                        link_name: s_resize_fb,
                    },
                    args: vec![v_arg, nl_arg, val_arg],
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                    semantic: mires_object::jir::semantic::CallSemantic::Standard(
                        StandardOperation::VecResize,
                    ),
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(None));
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let mut heap = HeapPlan::default().with_native_vec(true);
            if packed {
                heap = heap.with_packed_arr_vec_types(BTreeSet::from([vec_ty]));
            }
            let mut drop_glue = BTreeMap::new();
            if let Some(df) = drop_fn {
                drop_glue.insert(elem_ty, df.to_owned());
            }
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // Positives:
        let js_fe_packed = lower_from_elem(
            "fe_none_packed",
            opt_drop_ty,
            vec_opt_drop_ty,
            FillSpec::ConstNone,
            true,
            None,
            false,
        );
        let js_fe_cap_zst = lower_from_elem(
            "fe_none_cap_zst",
            opt_drop_ty,
            vec_opt_drop_ty,
            FillSpec::ConstNone,
            false,
            None,
            true,
        );
        let js_fe_zero = lower_from_elem(
            "fe_none_zero",
            opt_drop_ty,
            vec_opt_drop_ty,
            FillSpec::ConstNone,
            true,
            Some(0),
            false,
        );
        let js_rs_drop = lower_resize(
            "rs_none_drop",
            opt_drop_ty,
            vec_opt_drop_ty,
            mut_vec_opt_drop_ty,
            true,
            false,
            Some("drop_opt_item"),
        );
        let js_rs_nodrop = lower_resize(
            "rs_none_nodrop",
            opt_nodrop_ty,
            vec_opt_nodrop_ty,
            mut_vec_opt_nodrop_ty,
            true,
            false,
            None,
        );

        assert!(
            js_fe_packed.contains("nv_zeroed_arr_p")
                && !js_fe_packed.contains("from_elem_fallback"),
            "const None packed from_elem must lower to nv_zeroed_arr_p:\n{js_fe_packed}"
        );
        assert!(
            js_fe_cap_zst.contains("nv_zeroed_arr") && !js_fe_cap_zst.contains("from_elem_fallback"),
            "const None cap-array 3-arg ZST-alloc from_elem must lower to nv_zeroed_arr:\n{js_fe_cap_zst}"
        );
        assert!(
            !js_fe_zero.contains("nv_zeroed_arr") && !js_fe_zero.contains("from_elem_fallback"),
            "const None n=0 from_elem must fold directly to empty vec:\n{js_fe_zero}"
        );
        assert!(
            js_rs_drop.contains("nv_reserve_arr")
                && js_rs_drop.contains(".fill(null")
                && js_rs_drop.contains("drop_opt_item(")
                && !js_rs_drop.contains("resize_fallback"),
            "const None resize with active drop must emit grow-fill + shrink drop loop:\n{js_rs_drop}"
        );
        assert!(
            js_rs_nodrop.contains(".fill(null")
                && !js_rs_nodrop.contains(".fill(undefined")
                && !js_rs_nodrop.contains("resize_fallback"),
            "const None resize without drop must emit grow-fill and preserve spare capacity:\n{js_rs_nodrop}"
        );

        // Negatives (MUST fail closed):
        let js_neg_param = lower_from_elem(
            "fe_param",
            opt_nodrop_ty,
            vec_opt_nodrop_ty,
            FillSpec::ParamElem,
            true,
            None,
            false,
        );
        let js_neg_some = lower_from_elem(
            "fe_some",
            opt_nodrop_ty,
            vec_opt_nodrop_ty,
            FillSpec::SomeAgg,
            true,
            None,
            false,
        );
        let js_neg_tagged = lower_from_elem(
            "fe_tagged",
            tagged_ty,
            vec_tagged_ty,
            FillSpec::ConstNone,
            true,
            None,
            false,
        );
        let js_neg_missing_drop = lower_resize(
            "rs_missing_drop",
            opt_drop_ty,
            vec_opt_drop_ty,
            mut_vec_opt_drop_ty,
            true,
            false,
            None,
        );
        assert!(
            js_neg_param.contains("from_elem_fallback"),
            "runtime Option<Struct> param MUST fail closed:\n{js_neg_param}"
        );
        assert!(
            js_neg_some.contains("from_elem_fallback"),
            "Some(struct) payload variant MUST fail closed:\n{js_neg_some}"
        );
        assert!(
            js_neg_tagged.contains("from_elem_fallback"),
            "tagged-object enum unit variant MUST fail closed:\n{js_neg_tagged}"
        );
        assert!(
            js_neg_missing_drop.contains("resize_fallback"),
            "resize with needs_drop and missing drop_glue MUST fail closed:\n{js_neg_missing_drop}"
        );

        // Execute lowered JS in Node to verify grow, shrink drop order, len-before-drop, and GC clear.
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const dropped = [];\n\
             function drop_opt_item(v) {{ dropped.push(v); }}\n\
             const __rt = {{\n\
               _cap_overflow() {{ throw new Error('capacity overflow'); }},\n\
               nv_zeroed_arr_p(n, max, val) {{ if (n > max) this._cap_overflow(); return {{ buf: new Array(n).fill(val), len: n }}; }},\n\
               nv_zeroed_arr(n, align, max, val) {{ if (n > max) this._cap_overflow(); return {{ buf: new Array(n).fill(val), len: n }}; }},\n\
               nv_reserve_arr(v, len, add, minCap, exact, max) {{\n\
                 if (len + add > max) this._cap_overflow();\n\
                 const target = Math.max(len + add, minCap);\n\
                 if (v.buf.length < target) v.buf.length = target;\n\
               }},\n\
             }};\n\
             {js_fe_packed}\n{js_fe_cap_zst}\n{js_fe_zero}\n{js_rs_drop}\n{js_rs_nodrop}\n\
             assert.deepStrictEqual(fe_none_packed(3), {{ buf: [null, null, null], len: 3 }});\n\
             assert.deepStrictEqual(fe_none_cap_zst(2), {{ buf: [null, null], len: 2 }});\n\
             assert.strictEqual(fe_none_zero().len, 0);\n\
             const v1 = {{ buf: [{{ id: 1 }}, null, {{ id: 2 }}], len: 3 }};\n\
             rs_none_drop(v1, 5);\n\
             assert.strictEqual(v1.len, 5);\n\
             assert.deepStrictEqual(v1.buf.slice(0, 5), [{{ id: 1 }}, null, {{ id: 2 }}, null, null]);\n\
             rs_none_drop(v1, 1);\n\
             assert.strictEqual(v1.len, 1);\n\
             assert.deepStrictEqual(dropped, [null, {{ id: 2 }}, null, null]);\n\
             assert.deepStrictEqual(v1.buf[2], {{ id: 2 }});\n\
             const v2 = {{ buf: [{{ id: 7 }}, {{ id: 8 }}], len: 2 }};\n\
             rs_none_nodrop(v2, 1);\n\
             assert.strictEqual(v2.len, 1);\n\
             assert.deepStrictEqual(v2.buf[1], {{ id: 8 }});\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node const-None Vec test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end AST + Node.js execution test for bare JS Array Vec lowering across all ops, value::zero/clone, unwind-safe drop, capacity overflow, and polluted Object.prototype"
    )]
    fn bare_arr_vec_full_ops_value_zero_clone_and_node_execution() {
        use crate::analysis::heap::HeapPlan;
        use crate::item::JsName;
        use crate::lower::ItemSummary;
        use mires_jir_ssa::repr::{FuncBuilder, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
            HeapAllocator, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta, TypeDescriptor, VariantDescriptor,
        };
        use std::collections::{BTreeMap, BTreeSet};

        let mut interns = Interns::new();
        let s_item = interns.intern_str("Item");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_vec = interns.intern_str("Vec");
        let s_hook = interns.intern_str("vec_hook");
        let s_id = interns.intern_str("id");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let item_ty = TypeId(4);
        let opt_item_ty = TypeId(5);
        let opt_drop_ty = TypeId(6);
        let vec_opt_ty = TypeId(7);
        let vec_drop_ty = TypeId(8);
        let vec_bool_ty = TypeId(9);
        let ref_vec_opt = TypeId(10);
        let mut_vec_opt = TypeId(11);
        let mut_vec_drop = TypeId(12);
        let ref_vec_bool = TypeId(13);
        let mut_vec_bool = TypeId(14);
        let slice_opt = TypeId(15);
        let ref_slice_opt = TypeId(16);
        let slice_bool = TypeId(17);
        let ref_slice_bool = TypeId(18);
        let opt_opt_item = TypeId(19);
        let arr3_bool = TypeId(20);
        let vec_item_ty = TypeId(21);

        let nz1 = std::num::NonZeroU64::new(1).unwrap();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let plain_js = |id: TypeId| JsFacts::plain(id);
        let indirect_js = |id: TypeId| JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(id)
        };

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                width: IntWidth::W32,
                signed: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..plain_js(usize_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: plain_js(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 300,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_id),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8),
            js: indirect_js(item_ty),
        });
        let mk_opt = |id: TypeId, inner: TypeId, hash: u64, needs_drop: bool| {
            let layout = if needs_drop {
                LayoutFacts::sized(16, nz8).with_drop(DropKind::Own)
            } else {
                LayoutFacts::sized(16, nz8)
            };
            TypeDescriptor {
                id,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Option,
                        },
                    },
                },
                layout,
                js: JsFacts {
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..plain_js(id)
                },
            }
        };
        interns.intern_type(mk_opt(opt_item_ty, item_ty, 301, false));
        interns.types.set_specialized_enum_repr(
            opt_item_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.intern_type(mk_opt(opt_drop_ty, item_ty, 302, true));
        interns.types.set_specialized_enum_repr(
            opt_drop_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.intern_type(mk_opt(opt_opt_item, opt_item_ty, 303, false));
        interns.types.set_specialized_enum_repr(
            opt_opt_item,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mk_vec = |id: TypeId, elem: TypeId, hash: u64| TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..plain_js(id)
            },
        };
        interns.intern_type(mk_vec(vec_opt_ty, opt_item_ty, 310));
        interns.intern_type(mk_vec(vec_drop_ty, opt_drop_ty, 311));
        interns.intern_type(mk_vec(vec_bool_ty, bool_ty, 312));
        interns.intern_type(mk_vec(vec_item_ty, item_ty, 313));

        let mk_ref = |id: TypeId, pt: TypeId, mutable: bool, form: PointerForm| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: pt,
                mutable,
            },
            layout: LayoutFacts::sized(if form == PointerForm::FatSlice { 8 } else { 4 }, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(form),
                ..plain_js(id)
            },
        };
        interns.intern_type(mk_ref(ref_vec_opt, vec_opt_ty, false, PointerForm::Thin));
        interns.intern_type(mk_ref(mut_vec_opt, vec_opt_ty, true, PointerForm::Thin));
        interns.intern_type(mk_ref(mut_vec_drop, vec_drop_ty, true, PointerForm::Thin));
        interns.intern_type(mk_ref(ref_vec_bool, vec_bool_ty, false, PointerForm::Thin));
        interns.intern_type(mk_ref(mut_vec_bool, vec_bool_ty, true, PointerForm::Thin));
        interns.intern_type(TypeDescriptor {
            id: slice_opt,
            name: None,
            kind: TypeKind::Slice(opt_item_ty),
            layout: LayoutFacts::unsized_layout(0, nz8),
            js: plain_js(slice_opt),
        });
        interns.intern_type(mk_ref(
            ref_slice_opt,
            slice_opt,
            false,
            PointerForm::FatSlice,
        ));
        interns.intern_type(TypeDescriptor {
            id: slice_bool,
            name: None,
            kind: TypeKind::Slice(bool_ty),
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: plain_js(slice_bool),
        });
        interns.intern_type(mk_ref(
            ref_slice_bool,
            slice_bool,
            false,
            PointerForm::FatSlice,
        ));
        interns.intern_type(TypeDescriptor {
            id: arr3_bool,
            name: None,
            kind: TypeKind::Array {
                element: bool_ty,
                length: 3,
            },
            layout: LayoutFacts::sized(3, nz1),
            js: indirect_js(arr3_bool),
        });

        let bare_set = BTreeSet::from([vec_opt_ty, vec_drop_ty, vec_bool_ty, vec_item_ty]);
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_no_boxes()
            .with_packed_arr_vec_types(bare_set.clone())
            .with_bare_arr_vec_types(bare_set);

        // 1. `value::zero` and `value::clone` for bare_arr_vec:
        let empty_js = jsast::expr_to_string(
            &value::empty_native_vec_expr_for_heap(&interns.types, &interns, vec_opt_ty, &heap)
                .expect("empty bare vec"),
        );
        assert_eq!(empty_js, "[]", "empty bare vec must lower to []");
        let clone_js = jsast::expr_to_string(&value::clone_expr_with_policy(
            &interns.types,
            &interns,
            vec_opt_ty,
            jsast::id("src"),
            crate::lower::NestedClone {
                native_vec: true,
                ..Default::default()
            },
            value::ClonePolicy::Speed,
        ));
        assert!(
            clone_js.contains("Array.isArray"),
            "clone_expr on native Vec must handle bare Arrays via Array.isArray:\n{clone_js}"
        );

        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = BTreeMap::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let hook_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 399,
            },
            instantiation: 0,
        };

        let lower_one = |name: &str,
                         sig_args: Vec<TypeId>,
                         ret_ty: TypeId,
                         unwind: bool,
                         drop_fn: Option<&str>,
                         build: &dyn Fn(&mut FuncBuilder)|
         -> String {
            let mut b = FuncBuilder::new(
                hook_item,
                Signature {
                    abi: AbiSignature {
                        parameters: sig_args.len() as u16,
                        ..AbiSignature::default()
                    },
                    arguments: sig_args,
                    result: ret_ty,
                },
            );
            build(&mut b);
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let mut drop_glue = BTreeMap::new();
            if let Some(df) = drop_fn {
                drop_glue.insert(opt_drop_ty, df.to_owned());
            }
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: unwind,
                ..crate::lower::WholeProgramPlans::default()
            };
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };
        let o = OriginId(0);
        let mk_call = |op: StandardOperation, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: hook_item,
                link_name: s_hook,
            },
            args,
            track_caller: mires_object::jir::origin::CallerLocation::None,
            semantic: mires_object::jir::semantic::CallSemantic::Standard(op),
        };

        let js_new = lower_one("b_new", vec![], vec_opt_ty, false, None, &|b| {
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(StandardOperation::NativeVecNew, vec![]),
                vec_opt_ty,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });
        let js_with_cap = lower_one(
            "b_with_cap",
            vec![usize_ty],
            vec_opt_ty,
            false,
            None,
            &|b| {
                let c = b.param(usize_ty, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecWithCapacity, vec![c]),
                    vec_opt_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_push = lower_one(
            "b_push",
            vec![mut_vec_opt, opt_item_ty],
            unit_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let x = b.param(opt_item_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecPush, vec![v, x]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_pop = lower_one(
            "b_pop",
            vec![mut_vec_opt],
            opt_opt_item,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecPop, vec![v]),
                    opt_opt_item,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_len = lower_one("b_len", vec![ref_vec_opt], usize_ty, false, None, &|b| {
            let v = b.param(ref_vec_opt, o);
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(StandardOperation::VecLen, vec![v]),
                usize_ty,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });
        let js_is_empty = lower_one(
            "b_is_empty",
            vec![ref_vec_opt],
            bool_ty,
            false,
            None,
            &|b| {
                let v = b.param(ref_vec_opt, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecIsEmpty, vec![v]),
                    bool_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_as_slice = lower_one(
            "b_as_slice",
            vec![ref_vec_opt],
            ref_slice_opt,
            false,
            None,
            &|b| {
                let v = b.param(ref_vec_opt, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecAsSlice, vec![v]),
                    ref_slice_opt,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_insert = lower_one(
            "b_insert",
            vec![mut_vec_opt, usize_ty, opt_item_ty],
            unit_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let idx = b.param(usize_ty, o);
                let x = b.param(opt_item_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecInsert, vec![v, idx, x]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_remove = lower_one(
            "b_remove",
            vec![mut_vec_opt, usize_ty],
            opt_item_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let idx = b.param(usize_ty, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecRemove, vec![v, idx]),
                    opt_item_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_swap_remove = lower_one(
            "b_swap_remove",
            vec![mut_vec_opt, usize_ty],
            opt_item_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let idx = b.param(usize_ty, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecSwapRemove, vec![v, idx]),
                    opt_item_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_split_off = lower_one(
            "b_split_off",
            vec![mut_vec_opt, usize_ty],
            vec_opt_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                let at = b.param(usize_ty, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecSplitOff, vec![v, at]),
                    vec_opt_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_clone = lower_one(
            "b_clone",
            vec![ref_vec_bool],
            vec_bool_ty,
            false,
            None,
            &|b| {
                let v = b.param(ref_vec_bool, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecClone, vec![v]),
                    vec_bool_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_extend = lower_one(
            "b_extend",
            vec![mut_vec_bool, ref_slice_bool],
            unit_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_bool, o);
                let s = b.param(ref_slice_bool, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecExtendFromSlice, vec![v, s]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_from_elem_none = lower_one(
            "b_from_elem_none",
            vec![usize_ty],
            vec_opt_ty,
            false,
            None,
            &|b| {
                let n = b.param(usize_ty, o);
                let none_v = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Variant {
                        variant: VariantIdx(0),
                        fields: Vec::new(),
                    }),
                    opt_item_ty,
                    o,
                );
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecFromElem, vec![none_v, n]),
                    vec_opt_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_from_zeroed_items = lower_one(
            "b_from_zeroed_items",
            vec![usize_ty],
            vec_item_ty,
            false,
            None,
            &|b| {
                let n = b.param(usize_ty, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecFromElemZeroed, vec![n]),
                    vec_item_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_from_arr = lower_one(
            "b_from_arr",
            vec![arr3_bool],
            vec_bool_ty,
            false,
            None,
            &|b| {
                let a = b.param(arr3_bool, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::NativeVecFromArray, vec![a]),
                    vec_bool_ty,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_clear_noop = lower_one(
            "b_clear_noop",
            vec![mut_vec_opt],
            unit_ty,
            false,
            None,
            &|b| {
                let v = b.param(mut_vec_opt, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecClear, vec![v]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_truncate_unwind = lower_one(
            "b_truncate_unwind",
            vec![mut_vec_drop, usize_ty],
            unit_ty,
            true,
            Some("drop_opt_elem"),
            &|b| {
                let v = b.param(mut_vec_drop, o);
                let n = b.param(usize_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(StandardOperation::VecTruncate, vec![v, n]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_shrink = lower_one("b_shrink", vec![mut_vec_opt], unit_ty, false, None, &|b| {
            let v = b.param(mut_vec_opt, o);
            b.effect(
                FuncBuilder::ENTRY,
                mk_call(StandardOperation::VecShrinkToFit, vec![v]),
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        });

        // AST assertions: ZERO `.buf` / `.len` wrapper indirection on bare-array ops!
        for (label, js) in [
            ("b_new", &js_new),
            ("b_with_cap", &js_with_cap),
            ("b_push", &js_push),
            ("b_pop", &js_pop),
            ("b_len", &js_len),
            ("b_is_empty", &js_is_empty),
            ("b_as_slice", &js_as_slice),
            ("b_insert", &js_insert),
            ("b_remove", &js_remove),
            ("b_swap_remove", &js_swap_remove),
            ("b_split_off", &js_split_off),
            ("b_clone", &js_clone),
            ("b_extend", &js_extend),
            ("b_from_elem_none", &js_from_elem_none),
            ("b_from_zeroed_items", &js_from_zeroed_items),
            ("b_from_arr", &js_from_arr),
            ("b_clear_noop", &js_clear_noop),
            ("b_truncate_unwind", &js_truncate_unwind),
            ("b_shrink", &js_shrink),
        ] {
            assert!(
                !js.contains(".buf")
                    && !js.contains(".len,")
                    && !js.contains(".len ")
                    && !js.contains(".len;"),
                "{label} bare_arr_vec must NEVER emit .buf or .len wrapper property:\n{js}"
            );
        }
        assert!(
            js_push.contains(".push("),
            "bare push must emit direct v.push(x):\n{js_push}"
        );
        assert!(
            js_len.contains(".length"),
            "bare len must emit direct v.length:\n{js_len}"
        );
        assert!(
            js_clone.contains(".slice()"),
            "bare copy-prim clone must emit direct v.slice():\n{js_clone}"
        );
        assert!(
            js_from_elem_none.contains(".push(null)") && !js_from_elem_none.contains("new Array("),
            "bare VecFromElem(const None) must emit packed push loop, never HOLEY new Array(n):\n{js_from_elem_none}"
        );
        assert!(
            js_truncate_unwind.contains(".slice(") && js_truncate_unwind.contains(".length ="),
            "bare unwind truncate must snapshot tail with .slice() BEFORE shrinking .length:\n{js_truncate_unwind}"
        );

        // Execute ALL lowered bare-array functions in real Node.js WITH polluted Object.prototype!
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             Object.prototype.len = 999;\n\
             Object.prototype.buf = ['POLLUTED'];\n\
             let unwindDepth = 0;\n\
             const __rt = {{\n\
               _cap_overflow() {{ this.js_abort('capacity overflow'); }},\n\
               js_abort(msg) {{ const e = new Error('ABORT: ' + msg); e.__abort = true; throw e; }},\n\
               js_panic_error(msg) {{ return new Error('PANIC: ' + msg); }},\n\
               is_abort(e) {{ return !!(e && e.__abort); }},\n\
               unwind_enter() {{ unwindDepth += 1; }},\n\
               unwind_exit() {{ unwindDepth -= 1; }},\n\
             }};\n\
             const dropped = [];\n\
             let observedLenDuringDrop = null;\n\
             let activeVec = null;\n\
             function drop_opt_elem(slot) {{\n\
               const val = slot.$b[slot.$o];\n\
               if (observedLenDuringDrop === null && activeVec !== null) observedLenDuringDrop = activeVec.length;\n\
               dropped.push(val ? val.id : null);\n\
               if (val && val.panic) throw new Error('DROP_PANIC_' + val.id);\n\
             }}\n\
             {js_new}\n{js_with_cap}\n{js_push}\n{js_pop}\n{js_len}\n{js_is_empty}\n\
             {js_as_slice}\n{js_insert}\n{js_remove}\n{js_swap_remove}\n{js_split_off}\n\
             {js_clone}\n{js_extend}\n{js_from_elem_none}\n{js_from_zeroed_items}\n\
             {js_from_arr}\n{js_clear_noop}\n{js_truncate_unwind}\n{js_shrink}\n\
             const v = b_with_cap(8);\n\
             assert.strictEqual(Array.isArray(v), true);\n\
             assert.strictEqual(b_len(v), 0);\n\
             assert.strictEqual(b_is_empty(v), true);\n\
             assert.throws(() => b_with_cap(0xffffffff), /ABORT: capacity overflow/);\n\
             b_push(v, {{ id: 1 }});\n\
             b_push(v, {{ id: 2 }});\n\
             b_insert(v, 1, {{ id: 99 }});\n\
             assert.strictEqual(b_len(v), 3);\n\
             assert.strictEqual(b_is_empty(v), false);\n\
             const sl = b_as_slice(v);\n\
             assert.strictEqual(sl.$b, v);\n\
             assert.strictEqual(sl.$o, 0);\n\
             assert.strictEqual(sl.$l, 3);\n\
             assert.deepStrictEqual(b_remove(v, 1), {{ id: 99 }});\n\
             b_push(v, {{ id: 3 }});\n\
             assert.deepStrictEqual(b_swap_remove(v, 0), {{ id: 1 }});\n\
             assert.deepStrictEqual(v, [{{ id: 3 }}, {{ id: 2 }}]);\n\
             const tail = b_split_off(v, 1);\n\
             assert.strictEqual(Array.isArray(tail), true);\n\
             assert.deepStrictEqual(v, [{{ id: 3 }}]);\n\
             assert.deepStrictEqual(tail, [{{ id: 2 }}]);\n\
             assert.deepStrictEqual(b_pop(v), {{ id: 3 }});\n\
             assert.strictEqual(b_pop(v), null);\n\
             b_push(v, {{ id: 7 }});\n\
             b_shrink(v);\n\
             b_clear_noop(v);\n\
             assert.strictEqual(v.length, 0);\n\
             // Clone + extend + from_arr on Vec<bool>\n\
             const vb = b_from_arr([true, false, true]);\n\
             assert.strictEqual(Array.isArray(vb), true);\n\
             const vc = b_clone(vb);\n\
             assert.notStrictEqual(vc, vb);\n\
             assert.deepStrictEqual(vc, [true, false, true]);\n\
             b_extend(vc, {{ $b: [false, true], $o: 0, $l: 2 }});\n\
             assert.deepStrictEqual(vc, [true, false, true, false, true]);\n\
             // VecFromElem(const None) + overflow\n\
             assert.deepStrictEqual(b_from_elem_none(0), []);\n\
             assert.deepStrictEqual(b_from_elem_none(4), [null, null, null, null]);\n\
             assert.throws(() => b_from_elem_none(0xffffffff), /ABORT: capacity overflow/);\n\
             // NativeVecFromElemZeroed on indirect struct: MUST allocate distinct non-aliased objects!\n\
             const zi = b_from_zeroed_items(3);\n\
             assert.strictEqual(zi.length, 3);\n\
             assert.notStrictEqual(zi[0], zi[1]);\n\
             assert.notStrictEqual(zi[1], zi[2]);\n\
             zi[0].id = 42;\n\
             assert.strictEqual(zi[1].id, 0);\n\
             // Unwind-safe bare VecTruncate: shrinks v.length BEFORE drop, drops remaining elems after first panic!\n\
             const vd = [{{ id: 10 }}, {{ id: 20, panic: true }}, {{ id: 30 }}];\n\
             activeVec = vd;\n\
             assert.throws(() => b_truncate_unwind(vd, 1), /DROP_PANIC_20/);\n\
             assert.strictEqual(observedLenDuringDrop, 1);\n\
             assert.strictEqual(vd.length, 1);\n\
             assert.deepStrictEqual(dropped, [20, 30]);\n\
             assert.strictEqual(unwindDepth, 0);\n\
             // Double panic during truncate drop must abort!\n\
             const vd2 = [{{ id: 1 }}, {{ id: 2, panic: true }}, {{ id: 3, panic: true }}];\n\
             assert.throws(() => b_truncate_unwind(vd2, 1), /ABORT: panic in a destructor during cleanup/);\n\
             // value::clone guard works identically for both bare Array and {{ buf, len }}!\n\
             const cloneVec = (src) => ({clone_js});\n\
             assert.strictEqual(cloneVec(vc), vc);\n\
             const wrapped = {{ buf: [1], len: 1 }};\n\
             const wrappedCopy = cloneVec(wrapped);\n\
             assert.notStrictEqual(wrappedCopy, wrapped);\n\
             assert.deepStrictEqual(wrappedCopy, wrapped);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node bare_arr_vec test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end bare_arr_vec lowering and Node.js execution matrix across all Rc lowering modes and ThinLTO fallbacks"
    )]
    fn bare_arr_vec_rc_and_opt_rc_all_modes_and_resize_execute_in_node() {
        use crate::lower::js::host::ItemEntry;
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
            StandardOperation as SO,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
            TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        let mut interns = Interns::new();
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_node = interns.intern_str("Node");
        let s_rc = interns.intern_str("Rc");
        let s_arc = interns.intern_str("Arc");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_arc_inner = interns.intern_str("ArcInner");
        let s_atomic = interns.intern_str("AtomicUsize");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_v = interns.intern_str("v");
        let s_ptr = interns.intern_str("ptr");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_0 = interns.intern_str("0");
        let s_fb_clear = interns.intern_str("rust_vec_clear");
        let s_fb_trunc = interns.intern_str("rust_vec_truncate");
        let s_fb_resize = interns.intern_str("rust_vec_resize");
        let s_fb_insert = interns.intern_str("rust_vec_insert");
        let s_hook = interns.intern_str("hook");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let node_ty = TypeId(3);
        let atomic_ty = TypeId(4);
        let rc_inner_ty = TypeId(5);
        let arc_inner_ty = TypeId(6);
        let ptr_rc_inner = TypeId(7);
        let ptr_arc_inner = TypeId(8);
        let rc_ty = TypeId(9);
        let opt_rc_ty = TypeId(10);
        let arc_ty = TypeId(11);
        let vec_rc = TypeId(12);
        let vec_opt_rc = TypeId(13);
        let vec_arc = TypeId(14);
        let ref_vec_rc = TypeId(15);
        let mut_vec_rc = TypeId(16);
        let ref_vec_opt_rc = TypeId(17);
        let mut_vec_opt_rc = TypeId(18);
        let ref_vec_arc = TypeId(19);
        let mut_vec_arc = TypeId(20);
        let slice_rc = TypeId(21);
        let ref_slice_rc = TypeId(22);
        let slice_opt_rc = TypeId(23);
        let ref_slice_opt_rc = TypeId(24);
        let slice_arc = TypeId(25);
        let ref_slice_arc = TypeId(26);
        let ref_rc_ty = TypeId(27);
        let mut_rc_ty = TypeId(28);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(usize_ty),
        });

        let mk_struct = |id: TypeId,
                         name: mires_object::jir::StrId,
                         hash: u64,
                         abi: NominalAbi,
                         size: u64,
                         fields: Vec<FieldDescriptor>| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(size, nz4),
                js,
            }
        };
        let mut node_desc = mk_struct(
            node_ty,
            s_node,
            10,
            NominalAbi::Rust,
            16,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_val),
                ty: usize_ty,
                offset: 0,
            }],
        );
        node_desc.layout = node_desc.layout.with_drop(DropKind::Own);
        interns.intern_type(node_desc);
        interns.intern_type(mk_struct(
            atomic_ty,
            s_atomic,
            11,
            NominalAbi::C,
            4,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_v),
                ty: usize_ty,
                offset: 0,
            }],
        ));
        interns.intern_type(mk_struct(
            rc_inner_ty,
            s_rc_inner,
            12,
            NominalAbi::C,
            24,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_strong),
                    ty: usize_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_weak),
                    ty: usize_ty,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: node_ty,
                    offset: 8,
                },
            ],
        ));
        interns.intern_type(mk_struct(
            arc_inner_ty,
            s_arc_inner,
            13,
            NominalAbi::C,
            24,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_strong),
                    ty: atomic_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_weak),
                    ty: atomic_ty,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: node_ty,
                    offset: 8,
                },
            ],
        ));

        let mk_ptr = |id: TypeId, pointee: TypeId, raw: bool, mutable: bool, form: PointerForm| {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            TypeDescriptor {
                id,
                name: None,
                kind: if raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: LayoutFacts::sized(if form == PointerForm::FatSlice { 8 } else { 4 }, nz4),
                js,
            }
        };
        interns.intern_type(mk_ptr(
            ptr_rc_inner,
            rc_inner_ty,
            true,
            false,
            PointerForm::Slot,
        ));
        interns.intern_type(mk_ptr(
            ptr_arc_inner,
            arc_inner_ty,
            true,
            false,
            PointerForm::Slot,
        ));
        interns.intern_type(mk_ptr(ref_rc_ty, rc_ty, false, false, PointerForm::Slot));
        interns.intern_type(mk_ptr(mut_rc_ty, rc_ty, false, true, PointerForm::Slot));

        let mk_rc = |id: TypeId,
                     name: mires_object::jir::StrId,
                     hash: u64,
                     ptr_ty: TypeId,
                     candidate: StructCandidate| {
            let mut js = JsFacts::plain(id);
            js.peeled = ptr_ty;
            js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: ptr_ty,
            });
            TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![node_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate,
                            ..Default::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js,
            }
        };
        interns.intern_type(mk_rc(
            rc_ty,
            s_rc,
            20,
            ptr_rc_inner,
            StructCandidate::Rc(HeapAllocator::Global),
        ));
        interns.intern_type(mk_rc(
            arc_ty,
            s_arc,
            21,
            ptr_arc_inner,
            StructCandidate::Arc(HeapAllocator::Global),
        ));

        let mut opt_js = JsFacts::plain(opt_rc_ty);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: opt_rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 22,
                },
                args: vec![rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: rc_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mk_vec = |id: TypeId, elem: TypeId, hash: u64| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            TypeDescriptor {
                id,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: usize_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..Default::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
                js,
            }
        };
        interns.intern_type(mk_vec(vec_rc, rc_ty, 30));
        interns.intern_type(mk_vec(vec_opt_rc, opt_rc_ty, 31));
        interns.intern_type(mk_vec(vec_arc, arc_ty, 32));

        for (id, pt, mutable) in [
            (ref_vec_rc, vec_rc, false),
            (mut_vec_rc, vec_rc, true),
            (ref_vec_opt_rc, vec_opt_rc, false),
            (mut_vec_opt_rc, vec_opt_rc, true),
            (ref_vec_arc, vec_arc, false),
            (mut_vec_arc, vec_arc, true),
        ] {
            interns.intern_type(mk_ptr(id, pt, false, mutable, PointerForm::Thin));
        }
        for (sl_id, ref_sl_id, el) in [
            (slice_rc, ref_slice_rc, rc_ty),
            (slice_opt_rc, ref_slice_opt_rc, opt_rc_ty),
            (slice_arc, ref_slice_arc, arc_ty),
        ] {
            interns.intern_type(TypeDescriptor {
                id: sl_id,
                name: None,
                kind: TypeKind::Slice(el),
                layout: LayoutFacts::unsized_layout(0, nz8),
                js: JsFacts::plain(sl_id),
            });
            interns.intern_type(mk_ptr(
                ref_sl_id,
                sl_id,
                false,
                false,
                PointerForm::FatSlice,
            ));
        }

        let bare_set = BTreeSet::from([vec_rc, vec_opt_rc, vec_arc]);
        let heap = crate::analysis::heap::HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(bare_set.clone())
            .with_bare_arr_vec_types(bare_set);
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let o = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };

        #[derive(Clone, Copy)]
        enum RcMode {
            CountedBoxed,
            CountedIntrusiveNoRcDropOp,
            RcFree,
            UncommittedWithRcDropGlue,
            UncommittedThinLtoNoDropGlue,
        }

        let lower_mode = |name: &str,
                          mode: RcMode,
                          sig_args: Vec<TypeId>,
                          ret_ty: TypeId,
                          unwind: bool,
                          build: &dyn Fn(&mut FuncBuilder)|
         -> String {
            let mut b = FuncBuilder::new(
                mk_item(100),
                Signature {
                    abi: AbiSignature {
                        parameters: sig_args.len() as u16,
                        ..AbiSignature::default()
                    },
                    arguments: sig_args,
                    result: ret_ty,
                },
            );
            build(&mut b);
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();

            let mut items = BTreeMap::new();
            let mut rc_ops = BTreeMap::new();
            let mut drop_glue = BTreeMap::new();
            match mode {
                RcMode::CountedBoxed => {
                    let clone_name = JsName::from("rc_clone_op");
                    let drop_name = JsName::from("rc_drop_op");
                    items.insert(
                        mk_item(201),
                        ItemEntry {
                            name: clone_name.as_str().to_owned(),
                            params: None,
                            result: Some(rc_ty),
                            arguments: vec![ref_rc_ty],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: true,
                            is_zst_closure_receiver: false,
                            standard: Some(SO::RcClone),
                        },
                    );
                    items.insert(
                        mk_item(202),
                        ItemEntry {
                            name: drop_name.as_str().to_owned(),
                            params: None,
                            result: Some(unit_ty),
                            arguments: vec![mut_rc_ty],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: true,
                            is_zst_closure_receiver: false,
                            standard: Some(SO::RcDrop),
                        },
                    );
                    rc_ops.insert(
                        clone_name,
                        RcCellInlineOp {
                            op: SO::RcClone,
                            payload_indirect: true,
                            payload_zst: false,
                            rc_payload: Some(RcPayloadKind::Counted {
                                indirect: true,
                                zst: false,
                                intrusive: false,
                                detail: RcCountedDetail::Basic,
                            }),
                            rc_direct: true,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                    rc_ops.insert(
                        drop_name,
                        RcCellInlineOp {
                            op: SO::RcDrop,
                            payload_indirect: true,
                            payload_zst: false,
                            rc_payload: Some(RcPayloadKind::Counted {
                                indirect: true,
                                zst: false,
                                intrusive: false,
                                detail: RcCountedDetail::Drop {
                                    elem_drop_glue: Some(JsName::from("drop_node_payload")),
                                },
                            }),
                            rc_direct: true,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                }
                RcMode::CountedIntrusiveNoRcDropOp => {
                    // Only `RcClone` in `rc_cell_ops` (no `RcDrop` entry, e.g. `ManuallyDrop`) —
                    // exercises `direct_committed_rc_drop_kind`'s `counted_meta` synthesis using
                    // `drop_glue[node_ty]`!
                    let clone_name = JsName::from("rc_clone_intrusive");
                    items.insert(
                        mk_item(203),
                        ItemEntry {
                            name: clone_name.as_str().to_owned(),
                            params: None,
                            result: Some(rc_ty),
                            arguments: vec![ref_rc_ty],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: true,
                            is_zst_closure_receiver: false,
                            standard: Some(SO::RcClone),
                        },
                    );
                    rc_ops.insert(
                        clone_name,
                        RcCellInlineOp {
                            op: SO::RcClone,
                            payload_indirect: true,
                            payload_zst: false,
                            rc_payload: Some(RcPayloadKind::Counted {
                                indirect: true,
                                zst: false,
                                intrusive: true,
                                detail: RcCountedDetail::Basic,
                            }),
                            rc_direct: true,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                    drop_glue.insert(node_ty, "drop_node_payload".to_owned());
                }
                RcMode::RcFree => {
                    let clone_name = JsName::from("rc_clone_free");
                    items.insert(
                        mk_item(204),
                        ItemEntry {
                            name: clone_name.as_str().to_owned(),
                            params: None,
                            result: Some(rc_ty),
                            arguments: vec![ref_rc_ty],
                            caller_location: false,
                            caller_location_def: None,
                            is_core: true,
                            is_zst_closure_receiver: false,
                            standard: Some(SO::RcClone),
                        },
                    );
                    rc_ops.insert(
                        clone_name,
                        RcCellInlineOp {
                            op: SO::RcClone,
                            payload_indirect: true,
                            payload_zst: false,
                            rc_payload: Some(RcPayloadKind::Sized {
                                indirect: true,
                                zst: false,
                            }),
                            rc_direct: true,
                            guard_direct: false,
                            lock_ok_repr: None,
                        },
                    );
                }
                RcMode::UncommittedWithRcDropGlue => {
                    // Populate ONLY `drop_glue[rc_ty]` (NOT `drop_glue[opt_rc_ty]`) to verify
                    // `VecElemDropAction::CallNullable` for `Vec<Option<Rc<Node>>>`!
                    drop_glue.insert(rc_ty, "drop_rc_slot".to_owned());
                }
                RcMode::UncommittedThinLtoNoDropGlue => {
                    // Empty `drop_glue` + `rc_cell_ops = None` (ThinLTO scoped-index partition):
                    // exercises bare snapshot fallbacks (`clear`, `truncate`, `resize`, `insert`).
                }
            }

            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: unwind,
                repr: crate::lower::CommittedReprBundle {
                    rc_cell_ops: (!rc_ops.is_empty()).then_some(&rc_ops),
                    ..crate::lower::CommittedReprBundle::default()
                },
                ..crate::lower::WholeProgramPlans::default()
            };
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let mk_call = |h: u64, sym, op: SO, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: mk_item(h),
                link_name: sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        };

        // Mode A1: Committed `rc_counted` (boxed) on bare `Vec<Rc>` & `Vec<Option<Rc>>`.
        let js_cnt_clone = lower_mode(
            "cnt_clone",
            RcMode::CountedBoxed,
            vec![ref_vec_rc],
            vec_rc,
            false,
            &|b| {
                let v = b.param(ref_vec_rc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(301, s_hook, SO::VecClone, vec![v]),
                    vec_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_cnt_extend = lower_mode(
            "cnt_extend",
            RcMode::CountedBoxed,
            vec![mut_vec_opt_rc, ref_slice_opt_rc],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_opt_rc, o);
                let s = b.param(ref_slice_opt_rc, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(302, s_hook, SO::VecExtendFromSlice, vec![v, s]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_cnt_tovec = lower_mode(
            "cnt_tovec",
            RcMode::CountedBoxed,
            vec![ref_slice_opt_rc],
            vec_opt_rc,
            false,
            &|b| {
                let s = b.param(ref_slice_opt_rc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(303, s_hook, SO::SliceToVec, vec![s]),
                    vec_opt_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_cnt_resize_none = lower_mode(
            "cnt_resize_none",
            RcMode::CountedBoxed,
            vec![mut_vec_opt_rc, usize_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_opt_rc, o);
                let n = b.param(usize_ty, o);
                let none_v = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Variant {
                        variant: VariantIdx(0),
                        fields: Vec::new(),
                    }),
                    opt_rc_ty,
                    o,
                );
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(304, s_fb_resize, SO::VecResize, vec![v, n, none_v]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_cnt_resize_rc = lower_mode(
            "cnt_resize_rc",
            RcMode::CountedBoxed,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let n = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(305, s_fb_resize, SO::VecResize, vec![v, n, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_cnt_insert_unwind = lower_mode(
            "cnt_insert_unwind",
            RcMode::CountedBoxed,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let idx = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(306, s_fb_insert, SO::VecInsert, vec![v, idx, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // Mode A2: Committed intrusive `rc_counted` with `RcDrop` absent from `rc_cell_ops`.
        let js_intr_clear = lower_mode(
            "intr_clear",
            RcMode::CountedIntrusiveNoRcDropOp,
            vec![mut_vec_opt_rc],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_opt_rc, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(307, s_fb_clear, SO::VecClear, vec![v]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // Mode B: Committed `rcfree`.
        let js_free_clone = lower_mode(
            "free_clone",
            RcMode::RcFree,
            vec![ref_vec_rc],
            vec_rc,
            false,
            &|b| {
                let v = b.param(ref_vec_rc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(308, s_hook, SO::VecClone, vec![v]),
                    vec_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_free_resize = lower_mode(
            "free_resize",
            RcMode::RcFree,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let n = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(309, s_fb_resize, SO::VecResize, vec![v, n, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // Mode C1: Uncommitted direct `Rc` (`RcInner.strong`) & `Arc` (`ArcInner.strong.v`) +
        // `CallNullable` `Vec<Option<Rc>>` truncate using only `drop_glue[rc_ty]`.
        let js_uncomm_rc_clone = lower_mode(
            "uncomm_rc_clone",
            RcMode::UncommittedWithRcDropGlue,
            vec![ref_vec_opt_rc],
            vec_opt_rc,
            false,
            &|b| {
                let v = b.param(ref_vec_opt_rc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(310, s_hook, SO::VecClone, vec![v]),
                    vec_opt_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_uncomm_rc_resize = lower_mode(
            "uncomm_rc_resize",
            RcMode::UncommittedWithRcDropGlue,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let n = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(311, s_fb_resize, SO::VecResize, vec![v, n, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_uncomm_arc_clone = lower_mode(
            "uncomm_arc_clone",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![ref_vec_arc],
            vec_arc,
            false,
            &|b| {
                let v = b.param(ref_vec_arc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(312, s_hook, SO::VecClone, vec![v]),
                    vec_arc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_uncomm_arc_resize = lower_mode(
            "uncomm_arc_resize",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![mut_vec_arc, usize_ty, arc_ty],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_arc, o);
                let n = b.param(usize_ty, o);
                let val = b.param(arc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(313, s_fb_resize, SO::VecResize, vec![v, n, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_uncomm_opt_trunc = lower_mode(
            "uncomm_opt_trunc",
            RcMode::UncommittedWithRcDropGlue,
            vec![mut_vec_opt_rc, usize_ty],
            unit_ty,
            false,
            &|b| {
                let v = b.param(mut_vec_opt_rc, o);
                let n = b.param(usize_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(314, s_fb_trunc, SO::VecTruncate, vec![v, n]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // Mode C2: ThinLTO `VecElemDrop::Unavailable` snapshot fallbacks on bare arrays.
        let js_thin_clear = lower_mode(
            "thin_clear",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![mut_vec_rc],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(315, s_fb_clear, SO::VecClear, vec![v]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_thin_trunc = lower_mode(
            "thin_trunc",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![mut_vec_rc, usize_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let n = b.param(usize_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(316, s_fb_trunc, SO::VecTruncate, vec![v, n]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_thin_resize = lower_mode(
            "thin_resize",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let n = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(317, s_fb_resize, SO::VecResize, vec![v, n, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );
        let js_thin_insert = lower_mode(
            "thin_insert",
            RcMode::UncommittedThinLtoNoDropGlue,
            vec![mut_vec_rc, usize_ty, rc_ty],
            unit_ty,
            true,
            &|b| {
                let v = b.param(mut_vec_rc, o);
                let idx = b.param(usize_ty, o);
                let val = b.param(rc_ty, o);
                b.effect(
                    FuncBuilder::ENTRY,
                    mk_call(318, s_fb_insert, SO::VecInsert, vec![v, idx, val]),
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            },
        );

        // Invariant: ZERO `.buf` / `.len` wrapper accesses across ALL emitted bare-array functions.
        for (label, js) in [
            ("cnt_clone", &js_cnt_clone),
            ("cnt_extend", &js_cnt_extend),
            ("cnt_tovec", &js_cnt_tovec),
            ("cnt_resize_none", &js_cnt_resize_none),
            ("cnt_resize_rc", &js_cnt_resize_rc),
            ("cnt_insert_unwind", &js_cnt_insert_unwind),
            ("intr_clear", &js_intr_clear),
            ("free_clone", &js_free_clone),
            ("free_resize", &js_free_resize),
            ("uncomm_rc_clone", &js_uncomm_rc_clone),
            ("uncomm_rc_resize", &js_uncomm_rc_resize),
            ("uncomm_arc_clone", &js_uncomm_arc_clone),
            ("uncomm_arc_resize", &js_uncomm_arc_resize),
            ("uncomm_opt_trunc", &js_uncomm_opt_trunc),
            ("thin_clear", &js_thin_clear),
            ("thin_trunc", &js_thin_trunc),
            ("thin_resize", &js_thin_resize),
            ("thin_insert", &js_thin_insert),
        ] {
            let js_no_length = js.replace(".length", "");
            assert!(
                !js.contains(".buf") && !js_no_length.contains(".len") && !js.contains("buf:"),
                "bare_arr_vec {label} must NEVER access `.buf`/`.len` wrapper:\n{js}"
            );
        }
        assert!(
            js_free_clone.contains(".slice()") && !js_free_clone.contains("while"),
            "rcfree bare Vec::clone must lower to pure .slice():\n{js_free_clone}"
        );
        assert!(
            js_free_resize.contains(".push(") && !js_free_resize.contains("$rc"),
            "rcfree bare Vec::resize must not touch $rc:\n{js_free_resize}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             Object.prototype.len = 999;\n\
             Object.prototype.buf = ['POLLUTED'];\n\
             let unwindDepth = 0;\n\
             const dropped = [];\n\
             const fallbackLog = [];\n\
             const __rt = {{\n\
               js_abort: (m) => {{ const e = new Error('ABORT: ' + m); e._mires_abort = true; throw e; }},\n\
               _cap_overflow() {{ this.js_panic_error('capacity overflow'); }},\n\
               js_panic_error: (m) => {{ throw new Error('PANIC: ' + m); }},\n\
               is_abort: (e) => !!(e && e._mires_abort),\n\
               unwind_enter: () => {{ unwindDepth++; }},\n\
               unwind_exit: () => {{ unwindDepth--; }},\n\
               _nv_ea: () => [],\n\
             }};\n\
             function drop_node_payload(p) {{\n\
               dropped.push(p.id);\n\
               if (p.panic) throw new Error('DROP_PANIC_' + p.id);\n\
             }}\n\
             function drop_rc_slot(slot) {{\n\
               const rc = slot.$b[slot.$o];\n\
               const inner = rc.$b[rc.$o];\n\
               inner.strong -= 1;\n\
               dropped.push('rc:' + inner.value.id + ':s=' + inner.strong);\n\
             }}\n\
             function rust_vec_clear(d) {{ fallbackLog.push(['clear', d.length]); }}\n\
             function rust_vec_truncate(d, n) {{ fallbackLog.push(['truncate', d.length, n]); }}\n\
             function rust_vec_resize(d, n, val) {{ fallbackLog.push(['resize', d.length, n, val.$b[val.$o].value.id]); }}\n\
             function rust_vec_insert(v, idx, val) {{\n\
               fallbackLog.push(['insert_oob', v.length, idx, val.$b[val.$o].value.id]);\n\
               throw new Error('RUST_OOB_INSERT');\n\
             }}\n\
             {js_cnt_clone}\n\
             {js_cnt_extend}\n\
             {js_cnt_tovec}\n\
             {js_cnt_resize_none}\n\
             {js_cnt_resize_rc}\n\
             {js_cnt_insert_unwind}\n\
             {js_intr_clear}\n\
             {js_free_clone}\n\
             {js_free_resize}\n\
             {js_uncomm_rc_clone}\n\
             {js_uncomm_rc_resize}\n\
             {js_uncomm_arc_clone}\n\
             {js_uncomm_arc_resize}\n\
             {js_uncomm_opt_trunc}\n\
             {js_thin_clear}\n\
             {js_thin_trunc}\n\
             {js_thin_resize}\n\
             {js_thin_insert}\n\
             // 1. Committed rc_counted (boxed): clone, extend, to_vec, resize(None), resize(rc), insert unwind.\n\
             const a = {{ $rc: 1, v: {{ id: 1 }} }};\n\
             const b = {{ $rc: 1, v: {{ id: 2 }} }};\n\
             const v1 = [a, b];\n\
             const c1 = cnt_clone(v1);\n\
             assert.strictEqual(Array.isArray(c1), true);\n\
             assert.notStrictEqual(c1, v1);\n\
             assert.strictEqual(a.$rc, 2);\n\
             assert.strictEqual(b.$rc, 2);\n\
             const vopt = [a, null];\n\
             cnt_extend(vopt, {{ $b: [null, b], $o: 0, $l: 2 }});\n\
             assert.deepStrictEqual(vopt, [a, null, null, b]);\n\
             assert.strictEqual(b.$rc, 3);\n\
             const tv = cnt_tovec({{ $b: [a, null, b], $o: 0, $l: 3 }});\n\
             assert.strictEqual(Array.isArray(tv), true);\n\
             assert.strictEqual(a.$rc, 3);\n\
             assert.strictEqual(b.$rc, 4);\n\
             // resize(None) grow + shrink (drops non-null tail entries)\n\
             cnt_resize_none(vopt, 6);\n\
             assert.strictEqual(vopt.length, 6);\n\
             assert.strictEqual(vopt[4], null);\n\
             assert.strictEqual(vopt[5], null);\n\
             const sdrop = {{ $rc: 1, v: {{ id: 77 }} }};\n\
             vopt[5] = sdrop;\n\
             cnt_resize_none(vopt, 2);\n\
             assert.strictEqual(vopt.length, 2);\n\
             assert.strictEqual(b.$rc, 3);\n\
             assert.strictEqual(sdrop.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [77]);\n\
             dropped.length = 0;\n\
             // resize(rc): grow by 1 (+0 bump), grow by 3 (+2 bump), eq-len (drops val), shrink (drops tail + val), double panic abort!\n\
             const r_fill = {{ $rc: 1, v: {{ id: 10 }} }};\n\
             const vr = [];\n\
             cnt_resize_rc(vr, 1, r_fill);\n\
             assert.strictEqual(vr.length, 1);\n\
             assert.strictEqual(r_fill.$rc, 1);\n\
             const r_fill2 = {{ $rc: 1, v: {{ id: 11 }} }};\n\
             cnt_resize_rc(vr, 4, r_fill2);\n\
             assert.strictEqual(vr.length, 4);\n\
             assert.strictEqual(r_fill2.$rc, 3);\n\
             const r_eq = {{ $rc: 1, v: {{ id: 12 }} }};\n\
             cnt_resize_rc(vr, 4, r_eq);\n\
             assert.strictEqual(r_eq.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [12]);\n\
             dropped.length = 0;\n\
             const r_sh = {{ $rc: 1, v: {{ id: 13 }} }};\n\
             cnt_resize_rc(vr, 1, r_sh);\n\
             assert.strictEqual(vr.length, 1);\n\
             assert.strictEqual(r_fill2.$rc, 0);\n\
             assert.strictEqual(r_sh.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [11, 13]);\n\
             dropped.length = 0;\n\
             const full = {{ $rc: 1, v: {{ id: 14 }} }};\n\
             assert.throws(() => cnt_resize_rc(vr, 0xffffffff, full), /PANIC: capacity overflow/);\n\
             assert.strictEqual(full.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [14]);\n\
             assert.deepStrictEqual(vr, [r_fill]);\n\
             assert.strictEqual(unwindDepth, 0);\n\
             dropped.length = 0;\n\
             // Unwind double-panic abort when shrinking tail panics AND val drop also panics!\n\
             const p1 = {{ $rc: 1, v: {{ id: 91, panic: true }} }};\n\
             const p2 = {{ $rc: 1, v: {{ id: 92, panic: true }} }};\n\
             const vp = [p1];\n\
             assert.throws(() => cnt_resize_rc(vp, 0, p2), /ABORT: panic in a destructor during cleanup/);\n\
             assert.strictEqual(vp.length, 0);\n\
             unwindDepth = 0;\n\
             dropped.length = 0;\n\
             // Unwind OOB insert drops val!\n\
             const oob_val = {{ $rc: 1, v: {{ id: 55 }} }};\n\
             assert.throws(() => cnt_insert_unwind(vr, 99, oob_val), /PANIC: insertion index/);\n\
             assert.strictEqual(oob_val.$rc, 0);\n\
             assert.deepStrictEqual(dropped, [55]);\n\
             assert.strictEqual(unwindDepth, 0);\n\
             dropped.length = 0;\n\
             // 2. Intrusive rc_counted without RcDrop op: clear decrements $rc and calls drop_node_payload(e) directly!\n\
             const intr1 = {{ $rc: 1, id: 88 }};\n\
             const intr2 = {{ $rc: 2, id: 89 }};\n\
             const vintr = [intr1, null, intr2];\n\
             intr_clear(vintr);\n\
             assert.strictEqual(vintr.length, 0);\n\
             assert.strictEqual(intr1.$rc, 0);\n\
             assert.strictEqual(intr2.$rc, 1);\n\
             assert.deepStrictEqual(dropped, [88]);\n\
             dropped.length = 0;\n\
             // 3. Committed rcfree: clone + resize without touching $rc.\n\
             const f1 = {{ id: 1 }};\n\
             const vf = free_clone([f1]);\n\
             free_resize(vf, 3, f1);\n\
             assert.deepStrictEqual(vf, [f1, f1, f1]);\n\
             free_resize(vf, 1, f1);\n\
             assert.deepStrictEqual(vf, [f1]);\n\
             // 4. Uncommitted RcInner.strong & ArcInner.strong.v + overflow aborts + CallNullable truncate.\n\
             const mkRc = (id, strong) => ({{ $b: [{{ strong, weak: 1, value: {{ id }} }}], $o: 0 }});\n\
             const mkArc = (id, strong) => ({{ $b: [{{ strong: {{ v: strong }}, weak: {{ v: 1 }}, value: {{ id }} }}], $o: 0 }});\n\
             const ur1 = mkRc(1, 1);\n\
             const ur2 = mkRc(2, 5);\n\
             const ucl = uncomm_rc_clone([ur1, null, ur2]);\n\
             assert.strictEqual(Array.isArray(ucl), true);\n\
             assert.strictEqual(ur1.$b[0].strong, 2);\n\
             assert.strictEqual(ur2.$b[0].strong, 6);\n\
             const ur_ov = mkRc(3, 4294967295);\n\
             assert.throws(() => uncomm_rc_clone([ur_ov]), /ABORT: rc strong count overflow/);\n\
             const ur_r = mkRc(4, 1);\n\
             const vur = [];\n\
             uncomm_rc_resize(vur, 3, ur_r);\n\
             assert.strictEqual(vur.length, 3);\n\
             assert.strictEqual(ur_r.$b[0].strong, 3);\n\
             const ur_r_ov = mkRc(5, 4294967294);\n\
             assert.throws(() => uncomm_rc_resize([], 4, ur_r_ov), /ABORT: rc strong count overflow/);\n\
             // CallNullable truncate on Vec<Option<Rc>> using only drop_rc_slot.\n\
             const uopt = [ur1, null, ur2];\n\
             uncomm_opt_trunc(uopt, 1);\n\
             assert.strictEqual(uopt.length, 1);\n\
             assert.deepStrictEqual(dropped, ['rc:2:s=5']);\n\
             dropped.length = 0;\n\
             // ArcInner.strong.v clone + resize + isize::MAX overflow abort.\n\
             const ua1 = mkArc(1, 2147483647);\n\
             const uacl = uncomm_arc_clone([ua1]);\n\
             assert.strictEqual(uacl.length, 1);\n\
             assert.strictEqual(ua1.$b[0].strong.v, 2147483648);\n\
             assert.throws(() => uncomm_arc_clone([ua1]), /ABORT: arc strong count overflow/);\n\
             const ua2 = mkArc(2, 2147483647);\n\
             assert.throws(() => uncomm_arc_resize([], 3, ua2), /ABORT: arc strong count overflow/);\n\
             // 5. ThinLTO Unavailable snapshot fallbacks on bare arrays.\n\
             const t1 = mkRc(101, 1), t2 = mkRc(102, 1), t3 = mkRc(103, 1);\n\
             const vt = [t1, t2, t3];\n\
             thin_trunc(vt, 1);\n\
             assert.strictEqual(vt.length, 1);\n\
             assert.strictEqual(Object.prototype.hasOwnProperty.call(vt, 'len'), false);\n\
             thin_clear(vt);\n\
             assert.strictEqual(vt.length, 0);\n\
             assert.strictEqual(Object.prototype.hasOwnProperty.call(vt, 'len'), false);\n\
             thin_resize(vt, 2, t1);\n\
             assert.strictEqual(vt.length, 2);\n\
             assert.strictEqual(t1.$b[0].strong, 2);\n\
             thin_resize(vt, 2, t2);\n\
             thin_resize(vt, 1, t3);\n\
             assert.strictEqual(vt.length, 1);\n\
             thin_insert(vt, 0, t2);\n\
             assert.strictEqual(vt.length, 2);\n\
             assert.strictEqual(vt[0], t2);\n\
             assert.throws(() => thin_insert(vt, 9, t3), /RUST_OOB_INSERT/);\n\
             assert.strictEqual(vt.length, 2);\n\
             assert.deepStrictEqual(fallbackLog, [\n\
               ['truncate', 2, 0],\n\
               ['clear', 1],\n\
               ['resize', 0, 0, 102],\n\
               ['resize', 1, 0, 103],\n\
               ['insert_oob', 2, 9, 103],\n\
             ]);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node bare_arr_vec Rc/Option<Rc> test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full SoaPlan and TypeTable fixtures to verify SoaVec + bare_arr_vec coexistence"
    )]
    fn soa_vec_coexistence_with_bare_arr_vec_declines_native_methods() {
        use crate::plan::soa_vec::{
            SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField,
            SoaFieldKey, SoaFields, SoaLayout, SoaPlan, SoaScalar,
        };
        use mires_jir_ssa::repr::{FuncBuilder, Op, OpKind, RTerm};
        use mires_object::index_vec::{Idx, IndexVec};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, DefinitionId, ItemId, Signature, StandardOperation as SO,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
            TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        let mut interns = Interns::new();
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_pair = interns.intern_str("Pair");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let pair_ty = TypeId(3);
        let vec_pair = TypeId(4);
        let mut_vec_pair = TypeId(5);
        let ref_vec_pair = TypeId(6);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(usize_ty),
        });
        let mut pair_js = JsFacts::plain(pair_ty);
        pair_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_a),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_b),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: pair_js,
        });
        let mut vec_js = JsFacts::plain(vec_pair);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: vec_pair,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![pair_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: vec_js,
        });
        for (id, mutable) in [(mut_vec_pair, true), (ref_vec_pair, false)] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vec_pair,
                    mutable,
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        }

        let mut field_to_child = BTreeMap::new();
        field_to_child.insert(0, 0);
        field_to_child.insert(1, 1);
        let layout = SoaLayout {
            elem_ty: pair_ty,
            root: SoaAggregate {
                ty: pair_ty,
                kind: SoaAggregateKind::Struct,
                children: vec![
                    SoaChild {
                        field_idx: 0,
                        key: SoaFieldKey::StructProp("a".to_owned()),
                        ty: usize_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(0),
                        },
                    },
                    SoaChild {
                        field_idx: 1,
                        key: SoaFieldKey::StructProp("b".to_owned()),
                        ty: usize_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(1),
                        },
                    },
                ],
                field_to_child,
            },
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: usize_ty,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: usize_ty,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: nz8,
            min_cap: 4,
            max_elems: 1_000_000,
            id: 0,
            empty_name: JsName::new("$__mires_soa_e0".to_owned()),
            alloc_name: JsName::new("$__mires_soa_alloc_0".to_owned()),
            zeroed_name: JsName::new("$__mires_soa_zero_0".to_owned()),
            grow_name: JsName::new("$__mires_soa_grow_0".to_owned()),
            reserve_name: JsName::new("$__mires_soa_res_0".to_owned()),
            try_reserve_name: JsName::new("$__mires_soa_try_0".to_owned()),
            shrink_name: JsName::new("$__mires_soa_shr_0".to_owned()),
            copy_name: JsName::new("$__mires_soa_copy_0".to_owned()),
        };
        let mut layouts = BTreeMap::new();
        layouts.insert(pair_ty, layout);
        let soa_plan = SoaPlan::from_layouts_for_test(layouts);

        let heap = crate::analysis::heap::HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(BTreeSet::from([vec_pair]))
            .with_bare_arr_vec_types(BTreeSet::from([vec_pair]));
        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("soa_coexist"), None);
        let whole_plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa_plan),
            ..crate::lower::WholeProgramPlans::default()
        };

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![mut_vec_pair, ref_vec_pair, usize_ty, pair_ty],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let o = OriginId(0);
        let p_mut = fb.param(mut_vec_pair, o);
        let p_ref = fb.param(ref_vec_pair, o);
        let p_n = fb.param(usize_ty, o);
        let p_val = fb.param(pair_ty, o);
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = fb.finish();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &whole_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        assert!(
            cx.vec_repr(vec_pair).is_soa(),
            "SoaVec-committed Vec MUST resolve to VecRepr::Soa even when present in bare_arr_vec_types"
        );
        assert!(
            !cx.is_bare_arr_vec(vec_pair),
            "SoaVec-committed Vec MUST NOT be treated as bare_arr_vec even when present in bare_arr_vec_types"
        );
        assert!(
            NativeVecInfo::from_vec_ty(&cx, vec_pair).is_none(),
            "SoaVec-committed Vec MUST NOT enter flat NativeVecInfo lowering"
        );
        // Regression guard for `emit/ops.rs::try_clone_vec_aware`: an SoA-committed Vec whose
        // `TypeId` also appears in `HeapPlan::bare_arr_vec_types` MUST shallow-copy its
        // `{ buf, len }` wrapper rather than returning bare identity `v`.
        let cloned_js = jsast::expr_to_string(&cx.clone_value_for_heap(
            vec_pair,
            jsast::id("v"),
            value::ClonePolicy::Speed,
        ));
        assert!(
            cloned_js.contains("buf:") && cloned_js.contains("len:"),
            "SoaVec + bare_arr_vec coexistence must shallow-copy {{ buf, len }}, got: {cloned_js}"
        );
        let dummy_op = Op {
            result: None,
            origin: o,
            kind: OpKind::Copy(p_mut),
        };
        assert!(
            cx.lower_native_vec_resize(&[p_mut, p_n, p_val])
                .expect("resize check")
                .is_none(),
            "SoaVec-committed Vec must decline lower_native_vec_resize"
        );
        for (std_op, args) in [
            (SO::VecClear, vec![p_mut]),
            (SO::VecTruncate, vec![p_mut, p_n]),
            (SO::VecInsert, vec![p_mut, p_n, p_val]),
            (SO::VecClone, vec![p_ref]),
        ] {
            assert!(
                cx.lower_native_vec_method_call(&dummy_op, std_op, &args)
                    .expect("method check")
                    .is_none(),
                "SoaVec-committed Vec must decline lower_native_vec_method_call({std_op:?})"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies single-pass counted Rc/Option<Rc>/Arc VecClone & SliceToVec, packed bare VecFromElem/Zeroed, clone.rs Array.isArray elision, and Node execution"
    )]
    fn single_pass_counted_rc_clone_slice_to_vec_packed_from_elem_and_clone_elision() {
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
            StandardOperation as SO,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldIdx, FieldKey, FloatWidth, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, SpecializedEnumRepr,
            StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::collections::{BTreeMap, BTreeSet};

        let nz1 = std::num::NonZeroU64::new(1).unwrap();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let nz8 = std::num::NonZeroU64::new(8).unwrap();
        let mut interns = Interns::new();
        let s_strong = interns.intern_str("strong");
        let s_v = interns.intern_str("v");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_hook = interns.intern_str("vec_hook");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let i32_ty = TypeId(4);
        let f64_ty = TypeId(5);
        let node_ty = TypeId(10);
        let rc_node = TypeId(11);
        let opt_rc_node = TypeId(12);
        let arc_inner_ty = TypeId(13);
        let raw_arc_inner = TypeId(14);
        let arc_node = TypeId(15);
        let vec_rc = TypeId(20);
        let ref_vec_rc = TypeId(21);
        let slice_rc = TypeId(22);
        let ref_slice_rc = TypeId(23);
        let vec_opt_rc = TypeId(24);
        let ref_vec_opt = TypeId(25);
        let slice_opt_rc = TypeId(26);
        let ref_slice_opt = TypeId(27);
        let vec_arc = TypeId(28);
        let ref_vec_arc = TypeId(29);
        let vec_i32 = TypeId(30);
        let vec_u8 = TypeId(31);
        let vec_f64 = TypeId(32);
        let vec_zst = TypeId(33);

        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(usize_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(u8_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(i32_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(f64_ty),
        });
        let mut node_js = JsFacts::plain(node_ty);
        node_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: node_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_v,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_v),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: node_js,
        });
        interns.intern_type(TypeDescriptor {
            id: rc_node,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_v,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_node),
        });
        let mut opt_js = JsFacts::plain(opt_rc_node);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: opt_rc_node,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 12,
                },
                args: vec![rc_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: rc_node,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_node,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        let mut arc_inner_js = JsFacts::plain(arc_inner_ty);
        arc_inner_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: arc_inner_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_strong,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_v),
                            ty: node_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: arc_inner_js,
        });
        let mut raw_arc_js = JsFacts::plain(raw_arc_inner);
        raw_arc_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: raw_arc_inner,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: arc_inner_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: raw_arc_js,
        });
        let mut arc_js = JsFacts::plain(arc_node);
        arc_js.peeled = raw_arc_inner;
        arc_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_arc_inner,
        });
        arc_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: arc_node,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 15,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_v,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_v),
                        ty: raw_arc_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Arc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: arc_js,
        });

        for (id, hash, elem_ty) in [
            (vec_rc, 20, rc_node),
            (vec_opt_rc, 24, opt_rc_node),
            (vec_arc, 28, arc_node),
            (vec_i32, 30, i32_ty),
            (vec_u8, 31, u8_ty),
            (vec_f64, 32, f64_ty),
            (vec_zst, 33, unit_ty),
        ] {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            js.needs_clone = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![elem_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_buf,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: usize_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
                js,
            });
        }
        for (id, pointee, form) in [
            (ref_vec_rc, vec_rc, PointerForm::Thin),
            (ref_vec_opt, vec_opt_rc, PointerForm::Thin),
            (ref_vec_arc, vec_arc, PointerForm::Thin),
        ] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        }
        for (sl_id, ref_id, elem) in [
            (slice_rc, ref_slice_rc, rc_node),
            (slice_opt_rc, ref_slice_opt, opt_rc_node),
        ] {
            interns.intern_type(TypeDescriptor {
                id: sl_id,
                name: None,
                kind: TypeKind::Slice(elem),
                layout: LayoutFacts::unsized_layout(0, nz4),
                js: JsFacts::plain(sl_id),
            });
            let mut js = JsFacts::plain(ref_id);
            js.shape = JsShape::Pointer(PointerForm::FatSlice);
            interns.intern_type(TypeDescriptor {
                id: ref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: sl_id,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, nz4),
                js,
            });
        }

        // Verify `value::clone_expr_with_policy` elides `Array.isArray` for non-bare-eligible
        // `Vec`s (`Vec<u8>`, `Vec<f64>`, `Vec<()>`) and bare `[]` literals, while preserving it
        // for bare-eligible `Vec<Option<Rc<Node>>>` and `Vec<i32>`.
        let nested_nv = crate::lower::NestedClone {
            native_vec: true,
            ..crate::lower::NestedClone::default()
        };
        for (label, ty) in [
            ("Vec<u8>", vec_u8),
            ("Vec<f64>", vec_f64),
            ("Vec<()>", vec_zst),
        ] {
            let js = jsast::expr_to_string(&value::clone_expr_with_policy(
                &interns.types,
                &interns,
                ty,
                jsast::id("v"),
                nested_nv,
                value::ClonePolicy::Speed,
            ));
            assert!(
                !js.contains("Array.isArray") && js.contains("v.buf") && js.contains("v.len"),
                "{label} shallow move must omit Array.isArray:\n{js}"
            );
        }
        let js_arr_lit = jsast::expr_to_string(&value::clone_expr_with_policy(
            &interns.types,
            &interns,
            vec_opt_rc,
            jsast::array(Vec::new()),
            nested_nv,
            value::ClonePolicy::Speed,
        ));
        assert_eq!(js_arr_lit, "[]");
        for (label, ty) in [("Vec<Option<Rc<Node>>>", vec_opt_rc), ("Vec<i32>", vec_i32)] {
            let js = jsast::expr_to_string(&value::clone_expr_with_policy(
                &interns.types,
                &interns,
                ty,
                jsast::id("v"),
                nested_nv,
                value::ClonePolicy::Speed,
            ));
            assert!(
                js.contains("Array.isArray"),
                "bare-eligible {label} must keep Array.isArray when bare set is unknown:\n{js}"
            );
        }

        // Build `rc_cell_ops` committing `rc_node` as `Counted` (leaving
        // `arc_node` uncommitted so `RcInnerDirect` + overflow abort is also tested).
        let mut rc_ops = BTreeMap::new();
        let mut item_index = ItemIndex::new();
        let rc_new_name = JsName::from("rc_node_new");
        rc_ops.insert(
            rc_new_name.clone(),
            RcCellInlineOp {
                op: SO::RcNew,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: true,
                    zst: false,
                    intrusive: false,
                    detail: RcCountedDetail::Basic,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        item_index.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            ItemEntry {
                name: rc_new_name.as_str().to_owned(),
                params: None,
                result: Some(rc_node),
                arguments: vec![node_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(SO::RcNew),
            },
        );

        let heap = crate::analysis::heap::HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(BTreeSet::from([vec_rc, vec_opt_rc]))
            .with_smi_arr_vec_types(BTreeSet::from([vec_i32]))
            .with_bare_arr_vec_types(BTreeSet::from([vec_rc, vec_opt_rc, vec_i32]));
        let opts = crate::opts::Opts::default();
        let whole_plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            items: &item_index,
            repr: crate::lower::CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                ..crate::lower::CommittedReprBundle::default()
            },
            ..crate::lower::WholeProgramPlans::default()
        };

        let lower_fn = |fn_name: &str,
                        arg_tys: Vec<TypeId>,
                        ret_ty: TypeId,
                        build: &dyn Fn(&mut FuncBuilder, OriginId)|
         -> String {
            let o = OriginId(0);
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: arg_tys.clone(),
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: arg_tys.len() as u16,
                        ..AbiSignature::default()
                    },
                },
            );
            build(&mut b, o);
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("test func must verify")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &whole_plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("must lower")
                    .decl,
            )
        };

        let mk_call = |std_op: SO, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: s_hook,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(std_op),
        };

        let js_clone_rc_bare = lower_fn("clone_rc_bare", vec![ref_vec_rc], vec_rc, &|b, o| {
            let v = b.param(ref_vec_rc, o);
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(SO::VecClone, vec![v]),
                vec_rc,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });
        let js_clone_opt_bare =
            lower_fn("clone_opt_bare", vec![ref_vec_opt], vec_opt_rc, &|b, o| {
                let v = b.param(ref_vec_opt, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(SO::VecClone, vec![v]),
                    vec_opt_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            });
        let js_clone_arc_unpacked =
            lower_fn("clone_arc_unpacked", vec![ref_vec_arc], vec_arc, &|b, o| {
                let v = b.param(ref_vec_arc, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(SO::VecClone, vec![v]),
                    vec_arc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            });
        let js_tovec_opt_bare = lower_fn(
            "tovec_opt_bare",
            vec![ref_slice_opt],
            vec_opt_rc,
            &|b, o| {
                let s = b.param(ref_slice_opt, o);
                let r = b.op(
                    FuncBuilder::ENTRY,
                    mk_call(SO::SliceToVec, vec![s]),
                    vec_opt_rc,
                    o,
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            },
        );
        let js_from_elem_32 = lower_fn("from_elem_32", vec![], vec_opt_rc, &|b, o| {
            let none_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                opt_rc_node,
                o,
            );
            let n32 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 32,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(SO::VecFromElem, vec![none_v, n32]),
                vec_opt_rc,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });
        let js_from_elem_dyn = lower_fn("from_elem_dyn", vec![usize_ty], vec_opt_rc, &|b, o| {
            let n = b.param(usize_ty, o);
            let none_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                opt_rc_node,
                o,
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(SO::VecFromElem, vec![none_v, n]),
                vec_opt_rc,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });
        let js_zeroed_32 = lower_fn("zeroed_32", vec![], vec_i32, &|b, o| {
            let n32 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 32,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                mk_call(SO::NativeVecFromElemZeroed, vec![n32]),
                vec_i32,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        });

        for (label, js) in [
            ("clone_rc_bare", &js_clone_rc_bare),
            ("clone_opt_bare", &js_clone_opt_bare),
        ] {
            assert!(
                js.contains(".slice()") && !js.contains(".slice(0,") && js.contains(".$rc"),
                "{label} bare/packed counted Rc clone must emit 0-arg .slice() + $rc++:\n{js}"
            );
        }
        for (label, js) in [
            ("clone_arc_unpacked", &js_clone_arc_unpacked),
            ("tovec_opt_bare", &js_tovec_opt_bare),
        ] {
            assert!(
                js.contains(".push(") && !js.contains(".slice("),
                "{label} must emit single-pass push loop with ZERO .slice() call:\n{js}"
            );
        }
        assert!(
            !js_tovec_opt_bare.contains("Array.isArray"),
            "counted SliceToVec single-pass loop must not emit Array.isArray:\n{js_tovec_opt_bare}"
        );
        assert!(
            js_from_elem_32.contains("[null, null")
                && !js_from_elem_32.contains("new Array(")
                && !js_from_elem_32.contains("while"),
            "bare VecFromElem(None, 32) must emit PACKED boilerplate literal:\n{js_from_elem_32}"
        );
        assert!(
            js_zeroed_32.contains("[0, 0")
                && !js_zeroed_32.contains("new Array(")
                && !js_zeroed_32.contains("while"),
            "bare VecFromElemZeroed(32) must emit PACKED_SMI boilerplate literal:\n{js_zeroed_32}"
        );
        assert!(
            js_from_elem_dyn.contains(".push(") && !js_from_elem_dyn.contains("new Array("),
            "bare dynamic VecFromElem(None, n) must emit PACKED push loop, never HOLEY new Array(n):\n{js_from_elem_dyn}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const emptyAlign4 = Object.freeze([]);\n\
             const __rt = {{\n\
               _nv_ea: () => emptyAlign4,\n\
               _cap_overflow() {{ this.js_abort('capacity overflow'); }},\n\
               js_abort(msg) {{ const e = new Error('ABORT: ' + msg); e.__abort = true; throw e; }},\n\
             }};\n\
             {js_clone_rc_bare}\n{js_clone_opt_bare}\n{js_clone_arc_unpacked}\n\
             {js_tovec_opt_bare}\n{js_from_elem_32}\n{js_from_elem_dyn}\n{js_zeroed_32}\n\
             const a = {{ $rc: 1, v: 10 }};\n\
             const b = {{ $rc: 2, v: 20 }};\n\
             const c1 = clone_rc_bare([a, b]);\n\
             assert.strictEqual(Array.isArray(c1), true);\n\
             assert.strictEqual(c1.length, 2);\n\
             assert.strictEqual(c1[0], a);\n\
             assert.strictEqual(c1[1], b);\n\
             assert.strictEqual(a.$rc, 2);\n\
             assert.strictEqual(b.$rc, 3);\n\
             assert.deepStrictEqual(clone_rc_bare([]), []);\n\
             const c2 = clone_opt_bare([a, null, b]);\n\
             assert.strictEqual(c2.length, 3);\n\
             assert.strictEqual(c2[1], null);\n\
             assert.strictEqual(a.$rc, 3);\n\
             assert.strictEqual(b.$rc, 4);\n\
             const backing = [a, null, b, null, a];\n\
             const s2 = tovec_opt_bare({{ $b: backing, $o: 2, $l: 3 }});\n\
             assert.strictEqual(s2.length, 3);\n\
             assert.strictEqual(s2[0], b);\n\
             assert.strictEqual(s2[1], null);\n\
             assert.strictEqual(s2[2], a);\n\
             assert.strictEqual(a.$rc, 4);\n\
             assert.strictEqual(b.$rc, 5);\n\
             assert.deepStrictEqual(tovec_opt_bare({{ $b: backing, $o: 1, $l: 0 }}), []);\n\
             const arcBox1 = [{{ strong: 1, v: {{ v: 7 }} }}];\n\
             const arcBox2 = [{{ strong: 2147483648, v: {{ v: 8 }} }}];\n\
             const acEmpty = clone_arc_unpacked({{ buf: emptyAlign4, len: 0 }});\n\
             assert.strictEqual(acEmpty.buf, emptyAlign4);\n\
             assert.strictEqual(acEmpty.len, 0);\n\
             const ac1 = clone_arc_unpacked({{ buf: [{{ $b: arcBox1, $o: 0 }}, null], len: 1 }});\n\
             assert.strictEqual(ac1.len, 1);\n\
             assert.strictEqual(ac1.buf.length, 1);\n\
             assert.strictEqual(arcBox1[0].strong, 2);\n\
             assert.throws(() => clone_arc_unpacked({{ buf: [{{ $b: arcBox2, $o: 0 }}], len: 1 }}), /ABORT: arc strong count overflow/);\n\
             const f32 = from_elem_32();\n\
             assert.strictEqual(f32.length, 32);\n\
             assert.strictEqual(f32.every((x) => x === null), true);\n\
             assert.deepStrictEqual(from_elem_dyn(0), []);\n\
             const f12 = from_elem_dyn(12);\n\
             assert.strictEqual(f12.length, 12);\n\
             assert.strictEqual(f12.every((x) => x === null), true);\n\
             assert.throws(() => from_elem_dyn(0xffffffff), /ABORT: capacity overflow/);\n\
             const z32 = zeroed_32();\n\
             assert.strictEqual(z32.length, 32);\n\
             assert.strictEqual(z32.every((x) => x === 0), true);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute single-pass Vec tests");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Node-executed regression test verifying Vec::append across Zst, TypedArray, bare, packed, and unpacked storage"
    )]
    fn vec_append_direct_move_lowers_and_executes_across_storage_modes() {
        use mires_jir_ssa::repr::{FuncBuilder, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemSummary, JsName};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, CallSemantic, DefinitionId, ItemId, Signature,
            StandardOperation as SO,
        };
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor,
            TypeId, TypeKind,
        };

        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_obj = TypeId(3);
        let t_vec_zst = TypeId(4);
        let t_vec_ta = TypeId(5);
        let t_vec_bare = TypeId(6);
        let t_vec_packed = TypeId(7);
        let t_vec_unpacked = TypeId(8);
        let t_mut_zst = TypeId(9);
        let t_mut_ta = TypeId(10);
        let t_mut_bare = TypeId(11);
        let t_mut_packed = TypeId(12);
        let t_mut_unpacked = TypeId(13);
        let obj_def = DefinitionId {
            crate_id: 1,
            local_hash: 9,
        };
        let s_vec = interns.intern_str("Vec");
        let s_obj = interns.intern_str("Obj");
        let s_append = interns.intern_str("vec_append_fallback");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_obj,
            name: None,
            kind: TypeKind::Adt {
                def: obj_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_obj,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_obj)
            },
        });
        for (vid, mid, elem, lh) in [
            (t_vec_zst, t_mut_zst, t_unit, 1u64),
            (t_vec_ta, t_mut_ta, t_u32, 2),
            (t_vec_bare, t_mut_bare, t_obj, 3),
            (t_vec_packed, t_mut_packed, t_obj, 4),
            (t_vec_unpacked, t_mut_unpacked, t_obj, 5),
        ] {
            interns.types.insert(TypeDescriptor {
                id: vid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: lh,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(vid)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: mid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vid,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(mid),
            });
        }

        let heap = crate::analysis::heap::HeapPlan::test_unregistered()
            .with_native_vec(true)
            .with_packed_arr_vec_types(std::collections::BTreeSet::from([t_vec_bare, t_vec_packed]))
            .with_bare_arr_vec_types(std::collections::BTreeSet::from([t_vec_bare]));
        let mut whole_plans = crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS;
        whole_plans.heap = &heap;
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));

        let lower_append = |fn_name: &str, mut_vec_ty: TypeId| -> String {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![mut_vec_ty, mut_vec_ty],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let dst = b.param(mut_vec_ty, OriginId(0));
            let src = b.param(mut_vec_ty, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 7,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_append,
                    },
                    args: vec![dst, src],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(SO::VecAppend),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("test func must verify")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &whole_plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("must lower")
                    .decl,
            )
        };

        let js_zst = lower_append("append_zst", t_mut_zst);
        let js_ta = lower_append("append_ta", t_mut_ta);
        let js_bare = lower_append("append_bare", t_mut_bare);
        let js_packed = lower_append("append_packed", t_mut_packed);
        let js_unpacked = lower_append("append_unpacked", t_mut_unpacked);

        for (lbl, js) in [
            ("zst", &js_zst),
            ("ta", &js_ta),
            ("bare", &js_bare),
            ("packed", &js_packed),
            ("unpacked", &js_unpacked),
        ] {
            assert!(
                !js.contains("vec_append_fallback"),
                "{lbl} Vec::append must lower inline:\n{js}"
            );
        }
        assert!(
            js_ta.contains(".set(") && js_ta.contains(".subarray("),
            "{js_ta}"
        );
        assert!(
            js_bare.contains(".push(") && js_bare.contains(".length = 0"),
            "{js_bare}"
        );
        assert!(js_unpacked.contains("nv_reserve_arr"), "{js_unpacked}");

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const __rt = {{\n\
               _cap_overflow() {{ this.js_abort('capacity overflow'); }},\n\
               js_abort(msg) {{ throw new Error('ABORT: ' + msg); }},\n\
               nv_reserve_u32(v, len, add) {{ const nb = new Uint32Array(Math.max(len + add, v.buf.length * 2, 4)); nb.set(v.buf.subarray(0, len)); v.buf = nb; }},\n\
               nv_reserve_arr(v, len, add) {{ const cap = Math.max(len + add, v.buf.length * 2, 4); const nb = new Array(cap); for (let i = 0; i < len; i++) nb[i] = v.buf[i]; v.buf = nb; }},\n\
             }};\n\
             {js_zst}\n{js_ta}\n{js_bare}\n{js_packed}\n{js_unpacked}\n\
             const z1 = {{ buf: undefined, len: 3 }}, z2 = {{ buf: undefined, len: 4 }};\n\
             append_zst(z1, z2); assert.strictEqual(z1.len, 7); assert.strictEqual(z2.len, 0);\n\
             const zMax = {{ buf: undefined, len: 4294967295 }}, zOne = {{ buf: undefined, len: 1 }};\n\
             assert.throws(() => append_zst(zMax, zOne), /ABORT: capacity overflow/);\n\
             const t1 = {{ buf: new Uint32Array([10, 20]), len: 2 }}, t2 = {{ buf: new Uint32Array([30, 40, 50, 99]), len: 3 }};\n\
             append_ta(t1, t2);\n\
             assert.deepStrictEqual(Array.from(t1.buf.subarray(0, t1.len)), [10, 20, 30, 40, 50]);\n\
             assert.strictEqual(t2.len, 0); assert.strictEqual(t2.buf.length, 4);\n\
             const o1 = {{ id: 1 }}, o2 = {{ id: 2 }}, o3 = {{ id: 3 }};\n\
             const b1 = [o1], b2 = [o2, o3];\n\
             append_bare(b1, b2);\n\
             assert.deepStrictEqual(b1, [o1, o2, o3]); assert.strictEqual(b2.length, 0);\n\
             const p1 = {{ buf: [o1], len: 1 }}, p2 = {{ buf: [o2, o3], len: 2 }};\n\
             append_packed(p1, p2);\n\
             assert.strictEqual(p1.len, 3); assert.deepStrictEqual(p1.buf, [o1, o2, o3]);\n\
             assert.strictEqual(p2.len, 0); assert.strictEqual(p2.buf.length, 0);\n\
             const u1 = {{ buf: [o1], len: 1 }}, u2 = {{ buf: [o2, o3, undefined], len: 2 }};\n\
             append_unpacked(u1, u2);\n\
             assert.strictEqual(u1.len, 3); assert.strictEqual(u1.buf[0], o1); assert.strictEqual(u1.buf[1], o2); assert.strictEqual(u1.buf[2], o3);\n\
             assert.strictEqual(u2.len, 0); assert.strictEqual(u2.buf.length, 3);\n\
             assert.strictEqual(u2.buf[0], undefined); assert.strictEqual(u2.buf[1], undefined);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute Vec::append tests");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic [u16; 1], [u16; 4], and Vec<(u16, u16)> types to verify small-len Utf16Str and _nv_ea hoisting"
    )]
    fn utf16_str_from_array_small_len_and_nv_ea_hoisting() {
        use crate::lower::plan::{Plan, NO_ORIGIN};
        use crate::lower::WholeProgramPlans;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::CallSemantic;
        use mires_object::jir::types::NominalAbi;

        let mut interns = Interns::default();
        let sized =
            |sz: u64, al: u64| LayoutFacts::sized(sz, std::num::NonZeroU64::new(al).unwrap());
        let t_u16 = TypeId(10);
        let t_arr1 = TypeId(11);
        let t_arr4 = TypeId(12);
        let t_vec_u16 = TypeId(13);
        let t_pair = TypeId(14);
        let t_vec_pair = TypeId(15);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr1,
            name: None,
            kind: TypeKind::Array {
                element: t_u16,
                length: 1,
            },
            layout: sized(2, 2),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr1)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr4,
            name: None,
            kind: TypeKind::Array {
                element: t_u16,
                length: 4,
            },
            layout: sized(8, 2),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_arr4)
            },
        });
        let sym_vec = interns.intern_str("alloc::vec::Vec");
        interns.intern_type(TypeDescriptor {
            id: t_vec_u16,
            name: Some(sym_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u16)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_pair,
            name: None,
            kind: TypeKind::Tuple(vec![t_u16, t_u16]),
            layout: sized(8, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_pair)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_vec_pair,
            name: Some(sym_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 15,
                },
                args: vec![t_pair],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_pair)
            },
        });

        let sym_from_arr = interns.intern_str("nv_from_array");
        let sym_new = interns.intern_str("nv_new");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_arr1, t_arr4],
                result: t_vec_pair,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let a1 = b.param(t_arr1, NO_ORIGIN);
        let a4 = b.param(t_arr4, NO_ORIGIN);
        let a1_cp = b.op(e, OpKind::Copy(a1), t_arr1, NO_ORIGIN);
        let v1 = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_from_arr,
                },
                args: vec![a1_cp],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                track_caller: CallerLocation::None,
            },
            t_vec_u16,
            NO_ORIGIN,
        );
        let v4 = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_from_arr,
                },
                args: vec![a4],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                track_caller: CallerLocation::None,
            },
            t_vec_u16,
            NO_ORIGIN,
        );
        let vp = b.op(
            e,
            OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 3,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_new,
                },
                args: Vec::new(),
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                track_caller: CallerLocation::None,
            },
            t_vec_pair,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(vp)));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.names.insert(a1, "k".to_owned());
        plan.names.insert(a4, "arr4".to_owned());
        plan.inline.insert(a1_cp);
        plan.names.insert(v1, "v1".to_owned());
        plan.names.insert(v4, "v4".to_owned());
        plan.names.insert(vp, "vp".to_owned());

        let mut heap = HeapPlan::default().with_native_vec(true);
        heap.set_utf16_str_enabled(true);
        let mut items = crate::lower::js::host::ItemIndex::new();
        items.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            crate::lower::js::host::ItemEntry {
                name: "dummy".to_owned(),
                params: Some(0),
                result: Some(t_u16),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let glue = crate::lower::js::host::DropGlueIndex::new();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &glue,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let opts = Opts::default().with_optimized();
        let summary = ItemSummary::synthetic_available(crate::item::JsName::from("f"), None);
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        let l1 = cx
            .lower_native_vec_call(
                &func.blocks[e].plain_ops[1],
                StandardOperation::NativeVecFromArray,
                &[a1_cp],
            )
            .unwrap()
            .unwrap();
        let js1 = match l1 {
            Lowered::Value(_, expr) => jsast::expr_to_string(&expr),
            _ => panic!("expected Value"),
        };
        assert_eq!(
            js1, "{ buf: String.fromCharCode(k[0]), len: 1 }",
            "len==1 Copy([u16; 1]) must strip .slice() and emit String.fromCharCode(k[0])"
        );

        let l4 = cx
            .lower_native_vec_call(
                &func.blocks[e].plain_ops[2],
                StandardOperation::NativeVecFromArray,
                &[a4],
            )
            .unwrap()
            .unwrap();
        let js4 = match l4 {
            Lowered::Value(_, expr) => jsast::expr_to_string(&expr),
            _ => panic!("expected Value"),
        };
        assert!(
            js4.contains("String.fromCharCode(arr4[0], arr4[1], arr4[2], arr4[3])")
                && !js4.contains("u16_key"),
            "len==4 [u16; 4] must emit String.fromCharCode directly: {js4}"
        );

        let lp = cx
            .lower_native_vec_call(
                &func.blocks[e].plain_ops[3],
                StandardOperation::NativeVecNew,
                &[],
            )
            .unwrap()
            .unwrap();
        let jsp = match lp {
            Lowered::Value(_, expr) => jsast::expr_to_string(&expr),
            _ => panic!("expected Value"),
        };
        assert_eq!(jsp, "{ buf: $nv_ea_8, len: 0 }");
        assert!(
            cx.state.hoisted_consts.contains_key("$nv_ea_8"),
            "constant _nv_ea(8) must be hoisted into hoisted_consts"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds multi-block Utf16Str function with NativeVecPush + NativeVecFromArray([unit]) to test dominating String.fromCharCode CSE and exact UTF-16 output in Node"
    )]
    fn utf16_str_from_char_code_cse_reuses_temp_across_dominated_blocks_and_matches_node() {
        use crate::lower::WholeProgramPlans;
        use mires_jir_ssa::repr::BlockTarget;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::CallSemantic;
        use mires_object::jir::types::{
            HeapAllocator, NominalAbi, StructBoundaryKind, StructCandidate, StructMeta,
        };
        use mires_object::jir::StrId;
        let mut interns = Interns::default();
        let sym_vec = interns.intern_str("Vec");
        let sym_global = interns.intern_str("Global");
        let sym_push = interns.intern_str("mires_vec_push");
        let sym_from_arr = interns.intern_str("mires_vec_from_array");
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u16 = TypeId(3);
        let t_global = TypeId(4);
        let t_vec_u16 = TypeId(5);
        let t_mut_vec_u16 = TypeId(6);
        let t_arr1_u16 = TypeId(7);
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: sized(0, 1),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_global,
            name: Some(sym_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_global,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(0, 1),
            js: JsFacts::plain(t_global),
        });
        interns.intern_type(TypeDescriptor {
            id: t_vec_u16,
            name: Some(sym_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![t_u16, t_global],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u16)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_mut_vec_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_vec_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_vec_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_arr1_u16,
            name: None,
            kind: TypeKind::Array {
                element: t_u16,
                length: 1,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_arr1_u16),
        });

        let mk_std = |h: u64, sym: StrId, op: StandardOperation, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: h,
                    },
                    instantiation: 0,
                },
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(op),
            track_caller: CallerLocation::None,
        };

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 55,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec_u16, t_u16, t_bool],
                result: t_vec_u16,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let b_then = b.block();
        let b_else = b.block();
        let v_ref = b.param(t_mut_vec_u16, OriginId(0));
        let unit = b.param(t_u16, OriginId(0));
        let cond = b.param(t_bool, OriginId(0));
        // Entry block pushes `unit` onto `v_ref`, then branches; both dominated blocks construct
        // `vec![unit]` via `NativeVecFromArray([unit])`.
        b.effect(
            e,
            mk_std(
                1,
                sym_push,
                StandardOperation::NativeVecPush,
                vec![v_ref, unit],
            ),
            OriginId(0),
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: t_bool,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, b_then)],
                default: BlockTarget::bare(b_else),
            },
        );
        let arr_then = b.op(
            b_then,
            OpKind::Aggregate {
                ty: t_arr1_u16,
                variant: 0,
                active_field: None,
                fields: vec![unit],
            },
            t_arr1_u16,
            OriginId(0),
        );
        let v_then = b.op(
            b_then,
            mk_std(
                2,
                sym_from_arr,
                StandardOperation::NativeVecFromArray,
                vec![arr_then],
            ),
            t_vec_u16,
            OriginId(0),
        );
        b.terminate(b_then, RTerm::Return(Some(v_then)));

        let arr_else = b.op(
            b_else,
            OpKind::Aggregate {
                ty: t_arr1_u16,
                variant: 0,
                active_field: None,
                fields: vec![unit],
            },
            t_arr1_u16,
            OriginId(0),
        );
        let v_else = b.op(
            b_else,
            mk_std(
                3,
                sym_from_arr,
                StandardOperation::NativeVecFromArray,
                vec![arr_else],
            ),
            t_vec_u16,
            OriginId(0),
        );
        b.terminate(b_else, RTerm::Return(Some(v_else)));

        let func = b.finish();
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
        let js_name = crate::item::JsName::new("cse_u16_fc".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut heap = HeapPlan::default().with_native_vec(true);
        heap.set_utf16_str_enabled(true);
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            heap: &heap,
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert_eq!(
            js.matches("String.fromCharCode").count(),
            1,
            "entry push + two dominated vec![unit] branches must emit ONE String.fromCharCode:\n{js}"
        );
        let script = format!(
            "{js}\n\
             const v = {{ buf: 'x', len: 1 }};\n\
             const r1 = cse_u16_fc(v, 0xD83D, true);\n\
             const r2 = cse_u16_fc(v, 0xDE00, false);\n\
             console.log(JSON.stringify([v.buf.charCodeAt(1), v.buf.charCodeAt(2), v.len, r1.buf.charCodeAt(0), r2.buf.charCodeAt(0)]));"
        );
        let node = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            node.status.success(),
            "node failed: {}\njs:\n{js}",
            String::from_utf8_lossy(&node.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&node.stdout).trim(),
            "[55357,56832,3,55357,56832]"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full JIR + SSA fixtures covering rcfree, counted-Rc, unproven, and indirect transparent newtype slice::to_vec with Node execution"
    )]
    fn transparent_newtype_rc_slice_to_vec_uses_slice_only_when_proven_pure() {
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::lower::semantic_ops::map::MapInlineOp;
        use crate::lower::WholeProgramPlans;
        use crate::plan::rc_cell::{RcCellInlineOp, RcCountedDetail, RcPayloadKind};
        use mires_jir_ssa::repr::{FuncBuilder, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, CallSemantic, DefinitionId, ItemId, Signature,
            StandardOperation as SO,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
            TransparentField, TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        let mut interns = Interns::default();
        let nz4 = NonZeroU64::new(4).unwrap();
        let s_v = interns.intern_str("v");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_hook = interns.intern_str("fallback_to_vec");

        let usize_ty = TypeId(1);
        let data_ty = TypeId(2);
        let rc_free = TypeId(3);
        let rc_counted = TypeId(4);
        let proven_wrap = TypeId(5);
        let unproven_wrap = TypeId(6);
        let indirect_wrap = TypeId(7);
        let counted_wrap = TypeId(8);
        let opt_proven_wrap = TypeId(9);

        let vec_proven = TypeId(10);
        let vec_unproven = TypeId(11);
        let vec_indirect = TypeId(12);
        let vec_counted = TypeId(13);
        let vec_opt_proven = TypeId(14);

        let slice_proven = TypeId(20);
        let ref_slice_proven = TypeId(21);
        let slice_unproven = TypeId(22);
        let ref_slice_unproven = TypeId(23);
        let slice_indirect = TypeId(24);
        let ref_slice_indirect = TypeId(25);
        let slice_counted = TypeId(26);
        let ref_slice_counted = TypeId(27);
        let slice_opt_proven = TypeId(28);
        let ref_slice_opt_proven = TypeId(29);

        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(usize_ty),
        });
        let mut data_js = JsFacts::plain(data_ty);
        data_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: data_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_v,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_v),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: data_js,
        });
        for (rc_id, hash) in [(rc_free, 11u64), (rc_counted, 12u64)] {
            interns.intern_type(TypeDescriptor {
                id: rc_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![data_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_v,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js: JsFacts::plain(rc_id),
            });
        }
        for (wrap_id, hash, inner_ty, is_indirect) in [
            (proven_wrap, 13u64, rc_free, false),
            (unproven_wrap, 14u64, rc_free, false),
            (indirect_wrap, 15u64, rc_free, true),
            (counted_wrap, 16u64, rc_counted, false),
        ] {
            let mut js = JsFacts::plain(wrap_id);
            js.is_indirect = is_indirect;
            js.peeled = inner_ty;
            js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ty,
            });
            interns.intern_type(TypeDescriptor {
                id: wrap_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_v,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner_ty,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
                js,
            });
        }
        let mut opt_js = JsFacts::plain(opt_proven_wrap);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: opt_proven_wrap,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 17,
                },
                args: vec![proven_wrap],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: proven_wrap,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        interns.types.set_specialized_enum_repr(
            opt_proven_wrap,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        for (vec_id, hash, elem_ty, sl_id, ref_sl_id) in [
            (
                vec_proven,
                30u64,
                proven_wrap,
                slice_proven,
                ref_slice_proven,
            ),
            (
                vec_unproven,
                31u64,
                unproven_wrap,
                slice_unproven,
                ref_slice_unproven,
            ),
            (
                vec_indirect,
                32u64,
                indirect_wrap,
                slice_indirect,
                ref_slice_indirect,
            ),
            (
                vec_counted,
                33u64,
                counted_wrap,
                slice_counted,
                ref_slice_counted,
            ),
            (
                vec_opt_proven,
                34u64,
                opt_proven_wrap,
                slice_opt_proven,
                ref_slice_opt_proven,
            ),
        ] {
            let mut vjs = JsFacts::plain(vec_id);
            vjs.is_indirect = true;
            vjs.needs_clone = true;
            interns.intern_type(TypeDescriptor {
                id: vec_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![elem_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_buf,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: usize_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
                js: vjs,
            });
            interns.intern_type(TypeDescriptor {
                id: sl_id,
                name: None,
                kind: TypeKind::Slice(elem_ty),
                layout: LayoutFacts::unsized_layout(0, nz4),
                js: JsFacts::plain(sl_id),
            });
            let mut rjs = JsFacts::plain(ref_sl_id);
            rjs.shape = JsShape::Pointer(PointerForm::FatSlice);
            interns.intern_type(TypeDescriptor {
                id: ref_sl_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: sl_id,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, nz4),
                js: rjs,
            });
        }

        let mut rc_ops = BTreeMap::new();
        let mut item_index = ItemIndex::new();
        rc_ops.insert(
            JsName::from("rc_free_new"),
            RcCellInlineOp {
                op: SO::RcNew,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Sized {
                    indirect: true,
                    zst: false,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        item_index.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            ItemEntry {
                name: "rc_free_new".to_owned(),
                params: None,
                result: Some(rc_free),
                arguments: vec![data_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(SO::RcNew),
            },
        );
        rc_ops.insert(
            JsName::from("rc_counted_new"),
            RcCellInlineOp {
                op: SO::RcNew,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Counted {
                    indirect: true,
                    zst: false,
                    intrusive: false,
                    detail: RcCountedDetail::Basic,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        item_index.insert(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 902,
                },
                instantiation: 0,
            },
            ItemEntry {
                name: "rc_counted_new".to_owned(),
                params: None,
                result: Some(rc_counted),
                arguments: vec![data_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(SO::RcNew),
            },
        );

        let mut map_inline_ops = BTreeMap::new();
        map_inline_ops.insert(
            JsName::from("proven_wrap_clone"),
            MapInlineOp::PureTransparentClone {
                outer_ty: proven_wrap,
                inner_ty: rc_free,
            },
        );
        map_inline_ops.insert(
            JsName::from("counted_wrap_clone"),
            MapInlineOp::PureTransparentClone {
                outer_ty: counted_wrap,
                inner_ty: rc_counted,
            },
        );
        // Even if someone registered an indirect wrapper, `peel_pure_transparent_clone_ty` must
        // refuse to peel `is_indirect == true`!
        map_inline_ops.insert(
            JsName::from("indirect_wrap_clone"),
            MapInlineOp::PureTransparentClone {
                outer_ty: indirect_wrap,
                inner_ty: rc_free,
            },
        );

        let heap = HeapPlan::default().with_native_vec(true);
        let opts = Opts::default();
        let whole_plans = WholeProgramPlans {
            heap: &heap,
            items: &item_index,
            repr: crate::lower::CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                map_inline_ops: Some(&map_inline_ops),
                ..crate::lower::CommittedReprBundle::default()
            },
            ..WholeProgramPlans::default()
        };

        let lower_tovec = |fn_name: &str, ref_sl: TypeId, vec_ty: TypeId| -> String {
            let o = OriginId(0);
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_sl],
                    result: vec_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(ref_sl, o);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 7,
                                local_hash: 51,
                            },
                            instantiation: 0,
                        },
                        link_name: s_hook,
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(SO::SliceToVec),
                },
                vec_ty,
                o,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            let verified = b
                .finish()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("verify")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let dummy =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: verified.item,
                    signature: verified.sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&dummy),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &whole_plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_proven = lower_tovec("tovec_proven", ref_slice_proven, vec_proven);
        let js_opt_proven = lower_tovec("tovec_opt_proven", ref_slice_opt_proven, vec_opt_proven);
        let js_counted = lower_tovec("tovec_counted", ref_slice_counted, vec_counted);
        let js_unproven = lower_tovec("tovec_unproven", ref_slice_unproven, vec_unproven);
        let js_indirect = lower_tovec("tovec_indirect", ref_slice_indirect, vec_indirect);

        assert!(
            js_proven.contains(".slice(") && !js_proven.contains("fallback_to_vec"),
            "proven transparent rcfree newtype SliceToVec must emit .slice():\n{js_proven}"
        );
        assert!(
            js_opt_proven.contains(".slice(") && !js_opt_proven.contains("fallback_to_vec"),
            "NullNiche Option<proven transparent rcfree newtype> SliceToVec must emit .slice():\n{js_opt_proven}"
        );
        assert!(
            js_counted.contains(".$rc") && !js_counted.contains("fallback_to_vec"),
            "proven transparent counted Rc newtype SliceToVec must emit fast $rc++ loop:\n{js_counted}"
        );
        assert!(
            js_unproven.contains("fallback_to_vec(") && !js_unproven.contains(".slice("),
            "unproven transparent newtype MUST fail closed to fallback_to_vec:\n{js_unproven}"
        );
        assert!(
            js_indirect.contains("fallback_to_vec(") && !js_indirect.contains(".slice("),
            "indirect wrapper MUST fail closed to fallback_to_vec:\n{js_indirect}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const emptyAlign4 = Object.freeze([]);\n\
             const __rt = {{ _nv_ea: () => emptyAlign4 }};\n\
             {js_proven}\n{js_opt_proven}\n{js_counted}\n\
             const n1 = {{ v: 1 }}, n2 = {{ v: 2 }}, n3 = {{ v: 3 }};\n\
             const src = [n1, n2, n3];\n\
             const out = tovec_proven({{ $b: src, $o: 1, $l: 2 }});\n\
             assert.strictEqual(out.len, 2);\n\
             assert.strictEqual(out.buf[0], n2);\n\
             assert.strictEqual(out.buf[1], n3);\n\
             out.buf[0] = n1;\n\
             assert.strictEqual(src[1], n2, 'mutating cloned vec must not alias source slice');\n\
             const emptyOut = tovec_proven({{ $b: src, $o: 1, $l: 0 }});\n\
             assert.strictEqual(emptyOut.buf, emptyAlign4);\n\
             assert.strictEqual(emptyOut.len, 0);\n\
             const optOut = tovec_opt_proven({{ $b: [null, n1, null], $o: 0, $l: 3 }});\n\
             assert.strictEqual(optOut.len, 3);\n\
             assert.strictEqual(optOut.buf[0], null);\n\
             assert.strictEqual(optOut.buf[1], n1);\n\
             const c1 = {{ $rc: 1, v: 10 }}, c2 = {{ $rc: 2, v: 20 }};\n\
             const cOut = tovec_counted({{ $b: [c1, c2], $o: 0, $l: 2 }});\n\
             assert.strictEqual(cOut.len, 2);\n\
             assert.strictEqual(c1.$rc, 2);\n\
             assert.strictEqual(c2.$rc, 3);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must run transparent newtype SliceToVec test");
        assert!(
            out.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nscript:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            script
        );
    }
}
