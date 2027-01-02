//! Structure-of-Arrays (SoA) JavaScript lowering for non-escaping `Vec<FlatStruct, Global>`.
//!
//! For any element type `T` selected by [`crate::plan::soa_vec`]:
//! - `Vec<T, Global>` is `{ buf: SoaCols, len: n }`, where `SoaCols` is `{ f0: TA0, f1: TA1, ... }`
//!   and every column shares `.length === capacity`.
//! - `&[T]` / `&mut [T]` / `*const [T]` / `*mut [T]` keep `{ buf: SoaCols, off, len }`, matching
//!   `abi_flat` slice lane expansion `(s$buf, s$off, s$len)`.
//! - `&T` / `&mut T` / `*const T` / `*mut T` uniformly use `{ buf: SoaCols, off }` (and non-escaping
//!   local borrows are scalarized directly into `(buf, off)` without allocating a slot object).
//! - By-value `T` keeps its canonical JS object/tuple representation.

use std::collections::{BTreeSet, HashMap};

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{Op, OpKind, Proj, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, OFF};
use mires_object::index_vec::Idx;
use mires_object::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use mires_object::jir::interns::StrId;
use mires_object::jir::semantic::{ConstTree, DropGlue, StandardOperation};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, RepresentationCandidate, TypeId, TypeKind,
};

use crate::plan::soa_vec::{
    SoaAggregate, SoaAggregateKind, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey, SoaLayout,
    SoaPlan, SoaScalar,
};

use super::ast_util::{is_pos_zero, is_pure_atom, is_zero_num};
use super::call::Lowered;
use super::place::{self, JsPlace};
use super::ptr::{
    parse_slice_literal, parse_slot_literal, peel_seq, sequenced, sequenced_vec, unwrap_offset_cond,
};
use super::{decline, value, Atom, JsCx, Res, SoaBinding, SoaBoolRef, SoaElemRef, SoaSubFieldRef};

/// Encodes a JS `boolean` expression into a `Uint8Array` element (`0` or `1`).
pub fn encode_bool(val: Expr) -> Expr {
    match val {
        Expr::Bool(true) => jsast::num(1),
        Expr::Bool(false) => jsast::num(0),
        other => jsast::cond(other, jsast::num(1), jsast::num(0)),
    }
}

/// Emits a dynamic shadow invariant check verifying SoA `Vec` length/capacity bounds,
/// TypedArray column length agreement, and `JsRef` column array/length invariants.
///
/// Strictly returns `None` when `MIRES_DYNAMIC_WITNESS` is disabled. `v_expr` must be an
/// already-bound local/ident so it is never evaluated with side effects multiple times.
pub fn emit_soa_vec_invariant_check(
    layout: &SoaLayout,
    v_expr: &Expr,
    exact_ref_len: bool,
    detail: &str,
) -> Option<Stmt> {
    if !dynamic_witness::enabled() {
        return None;
    }
    let cap_col = layout.cap_col_name();
    let len_expr = jsast::member(v_expr.clone(), "len");
    let buf_expr = jsast::member(v_expr.clone(), "buf");
    let cap_expr = jsast::member(jsast::member(buf_expr.clone(), cap_col), "length");
    let mut cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Ge, len_expr.clone(), jsast::num(0)),
            jsast::binary(BinOp::Le, len_expr.clone(), cap_expr.clone()),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::binary(BinOp::UShr, len_expr.clone(), jsast::num(0)),
            len_expr.clone(),
        ),
    );
    for f in &layout.fields {
        let col = jsast::member(buf_expr.clone(), f.col_name.clone());
        if f.scalar.is_js_ref() {
            let col_len = jsast::member(col.clone(), "length");
            let is_arr = jsast::method_call(jsast::id("Array"), "isArray", vec![col]);
            let len_ok = if exact_ref_len {
                jsast::binary(BinOp::StrictEq, col_len, len_expr.clone())
            } else {
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, col_len.clone(), len_expr.clone()),
                    jsast::binary(BinOp::Le, col_len, cap_expr.clone()),
                )
            };
            cond = jsast::binary(BinOp::And, cond, jsast::binary(BinOp::And, is_arr, len_ok));
        } else if f.col_name.as_str() != cap_col {
            let eq_cap = jsast::binary(
                BinOp::StrictEq,
                jsast::member(col, "length"),
                cap_expr.clone(),
            );
            cond = jsast::binary(BinOp::And, cond, eq_cap);
        }
    }
    Some(dynamic_witness::js_shadow_abort_stmt(
        WitnessPass::SoaVec,
        detail,
        cond,
    ))
}

/// Decodes a `Uint8Array` element (`0` or `1`) back into a JS `boolean`.
pub fn decode_bool(raw: Expr) -> Expr {
    jsast::binary(BinOp::StrictNe, raw, jsast::num(0))
}

/// Encodes a canonical `NullNiche` `Option<NonZeroU32>` JS expression (`null | u32`, where
/// `u32 >= 1`) into a 32-bit integer for `Uint32Array` storage (`0 <-> null`, `v <-> v | 0`,
/// where `Uint32Array` writes coerce via `ToUint32` and `null | 0 === 0`). Evaluates `val` once;
/// `v | 0` avoids polymorphic branches while wrapping identically mod 2^32.
pub fn encode_zero_niche_u32(val: Expr) -> Expr {
    match val {
        Expr::Null => jsast::num(0),
        Expr::Num(n)
            if n.is_finite() && n.fract() == 0.0 && n >= 0.0 && n <= f64::from(u32::MAX) =>
        {
            jsast::num(f64::from(n as u32))
        }
        other => jsast::binary(BinOp::BitOr, other, jsast::num(0)),
    }
}

/// Decodes an unsigned 32-bit `Uint32Array` element (`0` or non-zero `u32` in `1..=u32::MAX`)
/// back into canonical `NullNiche` `Option<NonZeroU32>` (`null` or unsigned `u32`).
/// Evaluates `raw` once with zero `>>> 0`: `0` is falsy -> `null`, every non-zero element in
/// `Uint32Array` is already unsigned `1..=4294967295` (truthy).
pub fn decode_zero_niche_u32(raw: Expr) -> Expr {
    jsast::binary(BinOp::Or, raw, Expr::Null)
}

fn decode_soa_col_expr(f: &SoaField, raw: Expr) -> Expr {
    match f.scalar {
        SoaScalar::Bool => decode_bool(raw),
        SoaScalar::ZeroNicheU32 => decode_zero_niche_u32(raw),
        SoaScalar::SmiU32 if !f.is_heap_smi_u32 => jsast::u32_wrap(raw),
        SoaScalar::U8
        | SoaScalar::I8
        | SoaScalar::U16
        | SoaScalar::I16
        | SoaScalar::U32
        | SoaScalar::I32
        | SoaScalar::SmiU32
        | SoaScalar::F32
        | SoaScalar::F64
        | SoaScalar::JsRef => raw,
    }
}

fn encode_soa_col_expr(scalar: SoaScalar, val: Expr) -> Expr {
    match scalar {
        SoaScalar::Bool => encode_bool(val),
        SoaScalar::ZeroNicheU32 => encode_zero_niche_u32(val),
        SoaScalar::U8
        | SoaScalar::I8
        | SoaScalar::U16
        | SoaScalar::I16
        | SoaScalar::U32
        | SoaScalar::I32
        | SoaScalar::SmiU32
        | SoaScalar::F32
        | SoaScalar::F64
        | SoaScalar::JsRef => val,
    }
}

/// Recursively materializes a canonical JS object or tuple literal for `agg` from bound
/// SoA column buffer `b` and index `o`, reusing preheader-hoisted SoA column temps when active.
fn build_soa_agg_expr(
    loop_hoist: &super::emit::loop_preheader::LoopHoistState,
    layout: &SoaLayout,
    agg: &SoaAggregate,
    b: &Atom,
    o: &Atom,
) -> Expr {
    match agg.kind {
        SoaAggregateKind::Tuple { total_fields } => {
            let mut items = vec![jsast::undefined(); total_fields];
            for child in &agg.children {
                let val = match &child.kind {
                    &SoaChildKind::Leaf { col_idx } => {
                        let f = &layout.fields[col_idx];
                        let raw = jsast::index(
                            loop_hoist.soa_col_expr(b.to_expr(), &f.col_name),
                            o.to_expr(),
                        );
                        decode_soa_col_expr(f, raw)
                    }
                    SoaChildKind::Nested(sub) => build_soa_agg_expr(loop_hoist, layout, sub, b, o),
                };
                if let Some(slot) = items.get_mut(child.field_idx as usize) {
                    *slot = val;
                }
            }
            jsast::array(items)
        }
        SoaAggregateKind::Struct => {
            let entries = agg
                .children
                .iter()
                .map(|child| {
                    let val = match &child.kind {
                        &SoaChildKind::Leaf { col_idx } => {
                            let f = &layout.fields[col_idx];
                            let raw = jsast::index(
                                loop_hoist.soa_col_expr(b.to_expr(), &f.col_name),
                                o.to_expr(),
                            );
                            decode_soa_col_expr(f, raw)
                        }
                        SoaChildKind::Nested(sub) => {
                            build_soa_agg_expr(loop_hoist, layout, sub, b, o)
                        }
                    };
                    let key = match &child.key {
                        SoaFieldKey::StructProp(prop) => prop.clone(),
                        SoaFieldKey::TuplePos(pos) => format!("_{pos}"),
                    };
                    (key, val)
                })
                .collect();
            jsast::object(entries)
        }
    }
}

/// Emits `{ buf: empty_sentinel, len: 0 }` for an SoA `Vec<T, Global>`.
pub fn empty_vec_expr(layout: &SoaLayout) -> Expr {
    jsast::object_of(vec![
        ("buf", jsast::id(layout.empty_name.as_str())),
        ("len", jsast::num(0)),
    ])
}

/// Emits `{ buf: empty_sentinel, off: 0, len: 0 }` for an empty SoA `&[T]` slice.
pub fn empty_slice_expr(layout: &SoaLayout) -> Expr {
    ptr::fat_slice(
        jsast::id(layout.empty_name.as_str()),
        jsast::num(0),
        jsast::num(0),
    )
}

/// Element byte size (and required `ArrayBuffer` byteOffset alignment) for a TypedArray SoA column
/// scalar, or `None` for packed JS `Array` ([`SoaScalar::JsRef`]) columns.
fn soa_scalar_bytes(scalar: SoaScalar) -> Option<u64> {
    match scalar {
        SoaScalar::F64 => Some(8),
        SoaScalar::U32
        | SoaScalar::I32
        | SoaScalar::SmiU32
        | SoaScalar::ZeroNicheU32
        | SoaScalar::F32 => Some(4),
        SoaScalar::U16 | SoaScalar::I16 => Some(2),
        SoaScalar::U8 | SoaScalar::I8 | SoaScalar::Bool => Some(1),
        SoaScalar::JsRef => None,
    }
}

/// Computes single-`ArrayBuffer` packing `(total_stride, col_stride_offsets)` for the TypedArray
/// columns of a multi-column SoA layout (`ta_col_count >= 2`). `JsRef` columns get `None` in
/// `col_stride_offsets` and are allocated as fresh empty `[]` literals to keep V8 `PACKED_ELEMENTS`.
///
/// TypedArray columns are placed in descending element-size order (`8 -> 4 -> 2 -> 1`). Because
/// every column's element size is a power of two and every preceding column has size `>=` it, each
/// column's cumulative stride offset `P_j` is a multiple of its own element size `s_j`, so `n * P_j`
/// is naturally aligned for EVERY `n >= 0` with zero padding bytes and zero runtime alignment math.
fn soa_packed_layout(layout: &SoaLayout) -> Option<(u64, Vec<Option<u64>>)> {
    let mut order: Vec<(usize, u64)> = layout
        .fields
        .iter()
        .enumerate()
        .filter_map(|(idx, f)| Some((idx, soa_scalar_bytes(f.scalar)?)))
        .collect();
    if order.len() < 2 {
        return None;
    }
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut offsets = vec![None; layout.fields.len()];
    let mut cursor = 0u64;
    for (idx, bytes) in order {
        debug_assert_eq!(cursor % bytes, 0);
        offsets[idx] = Some(cursor);
        cursor = cursor.checked_add(bytes)?;
    }
    if cursor == 0
        || !layout
            .max_elems
            .checked_mul(cursor)
            .is_some_and(|max_bytes| max_bytes <= 2_147_483_647)
    {
        return None;
    }
    Some((cursor, offsets))
}

/// Emits `{ f0: ..., f1: ... }` (packing `>= 2` TypedArray columns into one `ArrayBuffer` when
/// `cap > 0`, and ALWAYS allocating `[]` for `JsRef` columns so V8 keeps `PACKED_ELEMENTS`).
fn inline_alloc_cols_with_prelude(
    cx: &mut JsCx<'_>,
    layout: &SoaLayout,
    cap: u64,
    prelude: &mut Vec<Stmt>,
) -> Expr {
    if cap > 0 {
        if let Some((total_stride, offsets)) = soa_packed_layout(layout) {
            if let Some(total_bytes) = cap.checked_mul(total_stride) {
                let (bind_ab, ab) = cx.temp(jsast::new(
                    jsast::id("ArrayBuffer"),
                    vec![jsast::num(total_bytes as f64)],
                ));
                prelude.push(bind_ab);
                let entries = layout
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(idx, f)| {
                        let init = if let Some(stride_off) = offsets[idx] {
                            let byte_off = cap * stride_off;
                            jsast::new(
                                jsast::id(f.scalar.ta_ctor()),
                                vec![
                                    ab.clone(),
                                    jsast::num(byte_off as f64),
                                    jsast::num(cap as f64),
                                ],
                            )
                        } else {
                            jsast::array(Vec::new())
                        };
                        (f.col_name.clone(), init)
                    })
                    .collect();
                return jsast::object(entries);
            }
        }
    }
    let cap_expr = jsast::num(cap as f64);
    let entries = layout
        .fields
        .iter()
        .map(|f| {
            let init = if f.scalar.is_js_ref() {
                jsast::array(Vec::new())
            } else {
                jsast::new(jsast::id(f.scalar.ta_ctor()), vec![cap_expr.clone()])
            };
            (f.col_name.clone(), init)
        })
        .collect();
    jsast::object(entries)
}

fn col_prop(col_name: &str) -> jsast::PropName {
    jsast::PropName::from_str_checked(col_name).expect("SoA column name is never __proto__")
}

impl<'a> JsCx<'a> {
    /// Resolves `buf.<col_name>` to a preheader-hoisted SoA column temp when active, else
    /// emits `buf.<col_name>`.
    #[inline]
    pub(super) fn soa_col_expr(&self, buf: Expr, col_name: &str) -> Expr {
        self.state.loop_hoist.soa_col_expr(buf, col_name)
    }

    /// Replaces `v.buf` with a preheader-hoisted `SoaCols` temp when active, avoiding redundant
    /// per-iteration `v.buf` property reads inside loops.
    #[inline]
    pub(super) fn resolve_hoisted_soa_buf(&self, buf: Expr) -> Expr {
        if let Some(hoisted) = self.state.loop_hoist.lookup_soa_vec_buf(&buf) {
            jsast::id(hoisted.to_owned())
        } else {
            buf
        }
    }

    /// Returns the SoA layout if `ty` (after peeling) is an SoA element type.
    pub fn soa_layout(&self, ty: TypeId) -> Option<&'a SoaLayout> {
        self.plans.soa?.get(self.table, ty)
    }

    /// Returns the SoA layout if `vec_ty` is a `Vec<T, Global>` whose element `T` uses SoA.
    pub fn soa_vec_layout(&self, vec_ty: TypeId) -> Option<&'a SoaLayout> {
        let elem_ty = crate::analysis::heap::global_vec_elem_ty(self.table, vec_ty)?;
        self.soa_layout(elem_ty)
    }

    /// Returns the SoA layout if `slice_ty` is `[T]` whose element `T` uses SoA.
    pub fn soa_slice_layout(&self, slice_ty: TypeId) -> Option<&'a SoaLayout> {
        match value::kind(self.table, self.table.peeled(slice_ty)) {
            Some(TypeKind::Slice(elem)) => self.soa_layout(*elem),
            _ => None,
        }
    }

    /// Returns `(layout, len)` if `arr_ty` is a non-empty `[T; N]` array whose element `T` uses SoA.
    pub fn soa_array_layout(&self, arr_ty: TypeId) -> Option<(&'a SoaLayout, u64)> {
        match value::kind(self.table, self.table.peeled(arr_ty)) {
            Some(TypeKind::Array { element, length }) if *length > 0 => {
                Some((self.soa_layout(*element)?, *length))
            }
            _ => None,
        }
    }

    /// Whether dropping `(root, path)` targets a committed coinductively drop-free SoA type
    /// (`T`, `[T]`, `Vec<T, Global>`, or `Box<[T], Global>`).
    pub(super) fn drop_place_targets_soa(&self, root: &Root, path: &[Proj]) -> bool {
        let Some(mut cur) = self.func.root_ty(*root) else {
            return false;
        };
        for step in path {
            match step {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, cur) else {
                        return false;
                    };
                    cur = pt;
                }
                Proj::Field { ty, .. } => cur = *ty,
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    match value::kind(self.table, self.table.peeled(cur)) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            cur = *element;
                        }
                        _ => return false,
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        if self.soa_layout(cur).is_some()
            || self.soa_slice_layout(cur).is_some()
            || self.soa_vec_layout(cur).is_some()
        {
            return true;
        }
        if let Some(desc) = self.table.get(cur) {
            if desc.candidate() == RepresentationCandidate::Box
                && desc.allocator() == AllocatorIdentity::Global
            {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        if self.soa_slice_layout(inner).is_some() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Allocates a fresh zero-initialized `SoaCols` buffer of capacity `len` (`len > 0`).
    pub fn soa_alloc_cols_expr(
        &mut self,
        layout: &SoaLayout,
        len: u64,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if len <= 16 {
            inline_alloc_cols_with_prelude(self, layout, len, stmts)
        } else {
            jsast::call(
                jsast::id(layout.alloc_name.as_str()),
                vec![jsast::num(len as f64)],
            )
        }
    }

    /// Boxes a single by-value `T` expression into a 1-element `SoaCols` buffer (`{ f0: [v0], ... }`),
    /// using plain 1-element JS arrays so V8/JSC can escape-analyze them across inlined calls and
    /// `mires-jsast::sroa` can scalarize non-escaping locals with zero TypedArray allocation.
    pub fn soa_box_one_expr(
        &mut self,
        layout: &SoaLayout,
        value: Expr,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        let mut leaves = Vec::with_capacity(layout.fields.len());
        self.collect_agg_leaf_exprs(layout, &layout.root, value, false, stmts, &mut leaves);
        leaves.sort_by_key(|(col_idx, _)| *col_idx);
        let entries = leaves
            .into_iter()
            .map(|(col_idx, rhs)| {
                let f = &layout.fields[col_idx];
                // `ZeroNicheU32` columns MUST stay `Uint32Array` even for 1-element boxed stack
                // buffers so signed `i32` (`word32_of` / `v | 0`) writes coerce via `ToUint32` and
                // `decode_zero_niche_u32` (`raw || null`) never observes negative numbers.
                let col_expr = if f.scalar == SoaScalar::ZeroNicheU32 {
                    if is_pos_zero(&rhs) {
                        jsast::new(jsast::id("Uint32Array"), vec![jsast::num(1)])
                    } else {
                        jsast::new(jsast::id("Uint32Array"), vec![jsast::array(vec![rhs])])
                    }
                } else {
                    jsast::array(vec![rhs])
                };
                (f.col_name.clone(), col_expr)
            })
            .collect();
        jsast::object(entries)
    }

    /// Lowers `OpKind::Aggregate` for `[T; N]` (`N > 0`) directly into `SoaCols` with zero
    /// intermediate per-element `{ ... }` object allocations when elements are inline literals.
    /// Small stack arrays (`N <= 32`) use plain JS arrays (`PACKED_DOUBLE_ELEMENTS` /
    /// `PACKED_SMI_ELEMENTS`) so V8/JSC avoid C++ `TypedArrayConstructByArrayLike` overhead and
    /// can escape-analyze them across inlined helpers; larger arrays use packed `TypedArray`s.
    pub fn soa_array_aggregate_expr(
        &mut self,
        layout: &SoaLayout,
        len: u64,
        elems: Vec<Expr>,
    ) -> Res<Expr> {
        let n = elems.len();
        if n as u64 != len {
            return Err(decline(
                OpClass::Rvalue,
                format!("SoA array aggregate length mismatch: got {n}, expected {len}"),
            ));
        }
        let mut stmts = Vec::new();
        let mut per_col: Vec<Vec<Expr>> = (0..layout.fields.len())
            .map(|_| Vec::with_capacity(n))
            .collect();
        let later_impure: Vec<bool> = {
            let mut flags = vec![false; n];
            let mut any = false;
            for i in (0..n).rev() {
                flags[i] = any;
                if !jsast::is_droppable(&elems[i]) {
                    any = true;
                }
            }
            flags
        };
        for (i, elem) in elems.into_iter().enumerate() {
            let mut leaves = Vec::with_capacity(layout.fields.len());
            self.collect_agg_leaf_exprs(
                layout,
                &layout.root,
                elem,
                later_impure[i],
                &mut stmts,
                &mut leaves,
            );
            leaves.sort_by_key(|(col_idx, _)| *col_idx);
            if leaves.len() != layout.fields.len() {
                return Err(decline(
                    OpClass::Rvalue,
                    "SoA array element leaf count mismatch",
                ));
            }
            for (col_idx, rhs) in leaves {
                per_col[col_idx.index()].push(rhs);
            }
        }
        let buf_expr = if n <= 32 {
            let entries = layout
                .fields
                .iter()
                .zip(per_col)
                .map(|(f, vals)| {
                    // `ZeroNicheU32` columns MUST stay `Uint32Array` so signed `word32_of` /
                    // `v | 0` writes wrap mod 2^32 and `raw || null` reads stay unsigned.
                    let col_expr = if f.scalar == SoaScalar::ZeroNicheU32 {
                        if vals.iter().all(is_pos_zero) {
                            jsast::new(jsast::id("Uint32Array"), vec![jsast::num(n as f64)])
                        } else {
                            jsast::new(jsast::id("Uint32Array"), vec![jsast::array(vals)])
                        }
                    } else {
                        jsast::array(vals)
                    };
                    (f.col_name.clone(), col_expr)
                })
                .collect();
            jsast::object(entries)
        } else {
            let alloc = self.soa_alloc_cols_expr(layout, len, &mut stmts);
            let (bind_b, b) = self.temp(alloc);
            stmts.push(bind_b);
            for (f, vals) in layout.fields.iter().zip(per_col) {
                if f.scalar.is_js_ref() {
                    for rhs in vals {
                        stmts.push(jsast::expr_stmt(jsast::method_call(
                            jsast::member(b.clone(), f.col_name.clone()),
                            "push",
                            vec![rhs],
                        )));
                    }
                } else {
                    for (i, rhs) in vals.into_iter().enumerate() {
                        if is_pos_zero(&rhs) {
                            continue;
                        }
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::member(b.clone(), f.col_name.clone()),
                                jsast::num(i as f64),
                            ),
                            rhs,
                        ));
                    }
                }
            }
            b
        };
        if stmts.is_empty() {
            return Ok(buf_expr);
        }
        let mut seq = Vec::with_capacity(stmts.len() + 1);
        for stmt in stmts {
            match stmt {
                Stmt::ExprStmt(e) => seq.push(e),
                _ => {
                    return Err(decline(
                        OpClass::Rvalue,
                        "unexpected non-expr statement in SoA array aggregate",
                    ));
                }
            }
        }
        Ok(sequenced_vec(seq, buf_expr))
    }

    /// Lowers `OpKind::Repeat` for `[T; N]` (`N > 0`) directly into `SoaCols`.
    pub fn soa_array_repeat_expr(&mut self, layout: &SoaLayout, len: u64, elem: Expr) -> Res<Expr> {
        let mut stmts = Vec::new();
        let mut leaves = Vec::with_capacity(layout.fields.len());
        self.collect_agg_leaf_exprs(layout, &layout.root, elem, false, &mut stmts, &mut leaves);
        leaves.sort_by_key(|(col_idx, _)| *col_idx);
        let result = if len <= 32 {
            let entries = leaves
                .into_iter()
                .map(|(col_idx, rhs)| {
                    let f = &layout.fields[col_idx];
                    let col_expr = if f.scalar == SoaScalar::ZeroNicheU32 {
                        // `ZeroNicheU32` columns MUST stay `Uint32Array` so signed `word32_of` /
                        // `v | 0` writes wrap mod 2^32 and `raw || null` reads stay unsigned.
                        if is_pos_zero(&rhs) {
                            jsast::new(jsast::id("Uint32Array"), vec![jsast::num(len as f64)])
                        } else {
                            jsast::method_call(
                                jsast::new(jsast::id("Uint32Array"), vec![jsast::num(len as f64)]),
                                "fill",
                                vec![rhs],
                            )
                        }
                    } else if len <= 8 {
                        let v = if jsast::is_droppable(&rhs) {
                            rhs
                        } else {
                            let (bind, id) = self.temp(rhs);
                            stmts.push(bind);
                            id
                        };
                        jsast::array((0..len).map(|_| v.clone()).collect())
                    } else if f.scalar.is_js_ref() {
                        let (ba, a) = self.temp(jsast::array(Vec::new()));
                        stmts.push(ba);
                        let val = self.bind_atom(&mut stmts, rhs).into_expr();
                        let (bi, i_name) = self.temp_var(jsast::num(0));
                        let i = jsast::id(i_name.clone());
                        stmts.push(bi);
                        stmts.push(jsast::while_(
                            jsast::binary(BinOp::Lt, i, jsast::num(len as f64)),
                            vec![
                                jsast::expr_stmt(jsast::method_call(a.clone(), "push", vec![val])),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident(i_name),
                                    jsast::num(1),
                                )),
                            ],
                        ));
                        a
                    } else {
                        jsast::method_call(
                            jsast::new(jsast::id("Array"), vec![jsast::num(len as f64)]),
                            "fill",
                            vec![rhs],
                        )
                    };
                    (f.col_name.clone(), col_expr)
                })
                .collect();
            jsast::object(entries)
        } else {
            let all_zero =
                !layout.has_js_ref_cols() && leaves.iter().all(|(_, rhs)| is_pos_zero(rhs));
            let alloc = self.soa_alloc_cols_expr(layout, len, &mut stmts);
            if all_zero {
                alloc
            } else {
                let (bind_b, b) = self.temp(alloc);
                stmts.push(bind_b);
                let mut js_ref_fills = Vec::new();
                for (col_idx, rhs) in leaves {
                    let f = &layout.fields[col_idx];
                    if f.scalar.is_js_ref() {
                        let val = self.bind_atom(&mut stmts, rhs).into_expr();
                        js_ref_fills.push((f.col_name.clone(), val));
                        continue;
                    }
                    if is_pos_zero(&rhs) {
                        continue;
                    }
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        jsast::member(b.clone(), f.col_name.clone()),
                        "fill",
                        vec![rhs],
                    )));
                }
                if !js_ref_fills.is_empty() {
                    let (bi, i_name) = self.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    stmts.push(bi);
                    let mut loop_body = Vec::with_capacity(js_ref_fills.len() + 1);
                    for (col_name, val) in js_ref_fills {
                        loop_body.push(jsast::expr_stmt(jsast::method_call(
                            jsast::member(b.clone(), col_name),
                            "push",
                            vec![val],
                        )));
                    }
                    loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    stmts.push(jsast::while_(
                        jsast::binary(BinOp::Lt, i, jsast::num(len as f64)),
                        loop_body,
                    ));
                }
                b
            }
        };
        if stmts.is_empty() {
            return Ok(result);
        }
        let mut seq = Vec::with_capacity(stmts.len() + 1);
        for stmt in stmts {
            match stmt {
                Stmt::ExprStmt(e) => seq.push(e),
                _ => {
                    return Err(decline(
                        OpClass::Rvalue,
                        "unexpected non-expr statement in SoA array repeat",
                    ));
                }
            }
        }
        Ok(sequenced_vec(seq, result))
    }

    /// Lowers `NativeVecIntoBoxedSlice` for an SoA `Vec<T, Global>` directly into a fat slice
    /// `{ $b: SoaCols, $o: 0, $l: len }`, shrinking in-place only when `len < cap`.
    pub fn lower_soa_into_boxed_slice(&mut self, layout: &SoaLayout, vec_expr: Expr) -> Lowered {
        let mut setup = Vec::new();
        let v = self.bind_temp_if_needed(vec_expr, &mut setup);
        let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
        setup.push(bl);
        let cap_col = layout.cap_col_name();
        let cap_expr = jsast::member(
            jsast::member(jsast::member(v.clone(), "buf"), cap_col),
            "length",
        );
        setup.push(jsast::if_(
            jsast::binary(BinOp::Lt, l.clone(), cap_expr),
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(layout.shrink_name.as_str()),
                vec![v.clone(), l.clone()],
            ))],
        ));
        Lowered::Value(
            setup,
            ptr::fat_slice(jsast::member(v, "buf"), jsast::num(0), l),
        )
    }

    /// Emits `dst.fK.set(src.fK)` for every column of an SoA `[T; N]` array overwrite.
    pub fn soa_overwrite_cols_stmts(
        &mut self,
        layout: &SoaLayout,
        len: u64,
        dst: Expr,
        src: Expr,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let d = self.bind_temp_if_needed(dst, &mut stmts);
        let s = self.bind_temp_if_needed(src, &mut stmts);
        if len <= 8 {
            for f in &layout.fields {
                for i in 0..len {
                    let idx = jsast::num(i as f64);
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(d.clone(), f.col_name.clone()),
                            idx.clone(),
                        ),
                        jsast::index(jsast::member(s.clone(), f.col_name.clone()), idx),
                    ));
                }
            }
        } else if len <= 32 {
            let idx_name = self.alloc_temp();
            let idx = jsast::id(idx_name.clone());
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(idx_name.clone()),
                jsast::num(0.0),
            ));
            let mut body = Vec::with_capacity(layout.fields.len() + 1);
            for f in &layout.fields {
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(
                        jsast::member(d.clone(), f.col_name.clone()),
                        idx.clone(),
                    ),
                    jsast::index(jsast::member(s.clone(), f.col_name.clone()), idx.clone()),
                ));
            }
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(idx_name),
                jsast::binary(BinOp::Add, idx.clone(), jsast::num(1.0)),
            ));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, idx, jsast::num(len as f64)),
                body,
            ));
        } else {
            let mut js_ref_cols = Vec::new();
            for f in &layout.fields {
                if f.scalar.is_js_ref() {
                    js_ref_cols.push(f.col_name.clone());
                } else {
                    stmts.push(jsast::expr_stmt(jsast::method_call(
                        jsast::member(d.clone(), f.col_name.clone()),
                        "set",
                        vec![jsast::member(s.clone(), f.col_name.clone())],
                    )));
                }
            }
            if !js_ref_cols.is_empty() {
                let idx_name = self.alloc_temp();
                let idx = jsast::id(idx_name.clone());
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(idx_name.clone()),
                    jsast::num(0.0),
                ));
                let mut body = Vec::with_capacity(js_ref_cols.len() + 1);
                for col_name in js_ref_cols {
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(d.clone(), col_name.clone()),
                            idx.clone(),
                        ),
                        jsast::index(jsast::member(s.clone(), col_name), idx.clone()),
                    ));
                }
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(idx_name),
                    jsast::binary(BinOp::Add, idx.clone(), jsast::num(1.0)),
                ));
                stmts.push(jsast::while_(
                    jsast::binary(BinOp::Lt, idx, jsast::num(len as f64)),
                    body,
                ));
            }
        }
        stmts
    }

    /// Lowers a constant `ConstTree::Aggregate` of `[T; N]` (`N > 0`) into `SoaCols`.
    pub fn soa_const_array_expr(
        &mut self,
        layout: &SoaLayout,
        len: u64,
        tree: &ConstTree,
    ) -> Res<Option<Expr>> {
        let ConstTree::Aggregate(elems) = tree else {
            return Ok(None);
        };
        if elems.len() as u64 != len {
            return Ok(None);
        }
        let mut per_col: Vec<Vec<Expr>> = (0..layout.fields.len())
            .map(|_| Vec::with_capacity(elems.len()))
            .collect();
        for elem in elems {
            if !self.extract_const_soa_agg(layout, &layout.root, elem, &mut per_col)? {
                return Ok(None);
            }
        }
        let entries = layout
            .fields
            .iter()
            .zip(per_col)
            .map(|(f, vals)| {
                if f.scalar.is_js_ref() {
                    return (f.col_name.clone(), jsast::array(vals));
                }
                let all_zero = vals.iter().all(is_zero_num);
                let init = if all_zero {
                    vec![jsast::num(len as f64)]
                } else {
                    vec![jsast::array(vals)]
                };
                (
                    f.col_name.clone(),
                    jsast::new(jsast::id(f.scalar.ta_ctor()), init),
                )
            })
            .collect();
        Ok(Some(jsast::object(entries)))
    }

    fn extract_const_soa_agg(
        &mut self,
        layout: &SoaLayout,
        agg: &SoaAggregate,
        tree: &ConstTree,
        per_col: &mut [Vec<Expr>],
    ) -> Res<bool> {
        let ConstTree::Aggregate(fields) = tree else {
            return Ok(false);
        };
        for child in &agg.children {
            let Some(sub) = fields.get(child.field_idx as usize) else {
                return Ok(false);
            };
            match &child.kind {
                &SoaChildKind::Leaf { col_idx } => {
                    let f = &layout.fields[col_idx];
                    let raw = self.const_expr(sub, f.ty)?;
                    let encoded = encode_soa_col_expr(f.scalar, raw);
                    per_col[col_idx.index()].push(encoded);
                }
                SoaChildKind::Nested(nested) => {
                    if !self.extract_const_soa_agg(layout, nested, sub, per_col)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Whether `ptr` is a reference or raw pointer directly targeting an SoA element type `T`.
    pub fn is_soa_ptr(&self, ptr: ValueId) -> bool {
        self.ty_of(ptr)
            .ok()
            .and_then(|ty| value::pointee_of(self.table, ty))
            .is_some_and(|pt| self.soa_layout(pt).is_some())
    }

    /// Handles top-level `OpKind::Const` of an empty SoA `Vec<T, Global>` or empty `&[T]` slice.
    pub(super) fn soa_const_expr(&self, tree: &ConstTree, ty: TypeId) -> Res<Option<Expr>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        let peeled = self.table.peeled(ty);
        if let Some(layout) = self.soa_vec_layout(peeled) {
            return Ok(Some(empty_vec_expr(layout)));
        }
        if let Some(pointee) = value::pointee_of(self.table, peeled) {
            if let Some(layout) = self.soa_slice_layout(pointee) {
                match tree {
                    ConstTree::Slice(elems) if elems.is_empty() => {
                        return Ok(Some(empty_slice_expr(layout)));
                    }
                    ConstTree::SliceAddress { length: 0, .. } => {
                        return Ok(Some(empty_slice_expr(layout)));
                    }
                    _ => {}
                }
            }
        }
        Ok(None)
    }

    /// Unpacks an SoA slot pointer expression (`{ buf, off }`) into [`super::ptr::SlotParts`]
    /// without duplicating side effects, folding literal `{ buf, off }` objects directly.
    pub(super) fn soa_unpack_slot_expr_for_place(
        &mut self,
        pointer: Expr,
    ) -> super::ptr::SlotParts {
        let pointer = unwrap_offset_cond(pointer);
        let (pre, tail) = peel_seq(pointer);
        if let Some(slot) = parse_slot_literal(&tail).filter(|slot| slot.extras_droppable) {
            return super::ptr::SlotParts::new(
                sequenced_vec(pre, slot.buf.clone()),
                slot.off.clone(),
            );
        }
        let rebuilt = sequenced_vec(pre, tail);
        let (setup, slot) = self.reread(rebuilt, &[BUF, OFF]);
        super::ptr::SlotParts::new(
            sequenced(setup, ptr::slot_buf(slot.clone())),
            ptr::slot_off(slot),
        )
    }

    /// Unpacks an SoA slot pointer into [`super::ptr::SlotParts`] suitable for multi-column
    /// reads/writes, binding any non-trivial subexpressions into hoisted temps appended to `stmts`.
    fn soa_unpack_slot_stmts(
        &mut self,
        pointer: Expr,
        stmts: &mut Vec<Stmt>,
    ) -> super::ptr::SlotParts {
        let pointer = unwrap_offset_cond(pointer);
        let (pre, tail) = peel_seq(pointer);
        for e in pre {
            if !jsast::is_droppable(&e) {
                stmts.push(jsast::expr_stmt(e));
            }
        }
        let (b_raw, o_raw) =
            if let Some(slot) = parse_slot_literal(&tail).filter(|slot| slot.extras_droppable) {
                (slot.buf.clone(), slot.off.clone())
            } else if matches!(tail, Expr::Ident(_)) {
                (ptr::slot_buf(tail.clone()), ptr::slot_off(tail))
            } else {
                let (bind, s) = self.temp(tail);
                stmts.push(bind);
                (ptr::slot_buf(s.clone()), ptr::slot_off(s))
            };
        let b = self.bind_temp_if_needed(b_raw, stmts);
        let o = self.bind_atom(stmts, o_raw).into_expr();
        super::ptr::SlotParts::new(b, o)
    }

    /// Materializes a canonical by-value JS object or tuple from SoA columns `(buf, off)` for
    /// the root element type, evaluating `buf` and `off` at most once.
    pub fn soa_read_elem(&mut self, layout: &SoaLayout, buf: Expr, off: Expr) -> Expr {
        self.soa_read_agg(layout, &layout.root, buf, off)
    }

    /// Materializes a canonical by-value JS object or tuple for `agg` (either the root SoA
    /// element or a nested flattened sub-aggregate) from SoA columns `(buf, off)`, evaluating
    /// `buf` and `off` at most once.
    pub fn soa_read_agg(
        &mut self,
        layout: &SoaLayout,
        agg: &SoaAggregate,
        buf: Expr,
        off: Expr,
    ) -> Expr {
        let buf = self.resolve_hoisted_soa_buf(buf);
        let mut seq = Vec::new();
        let b = self.bind_atom_seq(&mut seq, buf);
        let o = self.bind_atom_seq(&mut seq, off);
        let elem = build_soa_agg_expr(&self.state.loop_hoist, layout, agg, &b, &o);
        sequenced_vec(seq, elem)
    }

    /// Extracts encoded leaf column values `(col_idx, rhs)` from `value` for an [`SoaAggregate`],
    /// recursively peeking through inline object/array literals in exact JS evaluation order so
    /// nested structs like `Token { kind, span: Span { start, end } }` allocate zero objects.
    fn collect_agg_leaf_exprs(
        &mut self,
        layout: &SoaLayout,
        agg: &SoaAggregate,
        value: Expr,
        bind_reads: bool,
        stmts: &mut Vec<Stmt>,
        out: &mut Vec<(SoaColIdx, Expr)>,
    ) {
        let (pre, value) = peel_seq(value);
        for e in pre {
            if !jsast::is_droppable(&e) {
                stmts.push(jsast::expr_stmt(e));
            }
        }
        match agg.kind {
            SoaAggregateKind::Struct => {
                if let Expr::Object(ref entries) = value {
                    let key_to_child: HashMap<&str, usize> = agg
                        .children
                        .iter()
                        .enumerate()
                        .filter_map(|(i, c)| Some((c.key.struct_prop()?, i)))
                        .collect();
                    let mut seen: BTreeSet<&str> = BTreeSet::new();
                    let can_peek = entries.iter().all(|(k, v)| {
                        if key_to_child.contains_key(k.as_str()) {
                            seen.insert(k.as_str())
                        } else {
                            jsast::is_droppable(v)
                        }
                    }) && seen.len() == agg.children.len();
                    if can_peek {
                        let Expr::Object(entries) = value else {
                            unreachable!()
                        };
                        let len = entries.len();
                        let later_impure: Vec<bool> = {
                            let mut flags = vec![false; len];
                            let mut any = bind_reads;
                            for i in (0..len).rev() {
                                flags[i] = any;
                                if !jsast::is_droppable(&entries[i].1) {
                                    any = true;
                                }
                            }
                            flags
                        };
                        for (idx, (k, v)) in entries.into_iter().enumerate() {
                            let Some(&ci) = key_to_child.get(k.as_str()) else {
                                continue;
                            };
                            let child = &agg.children[ci];
                            match &child.kind {
                                &SoaChildKind::Leaf { col_idx } => {
                                    let atom = if later_impure[idx] && matches!(v, Expr::Ident(_)) {
                                        let (bind, id) = self.temp(v);
                                        stmts.push(bind);
                                        id
                                    } else {
                                        self.bind_atom(stmts, v).into_expr()
                                    };
                                    let rhs =
                                        encode_soa_col_expr(layout.fields[col_idx].scalar, atom);
                                    out.push((col_idx, rhs));
                                }
                                SoaChildKind::Nested(sub) => {
                                    self.collect_agg_leaf_exprs(
                                        layout,
                                        sub,
                                        v,
                                        later_impure[idx],
                                        stmts,
                                        out,
                                    );
                                }
                            }
                        }
                        return;
                    }
                }
            }
            SoaAggregateKind::Tuple { total_fields } => {
                if let Expr::Array(ref items) = value {
                    if items.len() == total_fields && !items.iter().any(jsast::ArgOrElem::is_spread)
                    {
                        let Expr::Array(items) = value else {
                            unreachable!()
                        };
                        let len = items.len();
                        let later_impure: Vec<bool> = {
                            let mut flags = vec![false; len];
                            let mut any = bind_reads;
                            for i in (0..len).rev() {
                                flags[i] = any;
                                if !jsast::is_droppable(items[i].expr()) {
                                    any = true;
                                }
                            }
                            flags
                        };
                        for (fi, item) in items.into_iter().enumerate() {
                            let item = item.into_expr();
                            if let Some(child) = agg.child(fi as u32) {
                                match &child.kind {
                                    &SoaChildKind::Leaf { col_idx } => {
                                        let atom =
                                            if later_impure[fi] && matches!(item, Expr::Ident(_)) {
                                                let (bind, id) = self.temp(item);
                                                stmts.push(bind);
                                                id
                                            } else {
                                                self.bind_atom(stmts, item).into_expr()
                                            };
                                        let rhs = encode_soa_col_expr(
                                            layout.fields[col_idx].scalar,
                                            atom,
                                        );
                                        out.push((col_idx, rhs));
                                    }
                                    SoaChildKind::Nested(sub) => {
                                        self.collect_agg_leaf_exprs(
                                            layout,
                                            sub,
                                            item,
                                            later_impure[fi],
                                            stmts,
                                            out,
                                        );
                                    }
                                }
                            } else if !jsast::is_droppable(&item) {
                                stmts.push(jsast::expr_stmt(item));
                            }
                        }
                        return;
                    }
                }
            }
        }

        // General case: evaluate `value` once and scatter its fields recursively.
        let v = self.bind_atom(stmts, value);
        for child in &agg.children {
            let raw = match &child.key {
                SoaFieldKey::TuplePos(pos) => jsast::index(v.to_expr(), jsast::num(*pos as f64)),
                SoaFieldKey::StructProp(prop) => jsast::member(v.to_expr(), prop.clone()),
            };
            match &child.kind {
                &SoaChildKind::Leaf { col_idx } => {
                    let val = if bind_reads {
                        let (bind, id) = self.temp(raw);
                        stmts.push(bind);
                        id
                    } else {
                        raw
                    };
                    let rhs = encode_soa_col_expr(layout.fields[col_idx].scalar, val);
                    out.push((col_idx, rhs));
                }
                SoaChildKind::Nested(sub) => {
                    self.collect_agg_leaf_exprs(layout, sub, raw, bind_reads, stmts, out);
                }
            }
        }
    }

    /// Stores a by-value `T` expression into SoA columns `(buf, off)`, peeking through object or
    /// array literals to emit direct column stores with zero intermediate JS object allocation.
    pub fn soa_write_elem(
        &mut self,
        layout: &SoaLayout,
        buf: Expr,
        off: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        self.soa_write_agg_maybe_uninit(layout, &layout.root, buf, off, value, false)
    }

    /// Like [`Self::soa_write_elem`], guarding non-literal runtime values against `undefined` when
    /// storing through a transparent union such as `MaybeUninit<T>`.
    pub fn soa_write_elem_maybe_uninit(
        &mut self,
        layout: &SoaLayout,
        buf: Expr,
        off: Expr,
        value: Expr,
        maybe_uninit: bool,
    ) -> Res<Vec<Stmt>> {
        self.soa_write_agg_maybe_uninit(layout, &layout.root, buf, off, value, maybe_uninit)
    }

    /// Stores a by-value aggregate expression for `agg` (either the root SoA element or a nested
    /// flattened sub-aggregate) into its SoA leaf columns at `(buf, off)`.
    pub fn soa_write_agg(
        &mut self,
        layout: &SoaLayout,
        agg: &SoaAggregate,
        buf: Expr,
        off: Expr,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        self.soa_write_agg_maybe_uninit(layout, agg, buf, off, value, false)
    }

    pub fn soa_write_agg_maybe_uninit(
        &mut self,
        layout: &SoaLayout,
        agg: &SoaAggregate,
        buf: Expr,
        off: Expr,
        value: Expr,
        maybe_uninit: bool,
    ) -> Res<Vec<Stmt>> {
        let is_undef_lit = matches!(&value, Expr::Ident(s) if s == "undefined")
            || matches!(
                &value,
                Expr::Unary(jsast::UnOp::Void, arg) if jsast::is_droppable(arg)
            );
        if is_undef_lit {
            let mut stmts = Vec::new();
            if !jsast::is_droppable(&buf) {
                stmts.push(jsast::expr_stmt(buf));
            }
            if !jsast::is_droppable(&off) {
                stmts.push(jsast::expr_stmt(off));
            }
            return Ok(stmts);
        }
        let buf = self.resolve_hoisted_soa_buf(buf);
        let mut stmts = Vec::new();
        let b = self.bind_temp_if_needed(buf, &mut stmts);
        let o = self.bind_atom(&mut stmts, off);
        if maybe_uninit && !matches!(&value, Expr::Object(_) | Expr::Array(_)) {
            let v = self.bind_atom(&mut stmts, value);
            let mut inner = Vec::new();
            let mut leaves = Vec::with_capacity(layout.fields.len());
            self.collect_agg_leaf_exprs(layout, agg, v.to_expr(), false, &mut inner, &mut leaves);
            leaves.sort_by_key(|(col_idx, _)| *col_idx);
            for (col_idx, rhs) in leaves {
                let col_name = layout.fields[col_idx].col_name.clone();
                let col_expr = self.soa_col_expr(b.clone(), &col_name);
                inner.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(col_expr, o.to_expr()),
                    rhs,
                ));
            }
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, v.into_expr(), jsast::undefined()),
                inner,
            ));
            return Ok(stmts);
        }
        let mut leaves = Vec::with_capacity(layout.fields.len());
        self.collect_agg_leaf_exprs(layout, agg, value, false, &mut stmts, &mut leaves);
        leaves.sort_by_key(|(col_idx, _)| *col_idx);
        for (col_idx, rhs) in leaves {
            let col_name = layout.fields[col_idx].col_name.clone();
            let col_expr = self.soa_col_expr(b.clone(), &col_name);
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::index(col_expr, o.to_expr()),
                rhs,
            ));
        }
        Ok(stmts)
    }

    /// Reads an entire SoA element through a raw pointer `{ buf, off }`.
    pub fn soa_deref_read(&mut self, layout: &SoaLayout, pointer: Expr) -> Expr {
        let super::ptr::SlotParts { buf, off } = self.soa_unpack_slot_expr_for_place(pointer);
        self.soa_read_elem(layout, buf, off)
    }

    /// Writes an entire SoA element through a raw pointer `{ buf, off }`, guarding runtime
    /// `undefined` when storing through a transparent union such as `MaybeUninit<T>`.
    pub fn soa_deref_write_maybe_uninit(
        &mut self,
        layout: &SoaLayout,
        pointer: Expr,
        value: Expr,
        maybe_uninit: bool,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let super::ptr::SlotParts { buf, off } = self.soa_unpack_slot_stmts(pointer, &mut stmts);
        stmts.extend(self.soa_write_elem_maybe_uninit(layout, buf, off, value, maybe_uninit)?);
        Ok(stmts)
    }

    /// Lowers `ptr::copy` / `ptr::copy_nonoverlapping` on an SoA element type `T`.
    pub fn soa_ptr_copy(
        &mut self,
        layout: &SoaLayout,
        dst: Expr,
        src: Expr,
        count: Expr,
        count_is_one: bool,
    ) -> Vec<Stmt> {
        if is_zero_num(&count) {
            let mut out = Vec::new();
            for e in [dst, src, count] {
                if !jsast::is_droppable(&e) {
                    out.push(jsast::expr_stmt(e));
                }
            }
            return out;
        }
        if count_is_one || count == jsast::num(1) {
            let mut stmts = Vec::new();
            let super::ptr::SlotParts { buf: db, off: doff } =
                self.soa_unpack_slot_stmts(dst, &mut stmts);
            let super::ptr::SlotParts { buf: sb, off: soff } =
                self.soa_unpack_slot_stmts(src, &mut stmts);
            // Copy each column directly (each column is an independent primitive TypedArray, so
            // column-by-column reads/writes are safe even when `dst === src`!).
            for f in &layout.fields {
                let d_col = self.soa_col_expr(db.clone(), &f.col_name);
                let s_col = self.soa_col_expr(sb.clone(), &f.col_name);
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(d_col, doff.clone()),
                    jsast::index(s_col, soff.clone()),
                ));
            }
            return stmts;
        }
        vec![jsast::expr_stmt(jsast::call(
            jsast::id(layout.copy_name.as_str()),
            vec![dst, src, count],
        ))]
    }

    /// Lowers SoA-specific intrinsics (`slice_get_unchecked`, `typed_swap_nonoverlapping`,
    /// `copy`, `copy_nonoverlapping`, and volatile copies) BEFORE read-only `intrinsics::lower`.
    pub(super) fn lower_soa_intrinsic(
        &mut self,
        op: &Op,
        name_id: StrId,
        _types: &[TypeId],
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        let Some(name) = self.interns.str(name_id) else {
            return Ok(None);
        };
        let layout = match name {
            "slice_get_unchecked" => {
                let [slice_v, _] = args else {
                    return Ok(None);
                };
                let slice_ty = self.ty_of(*slice_v)?;
                let Some(pointee) = value::pointee_of(self.table, slice_ty) else {
                    return Ok(None);
                };
                let Some(layout) = self.soa_slice_layout(pointee) else {
                    return Ok(None);
                };
                layout
            }
            "typed_swap_nonoverlapping" => {
                let [a_v, _] = args else {
                    return Ok(None);
                };
                let a_ty = self.ty_of(*a_v)?;
                let Some(pointee) = value::pointee_of(self.table, a_ty) else {
                    return Ok(None);
                };
                let Some(layout) = self.soa_layout(pointee) else {
                    return Ok(None);
                };
                layout
            }
            "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory" => {
                let volatile = matches!(
                    name,
                    "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory"
                );
                let src_idx = usize::from(volatile);
                if args.len() < 3 {
                    return Ok(None);
                }
                let src_ty = self.ty_of(args[src_idx])?;
                let Some(pointee) = value::pointee_of(self.table, src_ty) else {
                    return Ok(None);
                };
                let Some(layout) = self.soa_layout(pointee) else {
                    return Ok(None);
                };
                layout
            }
            _ => return Ok(None),
        };
        self.lower_soa_intrinsic_with_layout(op, layout, name, args)
    }

    /// Lowers a committed SoA intrinsic directly from a pre-resolved [`SoaLayout`] with zero
    /// `SoaPlan`/`VecRepr` re-queries.
    pub(super) fn lower_soa_intrinsic_with_layout(
        &mut self,
        op: &Op,
        layout: &SoaLayout,
        name: &str,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match name {
            "slice_get_unchecked" => {
                let [slice_v, idx_v] = args else {
                    return Ok(None);
                };
                let super::ptr::SlotParts { buf, off } =
                    if let Some((hb, ho)) = self.state.loop_hoist.slice_buf_off(*slice_v) {
                        super::ptr::SlotParts::new(hb, ho)
                    } else {
                        let slice_expr = self.expr_of(*slice_v)?;
                        self.soa_unpack_slot_expr_for_place(slice_expr)
                    };
                let idx_expr = self.expr_of(*idx_v)?;
                let total_off = if is_zero_num(&off) {
                    idx_expr
                } else {
                    place::offset(off, idx_expr)
                };
                Ok(Some(Lowered::value(ptr::slot(buf, total_off))))
            }
            "typed_swap_nonoverlapping" => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let mut stmts = Vec::new();
                let a_expr = self.expr_of(*a_v)?;
                let super::ptr::SlotParts { buf: ab, off: ao } =
                    self.soa_unpack_slot_stmts(a_expr, &mut stmts);
                let b_expr = self.expr_of(*b_v)?;
                let super::ptr::SlotParts { buf: bb, off: bo } =
                    self.soa_unpack_slot_stmts(b_expr, &mut stmts);
                let tmp_name = self.alloc_temp();
                let tmp = jsast::id(tmp_name.clone());
                for f in &layout.fields {
                    let a_col = self.soa_col_expr(ab.clone(), &f.col_name);
                    let b_col = self.soa_col_expr(bb.clone(), &f.col_name);
                    let a_elem = jsast::index(a_col.clone(), ao.clone());
                    let b_elem = jsast::index(b_col.clone(), bo.clone());
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(tmp_name.clone()),
                        a_elem,
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(a_col, ao.clone()),
                        b_elem,
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(b_col, bo.clone()),
                        tmp.clone(),
                    ));
                }
                Ok(Some(Lowered::Done(stmts)))
            }
            "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory" => {
                let volatile = matches!(
                    name,
                    "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory"
                );
                if args.len() < 3 {
                    return Ok(None);
                }
                let _ = op;
                let count_is_one = self.def_of(args[2]).is_some_and(|def| {
                    matches!(def.kind, OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                });
                // Evaluate arguments in Rust source order (`args[0]`, `args[1]`, `args[2]`).
                let a0 = self.expr_of(args[0])?;
                let a1 = self.expr_of(args[1])?;
                let count = self.expr_of(args[2])?;
                let (src, dst) = if volatile { (a1, a0) } else { (a0, a1) };
                Ok(Some(Lowered::Done(self.soa_ptr_copy(
                    layout,
                    dst,
                    src,
                    count,
                    count_is_one,
                ))))
            }
            _ => Ok(None),
        }
    }

    /// Lowers `core::slice::reverse` / `revswap` on SoA slices via direct per-column swaps.
    pub(super) fn lower_soa_slice_reverse(
        &mut self,
        is_reverse: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        let table = self.table;
        let layout = if is_reverse {
            let [slice_v] = args else {
                return Ok(None);
            };
            let slice_ty = table.peeled(self.ty_of(*slice_v)?);
            let Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) = value::kind(table, slice_ty)
            else {
                return Ok(None);
            };
            let Some(layout) = self.soa_slice_layout(*pointee) else {
                return Ok(None);
            };
            layout
        } else {
            let [a_v, b_v, _] = args else {
                return Ok(None);
            };
            let (
                Some(TypeKind::RawPointer {
                    pointee: elem_a,
                    mutable: true,
                }),
                Some(TypeKind::RawPointer {
                    pointee: elem_b,
                    mutable: true,
                }),
            ) = (
                value::kind(table, table.peeled(self.ty_of(*a_v)?)),
                value::kind(table, table.peeled(self.ty_of(*b_v)?)),
            )
            else {
                return Ok(None);
            };
            if table.peeled(*elem_a) != table.peeled(*elem_b) {
                return Ok(None);
            }
            let Some(layout) = self.soa_layout(*elem_a) else {
                return Ok(None);
            };
            layout
        };
        self.lower_soa_slice_reverse_with_layout(layout, is_reverse, args)
    }

    /// Lowers committed `core::slice::reverse` / `revswap` directly from a pre-resolved
    /// [`SoaLayout`] with zero `SoaPlan`/`VecRepr` re-queries.
    pub(super) fn lower_soa_slice_reverse_with_layout(
        &mut self,
        layout: &SoaLayout,
        is_reverse: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if is_reverse {
            let [slice_v] = args else {
                return Ok(None);
            };
            let slice_expr = self.expr_of(*slice_v)?;
            let mut setup = Vec::new();
            let (buf_raw, off_raw, len_raw) = if let Some(slice) = parse_slice_literal(&slice_expr)
            {
                (slice.buf.clone(), slice.off.clone(), slice.len.clone())
            } else if matches!(slice_expr, Expr::Ident(_)) {
                (
                    ptr::slot_buf(slice_expr.clone()),
                    ptr::slot_off(slice_expr.clone()),
                    ptr::slot_len(slice_expr),
                )
            } else {
                let (bs, s) = self.temp(slice_expr);
                setup.push(bs);
                (
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                )
            };
            let b = self.bind_temp_if_needed(buf_raw, &mut setup);
            let off_is_zero = is_zero_num(&off_raw);
            let (bl, l_name) = self.temp_var(off_raw);
            let l = jsast::id(l_name.clone());
            setup.push(bl);
            let r_init = if off_is_zero {
                jsast::binary(BinOp::Sub, len_raw, jsast::num(1))
            } else {
                jsast::binary(
                    BinOp::Sub,
                    jsast::binary(BinOp::Add, l.clone(), len_raw),
                    jsast::num(1),
                )
            };
            let (br, r_name) = self.temp_var(r_init);
            let r = jsast::id(r_name.clone());
            setup.push(br);
            let tmp_name = self.alloc_temp();
            let tmp = jsast::id(tmp_name.clone());
            let mut body = Vec::with_capacity(layout.fields.len() * 3 + 2);
            for f in &layout.fields {
                let col = jsast::member(b.clone(), f.col_name.clone());
                let cl = jsast::index(col.clone(), l.clone());
                let cr = jsast::index(col.clone(), r.clone());
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp_name.clone()),
                    cl,
                ));
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(col.clone(), l.clone()),
                    cr,
                ));
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(col, r.clone()),
                    tmp.clone(),
                ));
            }
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::ident(l_name),
                jsast::num(1),
            )));
            body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Sub,
                jsast::AssignTarget::ident(r_name),
                jsast::num(1),
            )));
            setup.push(jsast::while_(jsast::binary(BinOp::Lt, l, r), body));
            return Ok(Some(Lowered::Done(setup)));
        }

        // `core::slice::reverse::revswap::<T>(a: *mut T, b: *mut T, n: usize)`
        let [a_v, b_v, n_v] = args else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let a_expr = self.expr_of(*a_v)?;
        let super::ptr::SlotParts { buf: ab, off: ao } =
            self.soa_unpack_slot_stmts(a_expr, &mut setup);
        let b_expr = self.expr_of(*b_v)?;
        let super::ptr::SlotParts { buf: bb, off: bo } =
            self.soa_unpack_slot_stmts(b_expr, &mut setup);
        let n_expr = self.expr_of(*n_v)?;
        let n = if matches!(n_expr, Expr::Ident(_) | Expr::Num(_)) {
            n_expr
        } else {
            let (bn, id) = self.temp(n_expr);
            setup.push(bn);
            id
        };
        let (bl, l_name) = self.temp_var(ao);
        let l = jsast::id(l_name.clone());
        setup.push(bl);
        let (bend, end) = self.temp(jsast::binary(BinOp::Add, l.clone(), n.clone()));
        setup.push(bend);
        let (br, r_name) = self.temp_var(jsast::binary(
            BinOp::Sub,
            jsast::binary(BinOp::Add, bo, n),
            jsast::num(1),
        ));
        let r = jsast::id(r_name.clone());
        setup.push(br);
        let tmp_name = self.alloc_temp();
        let tmp = jsast::id(tmp_name.clone());
        let mut body = Vec::with_capacity(layout.fields.len() * 3 + 2);
        for f in &layout.fields {
            let a_col = jsast::member(ab.clone(), f.col_name.clone());
            let b_col = jsast::member(bb.clone(), f.col_name.clone());
            let al = jsast::index(a_col.clone(), l.clone());
            let br_elem = jsast::index(b_col.clone(), r.clone());
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(tmp_name.clone()),
                al,
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(a_col, l.clone()),
                br_elem,
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(b_col, r.clone()),
                tmp.clone(),
            ));
        }
        body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::ident(l_name),
            jsast::num(1),
        )));
        body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            jsast::AssignTarget::ident(r_name),
            jsast::num(1),
        )));
        setup.push(jsast::while_(jsast::binary(BinOp::Lt, l, end), body));
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers `Vec::resize(&mut self, new_len, value)` on an SoA `Vec<T, Global>` directly to
    /// reserve + per-column fills (and packed-push / GC-clearing truncation for `JsRef` columns).
    pub(super) fn lower_soa_vec_resize(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [v_v, _, _] = args else {
            return Ok(None);
        };
        let arg_ty = self.ty_of(*v_v)?;
        let Some(vec_ty) = value::pointee_of(self.table, arg_ty) else {
            return Ok(None);
        };
        let Some(layout) = self.soa_vec_layout(vec_ty) else {
            return Ok(None);
        };
        self.lower_soa_vec_resize_with_layout(layout, args)
    }

    /// Lowers committed `Vec::resize` directly from a pre-resolved [`SoaLayout`] with zero
    /// `SoaPlan`/`VecRepr` re-queries.
    pub(super) fn lower_soa_vec_resize_with_layout(
        &mut self,
        layout: &SoaLayout,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, new_len_v, val_v] = args else {
            return Ok(None);
        };
        if !layout.supports_soa_vec_resize(self.table) {
            return Ok(None);
        }

        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let new_len_expr = self.expr_of(*new_len_v)?;
        let nl = self.bind_atom(&mut setup, new_len_expr).into_expr();
        let val_expr = self.expr_of(*val_v)?;

        // Extract field fill values before mutating `v` (peeking through nested literals).
        let mut leaf_pairs: Vec<(SoaColIdx, Expr)> = Vec::with_capacity(layout.fields.len());
        self.collect_agg_leaf_exprs(
            layout,
            &layout.root,
            val_expr,
            false,
            &mut setup,
            &mut leaf_pairs,
        );
        leaf_pairs.sort_by_key(|(col_idx, _)| *col_idx);
        let fill_vals: Vec<Expr> = leaf_pairs.into_iter().map(|(_, fv)| fv).collect();

        let (b_ol, ol) = self.temp(jsast::member(v.clone(), "len"));
        setup.push(b_ol);
        let cap_col = layout.cap_col_name();
        let mut grow_body = Vec::with_capacity(layout.fields.len() + 4);
        grow_body.push(jsast::if_(
            jsast::binary(
                BinOp::Gt,
                nl.clone(),
                jsast::member(
                    jsast::member(jsast::member(v.clone(), "buf"), cap_col),
                    "length",
                ),
            ),
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(layout.reserve_name.as_str()),
                vec![
                    v.clone(),
                    ol.clone(),
                    jsast::binary(BinOp::Sub, nl.clone(), ol.clone()),
                    Expr::Bool(false),
                ],
            ))],
        ));
        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
        grow_body.push(bb);
        let mut js_ref_fills = Vec::new();
        for (f, fv) in layout.fields.iter().zip(fill_vals) {
            if f.scalar.is_js_ref() {
                let atom = self.bind_atom(&mut grow_body, fv).into_expr();
                js_ref_fills.push((f.col_name.clone(), atom));
            } else {
                grow_body.push(jsast::expr_stmt(jsast::method_call(
                    jsast::member(b.clone(), f.col_name.clone()),
                    "fill",
                    vec![fv, ol.clone(), nl.clone()],
                )));
            }
        }
        if !js_ref_fills.is_empty() {
            let (bi, i_name) = self.temp_var(ol.clone());
            let i = jsast::id(i_name.clone());
            grow_body.push(bi);
            let mut loop_body = Vec::with_capacity(js_ref_fills.len() + 1);
            for (col_name, val) in js_ref_fills {
                let col = jsast::member(b.clone(), col_name);
                loop_body.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        i.clone(),
                        jsast::member(col.clone(), "length"),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        col.clone(),
                        "push",
                        vec![val.clone()],
                    ))],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::index(col, i.clone()),
                        val,
                    )],
                ));
            }
            loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::ident(i_name),
                jsast::num(1),
            )));
            grow_body.push(jsast::while_(
                jsast::binary(BinOp::Lt, i, nl.clone()),
                loop_body,
            ));
        }

        if layout.has_js_ref_cols() {
            let mut shrink_inner = Vec::new();
            let (bsb, sb) = self.temp(jsast::member(v.clone(), "buf"));
            shrink_inner.push(bsb);
            for f in &layout.fields {
                if f.scalar.is_js_ref() {
                    let col = jsast::member(sb.clone(), f.col_name.clone());
                    shrink_inner.push(jsast::if_(
                        jsast::binary(BinOp::Gt, jsast::member(col.clone(), "length"), nl.clone()),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(col, "length"),
                            nl.clone(),
                        )],
                    ));
                }
            }
            setup.push(jsast::if_else(
                jsast::binary(BinOp::Gt, nl.clone(), ol.clone()),
                grow_body,
                vec![jsast::if_(
                    jsast::binary(BinOp::Lt, nl.clone(), ol.clone()),
                    shrink_inner,
                )],
            ));
        } else {
            setup.push(jsast::if_(
                jsast::binary(BinOp::Gt, nl.clone(), ol.clone()),
                grow_body,
            ));
        }
        setup.push(jsast::assign_stmt(
            jsast::AssignTarget::member(v.clone(), "len"),
            nl.clone(),
        ));
        if dynamic_witness::enabled() {
            if layout.has_js_ref_cols() {
                if let (Some(exact_chk), Some(loose_chk)) = (
                    emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        true,
                        "SoA Vec resize shrink post-invariant violated",
                    ),
                    emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        false,
                        "SoA Vec resize post-invariant violated",
                    ),
                ) {
                    setup.push(jsast::if_else(
                        jsast::binary(BinOp::Lt, nl, ol),
                        vec![exact_chk],
                        vec![loose_chk],
                    ));
                }
            } else if let Some(chk) = emit_soa_vec_invariant_check(
                layout,
                &v,
                false,
                "SoA Vec resize post-invariant violated",
            ) {
                setup.push(chk);
            }
        }
        Ok(Some(Lowered::Done(setup)))
    }

    pub(super) fn lower_soa_vec_method_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        if !matches!(
            operation,
            StandardOperation::VecClear
                | StandardOperation::VecTruncate
                | StandardOperation::VecSwapRemove
        ) {
            return Ok(None);
        }
        let Some(&v_v) = args.first() else {
            return Ok(None);
        };
        let arg_ty = self.ty_of(v_v)?;
        let Some(vec_ty) = value::pointee_of(self.table, arg_ty) else {
            return Ok(None);
        };
        let Some(layout) = self.soa_vec_layout(vec_ty) else {
            return Ok(None);
        };
        self.lower_soa_vec_method_with_layout(op, layout, operation, args)
    }

    /// Lowers committed SoA `Vec::{clear, truncate, swap_remove}` directly from a pre-resolved
    /// [`SoaLayout`] with zero `SoaPlan`/`VecRepr` re-queries.
    pub(super) fn lower_soa_vec_method_with_layout(
        &mut self,
        op: &Op,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(&v_v) = args.first() else {
            return Ok(None);
        };
        match operation {
            StandardOperation::VecClear => {
                if args.len() != 1 {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_expr = self.expr_of(v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                if layout.has_js_ref_cols() {
                    let mut body = Vec::new();
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    body.push(bb);
                    for f in &layout.fields {
                        if f.scalar.is_js_ref() {
                            body.push(jsast::assign_stmt(
                                jsast::AssignTarget::member(
                                    jsast::member(b.clone(), f.col_name.clone()),
                                    "length",
                                ),
                                jsast::num(0),
                            ));
                        }
                    }
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::num(0),
                    ));
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        true,
                        "SoA Vec clear post-invariant violated",
                    ) {
                        body.push(chk);
                    }
                    setup.push(jsast::if_(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(v.clone(), "len"),
                            jsast::num(0),
                        ),
                        body,
                    ));
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        false,
                        "SoA Vec clear post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                } else {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v.clone(), "len"),
                        jsast::num(0),
                    ));
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        true,
                        "SoA Vec clear post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecTruncate => {
                let [_, n_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let v_expr = self.expr_of(v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let n_expr = self.expr_of(*n_v)?;
                let n = self.bind_atom(&mut setup, n_expr).into_expr();
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                let mut body = Vec::new();
                if layout.has_js_ref_cols() {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    body.push(bb);
                    for f in &layout.fields {
                        if f.scalar.is_js_ref() {
                            let col = jsast::member(b.clone(), f.col_name.clone());
                            body.push(jsast::if_(
                                jsast::binary(
                                    BinOp::Gt,
                                    jsast::member(col.clone(), "length"),
                                    n.clone(),
                                ),
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::member(col, "length"),
                                    n.clone(),
                                )],
                            ));
                        }
                    }
                }
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    n.clone(),
                ));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    true,
                    "SoA Vec truncate post-invariant violated",
                ) {
                    body.push(chk);
                }
                setup.push(jsast::if_(jsast::binary(BinOp::Lt, n, l), body));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec truncate post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecSwapRemove => {
                let [_, idx_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let v_expr = self.expr_of(v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let idx_expr = self.expr_of(*idx_v)?;
                let idx = self.bind_atom(&mut setup, idx_expr).into_expr();
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                let oob_msg = jsast::binary(
                    BinOp::Add,
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(
                            BinOp::Add,
                            jsast::binary(
                                BinOp::Add,
                                jsast::string("swap_remove index (is "),
                                idx.clone(),
                            ),
                            jsast::string(") should be < len (is "),
                        ),
                        l.clone(),
                    ),
                    jsast::string(")"),
                );
                let oob_stmt = self.vec_oob_panic_stmt(op, idx.clone(), l.clone(), oob_msg)?;
                setup.push(jsast::if_(
                    jsast::binary(BinOp::Ge, idx.clone(), l.clone()),
                    vec![oob_stmt],
                ));
                let (bnl, nl) = self.temp(jsast::binary(BinOp::Sub, l.clone(), jsast::num(1)));
                setup.push(bnl);
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let elem_expr = self.soa_read_elem(layout, b.clone(), idx.clone());
                let (be, elem) = self.temp(elem_expr);
                setup.push(be);
                let mut move_last = Vec::with_capacity(layout.fields.len());
                for f in &layout.fields {
                    let col = jsast::member(b.clone(), f.col_name.clone());
                    move_last.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(col.clone(), idx.clone()),
                        jsast::index(col, nl.clone()),
                    ));
                }
                setup.push(jsast::if_(
                    jsast::binary(BinOp::Lt, idx, nl.clone()),
                    move_last,
                ));
                for f in &layout.fields {
                    if f.scalar.is_js_ref() {
                        let col = jsast::member(b.clone(), f.col_name.clone());
                        setup.push(jsast::if_else(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(col.clone(), "length"),
                                l.clone(),
                            ),
                            vec![jsast::expr_stmt(jsast::method_call(
                                col.clone(),
                                "pop",
                                Vec::new(),
                            ))],
                            vec![jsast::if_(
                                jsast::binary(
                                    BinOp::Gt,
                                    jsast::member(col.clone(), "length"),
                                    nl.clone(),
                                ),
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::member(col, "length"),
                                    nl.clone(),
                                )],
                            )],
                        ));
                    }
                }
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    nl,
                ));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    true,
                    "SoA Vec swap_remove post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Value(setup, elem)))
            }
            _ => Ok(None),
        }
    }

    /// Lowers universal flat `Vec<T, Global>` hooks for an SoA element type `T`.
    pub(super) fn lower_soa_vec_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        let Some(vec_ty) = super::call::resolve_vec_call_target(self, op, operation, args)? else {
            return Ok(None);
        };
        let Some(layout) = self.soa_vec_layout(vec_ty) else {
            return Ok(None);
        };
        self.lower_soa_vec_call_with_layout(op, layout, operation, args)
    }

    /// Lowers committed universal SoA `Vec<T, Global>` hooks directly from a pre-resolved
    /// [`SoaLayout`] with zero `SoaPlan`/`VecRepr` re-queries.
    pub(super) fn lower_soa_vec_call_with_layout(
        &mut self,
        op: &Op,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecNew
            | StandardOperation::NativeVecWithCapacity
            | StandardOperation::NativeVecFromElemZeroed
            | StandardOperation::NativeVecFromArray => {
                self.lower_soa_vec_construct(layout, operation, args)
            }
            StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::VecAsSlice => {
                self.lower_soa_vec_index_slice(layout, operation, args)
            }
            StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecTryShrinkTo
            | StandardOperation::NativeVecGrowOne => {
                self.lower_soa_vec_grow_reserve(layout, operation, args)
            }
            StandardOperation::NativeVecPush
            | StandardOperation::NativeVecPushMut
            | StandardOperation::NativeVecPop => {
                self.lower_soa_vec_push_pop(op, layout, operation, args)
            }
            StandardOperation::NativeVecIntoBoxedSlice => {
                let [vec_v] = args else {
                    return Ok(None);
                };
                let vec_expr = self.expr_of(*vec_v)?;
                Ok(Some(self.lower_soa_into_boxed_slice(layout, vec_expr)))
            }
            _ => Err(decline(
                OpClass::Call,
                format!("unsupported NativeVec operation `{operation:?}` on SoA Vec"),
            )),
        }
    }

    fn soa_const_u128(&self, v: ValueId) -> Option<u128> {
        match self.def_of(v).map(|d| &d.kind) {
            Some(OpKind::Const(ConstTree::Scalar { bits, .. })) => Some(*bits),
            _ => None,
        }
    }

    fn lower_soa_vec_construct(
        &mut self,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecNew => Ok(Some(Lowered::value(empty_vec_expr(layout)))),
            StandardOperation::NativeVecWithCapacity => {
                let [cap_v] = args else {
                    return Ok(None);
                };
                if let Some(c) = self.soa_const_u128(*cap_v) {
                    if c == 0 {
                        return Ok(Some(Lowered::value(empty_vec_expr(layout))));
                    }
                    if c <= u128::from(layout.max_elems) && layout.fields.len() <= 4 {
                        let mut prelude = Vec::new();
                        let buf =
                            inline_alloc_cols_with_prelude(self, layout, c as u64, &mut prelude);
                        return Ok(Some(Lowered::Value(
                            prelude,
                            jsast::object_of(vec![("buf", buf), ("len", jsast::num(0))]),
                        )));
                    }
                }
                let cap = self.expr_of(*cap_v)?;
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    (
                        "buf",
                        jsast::call(jsast::id(layout.alloc_name.as_str()), vec![cap]),
                    ),
                    ("len", jsast::num(0)),
                ]))))
            }
            StandardOperation::NativeVecFromElemZeroed => {
                let [n_v] = args else {
                    return Ok(None);
                };
                if let Some(c) = self.soa_const_u128(*n_v) {
                    if c == 0 {
                        return Ok(Some(Lowered::value(empty_vec_expr(layout))));
                    }
                    if c <= u128::from(layout.max_elems) && (!layout.has_js_ref_cols() || c <= 4) {
                        let mut prelude = Vec::new();
                        let buf = if layout.fields.len() <= 4 {
                            inline_alloc_cols_with_prelude(self, layout, c as u64, &mut prelude)
                        } else {
                            jsast::call(
                                jsast::id(layout.alloc_name.as_str()),
                                vec![jsast::num(c as f64)],
                            )
                        };
                        let needs_post_init = layout.has_js_ref_cols()
                            || layout.fields.iter().any(|f| f.non_zero_zeroed.is_some());
                        let buf = if needs_post_init {
                            let (bb, b) = self.temp(buf);
                            prelude.push(bb);
                            for f in &layout.fields {
                                if f.scalar.is_js_ref() {
                                    for _ in 0..c {
                                        prelude.push(jsast::expr_stmt(jsast::method_call(
                                            jsast::member(b.clone(), f.col_name.clone()),
                                            "push",
                                            vec![Expr::Null],
                                        )));
                                    }
                                } else if let Some(z) = f.non_zero_zeroed {
                                    prelude.push(jsast::expr_stmt(jsast::method_call(
                                        jsast::member(b.clone(), f.col_name.clone()),
                                        "fill",
                                        vec![jsast::num(z as f64)],
                                    )));
                                }
                            }
                            b
                        } else {
                            buf
                        };
                        return Ok(Some(Lowered::Value(
                            prelude,
                            jsast::object_of(vec![("buf", buf), ("len", jsast::num(c as f64))]),
                        )));
                    }
                }
                let n = self.expr_of(*n_v)?;
                Ok(Some(Lowered::value(jsast::call(
                    jsast::id(layout.zeroed_name.as_str()),
                    vec![n],
                ))))
            }
            StandardOperation::NativeVecFromArray => self.lower_soa_vec_from_array(layout, args),
            _ => unreachable!("matched in lower_soa_vec_call"),
        }
    }

    fn alloc_soa_vec_cols(&mut self, layout: &SoaLayout, len: u64, setup: &mut Vec<Stmt>) -> Expr {
        let alloc_expr = if layout.fields.len() <= 4 && len <= layout.max_elems {
            inline_alloc_cols_with_prelude(self, layout, len, setup)
        } else {
            jsast::call(
                jsast::id(layout.alloc_name.as_str()),
                vec![jsast::num(len as f64)],
            )
        };
        let (bb, b) = self.temp(alloc_expr);
        setup.push(bb);
        b
    }

    fn emit_soa_write_fresh_elem(
        &mut self,
        layout: &SoaLayout,
        b: &Expr,
        idx: Expr,
        elem: Expr,
        setup: &mut Vec<Stmt>,
    ) {
        let mut leaves = Vec::with_capacity(layout.fields.len());
        self.collect_agg_leaf_exprs(layout, &layout.root, elem, false, setup, &mut leaves);
        leaves.sort_by_key(|(col_idx, _)| *col_idx);
        for (col_idx, rhs) in leaves {
            let f = &layout.fields[col_idx];
            if f.scalar.is_js_ref() {
                setup.push(jsast::expr_stmt(jsast::method_call(
                    jsast::member(b.clone(), f.col_name.clone()),
                    "push",
                    vec![rhs],
                )));
                continue;
            }
            if is_pos_zero(&rhs) {
                continue;
            }
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::index(
                    jsast::member(b.clone(), f.col_name.clone()),
                    idx.clone(),
                ),
                rhs,
            ));
        }
    }

    fn try_lower_inline_soa_vec_from_array(
        &mut self,
        layout: &SoaLayout,
        cur: ValueId,
        len: u64,
    ) -> Res<Option<Lowered>> {
        if len > layout.max_elems
            || !self.is_inline(cur)
            || self.state.get_expr(cur).is_some()
            || self.plan.reuse_err_sources.contains_key(&cur)
        {
            return Ok(None);
        }
        let Some(def) = self.def_of(cur) else {
            return Ok(None);
        };
        match &def.kind {
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.len() as u64 == len
                && self
                    .table
                    .get(*ty)
                    .is_some_and(|d| d.js.transparent.is_none())
                && self
                    .soa_array_layout(*ty)
                    .is_some_and(|(l, n)| l.elem_ty == layout.elem_ty && n == len) =>
            {
                let elems: Vec<Expr> = fields
                    .iter()
                    .map(|f| self.expr_of(*f))
                    .collect::<Res<Vec<_>>>()?;
                let mut setup = Vec::new();
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                for (i, elem) in elems.into_iter().enumerate() {
                    self.emit_soa_write_fresh_elem(
                        layout,
                        &b,
                        jsast::num(i as f64),
                        elem,
                        &mut setup,
                    );
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
            OpKind::Repeat { v, count } if *count == len => {
                let elem_expr = self.expr_of(*v)?;
                let mut setup = Vec::new();
                let mut leaves = Vec::with_capacity(layout.fields.len());
                self.collect_agg_leaf_exprs(
                    layout,
                    &layout.root,
                    elem_expr,
                    false,
                    &mut setup,
                    &mut leaves,
                );
                leaves.sort_by_key(|(col_idx, _)| *col_idx);
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                let mut js_ref_repeats = Vec::new();
                for (col_idx, rhs) in leaves {
                    let f = &layout.fields[col_idx];
                    let col = jsast::member(b.clone(), f.col_name.clone());
                    if f.scalar.is_js_ref() {
                        if len == 1 {
                            setup.push(jsast::expr_stmt(jsast::method_call(
                                col,
                                "push",
                                vec![rhs],
                            )));
                        } else if len <= 4 {
                            let val = if is_pure_atom(&rhs) {
                                rhs
                            } else {
                                let (bind, id) = self.temp(rhs);
                                setup.push(bind);
                                id
                            };
                            for _ in 0..len {
                                setup.push(jsast::expr_stmt(jsast::method_call(
                                    col.clone(),
                                    "push",
                                    vec![val.clone()],
                                )));
                            }
                        } else {
                            let val = self.bind_atom(&mut setup, rhs).into_expr();
                            js_ref_repeats.push((f.col_name.clone(), val));
                        }
                        continue;
                    }
                    if is_pos_zero(&rhs) {
                        continue;
                    }
                    if len == 1 {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(col, jsast::num(0)),
                            rhs,
                        ));
                    } else if len <= 4 {
                        let val = if is_pure_atom(&rhs) {
                            rhs
                        } else {
                            let (bind, id) = self.temp(rhs);
                            setup.push(bind);
                            id
                        };
                        for i in 0..len {
                            setup.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(col.clone(), jsast::num(i as f64)),
                                val.clone(),
                            ));
                        }
                    } else {
                        setup.push(jsast::expr_stmt(jsast::method_call(col, "fill", vec![rhs])));
                    }
                }
                if !js_ref_repeats.is_empty() {
                    let (bi, i_name) = self.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    setup.push(bi);
                    let mut loop_body = Vec::with_capacity(js_ref_repeats.len() + 1);
                    for (col_name, val) in js_ref_repeats {
                        loop_body.push(jsast::expr_stmt(jsast::method_call(
                            jsast::member(b.clone(), col_name),
                            "push",
                            vec![val],
                        )));
                    }
                    loop_body.push(jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    setup.push(jsast::while_(
                        jsast::binary(BinOp::Lt, i, jsast::num(len as f64)),
                        loop_body,
                    ));
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
            OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == len => {
                let mut per_col: Vec<Vec<Expr>> = (0..layout.fields.len())
                    .map(|_| Vec::with_capacity(elems.len()))
                    .collect();
                for elem in elems {
                    if !self.extract_const_soa_agg(layout, &layout.root, elem, &mut per_col)? {
                        return Ok(None);
                    }
                }
                let mut setup = Vec::new();
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                let direct_writes =
                    len <= 16 && len.saturating_mul(layout.fields.len() as u64) <= 64;
                for (f, vals) in layout.fields.iter().zip(per_col) {
                    if f.scalar.is_js_ref() {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member_prop(b.clone(), col_prop(&f.col_name)),
                            jsast::array(vals),
                        ));
                        continue;
                    }
                    if vals.iter().all(is_pos_zero) {
                        continue;
                    }
                    if direct_writes {
                        for (i, val) in vals.into_iter().enumerate() {
                            if is_pos_zero(&val) {
                                continue;
                            }
                            setup.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(
                                    jsast::member(b.clone(), f.col_name.clone()),
                                    jsast::num(i as f64),
                                ),
                                val,
                            ));
                        }
                    } else {
                        setup.push(jsast::expr_stmt(jsast::method_call(
                            jsast::member(b.clone(), f.col_name.clone()),
                            "set",
                            vec![jsast::array(vals)],
                        )));
                    }
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
            _ => Ok(None),
        }
    }

    fn lower_soa_vec_from_array(
        &mut self,
        layout: &SoaLayout,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(lowered) = self.lower_soa_vec_from_array_inner(layout, args)? else {
            return Ok(None);
        };
        if !dynamic_witness::enabled() {
            return Ok(Some(lowered));
        }
        match lowered {
            Lowered::Value(mut setup, expr) => {
                let v = self.bind_temp_if_needed(expr, &mut setup);
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    true,
                    "SoA Vec from_array post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Value(setup, v)))
            }
            other => Ok(Some(other)),
        }
    }

    fn lower_soa_vec_from_array_inner(
        &mut self,
        layout: &SoaLayout,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [arr_v] = args else {
            return Ok(None);
        };
        let arr_ty = self.ty_of(*arr_v)?;
        let Some(TypeKind::Array { length, .. }) =
            self.table.get(self.table.peeled(arr_ty)).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        let len = *length;
        if len == 0 {
            let arr_expr = self.expr_of(*arr_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&arr_expr) {
                setup.push(jsast::expr_stmt(arr_expr));
            }
            return Ok(Some(Lowered::Value(setup, empty_vec_expr(layout))));
        }

        // Peel inline `Move`/`Copy` hops so inline `[T; N]` literals, repeats, and constants write
        // directly into freshly allocated TypedArray columns without constructing throwaway JS
        // `Array`s or calling `TypedArray.prototype.set(Array)`.
        let mut cur = *arr_v;
        let mut seen = BTreeSet::new();
        while self.is_inline(cur) && self.state.get_expr(cur).is_none() && seen.insert(cur) {
            match self.def_of(cur).map(|d| &d.kind) {
                Some(OpKind::Move(inner) | OpKind::Copy(inner)) => cur = *inner,
                _ => break,
            }
        }

        if let Some(lowered) = self.try_lower_inline_soa_vec_from_array(layout, cur, len)? {
            return Ok(Some(lowered));
        }

        let arr_expr = self.expr_of(cur)?;
        let mut setup = Vec::new();
        match arr_expr {
            Expr::Array(items)
                if items.len() == len as usize
                    && !items.iter().any(jsast::ArgOrElem::is_spread) =>
            {
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                for (i, item) in items.into_iter().enumerate() {
                    self.emit_soa_write_fresh_elem(
                        layout,
                        &b,
                        jsast::num(i as f64),
                        item.into_expr(),
                        &mut setup,
                    );
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
            other
                if self.soa_array_layout(arr_ty).is_some() && !matches!(other, Expr::Array(_)) =>
            {
                // Non-empty opaque `[T; N]` values for committed SoA element types already use the
                // `SoaCols` object layout `{ f0: col0, f1: col1, ... }` (plain JS arrays for
                // `N <= 32`, TypedArrays for `N > 32`), so copy via scalar/loop writes for small
                // `N` and `.set()` for large `N`, preserving argument evaluation order before alloc.
                let arr_id = self.bind_temp_if_needed(other, &mut setup);
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                setup.extend(self.soa_overwrite_cols_stmts(layout, len, b.clone(), arr_id));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
            other => {
                let is_mismatched_lit = matches!(other, Expr::Array(_));
                let arr_id = self.bind_temp_if_needed(other, &mut setup);
                let b = self.alloc_soa_vec_cols(layout, len, &mut setup);
                if !is_mismatched_lit && len <= 4 {
                    for i in 0..len {
                        self.emit_soa_write_fresh_elem(
                            layout,
                            &b,
                            jsast::num(i as f64),
                            jsast::index(arr_id.clone(), jsast::num(i as f64)),
                            &mut setup,
                        );
                    }
                } else {
                    let (bi, i_name) = self.temp_var(jsast::num(0));
                    let i = jsast::id(i_name.clone());
                    setup.push(bi);
                    let mut body = self.soa_write_elem(
                        layout,
                        b.clone(),
                        i.clone(),
                        jsast::index(arr_id, i.clone()),
                    )?;
                    body.push(jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident(i_name),
                        jsast::num(1),
                    )));
                    setup.push(jsast::while_(
                        jsast::binary(BinOp::Lt, i, jsast::num(len as f64)),
                        body,
                    ));
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", b), ("len", jsast::num(len as f64))]),
                )))
            }
        }
    }

    fn lower_soa_vec_index_slice(
        &mut self,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        match operation {
            StandardOperation::NativeVecCapacity => {
                let v_expr = self.expr_of(*v_v)?;
                let cap_col = layout.cap_col_name();
                if dynamic_witness::enabled() {
                    let mut setup = Vec::new();
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        false,
                        "SoA Vec capacity pre-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(
                        setup,
                        jsast::member(jsast::member(jsast::member(v, "buf"), cap_col), "length"),
                    )));
                }
                Ok(Some(Lowered::value(jsast::member(
                    jsast::member(jsast::member(v_expr, "buf"), cap_col),
                    "length",
                ))))
            }
            StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr => {
                let v_expr = self.expr_of(*v_v)?;
                if dynamic_witness::enabled() {
                    let mut setup = Vec::new();
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        false,
                        "SoA Vec as_ptr pre-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(
                        setup,
                        ptr::slot(jsast::member(v, "buf"), jsast::num(0)),
                    )));
                }
                Ok(Some(Lowered::value(ptr::slot(
                    self.resolve_hoisted_soa_buf(jsast::member(v_expr, "buf")),
                    jsast::num(0),
                ))))
            }
            StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::VecAsSlice => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec as_slice pre-invariant violated",
                ) {
                    setup.push(chk);
                }
                let slice = ptr::fat_slice(
                    self.resolve_hoisted_soa_buf(jsast::member(v.clone(), "buf")),
                    jsast::num(0),
                    jsast::member(v, "len"),
                );
                Ok(Some(Lowered::Value(setup, slice)))
            }
            _ => unreachable!("matched in lower_soa_vec_call"),
        }
    }

    fn lower_soa_vec_grow_reserve(
        &mut self,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecReserve | StandardOperation::NativeVecReserveExact => {
                let [v_v, used_v, add_v] = args else {
                    return Ok(None);
                };
                let exact = operation == StandardOperation::NativeVecReserveExact;
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let used_expr = self.expr_of(*used_v)?;
                let used = self.bind_atom(&mut setup, used_expr);
                let add_expr = self.expr_of(*add_v)?;
                let add = self.bind_atom(&mut setup, add_expr);
                let cap_col = layout.cap_col_name();
                setup.push(jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(BinOp::Add, used.to_expr(), add.to_expr()),
                        jsast::member(
                            jsast::member(jsast::member(v.clone(), "buf"), cap_col),
                            "length",
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(layout.reserve_name.as_str()),
                        vec![
                            v.clone(),
                            used.into_expr(),
                            add.into_expr(),
                            Expr::Bool(exact),
                        ],
                    ))],
                ));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec reserve post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact => {
                let [v_v, used_v, add_v] = args else {
                    return Ok(None);
                };
                let exact = operation == StandardOperation::NativeVecTryReserveExact;
                let v_expr = self.expr_of(*v_v)?;
                let used = self.expr_of(*used_v)?;
                let add = self.expr_of(*add_v)?;
                if dynamic_witness::enabled() {
                    let mut setup = Vec::new();
                    let v = self.bind_temp_if_needed(v_expr, &mut setup);
                    let (b_ok, ok) = self.temp(jsast::call(
                        jsast::id(layout.try_reserve_name.as_str()),
                        vec![v.clone(), used, add, Expr::Bool(exact)],
                    ));
                    setup.push(b_ok);
                    if let Some(chk) = emit_soa_vec_invariant_check(
                        layout,
                        &v,
                        false,
                        "SoA Vec try_reserve post-invariant violated",
                    ) {
                        setup.push(chk);
                    }
                    return Ok(Some(Lowered::Value(setup, ok)));
                }
                Ok(Some(Lowered::value(jsast::call(
                    jsast::id(layout.try_reserve_name.as_str()),
                    vec![v_expr, used, add, Expr::Bool(exact)],
                ))))
            }
            StandardOperation::NativeVecShrinkTo | StandardOperation::NativeVecTryShrinkTo => {
                let [v_v, target_v] = args else {
                    return Ok(None);
                };
                let is_try = operation == StandardOperation::NativeVecTryShrinkTo;
                let v_expr = self.expr_of(*v_v)?;
                let target = self.expr_of(*target_v)?;
                let mut setup = Vec::new();
                let v = if dynamic_witness::enabled() {
                    self.bind_temp_if_needed(v_expr, &mut setup)
                } else {
                    v_expr
                };
                setup.push(jsast::expr_stmt(jsast::call(
                    jsast::id(layout.shrink_name.as_str()),
                    vec![v.clone(), target],
                )));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec shrink post-invariant violated",
                ) {
                    setup.push(chk);
                }
                if is_try {
                    Ok(Some(Lowered::Value(setup, Expr::Bool(true))))
                } else {
                    Ok(Some(Lowered::Done(setup)))
                }
            }
            StandardOperation::NativeVecGrowOne => {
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
                setup.push(jsast::expr_stmt(jsast::call(
                    jsast::id(layout.grow_name.as_str()),
                    vec![v.clone()],
                )));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec grow_one post-invariant violated",
                ) {
                    setup.push(chk);
                }
                Ok(Some(Lowered::Done(setup)))
            }
            _ => unreachable!("matched in lower_soa_vec_call"),
        }
    }

    fn lower_soa_vec_push_pop(
        &mut self,
        op: &Op,
        layout: &SoaLayout,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecPush | StandardOperation::NativeVecPushMut => {
                let [v_v, val_v] = args else {
                    return Ok(None);
                };
                let is_mut = operation == StandardOperation::NativeVecPushMut;
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let val_expr = self.expr_of(*val_v)?;
                // Evaluate and bind value leaf expressions strictly BEFORE reading `v.len`/`v.buf`
                // so a value expression reading or mutating `v` observes pre-push state and never
                // leaves stale `l`/`b` across a push/reallocation.
                let mut leaves = Vec::with_capacity(layout.fields.len());
                self.collect_agg_leaf_exprs(
                    layout,
                    &layout.root,
                    val_expr,
                    true,
                    &mut setup,
                    &mut leaves,
                );
                leaves.sort_by_key(|(col_idx, _)| *col_idx);
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                let (bb, b_name) = self.temp_var(jsast::member(v.clone(), "buf"));
                let b = jsast::id(b_name.clone());
                setup.push(bb);
                let cap_col = layout.cap_col_name();
                setup.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(b.clone(), cap_col), "length"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(b_name),
                        jsast::call(jsast::id(layout.grow_name.as_str()), vec![v.clone()]),
                    )],
                ));
                if layout.has_js_ref_cols() {
                    for (col_idx, rhs) in leaves {
                        let f = &layout.fields[col_idx];
                        let col = jsast::member(b.clone(), f.col_name.clone());
                        if f.scalar.is_js_ref() {
                            setup.push(jsast::if_else(
                                jsast::binary(
                                    BinOp::StrictEq,
                                    l.clone(),
                                    jsast::member(col.clone(), "length"),
                                ),
                                vec![jsast::expr_stmt(jsast::method_call(
                                    col.clone(),
                                    "push",
                                    vec![rhs.clone()],
                                ))],
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::index(col, l.clone()),
                                    rhs,
                                )],
                            ));
                        } else {
                            setup.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(col, l.clone()),
                                rhs,
                            ));
                        }
                    }
                } else {
                    for (col_idx, rhs) in leaves {
                        let col_name = layout.fields[col_idx].col_name.clone();
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(
                                jsast::member(b.clone(), col_name),
                                l.clone(),
                            ),
                            rhs,
                        ));
                    }
                }
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if let Some(chk) = emit_soa_vec_invariant_check(
                    layout,
                    &v,
                    false,
                    "SoA Vec push post-invariant violated",
                ) {
                    setup.push(chk);
                }
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                Ok(Some(Lowered::Value(setup, ptr::slot(b, l))))
            }
            StandardOperation::NativeVecPop => self.lower_soa_vec_pop(op, layout, args),
            _ => unreachable!("matched in lower_soa_vec_call"),
        }
    }

    fn lower_soa_vec_pop(
        &mut self,
        op: &Op,
        layout: &SoaLayout,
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
        let res_name = self.alloc_temp();
        let res_id = jsast::id(res_name.clone());

        let (b_ol, ol) = self.temp(jsast::member(v.clone(), "len"));
        setup.push(b_ol);

        let mut some_body = Vec::new();
        let (bl, l) = self.temp(jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Sub, ol.clone(), jsast::num(1)),
            jsast::num(0),
        ));
        some_body.push(bl);
        some_body.push(jsast::assign_stmt(
            jsast::AssignTarget::member(v.clone(), "len"),
            l.clone(),
        ));
        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
        some_body.push(bb);
        let elem_expr = self.soa_read_elem(layout, b.clone(), l.clone());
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
        for f in &layout.fields {
            if f.scalar.is_js_ref() {
                let col = jsast::member(b.clone(), f.col_name.clone());
                some_body.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(col.clone(), "length"),
                        ol.clone(),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        col.clone(),
                        "pop",
                        Vec::new(),
                    ))],
                    vec![jsast::if_(
                        jsast::binary(BinOp::Gt, jsast::member(col.clone(), "length"), l.clone()),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(col, "length"),
                            l.clone(),
                        )],
                    )],
                ));
            }
        }

        if let Some(chk) =
            emit_soa_vec_invariant_check(layout, &v, true, "SoA Vec pop post-invariant violated")
        {
            some_body.push(chk);
        }

        let mut empty_body = vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(res_name),
            none_expr,
        )];
        if let Some(chk) =
            emit_soa_vec_invariant_check(layout, &v, false, "SoA Vec empty pop invariant violated")
        {
            empty_body.push(chk);
        }
        setup.push(jsast::if_else(
            jsast::binary(BinOp::StrictEq, ol, jsast::num(0)),
            empty_body,
            some_body,
        ));
        Ok(Some(Lowered::Value(setup, res_id)))
    }

    /// Attempts to scalarize a non-inline `BorrowView` / `RawView` landing on an SoA element
    /// (`JsPlace::SoaElem`) or an SoA `bool` field (`JsPlace::SoaBool`) so local borrows like
    /// `let np = &nodes[p];` emit zero `{ buf, off }` slot allocations and keep `nodes$buf`
    /// loop-invariant for Phase-C `loop_preheader` column hoisting.
    pub(super) fn try_scalarize_soa_view(
        &mut self,
        op: &Op,
        result: ValueId,
    ) -> Res<Option<Vec<Stmt>>> {
        if self.plans.soa.is_none_or(SoaPlan::is_empty) {
            return Ok(None);
        }
        let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) = &op.kind
        else {
            return Ok(None);
        };
        if self.is_inline(result)
            || self.plan.physical_slots.contains(&result)
            || self.plan.physical_slices.contains(&result)
        {
            return Ok(None);
        }
        let Some(pointee) = value::pointee_of(self.table, self.ty_of(result)?) else {
            return Ok(None);
        };
        let is_soa_elem_view = self.soa_layout(pointee).is_some();
        let is_soa_sub_agg_view = self
            .plans
            .soa
            .is_some_and(|plan| plan.contains_sub_agg(self.table, pointee));
        let is_bool_view = value::is_bool(self.table, pointee);
        if !is_soa_elem_view && !is_soa_sub_agg_view && !is_bool_view {
            return Ok(None);
        }
        let allow_chained_borrow = is_soa_elem_view || is_soa_sub_agg_view;

        // Check whether every use of `result` in the function is a direct deref / field walk
        // (and track whether all uses stay in the defining block).
        let Some((def_block, _)) = self.def_loc(result) else {
            return Ok(None);
        };
        let mut all_same_block = true;
        for (bi, block) in self.func.blocks.iter().enumerate() {
            if block.term.uses().contains(&result) {
                return Ok(None);
            }
            for use_op in block.all_ops() {
                if !use_op.kind.uses().contains(&result) {
                    continue;
                }
                if bi as u32 != def_block {
                    all_same_block = false;
                }
                let ok = match &use_op.kind {
                    OpKind::Deref(p) => *p == result,
                    OpKind::StoreThrough { ptr, v } => *ptr == result && *v != result,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path: use_path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path: use_path,
                        ..
                    } if allow_chained_borrow => {
                        *r == result
                            && matches!(use_path.first(), Some(Proj::Deref))
                            && !use_path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(i) if *i == result))
                    }
                    _ => false,
                };
                if !ok {
                    return Ok(None);
                }
            }
        }

        let walk = self.walk_place(root, path)?;
        match walk.place {
            JsPlace::SoaElem {
                buf,
                off,
                elem_ty,
                sub_path,
            } => {
                let mut stmts = Vec::new();
                let b = self.pin_soa_component(buf, all_same_block, &mut stmts);
                let o = self.pin_soa_component(off, all_same_block, &mut stmts);
                if sub_path.is_empty() {
                    self.state
                        .bind_soa(result, SoaBinding::Elem(SoaElemRef { buf: b, off: o }));
                } else {
                    self.state.bind_soa(
                        result,
                        SoaBinding::SubField(SoaSubFieldRef {
                            buf: b,
                            off: o,
                            elem_ty,
                            sub_path,
                        }),
                    );
                }
                Ok(Some(stmts))
            }
            JsPlace::SoaBool { buf, col, off } => {
                let mut stmts = Vec::new();
                let b = self.pin_soa_component(buf, all_same_block, &mut stmts);
                let o = self.pin_soa_component(off, all_same_block, &mut stmts);
                self.state.bind_soa(
                    result,
                    SoaBinding::BoolElem(SoaBoolRef {
                        buf: b,
                        col,
                        off: o,
                    }),
                );
                Ok(Some(stmts))
            }
            _ => Ok(None),
        }
    }

    /// Pins one `(buf | off)` component of a scalarized SoA reference so it is safe to reread
    /// at every use site without allocating a slot object or breaking Phase-C `loop_preheader`
    /// column hoisting.
    fn pin_soa_component(
        &mut self,
        expr: Expr,
        all_same_block: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        let expr = self.resolve_hoisted_soa_buf(expr);
        match &expr {
            Expr::Num(_) | Expr::Bool(_) => return expr,
            Expr::Ident(name) => {
                if self.state.loop_hoist.is_hoisted_soa_buf_ident(name) {
                    return expr;
                }
                // An identifier written by an `EdgeCopy` (e.g. a loop-header PHI incremented on a
                // backedge) MUST be snapshotted even when all direct uses live in the same block:
                // `fuse::read_set` stops at the non-inline `BorrowView` and can emit `i = i + 1`
                // before an inlined edge copy that transitively reads this scalarized SoA ref.
                let base = name
                    .strip_suffix("$buf")
                    .or_else(|| name.strip_suffix("$off"))
                    .or_else(|| name.strip_suffix("$len"))
                    .unwrap_or(name);
                let name_defs = self
                    .plan
                    .names
                    .values()
                    .filter(|n| n.as_str() == base)
                    .count();
                if !self.is_cell_ident(name)
                    && !self.is_cell_ident(base)
                    && !self.is_edge_copy_dst_ident(name)
                    && ((self.is_formal_param_name(name) && name_defs <= 1)
                        || (all_same_block && name_defs == 1))
                {
                    return expr;
                }
            }
            _ => {}
        }
        let (bind, id) = self.temp(expr);
        stmts.push(bind);
        id
    }

    fn is_cell_ident(&self, name: &str) -> bool {
        self.plan.cell_names.values().any(|n| n == name)
    }

    fn is_edge_copy_dst_ident(&self, name: &str) -> bool {
        for copies in self.plan.copies.values() {
            for copy in copies {
                if let crate::lower::plan::CopyOperand::Value(v) = copy.dst {
                    if let Some(dst_name) = self.name_of(v) {
                        if dst_name == name
                            || (self.plan.physical_slices.contains(&v)
                                && (name == format!("{dst_name}$buf")
                                    || name == format!("{dst_name}$off")
                                    || name == format!("{dst_name}$len")))
                            || (self.plan.physical_slots.contains(&v)
                                && (name == format!("{dst_name}$buf")
                                    || name == format!("{dst_name}$off")))
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Emits linker-synthesized SoA helper items (`const $__mires_soa_eK`, `function $__mires_soa_*`)
/// for every helper referenced by the lowered module (closed transitively over helper-to-helper
/// references).
pub fn needed_helper_items(
    plan: &SoaPlan,
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
) -> Vec<LinkItem> {
    if plan.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for layout in plan.layouts().values() {
        let needed = SoaHelperSet::for_layout(layout, referenced);
        emit_soa_helpers(layout, needed, existing, &mut out);
    }
    out
}

/// Linker-synthesized SoA helper kind for a single [`SoaLayout`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum SoaHelperKind {
    Empty,
    Alloc,
    Zeroed,
    Grow,
    Reserve,
    TryReserve,
    Shrink,
    Copy,
}

impl SoaHelperKind {
    /// Deterministic emission order matching dependency order (`Empty` -> `Alloc` -> callers).
    const ALL: [Self; 8] = [
        Self::Empty,
        Self::Alloc,
        Self::Zeroed,
        Self::Grow,
        Self::Reserve,
        Self::TryReserve,
        Self::Shrink,
        Self::Copy,
    ];

    const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    fn name(self, layout: &SoaLayout) -> &JsName {
        match self {
            Self::Empty => &layout.empty_name,
            Self::Alloc => &layout.alloc_name,
            Self::Zeroed => &layout.zeroed_name,
            Self::Grow => &layout.grow_name,
            Self::Reserve => &layout.reserve_name,
            Self::TryReserve => &layout.try_reserve_name,
            Self::Shrink => &layout.shrink_name,
            Self::Copy => &layout.copy_name,
        }
    }
}

/// Compact bitset of [`SoaHelperKind`] values needed for one [`SoaLayout`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct SoaHelperSet(u8);

impl SoaHelperSet {
    const EMPTY: Self = Self(0);

    const fn insert(&mut self, kind: SoaHelperKind) {
        self.0 |= kind.bit();
    }

    const fn contains(self, kind: SoaHelperKind) -> bool {
        (self.0 & kind.bit()) != 0
    }

    fn iter(self) -> impl Iterator<Item = SoaHelperKind> {
        SoaHelperKind::ALL
            .into_iter()
            .filter(move |&kind| self.contains(kind))
    }

    fn for_layout(layout: &SoaLayout, referenced: &BTreeSet<JsName>) -> Self {
        let mut set = Self::EMPTY;
        for kind in SoaHelperKind::ALL {
            if referenced.contains(kind.name(layout)) {
                set.insert(kind);
            }
        }
        if set.contains(SoaHelperKind::Zeroed)
            || set.contains(SoaHelperKind::Grow)
            || set.contains(SoaHelperKind::Reserve)
            || set.contains(SoaHelperKind::TryReserve)
            || (set.contains(SoaHelperKind::Shrink) && soa_packed_layout(layout).is_some())
        {
            set.insert(SoaHelperKind::Alloc);
        }
        if set.contains(SoaHelperKind::Alloc)
            || set.contains(SoaHelperKind::Zeroed)
            || set.contains(SoaHelperKind::Shrink)
        {
            set.insert(SoaHelperKind::Empty);
        }
        set
    }
}

fn synth_soa_helper(name: &JsName, kind: ItemKind, refs: Vec<JsName>, decl: &Stmt) -> LinkItem {
    let mut js = String::from("\n");
    js.push_str(&jsast::stmt_to_string(decl));
    LinkItem {
        js,
        name: name.clone(),
        kind,
        refs: refs.into_iter().collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "SoA Vec runtime helper".to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn soa_capacity_overflow_stmt() -> Stmt {
    jsast::expr_stmt(super::shim_call(
        mires_runtime::rt_helper::ShimHelper::CapOverflow,
        vec![],
    ))
}

fn col_alloc_object(layout: &SoaLayout, size_arg: &Expr) -> Expr {
    let entries = layout
        .fields
        .iter()
        .map(|f| {
            let init = if f.scalar.is_js_ref() {
                jsast::array(Vec::new())
            } else {
                jsast::new(jsast::id(f.scalar.ta_ctor()), vec![size_arg.clone()])
            };
            (f.col_name.clone(), init)
        })
        .collect();
    jsast::object(entries)
}

fn reserve_copy_stmts(layout: &SoaLayout) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(layout.fields.len() * 2);
    for f in &layout.fields {
        let old_col = jsast::member(jsast::id("old"), f.col_name.clone());
        if f.scalar.is_js_ref() {
            out.push(jsast::if_(
                jsast::binary(
                    BinOp::Gt,
                    jsast::member(old_col.clone(), "length"),
                    jsast::id("used"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(old_col.clone(), "length"),
                    jsast::id("used"),
                )],
            ));
            out.push(jsast::assign_stmt(
                jsast::AssignTarget::member_prop(jsast::id("nb"), col_prop(&f.col_name)),
                old_col,
            ));
        } else {
            let src = jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("used"), jsast::id("cap")),
                old_col.clone(),
                jsast::method_call(old_col, "subarray", vec![jsast::num(0), jsast::id("used")]),
            );
            out.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("nb"), f.col_name.clone()),
                "set",
                vec![src],
            )));
        }
    }
    out
}

fn emit_soa_helpers(
    layout: &SoaLayout,
    needed: SoaHelperSet,
    existing: &BTreeSet<JsName>,
    out: &mut Vec<LinkItem>,
) {
    for kind in needed.iter() {
        if existing.contains(kind.name(layout)) {
            continue;
        }
        out.push(build_soa_helper(layout, kind));
    }
}

fn build_soa_helper(layout: &SoaLayout, kind: SoaHelperKind) -> LinkItem {
    match kind {
        SoaHelperKind::Empty => {
            let decl = jsast::const_(
                layout.empty_name.as_str(),
                col_alloc_object(layout, &jsast::num(0)),
            );
            synth_soa_helper(&layout.empty_name, ItemKind::Const, Vec::new(), &decl)
        }
        SoaHelperKind::Alloc => build_soa_alloc_helper(layout),
        SoaHelperKind::Zeroed => build_soa_zeroed_helper(layout),
        SoaHelperKind::Grow => build_soa_grow_helper(layout),
        SoaHelperKind::Reserve => build_soa_reserve_helper(layout, false),
        SoaHelperKind::TryReserve => build_soa_reserve_helper(layout, true),
        SoaHelperKind::Shrink => build_soa_shrink_helper(layout),
        SoaHelperKind::Copy => build_soa_copy_helper(layout),
    }
}

fn build_soa_alloc_helper(layout: &SoaLayout) -> LinkItem {
    let mut body = vec![
        jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::num(0)),
            vec![jsast::ret(jsast::id(layout.empty_name.as_str()))],
        ),
        jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::id("n"),
                jsast::num(layout.max_elems as f64),
            ),
            vec![soa_capacity_overflow_stmt()],
        ),
    ];
    if let Some((total_stride, offsets)) = soa_packed_layout(layout) {
        body.push(jsast::const_(
            "ab",
            jsast::new(
                jsast::id("ArrayBuffer"),
                vec![jsast::binary(
                    BinOp::Mul,
                    jsast::id("n"),
                    jsast::num(total_stride as f64),
                )],
            ),
        ));
        let entries = layout
            .fields
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                let init = if let Some(stride_off) = offsets[idx] {
                    let off_expr = if stride_off == 0 {
                        jsast::num(0)
                    } else {
                        jsast::binary(BinOp::Mul, jsast::id("n"), jsast::num(stride_off as f64))
                    };
                    jsast::new(
                        jsast::id(f.scalar.ta_ctor()),
                        vec![jsast::id("ab"), off_expr, jsast::id("n")],
                    )
                } else {
                    jsast::array(Vec::new())
                };
                (f.col_name.clone(), init)
            })
            .collect();
        body.push(jsast::ret(jsast::object(entries)));
    } else {
        body.push(jsast::ret(col_alloc_object(layout, &jsast::id("n"))));
    }
    let decl = jsast::function(layout.alloc_name.as_str(), vec!["n".to_owned()], body);
    synth_soa_helper(
        &layout.alloc_name,
        ItemKind::Fn,
        vec![layout.empty_name.clone()],
        &decl,
    )
}

fn build_soa_zeroed_helper(layout: &SoaLayout) -> LinkItem {
    let mut fills: Vec<Stmt> = layout
        .fields
        .iter()
        .filter_map(|f| {
            let z = f.non_zero_zeroed?;
            Some(jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("b"), f.col_name.clone()),
                "fill",
                vec![jsast::num(z as f64)],
            )))
        })
        .collect();
    if layout.has_js_ref_cols() {
        let mut loop_body = Vec::new();
        for f in &layout.fields {
            if f.scalar.is_js_ref() {
                loop_body.push(jsast::expr_stmt(jsast::method_call(
                    jsast::member(jsast::id("b"), f.col_name.clone()),
                    "push",
                    vec![Expr::Null],
                )));
            }
        }
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::ident("i"),
            jsast::num(1),
        )));
        fills.push(jsast::let_("i", jsast::num(0)));
        fills.push(jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
            loop_body,
        ));
    }
    let empty_vec = jsast::object_of(vec![
        ("buf", jsast::id(layout.empty_name.as_str())),
        ("len", jsast::num(0)),
    ]);
    let alloc_call = jsast::call(jsast::id(layout.alloc_name.as_str()), vec![jsast::id("n")]);
    let body = if fills.is_empty() {
        vec![jsast::ret(jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::num(0)),
            empty_vec,
            jsast::object_of(vec![("buf", alloc_call), ("len", jsast::id("n"))]),
        ))]
    } else {
        let mut stmts = Vec::with_capacity(fills.len() + 3);
        stmts.push(jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::num(0)),
            vec![jsast::ret(empty_vec)],
        ));
        stmts.push(jsast::const_("b", alloc_call));
        stmts.extend(fills);
        stmts.push(jsast::ret(jsast::object_of(vec![
            ("buf", jsast::id("b")),
            ("len", jsast::id("n")),
        ])));
        stmts
    };
    let decl = jsast::function(layout.zeroed_name.as_str(), vec!["n".to_owned()], body);
    synth_soa_helper(
        &layout.zeroed_name,
        ItemKind::Fn,
        vec![layout.empty_name.clone(), layout.alloc_name.clone()],
        &decl,
    )
}

fn build_soa_grow_helper(layout: &SoaLayout) -> LinkItem {
    let cap_col = layout.cap_col_name();
    let max_elems = jsast::num(layout.max_elems as f64);
    let copy_stmts: Vec<Stmt> = layout
        .fields
        .iter()
        .map(|f| {
            if f.scalar.is_js_ref() {
                jsast::assign_stmt(
                    jsast::AssignTarget::member_prop(jsast::id("nb"), col_prop(&f.col_name)),
                    jsast::member(jsast::id("old"), f.col_name.clone()),
                )
            } else {
                jsast::expr_stmt(jsast::method_call(
                    jsast::member(jsast::id("nb"), f.col_name.clone()),
                    "set",
                    vec![jsast::member(jsast::id("old"), f.col_name.clone())],
                ))
            }
        })
        .collect();
    let body = vec![
        jsast::const_("old", jsast::member(jsast::id("v"), "buf")),
        jsast::const_(
            "cap",
            jsast::member(jsast::member(jsast::id("old"), cap_col), "length"),
        ),
        jsast::let_(
            "next",
            jsast::method_call(
                jsast::id("Math"),
                "max",
                vec![
                    jsast::binary(BinOp::Mul, jsast::id("cap"), jsast::num(2)),
                    jsast::num(layout.min_cap as f64),
                ],
            ),
        ),
        jsast::if_(
            jsast::binary(BinOp::Gt, jsast::id("next"), max_elems.clone()),
            vec![
                jsast::if_(
                    jsast::binary(BinOp::Ge, jsast::id("cap"), max_elems.clone()),
                    vec![soa_capacity_overflow_stmt()],
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident("next"), max_elems),
            ],
        ),
        jsast::const_(
            "nb",
            jsast::call(
                jsast::id(layout.alloc_name.as_str()),
                vec![jsast::id("next")],
            ),
        ),
        jsast::if_(
            jsast::binary(BinOp::Gt, jsast::id("cap"), jsast::num(0)),
            copy_stmts,
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("v"), "buf"),
            jsast::id("nb"),
        ),
        jsast::ret(jsast::id("nb")),
    ];
    let decl = jsast::function(layout.grow_name.as_str(), vec!["v".to_owned()], body);
    synth_soa_helper(
        &layout.grow_name,
        ItemKind::Fn,
        vec![layout.alloc_name.clone()],
        &decl,
    )
}

fn build_soa_reserve_helper(layout: &SoaLayout, fallible: bool) -> LinkItem {
    let cap_col = layout.cap_col_name();
    let max_elems = jsast::num(layout.max_elems as f64);
    let mut body = vec![
        jsast::const_(
            "req",
            jsast::binary(BinOp::Add, jsast::id("used"), jsast::id("add")),
        ),
        jsast::if_(
            jsast::binary(BinOp::Gt, jsast::id("req"), max_elems.clone()),
            vec![if fallible {
                jsast::ret(Expr::Bool(false))
            } else {
                soa_capacity_overflow_stmt()
            }],
        ),
        jsast::const_("old", jsast::member(jsast::id("v"), "buf")),
        jsast::const_(
            "cap",
            jsast::member(jsast::member(jsast::id("old"), cap_col), "length"),
        ),
        jsast::if_(
            jsast::binary(BinOp::Le, jsast::id("req"), jsast::id("cap")),
            vec![if fallible {
                jsast::ret(Expr::Bool(true))
            } else {
                jsast::ret_void()
            }],
        ),
        jsast::let_(
            "next",
            jsast::cond(
                jsast::id("exact"),
                jsast::id("req"),
                jsast::method_call(
                    jsast::id("Math"),
                    "max",
                    vec![
                        jsast::binary(BinOp::Mul, jsast::id("cap"), jsast::num(2)),
                        jsast::id("req"),
                        jsast::num(layout.min_cap as f64),
                    ],
                ),
            ),
        ),
        jsast::if_(
            jsast::binary(BinOp::Gt, jsast::id("next"), max_elems.clone()),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident("next"),
                max_elems,
            )],
        ),
        jsast::const_(
            "nb",
            jsast::call(
                jsast::id(layout.alloc_name.as_str()),
                vec![jsast::id("next")],
            ),
        ),
        jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Gt, jsast::id("used"), jsast::num(0)),
                jsast::binary(BinOp::Gt, jsast::id("cap"), jsast::num(0)),
            ),
            reserve_copy_stmts(layout),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("v"), "buf"),
            jsast::id("nb"),
        ),
    ];
    if fallible {
        body.push(jsast::ret(Expr::Bool(true)));
    }
    let name = if fallible {
        &layout.try_reserve_name
    } else {
        &layout.reserve_name
    };
    let decl = jsast::function(
        name.as_str(),
        vec![
            "v".to_owned(),
            "used".to_owned(),
            "add".to_owned(),
            "exact".to_owned(),
        ],
        body,
    );
    synth_soa_helper(name, ItemKind::Fn, vec![layout.alloc_name.clone()], &decl)
}

fn build_soa_shrink_helper(layout: &SoaLayout) -> LinkItem {
    let cap_col = layout.cap_col_name();
    let mut body = vec![
        jsast::const_("old", jsast::member(jsast::id("v"), "buf")),
        jsast::if_(
            jsast::binary(
                BinOp::Ge,
                jsast::id("target"),
                jsast::member(jsast::member(jsast::id("old"), cap_col), "length"),
            ),
            vec![jsast::ret_void()],
        ),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("target"), jsast::num(0)),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::id("v"), "buf"),
                    jsast::id(layout.empty_name.as_str()),
                ),
                jsast::ret_void(),
            ],
        ),
    ];
    let refs = if soa_packed_layout(layout).is_some() {
        body.push(jsast::const_(
            "nb",
            jsast::call(
                jsast::id(layout.alloc_name.as_str()),
                vec![jsast::id("target")],
            ),
        ));
        for f in &layout.fields {
            if f.scalar.is_js_ref() {
                body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member_prop(jsast::id("nb"), col_prop(&f.col_name)),
                    jsast::method_call(
                        jsast::member(jsast::id("old"), f.col_name.clone()),
                        "slice",
                        vec![jsast::num(0), jsast::id("target")],
                    ),
                ));
            } else {
                body.push(jsast::expr_stmt(jsast::method_call(
                    jsast::member(jsast::id("nb"), f.col_name.clone()),
                    "set",
                    vec![jsast::method_call(
                        jsast::member(jsast::id("old"), f.col_name.clone()),
                        "subarray",
                        vec![jsast::num(0), jsast::id("target")],
                    )],
                )));
            }
        }
        body.push(jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("v"), "buf"),
            jsast::id("nb"),
        ));
        vec![layout.empty_name.clone(), layout.alloc_name.clone()]
    } else {
        let entries = layout
            .fields
            .iter()
            .map(|f| {
                (
                    f.col_name.clone(),
                    jsast::method_call(
                        jsast::member(jsast::id("old"), f.col_name.clone()),
                        "slice",
                        vec![jsast::num(0), jsast::id("target")],
                    ),
                )
            })
            .collect();
        body.push(jsast::assign_stmt(
            jsast::AssignTarget::member(jsast::id("v"), "buf"),
            jsast::object(entries),
        ));
        vec![layout.empty_name.clone()]
    };
    let decl = jsast::function(
        layout.shrink_name.as_str(),
        vec!["v".to_owned(), "target".to_owned()],
        body,
    );
    synth_soa_helper(&layout.shrink_name, ItemKind::Fn, refs, &decl)
}

fn build_soa_copy_helper(layout: &SoaLayout) -> LinkItem {
    let cap_col = layout.cap_col_name();
    let mut same_buf = Vec::with_capacity(layout.fields.len() + 3);
    same_buf.push(jsast::if_(
        jsast::binary(BinOp::StrictEq, jsast::id("doff"), jsast::id("soff")),
        vec![jsast::ret_void()],
    ));
    let mut diff_ta = Vec::with_capacity(layout.fields.len() + 3);
    let mut arr_loop_body = Vec::with_capacity(layout.fields.len() + 1);
    let mut js_ref_cols: Vec<String> = Vec::new();
    for f in &layout.fields {
        if f.scalar.is_js_ref() {
            js_ref_cols.push(f.col_name.clone());
        } else {
            same_buf.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("db"), f.col_name.clone()),
                "copyWithin",
                vec![jsast::id("doff"), jsast::id("soff"), jsast::id("end")],
            )));
            diff_ta.push(jsast::expr_stmt(jsast::method_call(
                jsast::member(jsast::id("db"), f.col_name.clone()),
                "set",
                vec![
                    jsast::method_call(
                        jsast::member(jsast::id("sb"), f.col_name.clone()),
                        "subarray",
                        vec![jsast::id("soff"), jsast::id("end")],
                    ),
                    jsast::id("doff"),
                ],
            )));
        }
        arr_loop_body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::member(jsast::id("db"), f.col_name.clone()),
                jsast::binary(BinOp::Add, jsast::id("doff"), jsast::id("i")),
            ),
            jsast::index(
                jsast::member(jsast::id("sb"), f.col_name.clone()),
                jsast::binary(BinOp::Add, jsast::id("soff"), jsast::id("i")),
            ),
        ));
    }
    if !js_ref_cols.is_empty() {
        // Same-buffer JsRef copy cannot use `Array.prototype.copyWithin` (which truncates at
        // `arr.length` and drops right-shifted elements). Keep `PACKED_ELEMENTS` on right-shift
        // by padding to `doff + count` with `.push(undefined)` before copying backward.
        let mut fwd_body = Vec::with_capacity(js_ref_cols.len() + 1);
        let mut bwd_pad = Vec::with_capacity(js_ref_cols.len() + 2);
        let mut bwd_body = Vec::with_capacity(js_ref_cols.len() + 1);
        let mut diff_js_body = Vec::with_capacity(js_ref_cols.len() + 1);
        bwd_pad.push(jsast::const_(
            "tlen",
            jsast::binary(BinOp::Add, jsast::id("doff"), jsast::id("count")),
        ));
        for col_name in &js_ref_cols {
            let db_col = jsast::member(jsast::id("db"), col_name.clone());
            let sb_col = jsast::member(jsast::id("sb"), col_name.clone());
            fwd_body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(
                    db_col.clone(),
                    jsast::binary(BinOp::Add, jsast::id("doff"), jsast::id("i")),
                ),
                jsast::index(
                    db_col.clone(),
                    jsast::binary(BinOp::Add, jsast::id("soff"), jsast::id("i")),
                ),
            ));
            bwd_pad.push(jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::member(db_col.clone(), "length"),
                    jsast::id("tlen"),
                ),
                vec![jsast::expr_stmt(jsast::method_call(
                    db_col.clone(),
                    "push",
                    vec![jsast::undefined()],
                ))],
            ));
            bwd_body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(
                    db_col.clone(),
                    jsast::binary(BinOp::Add, jsast::id("doff"), jsast::id("i")),
                ),
                jsast::index(
                    db_col.clone(),
                    jsast::binary(BinOp::Add, jsast::id("soff"), jsast::id("i")),
                ),
            ));
            diff_ta.push(jsast::while_(
                jsast::binary(
                    BinOp::Lt,
                    jsast::member(db_col.clone(), "length"),
                    jsast::id("doff"),
                ),
                vec![jsast::expr_stmt(jsast::method_call(
                    db_col.clone(),
                    "push",
                    vec![jsast::undefined()],
                ))],
            ));
            diff_js_body.push(jsast::assign_stmt(
                jsast::AssignTarget::index(
                    db_col,
                    jsast::binary(BinOp::Add, jsast::id("doff"), jsast::id("i")),
                ),
                jsast::index(
                    sb_col,
                    jsast::binary(BinOp::Add, jsast::id("soff"), jsast::id("i")),
                ),
            ));
        }
        fwd_body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::ident("i"),
            jsast::num(1),
        )));
        bwd_body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            jsast::AssignTarget::ident("i"),
            jsast::num(1),
        )));
        bwd_pad.push(jsast::let_(
            "i",
            jsast::binary(BinOp::Sub, jsast::id("count"), jsast::num(1)),
        ));
        bwd_pad.push(jsast::while_(
            jsast::binary(BinOp::Ge, jsast::id("i"), jsast::num(0)),
            bwd_body,
        ));
        same_buf.push(jsast::if_else(
            jsast::binary(BinOp::Lt, jsast::id("doff"), jsast::id("soff")),
            vec![
                jsast::let_("i", jsast::num(0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("count")),
                    fwd_body,
                ),
            ],
            bwd_pad,
        ));
        diff_js_body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::ident("i"),
            jsast::num(1),
        )));
        diff_ta.push(jsast::let_("i", jsast::num(0)));
        diff_ta.push(jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("count")),
            diff_js_body,
        ));
    }
    arr_loop_body.push(jsast::expr_stmt(jsast::compound_assign(
        CompoundOp::Add,
        jsast::AssignTarget::ident("i"),
        jsast::num(1),
    )));
    let diff_arr = vec![
        jsast::let_("i", jsast::num(0)),
        jsast::while_(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("count")),
            arr_loop_body,
        ),
    ];
    let is_arr_check = jsast::binary(
        BinOp::Or,
        jsast::method_call(
            jsast::id("Array"),
            "isArray",
            vec![jsast::member(jsast::id("db"), cap_col)],
        ),
        jsast::method_call(
            jsast::id("Array"),
            "isArray",
            vec![jsast::member(jsast::id("sb"), cap_col)],
        ),
    );
    let body = vec![
        jsast::if_(
            jsast::binary(BinOp::Le, jsast::id("count"), jsast::num(0)),
            vec![jsast::ret_void()],
        ),
        jsast::const_("db", ptr::slot_buf(jsast::id("dst"))),
        jsast::const_("doff", ptr::slot_off(jsast::id("dst"))),
        jsast::const_("sb", ptr::slot_buf(jsast::id("src"))),
        jsast::const_("soff", ptr::slot_off(jsast::id("src"))),
        jsast::const_(
            "end",
            jsast::binary(BinOp::Add, jsast::id("soff"), jsast::id("count")),
        ),
        jsast::if_else(
            jsast::binary(BinOp::StrictEq, jsast::id("db"), jsast::id("sb")),
            same_buf,
            vec![jsast::if_else(is_arr_check, diff_arr, diff_ta)],
        ),
    ];
    let decl = jsast::function(
        layout.copy_name.as_str(),
        vec!["dst".to_owned(), "src".to_owned(), "count".to_owned()],
        body,
    );
    synth_soa_helper(&layout.copy_name, ItemKind::Fn, Vec::new(), &decl)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use std::num::NonZeroU64;

    use mires_jsast::ptr::{BUF, OFF};
    use mires_object::item::JsName;
    use mires_object::jir::types::TypeId;

    use super::{
        emit_soa_helpers, soa_packed_layout, soa_scalar_bytes, SoaHelperKind, SoaHelperSet,
    };
    use mires_object::index_vec::Idx;

    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaLayout, SoaScalar,
    };

    fn flat_root(ty: TypeId, specs: &[(&str, TypeId)]) -> SoaAggregate {
        let mut children = Vec::with_capacity(specs.len());
        let mut field_to_child = BTreeMap::new();
        for (i, &(name, fty)) in specs.iter().enumerate() {
            field_to_child.insert(i as u32, i);
            children.push(SoaChild {
                field_idx: i as u32,
                key: SoaFieldKey::StructProp(name.to_owned()),
                ty: fty,
                kind: SoaChildKind::Leaf {
                    col_idx: SoaColIdx::new(i),
                },
            });
        }
        SoaAggregate {
            ty,
            kind: SoaAggregateKind::Struct,
            children,
            field_to_child,
        }
    }

    #[test]
    fn soa_copy_helper_uses_minified_slot_fields() {
        let layout = SoaLayout {
            elem_ty: TypeId(1),
            root: flat_root(TypeId(1), &[("sym", TypeId(2)), ("freq", TypeId(3))]),
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: TypeId(2),
                    scalar: SoaScalar::U16,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: TypeId(3),
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(8).expect("non-zero"),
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
        let mut needed = SoaHelperSet::EMPTY;
        needed.insert(SoaHelperKind::Copy);
        let mut out = Vec::new();
        emit_soa_helpers(&layout, needed, &BTreeSet::new(), &mut out);
        assert_eq!(out.len(), 1);
        let js = &out[0].js;
        for expected_line in [
            format!("const db = dst.{BUF};"),
            format!("const doff = dst.{OFF};"),
            format!("const sb = src.{BUF};"),
            format!("const soff = src.{OFF};"),
        ] {
            assert!(
                js.contains(&expected_line),
                "missing slot unpack `{expected_line}` in:\n{js}"
            );
        }
        assert!(
            !js.contains("dst.buf") && !js.contains("dst.off"),
            "must not use unminified .buf/.off on slot pointers:\n{js}"
        );
        assert!(js.contains("db.f0.copyWithin(doff, soff, end);"), "{js}");
        assert!(
            js.contains("db.f1.set(sb.f1.subarray(soff, end), doff);"),
            "{js}"
        );

        // Execute all 3 copy paths (same buffer, plain array, TypedArray) in Node.
        let program = format!(
            "{js}\n\
             const ta1 = {{ f0: new Uint16Array([10, 20, 30, 40]), f1: new Uint32Array([100, 200, 300, 400]) }};\n\
             $__mires_soa_copy_0({{ {BUF}: ta1, {OFF}: 1 }}, {{ {BUF}: ta1, {OFF}: 0 }}, 2);\n\
             if (ta1.f0[1] !== 10 || ta1.f0[2] !== 20 || ta1.f1[1] !== 100 || ta1.f1[2] !== 200) throw new Error('same-buf');\n\
             const ta2 = {{ f0: new Uint16Array(4), f1: new Uint32Array(4) }};\n\
             $__mires_soa_copy_0({{ {BUF}: ta2, {OFF}: 1 }}, {{ {BUF}: ta1, {OFF}: 1 }}, 2);\n\
             if (ta2.f0[1] !== 10 || ta2.f0[2] !== 20 || ta2.f1[1] !== 100 || ta2.f1[2] !== 200) throw new Error('diff-ta');\n\
             const arr = {{ f0: [0, 0, 0], f1: [0, 0, 0] }};\n\
             $__mires_soa_copy_0({{ {BUF}: arr, {OFF}: 0 }}, {{ {BUF}: ta2, {OFF}: 1 }}, 2);\n\
             if (arr.f0[0] !== 10 || arr.f0[1] !== 20 || arr.f1[0] !== 100 || arr.f1[1] !== 200) throw new Error('diff-arr');\n\
             console.log('COPY_OK');\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&program)
            .output()
            .expect("run node");
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("COPY_OK"),
            "node copy test failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            program
        );
    }

    #[test]
    fn soa_alloc_and_shrink_pack_mixed_columns_into_single_aligned_array_buffer() {
        // Deliberately unsorted field declaration order: Bool (1), U16 (2), F64 (8), SmiU32 (4).
        let fields = SoaFields::from(vec![
            SoaField {
                field_path: vec![0],
                col_name: "f0".to_owned(),
                ty: TypeId(2),
                scalar: SoaScalar::Bool,
                non_zero_zeroed: None,
                is_heap_smi_u32: false,
                null_zeroed: false,
            },
            SoaField {
                field_path: vec![1],
                col_name: "f1".to_owned(),
                ty: TypeId(3),
                scalar: SoaScalar::U16,
                non_zero_zeroed: None,
                is_heap_smi_u32: false,
                null_zeroed: false,
            },
            SoaField {
                field_path: vec![2],
                col_name: "f2".to_owned(),
                ty: TypeId(4),
                scalar: SoaScalar::F64,
                non_zero_zeroed: None,
                is_heap_smi_u32: false,
                null_zeroed: false,
            },
            SoaField {
                field_path: vec![3],
                col_name: "f3".to_owned(),
                ty: TypeId(5),
                scalar: SoaScalar::SmiU32,
                non_zero_zeroed: None,
                is_heap_smi_u32: true,
                null_zeroed: false,
            },
        ]);
        let layout = SoaLayout {
            elem_ty: TypeId(1),
            root: flat_root(
                TypeId(1),
                &[
                    ("flag", TypeId(2)),
                    ("small", TypeId(3)),
                    ("x", TypeId(4)),
                    ("idx", TypeId(5)),
                ],
            ),
            fields,
            elem_size: NonZeroU64::new(16).expect("non-zero"),
            min_cap: 4,
            max_elems: 2_147_483_647 / 16,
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
        let (stride, offsets) = soa_packed_layout(&layout).expect("packed");
        // Total stride = 8 + 4 + 2 + 1 = 15.
        assert_eq!(stride, 15);
        // Descending order places: f2 (F64) @ 0, f3 (SmiU32) @ 8, f1 (U16) @ 12, f0 (Bool) @ 14.
        assert_eq!(offsets, vec![Some(14), Some(12), Some(0), Some(8)]);
        // Every column byte offset `n * off` is naturally aligned for odd `n` (1, 3, 7).
        for n in [1u64, 3, 7, 13] {
            for (idx, f) in layout.fields.iter().enumerate() {
                let align = soa_scalar_bytes(f.scalar).expect("typed array scalar");
                assert_eq!((n * offsets[idx].expect("offset")) % align, 0);
            }
        }

        let referenced = BTreeSet::from([layout.shrink_name.clone()]);
        let needed = SoaHelperSet::for_layout(&layout, &referenced);
        assert!(
            needed.contains(SoaHelperKind::Empty)
                && needed.contains(SoaHelperKind::Alloc)
                && needed.contains(SoaHelperKind::Shrink)
        );

        let mut out = Vec::new();
        emit_soa_helpers(&layout, needed, &BTreeSet::new(), &mut out);
        let alloc_js = &out
            .iter()
            .find(|i| i.name == layout.alloc_name)
            .expect("alloc")
            .js;
        assert!(
            alloc_js.contains("const ab = new ArrayBuffer(n * 15);"),
            "{alloc_js}"
        );
        // Preserves f0, f1, f2, f3 property order for uniform V8 Hidden Class with empty sentinel.
        assert!(
            alloc_js.contains(
                "f0: new Uint8Array(ab, n * 14, n), \
                 f1: new Uint16Array(ab, n * 12, n), \
                 f2: new Float64Array(ab, 0, n), \
                 f3: new Int32Array(ab, n * 8, n)"
            ),
            "{alloc_js}"
        );

        let shrink_item = out
            .iter()
            .find(|i| i.name == layout.shrink_name)
            .expect("shrink");
        assert!(shrink_item.refs.contains(&layout.alloc_name));
        assert!(
            shrink_item
                .js
                .contains("const nb = $__mires_soa_alloc_0(target);")
                && shrink_item
                    .js
                    .contains("nb.f2.set(old.f2.subarray(0, target));"),
            "{}",
            shrink_item.js
        );
    }

    #[test]
    fn soa_grow_clamps_small_nonzero_cap_to_min_cap() {
        let layout = SoaLayout {
            elem_ty: TypeId(1),
            root: flat_root(TypeId(1), &[("x", TypeId(2)), ("y", TypeId(3))]),
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: TypeId(2),
                    scalar: SoaScalar::F64,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: TypeId(3),
                    scalar: SoaScalar::F64,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(16).expect("non-zero"),
            min_cap: 4,
            max_elems: 2_147_483_647 / 16,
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

        let referenced = BTreeSet::from([layout.grow_name.clone()]);
        let needed = SoaHelperSet::for_layout(&layout, &referenced);
        let mut out = Vec::new();
        emit_soa_helpers(&layout, needed, &BTreeSet::new(), &mut out);

        let grow_js = &out
            .iter()
            .find(|i| i.name == layout.grow_name)
            .expect("grow")
            .js;
        assert!(
            grow_js.contains("let next = Math.max(cap * 2, 4);"),
            "grow must clamp small caps to min_cap like reserve:\n{grow_js}"
        );

        let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
        for item in &out {
            program.push_str(&item.js);
        }
        program.push_str(
            "\nfor (const [startCap, expectedNext] of [[0, 4], [1, 4], [2, 4], [3, 6], [4, 8]]) {\n\
               const buf = $__mires_soa_alloc_0(startCap);\n\
               for (let i = 0; i < startCap; i++) { buf.f0[i] = i + 1.5; buf.f1[i] = -(i + 2.5); }\n\
               const v = { buf, len: startCap };\n\
               const nb = $__mires_soa_grow_0(v);\n\
               if (nb.f0.length !== expectedNext || nb.f1.length !== expectedNext) {\n\
                 throw new Error(`startCap=${startCap}: got ${nb.f0.length}, expected ${expectedNext}`);\n\
               }\n\
               for (let i = 0; i < startCap; i++) {\n\
                 if (nb.f0[i] !== i + 1.5 || nb.f1[i] !== -(i + 2.5)) {\n\
                   throw new Error(`data corruption at startCap=${startCap}, i=${i}`);\n\
                 }\n\
               }\n\
             }\n\
             console.log('GROW_OK');\n",
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&program)
            .output()
            .expect("run node");
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("GROW_OK"),
            "node execution failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            program
        );
    }

    #[test]
    fn pin_soa_component_pins_edge_copy_loop_phi_even_in_same_block() {
        use crate::jir::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef, ValueId};
        use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind,
        };
        use crate::jir::{Interns, OriginId};
        use crate::jsast;
        use crate::lower::plan::{CopyOperand, EdgeCopy, EdgeKey, Plan};
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::default();
        let u32_ty = TypeId(0);
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                is_freeze: false,
            },
        });
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 9,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
            values: IndexVec::from(vec![
                ValueDef {
                    ty: u32_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: u32_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: u32_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Return(Some(ValueId(0))),
            }]),
        };
        let mut plan = Plan::default();
        plan.names.insert(ValueId(0), "a_formal".to_owned());
        plan.names.insert(ValueId(1), "i_phi".to_owned());
        plan.names.insert(ValueId(2), "local_idx".to_owned());
        plan.copies.insert(
            EdgeKey::new(RBlockId(0), 0),
            vec![EdgeCopy {
                dst: CopyOperand::Value(ValueId(1)),
                src: CopyOperand::Value(ValueId(2)),
            }],
        );
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::new("soa_pin_test".to_owned()),
            None,
        );
        let mut cx = super::JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        // 1. Immutable formal param stays unpinned.
        let mut s_formal = Vec::new();
        let e_formal = cx.pin_soa_component(jsast::id("a_formal"), true, &mut s_formal);
        assert!(s_formal.is_empty());
        assert_eq!(jsast::expr_to_string(&e_formal), "a_formal");

        // 2. Single-def non-PHI local in same block stays unpinned.
        let mut s_local = Vec::new();
        let e_local = cx.pin_soa_component(jsast::id("local_idx"), true, &mut s_local);
        assert!(s_local.is_empty());
        assert_eq!(jsast::expr_to_string(&e_local), "local_idx");

        // 3. Loop PHI written by an EdgeCopy MUST be pinned to a fresh temp even when
        //    `all_same_block == true` (otherwise backedge `i_phi = i_phi + 1` clobbers it!).
        let mut s_phi = Vec::new();
        let e_phi = cx.pin_soa_component(jsast::id("i_phi"), true, &mut s_phi);
        assert_eq!(s_phi.len(), 1, "edge-copy dst PHI must be snapshotted");
        assert_ne!(jsast::expr_to_string(&e_phi), "i_phi");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "self-contained JIR fixture verifying SoA transparent-newtype field projection"
    )]
    fn soa_transparent_newtype_wrapper_projects_inner_fields_soundly() {
        use crate::jir::interns::Interns;
        use crate::jir::repr::{
            Carrier, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use crate::jir::types::{
            FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, TransparentField,
            TypeDescriptor, TypeKind,
        };
        use crate::jir::OriginId;
        use crate::lower::fuse;
        use crate::plan::soa_vec::{SoaField, SoaFields, SoaLayout, SoaPlan, SoaScalar};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::new();
        let s_key_data = interns.intern_str("KeyData");
        let s_default_key = interns.intern_str("DefaultKey");
        let s_idx = interns.intern_str("idx");
        let s_ver = interns.intern_str("version");

        let t_u32 = TypeId(1);
        let t_key_data = TypeId(2);
        let t_default_key = TypeId(3);
        let t_ref_default_key = TypeId(4);

        let mk_desc = |id: u128, kind: TypeKind, size: u64, is_indirect: bool| {
            let int = match kind {
                TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
                _ => None,
            };
            TypeDescriptor {
                id: TypeId(id),
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    is_indirect,
                    needs_clone: is_indirect,
                    peeled: TypeId(id),
                    transparent: None,
                    crosses_transparent_union: false,
                    byte_element: false,
                    shape: match int {
                        Some(i) => mires_object::jir::types::JsShape::Int(i),
                        None => mires_object::jir::types::JsShape::Plain,
                    },
                    is_freeze: false,
                },
            }
        };

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_key_data,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_idx),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_ver),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
            true,
        ));
        let mut wrap_desc = mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_default_key,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_key_data,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            8,
            true,
        );
        wrap_desc.js.peeled = t_key_data;
        wrap_desc.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_key_data,
        });
        interns.types.insert(wrap_desc);
        interns.types.insert(mk_desc(
            4,
            TypeKind::Reference {
                mutable: false,
                pointee: t_default_key,
            },
            4,
            false,
        ));

        let layout = SoaLayout {
            elem_ty: t_key_data,
            root: flat_root(t_key_data, &[("idx", t_u32), ("version", t_u32)]),
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: t_u32,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: t_u32,
                    scalar: SoaScalar::U32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(8).expect("non-zero"),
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
        let mut layouts = std::collections::BTreeMap::new();
        layouts.insert(t_key_data, layout);
        let soa_plan = SoaPlan::from_layouts_for_test(layouts);

        // `fn read_key(p: &DefaultKey) -> u32`:
        //   v1 = Deref(p)           // DefaultKey
        //   v2 = Field(v1, 0)       // KeyData (transparent unwrap — MUST NOT read `f0`!)
        //   v3 = Field(v2, 1)       // version: u32 (MUST read `f1`!)
        //   v4 = Field(v2, 0)       // idx: u32 (second use of v2 prevents inlining v2!)
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_default_key],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
            values: IndexVec::from(vec![
                ValueDef {
                    ty: t_ref_default_key,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: t_default_key,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: t_key_data,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: t_u32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: t_u32,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Deref(ValueId(0)),
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 1,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };

        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::new("read_key".to_owned()),
            None,
        );
        let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let _plans_1 = crate::lower::WholeProgramPlans {
            soa: Some(&soa_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = super::JsCx::for_test(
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
        cx.state.bind_soa(
            ValueId(0),
            super::SoaBinding::Elem(super::SoaElemRef {
                buf: jsast::id("K"),
                off: jsast::id("L"),
            }),
        );

        // Lowering `v2 = Field(Deref(p), 0)` (transparent unwrap of SoA newtype `DefaultKey`)
        // MUST materialize the full inner `KeyData` struct `{ idx: K.f0[L], version: K.f1[L] }`,
        // NEVER the scalar `K.f0[L]`.
        let stmts_v2 = cx
            .op_stmts(&func.blocks[mires_jir_ssa::repr::RBlockId(0)].plain_ops[1])
            .expect("lower v2 ok");
        let js_v2: String = stmts_v2.iter().map(jsast::stmt_to_string).collect();
        assert!(
            js_v2.contains("K.f0[L]") && js_v2.contains("K.f1[L]"),
            "transparent unwrap (*p).0 on SoA newtype must materialize full inner struct, got: {js_v2}"
        );

        // Place walk `[Deref, Field(0: KeyData), Field(1: version)]` must also land on `K.f1[L]`.
        let walk = cx
            .walk_place(
                &Root::Value(ValueId(0)),
                &[
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_key_data,
                    },
                    Proj::Field {
                        field: 1,
                        ty: t_u32,
                    },
                ],
            )
            .expect("walk_place succeeds");
        assert_eq!(
            jsast::expr_to_string(&cx.read_place(&walk.place)),
            "K.f1[L]",
            "walk_place across transparent SoA newtype must project f1"
        );
    }
}
