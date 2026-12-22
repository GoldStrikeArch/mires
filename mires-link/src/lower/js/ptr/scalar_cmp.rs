//! Pre-lowering typed SSA analysis for scalar integer/`bool`/`char` `compare_bytes == 0 / != 0`.
//!
//! When `opts.is_optimized()`, `heap.is_unregistered_typed_heap()`,
//! `!heap.non_rc_raw_alloc_reachable`, and `!byte_views_plan.raw_byte_derefs()`, a
//! `compare_bytes(a, b, n)` whose result is only compared against `0` (`== 0` / `!= 0` /
//! `Switch(0)`) and whose pointer operands originate from same-type bijective scalar (`i8`/`u8`/
//! `i16`/`u16`/`i32`/`u32`/`bool`/`char`) pointers/slices with an exact element count lowers
//! directly to an inline element equality loop, skipping single-use `PtrToPtr` casts (`__rt.scale`)
//! and omitting `__rt.compare_bytes`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{IntRepr, IntWidth, PointerForm, TypeId, TypeKind, TypeTable};
use mires_object::opts::Opts;

use super::super::value;
use super::ptr_to_int::{
    const_scalar_u32, has_intervening_effect, is_32_num_int, is_non_mutating_between,
};

/// Element count resolved for a scalar `compare_bytes == 0 / != 0` intrinsic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum ScalarCompareLen {
    /// Exact compile-time element count (`bytes / S`).
    Const(u32),
    /// Exact element count SSA value (already in element units, zero wrapping hazard).
    Value(ValueId),
    /// Slice pointer whose `$l` metadata gives the exact element count (`size_of_val`).
    SliceLen(ValueId),
    /// Byte-count SSA value proven to be a multiple of `S = 1 << shift` (`shift` in `{1, 2}`),
    /// divided via `bytes_v >>> shift` (exact even when `len * S` wrapped mod `2^32`).
    ShiftedValue { bytes_v: ValueId, shift: u32 },
}

/// Direct inline scalar equality lowering plan for one `compare_bytes` intrinsic op.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct ScalarCompareEqPlan {
    pub src_a: ValueId,
    pub src_b: ValueId,
    pub len: ScalarCompareLen,
}

/// Precomputed per-function typed SSA plan for scalar `compare_bytes == 0 / != 0`.
#[derive(Default)]
pub(in super::super) struct ScalarCompareEqAnalysis {
    pub compare_ops: BTreeMap<ValueId, ScalarCompareEqPlan>,
    pub skipped_ops: BTreeSet<ValueId>,
}

impl ScalarCompareEqAnalysis {
    /// Whether `value` is a skipped `PtrToPtr`/copy/length op that needs no `let` binding.
    pub(in super::super) fn is_skipped_decl(&self, value: ValueId) -> bool {
        self.skipped_ops.contains(&value)
    }
}

/// Returns `Some((peeled_ty, byte_size))` iff `ty` is a zero-padding, bijective JS-value scalar:
/// 8/16/32-bit `IntRepr::Number` integer, `bool`, or `char`. Strictly excludes floats (`-0.0`/`NaN`),
/// 64/128-bit integers, indirect aggregates, and ZSTs.
fn bijective_scalar_elem(table: &TypeTable, ty: TypeId) -> Option<(TypeId, u64)> {
    let peeled = table.peeled(ty);
    if table.is_indirect(ty) || table.is_indirect(peeled) || table.is_zst(peeled) {
        return None;
    }
    let desc = table.get(peeled)?;
    let size = desc.layout.size()?;
    let ok = match desc.kind {
        TypeKind::Integer { width, .. } => {
            table.int_repr(peeled) == IntRepr::Number
                && matches!(width, IntWidth::W8 | IntWidth::W16 | IntWidth::W32)
                && size == u64::from(width.bits() / 8)
        }
        TypeKind::Bool => size == 1,
        TypeKind::Char => size == 4,
        _ => false,
    };
    ok.then_some((peeled, size))
}

/// Returns `Some((peeled_elem_ty, elem_size))` iff `ty` is a `{ $b, $o }` slot or `{ $b, $o, $l }`
/// fat-slice pointer/reference to a bijective scalar `T` or `[T]`. Excludes `&str`, `&[T; N]`,
/// `*const [T; N]`, `&dyn`, and indirect aggregate references.
fn slot_or_slice_scalar_elem(table: &TypeTable, ty: TypeId) -> Option<(TypeId, u64)> {
    let peeled = table.peeled(ty);
    if table
        .pointer_form(peeled)
        .is_some_and(|form| !matches!(form, PointerForm::Slot | PointerForm::FatSlice))
    {
        return None;
    }
    let (TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        value::kind(table, peeled)?
    else {
        return None;
    };
    match value::kind(table, table.peeled(*pointee)) {
        Some(TypeKind::Slice(el)) => bijective_scalar_elem(table, *el),
        _ => bijective_scalar_elem(table, *pointee),
    }
}

fn is_unsigned_32_num_int(table: &TypeTable, ty: TypeId) -> bool {
    is_32_num_int(table, ty) == Some(false)
}

fn is_unsigned_num_int_le32(table: &TypeTable, ty: TypeId) -> Option<u32> {
    if table.int_repr(ty) != IntRepr::Number {
        return None;
    }
    match table.int_info(ty) {
        Some((false, bits)) if bits <= 32 => Some(bits),
        _ => None,
    }
}

struct ScalarCmpCx<'a> {
    func: &'a Func,
    plan: &'a super::super::Plan,
    table: &'a TypeTable,
    interns: &'a Interns,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    byte_string_views: &'a IndexVec<ValueId, Option<super::super::ByteView>>,
    op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: IndexVec<ValueId, Vec<RBlockId>>,
    preds: IndexVec<RBlockId, Vec<RBlockId>>,
}

struct PtrOrigin {
    src: ValueId,
    elem_ty: TypeId,
    elem_size: u64,
    skipped: Vec<ValueId>,
}

impl ScalarCmpCx<'_> {
    fn has_byte_string_view(&self, v: ValueId) -> bool {
        self.byte_string_views
            .get(v)
            .and_then(Option::as_ref)
            .is_some()
    }

    fn const_u32(&self, v: ValueId) -> Option<u32> {
        const_scalar_u32(self.func, self.table, self.defs, v)
    }

    fn is_zero_const(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some((bi, oi)) = self.defs.get(v).copied().flatten() else {
                return false;
            };
            let Some(op) = self.func.blocks[RBlockId(bi)].op(oi as usize) else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return false,
            }
        }
        false
    }

    fn only_used_for_zero_equality(&self, cmp_res: ValueId) -> bool {
        let mut visited: BTreeSet<ValueId> = BTreeSet::from([cmp_res]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([cmp_res]);
        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let Some(op) = self.func.blocks[ub].op(ui) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert(res) {
                            queue.push_back(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } if *src == cur && is_32_num_int(self.table, *to).is_some() => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if visited.insert(res) {
                            queue.push_back(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } if (*l == cur) ^ (*r == cur) => {
                        let other = if *l == cur { *r } else { *l };
                        if !self.is_zero_const(other) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            for &tb in &self.term_uses[cur] {
                match &self.func.blocks[tb].term {
                    RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } => {
                        if *scrut == cur && !(cases.len() == 1 && cases[0].value == 0) {
                            return false;
                        }
                        for (target, args) in self.func.blocks[tb].term.edges() {
                            let Some(t_blk) = self.func.blocks.get(target) else {
                                return false;
                            };
                            for (idx, &arg) in args.iter().enumerate() {
                                if arg == cur {
                                    let Some(&param) = t_blk.params.get(idx) else {
                                        return false;
                                    };
                                    if visited.insert(param) {
                                        queue.push_back(param);
                                    }
                                }
                            }
                        }
                        let _ = default;
                    }
                    RTerm::Goto(_) | RTerm::Invoke { .. } => {
                        for (target, args) in self.func.blocks[tb].term.edges() {
                            let Some(t_blk) = self.func.blocks.get(target) else {
                                return false;
                            };
                            for (idx, &arg) in args.iter().enumerate() {
                                if arg == cur {
                                    let Some(&param) = t_blk.params.get(idx) else {
                                        return false;
                                    };
                                    if visited.insert(param) {
                                        queue.push_back(param);
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
                }
            }
        }
        true
    }

    fn only_used_at(&self, v: ValueId, expected: (RBlockId, usize)) -> bool {
        if !self.term_uses[v].is_empty() {
            return false;
        }
        let mut saw_expected = false;
        for &(ub, ui) in &self.op_uses[v] {
            if (ub, ui) == expected {
                saw_expected = true;
                continue;
            }
            let is_noop_drop = self.func.blocks[ub].op(ui).is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
            });
            if !is_noop_drop {
                return false;
            }
        }
        saw_expected
    }

    /// True if there are no mutating effects along `(from_blk, from_idx) -> (to_blk, to_idx)`.
    /// Supports same-block and single-predecessor direct edge transitions (`to_blk` entered solely
    /// from `from_blk`).
    fn path_effect_free(
        &self,
        from_blk: RBlockId,
        from_idx: usize,
        to_blk: RBlockId,
        to_idx: usize,
    ) -> bool {
        if from_blk == to_blk {
            return from_idx < to_idx
                && !has_intervening_effect(self.func, self.interns, to_blk, from_idx, to_idx);
        }
        if self.preds[to_blk].as_slice() != [from_blk] {
            return false;
        }
        let from_count = self.func.blocks[from_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[from_blk].term,
                RTerm::Invoke { .. }
            ));
        if has_intervening_effect(self.func, self.interns, from_blk, from_idx, from_count) {
            return false;
        }
        for idx in 0..to_idx {
            if let Some(op) = self.func.blocks[to_blk].op(idx) {
                if !is_non_mutating_between(op, self.interns) {
                    return false;
                }
            }
        }
        true
    }

    /// Verifies `val` (which was live at `(from_blk, from_idx)`) is safe to read at
    /// `(to_blk, to_idx)`: its JS variable name is never overwritten along the path, and if `val`
    /// is inline it is defined in `to_blk` with no intervening effect before `to_idx`.
    fn value_live_at(
        &self,
        val: ValueId,
        from_blk: RBlockId,
        from_idx: usize,
        to_blk: RBlockId,
        to_idx: usize,
    ) -> bool {
        if self.plan.inline.contains(&val) {
            if from_blk != to_blk {
                return false;
            }
            let Some((bi, oi)) = self.defs.get(val).copied().flatten() else {
                return false;
            };
            let db = RBlockId(bi);
            let di = oi as usize;
            return db == to_blk
                && di < to_idx
                && !has_intervening_effect(self.func, self.interns, to_blk, di, to_idx);
        }
        let Some(name) = self.plan.names.get(&val) else {
            return false;
        };
        let overwrites = |op: &Op| {
            op.result
                .is_some_and(|r| r != val && self.plan.names.get(&r).is_some_and(|n| n == name))
        };
        if from_blk == to_blk {
            for idx in (from_idx + 1)..to_idx {
                if self.func.blocks[to_blk].op(idx).is_some_and(overwrites) {
                    return false;
                }
            }
            return true;
        }
        if self.preds[to_blk].as_slice() != [from_blk] {
            return false;
        }
        if self.func.blocks[to_blk]
            .params
            .iter()
            .any(|p| *p != val && self.plan.names.get(p).is_some_and(|n| n == name))
        {
            return false;
        }
        if self.func.blocks[from_blk]
            .all_ops()
            .skip(from_idx + 1)
            .any(overwrites)
        {
            return false;
        }
        for idx in 0..to_idx {
            if self.func.blocks[to_blk].op(idx).is_some_and(overwrites) {
                return false;
            }
        }
        true
    }

    /// Conservatively checks whether a 1-byte pointer `v` originates (through copies, moves, or
    /// same-byte casts) from a type-changing cast/transmute (e.g. `*const i32 -> *const u8` or
    /// `*const Struct -> *const u8`) or a non-entry block param phi (which could carry a scaled
    /// pointer). Returns `true` if `v` MUST be rejected rather than treated as an unscaled byte ptr.
    fn may_originate_from_scaled_or_foreign_cast(
        &self,
        mut v: ValueId,
        expected_elem: TypeId,
    ) -> bool {
        for _ in 0..8 {
            let Some((bi, oi)) = self.defs.get(v).copied().flatten() else {
                // Only entry-block function parameters are guaranteed non-scaled when
                // `!raw_byte_derefs` (intra-function block-param phis can carry Proxy-free `scale`).
                return !self
                    .func
                    .blocks
                    .get(RBlockId(0))
                    .is_some_and(|entry| entry.params.contains(&v));
            };
            let Some(op) = self.func.blocks[RBlockId(bi)].op(oi as usize) else {
                return true;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref]
                    && slot_or_slice_scalar_elem(self.table, self.func.values[*src].ty)
                        .is_some_and(|(t, _)| t == expected_elem) =>
                {
                    v = *src;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: src,
                    from,
                    ..
                } => {
                    if slot_or_slice_scalar_elem(self.table, *from)
                        .is_some_and(|(t, _)| t == expected_elem)
                    {
                        v = *src;
                    } else if matches!(
                        op.kind,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            ..
                        }
                    ) && matches!(
                        value::pointee_of(self.table, self.table.peeled(*from))
                            .and_then(|pt| value::kind(self.table, self.table.peeled(pt))),
                        Some(TypeKind::Array { element, .. })
                            if self.table.peeled(*element) == expected_elem
                    ) {
                        // `ArrayToPointer` (`*const [u8; N] -> *const u8`) produces a plain slot.
                        return false;
                    } else {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    ..
                } => {
                    return !slot_or_slice_scalar_elem(self.table, *from)
                        .is_some_and(|(t, _)| t == expected_elem);
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
                {
                    return true;
                }
                _ => return false,
            }
        }
        true
    }

    fn resolve_ptr_origin(&self, arg: ValueId, cb: RBlockId, ci: usize) -> Option<PtrOrigin> {
        if self.func.values[arg].carrier != Carrier::Baseline || self.has_byte_string_view(arg) {
            return None;
        }
        let (mut cur_elem, mut cur_size) =
            slot_or_slice_scalar_elem(self.table, self.func.values[arg].ty)?;
        let mut cur = arg;
        let mut expected_user = (cb, ci);
        let mut skipped: Vec<ValueId> = Vec::new();
        let mut earliest: Option<(RBlockId, usize)> = None;
        let mut crossed_type = false;

        for _ in 0..8 {
            let Some((bi, oi)) = self.defs.get(cur).copied().flatten() else {
                if !crossed_type
                    && !self
                        .func
                        .blocks
                        .get(RBlockId(0))
                        .is_some_and(|entry| entry.params.contains(&cur))
                {
                    return None;
                }
                break;
            };
            let db = RBlockId(bi);
            let di = oi as usize;
            let op = self.func.blocks[db].op(di)?;
            let can_skip =
                self.only_used_at(cur, expected_user) && self.path_effect_free(db, di, cb, ci);

            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if self.func.values[*src].carrier != Carrier::Baseline
                        || self.has_byte_string_view(*src)
                    {
                        return None;
                    }
                    if can_skip {
                        skipped.push(cur);
                        earliest = Some((db, di));
                        expected_user = (db, di);
                        cur = *src;
                        continue;
                    }
                    if !crossed_type
                        && self.may_originate_from_scaled_or_foreign_cast(*src, cur_elem)
                    {
                        return None;
                    }
                    break;
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref] => {
                    if self.func.values[*src].carrier == Carrier::Baseline
                        && !self.has_byte_string_view(*src)
                        && slot_or_slice_scalar_elem(self.table, self.func.values[*src].ty)
                            == Some((cur_elem, cur_size))
                        && can_skip
                    {
                        skipped.push(cur);
                        earliest = Some((db, di));
                        expected_user = (db, di);
                        cur = *src;
                        continue;
                    }
                    break;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    if self.func.values[*src].carrier != Carrier::Baseline
                        || self.has_byte_string_view(*src)
                    {
                        return None;
                    }
                    if can_skip {
                        skipped.push(cur);
                        earliest = Some((db, di));
                        expected_user = (db, di);
                        cur = *src;
                        continue;
                    }
                    if !crossed_type
                        && self.may_originate_from_scaled_or_foreign_cast(*src, cur_elem)
                    {
                        return None;
                    }
                    break;
                }
                OpKind::Cast {
                    kind: kind @ (CastKind::PtrToPtr | CastKind::PointerCoercion),
                    v: src,
                    from,
                    ..
                } => {
                    if self.func.values[*src].carrier != Carrier::Baseline
                        || self.has_byte_string_view(*src)
                    {
                        return None;
                    }
                    let from_sc = slot_or_slice_scalar_elem(self.table, *from);
                    if !crossed_type {
                        let Some((ft, fs)) = from_sc else {
                            // `ArrayToPointer` (`*const [u8; N] -> *const u8`) produces a plain
                            // unscaled byte slot, so stop before it; any `PtrToPtr` from a
                            // non-bijective type (float/struct/i64/array) must fail closed.
                            let is_same_byte_array_decay = *kind == CastKind::PointerCoercion
                                && matches!(
                                    value::pointee_of(self.table, self.table.peeled(*from))
                                        .and_then(|pt| value::kind(self.table, self.table.peeled(pt))),
                                    Some(TypeKind::Array { element, .. })
                                        if self.table.peeled(*element) == cur_elem
                                );
                            if is_same_byte_array_decay {
                                break;
                            }
                            return None;
                        };
                        if ft == cur_elem {
                            if can_skip {
                                skipped.push(cur);
                                earliest = Some((db, di));
                                expected_user = (db, di);
                                cur = *src;
                                continue;
                            }
                            if self.may_originate_from_scaled_or_foreign_cast(*src, cur_elem) {
                                return None;
                            }
                            break;
                        }
                        if *kind != CastKind::PtrToPtr || !can_skip {
                            return None;
                        }
                        cur_elem = ft;
                        cur_size = fs;
                        crossed_type = true;
                        skipped.push(cur);
                        earliest = Some((db, di));
                        expected_user = (db, di);
                        cur = *src;
                        continue;
                    }
                    if from_sc == Some((cur_elem, cur_size)) && can_skip {
                        skipped.push(cur);
                        earliest = Some((db, di));
                        expected_user = (db, di);
                        cur = *src;
                        continue;
                    }
                    break;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    ..
                } => {
                    if !crossed_type
                        && slot_or_slice_scalar_elem(self.table, *from)
                            != Some((cur_elem, cur_size))
                    {
                        return None;
                    }
                    break;
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
                {
                    if !crossed_type {
                        return None;
                    }
                    break;
                }
                _ => break,
            }
        }

        if let Some((eb, ei)) = earliest {
            if !self.value_live_at(cur, eb, ei, cb, ci) {
                return None;
            }
        }

        Some(PtrOrigin {
            src: cur,
            elem_ty: cur_elem,
            elem_size: cur_size,
            skipped,
        })
    }

    fn is_slice_ptr_metadata(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some((bi, oi)) = self.defs.get(v).copied().flatten() else {
                return false;
            };
            let Some(op) = self.func.blocks[RBlockId(bi)].op(oi as usize) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: ptr,
                    ..
                } => {
                    let pt =
                        value::pointee_of(self.table, self.table.peeled(self.func.values[*ptr].ty));
                    return pt.is_some_and(|p| {
                        matches!(
                            value::kind(self.table, self.table.peeled(p)),
                            Some(TypeKind::Slice(_))
                        )
                    });
                }
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("ptr_metadata") && args.len() == 1 =>
                {
                    let pt = value::pointee_of(
                        self.table,
                        self.table.peeled(self.func.values[args[0]].ty),
                    );
                    return pt.is_some_and(|p| {
                        matches!(
                            value::kind(self.table, self.table.peeled(p)),
                            Some(TypeKind::Slice(_))
                        )
                    });
                }
                _ => return false,
            }
        }
        false
    }

    fn resolve_elem_len(
        &self,
        arg_n: ValueId,
        elem_ty: TypeId,
        elem_size: u64,
        cb: RBlockId,
        ci: usize,
    ) -> Option<(ScalarCompareLen, Vec<ValueId>)> {
        let size_u32 = u32::try_from(elem_size).ok()?;
        if let Some(bytes) = self.const_u32(arg_n) {
            if bytes % size_u32 != 0 {
                return None;
            }
            return Some((ScalarCompareLen::Const(bytes / size_u32), Vec::new()));
        }
        if elem_size == 1 {
            return Some((ScalarCompareLen::Value(arg_n), Vec::new()));
        }
        if !elem_size.is_power_of_two() {
            return None;
        }
        let shift = elem_size.trailing_zeros();

        let mut cur = arg_n;
        let mut expected_user = (cb, ci);
        let mut chain_skipped: Vec<ValueId> = Vec::new();
        let mut all_skippable = true;

        for _ in 0..8 {
            if let Some(bytes) = self.const_u32(cur) {
                if bytes % size_u32 != 0 {
                    return None;
                }
                let skipped = if all_skippable {
                    chain_skipped
                } else {
                    Vec::new()
                };
                return Some((ScalarCompareLen::Const(bytes / size_u32), skipped));
            }
            let (bi, oi) = self.defs.get(cur).copied().flatten()?;
            let db = RBlockId(bi);
            let di = oi as usize;
            let op = self.func.blocks[db].op(di)?;
            let step_skippable = all_skippable
                && self.only_used_at(cur, expected_user)
                && self.path_effect_free(db, di, cb, ci);

            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    all_skippable = step_skippable;
                    if all_skippable {
                        chain_skipped.push(cur);
                        expected_user = (db, di);
                    }
                    cur = *src;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                } => {
                    let fb = is_unsigned_num_int_le32(self.table, *from)?;
                    let tb = is_unsigned_num_int_le32(self.table, *to)?;
                    if tb < fb {
                        return None;
                    }
                    all_skippable = step_skippable;
                    if all_skippable {
                        chain_skipped.push(cur);
                        expected_user = (db, di);
                    }
                    cur = *src;
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } if self.interns.str(*name) == Some("size_of_val") && args.len() == 1 => {
                    let slice_ty = *types.first()?;
                    let Some(TypeKind::Slice(el)) =
                        value::kind(self.table, self.table.peeled(slice_ty))
                    else {
                        return None;
                    };
                    if self.table.peeled(*el) != elem_ty {
                        return None;
                    }
                    let slice_arg = args[0];
                    if step_skippable
                        && !self.plan.inline.contains(&slice_arg)
                        && !self.has_byte_string_view(slice_arg)
                        && self.value_live_at(slice_arg, db, di, cb, ci)
                    {
                        chain_skipped.push(cur);
                        return Some((ScalarCompareLen::SliceLen(slice_arg), chain_skipped));
                    }
                    return Some((
                        ScalarCompareLen::ShiftedValue {
                            bytes_v: arg_n,
                            shift,
                        },
                        Vec::new(),
                    ));
                }
                OpKind::Binary {
                    op: bop @ (BinaryOp::Mul | BinaryOp::MulUnchecked),
                    l,
                    r,
                    ty,
                } if is_unsigned_32_num_int(self.table, *ty) => {
                    let len_v = if self.const_u32(*r) == Some(size_u32) {
                        *l
                    } else if self.const_u32(*l) == Some(size_u32) {
                        *r
                    } else {
                        return None;
                    };
                    let no_wrap =
                        *bop == BinaryOp::MulUnchecked || self.is_slice_ptr_metadata(len_v);
                    if no_wrap && step_skippable && self.value_live_at(len_v, db, di, cb, ci) {
                        chain_skipped.push(cur);
                        return Some((ScalarCompareLen::Value(len_v), chain_skipped));
                    }
                    return Some((
                        ScalarCompareLen::ShiftedValue {
                            bytes_v: arg_n,
                            shift,
                        },
                        Vec::new(),
                    ));
                }
                OpKind::Binary {
                    op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                    l,
                    r,
                    ty,
                } if is_unsigned_32_num_int(self.table, *ty)
                    && self.const_u32(*r) == Some(shift) =>
                {
                    let len_v = *l;
                    if self.is_slice_ptr_metadata(len_v)
                        && step_skippable
                        && self.value_live_at(len_v, db, di, cb, ci)
                    {
                        chain_skipped.push(cur);
                        return Some((ScalarCompareLen::Value(len_v), chain_skipped));
                    }
                    return Some((
                        ScalarCompareLen::ShiftedValue {
                            bytes_v: arg_n,
                            shift,
                        },
                        Vec::new(),
                    ));
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && matches!(
                            self.interns.str(*name),
                            Some("unchecked_mul" | "wrapping_mul")
                        )
                        && is_unsigned_32_num_int(self.table, self.func.values[args[0]].ty)
                        && is_unsigned_32_num_int(self.table, self.func.values[args[1]].ty) =>
                {
                    let len_v = if self.const_u32(args[1]) == Some(size_u32) {
                        args[0]
                    } else if self.const_u32(args[0]) == Some(size_u32) {
                        args[1]
                    } else {
                        return None;
                    };
                    let no_wrap = self.interns.str(*name) == Some("unchecked_mul")
                        || self.is_slice_ptr_metadata(len_v);
                    if no_wrap && step_skippable && self.value_live_at(len_v, db, di, cb, ci) {
                        chain_skipped.push(cur);
                        return Some((ScalarCompareLen::Value(len_v), chain_skipped));
                    }
                    return Some((
                        ScalarCompareLen::ShiftedValue {
                            bytes_v: arg_n,
                            shift,
                        },
                        Vec::new(),
                    ));
                }
                OpKind::Field { base, field: 0, .. } => {
                    let (mbi, moi) = self.defs.get(*base).copied().flatten()?;
                    let mul_op = self.func.blocks[RBlockId(mbi)].op(moi as usize)?;
                    let OpKind::Binary {
                        op: BinaryOp::MulWithOverflow,
                        l,
                        r,
                        ty,
                    } = &mul_op.kind
                    else {
                        return None;
                    };
                    if !is_unsigned_32_num_int(self.table, *ty) {
                        return None;
                    }
                    if self.const_u32(*l) != Some(size_u32) && self.const_u32(*r) != Some(size_u32)
                    {
                        return None;
                    }
                    return Some((
                        ScalarCompareLen::ShiftedValue {
                            bytes_v: arg_n,
                            shift,
                        },
                        Vec::new(),
                    ));
                }
                _ => return None,
            }
        }
        None
    }
}

/// Shared per-function SSA inputs and whole-program gates for [`analyze_scalar_compare_eq`].
pub(in super::super) struct ScalarCompareEqInputs<'a> {
    pub(in super::super) func: &'a Func,
    pub(in super::super) plan: &'a super::super::Plan,
    pub(in super::super) table: &'a TypeTable,
    pub(in super::super) interns: &'a Interns,
    pub(in super::super) opts: &'a Opts,
    pub(in super::super) heap: &'a crate::analysis::heap::HeapPlan,
    pub(in super::super) byte_views_plan: crate::analysis::byte_views::ByteViewPlan,
    pub(in super::super) defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    pub(in super::super) byte_string_views: &'a IndexVec<ValueId, Option<super::super::ByteView>>,
}

/// Analyzes typed SSA `compare_bytes` intrinsics whose results are only tested against `0`
/// (`== 0` / `!= 0` / `Switch(0)`) to lower same-type scalar (`i8`/`u8`/`i16`/`u16`/`i32`/`u32`/
/// `bool`/`char`) equality directly inline without `__rt.scale` or `__rt.compare_bytes`.
pub(in super::super) fn analyze_scalar_compare_eq(
    inputs: &ScalarCompareEqInputs<'_>,
) -> ScalarCompareEqAnalysis {
    let ScalarCompareEqInputs {
        func,
        plan,
        table,
        interns,
        opts,
        heap,
        byte_views_plan,
        defs,
        byte_string_views,
    } = *inputs;
    if !(opts.is_optimized()
        && heap.is_unregistered_typed_heap()
        && !heap.non_rc_raw_alloc_reachable()
        && !byte_views_plan.raw_byte_derefs())
    {
        return ScalarCompareEqAnalysis::default();
    }

    let mut candidates: Vec<(ValueId, RBlockId, usize, ValueId, ValueId, ValueId)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            let Some(res) = op.result else { continue };
            if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                if args.len() == 3 && interns.str(*name) == Some("compare_bytes") {
                    candidates.push((res, bi, oi, args[0], args[1], args[2]));
                }
            }
        }
    }
    if candidates.is_empty() {
        return ScalarCompareEqAnalysis::default();
    }

    let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut term_uses: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_fn(func.values.len(), |_| Vec::new());
    let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_fn(func.blocks.len(), |_| Vec::new());
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            let list = &mut term_uses[v];
            if list.last().copied() != Some(bi) {
                list.push(bi);
            }
        });
        for (target, _) in block.term.edges() {
            let list = &mut preds[target];
            if !list.contains(&bi) {
                list.push(bi);
            }
        }
    }

    let cx = ScalarCmpCx {
        func,
        plan,
        table,
        interns,
        defs,
        byte_string_views,
        op_uses,
        term_uses,
        preds,
    };

    let mut out = ScalarCompareEqAnalysis::default();
    for (cmp_res, cb, ci, arg_a, arg_b, arg_n) in candidates {
        if !cx.only_used_for_zero_equality(cmp_res) {
            continue;
        }
        let Some(orig_a) = cx.resolve_ptr_origin(arg_a, cb, ci) else {
            continue;
        };
        let Some(orig_b) = cx.resolve_ptr_origin(arg_b, cb, ci) else {
            continue;
        };
        if orig_a.elem_ty != orig_b.elem_ty || orig_a.elem_size != orig_b.elem_size {
            continue;
        }
        if orig_a.src == orig_b.src && plan.inline.contains(&orig_a.src) {
            continue;
        }
        let Some((len, skipped_len)) =
            cx.resolve_elem_len(arg_n, orig_a.elem_ty, orig_a.elem_size, cb, ci)
        else {
            continue;
        };
        out.compare_ops.insert(
            cmp_res,
            ScalarCompareEqPlan {
                src_a: orig_a.src,
                src_b: orig_b.src,
                len,
            },
        );
        out.skipped_ops.extend(orig_a.skipped);
        out.skipped_ops.extend(orig_b.skipped);
        out.skipped_ops.extend(skipped_len);
    }
    out
}
