//! Dead op/cell sweeping, trivial and dead block-parameter elimination, and value compaction.

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::intrinsic::{BitOpKind, FloatOpKind, IntrinsicId, UncheckedArithOp};
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    Carrier, CellId, Func, FuncMut, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    CallSemantic, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::{is_rematerializable_const_ty, reset_index_vec, substitute, CfgCache, DceScratch};

fn is_pure_host_marker(payload: &HostPayload, interns: &Interns) -> bool {
    let HostPayload::Marker {
        section, helpers, ..
    } = payload
    else {
        return false;
    };
    if !helpers.is_empty() {
        return false;
    }
    interns
        .str(*section)
        .and_then(HostIntrinsic::from_section)
        .is_some_and(|intrinsic| {
            matches!(
                intrinsic,
                HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::IsUndefined
                    | HostIntrinsic::IsNull
                    | HostIntrinsic::Truthy
                    | HostIntrinsic::StrictEq
                    | HostIntrinsic::IsBoolean
                    | HostIntrinsic::IsNumber
                    | HostIntrinsic::IsBigInt
                    | HostIntrinsic::IsString
                    | HostIntrinsic::IsFunction
                    | HostIntrinsic::IsObject
                    | HostIntrinsic::IsInteger
                    | HostIntrinsic::Erase
            )
        })
}

fn is_thin_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::FnPtr { .. }) => true,
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => table
            .get(table.peeled(*pointee))
            .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_))),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ImmutByteStrRef {
    Str,
    U8Slice,
}

fn immut_str_or_u8_slice_ref(table: &TypeTable, ty: TypeId) -> Option<ImmutByteStrRef> {
    let Some(TypeKind::Reference {
        pointee,
        mutable: false,
    }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    else {
        return None;
    };
    match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
        Some(TypeKind::Str) => Some(ImmutByteStrRef::Str),
        Some(TypeKind::Slice(elem)) if table.int_info(*elem) == Some((false, 8)) => {
            Some(ImmutByteStrRef::U8Slice)
        }
        _ => None,
    }
}

/// Strictly non-zombie, side-effect-free `transmute` / `transmute_unchecked` type pairs that
/// [`crate::lower::js`] always lowers cleanly without diagnostics or mutation.
fn is_deletable_pure_transmute(table: &TypeTable, from_ty: TypeId, to_ty: TypeId) -> bool {
    if table.crosses_transparent_union(from_ty) || table.crosses_transparent_union(to_ty) {
        return false;
    }
    let from_p = table.peeled(from_ty);
    let to_p = table.peeled(to_ty);
    if from_p == to_p {
        return true;
    }
    if let (Some(a), Some(b)) = (
        immut_str_or_u8_slice_ref(table, from_ty),
        immut_str_or_u8_slice_ref(table, to_ty),
    ) {
        if a != b {
            return true;
        }
    }
    if is_thin_ptr_ty(table, from_ty) && matches!(table.int_info(to_p), Some((_, 32))) {
        return true;
    }
    let from_int = table.int_info(from_p).map(|(_, bits)| bits);
    let to_int = table.int_info(to_p).map(|(_, bits)| bits);
    if let (Some(a), Some(b)) = (from_int, to_int) {
        return a == b;
    }
    let from_kind = table.get(from_p).map(|d| &d.kind);
    let to_kind = table.get(to_p).map(|d| &d.kind);
    match (from_kind, to_kind) {
        (Some(TypeKind::Float(w)), _) => to_int == Some(w.bits()),
        (_, Some(TypeKind::Float(w))) => from_int == Some(w.bits()),
        (Some(TypeKind::Bool), _) => to_int == Some(8),
        (_, Some(TypeKind::Bool)) => from_int == Some(8),
        (Some(TypeKind::Char), _) => to_int == Some(32),
        (_, Some(TypeKind::Char)) => from_int == Some(32),
        _ => false,
    }
}

/// Strictly pure, non-throwing, non-zombie compiler intrinsics safe to sweep when their result is
/// unused. Never includes `black_box`, `assume`, `abort`, `exact_div`, `unchecked_div`/`rem`,
/// memory loads/stores, atomics, volatiles, or unknown intrinsics.
fn is_deletable_pure_intrinsic(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    name: StrId,
    args: &[ValueId],
    result: ValueId,
) -> bool {
    let Some(id) = IntrinsicId::try_from_interns(interns, name) else {
        return false;
    };
    let Some(res_ty) = func.values.get(result).map(|d| d.ty) else {
        return false;
    };
    let arg_ty = |idx: usize| {
        args.get(idx)
            .and_then(|v| func.values.get(*v))
            .map(|d| d.ty)
    };
    let is_bool = |ty: TypeId| {
        matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        )
    };
    let is_float = |ty: TypeId| {
        matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Float(_))
        )
    };
    match id {
        IntrinsicId::AggregateRawPtr => {
            args.len() == 2
                && table.pointee(res_ty).is_some_and(|pointee| {
                    matches!(
                        table.get(table.peeled(pointee)).map(|d| &d.kind),
                        Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. })
                    )
                })
        }
        IntrinsicId::PtrMetadata => {
            args.len() == 1
                && arg_ty(0)
                    .and_then(|ty| table.pointee(ty))
                    .is_some_and(|pointee| {
                        matches!(
                            table.get(table.peeled(pointee)).map(|d| &d.kind),
                            Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. } | TypeKind::Str)
                        ) || table.get(pointee).is_some_and(|d| d.layout.is_sized())
                            || table.unsized_tail(pointee).is_some()
                    })
        }
        IntrinsicId::Offset | IntrinsicId::ArithOffset | IntrinsicId::PtrMask => {
            args.len() == 2 && arg_ty(0).and_then(|ty| table.pointee(ty)).is_some()
        }
        IntrinsicId::Transmute | IntrinsicId::TransmuteUnchecked => {
            args.len() == 1
                && arg_ty(0)
                    .is_some_and(|from_ty| is_deletable_pure_transmute(table, from_ty, res_ty))
        }
        IntrinsicId::BitOp(BitOpKind::Unary) => {
            args.len() == 1
                && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some())
                && table.int_info(res_ty).is_some()
        }
        IntrinsicId::WrappingArith(_)
        | IntrinsicId::UncheckedArith(
            UncheckedArithOp::Add
            | UncheckedArithOp::Sub
            | UncheckedArithOp::Mul
            | UncheckedArithOp::Shl
            | UncheckedArithOp::Shr,
        )
        | IntrinsicId::SaturatingArith(_)
        | IntrinsicId::BitOp(BitOpKind::MinMax | BitOpKind::Rotate) => {
            args.len() == 2
                && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some())
                && table.int_info(res_ty).is_some()
        }
        IntrinsicId::BitOp(BitOpKind::DisjointBitOr) => {
            args.len() == 2
                && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some() || is_bool(ty))
        }
        IntrinsicId::OverflowingArith(_) => {
            args.len() == 2 && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some())
        }
        IntrinsicId::Likely | IntrinsicId::Unlikely => args.len() == 1,
        IntrinsicId::FloatOp(FloatOpKind::TotalUnary) => {
            args.len() == 1 && arg_ty(0).is_some_and(is_float) && is_float(res_ty)
        }
        IntrinsicId::FloatOp(FloatOpKind::TotalBinary) => {
            args.len() == 2 && arg_ty(0).is_some_and(is_float) && is_float(res_ty)
        }
        IntrinsicId::FloatOp(FloatOpKind::TotalTernary) => {
            args.len() == 3 && arg_ty(0).is_some_and(is_float) && is_float(res_ty)
        }
        _ => false,
    }
}

/// Returns `true` iff `op` is a read-only, non-panicking, side-effect-free standard query whose
/// unused result can be dropped without changing observable behavior.
fn is_deletable_pure_standard_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::StringLen
            | StandardOperation::StringCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::NativeStrAsStr
            | StandardOperation::StrLen
            | StandardOperation::StrIsAscii
            | StandardOperation::SliceIsAscii
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::RcDeref
            | StandardOperation::NativeRcDeref
            | StandardOperation::TypeIdEq
            | StandardOperation::TypeIdPartialEq
            | StandardOperation::TypeIdPartialNe
    )
}

fn is_deletable_value_op(
    func: &Func,
    table: &TypeTable,
    kind: &OpKind,
    result: ValueId,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
    interns: Option<&Interns>,
) -> bool {
    match kind {
        // Only a plain call is the oracle's to vouch for. A call the lowering intercepts — a host
        // payload, a `mires.host.*`/`mires.map.*` marker, raw JavaScript — is summarized by its
        // Rust stub body, which is NOT what runs at lowering time. The inliner's `collect_sites`
        // spells the same refusal. Pure, non-throwing host markers (`Erase`, `Undefined`, `Null`,
        // `IsString`, ...), pure immutable `JsString` extern ops (`length`, `charCodeAt`), and
        // read-only, non-panicking `StandardOperation` queries (`NativeVecAsSlice`, `VecAsSlice`,
        // `VecLen`, etc.) are safe to sweep when their result is unused.
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            ..
        } if is_deletable_pure_standard_op(*std_op) => true,
        OpKind::Call {
            callee,
            semantic:
                CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::GlobalAllocator,
            ..
        } => pure_call.is_some_and(|oracle| oracle(callee)),
        OpKind::Call {
            semantic: semantic @ CallSemantic::Host(payload),
            args,
            ..
        } => interns.is_some_and(|interns| {
            is_pure_host_marker(payload, interns)
                || crate::analysis::effects::classify_pure_js_string_op(
                    func,
                    table,
                    interns,
                    semantic,
                    args,
                    Some(result),
                )
                .is_some()
        }),
        OpKind::Call { .. } => false,
        OpKind::Intrinsic { name, args, .. } => interns.is_some_and(|interns| {
            is_deletable_pure_intrinsic(func, table, interns, *name, args, result)
        }),
        kind => !kind.effects().required_when_unused(),
    }
}

fn is_dead_nop_call(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Ordinary
                | CallSemantic::Standard(_)
                | CallSemantic::GlobalAllocator,
            ..
        }
    )
}

fn record_cell_counts(
    kind: &OpKind,
    cell_used: &mut IndexVec<CellId, u32>,
    cell_observed: &mut IndexVec<CellId, u32>,
) {
    match kind {
        OpKind::CellLoad(cell)
        | OpKind::BorrowView {
            root: Root::Cell(cell),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            ..
        } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
            if let Some(slot) = cell_observed.get_mut(*cell) {
                *slot += 1;
            }
        }
        OpKind::CellStore { cell, .. } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
        }
        OpKind::Drop {
            root: Root::Cell(cell),
            glue,
            ..
        } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
            if !matches!(glue, DropGlue::None) {
                if let Some(slot) = cell_observed.get_mut(*cell) {
                    *slot += 1;
                }
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
pub(super) struct DefLoc(u64);

impl DefLoc {
    pub(super) const NONE: Self = Self(u64::MAX);

    #[inline]
    pub(super) fn from_pair(block: RBlockId, idx: usize) -> Option<Self> {
        let idx = u32::try_from(idx).ok()?;
        let packed = (u64::from(block.0) << 32) | u64::from(idx);
        (packed != u64::MAX).then_some(Self(packed))
    }

    #[inline]
    pub(super) fn get(self) -> Option<(RBlockId, usize)> {
        (self.0 != u64::MAX).then_some((RBlockId((self.0 >> 32) as u32), (self.0 as u32) as usize))
    }

    #[inline]
    pub(super) const fn is_some(self) -> bool {
        self.0 != u64::MAX
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct DeadOpsFlags(u8);

impl DeadOpsFlags {
    pub(super) const DELETED_ANY_OP: u8 = 1 << 0;
    pub(super) const DELETED_ANY_USE: u8 = 1 << 1;
    pub(super) const DELETED_PINNING_USE: u8 = 1 << 2;
    pub(super) const DELETED_CELL_OP: u8 = 1 << 3;
    pub(super) const DELETED_MOVE: u8 = 1 << 4;
    pub(super) const DELETED_CALL_OR_VIEW: u8 = 1 << 5;
    pub(super) const EMPTIED_BLOCK: u8 = 1 << 6;
    pub(super) const SHRUNK_TO_ONE_OP: u8 = 1 << 7;

    #[inline]
    pub(super) const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    #[inline]
    fn set(&mut self, bits: u8) {
        self.0 |= bits;
    }
}

pub(super) struct DeadOpsOutcome {
    pub(super) changed: bool,
    pub(super) all_values_alive: bool,
    pub(super) flags: DeadOpsFlags,
}

#[derive(Clone, Copy, Default)]
pub(super) struct TrivialParamsOutcome {
    pub(super) changed: bool,
    pub(super) inserted_const: bool,
}

#[inline]
fn push_dead(
    b_id: RBlockId,
    op_idx: usize,
    block_offsets: &IndexVec<RBlockId, usize>,
    dead_mask: &mut [bool],
    block_has_dead: &mut IndexVec<RBlockId, bool>,
    queue: &mut Vec<(RBlockId, usize)>,
) {
    let flat = block_offsets[b_id] + op_idx;
    if !dead_mask[flat] {
        dead_mask[flat] = true;
        block_has_dead[b_id] = true;
        queue.push((b_id, op_idx));
    }
}

/// Deletes ops whose result nothing reads and whose own work is `Const` or `Read`.
///
/// Uses a single `O(Ops)` backward def-use and cell-observation refcount worklist so arbitrarily
/// deep chains of dead definitions and unobserved `CellLoad`/`CellStore`/`CellAlloc` trees are
/// swept in one linear pass. When `pure_call` is provided, a `Call` with an unused result
/// (normally required when unused per [`crate::jir::repr::OpEffects::required_when_unused`]) is
/// also deleted if the effects-summary oracle vouches that its callee neither writes nor observes
/// state.
fn scan_dead_ops_inputs(
    func: &Func,
    table: &TypeTable,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
    interns: Option<&Interns>,
    has_cells: bool,
    scratch: &mut DceScratch,
) -> (usize, usize, bool) {
    let n_values = func.values.len();
    let n_cells = func.cells.len();

    reset_index_vec(&mut scratch.val_uses, n_values, 0);
    reset_index_vec(&mut scratch.deletable_def, n_values, DefLoc::NONE);
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    scratch.initial_dead.clear();

    if has_cells {
        reset_index_vec(&mut scratch.cell_used, n_cells, 0);
        reset_index_vec(&mut scratch.cell_observed, n_cells, 0);
        reset_index_vec(&mut scratch.cell_store_head, n_cells, u32::MAX);
        reset_index_vec(&mut scratch.cell_alloc_head, n_cells, u32::MAX);
        scratch.cell_store_nodes.clear();
        scratch.cell_alloc_nodes.clear();
    }

    let val_uses = &mut scratch.val_uses;
    let deletable_def = &mut scratch.deletable_def;
    let def_seen = &mut scratch.val_flags;
    let cell_used = &mut scratch.cell_used;
    let cell_observed = &mut scratch.cell_observed;
    let cell_store_head = &mut scratch.cell_store_head;
    let cell_alloc_head = &mut scratch.cell_alloc_head;
    let cell_store_nodes = &mut scratch.cell_store_nodes;
    let cell_alloc_nodes = &mut scratch.cell_alloc_nodes;
    let initial_dead = &mut scratch.initial_dead;

    let mut seen_defs = 0usize;
    let mut total_plain_ops = 0usize;
    let mut has_opt_native_map_result = false;

    for (block_id, block) in func.blocks.iter_enumerated() {
        for &param in &block.params {
            if let Some(slot) = def_seen.get_mut(param) {
                if *slot == 0 {
                    *slot = 1;
                    seen_defs += 1;
                }
            }
        }
        // The embedded Invoke op and its terminator form one exception boundary, even when a
        // purity oracle says the call has no ordinary effects and its result is otherwise dead.
        if let Some(invoke_op) = block.invoke_op() {
            if let Some(result) = invoke_op.result {
                if let Some(slot) = def_seen.get_mut(result) {
                    if *slot == 0 {
                        *slot = 1;
                        seen_defs += 1;
                    }
                }
                if let Some(slot) = val_uses.get_mut(result) {
                    *slot += 1;
                }
            }
            if has_cells {
                record_cell_counts(&invoke_op.kind, cell_used, cell_observed);
            }
            invoke_op.kind.for_each_use(|v| {
                if let Some(slot) = val_uses.get_mut(v) {
                    *slot += 1;
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = val_uses.get_mut(v) {
                *slot += 1;
            }
        });
        total_plain_ops += block.plain_ops.len();
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if has_cells {
                record_cell_counts(&op.kind, cell_used, cell_observed);
            }
            op.kind.for_each_use(|v| {
                if let Some(slot) = val_uses.get_mut(v) {
                    *slot += 1;
                }
            });
            match op.result {
                Some(result) => {
                    if let Some(slot) = def_seen.get_mut(result) {
                        if *slot == 0 {
                            *slot = 1;
                            seen_defs += 1;
                        }
                    }
                    if let OpKind::NativeMap(m) = &op.kind {
                        if m.action.produces_value().is_none() {
                            has_opt_native_map_result = true;
                        }
                    }
                    if is_deletable_value_op(func, table, &op.kind, result, pure_call, interns) {
                        if let (Some(slot), Some(loc)) = (
                            deletable_def.get_mut(result),
                            DefLoc::from_pair(block_id, op_idx),
                        ) {
                            *slot = loc;
                        }
                    }
                }
                None => match &op.kind {
                    OpKind::CellAlloc(cell) if has_cells => {
                        if let (Some(head), Ok(oi)) =
                            (cell_alloc_head.get_mut(*cell), u32::try_from(op_idx))
                        {
                            let node_idx = cell_alloc_nodes.len() as u32;
                            cell_alloc_nodes.push((block_id, oi, *head));
                            *head = node_idx;
                        }
                    }
                    OpKind::CellStore { cell, .. } if has_cells => {
                        if let (Some(head), Ok(oi)) =
                            (cell_store_head.get_mut(*cell), u32::try_from(op_idx))
                        {
                            let node_idx = cell_store_nodes.len() as u32;
                            cell_store_nodes.push((block_id, oi, *head));
                            *head = node_idx;
                        }
                    }
                    kind if is_dead_nop_call(kind) => initial_dead.push((block_id, op_idx)),
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    } if is_deletable_pure_standard_op(*std_op) => {
                        initial_dead.push((block_id, op_idx));
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => initial_dead.push((block_id, op_idx)),
                    OpKind::NativeRc(rc) if !rc.effects().required_when_unused() => {
                        initial_dead.push((block_id, op_idx));
                    }
                    OpKind::NativeVec(nv) if !nv.effects().required_when_unused() => {
                        initial_dead.push((block_id, op_idx));
                    }
                    OpKind::SoaVec(soa) if !soa.effects().required_when_unused() => {
                        initial_dead.push((block_id, op_idx));
                    }
                    OpKind::Call {
                        semantic: semantic @ CallSemantic::Host(_),
                        args,
                        ..
                    } if interns.is_some_and(|i| {
                        crate::analysis::effects::classify_pure_js_string_op(
                            func, table, i, semantic, args, None,
                        )
                        .is_some()
                    }) =>
                    {
                        initial_dead.push((block_id, op_idx));
                    }
                    _ => {}
                },
            }
        }
    }

    for (&uses, &def) in val_uses.as_slice().iter().zip(deletable_def.as_slice()) {
        if uses == 0 {
            if let Some((b_id, op_idx)) = def.get() {
                initial_dead.push((b_id, op_idx));
            }
        }
    }
    if has_cells {
        for (cell, &head) in cell_store_head.iter_enumerated() {
            if head != u32::MAX && cell_observed[cell] == 0 {
                let mut cur = head;
                while cur != u32::MAX {
                    let (sb, soi, next) = cell_store_nodes[cur as usize];
                    initial_dead.push((sb, soi as usize));
                    cur = next;
                }
            }
        }
        for (cell, &head) in cell_alloc_head.iter_enumerated() {
            if head != u32::MAX && cell_used[cell] == 0 {
                let mut cur = head;
                while cur != u32::MAX {
                    let (ab, aoi, next) = cell_alloc_nodes[cur as usize];
                    initial_dead.push((ab, aoi as usize));
                    cur = next;
                }
            }
        }
    }
    (seen_defs, total_plain_ops, has_opt_native_map_result)
}

/// Clears unused results on optional-result mutating `OpKind::NativeMap` ops (`Insert`,
/// `SetInsert`, `Remove`) so Phase C emits void fast paths (`m.set(k, v)`, `s.add(k)`,
/// `m.delete(k)`) without pre-lookups, `Option`/`bool` boxing, or `arguments.length` guards.
fn clear_unused_native_map_results(
    func: &mut FuncMut<'_>,
    val_uses: &IndexVec<ValueId, u32>,
) -> bool {
    let mut to_clear: Vec<(RBlockId, usize)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let OpKind::NativeMap(m) = &op.kind {
                if m.action.produces_value().is_none() {
                    if let Some(res) = op.result {
                        if val_uses[res] == 0 {
                            to_clear.push((bb, oi));
                        }
                    }
                }
            }
        }
    }
    if to_clear.is_empty() {
        return false;
    }
    for (bb, oi) in to_clear {
        func.plain_ops_mut(bb)[oi].result = None;
    }
    true
}

fn sweep_dead_worklist(
    func: &Func,
    has_cells: bool,
    total_plain_ops: usize,
    scratch: &mut DceScratch,
) {
    let n_blocks = func.blocks.len();
    let val_uses = &mut scratch.val_uses;
    let deletable_def = &scratch.deletable_def;
    let cell_used = &mut scratch.cell_used;
    let cell_observed = &mut scratch.cell_observed;
    let cell_store_head = &scratch.cell_store_head;
    let cell_alloc_head = &scratch.cell_alloc_head;
    let cell_store_nodes = &scratch.cell_store_nodes;
    let cell_alloc_nodes = &scratch.cell_alloc_nodes;

    let block_offsets = &mut scratch.dead_block_offsets;
    block_offsets.clear();
    block_offsets.reserve(n_blocks);
    let mut offset = 0usize;
    for block in &func.blocks {
        block_offsets.push(offset);
        offset += block.plain_ops.len();
    }
    let dead_mask = &mut scratch.dead_mask;
    dead_mask.clear();
    dead_mask.resize(total_plain_ops, false);
    let block_has_dead = &mut scratch.block_has_dead;
    reset_index_vec(block_has_dead, n_blocks, false);
    let queue = &mut scratch.dead_queue;
    queue.clear();
    for &(b_id, op_idx) in scratch.initial_dead.iter() {
        push_dead(
            b_id,
            op_idx,
            block_offsets,
            dead_mask,
            block_has_dead,
            queue,
        );
    }

    while let Some((b_id, op_idx)) = queue.pop() {
        let op = &func.blocks[b_id].plain_ops[op_idx];
        op.kind.for_each_use(|v| {
            if let Some(count) = val_uses.get_mut(v) {
                *count -= 1;
                if *count == 0 {
                    if let Some((def_b, def_oi)) = deletable_def[v].get() {
                        push_dead(
                            def_b,
                            def_oi,
                            block_offsets,
                            dead_mask,
                            block_has_dead,
                            queue,
                        );
                    }
                }
            }
        });
        if has_cells {
            match &op.kind {
                OpKind::CellLoad(cell)
                | OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(obs) = cell_observed.get_mut(*cell) {
                        *obs -= 1;
                        if *obs == 0 {
                            let mut cur = cell_store_head[*cell];
                            while cur != u32::MAX {
                                let (sb, soi, next) = cell_store_nodes[cur as usize];
                                push_dead(
                                    sb,
                                    soi as usize,
                                    block_offsets,
                                    dead_mask,
                                    block_has_dead,
                                    queue,
                                );
                                cur = next;
                            }
                        }
                    }
                    if let Some(used) = cell_used.get_mut(*cell) {
                        *used -= 1;
                        if *used == 0 {
                            let mut cur = cell_alloc_head[*cell];
                            while cur != u32::MAX {
                                let (ab, aoi, next) = cell_alloc_nodes[cur as usize];
                                push_dead(
                                    ab,
                                    aoi as usize,
                                    block_offsets,
                                    dead_mask,
                                    block_has_dead,
                                    queue,
                                );
                                cur = next;
                            }
                        }
                    }
                }
                OpKind::CellStore { cell, .. }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    glue: DropGlue::None,
                    ..
                } => {
                    if let Some(used) = cell_used.get_mut(*cell) {
                        *used -= 1;
                        if *used == 0 {
                            let mut cur = cell_alloc_head[*cell];
                            while cur != u32::MAX {
                                let (ab, aoi, next) = cell_alloc_nodes[cur as usize];
                                push_dead(
                                    ab,
                                    aoi as usize,
                                    block_offsets,
                                    dead_mask,
                                    block_has_dead,
                                    queue,
                                );
                                cur = next;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

pub(super) fn remove_dead_ops(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
    interns: Option<&Interns>,
    scratch: &mut DceScratch,
) -> DeadOpsOutcome {
    let n_values = func.values.len();
    let has_cells = !func.cells.is_empty();
    let (seen_defs, total_plain_ops, has_opt_native_map_result) =
        scan_dead_ops_inputs(func, table, pure_call, interns, has_cells, scratch);

    if scratch.initial_dead.is_empty() {
        let cleared_results =
            has_opt_native_map_result && clear_unused_native_map_results(func, &scratch.val_uses);
        return DeadOpsOutcome {
            changed: cleared_results,
            all_values_alive: !cleared_results && seen_defs == n_values,
            flags: DeadOpsFlags::default(),
        };
    }

    sweep_dead_worklist(func, has_cells, total_plain_ops, scratch);

    let block_offsets = &scratch.dead_block_offsets;
    let dead_mask = &scratch.dead_mask;
    let block_has_dead = &scratch.block_has_dead;
    let mut flags = DeadOpsFlags::default();
    for (b_id, block) in func.blocks_mut().iter_enumerated_mut() {
        if !block_has_dead[b_id] {
            continue;
        }
        let base = block_offsets[b_id];
        let mut idx = 0usize;
        block.plain_ops.retain(|op| {
            let keep = !dead_mask[base + idx];
            idx += 1;
            if !keep {
                flags.set(DeadOpsFlags::DELETED_ANY_OP);
                let mut has_use = false;
                op.kind.for_each_use(|_| has_use = true);
                if has_use {
                    flags.set(DeadOpsFlags::DELETED_ANY_USE);
                    if !matches!(
                        op.kind,
                        OpKind::Discriminant(_) | OpKind::Field { .. } | OpKind::Copy(_)
                    ) {
                        flags.set(DeadOpsFlags::DELETED_PINNING_USE);
                    }
                }
                match &op.kind {
                    OpKind::Move(_) => flags.set(DeadOpsFlags::DELETED_MOVE),
                    OpKind::CellAlloc(_) | OpKind::CellLoad(_) | OpKind::CellStore { .. } => {
                        flags.set(DeadOpsFlags::DELETED_CELL_OP)
                    }
                    OpKind::BorrowView { root, .. }
                    | OpKind::RawView { root, .. }
                    | OpKind::Drop { root, .. } => {
                        flags.set(DeadOpsFlags::DELETED_CALL_OR_VIEW);
                        if matches!(root, Root::Cell(_)) {
                            flags.set(DeadOpsFlags::DELETED_CELL_OP);
                        }
                    }
                    OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Cast { .. } => {
                        flags.set(DeadOpsFlags::DELETED_CALL_OR_VIEW);
                    }
                    _ => {}
                }
            }
            keep
        });
        match block.plain_ops.len() {
            0 => flags.set(DeadOpsFlags::EMPTIED_BLOCK),
            1 => flags.set(DeadOpsFlags::SHRUNK_TO_ONE_OP),
            _ => {}
        }
    }
    if has_opt_native_map_result {
        let _ = clear_unused_native_map_results(func, &scratch.val_uses);
    }
    DeadOpsOutcome {
        changed: true,
        all_values_alive: false,
        flags,
    }
}

/// What a trivial parameter is replaced by.
enum Replacement {
    /// Every edge passes this one value.
    Value(ValueId),
    /// Every edge passes some `Const` op with this same tree at this same type; a fresh `Const`
    /// at the block's head stands in for all of them, since none of the originals need dominate
    /// the block.
    Constant(ConstTree, TypeId),
}

type TrivialParamCandidates = (
    Vec<(RBlockId, usize)>,
    Vec<(RBlockId, usize, ValueId, Replacement)>,
);

const FLAG_LEAF: u8 = 1 << 0;
const FLAG_IS_VIEW: u8 = 1 << 1;
const FLAG_MOVED: u8 = 1 << 2;
const FLAG_MUTATED: u8 = 1 << 3;
const FLAG_LIVE_PARAM: u8 = 1 << 4;

fn scan_param_uses_and_edges<'a>(
    func: &'a Func,
    constant_merge: bool,
    scratch: &mut DceScratch,
) -> Vec<(RBlockId, &'a [ValueId])> {
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();

    // Only collect incoming edge slices for non-entry blocks that actually have parameters, using
    // a flat intrusive list in `scratch` instead of per-block `Vec`s.
    reset_index_vec(&mut scratch.block_slots, n_blocks, u32::MAX);
    scratch.param_blocks.clear();
    reset_index_vec(&mut scratch.val_uses, n_values, 0);
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    reset_index_vec(&mut scratch.deletable_def, n_values, DefLoc::NONE);
    scratch.work_vals.clear();
    if constant_merge {
        reset_index_vec(&mut scratch.const_def_loc, n_values, DefLoc::NONE);
    }

    let param_block_slot = &mut scratch.block_slots;
    let param_blocks = &mut scratch.param_blocks;
    let uses = &mut scratch.val_uses;
    let flags = &mut scratch.val_flags;
    let param_of = &mut scratch.deletable_def;
    let work = &mut scratch.work_vals;
    let const_def_loc = &mut scratch.const_def_loc;

    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 != 0 && !block.params.is_empty() {
            let slot = param_blocks.len() as u32;
            param_blocks.push(block_id);
            param_block_slot[block_id] = slot;
        }
        for (pos, &param) in block.params.iter().enumerate() {
            flags[param] |= FLAG_LEAF;
            if block_id.0 != 0 {
                if let Some(loc) = DefLoc::from_pair(block_id, pos) {
                    param_of[param] = loc;
                }
            }
        }
    }

    let edge_head = &mut scratch.edge_head;
    edge_head.clear();
    edge_head.resize(param_blocks.len(), u32::MAX);
    let edge_next = &mut scratch.edge_next;
    edge_next.clear();
    let mut edge_slices: Vec<(RBlockId, &'a [ValueId])> = Vec::new();

    let mark_live = |v: ValueId,
                     param_of: &IndexVec<ValueId, DefLoc>,
                     flags: &mut IndexVec<ValueId, u8>,
                     work: &mut Vec<ValueId>| {
        if param_of.get(v).is_some_and(|loc| loc.is_some()) && (flags[v] & FLAG_LIVE_PARAM) == 0 {
            flags[v] |= FLAG_LIVE_PARAM;
            work.push(v);
        }
    };

    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(m) = op.kind.moved() {
                flags[m] |= FLAG_MOVED;
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    flags[*base] |= FLAG_MUTATED;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    flags[*v] |= FLAG_MUTATED;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    flags[*v] |= FLAG_MUTATED;
                }
                _ => {}
            }
            if let Some(result) = op.result {
                match &op.kind {
                    OpKind::Const(_) => {
                        flags[result] |= FLAG_LEAF;
                        if constant_merge {
                            if let Some(loc) = DefLoc::from_pair(block_id, op_idx) {
                                const_def_loc[result] = loc;
                            }
                        }
                    }
                    OpKind::BorrowView { .. } | OpKind::RawView { .. } => {
                        flags[result] |= FLAG_IS_VIEW;
                    }
                    _ => {}
                }
            }
            op.kind.for_each_use(|v| {
                uses[v] = uses[v].saturating_add(1);
                mark_live(v, param_of, flags, work);
            });
        }
        if let Some(invoke_op) = block.invoke_op() {
            if let Some(m) = invoke_op.kind.moved() {
                flags[m] |= FLAG_MOVED;
            }
            if let OpKind::Drop {
                root: Root::Value(v),
                glue,
                ..
            } = &invoke_op.kind
            {
                if !matches!(glue, DropGlue::None) {
                    flags[*v] |= FLAG_MUTATED;
                }
            }
            invoke_op.kind.for_each_use(|v| {
                uses[v] = uses[v].saturating_add(1);
                mark_live(v, param_of, flags, work);
            });
        }
        for (target, args) in block.term.edges() {
            if let Some(&slot) = param_block_slot.get(target) {
                if slot != u32::MAX {
                    let edge_idx = edge_slices.len() as u32;
                    edge_slices.push((block_id, args));
                    edge_next.push(edge_head[slot as usize]);
                    edge_head[slot as usize] = edge_idx;
                }
            }
            for &v in args {
                uses[v] = uses[v].saturating_add(1);
            }
        }
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                uses[*scrut] = uses[*scrut].saturating_add(1);
                mark_live(*scrut, param_of, flags, work);
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                uses[*v] = uses[*v].saturating_add(1);
                mark_live(*v, param_of, flags, work);
            }
            _ => {}
        }
    }

    while let Some(v) = work.pop() {
        let Some((block_id, pos)) = param_of[v].get() else {
            continue;
        };
        let slot = param_block_slot[block_id];
        if slot == u32::MAX {
            continue;
        }
        let mut cur = edge_head[slot as usize];
        while cur != u32::MAX {
            if let Some(&arg) = edge_slices[cur as usize].1.get(pos) {
                mark_live(arg, param_of, flags, work);
            }
            cur = edge_next[cur as usize];
        }
    }

    edge_slices
}

/// Whether a single-predecessor, single-use `OpKind::Aggregate` defined directly in `pred_bb`
/// can safely replace `param` without risking expression duplication in `fuse` or double moves:
/// `pred_bb` is a non-`Invoke` sole predecessor (1-to-1 execution with `param`'s block), `first`
/// has `uses == 1`, and every use of `param` across `func` is a pure projection, borrow, move, or
/// no-op drop (never an `Invoke`, terminator, or multi-read expression consumer).
fn can_collapse_single_pred_agg_handoff(
    func: &Func,
    param_bb: RBlockId,
    pred_bb: RBlockId,
    first: ValueId,
    param: ValueId,
) -> bool {
    if pred_bb == param_bb
        || func.values[first].carrier != Carrier::Baseline
        || matches!(func.blocks[pred_bb].term, RTerm::Invoke { .. })
    {
        return false;
    }
    let is_pred_agg = func.blocks[pred_bb].plain_ops.iter().any(|op| {
        op.result == Some(first)
            && matches!(
                &op.kind,
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } if !fields.is_empty()
            )
    });
    if !is_pred_agg {
        return false;
    }
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            let mut uses_param = false;
            op.kind.for_each_use(|u| {
                if u == param {
                    uses_param = true;
                }
            });
            if !uses_param {
                continue;
            }
            if blk_id == pred_bb {
                return false;
            }
            let ok = match &op.kind {
                OpKind::Field { base, .. } | OpKind::Discriminant(base) if *base == param => true,
                OpKind::Move(src) if *src == param => true,
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == param
                    && !path
                        .iter()
                        .any(|p| matches!(p, Proj::Index(i) if *i == param)) =>
                {
                    true
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == param && path.is_empty() => true,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if let Some(inv) = block.invoke_op() {
            let mut uses_param = false;
            inv.kind.for_each_use(|u| {
                if u == param {
                    uses_param = true;
                }
            });
            if uses_param {
                return false;
            }
        }
        let mut term_uses_param = false;
        block.term.for_each_use(|u| {
            if u == param {
                term_uses_param = true;
            }
        });
        if term_uses_param {
            return false;
        }
    }
    true
}

fn classify_trivial_param(
    func: &Func,
    table: &TypeTable,
    scratch: &DceScratch,
    edge_slices: &[(RBlockId, &[ValueId])],
    slot: (RBlockId, u32, usize, ValueId),
    constant_merge: bool,
) -> Option<Replacement> {
    let (param_bb, head, position, param) = slot;
    let uses = &scratch.val_uses;
    let flags = &scratch.val_flags;
    let edge_next = &scratch.edge_next;
    let const_def_loc = &scratch.const_def_loc;

    let mut first: Option<(RBlockId, ValueId)> = None;
    let mut all_same = true;
    let mut passed_len = 0usize;
    let mut self_edges = 0usize;
    let mut cur = head;
    while cur != u32::MAX {
        let (pred_bb, args) = edge_slices[cur as usize];
        match args.get(position) {
            None => return None,
            Some(&arg) if arg == param => {
                self_edges += 1;
            }
            Some(&arg) => {
                passed_len += 1;
                match first {
                    None => first = Some((pred_bb, arg)),
                    Some((_, f)) if f == arg => {}
                    Some(_) => all_same = false,
                }
            }
        }
        cur = edge_next[cur as usize];
    }
    let has_self_edge = self_edges > 0;
    let param_non_self_uses =
        (uses.get(param).copied().unwrap_or(0) as usize).saturating_sub(self_edges);
    let (first_pred, first) = first?;
    if all_same {
        if (flags[first] & FLAG_MOVED) == 0 {
            if (flags[param] & FLAG_MOVED) == 0
                && (stays_named(
                    uses,
                    flags,
                    first,
                    passed_len,
                    param_non_self_uses,
                    has_self_edge,
                ) || (passed_len == 1
                    && uses[first] == 1
                    && (flags[first] & FLAG_IS_VIEW) != 0))
            {
                return Some(Replacement::Value(first));
            }
            if passed_len == 1
                && !has_self_edge
                && uses[first] == 1
                && can_collapse_single_pred_agg_handoff(func, param_bb, first_pred, first, param)
            {
                return Some(Replacement::Value(first));
            }
        }
        return None;
    }
    if !constant_merge {
        return None;
    }
    let const_tree_of = |v: ValueId| -> Option<&ConstTree> {
        let (b, oi) = const_def_loc.get(v)?.get()?;
        match &func.blocks[b].plain_ops[oi].kind {
            OpKind::Const(tree) => Some(tree),
            _ => None,
        }
    };
    let tree = const_tree_of(first)?;
    let ty = func.values[first].ty;
    let allocates_identity = matches!(
        tree,
        ConstTree::Reference(_) | ConstTree::Slice(_) | ConstTree::Dyn { .. }
    );
    if (flags[param] & FLAG_MUTATED) != 0
        || (has_self_edge && allocates_identity)
        || func.values[param].ty != ty
        || func.values[param].carrier != Carrier::Baseline
        || !is_rematerializable_const_ty(table, ty)
    {
        return None;
    }
    let mut c = head;
    while c != u32::MAX {
        let arg = edge_slices[c as usize].1[position];
        if arg != param
            && (func.values[arg].ty != ty
                || (flags[arg] & FLAG_MUTATED) != 0
                || const_tree_of(arg) != Some(tree))
        {
            return None;
        }
        c = edge_next[c as usize];
    }
    Some(Replacement::Constant(tree.clone(), ty))
}

type InvariantPhiCycle = (ValueId, Vec<(RBlockId, usize, ValueId)>);

/// Finds a mutual loop-invariant phi component (2..=16 live non-entry block parameters) containing
/// `start_param` where every edge entering the component from outside passes one single value
/// `init` that strictly dominates every block in the component (with zero moved values).
#[expect(
    clippy::too_many_arguments,
    reason = "loop-invariant phi-cycle audit borrows CFG dominators, scratch arrays, and start param coordinates"
)]
fn find_invariant_phi_cycle(
    func: &Func,
    scratch: &DceScratch,
    edge_slices: &[(RBlockId, &[ValueId])],
    doms: &crate::jir::repr::Dominators,
    def_block: &IndexVec<ValueId, Option<RBlockId>>,
    start_param: ValueId,
    start_head: u32,
    start_pos: usize,
) -> Option<InvariantPhiCycle> {
    const MAX_CYCLE_PARAMS: usize = 16;

    let flags = &scratch.val_flags;
    let uses = &scratch.val_uses;
    let param_of = &scratch.deletable_def;
    let param_block_slot = &scratch.block_slots;
    let edge_head = &scratch.edge_head;
    let edge_next = &scratch.edge_next;

    if (flags[start_param] & FLAG_MOVED) != 0 {
        return None;
    }

    // Collect distinct direct incoming arguments of `start_param` (other than `start_param` itself)
    // as candidate invariant `init` values.
    let mut init_cands: Vec<ValueId> = Vec::new();
    let mut cur = start_head;
    while cur != u32::MAX {
        let &arg = edge_slices[cur as usize].1.get(start_pos)?;
        if arg != start_param && !init_cands.contains(&arg) {
            init_cands.push(arg);
        }
        cur = edge_next[cur as usize];
    }
    if init_cands.len() < 2 {
        return None;
    }

    let start_def = func.values[start_param];
    for init in init_cands {
        if (flags[init] & FLAG_MOVED) != 0 {
            continue;
        }
        let init_def = func.values[init];
        if init_def.ty != start_def.ty || init_def.carrier != start_def.carrier {
            continue;
        }
        let Some(init_bb) = def_block[init] else {
            continue;
        };

        let mut group: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let Some((start_bb, _)) = param_of[start_param].get() else {
            continue;
        };
        if start_bb == init_bb || !doms.dominates(init_bb, start_bb) {
            continue;
        }
        group.push((start_bb, start_pos, start_param));
        let mut cursor = 0usize;
        let mut init_edges = 0usize;
        let mut internal_edges = 0usize;
        let mut ok = true;

        while cursor < group.len() {
            let (bb, pos, _p) = group[cursor];
            cursor += 1;
            let slot = param_block_slot[bb];
            if slot == u32::MAX {
                ok = false;
                break;
            }
            let head = edge_head[slot as usize];
            if head == u32::MAX {
                ok = false;
                break;
            }
            let mut e = head;
            while e != u32::MAX {
                let Some(&arg) = edge_slices[e as usize].1.get(pos) else {
                    ok = false;
                    break;
                };
                if arg == init {
                    init_edges += 1;
                } else if group.iter().any(|&(_, _, gp)| gp == arg) {
                    // Internal edge within the invariant phi component.
                    internal_edges += 1;
                } else if let Some((arg_bb, arg_pos)) = param_of[arg].get() {
                    if (flags[arg] & FLAG_MOVED) != 0
                        || (flags[arg] & FLAG_LIVE_PARAM) == 0
                        || func.values[arg].ty != init_def.ty
                        || func.values[arg].carrier != init_def.carrier
                        || arg_bb == init_bb
                        || !doms.dominates(init_bb, arg_bb)
                        || group.len() >= MAX_CYCLE_PARAMS
                    {
                        ok = false;
                        break;
                    }
                    internal_edges += 1;
                    group.push((arg_bb, arg_pos, arg));
                } else {
                    ok = false;
                    break;
                }
                e = edge_next[e as usize];
            }
            if !ok {
                break;
            }
        }

        let group_external_uses: usize = group
            .iter()
            .map(|&(_, _, gp)| uses.get(gp).copied().unwrap_or(0) as usize)
            .sum::<usize>()
            .saturating_sub(internal_edges);
        if ok
            && group.len() >= 2
            && init_edges > 0
            && (stays_named(uses, flags, init, init_edges, group_external_uses, true)
                || (init_edges == 1 && uses[init] == 1 && (flags[init] & FLAG_IS_VIEW) != 0))
        {
            return Some((init, group));
        }
    }
    None
}

/// Collects dead non-entry block parameters and trivial replacement candidates in one analysis pass.
fn collect_trivial_param_candidates(
    func: &Func,
    table: &TypeTable,
    constant_merge: bool,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
) -> TrivialParamCandidates {
    let edge_slices = scan_param_uses_and_edges(func, constant_merge, scratch);
    let mut dead_params: Vec<(RBlockId, usize)> = Vec::new();
    let mut candidates: Vec<(RBlockId, usize, ValueId, Replacement)> = Vec::new();
    let mut unresolved: Vec<(RBlockId, usize, ValueId, u32)> = Vec::new();
    for (slot_idx, &block_id) in scratch.param_blocks.iter().enumerate() {
        let block = &func.blocks[block_id];
        let head = scratch.edge_head[slot_idx];
        for (position, &param) in block.params.iter().enumerate() {
            if (scratch.val_flags[param] & FLAG_LIVE_PARAM) == 0 {
                dead_params.push((block_id, position));
                continue;
            }
            if head == u32::MAX {
                continue;
            }
            if let Some(replacement) = classify_trivial_param(
                func,
                table,
                scratch,
                &edge_slices,
                (block_id, head, position, param),
                constant_merge,
            ) {
                candidates.push((block_id, position, param, replacement));
            } else if (scratch.val_flags[param] & FLAG_MOVED) == 0 {
                unresolved.push((block_id, position, param, head));
            }
        }
    }
    if unresolved.len() >= 2 {
        let doms = cfg.doms(func);
        let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
            IndexVec::from_elem(None, func.values.len());
        for (bb, block) in func.blocks.iter_enumerated() {
            for &p in &block.params {
                def_block[p] = Some(bb);
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    def_block[res] = Some(bb);
                }
            }
        }
        let mut claimed: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        for &(_, _, param, _) in &candidates {
            claimed[param] = true;
        }
        for (_, pos, param, head) in unresolved {
            if claimed[param] {
                continue;
            }
            if let Some((init, group)) = find_invariant_phi_cycle(
                func,
                scratch,
                &edge_slices,
                doms,
                &def_block,
                param,
                head,
                pos,
            ) {
                if group.iter().any(|&(_, _, gp)| claimed[gp]) {
                    continue;
                }
                for (bb, gpos, gp) in group {
                    claimed[gp] = true;
                    candidates.push((bb, gpos, gp, Replacement::Value(init)));
                }
            }
        }
    }
    (dead_params, candidates)
}

/// Replaces a block parameter whose incoming edges all pass one value by that value.
///
/// The entry block is never touched: its parameters are the function's, and `Func::verify` holds
/// them equal to `sig.abi.parameters`. A parameter that is passed itself on a back edge and one
/// value everywhere else is trivial — that is the loop-invariant case rule 5 exists for. Edges
/// that pass equal constant *values* through different `Const` ops (same tree, same type) are
/// one value too: the merge folds to a fresh constant at the block's head.
pub(super) fn remove_trivial_params(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    constant_merge: bool,
    cfg: &mut CfgCache,
    scratch: &mut DceScratch,
) -> TrivialParamsOutcome {
    if func.blocks.iter().skip(1).all(|b| b.params.is_empty()) {
        return TrivialParamsOutcome::default();
    }
    let n_values = func.values.len();
    let (dead_params, candidates) =
        collect_trivial_param_candidates(func, table, constant_merge, cfg, scratch);

    if candidates.is_empty() && dead_params.is_empty() {
        return TrivialParamsOutcome::default();
    }

    // A parameter replaced by another parameter that is itself going would end up standing for
    // whatever THAT one stands for, which is how the guard above gets bypassed — and a cycle of
    // two such parameters would leave both undefined. Neither is worth chasing: the round loop
    // above runs this pass again, and the chain resolves one link per round.
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    for &(_, _, param, _) in &candidates {
        scratch.val_flags[param] = 1;
    }
    let mut dropped: IndexVec<RBlockId, Vec<usize>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for &(block, position) in &dead_params {
        dropped[block].push(position);
    }
    let mut inserted: IndexVec<RBlockId, Vec<Op>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    reset_index_vec(&mut scratch.val_remap, n_values, None);
    let mut has_substitution = false;
    let mut inserted_const = false;
    for (block_id, position, param, replacement) in candidates {
        let value = match replacement {
            Replacement::Value(value) => {
                if scratch.val_flags[value] != 0 {
                    continue;
                }
                value
            }
            Replacement::Constant(tree, ty) => {
                let def = func.values[param];
                let fresh = func.push_value(ty, def.carrier, def.origin);
                inserted[block_id].push(Op {
                    result: Some(fresh),
                    origin: def.origin,
                    kind: OpKind::Const(tree),
                });
                inserted_const = true;
                fresh
            }
        };
        dropped[block_id].push(position);
        scratch.val_remap[param] = Some(value);
        has_substitution = true;
    }
    if !has_substitution && dead_params.is_empty() {
        return TrivialParamsOutcome::default();
    }

    for positions in &mut dropped {
        positions.sort_unstable();
        positions.dedup();
    }
    for (block_id, block) in func.blocks_mut().iter_enumerated_mut() {
        for &position in dropped[block_id].iter().rev() {
            block.params.remove(position);
        }
        for (offset, op) in std::mem::take(&mut inserted[block_id])
            .into_iter()
            .enumerate()
        {
            block.plain_ops.insert(offset, op);
        }
        block.term.edges_mut(|target, args| {
            for &position in dropped[*target].iter().rev() {
                if position < args.len() {
                    args.remove(position);
                }
            }
        });
    }
    if has_substitution {
        substitute(func.raw_mut(), &scratch.val_remap);
    }
    TrivialParamsOutcome {
        changed: true,
        inserted_const,
    }
}

/// Whether replacing trivial parameter(s) by `value` leaves `value` spelled as a name.
///
/// A block parameter is always a name, so removing one and putting an *expression* where it stood
/// hands that expression to `fuse`, which inlines a single-use value into its reader (within the
/// same block or a single-predecessor `Goto` chain) — and a reader may spell its operand more than
/// once (`js/value.rs` rebuilds an enum out of three reads of the same operand). Nest that a few
/// deep and one parameter's removal multiplies the printed text: on `core-tests/39_native_vec_drop`
/// it took `RawVec::grow_amortized` from 4.2 KB to 10.9 KB.
///
/// So the replacement is made only when `value` stays named after substitution:
/// - `value` is itself a parameter or a constant (`FLAG_LEAF`, a name or literal either way),
/// - after removing the `edges` arguments carrying `value` and inheriting `inherited_uses` non-self
///   uses from the removed parameter(s), `value` has at least two remaining uses (`fuse` names
///   anything used twice), or
/// - `is_loop_invariant` is true (a loop-header self-edge or mutual phi cycle): `value` strictly
///   dominates a multi-predecessor loop header, so `fuse`'s same-block / single-pred `chain_next`
///   inliner never inlines `value` into the loop body — and eliminating the trivial phi unlocks SSA
///   LICM on invariant loads, borrows, and slice metadata derived from `value`.
fn stays_named(
    uses: &IndexVec<ValueId, u32>,
    flags: &IndexVec<ValueId, u8>,
    value: ValueId,
    edges: usize,
    inherited_uses: usize,
    is_loop_invariant: bool,
) -> bool {
    if flags.get(value).is_some_and(|f| (f & FLAG_LEAF) != 0) {
        return true;
    }
    let remaining_uses = (uses.get(value).copied().unwrap_or(0) as usize).saturating_sub(edges);
    remaining_uses.saturating_add(inherited_uses) >= 2 || is_loop_invariant
}

/// Drops the value-table entries of every definition the rounds above deleted.
///
/// Deleting an op, a block or a block parameter leaves its `ValueDef` behind with nothing defining
/// it, and `Func::verify` rejects that ("value vN is never defined"). Every one of them is
/// unreferenced by construction: a deleted op's result was unused, a removed parameter's uses were
/// substituted first, and only unreachable blocks can name a value an unreachable block defined.
pub(crate) fn compact_values(func: &mut Func) {
    let mut scratch = DceScratch::default();
    let _ = FuncMut::track(func, |fm| compact_values_with_scratch(fm, &mut scratch));
}

pub(super) fn compact_values_with_scratch(func: &mut FuncMut<'_>, scratch: &mut DceScratch) {
    let n_values = func.values.len();
    reset_index_vec(&mut scratch.val_flags, n_values, 0);
    let alive = &mut scratch.val_flags;
    let mut alive_count = 0usize;
    for block in &func.blocks {
        for &param in &block.params {
            if let Some(slot) = alive.get_mut(param) {
                if *slot == 0 {
                    *slot = 1;
                    alive_count += 1;
                }
            }
        }
        for op in block.all_ops() {
            if let Some(result) = op.result {
                if let Some(slot) = alive.get_mut(result) {
                    if *slot == 0 {
                        *slot = 1;
                        alive_count += 1;
                    }
                }
            }
        }
    }
    if alive_count == n_values {
        return;
    }
    let func = func.raw_mut();
    let remap = &mut scratch.val_remap;
    remap.clear();
    remap.reserve(n_values);
    let mut values = IndexVec::with_capacity(alive_count);
    for (v, def) in func.values.iter_enumerated() {
        if alive[v] != 0 {
            remap.push(Some(values.push(*def)));
        } else {
            remap.push(None);
        }
    }
    let renumber = |v: ValueId| -> ValueId { remap.get(v).copied().flatten().unwrap_or(v) };
    func.values = values;
    for block in &mut func.blocks {
        for param in &mut block.params {
            *param = renumber(*param);
        }
        for mut op in block.all_ops_mut() {
            if let Some(result) = op.result_mut() {
                *result = renumber(*result);
            }
            op.visit_values_mut(|v| *v = renumber(*v));
        }
        block.term.visit_values_mut(|v| *v = renumber(*v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, DefinitionId, InlineHint, ItemId, Signature,
    };
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeKind,
    };
    use crate::opt::dce::{run_with, Options};
    use mires_object::jir::interns::StrId;
    use std::num::NonZeroU64;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const PAIR: TypeId = TypeId(3);

    fn make_table() -> TypeTable {
        let mut t = TypeTable::new();
        let sz4 = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        });
        t.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(BOOL),
        });
        t.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(PAIR)
            },
        });
        t
    }

    fn mk_builder(args: Vec<TypeId>, result: TypeId, hash: u64) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn trivial_loop_invariant_field_param_collapses_and_straight_line_single_use_stays_named() {
        let table = make_table();

        // 1. Positive (prosemirror match_nodes shape): `v10 = Field(pair, 0)` has `uses == 1`
        //    entering loop header `bb1(v12, cnt)` with self-edge `bb2 -> bb1(v12, next_cnt)`.
        //    Test both 1 loop-body use and 2 loop-body uses of `v12`: both must collapse `v12 -> v10`!
        for double_use in [false, true] {
            let mut b = mk_builder(vec![PAIR, U32], U32, 900 + u64::from(double_use));
            let entry = FuncBuilder::ENTRY;
            let pair = b.param(PAIR, O);
            let n = b.param(U32, O);
            let v10 = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let p_inv = b.block_param(hdr, U32, O);
            let p_cnt = b.block_param(hdr, U32, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![v10, n])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: p_cnt,
                    r: p_inv,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let step = if double_use {
                b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: p_cnt,
                        r: p_inv,
                        ty: U32,
                    },
                    U32,
                    O,
                )
            } else {
                b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: p_cnt,
                        r: c1,
                        ty: U32,
                    },
                    U32,
                    O,
                )
            };
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![p_inv, step])));
            b.terminate(exit, RTerm::Return(Some(p_cnt)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-dce verifies");
            let mut witnesses = Vec::new();
            assert!(run_with(
                &mut func,
                &table,
                &Options::default(),
                &mut witnesses
            ));
            func.verify(&table).expect("post-dce verifies");
            for w in &witnesses {
                w.check(&table).expect("witness verifies");
            }
            assert_eq!(
                func.blocks[RBlockId(1)].params.len(),
                1,
                "loop-invariant `Field` param must collapse (double_use={double_use}): {:?}",
                func.blocks[RBlockId(1)].params
            );
        }

        // 2. Positive: non-loop trivial param whose `first` has 1 edge use, while `param` has 2
        //    uses -> post-substitution `uses[first] == 2` so `fuse` keeps `first` named -> collapses!
        {
            let mut b = mk_builder(vec![PAIR, BOOL], U32, 902);
            let entry = FuncBuilder::ENTRY;
            let pair = b.param(PAIR, O);
            let flag = b.param(BOOL, O);
            let v10 = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let b1 = b.block();
            let b2 = b.block();
            let join = b.block();
            let p = b.block_param(join, U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, b1)],
                    default: BlockTarget::bare(b2),
                },
            );
            b.terminate(b1, RTerm::Goto(BlockTarget::new(join, vec![v10])));
            b.terminate(b2, RTerm::Goto(BlockTarget::new(join, vec![v10])));
            let sum = b.op(
                join,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: p,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(join, RTerm::Return(Some(sum)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-dce verifies");
            let mut cfg = CfgCache::new();
            let mut scratch = DceScratch::default();
            let (outcome, _) = FuncMut::track(&mut func, |fm| {
                remove_trivial_params(fm, &table, true, &mut cfg, &mut scratch)
            });
            assert!(
                outcome.changed,
                "post-sub use count >= 2 must collapse trivial param"
            );
            compact_values(&mut func);
            func.verify(&table).expect("post-dce verifies");
            assert!(func.blocks[join].params.is_empty());
        }

        // 3. Negative (RawVec::grow_amortized protection): non-loop trivial param with
        //    `uses[first] == 1` and `param_non_self_uses == 1` (post-sub use count == 1!) MUST NOT
        //    collapse so `fuse` cannot cascade-inline expressions across merged blocks.
        {
            let mut b = mk_builder(vec![PAIR], U32, 903);
            let entry = FuncBuilder::ENTRY;
            let pair = b.param(PAIR, O);
            let v10 = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let next = b.block();
            let p = b.block_param(next, U32, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(next, vec![v10])));
            b.terminate(next, RTerm::Return(Some(p)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-dce verifies");
            let mut cfg = CfgCache::new();
            let mut scratch = DceScratch::default();
            let (outcome, _) = FuncMut::track(&mut func, |fm| {
                remove_trivial_params(fm, &table, true, &mut cfg, &mut scratch)
            });
            assert!(
                !outcome.changed && func.blocks[next].params.len() == 1,
                "single-use non-loop trivial param must NOT collapse (protects fuse from expression blowup)"
            );
        }

        // 4. Negative: loop-invariant trivial param where `param` is MOVED inside the loop MUST
        //    NOT collapse (would introduce UseAfterMove).
        {
            let mut b = mk_builder(vec![PAIR, U32], U32, 904);
            let entry = FuncBuilder::ENTRY;
            let pair = b.param(PAIR, O);
            let n = b.param(U32, O);
            let v10 = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let p_inv = b.block_param(hdr, U32, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![v10])));
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let _sum = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p_inv,
                    r: n,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![p_inv])));
            let mv = b.op(exit, OpKind::Move(p_inv), U32, O);
            b.terminate(exit, RTerm::Return(Some(mv)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-dce verifies");
            let mut cfg = CfgCache::new();
            let mut scratch = DceScratch::default();
            let (outcome, _) = FuncMut::track(&mut func, |fm| {
                remove_trivial_params(fm, &table, true, &mut cfg, &mut scratch)
            });
            assert!(
                !outcome.changed && func.blocks[hdr].params.len() == 1,
                "moved loop-invariant param MUST fail closed"
            );
        }
    }
}
