//! Structural, SSA dominance, carrier-policy, and type verifier for JIR-R [`Func`]s.

use std::collections::BTreeSet;
use std::fmt;
use std::ops::{Deref, DerefMut};

use mires_object::jir::semantic::{BinaryOp, TypeId};
use mires_object::jir::types::{
    AdtKind, FieldIdx, IntWidth, SigAbi, SigTable, TransparentField, TypeDescriptor, TypeKind,
    TypeTable, VariantIdx,
};
use mires_object::jir::verify::{VerifyError, VerifyErrorKind};

use super::{
    Carrier, CarrierPolicy, CellDef, CellId, Func, NativeMapAction, NativeRcAction, NativeRcOp,
    NativeRcPointeeShape, NativeRcTier, Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root,
    ValueDef, ValueId,
};

const TY_CACHE_LEN: usize = 64;
const TY_CACHE_MASK: usize = TY_CACHE_LEN - 1;
const INLINE_SLOTS: usize = 64;
const UNREACHABLE: u32 = u32::MAX;
const UNDEF_IDOM: u32 = u32::MAX;
const MAX_DOM_PASSES: usize = 1000;

pub(super) fn verify_func(
    func: &Func,
    table: &TypeTable,
    sigs: Option<&SigTable>,
    carriers: CarrierPolicy,
    allows_spills: bool,
) -> Result<(), VerifyError> {
    let mut verifier = Verifier {
        func,
        table,
        sigs,
        carriers,
        allows_spills,
        defs: Defs::empty(),
        doms: VerifyDom::Single,
        ty_cache: [None; TY_CACHE_LEN],
        observed: VerifyObserved::default(),
    };
    verifier.collect_defs()?;
    if func.blocks.len() > 1 {
        verifier.doms = VerifyDom::of(func);
    }
    for (block_id, block) in func.blocks.iter_enumerated() {
        if !verifier.doms.is_reachable(block_id) {
            for op in block.all_ops() {
                let mut err = None;
                op.kind.for_each_use(|v| {
                    if err.is_none() {
                        if let Err(e) = verifier.value_def(v) {
                            err = Some(e);
                        }
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
            let mut edge_err = None;
            block.term.for_each_target(|target| {
                if edge_err.is_none() {
                    if let Err(e) = verifier.check_edge(block_id, target.block, &target.args) {
                        edge_err = Some(e);
                    }
                }
            });
            if let Some(e) = edge_err {
                return Err(e);
            }
            continue;
        }
        for (position, op) in block.all_ops().enumerate() {
            verifier.check_op(block_id, position, op)?;
        }
        verifier.check_term(block_id, block)?;
    }
    if verifier.observed.needs_exception_flow() {
        verifier.check_exception_flow()?;
    }
    if verifier.observed.has(VerifyObserved::REACHABLE_MOVE) {
        verifier.check_moves()?;
    }
    if verifier.observed.has(VerifyObserved::REACHABLE_CELL_USE) {
        verifier.check_cells()?;
    }
    Ok(())
}

/// Compact 8-byte definition site: `block == u32::MAX` means undefined, `pos == u32::MAX` means
/// a block parameter (or `Invoke` result at its private normal successor), else op index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DefSite {
    block: u32,
    pos: u32,
}

impl DefSite {
    const UNDEF: Self = Self {
        block: u32::MAX,
        pos: u32::MAX,
    };
    const PARAM_POS: u32 = u32::MAX;

    #[inline]
    const fn param(block: RBlockId) -> Self {
        Self {
            block: block.0,
            pos: Self::PARAM_POS,
        }
    }

    #[inline]
    fn op(block: RBlockId, position: usize) -> Self {
        let pos = u32::try_from(position).expect("invariant: op index overflows u32");
        debug_assert!(pos != Self::PARAM_POS, "op index collides with PARAM_POS");
        Self {
            block: block.0,
            pos,
        }
    }

    #[inline]
    const fn is_defined(self) -> bool {
        self.block != u32::MAX
    }

    #[inline]
    const fn is_param(self) -> bool {
        self.pos == Self::PARAM_POS
    }
}

/// Stack-buffered slice storage avoiding heap allocation for small functions (`<= 64` items).
enum SmallBuf<T: Copy> {
    Inline { buf: [T; INLINE_SLOTS], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy> SmallBuf<T> {
    #[inline]
    fn filled(val: T, len: usize) -> Self {
        if len <= INLINE_SLOTS {
            Self::Inline {
                buf: [val; INLINE_SLOTS],
                len,
            }
        } else {
            Self::Heap(vec![val; len])
        }
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => *len = (*len).min(new_len),
            Self::Heap(v) => v.truncate(new_len),
        }
    }
}

impl<T: Copy> Deref for SmallBuf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v,
        }
    }
}

impl<T: Copy> DerefMut for SmallBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v,
        }
    }
}

type Defs = SmallBuf<DefSite>;

impl Defs {
    #[inline]
    const fn empty() -> Self {
        Self::Inline {
            buf: [DefSite::UNDEF; INLINE_SLOTS],
            len: 0,
        }
    }
}

/// Lightweight verifier-only RPO + dominator table with a zero-allocation 1-block fast path and
/// stack-buffered flat-CSR predecessor construction (zero heap allocations for `<= 63` blocks).
#[expect(
    clippy::large_enum_variant,
    reason = "stack-only non-recursive verifier dominator table; inline SmallBuf avoids 3 heap allocations per call"
)]
enum VerifyDom {
    Single,
    Multi {
        rpo: SmallBuf<RBlockId>,
        order: SmallBuf<u32>,
        idom_rpo: SmallBuf<u32>,
    },
}

const SINGLE_RPO: [RBlockId; 1] = [RBlockId(0)];

#[inline]
fn term_succ_count(term: &RTerm) -> usize {
    match term {
        RTerm::Goto(_) => 1,
        RTerm::Invoke { .. } => 2,
        RTerm::Switch { cases, .. } => cases.len() + 1,
        RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => 0,
    }
}

#[inline]
fn term_succ_at(term: &RTerm, idx: usize) -> RBlockId {
    match term {
        RTerm::Goto(target) => target.block,
        RTerm::Invoke { normal, unwind, .. } => {
            if idx == 0 {
                normal.block
            } else {
                unwind.block
            }
        }
        RTerm::Switch { cases, default, .. } => {
            if idx < cases.len() {
                cases[idx].target.block
            } else {
                default.block
            }
        }
        RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {
            unreachable!("invariant: term_succ_at called with out-of-range edge index")
        }
    }
}

impl VerifyDom {
    fn of(func: &Func) -> Self {
        let n = func.blocks.len();
        if n <= 1 {
            return Self::Single;
        }
        const VISITED_TMP: u32 = u32::MAX - 1;
        let mut order = SmallBuf::filled(UNREACHABLE, n);
        let mut rpo = SmallBuf::filled(RBlockId(0), n);
        let mut rpo_len = 0usize;
        let mut stack = SmallBuf::filled((0u32, 0u32), n);
        let mut sp = 1usize;
        order[0] = VISITED_TMP;
        stack[0] = (0, 0);
        while sp > 0 {
            let (b_idx, next) = stack[sp - 1];
            let term = &func.blocks[RBlockId(b_idx)].term;
            let count = term_succ_count(term);
            if (next as usize) < count {
                let succ = term_succ_at(term, next as usize).0;
                stack[sp - 1].1 = next + 1;
                if (succ as usize) < n && order[succ as usize] == UNREACHABLE {
                    order[succ as usize] = VISITED_TMP;
                    stack[sp] = (succ, 0);
                    sp += 1;
                }
            } else {
                rpo[rpo_len] = RBlockId(b_idx);
                rpo_len += 1;
                sp -= 1;
            }
        }
        rpo.truncate(rpo_len);
        rpo.reverse();
        for (pos, &b) in rpo.iter().enumerate() {
            order[b.0 as usize] = pos as u32;
        }

        let r = rpo.len();
        let mut idom_rpo = SmallBuf::filled(UNDEF_IDOM, r);
        idom_rpo[0] = 0;

        // First pass over reachable blocks: count in-degrees and detect whether any non-entry
        // reachable block has >1 distinct reachable predecessor. Tree CFGs skip CSR and CHK.
        let mut pred_offsets = SmallBuf::filled(0u32, r + 1);
        let mut has_merge = false;
        for (from_rpo, &block_id) in rpo.iter().enumerate() {
            let from_u32 = from_rpo as u32;
            func.blocks[block_id].term.for_each_succ(|succ| {
                let Some(&to_rpo) = order.get(succ.0 as usize) else {
                    return;
                };
                if to_rpo == UNREACHABLE || to_rpo == 0 {
                    return;
                }
                let to_idx = to_rpo as usize;
                pred_offsets[to_idx + 1] += 1;
                let slot = &mut idom_rpo[to_idx];
                if *slot == UNDEF_IDOM {
                    *slot = from_u32;
                } else if *slot != from_u32 {
                    has_merge = true;
                }
            });
        }

        if has_merge {
            for i in 1..=r {
                pred_offsets[i] += pred_offsets[i - 1];
            }
            let total_edges = pred_offsets[r] as usize;
            let mut pred_edges = SmallBuf::filled(0u32, total_edges);
            let mut cursor = SmallBuf::filled(0u32, r);
            cursor.copy_from_slice(&pred_offsets[..r]);
            for (from_rpo, &block_id) in rpo.iter().enumerate() {
                let from_u32 = from_rpo as u32;
                func.blocks[block_id].term.for_each_succ(|succ| {
                    let Some(&to_rpo) = order.get(succ.0 as usize) else {
                        return;
                    };
                    if to_rpo == UNREACHABLE || to_rpo == 0 {
                        return;
                    }
                    let to_idx = to_rpo as usize;
                    let dst = cursor[to_idx] as usize;
                    pred_edges[dst] = from_u32;
                    cursor[to_idx] += 1;
                });
            }

            idom_rpo[1..].fill(UNDEF_IDOM);
            let mut passes = 0usize;
            loop {
                let mut changed = false;
                for pos in 1..r {
                    let start = pred_offsets[pos] as usize;
                    let end = pred_offsets[pos + 1] as usize;
                    let mut new_idom = UNDEF_IDOM;
                    for &p in &pred_edges[start..end] {
                        if idom_rpo[p as usize] == UNDEF_IDOM {
                            continue;
                        }
                        new_idom = if new_idom == UNDEF_IDOM {
                            p
                        } else {
                            intersect_rpo(&idom_rpo, p, new_idom)
                        };
                    }
                    if new_idom != UNDEF_IDOM && idom_rpo[pos] != new_idom {
                        idom_rpo[pos] = new_idom;
                        changed = true;
                    }
                }
                passes += 1;
                if !changed || passes >= MAX_DOM_PASSES {
                    break;
                }
            }
        }

        Self::Multi {
            rpo,
            order,
            idom_rpo,
        }
    }

    #[inline]
    fn is_reachable(&self, block: RBlockId) -> bool {
        match self {
            Self::Single => block.0 == 0,
            Self::Multi { order, .. } => order
                .get(block.0 as usize)
                .is_some_and(|&o| o != UNREACHABLE),
        }
    }

    #[inline]
    fn rpo_slice(&self) -> &[RBlockId] {
        match self {
            Self::Single => &SINGLE_RPO,
            Self::Multi { rpo, .. } => rpo,
        }
    }

    #[inline]
    fn rpo_index(&self, block: RBlockId) -> u32 {
        match self {
            Self::Single => {
                if block.0 == 0 {
                    0
                } else {
                    UNREACHABLE
                }
            }
            Self::Multi { order, .. } => {
                order.get(block.0 as usize).copied().unwrap_or(UNREACHABLE)
            }
        }
    }

    #[inline]
    fn dominates(&self, a: RBlockId, b: RBlockId) -> bool {
        match self {
            Self::Single => a.0 == 0 && b.0 == 0,
            Self::Multi {
                order, idom_rpo, ..
            } => {
                let oa = order.get(a.0 as usize).copied().unwrap_or(UNREACHABLE);
                let mut ob = order.get(b.0 as usize).copied().unwrap_or(UNREACHABLE);
                if oa == UNREACHABLE || ob == UNREACHABLE {
                    return false;
                }
                if oa == ob || oa == 0 {
                    return true;
                }
                while ob > oa {
                    let next = idom_rpo[ob as usize];
                    if next >= ob {
                        return false;
                    }
                    ob = next;
                }
                ob == oa
            }
        }
    }
}

#[inline]
fn intersect_rpo(idom: &[u32], mut a: u32, mut b: u32) -> u32 {
    let max_steps = 4 * idom.len() + 8;
    let mut steps = 0usize;
    while a != b {
        if steps >= max_steps {
            return 0;
        }
        steps += 1;
        if a > b {
            let next = idom[a as usize];
            a = if next == UNDEF_IDOM { 0 } else { next };
        } else {
            let next = idom[b as usize];
            b = if next == UNDEF_IDOM { 0 } else { next };
        }
    }
    a
}

/// Compact bitset of function features observed during structural verification that trigger
/// deferred whole-function dataflow checks.
#[derive(Clone, Copy, Default)]
struct VerifyObserved(u8);

impl VerifyObserved {
    const INVOKE: u8 = 1 << 0;
    const REACHABLE_RETHROW: u8 = 1 << 1;
    const REACHABLE_MOVE: u8 = 1 << 2;
    const REACHABLE_CELL_USE: u8 = 1 << 3;

    #[inline]
    fn mark(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    const fn needs_exception_flow(self) -> bool {
        self.has(Self::INVOKE) && self.has(Self::REACHABLE_RETHROW)
    }
}

struct Verifier<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    sigs: Option<&'a SigTable>,
    carriers: CarrierPolicy,
    allows_spills: bool,
    defs: Defs,
    doms: VerifyDom,
    ty_cache: [Option<&'a TypeDescriptor>; TY_CACHE_LEN],
    observed: VerifyObserved,
}

impl<'a> Verifier<'a> {
    #[cold]
    fn err(message: impl fmt::Display) -> VerifyError {
        VerifyError::new(format!("JIR-R {message}"))
    }

    #[cold]
    fn err_kind(kind: VerifyErrorKind, message: impl fmt::Display) -> VerifyError {
        VerifyError::with_kind(kind, format!("JIR-R {message}"))
    }

    #[inline]
    fn get_type(&mut self, ty: TypeId) -> Option<&'a TypeDescriptor> {
        let idx = (ty.0 as usize) & TY_CACHE_MASK;
        if let Some(desc) = self.ty_cache[idx] {
            if desc.id == ty {
                return Some(desc);
            }
        }
        self.get_type_miss(ty, idx)
    }

    fn get_type_miss(&mut self, ty: TypeId, idx: usize) -> Option<&'a TypeDescriptor> {
        let desc = self.table.get(ty)?;
        self.ty_cache[idx] = Some(desc);
        Some(desc)
    }

    #[cold]
    fn missing_type_err(&self, ty: TypeId, context: &str) -> VerifyError {
        self.table
            .require(ty, context)
            .expect_err("invariant: missing_type_err called only when ty is absent from table")
    }

    #[inline]
    fn require_type(
        &mut self,
        ty: TypeId,
        context: &str,
    ) -> Result<&'a TypeDescriptor, VerifyError> {
        match self.get_type(ty) {
            Some(desc) => Ok(desc),
            None => Err(self.missing_type_err(ty, context)),
        }
    }

    #[inline]
    fn ty(&mut self, ty: TypeId, context: &str) -> Result<(), VerifyError> {
        self.require_type(ty, context).map(|_| ())
    }

    #[inline]
    fn peeled(&mut self, ty: TypeId) -> TypeId {
        self.get_type(ty).map_or(ty, |desc| desc.js.peeled)
    }

    #[inline]
    fn pointee(&mut self, ty: TypeId) -> Option<TypeId> {
        let peeled = self.peeled(ty);
        match self.get_type(peeled)?.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                Some(pointee)
            }
            _ => None,
        }
    }

    #[inline]
    fn is_indirect(&mut self, ty: TypeId) -> bool {
        self.get_type(ty).is_some_and(|desc| desc.js.is_indirect)
    }

    #[inline]
    fn is_zst(&mut self, ty: TypeId) -> bool {
        self.get_type(ty).is_some_and(|desc| desc.layout.is_zst())
    }

    #[inline]
    fn unsized_tail(&mut self, ty: TypeId) -> Option<TransparentField> {
        self.get_type(ty).and_then(|desc| desc.js.unsized_tail())
    }

    #[inline]
    fn value_def(&self, v: ValueId) -> Result<&'a ValueDef, VerifyError> {
        self.func
            .values
            .get(v)
            .ok_or_else(|| Self::err(format!("references missing value v{}", v.0)))
    }

    #[inline]
    fn cell_def(&self, c: CellId) -> Result<&'a CellDef, VerifyError> {
        self.func
            .cells
            .get(c)
            .ok_or_else(|| Self::err(format!("references missing cell c{}", c.0)))
    }

    #[inline]
    fn block(&self, b: RBlockId) -> Result<&'a RBlock, VerifyError> {
        self.func
            .blocks
            .get(b)
            .ok_or_else(|| Self::err(format!("references missing block b{}", b.0)))
    }

    #[inline]
    fn same_type(&self, a: ValueId, b: ValueId, what: &str) -> Result<(), VerifyError> {
        let (a_ty, b_ty) = (self.value_def(a)?.ty, self.value_def(b)?.ty);
        if a_ty != b_ty {
            return Err(Self::err(format!(
                "{what}: v{} has type {:032x} but v{} has type {:032x}",
                a.0, a_ty.0, b.0, b_ty.0
            )));
        }
        Ok(())
    }

    #[inline]
    fn expect_type(&self, v: ValueId, ty: TypeId, what: &str) -> Result<(), VerifyError> {
        let actual = self.value_def(v)?.ty;
        if actual != ty {
            return Err(Self::err(format!(
                "{what}: v{} has type {:032x}, expected {:032x}",
                v.0, actual.0, ty.0
            )));
        }
        Ok(())
    }

    #[inline]
    fn is_opaque_ty(&mut self, ty: TypeId) -> bool {
        let peeled = self.peeled(ty);
        matches!(
            self.get_type(peeled).map(|d| &d.kind),
            Some(
                TypeKind::Opaque
                    | TypeKind::Adt {
                        kind: AdtKind::Opaque,
                        ..
                    }
            )
        )
    }

    #[inline]
    fn is_int_or_opaque(&mut self, ty: TypeId) -> bool {
        let peeled = self.peeled(ty);
        self.get_type(peeled).is_some_and(|d| {
            d.js.int().is_some()
                || matches!(
                    d.kind,
                    TypeKind::Integer { .. }
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        }
                )
        })
    }

    fn declared_field_type(
        descriptor: &TypeDescriptor,
        variant: Option<u32>,
        field: u32,
    ) -> Option<TypeId> {
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(FieldIdx(field)).map(|f| f.ty)
                }
                AdtKind::Enum { variants, .. } => variants
                    .get(VariantIdx(variant.unwrap_or(0)))?
                    .fields
                    .get(FieldIdx(field))
                    .map(|f| f.ty),
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor
                    .js
                    .positional_fields()
                    .get(field as usize)
                    .map(|f| f.ty),
                Some(state) => {
                    let saved_id = *coro.states.get(state as usize)?.get(field as usize)?;
                    coro.saved_locals.get(saved_id).map(|saved| saved.ty)
                }
            },
            _ => descriptor
                .js
                .positional_fields()
                .get(field as usize)
                .map(|f| f.ty),
        }
    }

    /// Mirrors `TypeTable::field(id, variant, field).map(|d| d.ty)` using the local type cache
    /// without cloning `FieldDescriptor` or touching `specialized_enum_reprs`.
    fn field_ty(&mut self, id: TypeId, variant: Option<u32>, field: u32) -> Option<TypeId> {
        let descriptor = self.get_type(id)?;
        if descriptor.layout.is_zst() {
            return Some(Self::declared_field_type(descriptor, variant, field).unwrap_or(id));
        }
        if let Some(inner) = descriptor.js.transparent {
            return Some(Self::declared_field_type(descriptor, variant, field).unwrap_or(inner.ty));
        }
        match &descriptor.kind {
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.get(FieldIdx(field)).map(|f| f.ty)
                }
                AdtKind::Enum { variants, .. } => variants
                    .get(VariantIdx(variant.unwrap_or(0)))?
                    .fields
                    .get(FieldIdx(field))
                    .map(|f| f.ty),
                AdtKind::Opaque => None,
            },
            TypeKind::Coroutine(coro) => match variant {
                None => descriptor
                    .js
                    .positional_fields()
                    .get(field as usize)
                    .map(|f| f.ty),
                Some(state) => {
                    let saved_id = *coro.states.get(state as usize)?.get(field as usize)?;
                    coro.saved_locals.get(saved_id).map(|saved| saved.ty)
                }
            },
            TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Array { .. } => descriptor
                .js
                .positional_fields()
                .get(field as usize)
                .map(|f| f.ty),
            _ => None,
        }
    }

    fn check_binary(
        &mut self,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        // `collect_defs` already verified every value's type exists in `table`, so `l_ty == ty`
        // proves both presence in `table` and left-operand agreement without a table lookup.
        let l_ty = self.func.values[l].ty;
        if l_ty != ty {
            self.ty(ty, "binary operand")?;
            return self.expect_type(l, ty, "binary left operand");
        }
        let r_ty = self.func.values[r].ty;
        match op {
            BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                if !self.is_int_or_opaque(r_ty) {
                    return Err(Self::err(format!(
                        "binary shift right operand v{} has non-integer type {:032x}",
                        r.0, r_ty.0
                    )));
                }
            }
            BinaryOp::Offset => {
                if self.pointee(ty).is_none() && !self.is_opaque_ty(ty) {
                    return Err(Self::err(format!(
                        "binary Offset left operand v{} has non-pointer type {:032x}",
                        l.0, ty.0
                    )));
                }
                if !self.is_int_or_opaque(r_ty) {
                    return Err(Self::err(format!(
                        "binary Offset right operand v{} has non-integer type {:032x}",
                        r.0, r_ty.0
                    )));
                }
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                if r_ty != ty {
                    let lp = self.peeled(ty);
                    let rp = self.peeled(r_ty);
                    let lk = self.get_type(lp).map(|d| &d.kind);
                    let rk = self.get_type(rp).map(|d| &d.kind);
                    let compatible_subtyped = matches!(
                        (lk, rk),
                        (Some(TypeKind::FnPtr { .. }), Some(TypeKind::FnPtr { .. }))
                            | (
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }),
                            )
                    );
                    if !compatible_subtyped {
                        self.expect_type(r, ty, "binary right operand")?;
                    }
                }
            }
            _ => {
                if r_ty != ty {
                    return self.expect_type(r, ty, "binary right operand");
                }
            }
        }
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.func.values[result].ty;
        match op {
            BinaryOp::Add
            | BinaryOp::AddUnchecked
            | BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::Mul
            | BinaryOp::MulUnchecked
            | BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::BitXor
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::Shl
            | BinaryOp::ShlUnchecked
            | BinaryOp::Shr
            | BinaryOp::ShrUnchecked
            | BinaryOp::Offset => {
                if res_ty != ty {
                    return self.expect_type(result, ty, "binary result");
                }
            }
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                let res_peeled = self.peeled(res_ty);
                if !self.is_opaque_ty(res_ty) {
                    match self.get_type(res_peeled).map(|d| &d.kind) {
                        Some(TypeKind::Tuple(elems)) if elems.len() == 2 => {
                            let elem0 = elems[0];
                            let elem1 = elems[1];
                            if elem0 != ty && !self.is_opaque_ty(elem0) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} tuple element 0 has type {:032x}, expected {:032x}",
                                    result.0, elem0.0, ty.0
                                )));
                            }
                            let flag_peeled = self.peeled(elem1);
                            if !matches!(
                                self.get_type(flag_peeled).map(|d| &d.kind),
                                Some(TypeKind::Bool | TypeKind::Opaque)
                            ) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} overflow flag has non-bool type {:032x}",
                                    result.0, elem1.0
                                )));
                            }
                        }
                        _ => {
                            return Err(Self::err(format!(
                                "checked binary result v{} has non-pair type {:032x}",
                                result.0, res_ty.0
                            )));
                        }
                    }
                }
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let res_peeled = self.peeled(res_ty);
                let ok = matches!(
                    self.get_type(res_peeled).map(|d| &d.kind),
                    Some(
                        TypeKind::Bool
                            | TypeKind::Integer { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            }
                    )
                );
                if !ok {
                    return Err(Self::err(format!(
                        "comparison result v{} has incompatible type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            }
            BinaryOp::Cmp => {
                let res_peeled = self.peeled(res_ty);
                let ok = matches!(
                    self.get_type(res_peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt { .. } | TypeKind::Integer { .. } | TypeKind::Opaque)
                );
                if !ok {
                    return Err(Self::err(format!(
                        "Cmp result v{} has incompatible type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            }
        }
        Ok(())
    }

    fn check_repeat(
        &mut self,
        v: ValueId,
        count: u64,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.func.values[result].ty;
        if self.is_opaque_ty(res_ty) {
            return Ok(());
        }
        let res_peeled = self.peeled(res_ty);
        match self.get_type(res_peeled).map(|d| &d.kind) {
            Some(TypeKind::Array { element, length }) => {
                if *length != count {
                    return Err(Self::err(format!(
                        "repeat result v{} array length {length} does not match repeat count {count}",
                        result.0
                    )));
                }
                self.expect_type(v, *element, "repeat element")?;
                Ok(())
            }
            _ => Err(Self::err(format!(
                "repeat result v{} has non-array type {:032x}",
                result.0, res_ty.0
            ))),
        }
    }

    fn check_discriminant(
        &mut self,
        base: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let base_ty = self.func.values[base].ty;
        let base_peeled = self.peeled(base_ty);
        // In Rust MIR, `Rvalue::Discriminant(place)` is well-typed for ANY type `T: ?Sized`
        // (e.g., `core::mem::discriminant(&1u32)` in `dev` builds evaluates to `0`), so only
        // verify that the base type is present in the type table.
        let _ = self.require_type(base_peeled, "discriminant base")?;
        if let Some(result) = result {
            let res_ty = self.func.values[result].ty;
            let res_peeled = self.peeled(res_ty);
            let res_ok = matches!(
                self.get_type(res_peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        }
                )
            );
            if !res_ok {
                return Err(Self::err(format!(
                    "discriminant result v{} has non-integer type {:032x}",
                    result.0, res_ty.0
                )));
            }
        }
        Ok(())
    }

    fn check_set_discriminant(&mut self, base: ValueId, variant: u32) -> Result<(), VerifyError> {
        let base_ty = self.func.values[base].ty;
        let base_peeled = self.peeled(base_ty);
        let base_desc = self.require_type(base_peeled, "set discriminant base")?;
        match &base_desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !variants.is_empty() && (variant as usize) >= variants.len() {
                    return Err(Self::err(format!(
                        "SetDiscriminant on v{} variant {variant} out of range (len {})",
                        base.0,
                        variants.len()
                    )));
                }
                Ok(())
            }
            TypeKind::Coroutine(coro) => {
                if !coro.states.is_empty() && (variant as usize) >= coro.states.len() {
                    return Err(Self::err(format!(
                        "SetDiscriminant on v{} variant {variant} out of range (len {})",
                        base.0,
                        coro.states.len()
                    )));
                }
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Opaque => Ok(()),
            _ => Err(Self::err(format!(
                "SetDiscriminant base v{} has non-enum type {:032x}",
                base.0, base_ty.0
            ))),
        }
    }

    fn check_slice_view(
        &mut self,
        ptr: ValueId,
        len: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.func.values[ptr].ty;
        if self.pointee(ptr_ty).is_none() && !self.is_view_op(ptr) && !self.is_opaque_ty(ptr_ty) {
            return Err(Self::err(format!(
                "SliceView pointer v{} has non-pointer type {:032x}",
                ptr.0, ptr_ty.0
            )));
        }
        // `ssa::mod::build` uses `OpKind::SliceView` for wide pointer construction across
        // slices, `str`, `dyn Trait` (`DynMetadata`), and custom unsized-tail structs
        // (e.g. `RcInner<[T]>`, `RcInner<dyn Trait>`, `ptr::from_raw_parts`).
        let mut is_dyn_meta = false;
        if let Some(result) = result {
            let res_ty = self.func.values[result].ty;
            if !self.is_opaque_ty(res_ty) {
                let res_ok = if let Some(pt) = self.pointee(res_ty) {
                    let mut cur = self.peeled(pt);
                    for _ in 0..16 {
                        if let Some(tail) = self.unsized_tail(cur) {
                            cur = self.peeled(tail.ty);
                            continue;
                        }
                        break;
                    }
                    match self.get_type(cur).map(|d| &d.kind) {
                        Some(TypeKind::Slice(_) | TypeKind::Str) => true,
                        Some(
                            TypeKind::Dynamic { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                kind: AdtKind::Opaque,
                                ..
                            },
                        ) => {
                            is_dyn_meta = true;
                            true
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !res_ok {
                    return Err(Self::err(format!(
                        "SliceView result v{} has non-slice-pointer type {:032x}",
                        result.0, res_ty.0
                    )));
                }
            } else {
                is_dyn_meta = true;
            }
        }
        let len_ty = self.func.values[len].ty;
        let len_ok = self.is_int_or_opaque(len_ty)
            || (is_dyn_meta && {
                let len_peeled = self.peeled(len_ty);
                matches!(
                    self.get_type(len_peeled).map(|d| &d.kind),
                    Some(
                        TypeKind::RawPointer { .. }
                            | TypeKind::Reference { .. }
                            | TypeKind::Adt {
                                kind: AdtKind::Struct { .. } | AdtKind::Opaque,
                                ..
                            }
                            | TypeKind::Opaque
                    )
                )
            });
        if !len_ok {
            return Err(Self::err(format!(
                "SliceView length v{} has non-integer type {:032x}",
                len.0, len_ty.0
            )));
        }
        Ok(())
    }

    fn check_call(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        match callee {
            RCallee::Indirect {
                function,
                signature,
            } => {
                if self.func.values[*function].ty != *signature {
                    self.ty(*signature, "indirect callee signature")?;
                    return self.expect_type(*function, *signature, "indirect callee");
                }
                let sig_peeled = self.peeled(*signature);
                let sig_id = match self.get_type(sig_peeled).map(|d| &d.kind) {
                    Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => Some(*sig),
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        },
                    ) => None,
                    _ => {
                        return Err(Self::err(format!(
                            "indirect callee v{} has non-callable type {:032x}",
                            function.0, signature.0
                        )));
                    }
                };
                if let (Some(sig_id), Some(sigs)) = (sig_id, self.sigs) {
                    if let Some(sig_desc) = sigs.get(sig_id) {
                        if !matches!(sig_desc.abi, SigAbi::RustCall { .. })
                            && !sig_desc.track_caller
                        {
                            if args.len() != sig_desc.inputs.len() {
                                return Err(Self::err(format!(
                                    "indirect call passes {} arguments, signature expects {}",
                                    args.len(),
                                    sig_desc.inputs.len()
                                )));
                            }
                            for (&arg, &expected) in args.iter().zip(&sig_desc.inputs) {
                                if self.func.values[arg].ty != expected
                                    && self.get_type(expected).is_some()
                                    && !self.is_opaque_ty(expected)
                                {
                                    self.expect_type(arg, expected, "indirect call argument")?;
                                }
                            }
                            if let Some(res) = result {
                                if self.func.values[res].ty != sig_desc.output
                                    && self.get_type(sig_desc.output).is_some()
                                    && !self.is_opaque_ty(sig_desc.output)
                                {
                                    self.expect_type(res, sig_desc.output, "indirect call result")?;
                                }
                            }
                        }
                    }
                }
            }
            RCallee::Virtual { receiver, .. } => {
                self.ty(*receiver, "virtual call receiver")?;
                if args.is_empty() {
                    return Err(Self::err("virtual call has no receiver argument"));
                }
            }
            RCallee::Direct { .. }
            | RCallee::Foreign { .. }
            | RCallee::Runtime { .. }
            | RCallee::Nop => {}
        }
        Ok(())
    }

    /// Records definitions and checks structure: ids in range, results agree with kinds, each
    /// value defined exactly once, every op has a valid type and origin-bearing definition.
    fn collect_defs(&mut self) -> Result<(), VerifyError> {
        let func = self.func;
        for (index, def) in func.values.iter().enumerate() {
            if self.get_type(def.ty).is_none() {
                return Err(self.missing_type_err(def.ty, &format!("value v{index}")));
            }
            if !self.carriers.allows(def.carrier) {
                return Err(Self::err(format!(
                    "value v{index} has carrier {:?}, which no committed plan allows here",
                    def.carrier
                )));
            }
        }
        for (index, cell) in func.cells.iter().enumerate() {
            if self.get_type(cell.ty).is_none() {
                return Err(self.missing_type_err(cell.ty, &format!("cell c{index}")));
            }
        }
        self.ty(func.sig.result, "signature result")?;
        for argument in &func.sig.arguments {
            self.ty(*argument, "signature argument")?;
        }
        if func.blocks.is_empty() {
            return Err(Self::err("function has no entry block"));
        }
        let entry_params = func.params();
        if usize::from(func.sig.abi.parameters) != entry_params.len() {
            return Err(Self::err(format!(
                "signature declares {} JavaScript parameters but the function has {}",
                func.sig.abi.parameters,
                entry_params.len()
            )));
        }
        let define = |v: ValueId, site: DefSite, defs: &mut [DefSite]| {
            let slot = defs
                .get_mut(v.0 as usize)
                .ok_or_else(|| Self::err(format!("defines missing value v{}", v.0)))?;
            if slot.is_defined() {
                return Err(Self::err(format!("value v{} is defined twice", v.0)));
            }
            *slot = site;
            Ok(())
        };
        let check_produces =
            |block_id: RBlockId, position: usize, op: &Op| -> Result<(), VerifyError> {
                match (op.kind.produces_value(), op.result) {
                    (Some(true), None) => Err(Self::err(format!(
                        "op {position} of b{} ({}) must define a value",
                        block_id.0,
                        op_name(&op.kind)
                    ))),
                    (Some(false), Some(_)) => Err(Self::err(format!(
                        "op {position} of b{} ({}) cannot define a value",
                        block_id.0,
                        op_name(&op.kind)
                    ))),
                    _ => Ok(()),
                }
            };
        let mut defs = Defs::filled(DefSite::UNDEF, func.values.len());
        let mut sole_pred: Option<Vec<u32>> = None;
        for (block_id, block) in func.blocks.iter_enumerated() {
            for param in &block.params {
                define(*param, DefSite::param(block_id), &mut defs)?;
            }
            for (position, op) in block.plain_ops.iter().enumerate() {
                if !self.allows_spills
                    && matches!(op.kind, OpKind::SpillRead(_) | OpKind::SpillWrite { .. })
                {
                    return Err(Self::err(format!(
                        "op {position} of b{} ({}) is not allowed before ABI rewriting",
                        block_id.0,
                        op_name(&op.kind)
                    )));
                }
                if !self.carriers.allows(Carrier::NativeRc)
                    && matches!(op.kind, OpKind::NativeRc(_))
                {
                    return Err(Self::err(format!(
                        "op {position} of b{} ({}) requires Carrier::NativeRc, which no committed plan allows here",
                        block_id.0,
                        op_name(&op.kind)
                    )));
                }
                if !self.carriers.allows(Carrier::NativeVec)
                    && matches!(op.kind, OpKind::NativeVec(_))
                {
                    return Err(Self::err(format!(
                        "op {position} of b{} ({}) requires Carrier::NativeVec, which no committed plan allows here",
                        block_id.0,
                        op_name(&op.kind)
                    )));
                }
                if !self.carriers.allows(Carrier::SoaVec) && matches!(op.kind, OpKind::SoaVec(_)) {
                    return Err(Self::err(format!(
                        "op {position} of b{} ({}) requires Carrier::SoaVec, which no committed plan allows here",
                        block_id.0,
                        op_name(&op.kind)
                    )));
                }
                check_produces(block_id, position, op)?;
                if let Some(result) = op.result {
                    define(result, DefSite::op(block_id, position), &mut defs)?;
                }
            }
            if let RTerm::Invoke { op, normal, unwind } = &block.term {
                self.observed.mark(VerifyObserved::INVOKE);
                if let OpKind::NativeVec(nv) = &op.kind {
                    if !self.carriers.allows(Carrier::NativeVec) {
                        return Err(Self::err(format!(
                            "invoke of b{} ({}) requires Carrier::NativeVec, which no committed plan allows here",
                            block_id.0,
                            nv.op_name()
                        )));
                    }
                    if !nv.may_unwind() {
                        return Err(Self::err(format!(
                            "invoke of b{} ({}) cannot unwind and must be lowered to a plain OpKind::NativeVec",
                            block_id.0,
                            nv.op_name()
                        )));
                    }
                }
                if let OpKind::SoaVec(soa) = &op.kind {
                    if !self.carriers.allows(Carrier::SoaVec) {
                        return Err(Self::err(format!(
                            "invoke of b{} ({}) requires Carrier::SoaVec, which no committed plan allows here",
                            block_id.0,
                            soa.op_name()
                        )));
                    }
                    if !soa.may_unwind() {
                        return Err(Self::err(format!(
                            "invoke of b{} ({}) cannot unwind and must be lowered to a plain OpKind::SoaVec",
                            block_id.0,
                            soa.op_name()
                        )));
                    }
                }
                self.block(normal.block)?;
                self.block(unwind.block)?;
                if normal.block == RBlockId(0)
                    || normal.block == block_id
                    || normal.block == unwind.block
                {
                    return Err(Self::err("invoke normal successor must be private"));
                }
                let preds = sole_pred.get_or_insert_with(|| build_sole_pred(func));
                if preds[normal.block.0 as usize] != block_id.0 {
                    return Err(Self::err("invoke normal successor must be private"));
                }
                check_produces(block_id, block.plain_ops.len(), op)?;
                if let Some(result) = op.result() {
                    define(result, DefSite::param(normal.block), &mut defs)?;
                }
            }
        }
        for (index, def) in defs.iter().enumerate() {
            if !def.is_defined() {
                return Err(Self::err(format!("value v{index} is never defined")));
            }
        }
        self.defs = defs;
        Ok(())
    }

    /// Whether the definition of `v` dominates a use at op `position` of reachable `block` (a use
    /// in the terminator is `position == plain_ops.len()`).
    #[inline]
    fn dominated(&self, v: ValueId, block: RBlockId, position: usize) -> Result<(), VerifyError> {
        let site = self.defs[v.0 as usize];
        let ok = if site.block == block.0 {
            site.is_param() || (site.pos as usize) < position
        } else if site.block == 0 {
            // Block 0 dominates every reachable block; `dominated` is only called on reachable blocks.
            true
        } else {
            self.doms.dominates(RBlockId(site.block), block)
        };
        if ok {
            Ok(())
        } else {
            Err(Self::err(format!(
                "use of v{} at op {position} of b{} is not dominated by its definition",
                v.0, block.0
            )))
        }
    }

    fn check_edge(
        &self,
        from: RBlockId,
        to: RBlockId,
        args: &[ValueId],
    ) -> Result<(), VerifyError> {
        let target = self.block(to)?;
        if target.params.len() != args.len() {
            return Err(Self::err(format!(
                "edge b{} -> b{} passes {} arguments to {} parameters",
                from.0,
                to.0,
                args.len(),
                target.params.len()
            )));
        }
        for (&arg, &param) in args.iter().zip(&target.params) {
            let arg_def = self.value_def(arg)?;
            let param_def = self.value_def(param)?;
            if arg_def.ty != param_def.ty {
                return Err(Self::err(format!(
                    "block argument: v{} has type {:032x} but v{} has type {:032x}",
                    arg.0, arg_def.ty.0, param.0, param_def.ty.0
                )));
            }
            if arg_def.carrier != param_def.carrier {
                return Err(Self::err(format!(
                    "edge b{} -> b{} passes v{} as {:?} to v{} as {:?}",
                    from.0, to.0, arg.0, arg_def.carrier, param.0, param_def.carrier,
                )));
            }
        }
        Ok(())
    }

    fn check_place(&mut self, root: &Root, path: &[Proj]) -> Result<(), VerifyError> {
        match root {
            Root::Value(v) => {
                let ty = self.func.values[*v].ty;
                if path.is_empty() && !self.is_indirect(ty) {
                    return Err(Self::err(format!(
                        "borrow of v{} takes the address of a direct value; use a cell",
                        v.0
                    )));
                }
            }
            Root::Cell(c) => {
                self.cell_def(*c)?;
                self.observed.mark(VerifyObserved::REACHABLE_CELL_USE);
            }
        }
        for proj in path {
            if let Proj::Field { ty, .. } = proj {
                self.ty(*ty, "projection field")?;
            }
        }
        Ok(())
    }

    fn is_view_op(&self, v: ValueId) -> bool {
        let Some(&site) = self.defs.get(v.0 as usize) else {
            return false;
        };
        if !site.is_defined() || site.is_param() {
            return false;
        }
        matches!(
            self.func.blocks[RBlockId(site.block)].plain_ops[site.pos as usize].kind,
            OpKind::BorrowView { .. } | OpKind::RawView { .. }
        )
    }

    fn check_field_access(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let base_def = self.func.values[base];
        if base_def.carrier == Carrier::FmtKernel {
            return Err(Self::err(format!(
                "{what} base v{} has HostString carrier and cannot be field-projected",
                base.0
            )));
        }
        let base_ty = base_def.ty;
        if let Some(field_ty) = self.field_ty(base_ty, variant, field) {
            if let Some(v) = value {
                if self.func.values[v].ty != field_ty {
                    return self.expect_type(v, field_ty, what);
                }
            }
            return Ok(());
        }
        // `field_ty` does not peel `TypeKind::Pattern`; unwrap any pattern layers first.
        let mut resolved_ty = base_ty;
        for _ in 0..16 {
            let Some(desc) = self.get_type(resolved_ty) else {
                break;
            };
            let TypeKind::Pattern(inner) = desc.kind else {
                break;
            };
            if inner == resolved_ty {
                break;
            }
            resolved_ty = inner;
            if let Some(field_ty) = self.field_ty(resolved_ty, variant, field) {
                if let Some(v) = value {
                    if self.func.values[v].ty != field_ty {
                        return self.expect_type(v, field_ty, what);
                    }
                }
                return Ok(());
            }
        }
        let descriptor = self.require_type(resolved_ty, what)?;
        match &descriptor.kind {
            // Legitimately opaque types have no field descriptors in the type table.
            TypeKind::Opaque
            | TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            } => Ok(()),
            // Error-tainted coroutines have empty `states` when `coroutine_layout` failed.
            TypeKind::Coroutine(coro) if variant.is_some() && coro.states.is_empty() => Ok(()),
            // `TypeTable::field` only stores one `js.fields` entry (`Index(0)`) for arrays,
            // while JIR-R permits direct element `Field` projections for any `field < length`.
            TypeKind::Array { element, length }
                if variant.is_none() && u64::from(field) < *length =>
            {
                if let Some(v) = value {
                    self.expect_type(v, *element, what)?;
                }
                Ok(())
            }
            // Hand-built test descriptors may omit `JsShape::PositionalFields` while still
            // populating the element or upvar lists in `TypeKind`; resolve and validate against
            // those directly.
            TypeKind::Tuple(elements)
                if variant.is_none() && descriptor.js.positional_fields().is_empty() =>
            {
                if let Some(&elem_ty) = elements.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, elem_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }
                if variant.is_none() && descriptor.js.positional_fields().is_empty() =>
            {
                if let Some(&upvar_ty) = upvars.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, upvar_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Coroutine(coro)
                if variant.is_none() && descriptor.js.positional_fields().is_empty() =>
            {
                if let Some(&upvar_ty) = coro.upvars.get(field as usize) {
                    if let Some(v) = value {
                        self.expect_type(v, upvar_ty, what)?;
                    }
                    Ok(())
                } else {
                    Err(Self::err(format!(
                        "{what}: v{} of type {:032x} has no field {field}",
                        base.0, base_ty.0
                    )))
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Pattern(_)
            | TypeKind::Adt { .. }
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. } => Err(Self::err(format!(
                "{what}: v{} of type {:032x} has no field {field} (variant {variant:?})",
                base.0, base_ty.0
            ))),
        }
    }

    fn check_deref_access(
        &mut self,
        ptr: ValueId,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.func.values[ptr].ty;
        match self.pointee(ptr_ty) {
            Some(pointee) => {
                if let Some(v) = value {
                    if self.func.values[v].ty != pointee {
                        return self.expect_type(v, pointee, what);
                    }
                }
                Ok(())
            }
            None => {
                // Synthetic views (`plan.rs` "Synthetic views"): a `BorrowView`/`RawView` emitted
                // for a projected place read/write when the type table has no reference type to the
                // place carries a non-pointer placeholder type; the pointee type is determined by
                // the `Deref` result or `StoreThrough` value instead.
                if self.is_view_op(ptr) {
                    return Ok(());
                }
                let peeled_ty = self.peeled(ptr_ty);
                match self.get_type(peeled_ty).map(|d| &d.kind) {
                    // Opaque/unnormalized pointer types have no pointee descriptor in the table.
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            kind: AdtKind::Opaque,
                            ..
                        },
                    ) => Ok(()),
                    _ => Err(Self::err(format!(
                        "{what}: v{} has non-pointer type {:032x}",
                        ptr.0, ptr_ty.0
                    ))),
                }
            }
        }
    }

    fn check_op(&mut self, block: RBlockId, position: usize, op: &Op) -> Result<(), VerifyError> {
        let mut use_err = None;
        op.kind.for_each_use(|v| {
            if use_err.is_none() {
                if let Err(err) = self
                    .value_def(v)
                    .and_then(|_| self.dominated(v, block, position))
                {
                    use_err = Some(err);
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
        let result = op.result;
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => {
                if matches!(op.kind, OpKind::Move(_)) {
                    self.observed.mark(VerifyObserved::REACHABLE_MOVE);
                }
                if let Some(result) = result {
                    let from_def = self.func.values[*v];
                    let to_def = self.func.values[result];
                    if from_def.ty != to_def.ty {
                        return self.same_type(*v, result, op_name(&op.kind));
                    }
                    if from_def.carrier != to_def.carrier {
                        return Err(Self::err(format!(
                            "{} reads v{} as {:?} but writes v{} as {:?}",
                            op_name(&op.kind),
                            v.0,
                            from_def.carrier,
                            result.0,
                            to_def.carrier,
                        )));
                    }
                }
            }
            OpKind::Aggregate { ty, .. } => {
                if let Some(result) = result {
                    if self.func.values[result].ty != *ty {
                        self.ty(*ty, "aggregate")?;
                        return self.expect_type(result, *ty, "aggregate result");
                    }
                } else {
                    self.ty(*ty, "aggregate")?;
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                self.check_field_access(*base, *variant, *field, result, "field result")?;
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                self.check_field_access(*base, *variant, *field, Some(*v), "field store")?;
            }
            OpKind::CellAlloc(cell) => {
                self.cell_def(*cell)?;
            }
            OpKind::CellLoad(cell) => {
                let def = self.cell_def(*cell)?;
                self.observed.mark(VerifyObserved::REACHABLE_CELL_USE);
                if let Some(result) = result {
                    if self.func.values[result].ty != def.ty {
                        return self.expect_type(result, def.ty, "cell load");
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                let def = self.cell_def(*cell)?;
                self.observed.mark(VerifyObserved::REACHABLE_CELL_USE);
                if self.func.values[*v].ty != def.ty {
                    return self.expect_type(*v, def.ty, "cell store");
                }
            }
            OpKind::BorrowView { root, path, .. }
            | OpKind::RawView { root, path, .. }
            | OpKind::Drop { root, path, .. } => self.check_place(root, path)?,
            OpKind::Deref(ptr) => {
                self.check_deref_access(*ptr, result, "deref")?;
            }
            OpKind::StoreThrough { ptr, v } => {
                self.check_deref_access(*ptr, Some(*v), "store through")?;
            }
            OpKind::Binary { op, l, r, ty } => {
                self.check_binary(*op, *l, *r, *ty, result)?;
            }
            OpKind::Unary { v, ty, .. } => {
                if self.func.values[*v].ty != *ty {
                    self.ty(*ty, "unary operand")?;
                    return self.expect_type(*v, *ty, "unary operand");
                }
            }
            OpKind::Cast { v, from, to, .. } => {
                if self.func.values[*v].ty != *from {
                    self.ty(*from, "cast source")?;
                    self.ty(*to, "cast target")?;
                    return self.expect_type(*v, *from, "cast operand");
                }
                if let Some(result) = result {
                    if self.func.values[result].ty != *to {
                        self.ty(*to, "cast target")?;
                        return self.expect_type(result, *to, "cast result");
                    }
                } else {
                    self.ty(*to, "cast target")?;
                }
            }
            OpKind::Call { callee, args, .. } => {
                self.check_call(callee, args, result)?;
            }
            OpKind::Repeat { v, count } => {
                self.check_repeat(*v, *count, result)?;
            }
            OpKind::Discriminant(base) => {
                self.check_discriminant(*base, result)?;
            }
            OpKind::SetDiscriminant { base, variant } => {
                self.check_set_discriminant(*base, *variant)?;
            }
            OpKind::SliceView { ptr, len } => {
                self.check_slice_view(*ptr, *len, result)?;
            }
            OpKind::Intrinsic { types, .. } => {
                for &ty in types {
                    self.ty(ty, "intrinsic type argument")?;
                }
            }
            OpKind::VtableEq { fat, .. } => {
                let fat_ty = self.func.values[*fat].ty;
                let Some(pointee) = self.pointee(fat_ty) else {
                    return Err(Self::err(format!(
                        "VtableEq: v{} has non-pointer type {:032x}",
                        fat.0, fat_ty.0
                    )));
                };
                let peeled_pt = self.peeled(pointee);
                if !matches!(
                    self.get_type(peeled_pt).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return Err(Self::err(format!(
                        "VtableEq: v{} pointee {:032x} is not dyn",
                        fat.0, pointee.0
                    )));
                }
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) {
                        return Err(Self::err(format!(
                            "VtableEq: result v{} has non-bool type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                if !self.allows_spills {
                    return Err(Self::err(format!(
                        "op {position} of b{} ({}) is not allowed before ABI rewriting",
                        block.0,
                        op_name(&op.kind)
                    )));
                }
            }
            OpKind::NativeMap(nm) => {
                self.ty(nm.meta.map_ty, "native map type")?;
                self.ty(nm.meta.key_ty, "native map key type")?;
                if let Some(val_ty) = nm.meta.val_ty() {
                    self.ty(val_ty, "native map value type")?;
                }
                match &nm.action {
                    NativeMapAction::Tier1Field { .. } if !nm.meta.is_tier1() => {
                        return Err(Self::err(format!(
                            "NativeMap::Tier1Field requires Tier-1 storage, got {:?}",
                            nm.meta.kind()
                        )));
                    }
                    NativeMapAction::SetInsert { .. } if !nm.meta.is_set() => {
                        return Err(Self::err(format!(
                            "NativeMap::SetInsert requires set storage, got {:?}",
                            nm.meta.kind()
                        )));
                    }
                    NativeMapAction::Insert { .. }
                    | NativeMapAction::SlotReadVal { .. }
                    | NativeMapAction::SlotReadRef { .. }
                    | NativeMapAction::SlotWriteVal { .. }
                        if nm.meta.is_set() =>
                    {
                        return Err(Self::err(format!(
                            "NativeMap value action requires map storage, got {:?}",
                            nm.meta.kind()
                        )));
                    }
                    _ => {}
                }
            }
            OpKind::NativeRc(rc) => {
                self.check_native_rc(block, position, rc, result)?;
            }
            OpKind::NativeVec(nv) => {
                self.check_native_vec(block, position, nv, result)?;
            }
            OpKind::SoaVec(soa) => {
                self.check_soa_vec(block, position, soa, result)?;
            }
            OpKind::Const(_) | OpKind::Host { .. } | OpKind::Assert { .. } => {}
        }
        Ok(())
    }

    fn check_native_vec(
        &mut self,
        block: RBlockId,
        position: usize,
        nv: &super::NativeVecOp,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        use super::{NativeVecAction, NativeVecStorage};

        let name = nv.op_name();
        if !self.carriers.allows(Carrier::NativeVec) {
            return Err(Self::err(format!(
                "op {position} of b{} ({name}) requires Carrier::NativeVec, which no committed plan allows here",
                block.0
            )));
        }

        let mut missing_ty = None;
        nv.for_each_type(|ty| {
            if missing_ty.is_none() {
                if let Err(err) = self.ty(ty, name) {
                    missing_ty = Some(err);
                }
            }
        });
        if let Some(err) = missing_ty {
            return Err(err);
        }

        let elem_is_zst = self
            .get_type(nv.meta.elem_ty)
            .is_some_and(|d| d.layout.is_zst());
        match nv.meta.storage {
            NativeVecStorage::Zst if !elem_is_zst => {
                return Err(Self::err(format!(
                    "{name}: NativeVecStorage::Zst requires ZST elem_ty {:032x}",
                    nv.meta.elem_ty.0
                )));
            }
            NativeVecStorage::Utf16Str
            | NativeVecStorage::TypedArray(_)
            | NativeVecStorage::JsArray { .. }
                if elem_is_zst =>
            {
                return Err(Self::err(format!(
                    "{name}: ZST elem_ty {:032x} requires NativeVecStorage::Zst, got {:?}",
                    nv.meta.elem_ty.0, nv.meta.storage
                )));
            }
            NativeVecStorage::Utf16Str => {
                let peeled_elem = self.peeled(nv.meta.elem_ty);
                let is_u16 = matches!(
                    self.get_type(peeled_elem).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: mires_object::jir::types::IntWidth::W16
                    })
                );
                if !is_u16 {
                    return Err(Self::err(format!(
                        "{name}: NativeVecStorage::Utf16Str requires u16 elem_ty, got {:032x}",
                        nv.meta.elem_ty.0
                    )));
                }
            }
            _ => {}
        }

        if let Some(recv) = nv.action.vec_recv() {
            let recv_ty = self.func.values[recv].ty;
            let recv_peeled = self.peeled(recv_ty);
            if matches!(nv.action, NativeVecAction::IntoBoxedSlice { .. }) {
                if recv_peeled != nv.meta.vec_ty {
                    return Err(Self::err(format!(
                        "{name}: by-value Vec operand v{} has peeled type {:032x}, expected {:032x}",
                        recv.0, recv_peeled.0, nv.meta.vec_ty.0
                    )));
                }
            } else if !matches!(
                self.get_type(recv_peeled).map(|d| &d.kind),
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
            ) {
                return Err(Self::err(format!(
                    "{name}: receiver operand v{} has non-pointer type {:032x}",
                    recv.0, recv_ty.0
                )));
            }
        }

        match nv.action {
            NativeVecAction::FromArray { array } => {
                let arr_ty = self.func.values[array].ty;
                let peeled_arr = self.peeled(arr_ty);
                if !matches!(
                    self.get_type(peeled_arr).map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                ) {
                    return Err(Self::err(format!(
                        "{name}: array operand v{} has non-array type {:032x}",
                        array.0, arr_ty.0
                    )));
                }
            }
            NativeVecAction::IsEmpty { .. }
            | NativeVecAction::TryReserve { .. }
            | NativeVecAction::TryReserveExact { .. }
            | NativeVecAction::TryShrinkTo { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-bool type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            NativeVecAction::Len { .. } | NativeVecAction::Capacity { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: mires_object::jir::types::IntWidth::W32
                                | mires_object::jir::types::IntWidth::W64
                        })
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-usize type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn check_soa_vec(
        &mut self,
        block: RBlockId,
        position: usize,
        soa: &super::SoaVecOp,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        use super::SoaVecAction;

        let name = soa.op_name();
        if !self.carriers.allows(Carrier::SoaVec) {
            return Err(Self::err(format!(
                "op {position} of b{} ({name}) requires Carrier::SoaVec, which no committed plan allows here",
                block.0
            )));
        }

        let mut missing_ty = None;
        soa.for_each_type(|ty| {
            if missing_ty.is_none() {
                if let Err(err) = self.ty(ty, name) {
                    missing_ty = Some(err);
                }
            }
        });
        if let Some(err) = missing_ty {
            return Err(err);
        }

        if self
            .get_type(soa.meta.elem_ty)
            .is_some_and(|d| d.layout.is_zst())
        {
            return Err(Self::err(format!(
                "{name}: SoA element type {:032x} cannot be zero-sized",
                soa.meta.elem_ty.0
            )));
        }

        let needs_vec_ty = soa.action.requires_vec_ty();
        if soa.meta.vec_ty.is_some() != needs_vec_ty {
            return Err(Self::err(format!(
                "{name}: meta.vec_ty presence ({}) disagrees with action requirement ({needs_vec_ty})",
                soa.meta.vec_ty.is_some()
            )));
        }

        if let Some(recv) = soa.action.vec_recv() {
            if matches!(soa.action, SoaVecAction::IntoBoxedSlice { .. }) {
                let recv_ty = self.func.values[recv].ty;
                let recv_peeled = self.peeled(recv_ty);
                let expected = soa.meta.vec_ty.expect("requires_vec_ty checked above");
                if recv_peeled != expected {
                    return Err(Self::err(format!(
                        "{name}: by-value Vec operand v{} has peeled type {:032x}, expected {:032x}",
                        recv.0, recv_peeled.0, expected.0
                    )));
                }
            } else {
                self.check_soa_ptr_val(name, recv, "receiver")?;
            }
        }

        match soa.action {
            SoaVecAction::FromArray { array } => {
                let arr_ty = self.func.values[array].ty;
                let peeled_arr = self.peeled(arr_ty);
                if !matches!(
                    self.get_type(peeled_arr).map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                ) {
                    return Err(Self::err(format!(
                        "{name}: array operand v{} has non-array type {:032x}",
                        array.0, arr_ty.0
                    )));
                }
            }
            SoaVecAction::SliceReverse { slice }
            | SoaVecAction::SliceGetUnchecked { slice, .. } => {
                self.check_soa_ptr_val(name, slice, "slice")?;
            }
            SoaVecAction::SliceRevSwap { a, b, .. }
            | SoaVecAction::TypedSwapNonoverlapping { a, b } => {
                self.check_soa_ptr_val(name, a, "first pointer")?;
                self.check_soa_ptr_val(name, b, "second pointer")?;
            }
            SoaVecAction::PtrCopy { src, dst, .. } => {
                self.check_soa_ptr_val(name, src, "src pointer")?;
                self.check_soa_ptr_val(name, dst, "dst pointer")?;
            }
            SoaVecAction::TryReserve { .. }
            | SoaVecAction::TryReserveExact { .. }
            | SoaVecAction::TryShrinkTo { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-bool type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            SoaVecAction::Capacity { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: mires_object::jir::types::IntWidth::W32
                                | mires_object::jir::types::IntWidth::W64
                        })
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-usize type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn check_soa_ptr_val(&mut self, name: &str, v: ValueId, role: &str) -> Result<(), VerifyError> {
        let v_ty = self.func.values[v].ty;
        let v_peeled = self.peeled(v_ty);
        if !matches!(
            self.get_type(v_peeled).map(|d| &d.kind),
            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
        ) {
            return Err(Self::err(format!(
                "{name}: {role} operand v{} has non-pointer type {:032x}",
                v.0, v_ty.0
            )));
        }
        Ok(())
    }

    fn check_native_rc(
        &mut self,
        block: RBlockId,
        position: usize,
        rc: &NativeRcOp,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let name = rc.op_name();
        if !self.carriers.allows(Carrier::NativeRc) {
            return Err(Self::err(format!(
                "op {position} of b{} ({name}) requires Carrier::NativeRc, which no committed plan allows here",
                block.0
            )));
        }

        let mut missing_ty = None;
        rc.for_each_type(|ty| {
            if missing_ty.is_none() {
                if let Err(err) = self.ty(ty, name) {
                    missing_ty = Some(err);
                }
            }
        });
        if let Some(err) = missing_ty {
            return Err(err);
        }

        match rc.action {
            NativeRcAction::IncStrong { ptr } | NativeRcAction::DecStrong { ptr } => {
                let ptr_ty = self.func.values[ptr].ty;
                let ptr_peeled = self.peeled(ptr_ty);
                if !matches!(
                    self.get_type(ptr_peeled).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    return Err(Self::err(format!(
                        "{name}: pointer operand v{} has non-raw-pointer type {:032x}",
                        ptr.0, ptr_ty.0
                    )));
                }
            }
            _ => {
                if rc.meta.handle_ty.is_none() {
                    return Err(Self::err(format!(
                        "{name} requires meta.handle_ty to be Some"
                    )));
                }
            }
        }

        match rc.meta.tier {
            NativeRcTier::CountFree => {
                if !rc.action.allowed_in_count_free() {
                    return Err(Self::err(format!(
                        "{name} is forbidden under NativeRcTier::CountFree"
                    )));
                }
                if !rc.meta.drop_is_noop {
                    return Err(Self::err(format!(
                        "{name}: NativeRcTier::CountFree requires meta.drop_is_noop == true"
                    )));
                }
                if rc.meta.ephemeral_weak {
                    return Err(Self::err(format!(
                        "{name}: NativeRcTier::CountFree requires meta.ephemeral_weak == false"
                    )));
                }
            }
            NativeRcTier::Intrusive { .. } => {
                if !matches!(rc.meta.pointee, NativeRcPointeeShape::Sized) {
                    return Err(Self::err(format!(
                        "{name}: NativeRcTier::Intrusive requires NativeRcPointeeShape::Sized, got {:?}",
                        rc.meta.pointee
                    )));
                }
                if matches!(
                    rc.action,
                    NativeRcAction::GetMutUnchecked { .. }
                        | NativeRcAction::DetachWeak { .. }
                        | NativeRcAction::DowncastUnchecked { .. }
                ) {
                    return Err(Self::err(format!(
                        "{name} is forbidden under NativeRcTier::Intrusive"
                    )));
                }
            }
            NativeRcTier::Counted { .. } => {}
        }

        match rc.action {
            NativeRcAction::New { .. }
            | NativeRcAction::TryTake { .. }
            | NativeRcAction::NewCyclicAlloc
            | NativeRcAction::NewCyclicInit { .. } => {
                if !matches!(rc.meta.pointee, NativeRcPointeeShape::Sized) {
                    return Err(Self::err(format!(
                        "{name} requires NativeRcPointeeShape::Sized, got {:?}",
                        rc.meta.pointee
                    )));
                }
            }
            NativeRcAction::FromVec { .. } | NativeRcAction::FromSliceCopy { .. } => {
                if !matches!(rc.meta.pointee, NativeRcPointeeShape::Slice { .. }) {
                    return Err(Self::err(format!(
                        "{name} requires NativeRcPointeeShape::Slice, got {:?}",
                        rc.meta.pointee
                    )));
                }
            }
            NativeRcAction::FromStr { .. } | NativeRcAction::FromString { .. } => {
                if !matches!(rc.meta.pointee, NativeRcPointeeShape::Str) {
                    return Err(Self::err(format!(
                        "{name} requires NativeRcPointeeShape::Str, got {:?}",
                        rc.meta.pointee
                    )));
                }
            }
            NativeRcAction::DowncastUnchecked { .. } => {
                if !matches!(rc.meta.pointee, NativeRcPointeeShape::Dyn) {
                    return Err(Self::err(format!(
                        "{name} requires NativeRcPointeeShape::Dyn, got {:?}",
                        rc.meta.pointee
                    )));
                }
            }
            NativeRcAction::WeakNew => {
                if matches!(rc.meta.pointee, NativeRcPointeeShape::Dyn) {
                    return Err(Self::err(format!(
                        "{name} forbids NativeRcPointeeShape::Dyn"
                    )));
                }
            }
            _ => {}
        }

        if rc.meta.ephemeral_weak
            && !matches!(
                rc.action,
                NativeRcAction::Downgrade { .. } | NativeRcAction::WeakDrop { .. }
            )
        {
            return Err(Self::err(format!(
                "{name}: meta.ephemeral_weak is only allowed on Downgrade and WeakDrop"
            )));
        }

        match rc.action {
            NativeRcAction::IsUnique { .. }
            | NativeRcAction::PtrEq { .. }
            | NativeRcAction::WeakPtrEq { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-bool type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            NativeRcAction::StrongCount { .. }
            | NativeRcAction::WeakCount { .. }
            | NativeRcAction::WeakStrongCount { .. }
            | NativeRcAction::WeakWeakCount { .. } => {
                if let Some(res) = result {
                    let res_ty = self.func.values[res].ty;
                    let peeled_res = self.peeled(res_ty);
                    if !matches!(
                        self.get_type(peeled_res).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: IntWidth::W32,
                        })
                    ) {
                        return Err(Self::err(format!(
                            "{name}: result v{} has non-usize (unsigned W32) type {:032x}",
                            res.0, res_ty.0
                        )));
                    }
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn check_term(&mut self, block_id: RBlockId, block: &RBlock) -> Result<(), VerifyError> {
        let position = block.plain_ops.len();
        let mut use_err = None;
        block.term.for_each_use(|v| {
            if use_err.is_none() {
                if let Err(err) = self
                    .value_def(v)
                    .and_then(|_| self.dominated(v, block_id, position))
                {
                    use_err = Some(err);
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
        match &block.term {
            RTerm::Goto(target) => self.check_edge(block_id, target.block, &target.args)?,
            RTerm::Invoke { normal, unwind, .. } => {
                self.check_edge(block_id, normal.block, &normal.args)?;
                self.check_edge(block_id, unwind.block, &unwind.args)?;
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                if self.func.values[*scrut].ty != *scrut_ty {
                    self.ty(*scrut_ty, "switch scrutinee")?;
                    return self.expect_type(*scrut, *scrut_ty, "switch scrutinee");
                }
                // MIR `SwitchInt` cases are normally strictly ascending; avoid allocating a
                // `BTreeSet` unless we encounter an out-of-order case value.
                let mut seen: Option<BTreeSet<u128>> = None;
                let mut prev: Option<u128> = None;
                for (i, case) in cases.iter().enumerate() {
                    if let Some(set) = seen.as_mut() {
                        if !set.insert(case.value) {
                            return Err(Self::err(format!(
                                "switch in b{} has duplicate case {}",
                                block_id.0, case.value
                            )));
                        }
                    } else if let Some(last) = prev {
                        if case.value > last {
                            prev = Some(case.value);
                        } else if case.value == last {
                            return Err(Self::err(format!(
                                "switch in b{} has duplicate case {}",
                                block_id.0, case.value
                            )));
                        } else {
                            let mut set: BTreeSet<u128> =
                                cases[..i].iter().map(|c| c.value).collect();
                            if !set.insert(case.value) {
                                return Err(Self::err(format!(
                                    "switch in b{} has duplicate case {}",
                                    block_id.0, case.value
                                )));
                            }
                            seen = Some(set);
                        }
                    } else {
                        prev = Some(case.value);
                    }
                    self.check_edge(block_id, case.target.block, &case.target.args)?;
                }
                self.check_edge(block_id, default.block, &default.args)?;
            }
            RTerm::Return(v) => match v {
                Some(v) => {
                    if self.func.values[*v].ty != self.func.sig.result {
                        return self.expect_type(*v, self.func.sig.result, "return");
                    }
                }
                None => {
                    if !self.is_zst(self.func.sig.result) {
                        return Err(Self::err(format!(
                            "b{} returns nothing from a function with a non-zero-sized result",
                            block_id.0
                        )));
                    }
                }
            },
            RTerm::Throw(None) => {
                self.observed.mark(VerifyObserved::REACHABLE_RETHROW);
            }
            RTerm::Unreachable | RTerm::Throw(Some(_)) => {}
        }
        Ok(())
    }

    /// A rethrow needs an exception on every incoming path. Successful protected
    /// cleanup preserves the current exception; a throwing cleanup replaces it.
    fn check_exception_flow(&self) -> Result<(), VerifyError> {
        let mut pending = vec![true; self.func.blocks.len()];
        pending[0] = false;
        let rpo = self.doms.rpo_slice();
        loop {
            let mut changed = false;
            for &id in rpo {
                let block = &self.func.blocks[id];
                block.term.for_each_succ(|target| {
                    let caught = matches!(&block.term, RTerm::Invoke { unwind, .. }
                        if unwind.block == target);
                    let incoming = pending[id.0 as usize] || caught;
                    let state = &mut pending[target.0 as usize];
                    if *state && !incoming {
                        *state = false;
                        changed = true;
                    }
                });
            }
            if !changed {
                break;
            }
        }
        for &id in rpo {
            if matches!(self.func.blocks[id].term, RTerm::Throw(None)) && !pending[id.0 as usize] {
                return Err(Self::err(format!(
                    "rethrow in b{} has no pending exception",
                    id.0
                )));
            }
        }
        Ok(())
    }

    /// Forward may-be-moved dataflow: a value moved on any path into a point may not be used at
    /// that point. Tracks only values that actually appear in reachable `OpKind::Move` ops.
    fn check_moves(&self) -> Result<(), VerifyError> {
        let rpo = self.doms.rpo_slice();
        let mut move_bit = SmallBuf::filled(u32::MAX, self.func.values.len());
        let mut moved_count = 0u32;
        for &block_id in rpo {
            for op in self.func.blocks[block_id].all_ops() {
                if let Some(v) = op.kind.moved() {
                    let slot = &mut move_bit[v.0 as usize];
                    if *slot == u32::MAX {
                        *slot = moved_count;
                        moved_count += 1;
                    }
                }
            }
        }
        if moved_count == 0 {
            return Ok(());
        }
        if moved_count <= 64 {
            self.check_moves_u64(rpo, &move_bit)
        } else {
            self.check_moves_wide(rpo, &move_bit, moved_count as usize)
        }
    }

    fn check_moves_u64(&self, rpo: &[RBlockId], move_bit: &[u32]) -> Result<(), VerifyError> {
        let r = rpo.len();
        let mut moved_in = SmallBuf::filled(0u64, r);
        let single_acyclic = r == 1 && !block_targets_self(&self.func.blocks[rpo[0]], rpo[0]);
        if !single_acyclic {
            let mut gen = SmallBuf::filled(0u64, r);
            let mut kill = SmallBuf::filled(0u64, r);
            for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                let block = &self.func.blocks[block_id];
                let mut g = 0u64;
                let mut k = 0u64;
                for &param in &block.params {
                    let bit = move_bit[param.0 as usize];
                    if bit != u32::MAX {
                        let mask = 1u64 << bit;
                        k |= mask;
                        g &= !mask;
                    }
                }
                for op in block.all_ops() {
                    if let Some(def) = op.result {
                        let bit = move_bit[def.0 as usize];
                        if bit != u32::MAX {
                            let mask = 1u64 << bit;
                            k |= mask;
                            g &= !mask;
                        }
                    }
                    if let Some(v) = op.kind.moved() {
                        g |= 1u64 << move_bit[v.0 as usize];
                    }
                }
                gen[rpo_idx] = g;
                kill[rpo_idx] = k;
            }
            loop {
                let mut changed = false;
                for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                    let out = (moved_in[rpo_idx] & !kill[rpo_idx]) | gen[rpo_idx];
                    if out == 0 {
                        continue;
                    }
                    self.func.blocks[block_id].term.for_each_succ(|succ| {
                        let s = self.doms.rpo_index(succ);
                        if s != UNREACHABLE {
                            let dst = &mut moved_in[s as usize];
                            let next = *dst | out;
                            if next != *dst {
                                *dst = next;
                                changed = true;
                            }
                        }
                    });
                }
                if !changed {
                    break;
                }
            }
        }

        for (rpo_idx, &block_id) in rpo.iter().enumerate() {
            let block = &self.func.blocks[block_id];
            let mut cur = moved_in[rpo_idx];
            if cur != 0 {
                for &param in &block.params {
                    let bit = move_bit[param.0 as usize];
                    if bit != u32::MAX {
                        cur &= !(1u64 << bit);
                    }
                }
            }
            for (position, op) in block.all_ops().enumerate() {
                if cur != 0 {
                    let mut moved_use = None;
                    op.kind.for_each_use(|v| {
                        if moved_use.is_none() {
                            let bit = move_bit[v.0 as usize];
                            if bit != u32::MAX && (cur & (1u64 << bit)) != 0 {
                                moved_use = Some(v);
                            }
                        }
                    });
                    if let Some(v) = moved_use {
                        return Err(Self::err_kind(
                            VerifyErrorKind::UseAfterMove,
                            format!(
                                "v{} is used at op {position} of b{} after being moved",
                                v.0, block_id.0
                            ),
                        ));
                    }
                }
                if let Some(def) = op.result {
                    let bit = move_bit[def.0 as usize];
                    if bit != u32::MAX {
                        cur &= !(1u64 << bit);
                    }
                }
                if let Some(v) = op.kind.moved() {
                    cur |= 1u64 << move_bit[v.0 as usize];
                }
            }
            if cur != 0 {
                let mut moved_term_use = None;
                block.term.for_each_use(|v| {
                    if moved_term_use.is_none() {
                        let bit = move_bit[v.0 as usize];
                        if bit != u32::MAX && (cur & (1u64 << bit)) != 0 {
                            moved_term_use = Some(v);
                        }
                    }
                });
                if let Some(v) = moved_term_use {
                    return Err(Self::err_kind(
                        VerifyErrorKind::UseAfterMove,
                        format!(
                            "v{} is used by the terminator of b{} after being moved",
                            v.0, block_id.0
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_moves_wide(
        &self,
        rpo: &[RBlockId],
        move_bit: &[u32],
        moved_count: usize,
    ) -> Result<(), VerifyError> {
        let r = rpo.len();
        let words = moved_count.div_ceil(64);
        let mut moved_in = vec![0u64; r * words];
        let single_acyclic = r == 1 && !block_targets_self(&self.func.blocks[rpo[0]], rpo[0]);
        if !single_acyclic {
            let mut gen = vec![0u64; r * words];
            let mut kill = vec![0u64; r * words];
            for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                let block = &self.func.blocks[block_id];
                let base = rpo_idx * words;
                let g = &mut gen[base..base + words];
                let k = &mut kill[base..base + words];
                for &param in &block.params {
                    let bit = move_bit[param.0 as usize];
                    if bit != u32::MAX {
                        let w = (bit as usize) / 64;
                        let mask = 1u64 << (bit % 64);
                        k[w] |= mask;
                        g[w] &= !mask;
                    }
                }
                for op in block.all_ops() {
                    if let Some(def) = op.result {
                        let bit = move_bit[def.0 as usize];
                        if bit != u32::MAX {
                            let w = (bit as usize) / 64;
                            let mask = 1u64 << (bit % 64);
                            k[w] |= mask;
                            g[w] &= !mask;
                        }
                    }
                    if let Some(v) = op.kind.moved() {
                        let bit = move_bit[v.0 as usize] as usize;
                        g[bit / 64] |= 1u64 << (bit % 64);
                    }
                }
            }
            let mut out = vec![0u64; words];
            loop {
                let mut changed = false;
                for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                    let base = rpo_idx * words;
                    let mut any = false;
                    for w in 0..words {
                        let val = (moved_in[base + w] & !kill[base + w]) | gen[base + w];
                        out[w] = val;
                        any |= val != 0;
                    }
                    if !any {
                        continue;
                    }
                    self.func.blocks[block_id].term.for_each_succ(|succ| {
                        let s = self.doms.rpo_index(succ);
                        if s != UNREACHABLE {
                            let dst_base = (s as usize) * words;
                            for (w, &src) in out.iter().enumerate() {
                                let dst = &mut moved_in[dst_base + w];
                                let next = *dst | src;
                                if next != *dst {
                                    *dst = next;
                                    changed = true;
                                }
                            }
                        }
                    });
                }
                if !changed {
                    break;
                }
            }
        }

        let mut cur = vec![0u64; words];
        for (rpo_idx, &block_id) in rpo.iter().enumerate() {
            let block = &self.func.blocks[block_id];
            let base = rpo_idx * words;
            cur.copy_from_slice(&moved_in[base..base + words]);
            for &param in &block.params {
                let bit = move_bit[param.0 as usize];
                if bit != u32::MAX {
                    cur[(bit as usize) / 64] &= !(1u64 << (bit % 64));
                }
            }
            for (position, op) in block.all_ops().enumerate() {
                let mut moved_use = None;
                op.kind.for_each_use(|v| {
                    if moved_use.is_none() {
                        let bit = move_bit[v.0 as usize];
                        if bit != u32::MAX && (cur[(bit as usize) / 64] & (1u64 << (bit % 64))) != 0
                        {
                            moved_use = Some(v);
                        }
                    }
                });
                if let Some(v) = moved_use {
                    return Err(Self::err_kind(
                        VerifyErrorKind::UseAfterMove,
                        format!(
                            "v{} is used at op {position} of b{} after being moved",
                            v.0, block_id.0
                        ),
                    ));
                }
                if let Some(def) = op.result {
                    let bit = move_bit[def.0 as usize];
                    if bit != u32::MAX {
                        cur[(bit as usize) / 64] &= !(1u64 << (bit % 64));
                    }
                }
                if let Some(v) = op.kind.moved() {
                    let bit = move_bit[v.0 as usize] as usize;
                    cur[bit / 64] |= 1u64 << (bit % 64);
                }
            }
            let mut moved_term_use = None;
            block.term.for_each_use(|v| {
                if moved_term_use.is_none() {
                    let bit = move_bit[v.0 as usize];
                    if bit != u32::MAX && (cur[(bit as usize) / 64] & (1u64 << (bit % 64))) != 0 {
                        moved_term_use = Some(v);
                    }
                }
            });
            if let Some(v) = moved_term_use {
                return Err(Self::err_kind(
                    VerifyErrorKind::UseAfterMove,
                    format!(
                        "v{} is used by the terminator of b{} after being moved",
                        v.0, block_id.0
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Forward must-be-allocated dataflow for storage cells.
    fn check_cells(&self) -> Result<(), VerifyError> {
        let cells = self.func.cells.len();
        if cells == 0 {
            return Ok(());
        }
        let rpo = self.doms.rpo_slice();
        if cells <= 64 {
            self.check_cells_u64(rpo, cells)
        } else {
            self.check_cells_wide(rpo, cells)
        }
    }

    fn check_cells_u64(&self, rpo: &[RBlockId], cells: usize) -> Result<(), VerifyError> {
        let r = rpo.len();
        let full_mask = if cells == 64 {
            u64::MAX
        } else {
            (1u64 << cells) - 1
        };
        let mut alloc_in = SmallBuf::filled(full_mask, r);
        alloc_in[0] = 0;

        if r > 1 {
            let mut alloc_gen = SmallBuf::filled(0u64, r);
            for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                let mut g = 0u64;
                for op in self.func.blocks[block_id].all_ops() {
                    if let OpKind::CellAlloc(cell) = op.kind {
                        g |= 1u64 << cell.0;
                    }
                }
                alloc_gen[rpo_idx] = g;
            }
            loop {
                let mut changed = false;
                for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                    let out = alloc_in[rpo_idx] | alloc_gen[rpo_idx];
                    self.func.blocks[block_id].term.for_each_succ(|succ| {
                        let s = self.doms.rpo_index(succ);
                        if s != UNREACHABLE {
                            let dst = &mut alloc_in[s as usize];
                            let next = *dst & out;
                            if next != *dst {
                                *dst = next;
                                changed = true;
                            }
                        }
                    });
                }
                if !changed {
                    break;
                }
            }
        }

        for (rpo_idx, &block_id) in rpo.iter().enumerate() {
            let mut cur = alloc_in[rpo_idx];
            for (position, op) in self.func.blocks[block_id].all_ops().enumerate() {
                if let Some(cell) = op_used_cell(&op.kind) {
                    if (cur & (1u64 << cell.0)) == 0 {
                        return Err(Self::err(format!(
                            "c{} is used at op {position} of b{} before being allocated on \
                             every path",
                            cell.0, block_id.0
                        )));
                    }
                }
                if let OpKind::CellAlloc(cell) = op.kind {
                    cur |= 1u64 << cell.0;
                }
            }
        }
        Ok(())
    }

    fn check_cells_wide(&self, rpo: &[RBlockId], cells: usize) -> Result<(), VerifyError> {
        let r = rpo.len();
        let words = cells.div_ceil(64);
        let tail_mask = {
            let rem = cells % 64;
            if rem == 0 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            }
        };
        let mut alloc_in = vec![u64::MAX; r * words];
        alloc_in[..words].fill(0);
        for b in 1..r {
            alloc_in[b * words + words - 1] = tail_mask;
        }

        if r > 1 {
            let mut alloc_gen = vec![0u64; r * words];
            for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                let base = rpo_idx * words;
                for op in self.func.blocks[block_id].all_ops() {
                    if let OpKind::CellAlloc(cell) = op.kind {
                        let idx = cell.0 as usize;
                        alloc_gen[base + idx / 64] |= 1u64 << (idx % 64);
                    }
                }
            }
            let mut out = vec![0u64; words];
            loop {
                let mut changed = false;
                for (rpo_idx, &block_id) in rpo.iter().enumerate() {
                    let base = rpo_idx * words;
                    for w in 0..words {
                        out[w] = alloc_in[base + w] | alloc_gen[base + w];
                    }
                    self.func.blocks[block_id].term.for_each_succ(|succ| {
                        let s = self.doms.rpo_index(succ);
                        if s != UNREACHABLE {
                            let dst_base = (s as usize) * words;
                            for (w, &src) in out.iter().enumerate() {
                                let dst = &mut alloc_in[dst_base + w];
                                let next = *dst & src;
                                if next != *dst {
                                    *dst = next;
                                    changed = true;
                                }
                            }
                        }
                    });
                }
                if !changed {
                    break;
                }
            }
        }

        let mut cur = vec![0u64; words];
        for (rpo_idx, &block_id) in rpo.iter().enumerate() {
            let base = rpo_idx * words;
            cur.copy_from_slice(&alloc_in[base..base + words]);
            for (position, op) in self.func.blocks[block_id].all_ops().enumerate() {
                if let Some(cell) = op_used_cell(&op.kind) {
                    let idx = cell.0 as usize;
                    if (cur[idx / 64] & (1u64 << (idx % 64))) == 0 {
                        return Err(Self::err(format!(
                            "c{} is used at op {position} of b{} before being allocated on \
                             every path",
                            cell.0, block_id.0
                        )));
                    }
                }
                if let OpKind::CellAlloc(cell) = op.kind {
                    let idx = cell.0 as usize;
                    cur[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }
        Ok(())
    }
}

/// Computes each block's unique predecessor id (`NO_PRED` if none, `MULTI_PRED` if >1 distinct
/// predecessor blocks target it) in a single O(blocks + edges) pass for `Invoke` privacy checks.
fn build_sole_pred(func: &Func) -> Vec<u32> {
    const NO_PRED: u32 = u32::MAX;
    const MULTI_PRED: u32 = u32::MAX - 1;
    let n = func.blocks.len();
    assert!(
        n < MULTI_PRED as usize,
        "invariant: block count overflows u32"
    );
    let mut sole_pred = vec![NO_PRED; n];
    for (pred_id, predecessor) in func.blocks.iter_enumerated() {
        predecessor.term.for_each_succ(|succ| {
            if let Some(slot) = sole_pred.get_mut(succ.0 as usize) {
                if *slot == NO_PRED {
                    *slot = pred_id.0;
                } else if *slot != pred_id.0 {
                    *slot = MULTI_PRED;
                }
            }
        });
    }
    sole_pred
}

#[inline]
fn block_targets_self(block: &RBlock, id: RBlockId) -> bool {
    let mut loops = false;
    block.term.for_each_succ(|succ| {
        if succ == id {
            loops = true;
        }
    });
    loops
}

#[inline]
fn op_used_cell(kind: &OpKind) -> Option<CellId> {
    match kind {
        OpKind::CellLoad(cell) | OpKind::CellStore { cell, .. } => Some(*cell),
        OpKind::BorrowView {
            root: Root::Cell(cell),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            ..
        }
        | OpKind::Drop {
            root: Root::Cell(cell),
            ..
        } => Some(*cell),
        _ => None,
    }
}

fn op_name(kind: &OpKind) -> &'static str {
    match kind {
        OpKind::Const(_) => "Const",
        OpKind::Copy(_) => "Copy",
        OpKind::Move(_) => "Move",
        OpKind::Aggregate { .. } => "Aggregate",
        OpKind::Repeat { .. } => "Repeat",
        OpKind::Field { .. } => "Field",
        OpKind::SetField { .. } => "SetField",
        OpKind::Discriminant(_) => "Discriminant",
        OpKind::SetDiscriminant { .. } => "SetDiscriminant",
        OpKind::CellAlloc(_) => "CellAlloc",
        OpKind::CellLoad(_) => "CellLoad",
        OpKind::CellStore { .. } => "CellStore",
        OpKind::BorrowView { .. } => "BorrowView",
        OpKind::RawView { .. } => "RawView",
        OpKind::SliceView { .. } => "SliceView",
        OpKind::Deref(_) => "Deref",
        OpKind::StoreThrough { .. } => "StoreThrough",
        OpKind::Binary { .. } => "Binary",
        OpKind::Unary { .. } => "Unary",
        OpKind::Cast { .. } => "Cast",
        OpKind::Call { .. } => "Call",
        OpKind::Intrinsic { .. } => "Intrinsic",
        OpKind::Host { .. } => "Host",
        OpKind::Drop { .. } => "Drop",
        OpKind::Assert { .. } => "Assert",
        OpKind::SpillRead(_) => "SpillRead",
        OpKind::SpillWrite { .. } => "SpillWrite",
        OpKind::NativeMap(_) => "NativeMap",
        OpKind::VtableEq { .. } => "VtableEq",
        OpKind::NativeRc(op) => op.op_name(),
        OpKind::NativeVec(op) => op.op_name(),
        OpKind::SoaVec(op) => op.op_name(),
    }
}
