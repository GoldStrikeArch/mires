//! Dominator-tree Global Value Numbering (GVN), pure-load CSE, and dominated-guard propagation
//! over JIR-R SSA.
//!
//! Performs a single iterative pre-order walk over the dominator tree with scoped undo-log tables:
//!
//! 1. **Pure SSA Expression GVN**: deduplicates purely functional, non-trapping ops (`Binary`,
//!    `Unary`, numeric/subtype `Cast`, direct non-cloned `Copy`, and `PtrMetadata` of `SliceView`),
//!    canonicalizing commutative symmetric ops (`Add`, `Mul`, `BitAnd`, `BitOr`, `BitXor`, `Eq`,
//!    `Ne`) and normalizing scalar constant operands without un-inlining `Const` literals.
//! 2. **Pure Memory/Field Load CSE**: deduplicates `Deref` (resolving `BorrowView` chains into
//!    canonical place paths without sharing view values themselves), `Field`, `Discriminant`,
//!    `CellLoad`, and read-only standard container accessors (`Vec::len`, `Vec::as_slice`,
//!    `String::len`, etc.). Conservatively clears the load table on multi-predecessor blocks
//!    (merges / loop headers), `Invoke` unwind edges, and any operation that may mutate memory
//!    (consulting [`crate::lower::semantic_ops`] and optional interprocedural
//!    [`EffectsSummaries`]).
//! 3. **Dominated-Guard Propagation**: tracks exact values established by single-predecessor
//!    `RTerm::Switch` edges and `plain_ops` `OpKind::Assert` guards (plus boolean `UnaryOp::Not`
//!    and integer complementary comparisons) to fold dominated redundant `RTerm::Switch`
//!    terminators into `RTerm::Goto` with [`Witness::BranchFold`] evidence.
//!
//! Replaced ops are left for `opt::dce` to sweep and compact, preserving value numbering until
//! cleanup. No moved or in-place-mutated value is ever recorded or substituted, guaranteeing
//! `Func::verify` preservation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hash, Hasher};

use crate::analysis::effects::{
    classify_pure_js_string_op, is_js_string_ty, PureJsStringOp, Purity as EffectsPurity,
    Summaries as EffectsSummaries,
};
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueDef,
    ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{AdtKind, TypeDescriptor, TypeKind};
use crate::jir::TypeTable;
use crate::lower::semantic_ops;
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use super::cfg::{mask, mask_bits, Cfg};
use super::dynamic_witness::{self, ActualSource, EmitReadSpec, GvnShadowSite, WitnessPass};
use super::witness::{IntBytes, Witness};

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
struct FastBuildHasher;

struct FastHasher(u64);

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

pub(super) const FLAG_EXCLUDED: u8 = 1 << 0;
pub(super) const FLAG_MUTATED: u8 = 1 << 1;
pub(super) const FLAG_WRITTEN: u8 = 1 << 2;

#[inline]
pub(super) fn peeled_desc(table: &TypeTable, ty: TypeId) -> Option<&TypeDescriptor> {
    let desc = table.get(ty)?;
    if desc.js.peeled == ty {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    }
}

/// Fast O(Ops), zero-allocation pre-check: returns `false` when `func` cannot possibly trigger
/// any GVN expression deduplication, pure-load CSE, direct identity substitution, or dominated
/// switch fold.
fn has_gvn_work(func: &Func, table: &TypeTable) -> bool {
    let entry_params = func.params();
    let mut bin_ops = 0u8;
    let mut un_ops = 0u8;
    let mut vtable_eq_ops = 0u8;
    let mut cast_ops = 0u8;
    let mut place_loads = 0u8;
    let mut discr_ops = 0u8;
    let mut std_reads = 0u8;
    let mut js_str_ops = 0u8;
    let mut host_preds = 0u8;
    let mut has_slice_view = false;
    let mut has_ptr_metadata = false;
    let mut has_eq_ne = false;
    let mut switches = 0u8;
    let mut asserts = 0u8;

    for (block_idx, block) in func.blocks.iter().enumerate() {
        if block_idx > 0 && block.params.len() >= 2 {
            return true;
        }
        if matches!(block.term, RTerm::Switch { .. }) {
            switches = switches.saturating_add(1);
            if switches >= 2 || asserts >= 1 || has_eq_ne || host_preds >= 1 {
                return true;
            }
        }
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Assert { .. } => {
                    asserts = 1;
                    if switches >= 1 || has_eq_ne || host_preds >= 1 {
                        return true;
                    }
                }
                OpKind::SliceView { .. } => {
                    has_slice_view = true;
                    if has_ptr_metadata {
                        return true;
                    }
                }
                OpKind::Intrinsic { args, .. } if args.len() == 2 && op.result.is_some() => {
                    has_slice_view = true;
                    if has_ptr_metadata {
                        return true;
                    }
                }
                OpKind::Copy(src) if op.result.is_some() && !entry_params.contains(src) => {
                    return true;
                }
                OpKind::Binary { op: bin, .. }
                    if op.result.is_some() && PureBinOp::from_binary(*bin).is_some() =>
                {
                    if matches!(bin, BinaryOp::Eq | BinaryOp::Ne) {
                        has_eq_ne = true;
                        if switches >= 1 || asserts >= 1 {
                            return true;
                        }
                    }
                    bin_ops += 1;
                    if bin_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Unary { op: un, .. } if op.result.is_some() => {
                    if *un == UnaryOp::PtrMetadata {
                        has_ptr_metadata = true;
                        if has_slice_view {
                            return true;
                        }
                    }
                    un_ops += 1;
                    if un_ops >= 2 {
                        return true;
                    }
                }
                OpKind::VtableEq { .. } if op.result.is_some() => {
                    vtable_eq_ops = vtable_eq_ops.saturating_add(1);
                    if vtable_eq_ops >= 2 || switches >= 1 || asserts >= 1 {
                        return true;
                    }
                }
                OpKind::Cast { kind, from, to, .. }
                    if op.result.is_some()
                        && PureCastKind::from_cast_typed(table, *kind, *from, *to).is_some() =>
                {
                    if matches!(kind, CastKind::IntToInt | CastKind::Subtype) && from == to {
                        return true;
                    }
                    cast_ops += 1;
                    if cast_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Deref(_) | OpKind::Field { .. } | OpKind::CellLoad(_)
                    if op.result.is_some() =>
                {
                    place_loads += 1;
                    if place_loads >= 2 {
                        return true;
                    }
                }
                OpKind::StoreThrough { .. } => {
                    place_loads += 1;
                    if place_loads >= 2 {
                        return true;
                    }
                }
                OpKind::Discriminant(_) if op.result.is_some() => {
                    discr_ops += 1;
                    if discr_ops >= 2 {
                        return true;
                    }
                }
                OpKind::NativeMap(m)
                    if op.result.is_some()
                        && matches!(
                            m.action,
                            mires_jir_ssa::repr::NativeMapAction::Len { .. }
                                | mires_jir_ssa::repr::NativeMapAction::IsEmpty { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Has { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                                | mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                                | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
                        ) =>
                {
                    std_reads += 1;
                    if std_reads >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if op.result.is_some()
                    && args.len() == 1
                    && StdReadOp::from_standard(*std_op).is_some() =>
                {
                    std_reads += 1;
                    if std_reads >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Extern(_)),
                    args,
                    ..
                } if op.result.is_some()
                    && matches!(args.len(), 1 | 2)
                    && is_js_string_ty(table, func.values[args[0]].ty) =>
                {
                    js_str_ops += 1;
                    if js_str_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Marker { .. }),
                    args,
                    ..
                } if op.result.is_some() && args.len() == 1 => {
                    host_preds = host_preds.saturating_add(1);
                    if host_preds >= 2 || switches >= 1 || asserts >= 1 {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Runs GVN, pure-load CSE, and dominated-guard propagation without interned names or witness
/// output. Production callers use [`run_with_interns_and_effects`].
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "default-interns GVN wrapper used by unit tests")
)]
pub fn run(func: &mut Func, table: &TypeTable, effects: Option<&EffectsSummaries>) -> bool {
    run_with_interns_and_effects(func, table, None, effects, &mut Vec::new())
}

/// Runs GVN, pure-load CSE, and dominated-guard propagation over `func` in place, consulting
/// `interns` and interprocedural `effects` for read-only calls/intrinsics and recording
/// [`Witness::BranchFold`] for any folded dominated `Switch`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-shadow GVN wrapper used by unit tests and direct callers"
    )
)]
pub fn run_with_interns_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
) -> bool {
    run_with_dynamic_witness(
        func,
        table,
        interns,
        effects,
        witnesses,
        dynamic_witness::enabled(),
    )
}

/// Runs GVN with explicit control over dynamic shadow witness emission (`MIRES_DYNAMIC_WITNESS=1`).
pub(crate) fn run_with_dynamic_witness(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
    emit_dynamic_witness: bool,
) -> bool {
    if func.blocks.is_empty() || !has_gvn_work(func, table) {
        return false;
    }

    let shadow_protected = if emit_dynamic_witness {
        dynamic_witness::collect_shadow_protected(func, interns)
    } else {
        dynamic_witness::ShadowProtected::default()
    };
    let bool_ty = emit_dynamic_witness
        .then(|| dynamic_witness::find_bool_ty(table))
        .flatten();

    let multi_block = func.blocks.len() > 1;
    let (defs, val_flags) = scan_defs_and_flags(func);
    let n_values = func.values.len();

    let mut state = GvnState {
        table,
        interns,
        effects,
        defs,
        val_flags,
        exprs: ScopedMap::new(multi_block),
        loads: ScopedMap::new(multi_block),
        deref_alias: ScopedMap::new(multi_block),
        known_val: ScopedDenseMap::new(n_values, multi_block),
        known_host_obj: ScopedDenseMap::new(n_values, multi_block),
        subst: ScopedDenseMap::new(n_values, multi_block),
        dead_stores: BTreeMap::new(),
        emit_dynamic_witness,
        bool_ty,
        shadow_blocks: shadow_protected.blocks,
        shadow_vals: shadow_protected.values,
        shadow_checks: Vec::new(),
        changed: false,
    };

    if !multi_block {
        state.process_block(func, RBlockId(0), witnesses);
    } else {
        let cfg = Cfg::of(func);
        let mut dom_children: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), func.blocks.len());
        for &bb in &cfg.doms.rpo {
            if let Some(idom) = cfg.doms.idom[bb] {
                dom_children[idom].push(bb);
            }
        }

        enum Frame {
            Enter {
                bb: RBlockId,
                edge_fact: Option<(ValueId, u128, IntBytes)>,
                clear_loads: bool,
            },
            Exit(GvnScopeMark),
        }

        let mut stack = Vec::with_capacity(cfg.doms.rpo.len().min(64) * 2);
        stack.push(Frame::Enter {
            bb: RBlockId(0),
            edge_fact: None,
            clear_loads: true,
        });

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Exit(mark) => state.rollback(mark),
                Frame::Enter {
                    bb,
                    edge_fact,
                    clear_loads,
                } => {
                    stack.push(Frame::Exit(state.mark()));

                    if clear_loads {
                        state.clear_loads();
                    }
                    if let Some((scrut_key, bits, bytes)) = edge_fact {
                        state.record_known_value(func, scrut_key, bits, bytes);
                    }
                    state.unify_lockstep_iv_params(func, &cfg, bb);

                    state.process_block(func, bb, witnesses);

                    for &child in dom_children[bb].iter().rev() {
                        let is_single_pred = {
                            let mut preds = cfg.reachable_preds(child);
                            matches!(
                                (preds.next(), preds.next()),
                                (Some(pred), None) if pred == bb
                            )
                        };
                        let is_invoke_unwind = matches!(
                            &func.blocks[bb].term,
                            RTerm::Invoke { normal, .. } if normal.block != child
                        );
                        let child_edge_fact = if is_single_pred {
                            state.switch_edge_fact(func, bb, child)
                        } else {
                            None
                        };
                        stack.push(Frame::Enter {
                            bb: child,
                            edge_fact: child_edge_fact,
                            clear_loads: !is_single_pred || is_invoke_unwind,
                        });
                    }
                }
            }
        }
    }

    state.sweep_dead_stores(func);
    if !state.shadow_checks.is_empty()
        && dynamic_witness::materialize_gvn_checks(func, table, interns, state.shadow_checks)
    {
        state.changed = true;
    }
    state.changed
}

/// Undo-logged scoped hash map with O(1) `clear` and exact LIFO rollback.
struct ScopedMap<K, V> {
    map: FastMap<K, V>,
    undo: Vec<Undo<K, V>>,
    record_undo: bool,
}

enum Undo<K, V> {
    Insert(K),
    Replace(K, V),
    Remove(K, V),
    Clear(FastMap<K, V>),
}

impl<K: Eq + Hash + Clone, V> ScopedMap<K, V> {
    fn new(record_undo: bool) -> Self {
        Self {
            map: FastMap::with_hasher(FastBuildHasher),
            undo: Vec::new(),
            record_undo,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn mark(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    fn insert(&mut self, key: K, value: V) {
        if !self.record_undo {
            self.map.insert(key, value);
            return;
        }
        match self.map.insert(key.clone(), value) {
            None => self.undo.push(Undo::Insert(key)),
            Some(prev) => self.undo.push(Undo::Replace(key, prev)),
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        if self.map.is_empty() {
            return;
        }
        if !self.record_undo {
            self.map.retain(|k, v| keep(k, v));
            return;
        }
        let to_remove: Vec<K> = self
            .map
            .iter()
            .filter(|&(k, v)| !keep(k, v))
            .map(|(k, _)| k.clone())
            .collect();
        for key in to_remove {
            if let Some(prev) = self.map.remove(&key) {
                self.undo.push(Undo::Remove(key, prev));
            }
        }
    }

    fn clear(&mut self) {
        if !self.map.is_empty() {
            if !self.record_undo {
                self.map.clear();
                return;
            }
            let saved = std::mem::replace(&mut self.map, FastMap::with_hasher(FastBuildHasher));
            self.undo.push(Undo::Clear(saved));
        }
    }

    fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().expect("undo len > mark") {
                Undo::Insert(key) => {
                    self.map.remove(&key);
                }
                Undo::Replace(key, prev) | Undo::Remove(key, prev) => {
                    self.map.insert(key, prev);
                }
                Undo::Clear(saved) => {
                    self.map = saved;
                }
            }
        }
    }
}

/// Lazily allocated dense `ValueId`-indexed scoped map with O(1) lookup, O(1) empty check, and
/// LIFO rollback. Avoids hashing on every operand in `resolve_subst` and `known_val`.
struct ScopedDenseMap<V: Copy> {
    len: usize,
    slots: Vec<Option<V>>,
    undo: Vec<(ValueId, Option<V>)>,
    active: usize,
    record_undo: bool,
}

impl<V: Copy> ScopedDenseMap<V> {
    fn new(len: usize, record_undo: bool) -> Self {
        Self {
            len,
            slots: Vec::new(),
            undo: Vec::new(),
            active: 0,
            record_undo,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active == 0
    }

    #[inline]
    fn mark(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    fn get(&self, key: ValueId) -> Option<V> {
        if self.active == 0 {
            return None;
        }
        self.slots.get(key.0 as usize).copied().flatten()
    }

    #[inline]
    fn insert(&mut self, key: ValueId, value: V) {
        if self.slots.is_empty() {
            self.slots.resize(self.len, None);
        }
        let slot = &mut self.slots[key.0 as usize];
        let prev = *slot;
        if prev.is_none() {
            self.active += 1;
        }
        *slot = Some(value);
        if self.record_undo {
            self.undo.push((key, prev));
        }
    }

    fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let (key, prev) = self.undo.pop().expect("undo len > mark");
            let slot = &mut self.slots[key.0 as usize];
            if slot.is_some() && prev.is_none() {
                self.active -= 1;
            } else if slot.is_none() && prev.is_some() {
                self.active += 1;
            }
            *slot = prev;
        }
    }
}

/// Canonical operand key used inside expression and projection keys so duplicate scalar literals
/// match without un-inlining `OpKind::Const`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum OperandKey {
    Val(ValueId),
    Const { bits: u128, ty: TypeId },
}

/// Pure, non-trapping subset of [`BinaryOp`] eligible for SSA expression GVN.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum PureBinOp {
    Add,
    AddUnchecked,
    Sub,
    SubUnchecked,
    Mul,
    MulUnchecked,
    BitXor,
    BitAnd,
    BitOr,
    Shl,
    ShlUnchecked,
    Shr,
    ShrUnchecked,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Cmp,
    Offset,
}

impl PureBinOp {
    fn from_binary(op: BinaryOp) -> Option<Self> {
        Some(match op {
            BinaryOp::Add => Self::Add,
            BinaryOp::AddUnchecked => Self::AddUnchecked,
            BinaryOp::Sub => Self::Sub,
            BinaryOp::SubUnchecked => Self::SubUnchecked,
            BinaryOp::Mul => Self::Mul,
            BinaryOp::MulUnchecked => Self::MulUnchecked,
            BinaryOp::BitXor => Self::BitXor,
            BinaryOp::BitAnd => Self::BitAnd,
            BinaryOp::BitOr => Self::BitOr,
            BinaryOp::Shl => Self::Shl,
            BinaryOp::ShlUnchecked => Self::ShlUnchecked,
            BinaryOp::Shr => Self::Shr,
            BinaryOp::ShrUnchecked => Self::ShrUnchecked,
            BinaryOp::Eq => Self::Eq,
            BinaryOp::Ne => Self::Ne,
            BinaryOp::Lt => Self::Lt,
            BinaryOp::Le => Self::Le,
            BinaryOp::Gt => Self::Gt,
            BinaryOp::Ge => Self::Ge,
            BinaryOp::Cmp => Self::Cmp,
            BinaryOp::Offset => Self::Offset,
            BinaryOp::Div
            | BinaryOp::Rem
            | BinaryOp::AddWithOverflow
            | BinaryOp::SubWithOverflow
            | BinaryOp::MulWithOverflow => return None,
        })
    }

    fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::AddUnchecked
                | Self::Mul
                | Self::MulUnchecked
                | Self::BitXor
                | Self::BitAnd
                | Self::BitOr
                | Self::Eq
                | Self::Ne
        )
    }

    /// Logical negation of an integer comparison (sound only for total orders, never floats).
    fn negated_int_cmp(self) -> Option<Self> {
        Some(match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Ge => Self::Lt,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum PureUnaryOp {
    Not,
    Neg,
    PtrMetadata,
}

impl From<UnaryOp> for PureUnaryOp {
    fn from(op: UnaryOp) -> Self {
        match op {
            UnaryOp::Not => Self::Not,
            UnaryOp::Neg => Self::Neg,
            UnaryOp::PtrMetadata => Self::PtrMetadata,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum PureCastKind {
    IntToInt,
    FloatToInt,
    FloatToFloat,
    IntToFloat,
    Subtype,
    StrToBytes,
}

/// Whether `kind` converts an immutable `&str` reference into an immutable byte-slice or raw byte
/// pointer (`&[u8]`, `*const [u8]`, `*const u8`). Rust `&str` is guaranteed valid, immutable UTF-8,
/// so viewing its bytes is pure, non-trapping, and invariant across memory mutations.
pub(super) fn is_pure_str_to_bytes_cast(
    table: &TypeTable,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    if !matches!(kind, CastKind::Transmute | CastKind::PtrToPtr) {
        return false;
    }
    let Some(TypeKind::Reference {
        mutable: false,
        pointee: from_pt,
    }) = peeled_desc(table, from).map(|d| &d.kind)
    else {
        return false;
    };
    if !matches!(
        peeled_desc(table, *from_pt).map(|d| &d.kind),
        Some(TypeKind::Str)
    ) {
        return false;
    }
    let to_pt = match peeled_desc(table, to).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        })
        | Some(TypeKind::RawPointer {
            mutable: false,
            pointee,
        }) => *pointee,
        _ => return false,
    };
    match peeled_desc(table, to_pt).map(|d| &d.kind) {
        Some(TypeKind::Slice(elem)) => table.byte_element(*elem),
        _ => table.byte_element(to_pt),
    }
}

impl PureCastKind {
    fn from_cast_typed(
        table: &TypeTable,
        kind: CastKind,
        from: TypeId,
        to: TypeId,
    ) -> Option<Self> {
        Some(match kind {
            CastKind::IntToInt => Self::IntToInt,
            CastKind::FloatToInt => Self::FloatToInt,
            CastKind::FloatToFloat => Self::FloatToFloat,
            CastKind::IntToFloat => Self::IntToFloat,
            CastKind::Subtype => Self::Subtype,
            CastKind::Transmute | CastKind::PtrToPtr
                if is_pure_str_to_bytes_cast(table, kind, from, to) =>
            {
                Self::StrToBytes
            }
            CastKind::PointerExposeProvenance
            | CastKind::PointerWithExposedProvenance
            | CastKind::PointerCoercion
            | CastKind::PtrToPtr
            | CastKind::FnPtrToPtr
            | CastKind::Transmute
            | CastKind::DynUpcast { .. } => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ExprKey {
    Binary {
        op: PureBinOp,
        l: OperandKey,
        r: OperandKey,
        op_ty: TypeId,
        res_ty: TypeId,
    },
    Unary {
        op: PureUnaryOp,
        v: OperandKey,
        op_ty: TypeId,
        res_ty: TypeId,
    },
    Cast {
        kind: PureCastKind,
        v: OperandKey,
        from: TypeId,
        to: TypeId,
    },
    JsStringLen {
        s: OperandKey,
        res_ty: TypeId,
    },
    JsStringCharCodeAt {
        s: OperandKey,
        idx: OperandKey,
        res_ty: TypeId,
    },
    NativeMapSlotIsHit {
        slot: ValueId,
        res_ty: TypeId,
    },
    VtableEq {
        fat: ValueId,
        vtable: StrId,
        res_ty: TypeId,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum PlaceRoot {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum ProjKey {
    Deref,
    Field {
        field: u32,
        ty: TypeId,
    },
    Index(OperandKey),
    /// Constant array/slice element index, unifying `Proj::ConstantIndex` and unsigned constant
    /// `Proj::Index(Const)` into one canonical projection step.
    ConstIndex {
        offset: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
    Downcast {
        variant: u32,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum StdReadOp {
    VecLen,
    VecCapacity,
    VecIsEmpty,
    VecAsSlice,
    StringLen,
    StringCapacity,
    StringAsStr,
    StrLen,
    StrIsAscii,
    BTreeMapLen,
    BTreeMapIsEmpty,
}

impl StdReadOp {
    pub(super) fn from_standard(op: StandardOperation) -> Option<Self> {
        Some(match op {
            StandardOperation::VecLen => Self::VecLen,
            StandardOperation::VecCapacity => Self::VecCapacity,
            StandardOperation::VecIsEmpty => Self::VecIsEmpty,
            StandardOperation::VecAsSlice => Self::VecAsSlice,
            StandardOperation::StringLen => Self::StringLen,
            StandardOperation::StringCapacity => Self::StringCapacity,
            StandardOperation::StringAsStr => Self::StringAsStr,
            StandardOperation::StrLen => Self::StrLen,
            StandardOperation::StrIsAscii => Self::StrIsAscii,
            StandardOperation::BTreeMapLen => Self::BTreeMapLen,
            StandardOperation::BTreeMapIsEmpty => Self::BTreeMapIsEmpty,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum RecvKey {
    Place { root: PlaceRoot, path: Vec<ProjKey> },
    Val(ValueId),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum LoadKey {
    Place {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ty: TypeId,
    },
    RawPlace {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ptr_ty: TypeId,
        ty: TypeId,
    },
    Discriminant {
        base: ValueId,
        ty: TypeId,
    },
    StdRead {
        op: StdReadOp,
        recv: RecvKey,
        ty: TypeId,
    },
    NativeMapLen {
        recv: RecvKey,
        ty: TypeId,
    },
    NativeMapIsEmpty {
        recv: RecvKey,
        ty: TypeId,
    },
    NativeMapHas {
        recv: RecvKey,
        key_kind: mires_jir_ssa::repr::NativeMapKeyKind,
        primary: OperandKey,
        secondary: Option<OperandKey>,
        ty: TypeId,
    },
    NativeMapProbe {
        recv: RecvKey,
        key_kind: mires_jir_ssa::repr::NativeMapKeyKind,
        primary: OperandKey,
        secondary: Option<OperandKey>,
        ty: TypeId,
    },
    NativeMapSlotReadVal {
        recv: RecvKey,
        slot: ValueId,
        ty: TypeId,
    },
    NativeMapTier1Field {
        recv: RecvKey,
        field: mires_jir_ssa::repr::Tier1ArrayField,
        ty: TypeId,
    },
}

/// Atomic rollback checkpoint bundling all scoped tables in [`GvnState`] so individual
/// undo marks cannot be transposed or partially rolled back.
#[must_use]
struct GvnScopeMark {
    exprs: usize,
    loads: usize,
    deref_alias: usize,
    known_val: usize,
    known_host_obj: usize,
    subst: usize,
}

struct GvnState<'a> {
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    effects: Option<&'a EffectsSummaries>,
    defs: IndexVec<ValueId, Option<(RBlockId, u32)>>,
    /// Packed `FLAG_EXCLUDED` / `FLAG_MUTATED` / `FLAG_WRITTEN` bits per value.
    val_flags: IndexVec<ValueId, u8>,
    exprs: ScopedMap<ExprKey, ValueId>,
    loads: ScopedMap<LoadKey, ValueId>,
    /// Live snapshot aliases `val -> (root, path)` for unmutated `val = Deref(ptr)` / `CellLoad(c)`
    /// aggregates while `(root, path)` has not been mutated since the snapshot.
    deref_alias: ScopedMap<ValueId, (PlaceRoot, Vec<ProjKey>)>,
    known_val: ScopedDenseMap<(u128, IntBytes)>,
    /// Values proven to satisfy `HostIntrinsic::IsObject(v) == true` (`typeof v === "object" &&
    /// v !== null`) along the dominating path.
    known_host_obj: ScopedDenseMap<bool>,
    subst: ScopedDenseMap<ValueId>,
    /// Intra-block overwritten `OpKind::StoreThrough` indices queued for post-walk compaction so
    /// `self.defs` op indices stay valid across the entire dominator walk.
    dead_stores: BTreeMap<RBlockId, Vec<usize>>,
    emit_dynamic_witness: bool,
    bool_ty: Option<TypeId>,
    shadow_blocks: BTreeSet<RBlockId>,
    shadow_vals: BTreeSet<ValueId>,
    shadow_checks: Vec<GvnShadowSite>,
    changed: bool,
}

type PendingStores = BTreeMap<(PlaceRoot, Vec<ProjKey>), (usize, TypeId)>;

impl GvnState<'_> {
    #[inline]
    fn is_excluded(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_EXCLUDED) != 0
    }

    #[inline]
    fn is_mutated(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_MUTATED) != 0
    }

    #[inline]
    fn is_written(&self, v: ValueId) -> bool {
        (self.val_flags[v] & FLAG_WRITTEN) != 0
    }

    fn mark(&self) -> GvnScopeMark {
        GvnScopeMark {
            exprs: self.exprs.mark(),
            loads: self.loads.mark(),
            deref_alias: self.deref_alias.mark(),
            known_val: self.known_val.mark(),
            known_host_obj: self.known_host_obj.mark(),
            subst: self.subst.mark(),
        }
    }

    fn rollback(&mut self, mark: GvnScopeMark) {
        self.exprs.rollback(mark.exprs);
        self.loads.rollback(mark.loads);
        self.deref_alias.rollback(mark.deref_alias);
        self.known_val.rollback(mark.known_val);
        self.known_host_obj.rollback(mark.known_host_obj);
        self.subst.rollback(mark.subst);
    }

    fn clear_loads(&mut self) {
        self.loads.clear();
        self.deref_alias.clear();
    }

    #[inline]
    fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let (block, idx) = self.defs.get(v).copied().flatten()?;
        func.blocks.get(block)?.op(idx as usize).map(|op| &op.kind)
    }

    #[inline]
    fn resolve_subst(&self, mut v: ValueId) -> ValueId {
        if self.subst.is_empty() {
            return v;
        }
        for _ in 0..16 {
            let Some(next) = self.subst.get(v) else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    /// Key-only canonical value: chases `subst` and peels direct non-cloned `Copy`/`Move` chains
    /// without ever emitting a moved value into IR.
    fn key_val(&self, func: &Func, v: ValueId) -> ValueId {
        let mut cur = self.resolve_subst(v);
        for _ in 0..16 {
            let Some(OpKind::Copy(src) | OpKind::Move(src)) = self.def_kind(func, cur) else {
                break;
            };
            let cur_def = func.values[cur];
            let src_def = func.values[*src];
            if cur_def.carrier != Carrier::Baseline
                || src_def.carrier != Carrier::Baseline
                || cur_def.ty != src_def.ty
                || !is_cse_result_ty(self.table, cur_def)
                || self.is_mutated(cur)
                || self.is_mutated(*src)
            {
                break;
            }
            let next = self.resolve_subst(*src);
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    }

    fn operand_key(&self, func: &Func, v: ValueId) -> OperandKey {
        let k = self.key_val(func, v);
        let def = func.values[k];
        if is_cse_result_ty(self.table, def) {
            if let Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) = self.def_kind(func, k) {
                return OperandKey::Const {
                    bits: canonical_scalar_bits(self.table, def.ty, *bits, *bytes),
                    ty: def.ty,
                };
            }
        }
        OperandKey::Val(k)
    }

    fn proj_key(&self, func: &Func, proj: Proj) -> ProjKey {
        match proj {
            Proj::Deref => ProjKey::Deref,
            Proj::Field { field, ty } => ProjKey::Field { field, ty },
            Proj::Index(idx) => {
                let op_key = self.operand_key(func, idx);
                if let OperandKey::Const { bits, ty } = op_key {
                    if matches!(self.table.int_info(ty), Some((false, _))) {
                        if let Ok(offset) = u64::try_from(bits) {
                            return ProjKey::ConstIndex {
                                offset,
                                from_end: false,
                            };
                        }
                    }
                }
                ProjKey::Index(op_key)
            }
            Proj::ConstantIndex {
                offset, from_end, ..
            } => ProjKey::ConstIndex { offset, from_end },
            Proj::Subslice { from, to, from_end } => ProjKey::Subslice { from, to, from_end },
            Proj::Downcast { variant } => ProjKey::Downcast { variant },
        }
    }

    fn root_key(&self, func: &Func, root: Root) -> PlaceRoot {
        match root {
            Root::Value(v) => PlaceRoot::Value(self.key_val(func, v)),
            Root::Cell(c) => PlaceRoot::Cell(c),
        }
    }

    /// Resolves a `BorrowView` chain by collapsing `BorrowView` + leading `Proj::Deref` steps
    /// (`*(&place) == place`). Returns `None` if `ptr` is not a `BorrowView`.
    fn resolve_borrow_place(&self, func: &Func, ptr: ValueId) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        let p = self.key_val(func, ptr);
        let OpKind::BorrowView { root, path, .. } = self.def_kind(func, p)? else {
            return None;
        };
        let mut cur_root = self.root_key(func, *root);
        let mut cur_path: Vec<ProjKey> =
            path.iter().map(|&step| self.proj_key(func, step)).collect();
        for _ in 0..16 {
            let PlaceRoot::Value(inner) = cur_root else {
                break;
            };
            if cur_path.first() != Some(&ProjKey::Deref) {
                break;
            }
            let inner_k = self.key_val(func, inner);
            let Some(OpKind::BorrowView {
                root: ir, path: ip, ..
            }) = self.def_kind(func, inner_k)
            else {
                break;
            };
            let mut merged = Vec::with_capacity(ip.len() + cur_path.len() - 1);
            merged.extend(ip.iter().map(|&step| self.proj_key(func, step)));
            merged.extend_from_slice(&cur_path[1..]);
            cur_root = self.root_key(func, *ir);
            cur_path = merged;
        }
        normalize_place_path(func, self.table, cur_root, &mut cur_path);
        Some((cur_root, cur_path))
    }

    /// Resolves `ptr` to a safe non-raw-pointer place `(root, path)` suitable for whole-aggregate
    /// snapshot aliasing on `OpKind::Deref(ptr)`.
    fn resolve_safe_deref_place(
        &self,
        func: &Func,
        ptr: ValueId,
    ) -> Option<(PlaceRoot, Vec<ProjKey>)> {
        if let Some((root, path)) = self.resolve_borrow_place(func, ptr) {
            return is_safe_ref_place(func, self.table, root, &path).then_some((root, path));
        }
        let p = self.key_val(func, ptr);
        if matches!(self.def_kind(func, p), Some(OpKind::RawView { .. })) {
            return None;
        }
        let ptr_ty = func.values[p].ty;
        if self.table.crosses_transparent_union(ptr_ty) {
            return None;
        }
        if matches!(
            peeled_desc(self.table, ptr_ty).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if !self.table.crosses_transparent_union(*pointee)
        ) {
            Some((PlaceRoot::Value(p), vec![ProjKey::Deref]))
        } else {
            None
        }
    }

    fn deref_load_key(&self, func: &Func, ptr: ValueId, res_ty: TypeId) -> LoadKey {
        if let Some((root, path)) = self.resolve_borrow_place(func, ptr) {
            return LoadKey::Place {
                root,
                path,
                ty: res_ty,
            };
        }
        let p = self.key_val(func, ptr);
        if let Some(OpKind::RawView { root, path, .. }) = self.def_kind(func, p) {
            return LoadKey::RawPlace {
                root: self.root_key(func, *root),
                path: path.iter().map(|&step| self.proj_key(func, step)).collect(),
                ptr_ty: func.values[p].ty,
                ty: res_ty,
            };
        }
        LoadKey::Place {
            root: PlaceRoot::Value(p),
            path: vec![ProjKey::Deref],
            ty: res_ty,
        }
    }

    /// Expands a direct element/field load on an unmutated snapshot value (`arr = Deref(state)`)
    /// into its equivalent live place key under `state` while `state` has not been mutated.
    fn alias_place_load_key(&self, func: &Func, key: &LoadKey) -> Option<LoadKey> {
        if self.deref_alias.is_empty() {
            return None;
        }
        let LoadKey::Place {
            root: PlaceRoot::Value(base),
            path,
            ty,
        } = key
        else {
            return None;
        };
        if path.is_empty() || path.contains(&ProjKey::Deref) {
            return None;
        }
        let (alias_root, alias_prefix) = self.deref_alias.get(base)?;
        let mut full_path = Vec::with_capacity(alias_prefix.len() + path.len());
        full_path.extend_from_slice(alias_prefix);
        full_path.extend_from_slice(path);
        normalize_place_path(func, self.table, *alias_root, &mut full_path);
        Some(LoadKey::Place {
            root: *alias_root,
            path: full_path,
            ty: *ty,
        })
    }

    fn lookup_load_with_alias(
        &self,
        key: &LoadKey,
        alias_key: Option<&LoadKey>,
    ) -> Option<ValueId> {
        if let Some(&existing) = self.loads.get(key) {
            return Some(existing);
        }
        alias_key.and_then(|ak| self.loads.get(ak).copied())
    }

    #[inline]
    fn can_emit_gvn_shadow(&self, func: &Func, actual: ValueId, expected: ValueId) -> bool {
        if !self.emit_dynamic_witness || actual == expected || self.bool_ty.is_none() {
            return false;
        }
        let a_def = func.values[actual];
        let e_def = func.values[expected];
        a_def.ty == e_def.ty
            && a_def.carrier == Carrier::Baseline
            && e_def.carrier == Carrier::Baseline
            && dynamic_witness::is_checkable_scalar_ty(self.table, a_def.ty)
    }

    fn record_or_subst_load_with_alias(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        key: LoadKey,
        alias_key: Option<LoadKey>,
        res: ValueId,
    ) {
        if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
            let target = self.resolve_subst(existing);
            self.subst.insert(res, target);
            if self.can_emit_gvn_shadow(func, res, target) {
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::Existing(res),
                    expected: target,
                    ty: func.values[res].ty,
                    origin: func.blocks[bb].plain_ops[idx].origin,
                });
            }
            return;
        }
        self.loads.insert(key, res);
        if let Some(ak) = alias_key {
            self.loads.insert(ak, res);
        }
    }

    /// Invalidates cached loads and snapshot aliases on `OpKind::StoreThrough { ptr, .. }`,
    /// preserving only cached `LoadKey::Place` entries provably disjoint from the written
    /// field or constant index on the exact same base place.
    fn invalidate_store_through_resolved(
        &mut self,
        func: &Func,
        resolved: Option<(PlaceRoot, &[ProjKey])>,
    ) {
        let Some((store_root, store_path)) = resolved else {
            self.clear_loads();
            return;
        };
        let has_disjoint_step = store_path
            .iter()
            .any(|step| matches!(step, ProjKey::Field { .. } | ProjKey::ConstIndex { .. }));
        if !has_disjoint_step || !is_safe_ref_place(func, self.table, store_root, store_path) {
            self.clear_loads();
            return;
        }
        let table = self.table;
        self.loads.retain(|load_key, _| match load_key {
            LoadKey::Place { root, path, .. } => {
                places_provably_disjoint(func, table, store_root, store_path, *root, path)
            }
            LoadKey::RawPlace { .. }
            | LoadKey::Discriminant { .. }
            | LoadKey::StdRead { .. }
            | LoadKey::NativeMapLen { .. }
            | LoadKey::NativeMapIsEmpty { .. }
            | LoadKey::NativeMapHas { .. }
            | LoadKey::NativeMapProbe { .. }
            | LoadKey::NativeMapSlotReadVal { .. }
            | LoadKey::NativeMapTier1Field { .. } => false,
        });
        self.deref_alias.retain(|_, (alias_root, alias_path)| {
            places_provably_disjoint(func, table, store_root, store_path, *alias_root, alias_path)
        });
    }

    fn sweep_dead_stores(&mut self, func: &mut Func) {
        if self.dead_stores.is_empty() {
            return;
        }
        for (bb, mut indices) in std::mem::take(&mut self.dead_stores) {
            indices.sort_unstable();
            indices.dedup();
            let mut drop_pos = 0usize;
            let mut idx = 0usize;
            func.blocks[bb].plain_ops.retain(|_| {
                let keep = if drop_pos < indices.len() && indices[drop_pos] == idx {
                    drop_pos += 1;
                    false
                } else {
                    true
                };
                idx += 1;
                keep
            });
            self.changed = true;
        }
    }

    fn analyze_store_through(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        ptr: ValueId,
        v: ValueId,
        pending_dead_stores: &mut PendingStores,
    ) {
        let resolved = self.resolve_borrow_place(func, ptr);
        if !self.loads.is_empty() || !self.deref_alias.is_empty() {
            self.invalidate_store_through_resolved(
                func,
                resolved.as_ref().map(|(r, p)| (*r, p.as_slice())),
            );
        }

        let Some((store_root, store_path)) = resolved else {
            pending_dead_stores.clear();
            return;
        };
        let Some(place_ty) = safe_place_target_ty(func, self.table, store_root, &store_path) else {
            pending_dead_stores.clear();
            return;
        };
        let v_def = func.values[v];
        let ptr_pointee_matches = self
            .table
            .pointee(func.values[ptr].ty)
            .is_none_or(|pt| pt == place_ty);
        let exact_typed =
            v_def.ty == place_ty && ptr_pointee_matches && is_non_opaque_ty(self.table, place_ty);

        // Part 1B: conservative intra-block DSE on exact constant-path safe places.
        if exact_typed && !self.table.is_zst(place_ty) && is_dse_const_path(&store_path) {
            let store_key = (store_root, store_path.clone());
            if let Some(&(prev_idx, prev_ty)) = pending_dead_stores.get(&store_key) {
                if prev_ty == place_ty {
                    self.dead_stores.entry(bb).or_default().push(prev_idx);
                }
            }
            let table = self.table;
            pending_dead_stores.retain(|(other_root, other_path), _| {
                (*other_root == store_root && other_path.as_slice() == store_path.as_slice())
                    || places_provably_disjoint(
                        func,
                        table,
                        store_root,
                        &store_path,
                        *other_root,
                        other_path,
                    )
            });
            pending_dead_stores.insert(store_key, (idx, place_ty));
        } else {
            pending_dead_stores.clear();
        }

        // Part 1A: store-to-load forwarding for direct non-excluded scalar baseline values.
        if exact_typed
            && !self.is_excluded(v)
            && is_cse_result_ty(self.table, v_def)
            && !matches!(
                self.def_kind(func, v),
                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
            )
        {
            self.loads.insert(
                LoadKey::Place {
                    root: store_root,
                    path: store_path,
                    ty: v_def.ty,
                },
                v,
            );
        }
    }

    fn flush_pending_dead_stores_on_deref(
        &self,
        func: &Func,
        ptr: ValueId,
        pending_dead_stores: &mut PendingStores,
    ) {
        if pending_dead_stores.is_empty() {
            return;
        }
        let Some((read_root, read_path)) = self.resolve_safe_deref_place(func, ptr) else {
            pending_dead_stores.clear();
            return;
        };
        let table = self.table;
        pending_dead_stores.retain(|(store_root, store_path), _| {
            places_provably_disjoint(func, table, *store_root, store_path, read_root, &read_path)
        });
    }

    fn analyze_deref_op(
        &mut self,
        func: &mut Func,
        bb: RBlockId,
        idx: usize,
        ptr: ValueId,
        op_result: Option<ValueId>,
        pending_dead_stores: &mut PendingStores,
    ) {
        let mut forwarded = false;
        let mut kept_shadow_read = false;
        if let Some(res) = op_result {
            let res_def = func.values[res];
            if !self.is_mutated(res) && is_cse_result_ty(self.table, res_def) {
                let key = self.deref_load_key(func, ptr, res_def.ty);
                let alias_key = self.alias_place_load_key(func, &key);
                if let Some(existing) = self.lookup_load_with_alias(&key, alias_key.as_ref()) {
                    let target = self.resolve_subst(existing);
                    if self.can_emit_gvn_shadow(func, res, target) {
                        let origin = func.blocks[bb].plain_ops[idx].origin;
                        if !self.is_excluded(res) {
                            // Keep the original `Deref(ptr)` live as `actual` while forwarding all
                            // downstream uses to `target`. Flush `pending_dead_stores` so DSE never
                            // drops a store observed by the kept shadow load.
                            self.subst.insert(res, target);
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: bb,
                                anchor_val: res,
                                actual: ActualSource::Existing(res),
                                expected: target,
                                ty: res_def.ty,
                                origin,
                            });
                        } else {
                            let orig_kind = std::mem::replace(
                                &mut func.blocks[bb].plain_ops[idx].kind,
                                OpKind::Copy(target),
                            );
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: bb,
                                anchor_val: res,
                                actual: ActualSource::EmitRead(Box::new(EmitReadSpec {
                                    helper: None,
                                    read_kind: orig_kind,
                                })),
                                expected: target,
                                ty: res_def.ty,
                                origin,
                            });
                        }
                        kept_shadow_read = true;
                        forwarded = true;
                    } else {
                        // Rewrite in-place to `Copy(target)` so the eliminated load no longer reads
                        // memory (preserving `pending_dead_stores` and avoiding uninit-cell reads if a
                        // preceding overwritten store is DSE'd). Only substitute uses when
                        // `!is_excluded(res)` so an `OpKind::Move(res)` never moves `target`.
                        func.blocks[bb].plain_ops[idx].kind = OpKind::Copy(target);
                        self.changed = true;
                        if !self.is_excluded(res) {
                            self.subst.insert(res, target);
                        }
                        forwarded = true;
                    }
                } else if !self.is_excluded(res) {
                    self.loads.insert(key, res);
                    if let Some(ak) = alias_key {
                        self.loads.insert(ak, res);
                    }
                }
            }
            if !forwarded && res_def.carrier == Carrier::Baseline && !self.is_written(res) {
                if let Some(place) = self.resolve_safe_deref_place(func, ptr) {
                    self.deref_alias.insert(res, place);
                }
            }
        }
        if !forwarded || kept_shadow_read {
            self.flush_pending_dead_stores_on_deref(func, ptr, pending_dead_stores);
        }
    }

    fn analyze_cell_load_op(
        &mut self,
        func: &mut Func,
        bb: RBlockId,
        idx: usize,
        cell: CellId,
        op_result: Option<ValueId>,
        pending_dead_stores: &mut PendingStores,
    ) {
        let mut forwarded = false;
        let mut kept_shadow_read = false;
        if let Some(res) = op_result {
            let res_def = func.values[res];
            if !self.is_mutated(res) && is_cse_result_ty(self.table, res_def) {
                let key = LoadKey::Place {
                    root: PlaceRoot::Cell(cell),
                    path: Vec::new(),
                    ty: res_def.ty,
                };
                if let Some(&existing) = self.loads.get(&key) {
                    let target = self.resolve_subst(existing);
                    if self.can_emit_gvn_shadow(func, res, target) {
                        let origin = func.blocks[bb].plain_ops[idx].origin;
                        if !self.is_excluded(res) {
                            self.subst.insert(res, target);
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: bb,
                                anchor_val: res,
                                actual: ActualSource::Existing(res),
                                expected: target,
                                ty: res_def.ty,
                                origin,
                            });
                        } else {
                            let orig_kind = std::mem::replace(
                                &mut func.blocks[bb].plain_ops[idx].kind,
                                OpKind::Copy(target),
                            );
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: bb,
                                anchor_val: res,
                                actual: ActualSource::EmitRead(Box::new(EmitReadSpec {
                                    helper: None,
                                    read_kind: orig_kind,
                                })),
                                expected: target,
                                ty: res_def.ty,
                                origin,
                            });
                        }
                        kept_shadow_read = true;
                        forwarded = true;
                    } else {
                        func.blocks[bb].plain_ops[idx].kind = OpKind::Copy(target);
                        self.changed = true;
                        if !self.is_excluded(res) {
                            self.subst.insert(res, target);
                        }
                        forwarded = true;
                    }
                } else if !self.is_excluded(res) {
                    self.loads.insert(key, res);
                }
            }
            if !forwarded && res_def.carrier == Carrier::Baseline && !self.is_written(res) {
                self.deref_alias
                    .insert(res, (PlaceRoot::Cell(cell), Vec::new()));
            }
        }
        if !forwarded || kept_shadow_read {
            pending_dead_stores.clear();
        }
    }

    fn update_pending_dead_stores_for_other_op(
        &self,
        func: &Func,
        op: &Op,
        pending_dead_stores: &mut PendingStores,
    ) {
        if pending_dead_stores.is_empty() {
            return;
        }
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. } => {}
            // Indirect/cloned `Copy`/`Repeat` reads through a JS object/array reference that may
            // alias a previously loaded `Cell` or `&mut` place; preserve pending stores only for
            // direct scalar copies.
            OpKind::Copy(src) | OpKind::Repeat { v: src, .. }
                if !self.table.is_indirect(func.values[*src].ty)
                    && !self.table.needs_clone(func.values[*src].ty) => {}
            OpKind::Binary { op: bin, .. }
                if (PureBinOp::from_binary(*bin).is_some() && *bin != BinaryOp::Offset)
                    || matches!(
                        bin,
                        BinaryOp::AddWithOverflow
                            | BinaryOp::SubWithOverflow
                            | BinaryOp::MulWithOverflow
                    ) => {}
            OpKind::Cast { kind, from, to, .. }
                if PureCastKind::from_cast_typed(self.table, *kind, *from, *to).is_some() => {}
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Intrinsic { name, .. }
                if self
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(is_pure_total_intrinsic) => {}
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } if self.interns.is_some_and(|i| {
                classify_pure_js_string_op(func, self.table, i, semantic, args, op.result).is_some()
            }) => {}
            OpKind::BorrowView { root, path, .. } => {
                // `Proj::Deref` after step 0 (or at step 0 of a `Cell`) loads an intermediate
                // pointer from memory; flush conservatively in that case.
                let loads_pointer = match root {
                    Root::Cell(_) => path.contains(&Proj::Deref),
                    Root::Value(_) => path
                        .get(1..)
                        .is_some_and(|tail| tail.contains(&Proj::Deref)),
                };
                if loads_pointer {
                    pending_dead_stores.clear();
                }
            }
            _ => pending_dead_stores.clear(),
        }
    }

    fn scalar_const_bits(&self, func: &Func, v: ValueId) -> Option<u128> {
        match self.def_kind(func, v) {
            Some(OpKind::Const(ConstTree::Scalar { bits, .. })) => Some(*bits),
            _ => None,
        }
    }

    fn record_known_value(&mut self, func: &Func, key: ValueId, bits: u128, bytes: IntBytes) {
        self.record_known_value_depth(func, key, bits, bytes, 0);
    }

    fn record_known_value_depth(
        &mut self,
        func: &Func,
        key: ValueId,
        bits: u128,
        bytes: IntBytes,
        depth: u8,
    ) {
        self.known_val.insert(key, (bits, bytes));
        if bytes != IntBytes::B1 || depth >= 2 {
            return;
        }
        match self.def_kind(func, key) {
            Some(OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ty,
            }) if is_bool_ty(self.table, *ty) => {
                let inner = self.key_val(func, *v);
                self.record_known_value_depth(
                    func,
                    inner,
                    u128::from(bits == 0),
                    IntBytes::B1,
                    depth + 1,
                );
            }
            Some(OpKind::Binary {
                op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                l,
                r,
                ty,
            }) if (*bin == BinaryOp::Eq && bits == 1) || (*bin == BinaryOp::Ne && bits == 0) => {
                let Some(elem_bytes) = scrut_byte_width(self.table, *ty) else {
                    return;
                };
                let l_val = *l;
                let r_val = *r;
                let (var, c_val, c_bits) = match (
                    self.scalar_const_bits(func, l_val),
                    self.scalar_const_bits(func, r_val),
                ) {
                    (None, Some(cb)) => (l_val, r_val, cb),
                    (Some(cb), None) => (r_val, l_val, cb),
                    _ => return,
                };
                let masked = mask(c_bits, elem_bytes.as_u8());
                let var_key = self.key_val(func, var);
                self.known_val.insert(var_key, (masked, elem_bytes));
                self.known_val.insert(c_val, (masked, elem_bytes));
                if var != c_val
                    && !self.is_excluded(var)
                    && !self.is_excluded(c_val)
                    && func.values[var].ty == func.values[c_val].ty
                    && func.values[var].carrier == func.values[c_val].carrier
                {
                    self.subst.insert(var, c_val);
                    if var_key != var
                        && var_key != c_val
                        && !self.is_excluded(var_key)
                        && func.values[var_key].ty == func.values[c_val].ty
                        && func.values[var_key].carrier == func.values[c_val].carrier
                    {
                        self.subst.insert(var_key, c_val);
                    }
                }
            }
            Some(OpKind::Call {
                callee,
                semantic,
                args,
                ..
            }) if bits == 1
                && args.len() == 1
                && self
                    .interns
                    .and_then(|i| host_marker_intrinsic(callee, semantic, i))
                    == Some(HostIntrinsic::IsObject) =>
            {
                let arg = args[0];
                let arg_key = self.key_val(func, arg);
                self.known_host_obj.insert(arg_key, true);
                if arg != arg_key {
                    self.known_host_obj.insert(arg, true);
                }
            }
            _ => {}
        }
    }

    fn record_or_subst_expr(&mut self, key: ExprKey, res: ValueId) -> bool {
        if let Some(&existing) = self.exprs.get(&key) {
            self.subst.insert(res, existing);
            true
        } else {
            self.exprs.insert(key, res);
            false
        }
    }

    fn record_or_subst_load(
        &mut self,
        func: &Func,
        bb: RBlockId,
        idx: usize,
        key: LoadKey,
        res: ValueId,
    ) {
        if let Some(&existing) = self.loads.get(&key) {
            let target = self.resolve_subst(existing);
            self.subst.insert(res, target);
            if self.can_emit_gvn_shadow(func, res, target) {
                self.changed = true;
                self.shadow_checks.push(GvnShadowSite {
                    pass: WitnessPass::Gvn,
                    block: bb,
                    anchor_val: res,
                    actual: ActualSource::Existing(res),
                    expected: target,
                    ty: func.values[res].ty,
                    origin: func.blocks[bb].plain_ops[idx].origin,
                });
            }
        } else {
            self.loads.insert(key, res);
        }
    }

    /// Unifies congruent lockstep loop-header induction-variable block parameters `(p1, p2)`
    /// that have identical integer type, identical entry arguments on every non-back-edge, and
    /// identical single-step `± k` (or unchanged) recurrences on every back-edge.
    fn unify_lockstep_iv_params(&mut self, func: &Func, cfg: &Cfg, bb: RBlockId) {
        if bb.0 == 0 || func.blocks[bb].params.len() < 2 {
            return;
        }
        let mut entry_edges: Vec<&[ValueId]> = Vec::new();
        let mut back_edges: Vec<&[ValueId]> = Vec::new();
        for pred in cfg.reachable_preds(bb) {
            let is_back = cfg.doms.dominates(bb, pred);
            for (target, args) in func.blocks[pred].term.edges() {
                if target != bb {
                    continue;
                }
                if is_back {
                    back_edges.push(args);
                } else {
                    entry_edges.push(args);
                }
            }
        }
        if entry_edges.is_empty() || back_edges.is_empty() {
            return;
        }

        #[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
        enum IvStep {
            Unchanged,
            Add(OperandKey),
            Sub(OperandKey),
        }

        let classify_step = |param: ValueId, ty: TypeId, arg: ValueId| -> Option<IvStep> {
            let karg = self.key_val(func, arg);
            if karg == param {
                return Some(IvStep::Unchanged);
            }
            let match_add = |l: ValueId, r: ValueId| -> Option<IvStep> {
                if self.key_val(func, l) == param {
                    Some(IvStep::Add(self.operand_key(func, r)))
                } else if self.key_val(func, r) == param {
                    Some(IvStep::Add(self.operand_key(func, l)))
                } else {
                    None
                }
            };
            let match_sub = |l: ValueId, r: ValueId| -> Option<IvStep> {
                if self.key_val(func, l) == param {
                    Some(IvStep::Sub(self.operand_key(func, r)))
                } else {
                    None
                }
            };
            match self.def_kind(func, karg)? {
                OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ty: op_ty,
                } if *op_ty == ty => match_add(*l, *r),
                OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ty: op_ty,
                } if *op_ty == ty => match_sub(*l, *r),
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => match self.def_kind(func, self.key_val(func, *base))? {
                    OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty: op_ty,
                    } if *op_ty == ty => match_add(*l, *r),
                    OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty: op_ty,
                    } if *op_ty == ty => match_sub(*l, *r),
                    _ => None,
                },
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && func.values[args[0]].ty == ty
                        && func.values[args[1]].ty == ty =>
                {
                    match self.interns.and_then(|i| i.str(*name)) {
                        Some("wrapping_add" | "unchecked_add") => match_add(args[0], args[1]),
                        Some("wrapping_sub" | "unchecked_sub") => match_sub(args[0], args[1]),
                        _ => None,
                    }
                }
                _ => None,
            }
        };

        type LockstepKey = (TypeId, Vec<OperandKey>, Vec<IvStep>);
        let mut seen: BTreeMap<LockstepKey, ValueId> = BTreeMap::new();
        let mut unified: Vec<(ValueId, ValueId)> = Vec::new();
        for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
            let def = func.values[param];
            if def.carrier != Carrier::Baseline
                || self.table.int_info(def.ty).is_none()
                || self.is_excluded(param)
                || self.shadow_vals.contains(&param)
            {
                continue;
            }
            let mut entry_keys = Vec::with_capacity(entry_edges.len());
            let mut ok = true;
            for args in &entry_edges {
                let Some(&a) = args.get(pos) else {
                    ok = false;
                    break;
                };
                entry_keys.push(self.operand_key(func, a));
            }
            if !ok {
                continue;
            }
            let mut back_steps = Vec::with_capacity(back_edges.len());
            for args in &back_edges {
                let Some(&a) = args.get(pos) else {
                    ok = false;
                    break;
                };
                let Some(step) = classify_step(param, def.ty, a) else {
                    ok = false;
                    break;
                };
                back_steps.push(step);
            }
            if !ok {
                continue;
            }
            let key = (def.ty, entry_keys, back_steps);
            if let Some(&canon_param) = seen.get(&key) {
                unified.push((param, canon_param));
            } else {
                seen.insert(key, param);
            }
        }
        for (param, canon_param) in unified {
            self.subst.insert(param, canon_param);
        }
    }

    fn process_block(&mut self, func: &mut Func, bb: RBlockId, witnesses: &mut Vec<Witness>) {
        let mut pending_dead_stores = PendingStores::new();
        let plain_len = func.blocks[bb].plain_ops.len();
        for idx in 0..plain_len {
            if !self.subst.is_empty() {
                let mut op_changed = false;
                func.blocks[bb].plain_ops[idx].kind.visit_values_mut(|v| {
                    let r = self.resolve_subst(*v);
                    if r != *v {
                        *v = r;
                        op_changed = true;
                    }
                });
                self.changed |= op_changed;
            }
            self.analyze_plain_op(func, bb, idx, &mut pending_dead_stores);
        }

        if !self.subst.is_empty() {
            if let Some(invoke_op) = func.blocks[bb].invoke_op_mut() {
                let mut op_changed = false;
                invoke_op.visit_values_mut(|v| {
                    let r = self.resolve_subst(*v);
                    if r != *v {
                        *v = r;
                        op_changed = true;
                    }
                });
                self.changed |= op_changed;
            }
        }
        if let Some(invoke_op) = func.blocks[bb].invoke_op() {
            if (!self.loads.is_empty() || !self.deref_alias.is_empty())
                && may_mutate_memory(invoke_op, func, self.table, self.interns, self.effects)
            {
                self.clear_loads();
            }
        }

        if !self.subst.is_empty() {
            let mut term_changed = false;
            func.blocks[bb].term.visit_values_mut(|v| {
                let r = self.resolve_subst(*v);
                if r != *v {
                    *v = r;
                    term_changed = true;
                }
            });
            self.changed |= term_changed;
        }

        if !self.known_val.is_empty() {
            if let Some((target, args, witness)) = self.try_fold_switch(func, bb) {
                witnesses.push(witness);
                func.blocks[bb].term = RTerm::Goto(BlockTarget::new(target, args));
                self.changed = true;
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass per-op GVN value numbering, forwarding, and NativeMap/memory invalidation"
    )]
    fn analyze_plain_op(
        &mut self,
        func: &mut Func,
        bb: RBlockId,
        idx: usize,
        pending_dead_stores: &mut PendingStores,
    ) {
        let op_result = func.blocks[bb].plain_ops[idx].result;

        // Leave shadow re-reads and comparisons emitted by earlier passes (LICM) untouched so
        // GVN never deduplicates or forwards them against the hoisted value they verify.
        if !self.shadow_vals.is_empty() && op_result.is_some_and(|r| self.shadow_vals.contains(&r))
        {
            match func.blocks[bb].plain_ops[idx].kind {
                OpKind::Deref(ptr) => {
                    self.flush_pending_dead_stores_on_deref(func, ptr, pending_dead_stores);
                }
                OpKind::CellLoad(_) => pending_dead_stores.clear(),
                _ => {
                    let op = &func.blocks[bb].plain_ops[idx];
                    self.update_pending_dead_stores_for_other_op(func, op, pending_dead_stores);
                }
            }
            return;
        }

        enum SpecialOp {
            Assert { cond: ValueId, expected: bool },
            StoreThrough { ptr: ValueId, v: ValueId },
            Deref(ValueId),
            CellLoad(CellId),
            Other,
        }
        let special = match &func.blocks[bb].plain_ops[idx].kind {
            OpKind::Assert { cond, expected, .. } => SpecialOp::Assert {
                cond: *cond,
                expected: *expected,
            },
            OpKind::StoreThrough { ptr, v } => SpecialOp::StoreThrough { ptr: *ptr, v: *v },
            OpKind::Deref(ptr) => SpecialOp::Deref(*ptr),
            OpKind::CellLoad(cell) => SpecialOp::CellLoad(*cell),
            _ => SpecialOp::Other,
        };

        // Dispatch memory-effecting and potentially panicking ops before inspecting pure/CSE ops.
        match special {
            // Record dominating facts from plain `Assert` guards without mutating the `Assert` so
            // `opt::range` still removes `BoundsCheck` asserts with valid witnesses.
            SpecialOp::Assert { cond, expected } => {
                pending_dead_stores.clear();
                if is_bool_ty(self.table, func.values[cond].ty) {
                    let k = self.key_val(func, cond);
                    self.record_known_value(func, k, u128::from(expected), IntBytes::B1);
                }
                return;
            }
            SpecialOp::StoreThrough { ptr, v } => {
                self.analyze_store_through(func, bb, idx, ptr, v, pending_dead_stores);
                return;
            }
            SpecialOp::Deref(ptr) => {
                self.analyze_deref_op(func, bb, idx, ptr, op_result, pending_dead_stores);
                return;
            }
            SpecialOp::CellLoad(cell) => {
                self.analyze_cell_load_op(func, bb, idx, cell, op_result, pending_dead_stores);
                return;
            }
            SpecialOp::Other => {}
        }

        if !self.known_host_obj.is_empty() {
            if let (Some(res), Some(interns)) = (op_result, self.interns) {
                if !self.is_excluded(res) && is_bool_ty(self.table, func.values[res].ty) {
                    if let OpKind::Call {
                        callee,
                        semantic,
                        args,
                        ..
                    } = &func.blocks[bb].plain_ops[idx].kind
                    {
                        if args.len() == 1 {
                            if let Some(intrinsic) =
                                host_marker_intrinsic(callee, semantic, interns)
                            {
                                let vk = self.key_val(func, args[0]);
                                if self.known_host_obj.get(vk) == Some(true)
                                    || self.known_host_obj.get(args[0]) == Some(true)
                                {
                                    let folded = match intrinsic {
                                        HostIntrinsic::IsObject => Some(true),
                                        HostIntrinsic::IsNull
                                        | HostIntrinsic::IsUndefined
                                        | HostIntrinsic::IsBoolean
                                        | HostIntrinsic::IsNumber
                                        | HostIntrinsic::IsInteger
                                        | HostIntrinsic::IsBigInt
                                        | HostIntrinsic::IsString
                                        | HostIntrinsic::IsFunction => Some(false),
                                        _ => None,
                                    };
                                    if let Some(val) = folded {
                                        let bits = u128::from(val);
                                        func.blocks[bb].plain_ops[idx].kind =
                                            OpKind::Const(ConstTree::Scalar { bits, bytes: 1 });
                                        self.known_val.insert(res, (bits, IntBytes::B1));
                                        self.changed = true;
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let op = &func.blocks[bb].plain_ops[idx];
        self.update_pending_dead_stores_for_other_op(func, op, pending_dead_stores);

        let has_cached_loads = !self.loads.is_empty() || !self.deref_alias.is_empty();
        if has_cached_loads && may_mutate_memory(op, func, self.table, self.interns, self.effects) {
            self.clear_loads();
            return;
        }

        let Some(res) = op_result else {
            return;
        };
        let res_def = func.values[res];
        // Propagate whole-aggregate snapshot aliases through `Copy`/`Move` so entry
        // `arr = Deref(state); arr[k]` shares the load cache key until `state` is mutated.
        if res_def.carrier == Carrier::Baseline && !self.is_written(res) {
            if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
                if !self.deref_alias.is_empty() && func.values[*src].ty == res_def.ty {
                    let src_k = self.resolve_subst(*src);
                    if let Some(place) = self
                        .deref_alias
                        .get(&src_k)
                        .or_else(|| self.deref_alias.get(src))
                        .cloned()
                    {
                        self.deref_alias.insert(res, place);
                    }
                }
            }
        }
        // Fast filter: skip `is_cse_result_ty` (`TypeTable::get` SipHash lookup) for op kinds
        // that GVN/CSE never records (`Const`, `Move`, `Aggregate`, `BorrowView`, ordinary calls).
        let is_cse_op = match &op.kind {
            OpKind::Copy(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::VtableEq { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_) => true,
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                ..
            } if args.len() == 1 && StdReadOp::from_standard(*std_op).is_some() => {
                // If `has_cached_loads` was false above, verify this standard read does not mutate.
                has_cached_loads
                    || !may_mutate_memory(op, func, self.table, self.interns, self.effects)
            }
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } => self.interns.is_some_and(|i| {
                classify_pure_js_string_op(func, self.table, i, semantic, args, Some(res)).is_some()
            }),
            OpKind::NativeMap(m) => matches!(
                m.action,
                mires_jir_ssa::repr::NativeMapAction::Len { .. }
                    | mires_jir_ssa::repr::NativeMapAction::IsEmpty { .. }
                    | mires_jir_ssa::repr::NativeMapAction::Has { .. }
                    | mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                    | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                    | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
            ),
            _ => false,
        };
        let allow_native_map_carrier = matches!(
            &op.kind,
            OpKind::NativeMap(m)
                if matches!(
                    m.action,
                    mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                        | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
                )
        ) && res_def.carrier == Carrier::NativeMap;
        if !is_cse_op
            || self.is_excluded(res)
            || (!allow_native_map_carrier && !is_cse_result_ty(self.table, res_def))
        {
            return;
        }

        match &op.kind {
            // Direct non-cloned `Copy(src)` is an exact SSA identity when neither side is moved or
            // mutated. Preserve `Copy(param)` sentinels inserted by `partial_escape` to prevent
            // `fuse.rs`/`emit.rs` from treating mutated unboxed parameter cells as read-only
            // `param_cells` (`key_val` still peels them for GVN/CSE matching).
            OpKind::Copy(src) => {
                if !self.is_excluded(*src)
                    && !func.params().contains(src)
                    && func.values[*src].ty == res_def.ty
                {
                    let target = self.resolve_subst(*src);
                    if target != res {
                        self.subst.insert(res, target);
                    }
                }
            }
            OpKind::Binary { .. } => self.gvn_binary(func, res, res_def.ty, &op.kind),
            OpKind::Unary { op: un, v, ty } => {
                self.gvn_unary(func, res, res_def, *un, *v, *ty);
            }
            OpKind::VtableEq { fat, vtable } => {
                let key = ExprKey::VtableEq {
                    fat: self.key_val(func, *fat),
                    vtable: *vtable,
                    res_ty: res_def.ty,
                };
                self.record_or_subst_expr(key, res);
            }
            OpKind::Cast { .. } => self.gvn_cast(func, res, res_def, &op.kind),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let mut path = Vec::with_capacity(if variant.is_some() { 2 } else { 1 });
                if let Some(v) = *variant {
                    path.push(ProjKey::Downcast { variant: v });
                }
                path.push(ProjKey::Field {
                    field: *field,
                    ty: res_def.ty,
                });
                let key = LoadKey::Place {
                    root: PlaceRoot::Value(self.key_val(func, *base)),
                    path,
                    ty: res_def.ty,
                };
                let alias_key = self.alias_place_load_key(func, &key);
                self.record_or_subst_load_with_alias(func, bb, idx, key, alias_key, res);
            }
            OpKind::Discriminant(base) => {
                let key = LoadKey::Discriminant {
                    base: self.key_val(func, *base),
                    ty: res_def.ty,
                };
                self.record_or_subst_load(func, bb, idx, key, res);
            }
            OpKind::NativeMap(m) => {
                use mires_jir_ssa::repr::NativeMapAction as A;
                let recv_of = |map: ValueId| match self.resolve_borrow_place(func, map) {
                    Some((root, path)) => RecvKey::Place { root, path },
                    None => RecvKey::Val(self.key_val(func, map)),
                };
                match &m.action {
                    A::Len { map } => {
                        let key = LoadKey::NativeMapLen {
                            recv: recv_of(*map),
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    A::IsEmpty { map } => {
                        let key = LoadKey::NativeMapIsEmpty {
                            recv: recv_of(*map),
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    A::Has { map, key: mk } => {
                        let key = LoadKey::NativeMapHas {
                            recv: recv_of(*map),
                            key_kind: mk.kind,
                            primary: self.operand_key(func, mk.primary),
                            secondary: mk.secondary.map(|s| self.operand_key(func, s)),
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    A::Probe { map, key: mk } => {
                        let key = LoadKey::NativeMapProbe {
                            recv: recv_of(*map),
                            key_kind: mk.kind,
                            primary: self.operand_key(func, mk.primary),
                            secondary: mk.secondary.map(|s| self.operand_key(func, s)),
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    A::SlotIsHit { slot } => {
                        let key = ExprKey::NativeMapSlotIsHit {
                            slot: self.key_val(func, *slot),
                            res_ty: res_def.ty,
                        };
                        self.record_or_subst_expr(key, res);
                    }
                    A::SlotReadVal { map, slot } => {
                        let key = LoadKey::NativeMapSlotReadVal {
                            recv: recv_of(*map),
                            slot: self.key_val(func, *slot),
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    A::Tier1Field { map, field } => {
                        let key = LoadKey::NativeMapTier1Field {
                            recv: recv_of(*map),
                            field: *field,
                            ty: res_def.ty,
                        };
                        self.record_or_subst_load(func, bb, idx, key, res);
                    }
                    _ => {}
                }
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                ..
            } if args.len() == 1 => {
                if let Some(read_op) = StdReadOp::from_standard(*std_op) {
                    let recv = match self.resolve_borrow_place(func, args[0]) {
                        Some((root, path)) => RecvKey::Place { root, path },
                        None => RecvKey::Val(self.key_val(func, args[0])),
                    };
                    let key = LoadKey::StdRead {
                        op: read_op,
                        recv,
                        ty: res_def.ty,
                    };
                    self.record_or_subst_load(func, bb, idx, key, res);
                }
            }
            OpKind::Call {
                semantic: semantic @ CallSemantic::Host(_),
                args,
                ..
            } => {
                if let Some(pure_op) = self.interns.and_then(|i| {
                    classify_pure_js_string_op(func, self.table, i, semantic, args, Some(res))
                }) {
                    let key = match pure_op {
                        PureJsStringOp::Len => ExprKey::JsStringLen {
                            s: self.operand_key(func, args[0]),
                            res_ty: res_def.ty,
                        },
                        PureJsStringOp::CharCodeAt => ExprKey::JsStringCharCodeAt {
                            s: self.operand_key(func, args[0]),
                            idx: self.operand_key(func, args[1]),
                            res_ty: res_def.ty,
                        },
                    };
                    if self.record_or_subst_expr(key, res) {
                        if let Some(existing) = self.subst.get(res) {
                            let target = self.resolve_subst(existing);
                            if self.can_emit_gvn_shadow(func, res, target) {
                                self.changed = true;
                                self.shadow_checks.push(GvnShadowSite {
                                    pass: WitnessPass::JsString,
                                    block: bb,
                                    anchor_val: res,
                                    actual: ActualSource::Existing(res),
                                    expected: target,
                                    ty: func.values[res].ty,
                                    origin: func.blocks[bb].plain_ops[idx].origin,
                                });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn gvn_binary(&mut self, func: &Func, res: ValueId, res_ty: TypeId, kind: &OpKind) {
        let &OpKind::Binary {
            op: bin,
            l,
            r,
            ty: op_ty,
        } = kind
        else {
            return;
        };
        let Some(pure_op) = PureBinOp::from_binary(bin) else {
            return;
        };
        let same_operand_ty = func.values[l].ty == func.values[r].ty;
        let (raw_lk, raw_rk) = (self.operand_key(func, l), self.operand_key(func, r));
        let canonical_pair = |op: PureBinOp| {
            if op.is_commutative() && same_operand_ty && raw_lk > raw_rk {
                (raw_rk, raw_lk)
            } else {
                (raw_lk, raw_rk)
            }
        };
        let (lk, rk) = canonical_pair(pure_op);
        let key = ExprKey::Binary {
            op: pure_op,
            l: lk,
            r: rk,
            op_ty,
            res_ty,
        };
        if self.record_or_subst_expr(key, res) {
            return;
        }
        // Complementary integer comparison propagation: if `!(a < b)` is already known in Table 3
        // via `a >= b` (or vice versa), propagate the negated boolean value.
        if !self.known_val.is_empty()
            && is_bool_ty(self.table, res_ty)
            && self.table.int_info(op_ty).is_some()
        {
            if let Some(neg_op) = pure_op.negated_int_cmp() {
                let (nlk, nrk) = canonical_pair(neg_op);
                let neg_key = ExprKey::Binary {
                    op: neg_op,
                    l: nlk,
                    r: nrk,
                    op_ty,
                    res_ty,
                };
                if let Some(&other) = self.exprs.get(&neg_key) {
                    let other_k = self.key_val(func, other);
                    if let Some((bits, IntBytes::B1)) = self.known_val.get(other_k) {
                        self.known_val
                            .insert(res, (u128::from(bits == 0), IntBytes::B1));
                    }
                }
            }
        }
    }

    fn gvn_unary(
        &mut self,
        func: &Func,
        res: ValueId,
        res_def: ValueDef,
        un: UnaryOp,
        v: ValueId,
        op_ty: TypeId,
    ) {
        if un == UnaryOp::PtrMetadata {
            let mut cur = self.key_val(func, v);
            for _ in 0..4 {
                if super::slice_forward::slice_pointee_elem(self.table, func.values[cur].ty)
                    .is_none()
                {
                    break;
                }
                match self.def_kind(func, cur) {
                    Some(
                        OpKind::BorrowView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
                        },
                    ) if path.as_slice() == [Proj::Deref] => {
                        cur = self.key_val(func, *inner);
                    }
                    _ => break,
                }
            }
            if let Some(def) = self.def_kind(func, cur) {
                if let Some((_, len)) = super::slice_forward::slice_view_parts(
                    self.table,
                    self.interns,
                    def,
                    func.values[cur].ty,
                ) {
                    let len_def = func.values[len];
                    if !self.is_excluded(len)
                        && len_def.ty == res_def.ty
                        && len_def.carrier == res_def.carrier
                    {
                        let target = self.resolve_subst(len);
                        if target != res {
                            self.subst.insert(res, target);
                            return;
                        }
                    }
                }
            }
        }
        let key = ExprKey::Unary {
            op: PureUnaryOp::from(un),
            v: self.operand_key(func, v),
            op_ty,
            res_ty: res_def.ty,
        };
        if self.record_or_subst_expr(key, res) {
            return;
        }
        if un == UnaryOp::Not && !self.known_val.is_empty() && is_bool_ty(self.table, op_ty) {
            let vk = self.key_val(func, v);
            if let Some((bits, IntBytes::B1)) = self.known_val.get(vk) {
                self.known_val
                    .insert(res, (u128::from(bits == 0), IntBytes::B1));
            }
        }
    }

    fn gvn_cast(&mut self, func: &Func, res: ValueId, res_def: ValueDef, op_kind: &OpKind) {
        let &OpKind::Cast { kind, v, from, to } = op_kind else {
            return;
        };
        let Some(pure_kind) = PureCastKind::from_cast_typed(self.table, kind, from, to) else {
            return;
        };
        if matches!(pure_kind, PureCastKind::IntToInt | PureCastKind::Subtype)
            && from == to
            && !self.is_excluded(v)
            && func.values[v].ty == res_def.ty
            && func.values[v].carrier == res_def.carrier
        {
            let target = self.resolve_subst(v);
            if target != res {
                self.subst.insert(res, target);
                return;
            }
        }
        let key = ExprKey::Cast {
            kind: pure_kind,
            v: self.operand_key(func, v),
            from,
            to,
        };
        self.record_or_subst_expr(key, res);
    }

    fn try_fold_switch(
        &self,
        func: &Func,
        bb: RBlockId,
    ) -> Option<(RBlockId, Vec<ValueId>, Witness)> {
        if self.shadow_blocks.contains(&bb) {
            return None;
        }
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[bb].term
        else {
            return None;
        };
        let expected_bytes = scrut_byte_width(self.table, *scrut_ty)?;
        let scrut_key = self.key_val(func, *scrut);
        let (bits, bytes) = self.known_val.get(scrut_key)?;
        if bytes != expected_bytes {
            return None;
        }
        let value = mask(bits, bytes.as_u8());
        let (target, args) = cases
            .iter()
            .find(|case| mask(case.value, bytes.as_u8()) == value)
            .map(|case| (case.target.block, case.target.args.clone()))
            .unwrap_or_else(|| (default.block, default.args.clone()));
        let witness = Witness::BranchFold {
            scrut: bits,
            bytes,
            cases: cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: default.block,
            taken: target,
        };
        Some((target, args, witness))
    }

    fn switch_edge_fact(
        &self,
        func: &Func,
        bb: RBlockId,
        child: RBlockId,
    ) -> Option<(ValueId, u128, IntBytes)> {
        if self.shadow_blocks.contains(&bb) {
            return None;
        }
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[bb].term
        else {
            return None;
        };
        let bytes = scrut_byte_width(self.table, *scrut_ty)?;
        let scrut_key = self.key_val(func, *scrut);
        let default_matches = default.block == child;

        let mut matched_case: Option<u128> = None;
        let mut multiple_cases = false;
        for case in cases {
            if case.target.block != child {
                continue;
            }
            let masked = mask(case.value, bytes.as_u8());
            match matched_case {
                None => matched_case = Some(masked),
                Some(prev) if prev == masked => {}
                Some(_) => {
                    multiple_cases = true;
                    break;
                }
            }
        }

        if !default_matches {
            return (!multiple_cases)
                .then_some(matched_case)
                .flatten()
                .map(|val| (scrut_key, val, bytes));
        }
        if matched_case.is_some() {
            return None;
        }
        // Unique `default` entry for a `bool` switch determines the exact opposite truth value
        // when the explicit cases cover exactly one of `{0, 1}`.
        if is_bool_ty(self.table, *scrut_ty) {
            let handles_false = cases.iter().any(|case| mask(case.value, 1) == 0);
            let handles_true = cases.iter().any(|case| mask(case.value, 1) == 1);
            if handles_false && !handles_true {
                return Some((scrut_key, 1, IntBytes::B1));
            }
            if handles_true && !handles_false {
                return Some((scrut_key, 0, IntBytes::B1));
            }
        }
        None
    }
}

pub(super) type DefsTable = IndexVec<ValueId, Option<(RBlockId, u32)>>;

/// Pre-scans `func` in a single pass to index op definitions and pack moved/mutated/written
/// flags per value (avoiding `DefUse::of`'s full use-count walk and 3 separate bool tables).
pub(super) fn scan_defs_and_flags(func: &Func) -> (DefsTable, IndexVec<ValueId, u8>) {
    let n = func.values.len();
    let mut defs: IndexVec<ValueId, Option<(RBlockId, u32)>> = IndexVec::from_elem(None, n);
    let mut flags: IndexVec<ValueId, u8> = IndexVec::from_elem(0, n);
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res) {
                    *slot = Some((block_id, oi as u32));
                }
            }
            if let Some(m) = op.kind.moved() {
                flags[m] |= FLAG_EXCLUDED;
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    flags[*base] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable,
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED;
                    if *mutable {
                        flags[*v] |= FLAG_WRITTEN;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if !matches!(path.first(), Some(Proj::Deref)) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    flags[*v] |= FLAG_EXCLUDED | FLAG_MUTATED | FLAG_WRITTEN;
                }
                _ => {}
            }
        }
    }
    (defs, flags)
}

fn place_root_ty(func: &Func, root: PlaceRoot) -> TypeId {
    match root {
        PlaceRoot::Value(v) => func.values[v].ty,
        PlaceRoot::Cell(c) => func.cells[c].ty,
    }
}

/// Steps `(cur_ty, pending_variant)` across one projection step, rejecting raw-pointer derefs,
/// unions (including transparent wrappers over unions), subslices, and ill-typed steps.
fn step_safe_place_ty(
    table: &TypeTable,
    cur_ty: TypeId,
    pending_variant: Option<u32>,
    step: ProjKey,
) -> Option<(TypeId, Option<u32>)> {
    if table.crosses_transparent_union(cur_ty) {
        return None;
    }
    match step {
        ProjKey::Deref => {
            if pending_variant.is_some() {
                return None;
            }
            match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => Some((*pointee, None)),
                _ => None,
            }
        }
        ProjKey::Downcast { variant } => {
            if pending_variant.is_some() {
                return None;
            }
            match table.get(cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }) => Some((cur_ty, Some(variant))),
                _ => None,
            }
        }
        ProjKey::Field { field, ty } => {
            let valid_container = match table.get(cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Tuple(_))
                | Some(TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }) => pending_variant.is_none(),
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }) => pending_variant.is_some(),
                _ => false,
            };
            if !valid_container {
                return None;
            }
            let desc = table.field(cur_ty, pending_variant, field)?;
            if desc.ty != ty {
                return None;
            }
            Some((ty, None))
        }
        ProjKey::Index(_) | ProjKey::ConstIndex { .. } => {
            if pending_variant.is_some() {
                return None;
            }
            match peeled_desc(table, cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                    Some((*element, None))
                }
                _ => None,
            }
        }
        ProjKey::Subslice { .. } => None,
    }
}

/// Normalizes `ProjKey::ConstIndex { offset, from_end: true }` steps on fixed-size arrays
/// `[T; N]` into `from_end: false` (`N - offset`) so front- and back-indexed array places share
/// one canonical key and alias accurately.
pub(super) fn normalize_place_path(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &mut [ProjKey],
) {
    let mut cur_ty = place_root_ty(func, root);
    let mut pending_variant: Option<u32> = None;
    for step in path.iter_mut() {
        if let ProjKey::ConstIndex {
            offset,
            from_end: true,
        } = *step
        {
            if pending_variant.is_none() && !table.crosses_transparent_union(cur_ty) {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, cur_ty).map(|d| &d.kind)
                {
                    if offset >= 1 && offset <= *length {
                        *step = ProjKey::ConstIndex {
                            offset: *length - offset,
                            from_end: false,
                        };
                    }
                }
            }
        }
        let Some((next_ty, next_var)) = step_safe_place_ty(table, cur_ty, pending_variant, *step)
        else {
            break;
        };
        cur_ty = next_ty;
        pending_variant = next_var;
    }
}

/// Resolves the target [`TypeId`] of `(root, path)` iff every step traverses only safe references
/// and non-union aggregates with no dangling downcast.
fn safe_place_target_ty(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> Option<TypeId> {
    let mut cur_ty = place_root_ty(func, root);
    let mut pending_variant: Option<u32> = None;
    for &step in path {
        let (next_ty, next_var) = step_safe_place_ty(table, cur_ty, pending_variant, step)?;
        cur_ty = next_ty;
        pending_variant = next_var;
    }
    if pending_variant.is_some() || table.crosses_transparent_union(cur_ty) {
        return None;
    }
    Some(cur_ty)
}

/// Returns `true` iff every step of `(root, path)` traverses only safe references and non-union
/// aggregates.
pub(super) fn is_safe_ref_place(
    func: &Func,
    table: &TypeTable,
    root: PlaceRoot,
    path: &[ProjKey],
) -> bool {
    safe_place_target_ty(func, table, root, path).is_some()
}

fn is_dse_const_path(path: &[ProjKey]) -> bool {
    path.iter().all(|step| {
        matches!(
            step,
            ProjKey::Deref
                | ProjKey::Field { .. }
                | ProjKey::ConstIndex { .. }
                | ProjKey::Downcast { .. }
        )
    })
}

#[inline]
fn is_non_opaque_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        !matches!(
            d.kind,
            TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        )
    })
}

/// Returns `true` ONLY when `place_a` and `place_b` are mathematically guaranteed to refer to
/// disjoint memory locations:
/// 1. Identical `PlaceRoot`.
/// 2. Identical safe non-union, non-raw-pointer prefix `0..k`.
/// 3. Distinct non-union struct/tuple/same-downcast-enum `Field` OR distinct `ConstIndex`
///    (same `from_end` polarity, different `offset`) on an `Array`/`Slice` at step `k`.
/// 4. No `ProjKey::Deref` in either remaining suffix `k + 1..` (preventing aliasing through
///    disjoint pointer fields that point to the same target memory).
pub(super) fn places_provably_disjoint(
    func: &Func,
    table: &TypeTable,
    root_a: PlaceRoot,
    path_a: &[ProjKey],
    root_b: PlaceRoot,
    path_b: &[ProjKey],
) -> bool {
    if root_a != root_b {
        return matches!((root_a, root_b), (PlaceRoot::Cell(_), PlaceRoot::Cell(_)))
            && !path_a.contains(&ProjKey::Deref)
            && !path_b.contains(&ProjKey::Deref);
    }
    let mut cur_ty = place_root_ty(func, root_a);
    let mut pending_variant: Option<u32> = None;
    let common_len = path_a.len().min(path_b.len());
    for k in 0..common_len {
        let step_a = path_a[k];
        let step_b = path_b[k];
        if step_a == step_b {
            let Some((next_ty, next_var)) =
                step_safe_place_ty(table, cur_ty, pending_variant, step_a)
            else {
                return false;
            };
            cur_ty = next_ty;
            pending_variant = next_var;
            continue;
        }
        // Divergence at step `k`: reject any trailing pointer dereference in either suffix.
        if path_a[k + 1..].contains(&ProjKey::Deref) || path_b[k + 1..].contains(&ProjKey::Deref) {
            return false;
        }
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        return match (step_a, step_b) {
            (ProjKey::Field { field: fa, .. }, ProjKey::Field { field: fb, .. }) if fa != fb => {
                match table.get(cur_ty).map(|d| &d.kind) {
                    Some(TypeKind::Tuple(_))
                    | Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    }) => pending_variant.is_none(),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    }) => pending_variant.is_some(),
                    _ => false,
                }
            }
            (
                ProjKey::ConstIndex {
                    offset: oa,
                    from_end: fa,
                },
                ProjKey::ConstIndex {
                    offset: ob,
                    from_end: fb,
                },
            ) if fa == fb && oa != ob => {
                pending_variant.is_none()
                    && matches!(
                        peeled_desc(table, cur_ty).map(|d| &d.kind),
                        Some(TypeKind::Array { .. } | TypeKind::Slice(_))
                    )
            }
            _ => false,
        };
    }
    false
}

/// Whether a value of `def` is a direct, non-cloned, non-ZST `Baseline` value safe to share across
/// dominated uses without introducing JS object-identity aliasing.
#[inline]
pub(super) fn is_cse_result_ty(table: &TypeTable, def: ValueDef) -> bool {
    def.carrier == Carrier::Baseline
        && table
            .get(def.ty)
            .is_none_or(|d| !d.js.is_indirect && !d.js.needs_clone && !d.layout.is_zst())
}

#[inline]
fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

#[inline]
fn scrut_byte_width(table: &TypeTable, ty: TypeId) -> Option<IntBytes> {
    match peeled_desc(table, ty).map(|d| &d.kind)? {
        TypeKind::Bool => Some(IntBytes::B1),
        TypeKind::Char => Some(IntBytes::B4),
        TypeKind::Integer { width, .. } => IntBytes::from_bits(width.bits()),
        _ => None,
    }
}

#[inline]
fn canonical_scalar_bits(table: &TypeTable, ty: TypeId, bits: u128, bytes: u8) -> u128 {
    let masked = mask(bits, bytes);
    let Some(desc) = peeled_desc(table, ty) else {
        return masked;
    };
    if let Some(int) = desc.js.int {
        mask_bits(masked, int.bits())
    } else if matches!(desc.kind, TypeKind::Bool) {
        u128::from(masked != 0)
    } else {
        masked
    }
}

/// Exhaustive soundness check: returns `true` if `op` may mutate memory or observe a barrier that
/// invalidates cached loads in Table 2.
pub(super) fn may_mutate_memory(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
) -> bool {
    let is_read_only_callee = |link_name| {
        interns
            .zip(effects)
            .and_then(|(i, e)| e.callee(i, link_name))
            .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
    };
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellLoad(_)
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::VtableEq { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_) => false,

        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellStore { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Host { .. }
        | OpKind::SpillWrite { .. } => true,
        OpKind::NativeMap(m) => m.action.is_mutating(),

        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => false,
            DropGlue::Direct(target) => !is_read_only_callee(target.link_name),
            DropGlue::Dynamic => true,
        },

        OpKind::Intrinsic { name, .. } => !interns
            .and_then(|i| i.str(*name))
            .is_some_and(is_readonly_intrinsic),

        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => match semantic {
            CallSemantic::Host(_) => !interns.is_some_and(|i| {
                classify_pure_js_string_op(func, table, i, semantic, args, op.result).is_some()
            }),
            CallSemantic::GlobalAllocator => true,
            CallSemantic::Standard(std_op) => {
                if matches!(
                    std_op,
                    StandardOperation::StrLen | StandardOperation::StrIsAscii
                ) || std_op.is_type_id_cmp()
                {
                    return false;
                }
                !semantic_ops::call_effect_mask(*std_op, Some(table), func, op.result, args)
                    .is_some_and(|mask| !mask.writes_heap())
            }
            CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
                RCallee::Nop => false,
                RCallee::Direct { link_name, .. } => !is_read_only_callee(*link_name),
                RCallee::Indirect { .. }
                | RCallee::Virtual { .. }
                | RCallee::Foreign { .. }
                | RCallee::Runtime { .. } => true,
            },
        },
    }
}

/// Strictly non-mutating, non-volatile, non-atomic compiler intrinsics.
fn is_readonly_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_shl"
            | "unchecked_shr"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "exact_div"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "ptr_mask"
            | "aggregate_raw_ptr"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "likely"
            | "unlikely"
            | "assume"
            | "transmute"
            | "transmute_unchecked"
            | "slice_get_unchecked"
            | "read_via_copy"
            | "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "copysignf32"
            | "copysignf64"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
    )
}

/// Strictly total, pure, non-trapping, non-memory-accessing compiler intrinsics safe to preserve
/// intra-block pending dead stores across.
fn is_pure_total_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ctlz"
            | "cttz"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "integer_min"
            | "integer_max"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "likely"
            | "unlikely"
            | "fabsf32"
            | "fabsf64"
            | "sqrtf32"
            | "sqrtf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "copysignf32"
            | "copysignf64"
            | "minimumf32"
            | "maximumf32"
            | "minimumf64"
            | "maximumf64"
            | "fmaf32"
            | "fmaf64"
            | "fmuladdf32"
            | "fmuladdf64"
    )
}

fn host_marker_intrinsic(
    callee: &RCallee,
    semantic: &CallSemantic,
    interns: &Interns,
) -> Option<HostIntrinsic> {
    match semantic.host_payload() {
        Some(HostPayload::Marker { section, .. }) => {
            interns.str(*section).and_then(HostIntrinsic::from_section)
        }
        None => match callee {
            RCallee::Direct { link_name, .. } => interns
                .str(*link_name)
                .and_then(HostIntrinsic::from_section),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{callgraph, effects};
    use crate::item::JsName;
    use crate::jir::interns::StrId;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{BlockTarget, FuncBuilder, RAssertMessage, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
    };
    use crate::opt::{dce, range, witness};

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const SLICE_U32: TypeId = TypeId(3);
    const REF_SLICE_U32: TypeId = TypeId(4);
    const REF_REF_SLICE_U32: TypeId = TypeId(5);
    const HOLDER: TypeId = TypeId(6);
    const REF_HOLDER: TypeId = TypeId(7);
    const REF_U32: TypeId = TypeId(8);
    const MUT_REF_U32: TypeId = TypeId(9);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn make_table() -> TypeTable {
        let mut table = TypeTable::new();
        let mut u32_js = base_js(U32);
        u32_js.int = Some(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        table.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U32),
        });
        for (id, pointee, form, mutable) in [
            (REF_SLICE_U32, SLICE_U32, PointerForm::FatSlice, false),
            (REF_REF_SLICE_U32, REF_SLICE_U32, PointerForm::Slot, false),
            (REF_HOLDER, HOLDER, PointerForm::Thin, false),
            (REF_U32, U32, PointerForm::Slot, false),
            (MUT_REF_U32, U32, PointerForm::Slot, true),
        ] {
            let mut js = base_js(id);
            js.pointer_form = Some(form);
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 8 } else { 4 },
                    std::num::NonZeroU64::new(4).unwrap(),
                ),
                js,
            });
        }
        let holder_fields = vec![FieldDescriptor {
            key: FieldKey::Name(StrId(0)),
            ty: REF_SLICE_U32,
            offset: 0,
        }];
        let mut holder_js = base_js(HOLDER);
        holder_js.is_indirect = true;
        holder_js.needs_clone = true;
        holder_js.fields = holder_fields.clone();
        table.insert(TypeDescriptor {
            id: HOLDER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(1),
                    fields: holder_fields,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: holder_js,
        });
        table
    }

    fn builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: args.clone(),
                result,
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
            },
        )
    }

    fn build_reloaded_slice_bounds_func() -> Func {
        let mut b = builder(vec![REF_HOLDER, U32, BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();

        let holder = b.param(REF_HOLDER, O);
        let idx = b.param(U32, O);
        let cond = b.param(BOOL, O);

        let load_and_assert = |b: &mut FuncBuilder, bb: RBlockId| {
            let bv = b.op(
                bb,
                OpKind::BorrowView {
                    root: Root::Value(holder),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: REF_SLICE_U32,
                        },
                    ],
                    mutable: false,
                },
                REF_REF_SLICE_U32,
                O,
            );
            let slice = b.op(bb, OpKind::Deref(bv), REF_SLICE_U32, O);
            let len = b.op(
                bb,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: REF_SLICE_U32,
                },
                U32,
                O,
            );
            let cmp = b.op(
                bb,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: idx,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                bb,
                OpKind::Assert {
                    cond: cmp,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: len,
                        index: idx,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            slice
        };

        let _ak = load_and_assert(&mut b, entry);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, else_bb)],
                default: BlockTarget::bare(then_bb),
            },
        );

        let al = load_and_assert(&mut b, then_bb);
        let elem_ptr = b.op(
            then_bb,
            OpKind::BorrowView {
                root: Root::Value(al),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let elem = b.op(then_bb, OpKind::Deref(elem_ptr), U32, O);
        b.terminate(then_bb, RTerm::Return(Some(elem)));

        let zero = b.op(
            else_bb,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(else_bb, RTerm::Return(Some(zero)));
        b.finish()
    }

    #[test]
    fn pure_expr_gvn_across_dom_tree_with_commutativity() {
        let table = make_table();
        let mut b = builder(vec![U32, U32, BOOL], U32);
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();

        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let cond = b.param(BOOL, O);

        let sum1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, else_bb)],
                default: BlockTarget::bare(then_bb),
            },
        );

        let sum2 = b.op(
            then_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: y,
                r: x,
                ty: U32,
            },
            U32,
            O,
        );
        let res = b.op(
            then_bb,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: sum2,
                r: sum1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(then_bb, RTerm::Return(Some(res)));

        let diff = b.op(
            else_bb,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(else_bb, RTerm::Return(Some(diff)));

        let mut func = b.finish();
        assert!(run(&mut func, &table, None));
        func.verify(&table).expect("post-GVN func verifies");
        assert!(
            matches!(
                func.blocks[then_bb].plain_ops[1].kind,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l,
                    r,
                    ..
                } if l == sum1 && r == sum1
            ),
            "expected commuted y + x to be replaced by sum1"
        );
    }

    #[test]
    fn duplicate_load_across_assert_and_branch_enables_range_bounds_elision() {
        let table = make_table();
        let mut func = build_reloaded_slice_bounds_func();
        func.verify(&table).expect("initial func verifies");

        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &table,
            None,
            None,
            &mut witnesses
        ));
        func.verify(&table).expect("post-GVN func verifies");
        assert!(dce::run_with(
            &mut func,
            &table,
            &dce::Options::default(),
            &mut witnesses
        ));
        func.verify(&table).expect("post-DCE func verifies");

        let range_stats = range::run(&mut func, &table, &mut witnesses);
        assert_eq!(range_stats.asserts_removed, 1);
        func.verify(&table).expect("post-range func verifies");
        witness::check_all(&witnesses, &func, &table).expect("all witnesses check");
    }

    #[test]
    fn pipeline_optimize_unifies_reloaded_slice_and_elides_bounds_check_with_witness() {
        let mut interns = Interns::new();
        for desc in make_table().iter() {
            interns.intern_type(desc.clone());
        }
        let table = &interns.types;
        let mut func = build_reloaded_slice_bounds_func();
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };
        let mut stats = crate::opt::OptStats::default();
        crate::opt::optimize(&mut func, table, &interns, &opts, &mut stats)
            .expect("full pipeline with witness check succeeds");
        assert_eq!(stats.asserts_removed, 1);
        assert_eq!(stats.witnesses_failed, 0);
        func.verify(table).expect("final optimized func verifies");
    }

    #[test]
    fn store_mutating_call_loop_header_and_sibling_do_not_reuse_loads() {
        let table = make_table();

        // 1. `StoreThrough` invalidates cached loads.
        {
            let mut b = builder(vec![MUT_REF_U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(MUT_REF_U32, O);
            let v = b.param(U32, O);
            let a = b.op(e, OpKind::Deref(p), U32, O);
            b.effect(e, OpKind::StoreThrough { ptr: p, v }, O);
            let c = b.op(e, OpKind::Deref(p), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(!run(&mut func, &table, None));
            func.verify(&table).expect("verifies");
        }

        // 2. Opaque / mutating `Call` invalidates cached loads.
        {
            let mut b = builder(vec![REF_U32], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(REF_U32, O);
            let a = b.op(e, OpKind::Deref(p), U32, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 9,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(10),
                    },
                    args: vec![p],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let c = b.op(e, OpKind::Deref(p), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(!run(&mut func, &table, None));
            func.verify(&table).expect("verifies");
        }

        // 3. Multi-predecessor loop header invalidates cached loads from preheader.
        {
            let mut b = builder(vec![MUT_REF_U32, BOOL], U32);
            let e = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let p = b.param(MUT_REF_U32, O);
            let cond = b.param(BOOL, O);

            let pre_load = b.op(e, OpKind::Deref(p), U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::bare(header)));

            let hdr_load = b.op(header, OpKind::Deref(p), U32, O);
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );

            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: hdr_load,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(body, OpKind::StoreThrough { ptr: p, v: next }, O);
            b.terminate(body, RTerm::Goto(BlockTarget::bare(header)));

            let out = b.op(
                exit,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: pre_load,
                    r: hdr_load,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(out)));

            let mut func = b.finish();
            assert!(!run(&mut func, &table, None));
            func.verify(&table).expect("verifies");
        }

        // 4. Non-dominating sibling branch facts and loads never leak across siblings.
        {
            let mut b = builder(vec![REF_U32, BOOL], U32);
            let e = FuncBuilder::ENTRY;
            let left = b.block();
            let right = b.block();
            let p = b.param(REF_U32, O);
            let cond = b.param(BOOL, O);

            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, right)],
                    default: BlockTarget::bare(left),
                },
            );
            let l_val = b.op(left, OpKind::Deref(p), U32, O);
            b.terminate(left, RTerm::Return(Some(l_val)));

            let r_val = b.op(right, OpKind::Deref(p), U32, O);
            b.terminate(right, RTerm::Return(Some(r_val)));

            let mut func = b.finish();
            assert!(!run(&mut func, &table, None));
            func.verify(&table).expect("verifies");
        }
    }

    #[test]
    fn dominated_switch_and_negated_cmp_fold_with_valid_witnesses() {
        let table = make_table();

        for (inner_op, expect_default) in [(BinaryOp::Gt, true), (BinaryOp::Le, false)] {
            let mut b = builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let outer_then = b.block();
            let inner_then = b.block();
            let inner_else = b.block();
            let outer_else = b.block();

            let e = b.param(U32, O);
            let z1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let gt1 = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: e,
                    r: z1,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: gt1,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, outer_else)],
                    default: BlockTarget::bare(outer_then),
                },
            );

            let z2 = b.op(
                outer_then,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let inner_cmp = b.op(
                outer_then,
                OpKind::Binary {
                    op: inner_op,
                    l: e,
                    r: z2,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                outer_then,
                RTerm::Switch {
                    scrut: inner_cmp,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, inner_else)],
                    default: BlockTarget::bare(inner_then),
                },
            );

            for (blk, val) in [(inner_then, 1), (inner_else, 2), (outer_else, 3)] {
                let k = b.op(
                    blk,
                    OpKind::Const(ConstTree::Scalar {
                        bits: val,
                        bytes: 4,
                    }),
                    U32,
                    O,
                );
                b.terminate(blk, RTerm::Return(Some(k)));
            }

            let mut func = b.finish();
            let mut witnesses = Vec::new();
            assert!(run_with_interns_and_effects(
                &mut func,
                &table,
                None,
                None,
                &mut witnesses
            ));
            let expected_target = if expect_default {
                inner_then
            } else {
                inner_else
            };
            assert_eq!(
                func.blocks[outer_then].term,
                RTerm::Goto(BlockTarget::bare(expected_target))
            );
            assert_eq!(witnesses.len(), 1);
            func.verify(&table).expect("folded func verifies");
            witness::check_all(&witnesses, &func, &table).expect("BranchFold witness checks");
        }
    }

    #[test]
    fn moved_value_is_never_reused_after_move() {
        let table = make_table();
        let mut b = builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let moved_s1 = b.op(entry, OpKind::Move(s1), U32, O);
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let out = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: moved_s1,
                r: s2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&table).expect("initial verifies");
        assert!(!run(&mut func, &table, None));
        func.verify(&table)
            .expect("post-GVN still verifies without UseAfterMove");
    }

    #[test]
    fn readonly_effects_callee_preserves_loads_while_mutating_callee_invalidates() {
        let mut interns = Interns::new();
        for desc in make_table().iter() {
            interns.intern_type(desc.clone());
        }
        let ro_name = interns.intern_str("readonly_helper");
        let rw_name = interns.intern_str("mutating_helper");

        let mk_item = |hash| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let (ro_item, rw_item) = (mk_item(20), mk_item(21));

        let ro_fn = {
            let mut b = FuncBuilder::new(
                ro_item,
                Signature {
                    arguments: vec![REF_U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(REF_U32, O);
            let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), U32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
            b.finish()
        };

        let rw_fn = {
            let mut b = FuncBuilder::new(
                rw_item,
                Signature {
                    arguments: vec![MUT_REF_U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(MUT_REF_U32, O);
            let seven = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
                U32,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr: p, v: seven },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(seven)));
            b.finish()
        };

        let build_caller = |callee_item: ItemId, link_name: StrId, ptr_ty: TypeId| {
            let mut b = builder(vec![ptr_ty], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(ptr_ty, O);
            let a = b.op(e, OpKind::Deref(p), U32, O);
            let _call_res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            let c = b.op(e, OpKind::Deref(p), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            (b.finish(), a)
        };

        let (mut caller_ro, a_ro) = build_caller(ro_item, ro_name, REF_U32);
        let (mut caller_rw, _a_rw) = build_caller(rw_item, rw_name, MUT_REF_U32);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("readonly_helper".to_owned()), Ok(ro_fn));
        funcs.insert(JsName::new("mutating_helper".to_owned()), Ok(rw_fn));
        funcs.insert(JsName::new("caller_ro".to_owned()), Ok(caller_ro.clone()));
        funcs.insert(JsName::new("caller_rw".to_owned()), Ok(caller_rw.clone()));
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|k| (k.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let summaries = effects::compute(&funcs, &interns_map, &graph);

        let mut w = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut caller_ro,
            &interns.types,
            Some(&interns),
            Some(&summaries),
            &mut w
        ));
        assert!(matches!(
            caller_ro.blocks[FuncBuilder::ENTRY].plain_ops[3].kind,
            OpKind::Binary {
                op: BinaryOp::Add,
                l,
                r,
                ..
            } if l == a_ro && r == a_ro
        ));
        caller_ro
            .verify(&interns.types)
            .expect("caller_ro verifies");

        assert!(!run_with_interns_and_effects(
            &mut caller_rw,
            &interns.types,
            Some(&interns),
            Some(&summaries),
            &mut w
        ));
        caller_rw
            .verify(&interns.types)
            .expect("caller_rw verifies");
    }

    #[test]
    fn div_rem_and_float_negated_cmp_are_never_unsoundly_merged() {
        const F64: TypeId = TypeId(20);
        let mut table = make_table();
        table.insert(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(F64),
        });

        // Div and Rem must not be GVN'd.
        {
            let mut b = builder(vec![U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let y = b.param(U32, O);
            let d1 = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: x,
                    r: y,
                    ty: U32,
                },
                U32,
                O,
            );
            let d2 = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: x,
                    r: y,
                    ty: U32,
                },
                U32,
                O,
            );
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: d1,
                    r: d2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(!run(&mut func, &table, None));
            func.verify(&table).expect("verifies");
        }

        // Float `!(a < b)` must NOT imply `a >= b` (NaN violates trichotomy).
        {
            let mut b = builder(vec![F64, F64], U32);
            let entry = FuncBuilder::ENTRY;
            let not_lt_bb = b.block();
            let lt_bb = b.block();
            let ge_bb = b.block();
            let nan_bb = b.block();
            let a = b.param(F64, O);
            let c = b.param(F64, O);
            let lt = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: a,
                    r: c,
                    ty: F64,
                },
                BOOL,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: lt,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, not_lt_bb)],
                    default: BlockTarget::bare(lt_bb),
                },
            );
            let ge = b.op(
                not_lt_bb,
                OpKind::Binary {
                    op: BinaryOp::Ge,
                    l: a,
                    r: c,
                    ty: F64,
                },
                BOOL,
                O,
            );
            b.terminate(
                not_lt_bb,
                RTerm::Switch {
                    scrut: ge,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, nan_bb)],
                    default: BlockTarget::bare(ge_bb),
                },
            );
            for (blk, val) in [(lt_bb, 1), (ge_bb, 2), (nan_bb, 3)] {
                let k = b.op(
                    blk,
                    OpKind::Const(ConstTree::Scalar {
                        bits: val,
                        bytes: 4,
                    }),
                    U32,
                    O,
                );
                b.terminate(blk, RTerm::Return(Some(k)));
            }
            let mut func = b.finish();
            let mut w = Vec::new();
            assert!(!run_with_interns_and_effects(
                &mut func, &table, None, None, &mut w
            ));
            assert!(matches!(func.blocks[not_lt_bb].term, RTerm::Switch { .. }));
            func.verify(&table).expect("verifies");
        }
    }

    fn make_disjoint_table() -> (
        Interns,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
    ) {
        const ARR4_U32: TypeId = TypeId(30);
        const MUT_REF_ARR4: TypeId = TypeId(31);
        const RAW_MUT_ARR4: TypeId = TypeId(32);
        const PAIR_TY: TypeId = TypeId(33);
        const MUT_REF_PAIR: TypeId = TypeId(34);
        const UNION_TY: TypeId = TypeId(35);
        const MUT_REF_UNION: TypeId = TypeId(36);
        const TWO_PTRS_TY: TypeId = TypeId(37);
        const MUT_REF_TWO_PTRS: TypeId = TypeId(38);

        let mut interns = Interns::new();
        for desc in make_table().iter() {
            interns.intern_type(desc.clone());
        }
        let mut arr_js = base_js(ARR4_U32);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: ARR4_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: arr_js,
        });
        let mut ref_arr_js = base_js(MUT_REF_ARR4);
        ref_arr_js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_ARR4,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR4_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_arr_js,
        });
        let mut raw_arr_js = base_js(RAW_MUT_ARR4);
        raw_arr_js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: RAW_MUT_ARR4,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: ARR4_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_arr_js,
        });

        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("a")),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("b")),
                ty: U32,
                offset: 4,
            },
        ];
        let mut pair_js = base_js(PAIR_TY);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        pair_js.fields = pair_fields.clone();
        let pair_name = interns.intern_str("Pair");
        interns.intern_type(TypeDescriptor {
            id: PAIR_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 33,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: pair_fields,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: pair_js,
        });
        let mut ref_pair_js = base_js(MUT_REF_PAIR);
        ref_pair_js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_pair_js,
        });

        let union_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("ua")),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("ub")),
                ty: U32,
                offset: 0,
            },
        ];
        let mut union_js = base_js(UNION_TY);
        union_js.is_indirect = true;
        union_js.needs_clone = true;
        union_js.fields = union_fields.clone();
        let union_name = interns.intern_str("U");
        interns.intern_type(TypeDescriptor {
            id: UNION_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 35,
                },
                args: Vec::new(),
                kind: AdtKind::Union {
                    name: union_name,
                    fields: union_fields,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: union_js,
        });
        let mut ref_union_js = base_js(MUT_REF_UNION);
        ref_union_js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_UNION,
            name: None,
            kind: TypeKind::Reference {
                pointee: UNION_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_union_js,
        });

        let two_ptrs_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("p")),
                ty: MUT_REF_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("q")),
                ty: MUT_REF_U32,
                offset: 4,
            },
        ];
        let mut two_ptrs_js = base_js(TWO_PTRS_TY);
        two_ptrs_js.is_indirect = true;
        two_ptrs_js.needs_clone = true;
        two_ptrs_js.fields = two_ptrs_fields.clone();
        let two_ptrs_name = interns.intern_str("TwoPtrs");
        interns.intern_type(TypeDescriptor {
            id: TWO_PTRS_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 37,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: two_ptrs_name,
                    fields: two_ptrs_fields,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: two_ptrs_js,
        });
        let mut ref_two_ptrs_js = base_js(MUT_REF_TWO_PTRS);
        ref_two_ptrs_js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_TWO_PTRS,
            name: None,
            kind: TypeKind::Reference {
                pointee: TWO_PTRS_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_two_ptrs_js,
        });

        (
            interns,
            ARR4_U32,
            MUT_REF_ARR4,
            RAW_MUT_ARR4,
            PAIR_TY,
            MUT_REF_PAIR,
            UNION_TY,
            MUT_REF_UNION,
            TWO_PTRS_TY,
            MUT_REF_TWO_PTRS,
        )
    }

    #[test]
    fn disjoint_constant_index_stores_preserve_other_elements_and_match_entry_deref() {
        let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
        let table = &interns.types;

        let mut b = builder(vec![mut_ref_arr4], U32);
        let e = FuncBuilder::ENTRY;
        let state = b.param(mut_ref_arr4, O);

        // Entry whole-array `Deref(state)` followed by `ConstantIndex(0..4)` reads.
        let snap = b.op(e, OpKind::Deref(state), arr4, O);
        let mut entry_vals = Vec::new();
        for k in 0..4u64 {
            let p = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(snap),
                    path: vec![Proj::ConstantIndex {
                        offset: k,
                        min_length: 4,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            entry_vals.push(b.op(e, OpKind::Deref(p), U32, O));
        }

        // Exit updates `state[0..4]` sequentially; each store invalidates ONLY its own slot
        // while preserving remaining disjoint slots (including `Index(Const)` and `from_end`).
        let mut reload_vals = Vec::new();
        let mut stored_vals = Vec::new();
        for (k, delta) in [(0u64, 10u128), (1, 20), (2, 30), (3, 40)] {
            let read_proj = match k {
                0 | 2 => {
                    let idx_c = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(k),
                            bytes: 4,
                        }),
                        U32,
                        O,
                    );
                    Proj::Index(idx_c)
                }
                1 => Proj::ConstantIndex {
                    offset: 1,
                    min_length: 4,
                    from_end: false,
                },
                _ => Proj::ConstantIndex {
                    offset: 1,
                    min_length: 4,
                    from_end: true,
                },
            };
            let rp = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![Proj::Deref, read_proj],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let loaded = b.op(e, OpKind::Deref(rp), U32, O);
            reload_vals.push(loaded);
            let dc = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: delta,
                    bytes: 4,
                }),
                U32,
                O,
            );
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: loaded,
                    r: dc,
                    ty: U32,
                },
                U32,
                O,
            );
            let wp = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: k,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: wp, v: sum }, O);
            stored_vals.push(sum);
        }

        // Reload `state[0]` AFTER storing to it (must NOT reuse stale `entry_vals[0]`) and read
        // `snap[0]` (must still observe the pre-store snapshot value, not the updated `state[0]`).
        let rp0_after = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(state),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let state0_after = b.op(e, OpKind::Deref(rp0_after), U32, O);
        let sp0_after = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(snap),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let snap0_after = b.op(e, OpKind::Deref(sp0_after), U32, O);
        let ret = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: state0_after,
                r: snap0_after,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(ret)));

        let before = b.finish();
        before.verify(table).expect("pre verify");
        let mut after = before.clone();
        assert!(run(&mut after, table, None));
        after.verify(table).expect("post verify");

        // All 4 exit `Add` ops must reuse `entry_vals[0..4]` directly (eliminating the 4 reloads).
        let add_lhs: Vec<ValueId> = after.blocks[e]
            .plain_ops
            .iter()
            .filter_map(|op| match op.kind {
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l,
                    ..
                } => Some(l),
                _ => None,
            })
            .collect();
        assert_eq!(&add_lhs[..4], &entry_vals[..]);
        // The final `Add(state0_after, snap0_after)` must forward `state0_after` to the stored
        // `stored_vals[0]` (never stale `entry_vals[0]`).
        assert_eq!(add_lhs[4], stored_vals[0]);
        assert_ne!(add_lhs[4], entry_vals[0]);

        // Differential check via `mires-interp` (verifies return value AND mutated heap state).
        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![
            Box::new(move |heap| {
                let id = heap.alloc(mires_interp::Value::Aggregate {
                    ty: arr4,
                    variant: 0,
                    fields: [1u128, 2, 3, 4]
                        .into_iter()
                        .map(|n| {
                            mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false)
                        })
                        .collect(),
                });
                vec![mires_interp::Value::Ptr(mires_interp::Location::root(id))]
            }),
            Box::new(move |heap| {
                let id = heap.alloc(mires_interp::Value::Aggregate {
                    ty: arr4,
                    variant: 0,
                    fields: [100u128, 200, 300, 400]
                        .into_iter()
                        .map(|n| {
                            mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false)
                        })
                        .collect(),
                });
                vec![mires_interp::Value::Ptr(mires_interp::Location::root(id))]
            }),
        ];
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("disjoint ConstantIndex invalidation must preserve observable semantics");
    }

    #[test]
    fn disjoint_struct_fields_preserved_while_union_and_whole_struct_invalidate() {
        let (interns, _, _, _, pair_ty, mut_ref_pair, _, mut_ref_union, ..) = make_disjoint_table();
        let table = &interns.types;

        // 1. Struct: writing `(*p).a` preserves `(*p).b`, while writing whole `*p` invalidates `(*p).b`.
        {
            let mut b = builder(vec![mut_ref_pair, U32], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(mut_ref_pair, O);
            let v = b.param(U32, O);

            let pb1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let b1 = b.op(e, OpKind::Deref(pb1), U32, O);

            let pa = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: pa, v }, O);

            // Disjoint reload of `(*p).b` -> MUST CSE to `b1`!
            let pb2 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let b2 = b.op(e, OpKind::Deref(pb2), U32, O);

            // Overwrite whole `*p` -> MUST invalidate `(*p).b`!
            let new_pair = b.op(
                e,
                OpKind::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![v, v],
                },
                pair_ty,
                O,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: p,
                    v: new_pair,
                },
                O,
            );
            let pb3 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let b3 = b.op(e, OpKind::Deref(pb3), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: b2,
                    r: b3,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));

            let before = b.finish();
            let mut after = before.clone();
            assert!(run(&mut after, table, None));
            after.verify(table).expect("post verify");
            let final_add = after.blocks[e]
                .plain_ops
                .iter()
                .rev()
                .find(|op| {
                    matches!(
                        op.kind,
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            ..
                        }
                    )
                })
                .expect("final add");
            assert!(
                matches!(final_add.kind, OpKind::Binary { l, r, .. } if l == b1 && r == b3),
                "b2 must CSE to b1 while post-whole-store b3 must stay fresh"
            );

            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
                let id = heap.alloc(mires_interp::Value::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    fields: vec![
                        mires_interp::Value::from_int(5, mires_interp::IntWidth::W32, false),
                        mires_interp::Value::from_int(9, mires_interp::IntWidth::W32, false),
                    ],
                });
                vec![
                    mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                    mires_interp::Value::from_int(42, mires_interp::IntWidth::W32, false),
                ]
            })];
            mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
                .expect("struct field vs whole-struct invalidation preserves semantics");
        }

        // 2. Union: writing `(*u).0` MUST invalidate `(*u).1` (fields overlap in memory!).
        {
            let mut b = builder(vec![mut_ref_union, U32], U32);
            let e = FuncBuilder::ENTRY;
            let u = b.param(mut_ref_union, O);
            let v = b.param(U32, O);

            let ub1_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let ub1 = b.op(e, OpKind::Deref(ub1_ptr), U32, O);

            let ua_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: ua_ptr, v }, O);

            let ub2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let ub2 = b.op(e, OpKind::Deref(ub2_ptr), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: ub1,
                    r: ub2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));

            let mut func = b.finish();
            assert!(
                !run(&mut func, table, None),
                "union field write must invalidate sibling field"
            );
            func.verify(table).expect("verifies");
        }
    }

    #[test]
    fn different_bases_and_dynamic_index_always_invalidate() {
        let (interns, _, mut_ref_arr4, _, _, _, _, _, _, _) = make_disjoint_table();
        let table = &interns.types;

        // 1. Different base pointers may alias: storing `p2[0]` MUST invalidate `p1[1]`.
        {
            let mut b = builder(vec![mut_ref_arr4, mut_ref_arr4, U32], U32);
            let e = FuncBuilder::ENTRY;
            let p1 = b.param(mut_ref_arr4, O);
            let p2 = b.param(mut_ref_arr4, O);
            let v = b.param(U32, O);
            let r1_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p1),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
            let w2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p2),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w2_ptr, v }, O);
            let r2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p1),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(
                !run(&mut func, table, None),
                "different bases must invalidate"
            );
            func.verify(table).expect("verifies");
        }

        // 2. Dynamic `Proj::Index(i)` store MUST invalidate constant-indexed load on same base.
        {
            let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(mut_ref_arr4, O);
            let idx = b.param(U32, O);
            let v = b.param(U32, O);
            let r1_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
            let w_dyn = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w_dyn, v }, O);
            let r2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(
                !run(&mut func, table, None),
                "dynamic index store must invalidate"
            );
            func.verify(table).expect("verifies");
        }
    }

    #[test]
    fn raw_ptr_and_trailing_deref_always_invalidate() {
        let (interns, _, _, raw_mut_arr4, _, _, _, _, _, mut_ref_two_ptrs) = make_disjoint_table();
        let table = &interns.types;

        // 1. Raw pointer base (`*mut [u32; 4]`) MUST conservatively invalidate.
        {
            let mut b = builder(vec![raw_mut_arr4, U32], U32);
            let e = FuncBuilder::ENTRY;
            let raw = b.param(raw_mut_arr4, O);
            let v = b.param(U32, O);
            let r1_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let a = b.op(e, OpKind::Deref(r1_ptr), U32, O);
            let w_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w_ptr, v }, O);
            let r2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 1,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let c = b.op(e, OpKind::Deref(r2_ptr), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(
                !run(&mut func, table, None),
                "raw pointer base must invalidate"
            );
            func.verify(table).expect("verifies");
        }

        // 4. Trailing `Deref` after disjoint pointer fields (`*((*s).p)` vs `*((*s).q)`) MUST
        // invalidate because `s.p` and `s.q` can point to the same address.
        {
            let mut b = builder(vec![mut_ref_two_ptrs, U32], U32);
            let e = FuncBuilder::ENTRY;
            let s = b.param(mut_ref_two_ptrs, O);
            let v = b.param(U32, O);
            let q1_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: MUT_REF_U32,
                        },
                        Proj::Deref,
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let a = b.op(e, OpKind::Deref(q1_ptr), U32, O);
            let p_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: MUT_REF_U32,
                        },
                        Proj::Deref,
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: p_ptr, v }, O);
            let q2_ptr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: MUT_REF_U32,
                        },
                        Proj::Deref,
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let c = b.op(e, OpKind::Deref(q2_ptr), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a,
                    r: c,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            assert!(
                !run(&mut func, table, None),
                "deref through disjoint pointer fields must invalidate"
            );
            func.verify(table).expect("verifies");
        }
    }

    #[test]
    fn selective_retain_rollback_across_dominator_siblings() {
        let (interns, arr4, mut_ref_arr4, _, _, _, _, _, _, _) = make_disjoint_table();
        let table = &interns.types;

        // Storing `state[0]` in `then` must NOT invalidate `state[0]` in sibling `else`.
        {
            let mut b = builder(vec![mut_ref_arr4, BOOL, U32], U32);
            let e = FuncBuilder::ENTRY;
            let then_bb = b.block();
            let else_bb = b.block();
            let state = b.param(mut_ref_arr4, O);
            let cond = b.param(BOOL, O);
            let v = b.param(U32, O);

            let p0 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let e0 = b.op(e, OpKind::Deref(p0), U32, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, else_bb)],
                    default: BlockTarget::bare(then_bb),
                },
            );

            let wp0 = b.op(
                then_bb,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(then_bb, OpKind::StoreThrough { ptr: wp0, v }, O);
            let rp0_then = b.op(
                then_bb,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let then_val = b.op(then_bb, OpKind::Deref(rp0_then), U32, O);
            b.terminate(then_bb, RTerm::Return(Some(then_val)));

            let rp0_else = b.op(
                else_bb,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let else_val = b.op(else_bb, OpKind::Deref(rp0_else), U32, O);
            b.terminate(else_bb, RTerm::Return(Some(else_val)));

            let before = b.finish();
            let mut after = before.clone();
            assert!(run(&mut after, table, None));
            after.verify(table).expect("post verify");
            assert_eq!(after.blocks[then_bb].term, RTerm::Return(Some(v)));
            assert_eq!(after.blocks[else_bb].term, RTerm::Return(Some(e0)));

            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let cases: Vec<mires_interp::InputCase> = [true, false]
                .into_iter()
                .map(|flag| -> mires_interp::InputCase {
                    Box::new(move |heap| {
                        let id = heap.alloc(mires_interp::Value::Aggregate {
                            ty: arr4,
                            variant: 0,
                            fields: [7u128, 8, 9, 10]
                                .into_iter()
                                .map(|n| {
                                    mires_interp::Value::from_int(
                                        n,
                                        mires_interp::IntWidth::W32,
                                        false,
                                    )
                                })
                                .collect(),
                        });
                        vec![
                            mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                            mires_interp::Value::Bool(flag),
                            mires_interp::Value::from_int(99, mires_interp::IntWidth::W32, false),
                        ]
                    })
                })
                .collect();
            mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
                .expect("selective retain rollback across siblings preserves semantics");
        }
    }

    #[test]
    fn store_to_load_forwarding_across_disjoint_const_indices() {
        let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
        let table = &interns.types;

        let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
        let e = FuncBuilder::ENTRY;
        let state = b.param(mut_ref_arr4, O);
        let x = b.param(U32, O);
        let y = b.param(U32, O);

        let borrow_elem = |b: &mut FuncBuilder, offset: u64, mutable: bool| {
            b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable,
                },
                if mutable { MUT_REF_U32 } else { REF_U32 },
                O,
            )
        };

        let w0 = borrow_elem(&mut b, 0, true);
        b.effect(e, OpKind::StoreThrough { ptr: w0, v: x }, O);
        // Disjoint store to `state[1]` must preserve the forwarded value of `state[0]`.
        let w1 = borrow_elem(&mut b, 1, true);
        b.effect(e, OpKind::StoreThrough { ptr: w1, v: y }, O);

        let r0 = borrow_elem(&mut b, 0, false);
        let v0 = b.op(e, OpKind::Deref(r0), U32, O);
        let r1 = borrow_elem(&mut b, 1, false);
        let v1 = b.op(e, OpKind::Deref(r1), U32, O);
        let out = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: v0,
                r: v1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));

        let before = b.finish();
        before.verify(table).expect("pre verify");
        let mut after = before.clone();
        assert!(run(&mut after, table, None));
        after.verify(table).expect("post verify");
        assert!(
            after.blocks[e]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Binary { op: BinaryOp::BitXor, l, r, .. } if l == x && r == y)),
            "both reloads must forward directly to stored x and y"
        );
        assert!(
            !after.blocks[e]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(_))),
            "forwarded Derefs must be rewritten in place to Copy"
        );

        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: arr4,
                variant: 0,
                fields: [1u128, 2, 3, 4]
                    .into_iter()
                    .map(|n| mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false))
                    .collect(),
            });
            vec![
                mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                mires_interp::Value::from_int(0x1234, mires_interp::IntWidth::W32, false),
                mires_interp::Value::from_int(0xabcd, mires_interp::IntWidth::W32, false),
            ]
        })];
        mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
            .expect("store-to-load forwarding preserves semantics");
    }

    #[test]
    fn intra_block_dse_removes_overwritten_store_through_pure_arith_and_forwarded_reads() {
        let (mut interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
        let rotl_name = interns.intern_str("rotate_left");
        let table = &interns.types;

        // 1. ChaCha-style quarter-round sequence on `&mut [u32; 4]`: store -> reload -> pure
        //    arithmetic + `rotate_left` intrinsic + disjoint store -> overwrite same slot.
        {
            let mut b = builder(vec![mut_ref_arr4, U32], U32);
            let e = FuncBuilder::ENTRY;
            let state = b.param(mut_ref_arr4, O);
            let k = b.param(U32, O);

            let borrow_elem = |b: &mut FuncBuilder, offset: u64, mutable: bool| {
                b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(state),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset,
                                min_length: 4,
                                from_end: false,
                            },
                        ],
                        mutable,
                    },
                    if mutable { MUT_REF_U32 } else { REF_U32 },
                    O,
                )
            };

            let r0 = borrow_elem(&mut b, 0, false);
            let a0 = b.op(e, OpKind::Deref(r0), U32, O);
            let a1 = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: a0,
                    r: k,
                    ty: U32,
                },
                U32,
                O,
            );
            // Store #1 to state[0] (will be overwritten below).
            let w0_1 = borrow_elem(&mut b, 0, true);
            b.effect(e, OpKind::StoreThrough { ptr: w0_1, v: a1 }, O);

            // Reload state[0] (forwarded to a1 -> rewritten to Copy(a1), does NOT block DSE).
            let r0_mid = borrow_elem(&mut b, 0, false);
            let a1_reloaded = b.op(e, OpKind::Deref(r0_mid), U32, O);

            // Disjoint store to state[1] + pure total `rotate_left` intrinsic.
            let c16 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
                U32,
                O,
            );
            let rot = b.op(
                e,
                OpKind::Intrinsic {
                    name: rotl_name,
                    types: vec![U32],
                    fallback: None,
                    args: vec![a1_reloaded, c16],
                    track_caller: CallerLocation::NotTracked,
                },
                U32,
                O,
            );
            let w1 = borrow_elem(&mut b, 1, true);
            b.effect(e, OpKind::StoreThrough { ptr: w1, v: rot }, O);

            // Store #2 to state[0] overwrites Store #1.
            let a2 = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: a1_reloaded,
                    r: rot,
                    ty: U32,
                },
                U32,
                O,
            );
            let w0_2 = borrow_elem(&mut b, 0, true);
            b.effect(e, OpKind::StoreThrough { ptr: w0_2, v: a2 }, O);
            b.terminate(e, RTerm::Return(Some(a2)));

            let before = b.finish();
            before.verify(table).expect("pre verify");
            let mut after = before.clone();
            let mut witnesses = Vec::new();
            assert!(run_with_interns_and_effects(
                &mut after,
                table,
                Some(&interns),
                None,
                &mut witnesses
            ));
            after.verify(table).expect("post verify");
            witness::check_all(&witnesses, &after, table).expect("witnesses check");

            let store_count = after.blocks[e]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(
                store_count, 2,
                "overwritten first StoreThrough to state[0] must be eliminated (leaving state[1] and final state[0])"
            );

            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let cases: Vec<mires_interp::InputCase> = vec![Box::new(move |heap| {
                let id = heap.alloc(mires_interp::Value::Aggregate {
                    ty: arr4,
                    variant: 0,
                    fields: [11u128, 22, 33, 44]
                        .into_iter()
                        .map(|n| {
                            mires_interp::Value::from_int(n, mires_interp::IntWidth::W32, false)
                        })
                        .collect(),
                });
                vec![
                    mires_interp::Value::Ptr(mires_interp::Location::root(id)),
                    mires_interp::Value::from_int(7, mires_interp::IntWidth::W32, false),
                ]
            })];
            mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
                .expect("intra-block DSE + forwarding preserves return value and final heap");
        }

        // 2. Local `Cell` initialized via Store #1, read (forwarded -> Copy), then overwritten:
        //    must verify AND run cleanly in `mires-interp` without reading uninit storage.
        {
            let mut b = builder(vec![U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let y = b.param(U32, O);
            let cell = b.cell(U32, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            let w1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w1, v: x }, O);
            let r1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let mid = b.op(e, OpKind::Deref(r1), U32, O);
            let sum = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: mid,
                    r: y,
                    ty: U32,
                },
                U32,
                O,
            );
            let w2 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w2, v: sum }, O);
            let final_v = b.op(e, OpKind::CellLoad(cell), U32, O);
            b.terminate(e, RTerm::Return(Some(final_v)));

            let before = b.finish();
            before.verify(table).expect("pre verify");
            let mut after = before.clone();
            assert!(run(&mut after, table, None));
            after.verify(table).expect("post verify");
            let store_count = after.blocks[e]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(store_count, 1, "overwritten cell store must be eliminated");

            let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                        _: Vec<mires_interp::Value>| {
                Err(mires_interp::Trap::Hook("unexpected".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let cases: Vec<mires_interp::InputCase> = vec![Box::new(|_| {
                vec![
                    mires_interp::Value::from_int(10, mires_interp::IntWidth::W32, false),
                    mires_interp::Value::from_int(32, mires_interp::IntWidth::W32, false),
                ]
            })];
            mires_interp::compare_funcs(&before, &after, table, &interns, &hooks, &cases)
                .expect("eliminated uninit cell store + forwarded Deref must not trap");
        }
    }

    #[test]
    fn intra_block_dse_fails_closed_across_read_dynamic_index_call_div_and_raw_view() {
        let (interns, arr4, mut_ref_arr4, ..) = make_disjoint_table();
        let table = &interns.types;

        enum Barrier {
            WholeArrayRead,
            DynamicIndexRead,
            OpaqueCall,
            PanickingDiv,
            RawViewTake,
        }

        for barrier in [
            Barrier::WholeArrayRead,
            Barrier::DynamicIndexRead,
            Barrier::OpaqueCall,
            Barrier::PanickingDiv,
            Barrier::RawViewTake,
        ] {
            let mut b = builder(vec![mut_ref_arr4, U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let state = b.param(mut_ref_arr4, O);
            let idx = b.param(U32, O);
            let v2 = b.param(U32, O);

            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let w0_1 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w0_1, v: c1 }, O);

            let observed = match barrier {
                Barrier::WholeArrayRead => {
                    let snap = b.op(e, OpKind::Deref(state), arr4, O);
                    let p0 = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(snap),
                            path: vec![Proj::ConstantIndex {
                                offset: 0,
                                min_length: 4,
                                from_end: false,
                            }],
                            mutable: false,
                        },
                        REF_U32,
                        O,
                    );
                    b.op(e, OpKind::Deref(p0), U32, O)
                }
                Barrier::DynamicIndexRead => {
                    let pd = b.op(
                        e,
                        OpKind::BorrowView {
                            root: Root::Value(state),
                            path: vec![Proj::Deref, Proj::Index(idx)],
                            mutable: false,
                        },
                        REF_U32,
                        O,
                    );
                    b.op(e, OpKind::Deref(pd), U32, O)
                }
                Barrier::OpaqueCall => b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 77,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(0),
                        },
                        args: vec![state],
                        track_caller: CallerLocation::NotTracked,
                        semantic: CallSemantic::Ordinary,
                    },
                    U32,
                    O,
                ),
                Barrier::PanickingDiv => b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Div,
                        l: v2,
                        r: idx,
                        ty: U32,
                    },
                    U32,
                    O,
                ),
                Barrier::RawViewTake => {
                    let raw = b.op(
                        e,
                        OpKind::RawView {
                            root: Root::Value(state),
                            path: vec![
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    min_length: 4,
                                    from_end: false,
                                },
                            ],
                            mutable: false,
                        },
                        REF_U32,
                        O,
                    );
                    b.op(e, OpKind::Deref(raw), U32, O)
                }
            };

            let w0_2 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(state),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(e, OpKind::StoreThrough { ptr: w0_2, v: v2 }, O);
            b.terminate(e, RTerm::Return(Some(observed)));

            let mut func = b.finish();
            func.verify(table).expect("pre verify");
            let _ = run(&mut func, table, None);
            func.verify(table).expect("post verify");
            let store_count = func.blocks[e]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(
                store_count, 2,
                "DSE must fail closed and preserve both StoreThrough ops across barrier"
            );
        }
    }

    #[test]
    fn gvn_propagates_dominated_eq_and_ne_scalar_constants() {
        let table = make_table();

        // 1. Switch on `Ne(x, 4)`: the false (`0`) arm dominates `return x` -> substitutes `c4`,
        //    while the true (`1`) arm must keep `x`.
        let mut b = builder(vec![U32], U32);
        let e = FuncBuilder::ENTRY;
        let eq_bb = b.block();
        let ne_bb = b.block();
        let x = b.param(U32, O);
        let c4 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            O,
        );
        let is_ne = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: x,
                r: c4,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: is_ne,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(eq_bb, vec![]),
                }],
                default: BlockTarget::new(ne_bb, vec![]),
            },
        );
        b.terminate(eq_bb, RTerm::Return(Some(x)));
        b.terminate(ne_bb, RTerm::Return(Some(x)));

        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let changed = run(&mut func, &table, None);
        assert!(changed, "GVN must substitute dominated Ne==false constant");
        func.verify(&table).expect("post verify");
        assert_eq!(func.blocks[eq_bb].term, RTerm::Return(Some(c4)));
        assert_eq!(func.blocks[ne_bb].term, RTerm::Return(Some(x)));

        // 2. Plain `Assert(Eq(x, 4), expected: true)` dominates subsequent uses of `x`.
        let mut b2 = builder(vec![U32], U32);
        let e2 = FuncBuilder::ENTRY;
        let x2 = b2.param(U32, O);
        let c4_2 = b2.op(
            e2,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            O,
        );
        let is_eq = b2.op(
            e2,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: x2,
                r: c4_2,
                ty: U32,
            },
            BOOL,
            O,
        );
        b2.effect(
            e2,
            OpKind::Assert {
                cond: is_eq,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: c4_2,
                    index: x2,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b2.terminate(e2, RTerm::Return(Some(x2)));

        let mut func2 = b2.finish();
        func2.verify(&table).expect("pre verify");
        assert!(run(&mut func2, &table, None));
        func2.verify(&table).expect("post verify");
        assert_eq!(func2.blocks[e2].term, RTerm::Return(Some(c4_2)));
    }

    const JS_STRING_TY: TypeId = TypeId(30);
    const U16_TY: TypeId = TypeId(31);
    const U64_TY: TypeId = TypeId(32);
    const JS_OBJECT_TY: TypeId = TypeId(33);
    const JS_VALUE_TY: TypeId = TypeId(34);

    struct PureJsStringFixture {
        interns: Interns,
        len_bytes: crate::jir::interns::BytesId,
        cc_bytes: crate::jir::interns::BytesId,
        len_link: crate::jir::interns::StrId,
        cc_link: crate::jir::interns::StrId,
    }

    impl PureJsStringFixture {
        fn new() -> Self {
            use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind};
            use crate::jir::types::{AdtMeta, BoundaryKind, IntWidth};

            let mut interns = Interns::new();
            interns.types = make_table();
            let align4 = std::num::NonZeroU64::new(4).unwrap();
            let align2 = std::num::NonZeroU64::new(2).unwrap();
            let align8 = std::num::NonZeroU64::new(8).unwrap();

            let mut u16_js = base_js(U16_TY);
            u16_js.int = Some(IntFacts {
                signed: false,
                width: IntWidth::W16,
            });
            interns.types.insert(TypeDescriptor {
                id: U16_TY,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16,
                },
                layout: LayoutFacts::sized(2, align2),
                js: u16_js,
            });
            let mut u64_js = base_js(U64_TY);
            u64_js.int = Some(IntFacts {
                signed: false,
                width: IntWidth::W64,
            });
            interns.types.insert(TypeDescriptor {
                id: U64_TY,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W64,
                },
                layout: LayoutFacts::sized(8, align8),
                js: u64_js,
            });
            for (ty_id, bk, hash) in [
                (JS_STRING_TY, BoundaryKind::JsString, 300u64),
                (JS_OBJECT_TY, BoundaryKind::JsObject, 301u64),
                (JS_VALUE_TY, BoundaryKind::HostAny, 302u64),
            ] {
                let name = interns.intern_str("Host");
                interns.types.insert(TypeDescriptor {
                    id: ty_id,
                    name: None,
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: hash,
                        },
                        args: Vec::new(),
                        kind: AdtKind::Struct {
                            name,
                            fields: Vec::new(),
                        },
                        meta: AdtMeta {
                            boundary_kind: bk,
                            ..AdtMeta::default()
                        },
                    },
                    layout: LayoutFacts::sized(4, align4),
                    js: base_js(ty_id),
                });
            }

            let len_desc = Descriptor {
                op: JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                name: "length".to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let cc_desc = Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "charCodeAt".to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let len_body = len_desc
                .strip_prefix(crate::descriptor::PREFIX)
                .expect("descriptor prefix");
            let cc_body = cc_desc
                .strip_prefix(crate::descriptor::PREFIX)
                .expect("descriptor prefix");
            let len_bytes = interns.intern_bytes(len_body.as_bytes());
            let cc_bytes = interns.intern_bytes(cc_body.as_bytes());
            let len_link = interns.intern_str("string_len");
            let cc_link = interns.intern_str("string_char_code_at");

            Self {
                interns,
                len_bytes,
                cc_bytes,
                len_link,
                cc_link,
            }
        }

        fn extern_call(
            bytes_id: crate::jir::interns::BytesId,
            link_name: crate::jir::interns::StrId,
            args: Vec<ValueId>,
        ) -> OpKind {
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 310,
                        },
                        instantiation: 0,
                    },
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes_id)),
            }
        }
    }

    #[test]
    fn pure_js_string_gvn_folds_redundant_bounds_and_sweeps_dead_char_code_at() {
        let fx = PureJsStringFixture::new();
        let interns = &fx.interns;

        // Positive case: `z = s.len(); if i < z { *slot = i; if i < s.len() { s.charCodeAt(i) + s.charCodeAt(i); dead s.charCodeAt(0); } }`
        let mut b = builder(vec![JS_STRING_TY, U32, MUT_REF_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let hit_bb = b.block();
        let dead_bb = b.block();

        let s = b.param(JS_STRING_TY, O);
        let i = b.param(U32, O);
        let slot = b.param(MUT_REF_U32, O);

        let z = b.op(
            entry,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![s]),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: z,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: c1,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );

        b.effect(then_bb, OpKind::StoreThrough { ptr: slot, v: i }, O);
        let len2 = b.op(
            then_bb,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![s]),
            U32,
            O,
        );
        let c2 = b.op(
            then_bb,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: len2,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            then_bb,
            RTerm::Switch {
                scrut: c2,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, hit_bb)],
                default: BlockTarget::bare(dead_bb),
            },
        );

        let cu1 = b.op(
            hit_bb,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, i]),
            U16_TY,
            O,
        );
        let cu2 = b.op(
            hit_bb,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, i]),
            U16_TY,
            O,
        );
        let zero = b.op(
            hit_bb,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let _dead_cu = b.op(
            hit_bb,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![s, zero]),
            U16_TY,
            O,
        );
        let sum_u16 = b.op(
            hit_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cu1,
                r: cu2,
                ty: U16_TY,
            },
            U16_TY,
            O,
        );
        let sum_u32 = b.op(
            hit_bb,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: sum_u16,
                from: U16_TY,
                to: U32,
            },
            U32,
            O,
        );
        let one = b.op(
            hit_bb,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let next_i = b.op(
            hit_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let ret_val = b.op(
            hit_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum_u32,
                r: next_i,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(hit_bb, RTerm::Return(Some(ret_val)));

        let dead_const = b.op(
            dead_bb,
            OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(dead_bb, RTerm::Return(Some(dead_const)));

        let zero_else = b.op(
            else_bb,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(else_bb, RTerm::Return(Some(zero_else)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-GVN verifies");

        // Verify range SMI analysis proves `i + 1` under `i < s.len()` fits in `[0, i32::MAX]`.
        let smi_vals = range::nonneg_i31_u32_values(&func, &interns.types, interns, None);
        assert!(
            smi_vals.contains(&next_i),
            "i + 1 under i < JsString::len() must be proven non-negative i31"
        );

        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types).expect("post-GVN verifies");
        witness::check_all_with_interns(&witnesses, &func, &interns.types, Some(interns), None)
            .expect("GVN BranchFold witness verifies");

        // Inner redundant `i < s.len()` switch must fold directly into `Goto(hit_bb)`.
        assert_eq!(
            func.blocks[then_bb].term,
            RTerm::Goto(BlockTarget::bare(hit_bb))
        );
        assert!(
            func.blocks[hit_bb].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l,
                    r,
                    ..
                } if l == cu1 && r == cu1
            )),
            "duplicate JsString::charCodeAt must be GVN-substituted"
        );

        // DCE sweeps dead `len2`, dead `cu2`, dead `charCodeAt(0)`, and dead `dead_bb`.
        let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();
        let mut dce_ws = dce::DceWorkspace::default();
        let mut dce_witnesses = Vec::new();
        dce::run_scoped_with_workspace_and_interns(
            &mut func,
            &interns.types,
            Some(interns),
            &dce::Options::default(),
            dce::DceScope::default(),
            &mut fresh_cache,
            &mut dce_witnesses,
            &mut dce_ws,
        );
        func.verify(&interns.types).expect("post-DCE verifies");
        let host_calls = func
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Host(_),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            host_calls, 2,
            "only one JsString::len and one live JsString::charCodeAt should remain after GVN+DCE"
        );

        // Effects analysis classifies a pure JsString::len + charCodeAt body as Const, !may_unwind.
        let mut pure_b = builder(vec![JS_STRING_TY, U32], U16_TY);
        let pe = FuncBuilder::ENTRY;
        let ps = pure_b.param(JS_STRING_TY, O);
        let pi = pure_b.param(U32, O);
        let _pl = pure_b.op(
            pe,
            PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![ps]),
            U32,
            O,
        );
        let pc = pure_b.op(
            pe,
            PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![ps, pi]),
            U16_TY,
            O,
        );
        pure_b.terminate(pe, RTerm::Return(Some(pc)));
        let pure_func = pure_b.finish();
        let mut funcs_map: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        let pure_name = JsName::new("pure_js_str".to_owned());
        funcs_map.insert(pure_name.clone(), Ok(pure_func));
        let mut interns_map = BTreeMap::new();
        interns_map.insert(pure_name.clone(), interns);
        let cg = callgraph::build(&funcs_map, &interns_map);
        let summaries = effects::compute(&funcs_map, &interns_map, &cg);
        let sum = summaries.usable(&pure_name).expect("pure summary");
        assert_eq!(sum.purity, effects::Purity::Const);
        assert!(!sum.may_unwind);
    }

    #[test]
    fn non_js_string_and_bigint_index_extern_ops_fail_closed_in_gvn_dce_and_effects() {
        let fx = PureJsStringFixture::new();
        let interns = &fx.interns;
        let mut fresh_cache = crate::opt::copy_elide::FreshOwnedTypeCache::default();

        // Negative tests: JsObject/JsValue `get("length")` must fail closed in effects, GVN, and DCE.
        for bad_ty in [JS_OBJECT_TY, JS_VALUE_TY] {
            let mut nb = builder(vec![bad_ty], U32);
            let ne = FuncBuilder::ENTRY;
            let obj = nb.param(bad_ty, O);
            let l1 = nb.op(
                ne,
                PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
                U32,
                O,
            );
            let l2 = nb.op(
                ne,
                PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
                U32,
                O,
            );
            let _dead = nb.op(
                ne,
                PureJsStringFixture::extern_call(fx.len_bytes, fx.len_link, vec![obj]),
                U32,
                O,
            );
            let sum = nb.op(
                ne,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: l1,
                    r: l2,
                    ty: U32,
                },
                U32,
                O,
            );
            nb.terminate(ne, RTerm::Return(Some(sum)));
            let mut bad_func = nb.finish();

            let mut f_map = BTreeMap::new();
            let b_name = JsName::new("bad_host".to_owned());
            f_map.insert(b_name.clone(), Ok(bad_func.clone()));
            let mut i_map = BTreeMap::new();
            i_map.insert(b_name.clone(), interns);
            let bad_cg = callgraph::build(&f_map, &i_map);
            let bad_sums = effects::compute(&f_map, &i_map, &bad_cg);
            assert_eq!(
                bad_sums.get(&b_name).unwrap().as_summary().purity,
                effects::Purity::Effect,
                "get(\"length\") on {bad_ty:?} must stay Effect"
            );

            let mut bad_w = Vec::new();
            assert!(!run_with_interns_and_effects(
                &mut bad_func,
                &interns.types,
                Some(interns),
                None,
                &mut bad_w,
            ));
            let mut bad_ws = dce::DceWorkspace::default();
            dce::run_scoped_with_workspace_and_interns(
                &mut bad_func,
                &interns.types,
                Some(interns),
                &dce::Options::default(),
                dce::DceScope::default(),
                &mut fresh_cache,
                &mut bad_w,
                &mut bad_ws,
            );
            let remaining = bad_func.blocks[ne]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                .count();
            assert_eq!(
                remaining, 3,
                "DCE must NOT delete get(\"length\") on non-JsString receiver {bad_ty:?}"
            );
        }

        // Negative: `charCodeAt` with BigInt (`u64`) or `JsValue` index must NOT be pure.
        for bad_idx_ty in [U64_TY, JS_VALUE_TY] {
            let mut nb = builder(vec![JS_STRING_TY, bad_idx_ty], U16_TY);
            let ne = FuncBuilder::ENTRY;
            let str_v = nb.param(JS_STRING_TY, O);
            let idx_v = nb.param(bad_idx_ty, O);
            let c1 = nb.op(
                ne,
                PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![str_v, idx_v]),
                U16_TY,
                O,
            );
            let c2 = nb.op(
                ne,
                PureJsStringFixture::extern_call(fx.cc_bytes, fx.cc_link, vec![str_v, idx_v]),
                U16_TY,
                O,
            );
            let sum = nb.op(
                ne,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: c1,
                    r: c2,
                    ty: U16_TY,
                },
                U16_TY,
                O,
            );
            nb.terminate(ne, RTerm::Return(Some(sum)));
            let mut bad_func = nb.finish();
            let mut bad_w = Vec::new();
            assert!(
                !run_with_interns_and_effects(
                    &mut bad_func,
                    &interns.types,
                    Some(interns),
                    None,
                    &mut bad_w,
                ),
                "charCodeAt with non-Number index {bad_idx_ty:?} must NOT GVN"
            );
        }
    }

    #[test]
    fn has_gvn_work_triggers_on_exactly_two_binary_ops() {
        let mut table = make_table();
        const TUPLE_U32_U32: TypeId = TypeId(100);
        let mut tup_js = base_js(TUPLE_U32_U32);
        tup_js.is_indirect = true;
        tup_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: TUPLE_U32_U32,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: tup_js,
        });

        let mut b = builder(vec![U32, U32], TUPLE_U32_U32);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let y = b.param(U32, O);
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: y,
                ty: U32,
            },
            U32,
            O,
        );
        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: TUPLE_U32_U32,
                variant: 0,
                active_field: None,
                fields: vec![s1, s2],
            },
            TUPLE_U32_U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(agg)));
        let mut func = b.finish();

        assert!(has_gvn_work(&func, &table));
        assert!(run(&mut func, &table, None));
        let agg_fields = func.blocks[entry]
            .plain_ops
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Aggregate { fields, .. } => Some(fields.as_slice()),
                _ => None,
            })
            .expect("aggregate must remain");
        assert_eq!(
            agg_fields,
            &[s1, s1],
            "exactly two identical binary ops must CSE s2 into s1"
        );
    }

    #[test]
    fn dse_refuses_dynamic_index_opaque_and_zst_stores() {
        let mut table = make_table();
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        const ARR_U32: TypeId = TypeId(101);
        const OPAQUE: TypeId = TypeId(102);
        const MUT_REF_OPAQUE: TypeId = TypeId(103);
        const UNIT: TypeId = TypeId(104);
        const MUT_REF_UNIT: TypeId = TypeId(105);

        let mut arr_js = base_js(ARR_U32);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ARR_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, align4),
            js: arr_js,
        });
        table.insert(TypeDescriptor {
            id: OPAQUE,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(4, align4),
            js: base_js(OPAQUE),
        });
        let mut mut_opq_js = base_js(MUT_REF_OPAQUE);
        mut_opq_js.pointer_form = Some(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: MUT_REF_OPAQUE,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPAQUE,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mut_opq_js,
        });
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: base_js(UNIT),
        });
        let mut mut_unit_js = base_js(MUT_REF_UNIT);
        mut_unit_js.pointer_form = Some(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: MUT_REF_UNIT,
            name: None,
            kind: TypeKind::Reference {
                pointee: UNIT,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: mut_unit_js,
        });

        // 1. Dynamic index path (`!is_dse_const_path`) with `exact_typed == true` must not DSE.
        {
            let mut b = builder(vec![U32, U32, U32], UNIT);
            let entry = FuncBuilder::ENTRY;
            let idx = b.param(U32, O);
            let v1 = b.param(U32, O);
            let v2 = b.param(U32, O);
            let cell = b.cell(ARR_U32, false, O);
            let p1 = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Index(idx)],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: p1, v: v1 }, O);
            let p2 = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![Proj::Index(idx)],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: p2, v: v2 }, O);
            let u = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(entry, RTerm::Return(Some(u)));
            let mut func = b.finish();
            run(&mut func, &table, None);
            let stores = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(stores, 2, "dynamic-index stores must not be DSE'd");
        }

        // 2. Opaque pointee (`exact_typed == false`, `!is_zst`, const path) must not DSE.
        {
            let mut b = builder(vec![OPAQUE, OPAQUE], UNIT);
            let entry = FuncBuilder::ENTRY;
            let o1 = b.param(OPAQUE, O);
            let o2 = b.param(OPAQUE, O);
            let cell = b.cell(OPAQUE, false, O);
            let p = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_OPAQUE,
                O,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: p, v: o1 }, O);
            b.effect(entry, OpKind::StoreThrough { ptr: p, v: o2 }, O);
            let u = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(entry, RTerm::Return(Some(u)));
            let mut func = b.finish();
            run(&mut func, &table, None);
            let stores = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(stores, 2, "opaque-typed stores must not be DSE'd");
        }

        // 3. ZST place (`exact_typed == true`, `is_zst == true`, const path) must not DSE.
        {
            let mut b = builder(vec![], UNIT);
            let entry = FuncBuilder::ENTRY;
            let cell = b.cell(UNIT, false, O);
            let p = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_UNIT,
                O,
            );
            let u1 = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
            let u2 = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.effect(entry, OpKind::StoreThrough { ptr: p, v: u1 }, O);
            b.effect(entry, OpKind::StoreThrough { ptr: p, v: u2 }, O);
            b.terminate(entry, RTerm::Return(Some(u2)));
            let mut func = b.finish();
            run(&mut func, &table, None);
            let stores = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
                .count();
            assert_eq!(stores, 2, "ZST stores must not be DSE'd");
        }
    }

    #[test]
    fn deref_gvn_refuses_mutated_result_and_non_cse_aggregate_result() {
        let table = make_table();

        // 1. `is_mutated(res) == true` with scalar CSE type (`U32`) must not forward `v2 -> v1`.
        {
            let mut b = builder(vec![REF_U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(REF_U32, O);
            let replacement = b.param(U32, O);
            let v1 = b.op(entry, OpKind::Deref(p), U32, O);
            let v2 = b.op(entry, OpKind::Deref(p), U32, O);
            let v2_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(v2),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: v2_mut,
                    v: replacement,
                },
                O,
            );
            let sum = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v1,
                    r: v2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(sum)));
            let mut func = b.finish();
            run(&mut func, &table, None);
            let deref_count = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Deref(_)))
                .count();
            assert_eq!(
                deref_count, 2,
                "mutated Deref result must never be forwarded to an earlier Deref"
            );
        }

        // 2. `!is_mutated(res)` with non-CSE aggregate (`HOLDER`) must not forward `h2 -> h1`.
        {
            let mut b = builder(vec![REF_HOLDER], HOLDER);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(REF_HOLDER, O);
            let _h1 = b.op(entry, OpKind::Deref(p), HOLDER, O);
            let h2 = b.op(entry, OpKind::Deref(p), HOLDER, O);
            b.terminate(entry, RTerm::Return(Some(h2)));
            let mut func = b.finish();
            assert!(
                !run(&mut func, &table, None),
                "non-CSE aggregate Deref must not be forwarded"
            );
            let deref_count = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Deref(_)))
                .count();
            assert_eq!(deref_count, 2);
        }
    }

    #[test]
    fn normalize_place_path_guards_from_end_const_index_bounds() {
        let mut table = make_table();
        const ARR4_U32: TypeId = TypeId(106);
        let mut arr_js = base_js(ARR4_U32);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ARR4_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 4,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: arr_js,
        });

        let mut b = builder(vec![ARR4_U32], U32);
        let entry = FuncBuilder::ENTRY;
        let arr = b.param(ARR4_U32, O);
        let z = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(z)));
        let func = b.finish();
        let root = PlaceRoot::Value(arr);

        // `offset == 0` with `from_end: true` is out-of-range and must NOT normalize to `offset = 4`.
        let mut zero_path = vec![ProjKey::ConstIndex {
            offset: 0,
            from_end: true,
        }];
        normalize_place_path(&func, &table, root, &mut zero_path);
        assert_eq!(
            zero_path,
            vec![ProjKey::ConstIndex {
                offset: 0,
                from_end: true,
            }]
        );

        // `offset > length` with `from_end: true` must NOT underflow or normalize.
        let mut oob_path = vec![ProjKey::ConstIndex {
            offset: 5,
            from_end: true,
        }];
        normalize_place_path(&func, &table, root, &mut oob_path);
        assert_eq!(
            oob_path,
            vec![ProjKey::ConstIndex {
                offset: 5,
                from_end: true,
            }]
        );

        // Boundary in-range offsets `1` and `length` normalize to `3` and `0`.
        let mut last_path = vec![ProjKey::ConstIndex {
            offset: 1,
            from_end: true,
        }];
        normalize_place_path(&func, &table, root, &mut last_path);
        assert_eq!(
            last_path,
            vec![ProjKey::ConstIndex {
                offset: 3,
                from_end: false,
            }]
        );

        let mut first_path = vec![ProjKey::ConstIndex {
            offset: 4,
            from_end: true,
        }];
        normalize_place_path(&func, &table, root, &mut first_path);
        assert_eq!(
            first_path,
            vec![ProjKey::ConstIndex {
                offset: 0,
                from_end: false,
            }]
        );
    }

    #[test]
    fn unifies_congruent_lockstep_iv_params_and_rejects_mismatched_steps() {
        let table = make_table();
        let build_loop = |init2: u128, step2: u128| {
            let mut b = builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let lim = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let c_init2 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: init2,
                    bytes: 4,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let c_step2 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: step2,
                    bytes: 4,
                }),
                U32,
                O,
            );

            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let p1 = b.block_param(header, U32, O);
            let p2 = b.block_param(header, U32, O);
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![c0, c_init2])),
            );

            let lt = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: p1,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: lt,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );

            let next1 = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p1,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            let next2 = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p2,
                    r: c_step2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next1, next2])),
            );
            let ret = b.op(
                exit,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: p1,
                    r: p2,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(ret)));
            (b.finish(), exit, p1, p2)
        };

        // Positive: identical entry args (0, 0) and identical +1 backedge steps -> unify p2 -> p1.
        let (mut f_eq, exit_eq, p1_eq, _p2_eq) = build_loop(0, 1);
        assert!(run(&mut f_eq, &table, None));
        f_eq.verify(&table).expect("unified loop verifies");
        match &f_eq.blocks[exit_eq].plain_ops[0].kind {
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l,
                r,
                ..
            } => {
                assert_eq!(*l, p1_eq);
                assert_eq!(*r, p1_eq, "lockstep p2 must be substituted with p1");
            }
            other => panic!("expected BitXor, got {other:?}"),
        }

        // Negative 1: different entry args (0 vs 1) must NOT unify.
        let (mut f_init, exit_init, p1_init, p2_init) = build_loop(1, 1);
        run(&mut f_init, &table, None);
        match &f_init.blocks[exit_init].plain_ops[0].kind {
            OpKind::Binary { l, r, .. } => {
                assert_eq!((*l, *r), (p1_init, p2_init));
            }
            other => panic!("expected BitXor, got {other:?}"),
        }

        // Negative 2: different step (+1 vs +2) must NOT unify.
        let (mut f_step, exit_step, p1_step, p2_step) = build_loop(0, 2);
        run(&mut f_step, &table, None);
        match &f_step.blocks[exit_step].plain_ops[0].kind {
            OpKind::Binary { l, r, .. } => {
                assert_eq!((*l, *r), (p1_step, p2_step));
            }
            other => panic!("expected BitXor, got {other:?}"),
        }
    }

    #[test]
    fn dominated_host_is_object_folds_host_is_null_and_branch() {
        let mut interns = Interns::new();
        let table = make_table();
        interns.types = table;
        let is_obj_sec = interns.intern_str("mires.host.isobject");
        let is_null_sec = interns.intern_str("mires.host.isnull");
        let is_obj_link = interns.intern_str("mires.host.isobject");
        let is_null_link = interns.intern_str("mires.host.isnull");

        let marker_call = |hash: u64, section, link_name, arg: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                link_name,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                helpers: Vec::new(),
            }),
        };

        // `if is_object(v) { if is_null(v) { return 1 } else { return 2 } } else { if is_null(v) { return 3 } else { return 4 } }`
        let mut b = builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let then_obj = b.block();
        let else_obj = b.block();
        let then_null = b.block();
        let then_nonnull = b.block();
        let else_null = b.block();
        let else_nonnull = b.block();

        let v = b.param(U32, O);
        let is_obj = b.op(entry, marker_call(501, is_obj_sec, is_obj_link, v), BOOL, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: is_obj,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_obj)],
                default: BlockTarget::bare(else_obj),
            },
        );

        // Inside `then_obj`: `is_null(v)` MUST fold to `false` and the switch MUST fold to `then_nonnull`.
        let null_in_obj = b.op(
            then_obj,
            marker_call(502, is_null_sec, is_null_link, v),
            BOOL,
            O,
        );
        b.terminate(
            then_obj,
            RTerm::Switch {
                scrut: null_in_obj,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_null)],
                default: BlockTarget::bare(then_nonnull),
            },
        );
        let c1 = b.op(
            then_null,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(then_null, RTerm::Return(Some(c1)));
        let c2 = b.op(
            then_nonnull,
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(then_nonnull, RTerm::Return(Some(c2)));

        // Inside `else_obj`: `v` may be null, so `is_null(v)` MUST NOT fold!
        let null_in_else = b.op(
            else_obj,
            marker_call(502, is_null_sec, is_null_link, v),
            BOOL,
            O,
        );
        b.terminate(
            else_obj,
            RTerm::Switch {
                scrut: null_in_else,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, else_null)],
                default: BlockTarget::bare(else_nonnull),
            },
        );
        let c3 = b.op(
            else_null,
            OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(else_null, RTerm::Return(Some(c3)));
        let c4 = b.op(
            else_nonnull,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            O,
        );
        b.terminate(else_nonnull, RTerm::Return(Some(c4)));

        let mut func = b.finish();
        let mut witnesses = Vec::new();
        assert!(run_with_interns_and_effects(
            &mut func,
            &interns.types,
            Some(&interns),
            None,
            &mut witnesses,
        ));
        func.verify(&interns.types)
            .expect("folded HostIsObject->!HostIsNull function verifies");
        assert!(
            matches!(
                func.blocks[then_obj].plain_ops[0].kind,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 })
            ),
            "dominated HostIsNull must fold to const false, got {:?}",
            func.blocks[then_obj].plain_ops[0].kind
        );
        assert!(
            matches!(
                &func.blocks[then_obj].term,
                RTerm::Goto(t) if t.block == then_nonnull
            ),
            "switch on folded HostIsNull must fold to Goto(then_nonnull), got {:?}",
            func.blocks[then_obj].term
        );
        assert!(
            matches!(func.blocks[else_obj].plain_ops[0].kind, OpKind::Call { .. })
                && matches!(func.blocks[else_obj].term, RTerm::Switch { .. }),
            "non-dominated HostIsNull in else branch must stay intact"
        );
    }
}
