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

use std::collections::HashMap;
use std::hash::Hash;

use crate::analysis::effects::{Purity as EffectsPurity, Summaries as EffectsSummaries};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, Callee, CastKind, ConstTree, DropGlue, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;
use crate::lower::semantic_ops;

use super::cfg::{mask, mask_bits, Cfg, DefUse};
use super::witness::Witness;

/// Runs GVN, pure-load CSE, and dominated-guard propagation without interned names or witness
/// output. Production callers use [`run_with_interns_and_effects`].
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "default-interns GVN wrapper used by unit tests")
)]
pub fn run(func: &mut Func, table: &TypeTable, effects: Option<&EffectsSummaries>) -> bool {
    run_with_interns_and_effects(func, table, None, effects, &mut Vec::new())
}

/// Runs GVN, pure-load CSE, and dominated-guard propagation over `func` in place, consulting
/// `interns` and interprocedural `effects` for read-only calls/intrinsics and recording
/// [`Witness::BranchFold`] for any folded dominated `Switch`.
pub fn run_with_interns_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let cfg = Cfg::of(func);
    let def_use = DefUse::of(func);
    let (excluded, mutated) = scan_excluded_values(func);

    let mut dom_children: Vec<Vec<RBlockId>> = vec![Vec::new(); func.blocks.len()];
    for &bb in &cfg.doms.rpo {
        if let Some(idom) = cfg.doms.idom[bb] {
            dom_children[idom.0 as usize].push(bb);
        }
    }

    let mut state = GvnState {
        table,
        interns,
        effects,
        def_op: def_use.def_op,
        excluded,
        mutated,
        exprs: ScopedMap::new(),
        loads: ScopedMap::new(),
        known_val: ScopedMap::new(),
        subst: ScopedMap::new(),
        changed: false,
    };

    enum Frame {
        Enter {
            bb: RBlockId,
            edge_fact: Option<(ValueId, u128, u8)>,
            clear_loads: bool,
        },
        Exit {
            expr_mark: usize,
            load_mark: usize,
            known_mark: usize,
            subst_mark: usize,
        },
    }

    let mut stack = Vec::with_capacity(cfg.doms.rpo.len().min(64) * 2);
    stack.push(Frame::Enter {
        bb: RBlockId(0),
        edge_fact: None,
        clear_loads: true,
    });

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit {
                expr_mark,
                load_mark,
                known_mark,
                subst_mark,
            } => {
                state.exprs.rollback(expr_mark);
                state.loads.rollback(load_mark);
                state.known_val.rollback(known_mark);
                state.subst.rollback(subst_mark);
            }
            Frame::Enter {
                bb,
                edge_fact,
                clear_loads,
            } => {
                stack.push(Frame::Exit {
                    expr_mark: state.exprs.mark(),
                    load_mark: state.loads.mark(),
                    known_mark: state.known_val.mark(),
                    subst_mark: state.subst.mark(),
                });

                if clear_loads {
                    state.loads.clear();
                }
                if let Some((scrut_key, bits, bytes)) = edge_fact {
                    state.record_known_value(func, scrut_key, bits, bytes);
                }

                state.process_block(func, bb, witnesses);

                for &child in dom_children[bb.0 as usize].iter().rev() {
                    let is_single_pred = {
                        let mut preds = cfg.reachable_preds(child);
                        matches!(
                            (preds.next(), preds.next()),
                            (Some(pred), None) if pred == bb
                        )
                    };
                    let is_invoke_unwind = matches!(
                        &func.blocks[bb].term,
                        RTerm::Invoke { normal, .. } if normal.0 != child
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

    state.changed
}

/// Undo-logged scoped hash map with O(1) `clear` and exact LIFO rollback.
struct ScopedMap<K, V> {
    map: HashMap<K, V>,
    undo: Vec<Undo<K, V>>,
}

enum Undo<K, V> {
    Insert(K),
    Replace(K, V),
    Clear(HashMap<K, V>),
}

impl<K: Eq + Hash + Clone, V> ScopedMap<K, V> {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            undo: Vec::new(),
        }
    }

    fn mark(&self) -> usize {
        self.undo.len()
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    fn insert(&mut self, key: K, value: V) {
        match self.map.insert(key.clone(), value) {
            None => self.undo.push(Undo::Insert(key)),
            Some(prev) => self.undo.push(Undo::Replace(key, prev)),
        }
    }

    fn clear(&mut self) {
        if !self.map.is_empty() {
            let saved = std::mem::take(&mut self.map);
            self.undo.push(Undo::Clear(saved));
        }
    }

    fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().expect("undo len > mark") {
                Undo::Insert(key) => {
                    self.map.remove(&key);
                }
                Undo::Replace(key, prev) => {
                    self.map.insert(key, prev);
                }
                Undo::Clear(saved) => {
                    self.map = saved;
                }
            }
        }
    }
}

/// Canonical operand key used inside expression and projection keys so duplicate scalar literals
/// match without un-inlining `OpKind::Const`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum OperandKey {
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
}

impl PureCastKind {
    fn from_cast(kind: CastKind) -> Option<Self> {
        Some(match kind {
            CastKind::IntToInt => Self::IntToInt,
            CastKind::FloatToInt => Self::FloatToInt,
            CastKind::FloatToFloat => Self::FloatToFloat,
            CastKind::IntToFloat => Self::IntToFloat,
            CastKind::Subtype => Self::Subtype,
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
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum PlaceRoot {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ProjKey {
    Deref,
    Field {
        field: u32,
        ty: TypeId,
    },
    Index(OperandKey),
    ConstantIndex {
        offset: u64,
        min_length: u64,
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
enum StdReadOp {
    VecLen,
    VecCapacity,
    VecIsEmpty,
    VecAsSlice,
    StringLen,
    StringCapacity,
    StringAsStr,
    StrLen,
    BTreeMapLen,
    BTreeMapIsEmpty,
}

impl StdReadOp {
    fn from_standard(op: StandardOperation) -> Option<Self> {
        Some(match op {
            StandardOperation::VecLen => Self::VecLen,
            StandardOperation::VecCapacity => Self::VecCapacity,
            StandardOperation::VecIsEmpty => Self::VecIsEmpty,
            StandardOperation::VecAsSlice => Self::VecAsSlice,
            StandardOperation::StringLen => Self::StringLen,
            StandardOperation::StringCapacity => Self::StringCapacity,
            StandardOperation::StringAsStr => Self::StringAsStr,
            StandardOperation::StrLen => Self::StrLen,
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
}

struct GvnState<'a> {
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    effects: Option<&'a EffectsSummaries>,
    def_op: Vec<Option<(RBlockId, usize)>>,
    excluded: Vec<bool>,
    mutated: Vec<bool>,
    exprs: ScopedMap<ExprKey, ValueId>,
    loads: ScopedMap<LoadKey, ValueId>,
    known_val: ScopedMap<ValueId, (u128, u8)>,
    subst: ScopedMap<ValueId, ValueId>,
    changed: bool,
}

impl GvnState<'_> {
    fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let (bb, idx) = self.def_op.get(v.0 as usize).copied().flatten()?;
        func.blocks.get(bb)?.op(idx).map(|op| &op.kind)
    }

    fn resolve_subst(&self, mut v: ValueId) -> ValueId {
        for _ in 0..16 {
            let Some(&next) = self.subst.get(&v) else {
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
                || self.mutated[cur.0 as usize]
                || self.mutated[src.0 as usize]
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
            Proj::Index(idx) => ProjKey::Index(self.operand_key(func, idx)),
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => ProjKey::ConstantIndex {
                offset,
                min_length,
                from_end,
            },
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
        Some((cur_root, cur_path))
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

    fn record_known_value(&mut self, func: &Func, key: ValueId, bits: u128, bytes: u8) {
        self.known_val.insert(key, (bits, bytes));
        if bytes == 1 {
            if let Some(OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ty,
            }) = self.def_kind(func, key)
            {
                if is_bool_ty(self.table, *ty) {
                    let inner = self.key_val(func, *v);
                    self.known_val.insert(inner, (u128::from(bits == 0), 1));
                }
            }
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

    fn record_or_subst_load(&mut self, key: LoadKey, res: ValueId) {
        if let Some(&existing) = self.loads.get(&key) {
            self.subst.insert(res, existing);
        } else {
            self.loads.insert(key, res);
        }
    }

    fn process_block(&mut self, func: &mut Func, bb: RBlockId, witnesses: &mut Vec<Witness>) {
        let plain_len = func.blocks[bb].plain_ops.len();
        for idx in 0..plain_len {
            let mut op_changed = false;
            func.blocks[bb].plain_ops[idx].kind.visit_values_mut(|v| {
                let r = self.resolve_subst(*v);
                if r != *v {
                    *v = r;
                    op_changed = true;
                }
            });
            self.changed |= op_changed;
            self.analyze_plain_op(func, bb, idx);
        }

        if let Some(invoke_op) = func.blocks[bb].invoke_op_mut() {
            let mut op_changed = false;
            invoke_op.kind.visit_values_mut(|v| {
                let r = self.resolve_subst(*v);
                if r != *v {
                    *v = r;
                    op_changed = true;
                }
            });
            self.changed |= op_changed;
        }
        if let Some(invoke_op) = func.blocks[bb].invoke_op() {
            if may_mutate_memory(invoke_op, func, self.table, self.interns, self.effects) {
                self.loads.clear();
            }
        }

        let mut term_changed = false;
        func.blocks[bb].term.visit_values_mut(|v| {
            let r = self.resolve_subst(*v);
            if r != *v {
                *v = r;
                term_changed = true;
            }
        });
        self.changed |= term_changed;

        if let Some((target, args, witness)) = self.try_fold_switch(func, bb) {
            witnesses.push(witness);
            func.blocks[bb].term = RTerm::Goto(target, args);
            self.changed = true;
        }
    }

    fn analyze_plain_op(&mut self, func: &Func, bb: RBlockId, idx: usize) {
        let op = &func.blocks[bb].plain_ops[idx];

        // Record dominating facts from plain `Assert` guards without mutating the `Assert` so
        // `opt::range` still removes `BoundsCheck` asserts with valid witnesses.
        if let OpKind::Assert { cond, expected, .. } = &op.kind {
            if is_bool_ty(self.table, func.values[*cond].ty) {
                let k = self.key_val(func, *cond);
                self.record_known_value(func, k, u128::from(*expected), 1);
            }
            return;
        }

        if may_mutate_memory(op, func, self.table, self.interns, self.effects) {
            self.loads.clear();
            return;
        }

        let Some(res) = op.result else {
            return;
        };
        if self.excluded[res.0 as usize] {
            return;
        }
        let res_def = func.values[res];
        if !is_cse_result_ty(self.table, res_def) {
            return;
        }

        match &op.kind {
            // Direct non-cloned `Copy(src)` is an exact SSA identity when neither side is moved or
            // mutated. Preserve `Copy(param)` sentinels inserted by `partial_escape` to prevent
            // `fuse.rs`/`emit.rs` from treating mutated unboxed parameter cells as read-only
            // `param_cells` (`key_val` still peels them for GVN/CSE matching).
            OpKind::Copy(src) => {
                if !self.excluded[src.0 as usize]
                    && !func.params.contains(src)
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
            OpKind::Cast { .. } => self.gvn_cast(func, res, res_def, &op.kind),
            OpKind::Deref(ptr) => {
                let key = self.deref_load_key(func, *ptr, res_def.ty);
                self.record_or_subst_load(key, res);
            }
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
                self.record_or_subst_load(key, res);
            }
            OpKind::Discriminant(base) => {
                let key = LoadKey::Discriminant {
                    base: self.key_val(func, *base),
                    ty: res_def.ty,
                };
                self.record_or_subst_load(key, res);
            }
            OpKind::CellLoad(cell) => {
                let key = LoadKey::Place {
                    root: PlaceRoot::Cell(*cell),
                    path: Vec::new(),
                    ty: res_def.ty,
                };
                self.record_or_subst_load(key, res);
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                args,
                host: None,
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
                    self.record_or_subst_load(key, res);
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
        if is_bool_ty(self.table, res_ty) && self.table.int_info(op_ty).is_some() {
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
                    if let Some(&(bits, 1)) = self.known_val.get(&other_k) {
                        self.known_val.insert(res, (u128::from(bits == 0), 1));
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
            let vk = self.key_val(func, v);
            if let Some(OpKind::SliceView { len, .. }) = self.def_kind(func, vk) {
                let len_def = func.values[*len];
                if !self.excluded[len.0 as usize]
                    && len_def.ty == res_def.ty
                    && len_def.carrier == res_def.carrier
                {
                    let target = self.resolve_subst(*len);
                    if target != res {
                        self.subst.insert(res, target);
                        return;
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
        if un == UnaryOp::Not && is_bool_ty(self.table, op_ty) {
            let vk = self.key_val(func, v);
            if let Some(&(bits, 1)) = self.known_val.get(&vk) {
                self.known_val.insert(res, (u128::from(bits == 0), 1));
            }
        }
    }

    fn gvn_cast(&mut self, func: &Func, res: ValueId, res_def: ValueDef, op_kind: &OpKind) {
        let &OpKind::Cast { kind, v, from, to } = op_kind else {
            return;
        };
        let Some(pure_kind) = PureCastKind::from_cast(kind) else {
            return;
        };
        if matches!(pure_kind, PureCastKind::IntToInt | PureCastKind::Subtype)
            && from == to
            && !self.excluded[v.0 as usize]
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
        let &(bits, bytes) = self.known_val.get(&scrut_key)?;
        if bytes != expected_bytes {
            return None;
        }
        let value = mask(bits, bytes);
        let (target, args) = cases
            .iter()
            .find(|(case, _, _)| mask(*case, bytes) == value)
            .map(|(_, target, args)| (*target, args.clone()))
            .unwrap_or_else(|| (default.0, default.1.clone()));
        let witness = Witness::BranchFold {
            scrut: bits,
            bytes,
            cases: cases
                .iter()
                .map(|(case, target, _)| (*case, *target))
                .collect(),
            default: default.0,
            taken: target,
        };
        Some((target, args, witness))
    }

    fn switch_edge_fact(
        &self,
        func: &Func,
        bb: RBlockId,
        child: RBlockId,
    ) -> Option<(ValueId, u128, u8)> {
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
        let default_matches = default.0 == child;

        let mut matched_case: Option<u128> = None;
        let mut multiple_cases = false;
        for &(val, target, _) in cases {
            if target != child {
                continue;
            }
            let masked = mask(val, bytes);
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
            let handles_false = cases.iter().any(|(v, _, _)| mask(*v, 1) == 0);
            let handles_true = cases.iter().any(|(v, _, _)| mask(*v, 1) == 1);
            if handles_false && !handles_true {
                return Some((scrut_key, 1, 1));
            }
            if handles_true && !handles_false {
                return Some((scrut_key, 0, 1));
            }
        }
        None
    }
}

/// Pre-scans `func` for values that are moved or mutated in place (disqualified from GVN
/// substitution so `UseAfterMove` and aliasing of mutated locals remain impossible).
fn scan_excluded_values(func: &Func) -> (Vec<bool>, Vec<bool>) {
    let n = func.values.len();
    let mut moved = vec![false; n];
    let mut mutated = vec![false; n];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                moved[m.0 as usize] = true;
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    mutated[base.0 as usize] = true;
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
                    mutated[v.0 as usize] = true;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    mutated[v.0 as usize] = true;
                }
                _ => {}
            }
        }
    }
    let excluded = moved
        .iter()
        .zip(&mutated)
        .map(|(&mv, &mt)| mv || mt)
        .collect();
    (excluded, mutated)
}

/// Whether a value of `def` is a direct, non-cloned, non-ZST `Baseline` value safe to share across
/// dominated uses without introducing JS object-identity aliasing.
fn is_cse_result_ty(table: &TypeTable, def: ValueDef) -> bool {
    def.carrier == Carrier::Baseline
        && !table.is_indirect(def.ty)
        && !table.needs_clone(def.ty)
        && !table.is_zst(def.ty)
}

fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn scrut_byte_width(table: &TypeTable, ty: TypeId) -> Option<u8> {
    match table.get(table.peeled(ty)).map(|d| &d.kind)? {
        TypeKind::Bool => Some(1),
        TypeKind::Char => Some(4),
        TypeKind::Integer { bits, .. } if matches!(bits, 8 | 16 | 32 | 64 | 128) => {
            Some((*bits / 8) as u8)
        }
        _ => None,
    }
}

fn canonical_scalar_bits(table: &TypeTable, ty: TypeId, bits: u128, bytes: u8) -> u128 {
    let masked = mask(bits, bytes);
    let peeled = table.peeled(ty);
    if let Some((_, width)) = table.int_info(peeled) {
        mask_bits(masked, width)
    } else if matches!(table.get(peeled).map(|d| &d.kind), Some(TypeKind::Bool)) {
        u128::from(masked != 0)
    } else {
        masked
    }
}

/// Exhaustive soundness check: returns `true` if `op` may mutate memory or observe a barrier that
/// invalidates cached loads in Table 2.
fn may_mutate_memory(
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
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_) => false,

        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellStore { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Host { .. }
        | OpKind::Zombie(_)
        | OpKind::SpillWrite { .. } => true,

        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => false,
            DropGlue::Direct { link_name, .. } => !is_read_only_callee(*link_name),
            DropGlue::Dynamic => true,
        },

        OpKind::Intrinsic { name, .. } => !interns
            .and_then(|i| i.str(*name))
            .is_some_and(is_readonly_intrinsic),

        OpKind::Call {
            callee,
            semantic,
            host,
            args,
            ..
        } => {
            if host.is_some() {
                return true;
            }
            match semantic {
                CallSemantic::Host
                | CallSemantic::RawJavaScript
                | CallSemantic::GlobalAllocator => true,
                CallSemantic::Standard(std_op) => {
                    if matches!(std_op, StandardOperation::StrLen) {
                        return false;
                    }
                    !semantic_ops::call_effects_entry(*std_op, Some(table), func, op.result, args)
                        .is_some_and(|eff| !eff.mutates)
                }
                CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
                    Callee::Nop => false,
                    Callee::Direct { link_name, .. } => !is_read_only_callee(*link_name),
                    Callee::Indirect { .. }
                    | Callee::Virtual { .. }
                    | Callee::Intrinsic { .. }
                    | Callee::Foreign { .. }
                    | Callee::Runtime { .. } => true,
                },
            }
        }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::analysis::{callgraph, effects};
    use crate::item::JsName;
    use crate::jir::interns::StrId;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{FuncBuilder, RAssertMessage};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeMeta, VariantDescriptor,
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
            is_primitive_enum: false,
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
            bits: 32,
            repr: IntRepr::Number,
        });
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: u32_js,
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                size: Some(1),
                align: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(BOOL),
        });
        table.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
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
                layout: LayoutFacts {
                    size: Some(if form == PointerForm::FatSlice { 8 } else { 4 }),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(1),
                    fields: holder_fields,
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
                cases: vec![(0, else_bb, Vec::new())],
                default: (then_bb, Vec::new()),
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
                cases: vec![(0, else_bb, Vec::new())],
                default: (then_bb, Vec::new()),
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
        for desc in make_table().descriptors() {
            interns.intern_type(desc.clone());
        }
        let table = &interns.types;
        let mut func = build_reloaded_slice_bounds_func();
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerMode::On,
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
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 9,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(10),
                    },
                    function: None,
                    args: vec![p],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
            b.terminate(e, RTerm::Goto(header, Vec::new()));

            let hdr_load = b.op(header, OpKind::Deref(p), U32, O);
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![(0, exit, Vec::new())],
                    default: (body, Vec::new()),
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
            b.terminate(body, RTerm::Goto(header, Vec::new()));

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
                    cases: vec![(0, right, Vec::new())],
                    default: (left, Vec::new()),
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
                    cases: vec![(0, outer_else, Vec::new())],
                    default: (outer_then, Vec::new()),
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
                    cases: vec![(0, inner_else, Vec::new())],
                    default: (inner_then, Vec::new()),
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
                RTerm::Goto(expected_target, vec![])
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
        for desc in make_table().descriptors() {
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
                    callee: Callee::Direct {
                        item: callee_item,
                        link_name,
                    },
                    function: None,
                    args: vec![p],
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
            kind: TypeKind::Float { bits: 64 },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(8),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
                    cases: vec![(0, not_lt_bb, Vec::new())],
                    default: (lt_bb, Vec::new()),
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
                    cases: vec![(0, nan_bb, Vec::new())],
                    default: (ge_bb, Vec::new()),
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
}
