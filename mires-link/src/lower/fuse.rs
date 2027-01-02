//! Out-of-SSA and expression fusion: the [`Plan`] for one JIR-R function.
//!
//! Three decisions are made here, in this order, and nothing in the function itself changes:
//!
//! 1. **Which values are spelled inline.** A value is inline when it is defined by an op, used
//!    exactly once, in the block that defines it, and every op between the definition and the use
//!    commutes with it — two expressions commute when one is `Const`, or both are `Read`
//!    ([`Purity`]). Substituting an expression into its use moves its evaluation later; nothing
//!    here ever moves one earlier, so commuting past intervening ops is the whole correctness
//!    argument. An op's purity is its own class joined with the purity of every operand it
//!    inlines, since those move with it.
//! 2. **Block arguments become assignments.** Every edge `(a, b)` whose target has parameters gets
//!    the parallel copy `params(b) = args(a → b)`, sequentialized: a copy whose target nothing else
//!    on the edge still reads goes first, and a cycle is broken through a temporary (`$c{n}`). A
//!    source spelled inline reads the names its expression mentions, so such a copy waits for
//!    those; if that would need a temporary the source is declared instead.
//! 3. **Names.** A value that defines a MIR local with a user name is called that (sanitized, kept
//!    out of the compiler's `$` and `_N` namespaces and the reserved words); subsequent values of
//!    that local get `$1`, `$2` suffixes; a value without a user name is `_N` after its MIR local
//!    when known and `$v{n}` otherwise; cells follow the same rule; every name is unique per
//!    function.
//!
//! The plan is deterministic: every map is a `BTreeMap`, every walk is in block and op order.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jsast::evaluation::OperandEvaluation;
use mires_marker_abi::host::HostIntrinsic;

use crate::jir::interns::Interns;
use crate::jir::origin::{OriginId, OriginTable};
use crate::jir::repr::{
    Carrier, CellId, Dominators, Func, FuncStage, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root,
    ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{
    AdtKind, EnumRepr, FieldIdx, FieldKey, IntRepr, IntWidth, PointerForm, SpecializedEnumRepr,
    TypeKind, TypeTable, VariantIdx, WireEnumRepr,
};
use crate::jsast;
use crate::opts::Opts;

use super::plan::{
    origin_opt, CopyOperand, EdgeCopy, EdgeKey, InvokePlan, Plan, RScrut, CALLER_LOCATION_NAME,
};

pub use mires_jir_ssa::repr::Purity;

/// Whether evaluating `a` and `b` in either order gives the same result.
pub fn commutes(a: Purity, b: Purity) -> bool {
    Purity::commutes(a, b)
}

/// The purity of one op's own work, its operands aside (a value name reads as `Const`: SSA
/// values are assigned once, and a block parameter only by the copies at a block's end).
///
/// Delegates to the centralized exhaustive [`mires_jir_ssa::repr::OpEffects`] classification.
pub fn op_purity(kind: &OpKind) -> Purity {
    kind.effects().purity()
}

fn is_scalar_int_to_byte_array_transmute(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<u32> {
    if table.is_indirect(from) || table.crosses_transparent_union(to) {
        return None;
    }
    let (_, bits) = table.int_info(from)?;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let TypeKind::Array { element, length } = table.get(to)?.kind else {
        return None;
    };
    if !(1..=8).contains(&length) || length * 8 != u64::from(bits) {
        return None;
    }
    // Check the unpeeled element descriptor so `UnsafeCell` / `Cell<u8>` / `MaybeUninit<u8>`
    // never match as a plain byte array.
    if !matches!(
        table.get(element).map(|d| &d.kind),
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        })
    ) {
        return None;
    }
    Some(length as u32)
}

fn is_zero_offset_transparent_deref_path(
    table: &TypeTable,
    base_ptr_ty: TypeId,
    path: &[Proj],
) -> bool {
    let [Proj::Deref, rest @ ..] = path else {
        return false;
    };
    let Some(mut cur_ty) = super::js::value::pointee_of(table, base_ptr_ty) else {
        return false;
    };
    for proj in rest {
        let Proj::Field { field, ty } = proj else {
            return false;
        };
        if table.is_zst(cur_ty) || table.is_zst(*ty) {
            return false;
        }
        let Some(tf) = table.get(cur_ty).and_then(|d| d.js.transparent) else {
            return false;
        };
        if tf.field.as_u32() != *field {
            return false;
        }
        if !table
            .field(cur_ty, None, FieldIdx(*field))
            .is_some_and(|f| f.key == FieldKey::Transparent && f.offset == 0)
        {
            return false;
        }
        cur_ty = *ty;
    }
    true
}

fn is_zero_offset_byte_arr_path(path: &[Proj], min_len: u32) -> bool {
    match path {
        [] => true,
        [Proj::ConstantIndex {
            offset: 0,
            from_end: false,
            ..
        }] => true,
        [Proj::Subslice {
            from: 0,
            to,
            from_end: false,
        }] => *to >= u64::from(min_len),
        _ => false,
    }
}

/// Like [`op_purity`], consulting `interns` and `table` to classify strictly pure sysroot runtime
/// helpers and scalar-int -> byte-array transmute intrinsics without loosening general intrinsics.
fn op_purity_with_ctx(
    func: &Func,
    op: &crate::jir::repr::Op,
    interns: &Interns,
    table: &TypeTable,
) -> Purity {
    let kind = &op.kind;
    if let OpKind::Call {
        semantic: semantic @ CallSemantic::Host(_),
        args,
        ..
    } = kind
    {
        if crate::analysis::effects::classify_pure_js_string_op(
            func, table, interns, semantic, args, op.result,
        )
        .is_some()
        {
            return Purity::Const;
        }
    }
    if let OpKind::Intrinsic {
        name, types, args, ..
    } = kind
    {
        if args.len() == 1
            && types.len() == 2
            && matches!(
                interns.str(*name),
                Some("transmute" | "transmute_unchecked")
            )
            && is_scalar_int_to_byte_array_transmute(table, types[0], types[1]).is_some()
        {
            return Purity::Read;
        }
    }
    if let OpKind::Binary {
        op:
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp,
        ty,
        ..
    } = kind
    {
        if matches!(
            table.get(table.peeled(*ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. })
        ) {
            return Purity::Read;
        }
    }
    op_purity_with_interns(kind, interns)
}

/// Like [`op_purity`], consulting `interns` to classify strictly pure sysroot runtime helpers
/// (such as `__mires_math_*` and scalar numeric casts in [`crate::rt_helper`]) as [`Purity::Const`].
fn op_purity_with_interns(kind: &OpKind, interns: &Interns) -> Purity {
    if let OpKind::Call {
        callee: RCallee::Runtime {
            member,
            sysroot: true,
        },
        semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
        ..
    } = kind
    {
        if interns
            .str(*member)
            .is_some_and(crate::rt_helper::is_pure_runtime_member)
        {
            return Purity::Const;
        }
    }
    op_purity(kind)
}

/// Exact location of a value read within a block, eliminating magic `ops.len()` / `ops.len() + 1`
/// sentinel offsets and correlated `conditional` / `edge` flags.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UseSite {
    /// Unconditional operand of the op at `index` in `block.all_ops()` (plain ops, or the
    /// protected op of an `RTerm::Invoke` at `plain_ops.len()`).
    Op(u32),
    /// Operand of an `OpKind::Assert` message at `index`, evaluated only when the assertion fails:
    /// nothing may be moved into it.
    AssertMsg(u32),
    /// Direct terminator operand (`Switch::scrut`, `Return(Some(v))`, `Throw(Some(v))`).
    Terminator,
    /// Block-argument copy on the outgoing CFG edge to `target` (runs after the terminator's
    /// scrutinee is evaluated).
    EdgeCopy(RBlockId),
}

impl UseSite {
    /// Returns the op index when this use sits inside an op (either plain or assert-message).
    const fn op_index(self) -> Option<usize> {
        match self {
            Self::Op(index) | Self::AssertMsg(index) => Some(index as usize),
            Self::Terminator | Self::EdgeCopy(_) => None,
        }
    }

    /// Exclusive upper bound into `block.plain_ops` of operations that run strictly before this
    /// use site.
    fn plain_ops_end(self, plain_len: usize) -> usize {
        match self {
            Self::Op(index) | Self::AssertMsg(index) => (index as usize).min(plain_len),
            Self::Terminator | Self::EdgeCopy(_) => plain_len,
        }
    }
}

/// Where a value is used: the block and its typed [`UseSite`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Use {
    block: RBlockId,
    site: UseSite,
}

/// Inline small-vector storage for a value's use list (most SSA values have 0 or 1 use).
#[derive(Clone, Default)]
enum ValueUses {
    #[default]
    Zero,
    One(Use),
    Many(Vec<Use>),
}

impl ValueUses {
    #[inline]
    fn push(&mut self, use_: Use) {
        match self {
            Self::Zero => *self = Self::One(use_),
            Self::One(first) => *self = Self::Many(vec![*first, use_]),
            Self::Many(list) => list.push(use_),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Use] {
        match self {
            Self::Zero => &[],
            Self::One(u) => std::slice::from_ref(u),
            Self::Many(list) => list.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Zero)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Zero => 0,
            Self::One(_) => 1,
            Self::Many(list) => list.len(),
        }
    }

    #[inline]
    fn iter(&self) -> std::slice::Iter<'_, Use> {
        self.as_slice().iter()
    }
}

/// Inline small-vector storage for a block's unique predecessor list (most blocks have 0-2 preds).
#[derive(Clone, Default)]
enum PredList {
    #[default]
    Zero,
    One(RBlockId),
    Two([RBlockId; 2]),
    Many(Vec<RBlockId>),
}

impl PredList {
    #[inline]
    fn push_unique(&mut self, pred: RBlockId) {
        match self {
            Self::Zero => *self = Self::One(pred),
            Self::One(a) => {
                if *a != pred {
                    *self = Self::Two([*a, pred]);
                }
            }
            Self::Two([a, b]) => {
                if *a != pred && *b != pred {
                    *self = Self::Many(vec![*a, *b, pred]);
                }
            }
            Self::Many(list) => {
                if !list.contains(&pred) {
                    list.push(pred);
                }
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[RBlockId] {
        match self {
            Self::Zero => &[],
            Self::One(a) => std::slice::from_ref(a),
            Self::Two(pair) => pair.as_slice(),
            Self::Many(list) => list.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Zero)
    }
}

/// Inline small-set storage for non-inline values read by a pending edge copy.
enum SmallReadSet {
    Empty,
    One(ValueId),
    Small(Vec<ValueId>),
    Large(HashSet<ValueId>),
}

impl SmallReadSet {
    #[inline]
    fn insert(&mut self, v: ValueId) {
        match self {
            Self::Empty => *self = Self::One(v),
            Self::One(first) => {
                if *first != v {
                    *self = Self::Small(vec![*first, v]);
                }
            }
            Self::Small(list) => {
                if !list.contains(&v) {
                    if list.len() >= 16 {
                        let mut set: HashSet<ValueId> = list.drain(..).collect();
                        set.insert(v);
                        *self = Self::Large(set);
                    } else {
                        list.push(v);
                    }
                }
            }
            Self::Large(set) => {
                set.insert(v);
            }
        }
    }

    #[inline]
    fn contains(&self, v: ValueId) -> bool {
        match self {
            Self::Empty => false,
            Self::One(first) => *first == v,
            Self::Small(list) => list.contains(&v),
            Self::Large(set) => set.contains(&v),
        }
    }

    #[inline]
    fn remove(&mut self, v: ValueId) -> bool {
        match self {
            Self::Empty => false,
            Self::One(first) => {
                if *first == v {
                    *self = Self::Empty;
                    true
                } else {
                    false
                }
            }
            Self::Small(list) => {
                if let Some(pos) = list.iter().position(|&x| x == v) {
                    list.swap_remove(pos);
                    true
                } else {
                    false
                }
            }
            Self::Large(set) => set.remove(&v),
        }
    }
}

/// Where a value is defined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Def {
    Param(RBlockId),
    Op(RBlockId, u32),
}

/// Indexed successor lookup on an `RTerm` in exact [`RTerm::for_each_succ`] order, avoiding any
/// per-block `Vec` allocation during RPO traversal.
#[inline]
fn term_succ_at(term: &RTerm, idx: usize) -> Option<RBlockId> {
    match term {
        RTerm::Goto(target) => (idx == 0).then_some(target.block),
        RTerm::Invoke { normal, unwind, .. } => match idx {
            0 => Some(normal.block),
            1 => Some(unwind.block),
            _ => None,
        },
        RTerm::Switch { cases, default, .. } => {
            if idx < cases.len() {
                Some(cases[idx].target.block)
            } else if idx == cases.len() {
                Some(default.block)
            } else {
                None
            }
        }
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => None,
    }
}

/// Computes the exact reverse postorder matching [`Dominators::of`] without constructing
/// per-block successor/predecessor vectors or running iterative dominator refinement.
fn compute_rpo(func: &Func) -> Vec<RBlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![RBlockId(0)];
    }
    let mut visited = vec![false; n];
    let mut rpo = Vec::with_capacity(n);
    let mut stack: Vec<(RBlockId, usize)> = Vec::with_capacity(n.min(64));
    visited[0] = true;
    stack.push((RBlockId(0), 0));
    while let Some((block, next)) = stack.last_mut() {
        let b = *block;
        let idx = *next;
        if let Some(successor) = term_succ_at(&func.blocks[b].term, idx) {
            *next = idx + 1;
            let s_idx = successor.0 as usize;
            if s_idx < n && !visited[s_idx] {
                visited[s_idx] = true;
                stack.push((successor, 0));
            }
        } else {
            rpo.push(b);
            stack.pop();
        }
    }
    rpo.reverse();
    rpo
}

/// Computes the plan of a verified function with default [`FusePolicy`].
///
/// `origins` names the values after the MIR locals they came from (`None`: numbered names);
/// `opts.link.names` picks readable or mangled names.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "stage-bound default-policy entrypoint used by tests and probes"
    )
)]
pub fn plan<S: FuncStage>(
    func: &VerifiedFunc<S>,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
    opts: &Opts,
) -> Plan {
    plan_inner(
        func.as_func(),
        origins,
        table,
        interns,
        opts,
        FusePolicy::default(),
    )
}

/// Like [`plan`], honoring an explicit [`FusePolicy`] (`StrWireRepr` + `Utf16StrPlan` bare slice
/// carrier policy).
pub fn plan_with_policy<S: FuncStage>(
    func: &VerifiedFunc<S>,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
    opts: &Opts,
    policy: FusePolicy<'_>,
) -> Plan {
    plan_inner(func.as_func(), origins, table, interns, opts, policy)
}

/// Computes the plan of an unverified raw [`Func`] (scratch/test fixtures only).
pub fn plan_raw(
    func: &Func,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
    opts: &Opts,
) -> Plan {
    plan_inner(func, origins, table, interns, opts, FusePolicy::default())
}

fn plan_inner(
    func: &Func,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
    opts: &Opts,
    policy: FusePolicy<'_>,
) -> Plan {
    let scan = FuncScan::scan(func);
    let inline = Inliner::run(&scan, table, interns, opts, policy);
    let mut namer = NameAllocator::new(&scan, origins, table, interns, inline);
    namer.assign_value_and_cell_names();
    if scan.features.has_edge_args() {
        namer.sequence_edge_copies();
    }
    namer.name_invokes();
    if scan.features.has_switch() {
        namer.analyze_scrutinees();
    }
    if opts.is_optimized() && table.err_box_ctor().is_some() {
        namer.detect_reuse_err();
    }
    namer.finish()
}

/// Fast O(1) lookup from `OriginId` to the first MIR local index sharing that origin.
enum OriginLocalLookup {
    Linear,
    Empty,
    Dense(Vec<u32>),
    Sparse(HashMap<OriginId, usize>),
}

/// Parses exact `format!("_{index}")` spellings (`"_0"`, `"_1"`, ..., rejecting leading zeros
/// like `"_01"`), matching the numbered MIR-local reservation table without allocating strings.
fn parse_underscore_index(name: &str) -> Option<usize> {
    let bytes = name.strip_prefix('_')?.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    let mut val = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(usize::from(b - b'0'))?;
    }
    Some(val)
}

fn format_usize_digits(buf: &mut [u8; 20], mut n: usize) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    std::str::from_utf8(&buf[i..]).expect("ASCII decimal digits")
}

fn prefixed_usize(prefix: &str, n: usize) -> String {
    let mut buf = [0u8; 20];
    let digits = format_usize_digits(&mut buf, n);
    let mut s = String::with_capacity(prefix.len() + digits.len());
    s.push_str(prefix);
    s.push_str(digits);
    s
}

fn suffixed_u32(base: &str, n: u32) -> String {
    let mut buf = [0u8; 20];
    let digits = format_usize_digits(&mut buf, n as usize);
    let mut s = String::with_capacity(base.len() + 1 + digits.len());
    s.push_str(base);
    s.push('$');
    s.push_str(digits);
    s
}

fn prefixed_local_suffixed(local: usize, suffix: u32) -> String {
    let mut buf1 = [0u8; 20];
    let mut buf2 = [0u8; 20];
    let d1 = format_usize_digits(&mut buf1, local);
    let d2 = format_usize_digits(&mut buf2, suffix as usize);
    let mut s = String::with_capacity(1 + d1.len() + 1 + d2.len());
    s.push('_');
    s.push_str(d1);
    s.push('$');
    s.push_str(d2);
    s
}

// ---------------------------------------------------------------------------------------------
// Phase 1: FuncScan — single linear scan over `func` producing immutable CFG/def-use indices
// ---------------------------------------------------------------------------------------------

/// Compact bitmask of function-level features discovered during [`FuncScan::scan`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FuncFeatures(u8);

impl FuncFeatures {
    const INVOKE: u8 = 1 << 0;
    const HOST_CALL: u8 = 1 << 1;
    const EXTERN_HOST: u8 = 1 << 2;
    const EDGE_ARGS: u8 = 1 << 3;
    const SWITCH: u8 = 1 << 4;
    const CELL_ALLOC: u8 = 1 << 5;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has_invoke(self) -> bool {
        (self.0 & Self::INVOKE) != 0
    }

    #[inline]
    const fn has_host_call(self) -> bool {
        (self.0 & Self::HOST_CALL) != 0
    }

    #[inline]
    const fn has_extern_host(self) -> bool {
        (self.0 & Self::EXTERN_HOST) != 0
    }

    #[inline]
    const fn has_edge_args(self) -> bool {
        (self.0 & Self::EDGE_ARGS) != 0
    }

    #[inline]
    const fn has_switch(self) -> bool {
        (self.0 & Self::SWITCH) != 0
    }

    #[inline]
    const fn has_cell_alloc(self) -> bool {
        (self.0 & Self::CELL_ALLOC) != 0
    }
}

/// Phase 1 output: immutable def/use/predecessor tables and feature flags collected in one linear
/// scan of `func`.
struct FuncScan<'a> {
    func: &'a Func,
    features: FuncFeatures,
    /// `(result, base)` pairs for `OpKind::Discriminant(base)` ops with a result.
    discriminants: Vec<(ValueId, ValueId)>,
    defs: Vec<Option<Def>>,
    uses: Vec<ValueUses>,
    /// Unique predecessors of each block, in block order.
    preds: Vec<PredList>,
}

impl<'a> FuncScan<'a> {
    fn scan(func: &'a Func) -> Self {
        let n = func.values.len();
        let mut features = FuncFeatures::default();
        let mut discriminants = Vec::new();
        let mut defs: Vec<Option<Def>> = vec![None; n];
        let mut uses: Vec<ValueUses> = vec![ValueUses::Zero; n];
        let mut preds: Vec<PredList> = vec![PredList::Zero; func.blocks.len()];

        for (block_id, block) in func.blocks.iter_enumerated() {
            for param in &block.params {
                if let Some(slot) = defs.get_mut(param.0 as usize) {
                    *slot = Some(Def::Param(block_id));
                }
            }
            for (index, op) in block.all_ops().enumerate() {
                let idx_u32 = index as u32;
                if let Some(result) = op.result {
                    if let Some(slot) = defs.get_mut(result.0 as usize) {
                        *slot = Some(Def::Op(block_id, idx_u32));
                    }
                }
                let plain = Use {
                    block: block_id,
                    site: UseSite::Op(idx_u32),
                };
                match &op.kind {
                    OpKind::Assert { cond, msg, .. } => {
                        // The condition is evaluated unconditionally; the message operands only
                        // when the assertion fails.
                        if let Some(slot) = uses.get_mut(cond.0 as usize) {
                            slot.push(plain);
                        }
                        let conditional = Use {
                            block: block_id,
                            site: UseSite::AssertMsg(idx_u32),
                        };
                        msg.for_each_use(|v| {
                            if let Some(slot) = uses.get_mut(v.0 as usize) {
                                slot.push(conditional);
                            }
                        });
                    }
                    kind => {
                        match kind {
                            OpKind::Call {
                                semantic: CallSemantic::Host(payload),
                                ..
                            } => {
                                features.set(FuncFeatures::HOST_CALL);
                                if matches!(payload, HostPayload::Extern(_)) {
                                    features.set(FuncFeatures::EXTERN_HOST);
                                }
                            }
                            OpKind::Host {
                                payload: HostPayload::Extern(_),
                                ..
                            } => {
                                features.set(FuncFeatures::EXTERN_HOST);
                            }
                            OpKind::CellAlloc(_) => {
                                features.set(FuncFeatures::CELL_ALLOC);
                            }
                            OpKind::Discriminant(base) => {
                                if let Some(result) = op.result {
                                    discriminants.push((result, *base));
                                }
                            }
                            _ => {}
                        }
                        kind.for_each_use(|v| {
                            if let Some(slot) = uses.get_mut(v.0 as usize) {
                                slot.push(plain);
                            }
                        });
                    }
                }
            }
            scan_block_term(block_id, &block.term, &mut features, &mut uses, &mut preds);
        }

        Self {
            func,
            features,
            discriminants,
            defs,
            uses,
            preds,
        }
    }
}

fn scan_block_term(
    block_id: RBlockId,
    term: &RTerm,
    features: &mut FuncFeatures,
    uses: &mut [ValueUses],
    preds: &mut [PredList],
) {
    let terminator = Use {
        block: block_id,
        site: UseSite::Terminator,
    };
    match term {
        RTerm::Goto(target) => {
            if let Some(list) = preds.get_mut(target.block.0 as usize) {
                list.push_unique(block_id);
            }
            if !target.args.is_empty() {
                features.set(FuncFeatures::EDGE_ARGS);
                let edge_use = Use {
                    block: block_id,
                    site: UseSite::EdgeCopy(target.block),
                };
                for v in &target.args {
                    if let Some(slot) = uses.get_mut(v.0 as usize) {
                        slot.push(edge_use);
                    }
                }
            }
        }
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            features.set(FuncFeatures::SWITCH);
            if let Some(slot) = uses.get_mut(scrut.0 as usize) {
                slot.push(terminator);
            }
            let mut any_args = !default.args.is_empty();
            for case in cases {
                if let Some(list) = preds.get_mut(case.target.block.0 as usize) {
                    list.push_unique(block_id);
                }
                if !case.target.args.is_empty() {
                    any_args = true;
                }
            }
            if let Some(list) = preds.get_mut(default.block.0 as usize) {
                list.push_unique(block_id);
            }
            if any_args {
                features.set(FuncFeatures::EDGE_ARGS);
                // Deduplicate only edges with identical `(target, args)`: parallel edges
                // to the same target with different arguments need distinct copy runs and
                // must each record their argument uses.
                let mut seen_small: Vec<(RBlockId, &[ValueId])> = Vec::new();
                let mut seen_large: Option<HashSet<(RBlockId, &[ValueId])>> = None;
                for (target, args) in cases
                    .iter()
                    .map(|case| (case.target.block, case.target.args.as_slice()))
                    .chain(std::iter::once((default.block, default.args.as_slice())))
                {
                    if args.is_empty() {
                        continue;
                    }
                    let key = (target, args);
                    let is_new = if let Some(ref mut set) = seen_large {
                        set.insert(key)
                    } else if seen_small.contains(&key) {
                        false
                    } else if seen_small.len() >= 16 {
                        let mut set: HashSet<(RBlockId, &[ValueId])> =
                            seen_small.drain(..).collect();
                        let inserted = set.insert(key);
                        seen_large = Some(set);
                        inserted
                    } else {
                        seen_small.push(key);
                        true
                    };
                    if !is_new {
                        continue;
                    }
                    let edge_use = Use {
                        block: block_id,
                        site: UseSite::EdgeCopy(target),
                    };
                    for v in args {
                        if let Some(slot) = uses.get_mut(v.0 as usize) {
                            slot.push(edge_use);
                        }
                    }
                }
            }
        }
        RTerm::Invoke { normal, unwind, .. } => {
            features.set(FuncFeatures::INVOKE);
            for edge in [normal, unwind] {
                if let Some(list) = preds.get_mut(edge.block.0 as usize) {
                    list.push_unique(block_id);
                }
                if !edge.args.is_empty() {
                    features.set(FuncFeatures::EDGE_ARGS);
                    let edge_use = Use {
                        block: block_id,
                        site: UseSite::EdgeCopy(edge.block),
                    };
                    for v in &edge.args {
                        if let Some(slot) = uses.get_mut(v.0 as usize) {
                            slot.push(edge_use);
                        }
                    }
                }
            }
        }
        RTerm::Return(v) | RTerm::Throw(v) => {
            if let Some(v) = v {
                if let Some(slot) = uses.get_mut(v.0 as usize) {
                    slot.push(terminator);
                }
            }
        }
        RTerm::Unreachable => {}
    }
}

// ---------------------------------------------------------------------------------------------
// Phase 2: Inliner -> InlineResult — fusion, physical slices, host pinning, fresh cell allocs
// ---------------------------------------------------------------------------------------------

/// Whether whole-program `Utf16StrPlan` keeps `&[u16]` / `Box<[u16]>` / `Rc<[u16]>` as bare JS
/// strings instead of splitting them into 3-lane physical slices.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SliceCarrierPolicy {
    #[default]
    Standard,
    Utf16StrBare,
}

impl SliceCarrierPolicy {
    #[must_use]
    pub const fn from_utf16_str(enabled: bool) -> Self {
        if enabled {
            Self::Utf16StrBare
        } else {
            Self::Standard
        }
    }
}

/// Controls whether [`Plan::physical_slots`] expands beyond `PtrToPtr` casts of loop-carried
/// physical slices to plain 2-lane World-1 `PointerForm::Slot` offsets, indexed views,
/// plain field/cell views, and loop-carried / `Option<&T>` pointer parameters.
#[derive(Clone, Copy, Debug, Default)]
pub enum SlotScalarPolicy<'a> {
    /// Only admit same-element `PtrToPtr` casts from a `physical_slice` (conservative default
    /// for standalone `plan`/`plan_raw` callers without whole-program plans, and whenever World-2
    /// linear pointers are active without a resolved per-function [`FnPtrWorld`]).
    #[default]
    SliceCastOnly,
    /// Expand 2-lane `physical_slots` for plain World-1 non-scaled slots.
    Expanded {
        byte_views: crate::analysis::byte_views::ByteViewPlan,
        soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
        pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
        flat_fields: Option<&'a crate::plan::flat_fields::FlatFieldsPlan>,
        flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
        heap: Option<&'a crate::analysis::heap::HeapPlan>,
        ptr_world: Option<&'a crate::analysis::ptr_world::FnPtrWorld>,
    },
}

/// String and slice carrier policy controlling expression fusion and slice/slot physicalization.
#[derive(Clone, Copy, Debug, Default)]
pub struct FusePolicy<'a> {
    pub str_repr: super::StrWireRepr,
    pub slice_policy: SliceCarrierPolicy,
    pub slot_policy: SlotScalarPolicy<'a>,
}

impl<'a> FusePolicy<'a> {
    #[must_use]
    pub fn from_input<'b>(
        input: &super::LowerInput<'b>,
        fn_ptr_world: Option<&'a crate::analysis::ptr_world::FnPtrWorld>,
    ) -> Self
    where
        'b: 'a,
    {
        let world2_active = input.plans.heap.world2_mode()
            != crate::analysis::heap::World2Mode::Off
            || input
                .plans
                .ptr_world()
                .is_some_and(|pw| pw.any_world2_linear);
        let slot_policy = if world2_active && fn_ptr_world.is_none() {
            SlotScalarPolicy::SliceCastOnly
        } else {
            SlotScalarPolicy::Expanded {
                byte_views: input.plans.byte_views,
                soa: input.plans.soa,
                pod_flat: input.plans.pod_flat,
                flat_fields: input.plans.flat_fields,
                flat_i64_array: input.plans.flat_i64_array,
                heap: Some(input.plans.heap),
                ptr_world: if world2_active { fn_ptr_world } else { None },
            }
        };
        Self {
            str_repr: input.str_repr,
            slice_policy: SliceCarrierPolicy::from_utf16_str(input.plans.utf16_str_enabled()),
            slot_policy,
        }
    }
}

/// Provenance classification for a plain 2-lane World-1 `PointerForm::Slot` candidate.
///
/// Ordered `None < FieldOrCell < Numeric`:
/// - `Numeric`: guaranteed to hold a numeric-offset `{ $b: buf, $o: number }` slot safe for
///   `BinaryOp::Offset`, `Deref`, `StoreThrough`, `Copy`/`Move`, `Cast(Subtype | PtrToPtr)`,
///   `BorrowView`/`RawView([Proj::Deref, ..])`, and no-op `Drop`.
/// - `FieldOrCell`: guaranteed to hold a plain non-offset 2-property `{ $b: obj, $o: key }` or
///   `{ $b: cell, $o: 0 }` slot (never a prefix/window/union/SoA/PodFlat/FlatFields/transparent/
///   `__proto__` slot). Strictly forbids `BinaryOp::Offset` and `Cast(PtrToPtr)` so string-keyed
///   slots never reach numeric pointer arithmetic or drop field address metadata (`$bo`/`$ps`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum SlotProvenance {
    #[default]
    None,
    FieldOrCell,
    Numeric,
}

impl SlotProvenance {
    #[inline]
    const fn is_some(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    const fn is_numeric(self) -> bool {
        matches!(self, Self::Numeric)
    }

    #[inline]
    const fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Numeric, Self::Numeric) => Self::Numeric,
            (Self::FieldOrCell | Self::Numeric, Self::FieldOrCell)
            | (Self::FieldOrCell, Self::Numeric) => Self::FieldOrCell,
            (Self::None, _) | (_, Self::None) => Self::None,
        }
    }
}

/// Structural classification of an op defining a plain 2-lane slot candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlainSlotOp {
    None,
    SeedNumeric,
    SeedFieldOrCell,
    Propagate(ValueId),
    RequireNumeric(ValueId),
    OffsetFrom(ValueId),
}

/// Reusable stamp-indexed memo table for undecided `bound`/`value_bound` commutativity queries
/// (allocated lazily on first non-adjacent commutativity check).
#[derive(Default)]
struct BoundMemo {
    stamp: Vec<u32>,
    val: Vec<Purity>,
    epoch: u32,
}

impl BoundMemo {
    fn next_epoch(&mut self, n_vals: usize) -> u32 {
        if self.stamp.is_empty() {
            self.stamp.resize(n_vals, 0);
            self.val.resize(n_vals, Purity::Const);
        } else if self.epoch >= u32::MAX - 2 {
            self.stamp.fill(0);
            self.epoch = 0;
        }
        let epoch = self.epoch;
        self.epoch += 2;
        epoch
    }
}

/// Phase 2 output consumed by Phase 3 ([`NameAllocator`]).
///
/// All Phase 2 scratch tables (`purity`, `bound_memo`, `copy_multi_mention`) are dropped before
/// naming begins.
struct InlineResult {
    inline_bits: Vec<bool>,
    physical_slices: BTreeSet<ValueId>,
    physical_slots: BTreeSet<ValueId>,
    fresh_allocs: BTreeSet<(RBlockId, u32)>,
}

/// Phase 2 working state: expression fusion, physical slice selection, and host-env pinning.
struct Inliner<'a> {
    scan: &'a FuncScan<'a>,
    table: &'a TypeTable,
    interns: &'a Interns,
    policy: FusePolicy<'a>,
    /// The effective purity of each op result (own class joined with its inline operands').
    purity: Vec<Option<Purity>>,
    /// O(1) mirror of `Plan::inline` indexed by `ValueId`.
    inline_bits: Vec<bool>,
    bound_memo: BoundMemo,
    /// Memoized multi-mention check for `OpKind::Copy` cloning by result `TypeId`.
    copy_multi_mention: HashMap<TypeId, bool>,
    physical_slices: BTreeSet<ValueId>,
    physical_slots: BTreeSet<ValueId>,
}

impl<'a> Inliner<'a> {
    fn run(
        scan: &'a FuncScan<'a>,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &Opts,
        policy: FusePolicy<'a>,
    ) -> InlineResult {
        let n = scan.func.values.len();
        let mut inliner = Self {
            scan,
            table,
            interns,
            policy,
            purity: vec![None; n],
            inline_bits: vec![false; n],
            bound_memo: BoundMemo::default(),
            copy_multi_mention: HashMap::new(),
            physical_slices: BTreeSet::new(),
            physical_slots: BTreeSet::new(),
        };
        // Materialize operands before the protected operation. Fusion must not move
        // an earlier effect or property read inside a different exception boundary.
        if !scan.features.has_invoke() {
            let rpo = compute_rpo(scan.func);
            inliner.decide_inline(&rpo);
            let mut doms: Option<Dominators> = None;
            if scan.features.has_edge_args() && inliner.has_potential_slice_param() {
                let d = Dominators::of(scan.func);
                inliner.physicalize_slices(&d);
                doms = Some(d);
            }
            if matches!(
                inliner.policy.slot_policy,
                SlotScalarPolicy::Expanded { .. }
            ) {
                inliner.physicalize_slots(&rpo, doms.as_ref());
            }
        } else {
            inliner.inline_adjacent_place_views();
            if opts.is_optimized() {
                let rpo = compute_rpo(scan.func);
                inliner.decide_inline(&rpo);
                if matches!(
                    inliner.policy.slot_policy,
                    SlotScalarPolicy::Expanded { .. }
                ) {
                    inliner.physicalize_slots(&rpo, None);
                }
            }
        }
        if scan.features.has_host_call() {
            inliner.pin_host_environments();
        }
        let fresh_allocs = if !scan.func.cells.is_empty() && scan.features.has_cell_alloc() {
            fresh_cell_allocs(scan.func, table)
        } else {
            BTreeSet::new()
        };
        InlineResult {
            inline_bits: inliner.inline_bits,
            physical_slices: inliner.physical_slices,
            physical_slots: inliner.physical_slots,
            fresh_allocs,
        }
    }

    #[inline]
    fn is_slice_value(&self, v: ValueId) -> bool {
        self.scan.func.ty(v).is_some_and(|ty| {
            if self.policy.str_repr.is_js_string()
                && super::js::value::is_const_str_ptr(self.table, ty)
            {
                return false;
            }
            if self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                && (crate::analysis::utf16_str::is_utf16_str_slice_carrier(self.table, ty)
                    || crate::analysis::utf16_str::is_u16_mut_slice_ref(self.table, ty)
                    || crate::analysis::utf16_str::is_u16_slice_ty(self.table, ty))
            {
                return false;
            }
            self.table.pointer_form(ty) == Some(PointerForm::FatSlice)
                || matches!(
                    self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Slice(_))
                )
        })
    }

    #[inline]
    fn is_physical_slice_candidate(&self, v: ValueId) -> bool {
        self.is_slice_value(v)
            && !matches!(self.scan.defs[v.0 as usize], Some(Def::Param(RBlockId(0))))
    }

    /// Cheap pre-check before computing [`Dominators::of`] for [`Self::physicalize_slices`].
    fn has_potential_slice_param(&self) -> bool {
        for (block_id, block) in self.scan.func.blocks.iter_enumerated() {
            if block.params.is_empty() || self.scan.preds[block_id.0 as usize].is_empty() {
                continue;
            }
            if block.params.iter().any(|&param| self.is_slice_value(param)) {
                return true;
            }
        }
        false
    }

    /// Selects fat-slice values that can stay as three scalar JavaScript lanes.
    ///
    /// This is deliberately narrower than general escape analysis. A slice may cross loop and
    /// merge edges and may be inspected for its length or pointee, but any call, return, cast, or
    /// borrow of the pointer value itself keeps the canonical record. Direct-call slice ABI
    /// parameters are handled separately by the ABI lowerer. The set is closed over copies and
    /// block edges, so a record is rebuilt at a real boundary, never by accident in the middle of
    /// a physical chain.
    fn physicalize_slices(&mut self, doms: &Dominators) {
        let func = self.scan.func;
        let n_vals = func.values.len();
        let n_blocks = func.blocks.len();
        // Only loop-carried slices are selected. Scalarizing every short-lived local slice is
        // allocation-neutral and usually byte-negative; a back edge is where the same record
        // would otherwise be rebuilt once per iteration.
        let mut cand_bits = vec![false; n_vals];
        let mut cand_count = 0usize;
        let mut work = Vec::new();
        let mut headers = Vec::new();
        let mut loop_block_bits = vec![false; n_blocks];
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block.params.is_empty() || self.scan.preds[block_id.0 as usize].is_empty() {
                continue;
            }
            for (position, &param) in block.params.iter().enumerate() {
                if !self.is_physical_slice_candidate(param) {
                    continue;
                }
                let mut carried = false;
                for &pred_id in self.scan.preds[block_id.0 as usize].as_slice() {
                    if !doms.dominates(block_id, pred_id) {
                        continue;
                    }
                    func.blocks[pred_id].term.for_each_target(|target| {
                        if target.block == block_id
                            && target.args.get(position).is_some_and(|arg| *arg != param)
                        {
                            carried = true;
                        }
                    });
                    if carried {
                        break;
                    }
                }
                let p_idx = param.0 as usize;
                if carried && !cand_bits[p_idx] {
                    cand_bits[p_idx] = true;
                    cand_count += 1;
                    if !loop_block_bits[block_id.0 as usize] {
                        loop_block_bits[block_id.0 as usize] = true;
                        headers.push(block_id);
                    }
                    work.push(param);
                }
            }
        }
        if cand_count == 0 {
            return;
        }
        let mut loop_work = Vec::new();
        for &header in &headers {
            for &pred in self.scan.preds[header.0 as usize].as_slice() {
                if doms.dominates(header, pred) {
                    loop_work.push((header, pred));
                }
            }
        }
        let mut seen_loop_blocks: HashSet<(RBlockId, RBlockId)> = HashSet::new();
        while let Some((header, block)) = loop_work.pop() {
            if !doms.dominates(header, block) || !seen_loop_blocks.insert((header, block)) {
                continue;
            }
            loop_block_bits[block.0 as usize] = true;
            for &pred in self.scan.preds[block.0 as usize].as_slice() {
                loop_work.push((header, pred));
            }
        }
        // A short-lived slice created inside the natural loop is just as hot as its carried
        // remainder. Start it physical too; the legality closure below drops any real escape.
        for (block_id, block) in func.blocks.iter_enumerated() {
            if !loop_block_bits[block_id.0 as usize] {
                continue;
            }
            for op in block.all_ops() {
                let Some(result) = op
                    .result
                    .filter(|result| self.is_physical_slice_candidate(*result))
                    .filter(|result| !self.scan.uses[result.0 as usize].is_empty())
                else {
                    continue;
                };
                let r_idx = result.0 as usize;
                if !matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                ) && !cand_bits[r_idx]
                {
                    cand_bits[r_idx] = true;
                    cand_count += 1;
                    work.push(result);
                }
            }
        }
        // Follow only the loop-local physical chain: copies/moves and sub-slices derived from a
        // carried value. The preheader's initial value is decomposed once on its incoming edge.
        let related_source = |kind: &OpKind| match kind {
            OpKind::Copy(source) | OpKind::Move(source) | OpKind::Deref(source) => Some(*source),
            OpKind::SliceView { ptr, .. } if self.is_slice_value(*ptr) => Some(*ptr),
            _ => None,
        };
        while let Some(value) = work.pop() {
            for use_ in self.scan.uses[value.0 as usize].as_slice() {
                let block = &func.blocks[use_.block];
                match use_.site {
                    UseSite::EdgeCopy(target) => {
                        block.term.for_each_target(|edge| {
                            if edge.block != target {
                                return;
                            }
                            for (&param, &arg) in func.blocks[target].params.iter().zip(&edge.args)
                            {
                                let p_idx = param.0 as usize;
                                if arg == value
                                    && !cand_bits[p_idx]
                                    && self.is_physical_slice_candidate(param)
                                {
                                    cand_bits[p_idx] = true;
                                    cand_count += 1;
                                    work.push(param);
                                }
                            }
                        });
                    }
                    UseSite::Op(pos) | UseSite::AssertMsg(pos)
                        if loop_block_bits[use_.block.0 as usize] =>
                    {
                        if let Some(op) = block.op(pos as usize) {
                            if let Some(result) =
                                op.result.filter(|r| self.is_physical_slice_candidate(*r))
                            {
                                let r_idx = result.0 as usize;
                                if !cand_bits[r_idx] && related_source(&op.kind) == Some(value) {
                                    cand_bits[r_idx] = true;
                                    cand_count += 1;
                                    work.push(result);
                                }
                            }
                        }
                    }
                    UseSite::Op(_) | UseSite::AssertMsg(_) | UseSite::Terminator => {}
                }
            }
            match self.scan.defs[value.0 as usize] {
                Some(Def::Op(def_block, def_index)) if loop_block_bits[def_block.0 as usize] => {
                    if let Some(op) = func.blocks[def_block].op(def_index as usize) {
                        if self.is_slice_value(value) {
                            if let Some(source) = related_source(&op.kind) {
                                let s_idx = source.0 as usize;
                                if !cand_bits[s_idx] && self.is_physical_slice_candidate(source) {
                                    cand_bits[s_idx] = true;
                                    cand_count += 1;
                                    work.push(source);
                                }
                            }
                        }
                    }
                }
                Some(Def::Param(target)) => {
                    let params = &func.blocks[target].params;
                    if let Some(position) = params.iter().position(|param| *param == value) {
                        for &pred_id in self.scan.preds[target.0 as usize].as_slice() {
                            if !doms.dominates(target, pred_id) {
                                continue;
                            }
                            func.blocks[pred_id].term.for_each_target(|edge| {
                                if edge.block == target {
                                    if let Some(&arg) = edge.args.get(position) {
                                        let a_idx = arg.0 as usize;
                                        if !cand_bits[a_idx]
                                            && self.is_physical_slice_candidate(arg)
                                        {
                                            cand_bits[a_idx] = true;
                                            cand_count += 1;
                                            work.push(arg);
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        self.prune_and_finalize_physical_slices(doms, cand_bits, cand_count);
    }

    fn prune_and_finalize_physical_slices(
        &mut self,
        doms: &Dominators,
        mut cand_bits: Vec<bool>,
        mut cand_count: usize,
    ) {
        let func = self.scan.func;
        let mut refused: Vec<ValueId> = Vec::new();
        loop {
            refused.clear();
            for (block_id, block) in func.blocks.iter_enumerated() {
                for op in block.all_ops() {
                    op.kind.for_each_use(|used| {
                        if cand_bits[used.0 as usize]
                            && !slice_use_allowed(&op.kind, used, op.result, &cand_bits)
                        {
                            refused.push(used);
                        }
                    });
                }
                block.term.for_each_target(|edge| {
                    let target = edge.block;
                    for (&param, &arg) in func.blocks[target].params.iter().zip(&edge.args) {
                        // A physical value flowing out to a canonical parameter is a real escape
                        // and is materialized on the edge. A physical parameter may receive a
                        // canonical preheader value, which is decomposed once there.
                        if cand_bits[param.0 as usize]
                            && !cand_bits[arg.0 as usize]
                            && doms.dominates(target, block_id)
                        {
                            refused.push(param);
                        }
                    }
                });
                match &block.term {
                    RTerm::Switch { scrut, .. }
                    | RTerm::Return(Some(scrut))
                    | RTerm::Throw(Some(scrut))
                        if cand_bits[scrut.0 as usize] =>
                    {
                        refused.push(*scrut);
                    }
                    _ => {}
                }
            }
            let mut removed_any = false;
            for v in &refused {
                let idx = v.0 as usize;
                if cand_bits[idx] {
                    cand_bits[idx] = false;
                    cand_count -= 1;
                    removed_any = true;
                }
            }
            if !removed_any || cand_count == 0 {
                break;
            }
        }
        if cand_count == 0 {
            return;
        }
        // A slice-to-element cast is the common bridge from a loop-carried fat slice to indexed
        // loads. Keep that compiler-internal thin pointer in two lanes when every use only walks
        // or projects it. Calls, stores, control-flow edges, and abrupt exits remain canonical.
        let mut slots = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                let OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v,
                    from,
                    to,
                } = &op.kind
                else {
                    continue;
                };
                let Some(result) = op.result else { continue };
                if !cand_bits[v.0 as usize]
                    || self.table.pointer_form(*to) != Some(PointerForm::Slot)
                {
                    continue;
                }
                // Only admit plain 2-lane slice-to-element casts (`*const/mut [E] -> *const/mut E`).
                // Fixed-size array casts (`*mut [u8] -> *mut [u8; 4]`) require a 3-lane window slot
                // carrying `$w`, and cross-type casts (`*const [u8] -> *const u32`) require scaling
                // metadata (`$s`/`$es`), both of which 2-lane `physical_slots` cannot carry.
                if !same_elem_slice_to_slot(self.table, *from, *to) {
                    continue;
                }
                if let SlotScalarPolicy::Expanded {
                    ptr_world: Some(pw),
                    ..
                } = self.policy.slot_policy
                {
                    let world = pw.summary_of(result).world;
                    if world.is_world2_linear() || world.needs_w2_guard() {
                        continue;
                    }
                }
                let uses = self.scan.uses[result.0 as usize].as_slice();
                let legal_uses = !uses.is_empty()
                    && uses.iter().all(|use_| {
                        use_.site
                            .op_index()
                            .and_then(|pos| func.blocks[use_.block].op(pos))
                            .is_some_and(|user| {
                                self.slot_use_allowed(
                                    &user.kind,
                                    result,
                                    user.result,
                                    SlotProvenance::Numeric,
                                    &[],
                                )
                            })
                    });
                if legal_uses {
                    slots.insert(result);
                }
            }
        }
        let mut candidates = BTreeSet::new();
        for (idx, &is_cand) in cand_bits.iter().enumerate() {
            if is_cand {
                let value = ValueId(idx as u32);
                self.unmark_inline(value);
                candidates.insert(value);
            }
        }
        for &value in &slots {
            self.unmark_inline(value);
        }
        self.physical_slices = candidates;
        self.physical_slots = slots;
    }

    // -- physical slots -----------------------------------------------------------------------

    fn func_has_i64_array(&self) -> bool {
        let is_w64_array = |ty: TypeId| {
            matches!(
                self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Array { element, .. })
                    if matches!(
                        self.table.get(self.table.peeled(*element)).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            width: IntWidth::W64,
                            ..
                        })
                    )
            )
        };
        self.scan.func.cells.iter().any(|c| is_w64_array(c.ty))
            || self.scan.func.values.iter().any(|v| is_w64_array(v.ty))
    }

    fn is_plain_physical_slot_ty(&self, ty: TypeId, has_i64_array: bool) -> bool {
        let SlotScalarPolicy::Expanded {
            byte_views,
            soa,
            pod_flat,
            flat_i64_array,
            ..
        } = self.policy.slot_policy
        else {
            return false;
        };
        if self.table.pointer_form(ty) != Some(PointerForm::Slot) {
            return false;
        }
        let Some(pt) = self.table.pointee(ty) else {
            return false;
        };
        let pt_peeled = self.table.peeled(pt);
        let Some(desc) = self.table.get(pt_peeled) else {
            return false;
        };
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || self.table.is_zst(pt)
            || self.table.unsized_tail(pt_peeled).is_some()
            || !desc.layout.align().is_some_and(|a| a < 4096)
        {
            return false;
        }
        if matches!(
            desc.kind,
            TypeKind::Array { .. } | TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. }
        ) || super::js::byte_layout_union::byte_layout_union_size_table(self.table, pt).is_some()
        {
            return false;
        }
        if desc.js.is_indirect
            && (soa.is_some_and(|p| p.get(self.table, pt_peeled).is_some())
                || pod_flat.is_some_and(|p| p.get(self.table, pt_peeled).is_some())
                || self.table.crosses_transparent_union(pt))
        {
            return false;
        }
        if super::js::value::size_of(self.table, pt) == Some(1) && !byte_views.elide_scale_scalar()
        {
            return false;
        }
        if self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
            && crate::analysis::utf16_str::is_u16_ty(self.table, pt)
        {
            return false;
        }
        if (has_i64_array || flat_i64_array.is_some_and(|p| !p.is_empty()))
            && matches!(
                desc.kind,
                TypeKind::Integer {
                    width: IntWidth::W64,
                    ..
                }
            )
        {
            return false;
        }
        true
    }

    #[inline]
    fn is_plain_physical_slot_candidate(&self, v: ValueId, has_i64_array: bool) -> bool {
        let SlotScalarPolicy::Expanded { ptr_world, .. } = self.policy.slot_policy else {
            return false;
        };
        if let Some(pw) = ptr_world {
            let world = pw.summary_of(v).world;
            if world.is_world2_linear() || world.needs_w2_guard() {
                return false;
            }
        }
        let func = self.scan.func;
        func.values[v].carrier == Carrier::Baseline
            && !self.physical_slices.contains(&v)
            && !matches!(self.scan.defs[v.0 as usize], Some(Def::Param(RBlockId(0))))
            && self.is_plain_physical_slot_ty(func.values[v].ty, has_i64_array)
    }

    /// True iff `args` is a single `&Vec<T, Global>` / `&mut Vec<T, Global>` receiver that is
    /// actively lowered as a non-ZST, non-UTF16-string `NativeVec` (`{ $b: v.buf, $o: 0 }` /
    /// `{ $b: v.buf, $o: 0, $l: v.len }`, never a disqualified `Vec` whose `as_ptr()` returns a
    /// dangling numeric address).
    fn is_active_native_vec_call(&self, args: &[ValueId]) -> bool {
        let SlotScalarPolicy::Expanded {
            heap: Some(heap), ..
        } = self.policy.slot_policy
        else {
            return false;
        };
        let [v_v] = args else {
            return false;
        };
        let Some(arg_ty) = self.scan.func.ty(*v_v) else {
            return false;
        };
        let Some(vec_ty) = super::js::value::pointee_of(self.table, arg_ty) else {
            return false;
        };
        if !heap.is_native_vec_ty(self.table, vec_ty) {
            return false;
        }
        let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(self.table, vec_ty) else {
            return false;
        };
        !self.table.is_zst(elem_ty)
            && !(self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                && crate::analysis::utf16_str::is_u16_ty(self.table, elem_ty))
    }

    /// True iff `ty` (peeled) is a non-empty, non-ZST, non-W64, non-`FlatFields`, non-UTF16-bare
    /// fixed-size array `[T; N]` that always lowers to a plain JS Array / TypedArray buffer.
    fn is_plain_array_ty(&self, ty: TypeId) -> bool {
        let SlotScalarPolicy::Expanded { flat_fields, .. } = self.policy.slot_policy else {
            return false;
        };
        let peeled = self.table.peeled(ty);
        let Some(TypeKind::Array { element, length }) = self.table.get(peeled).map(|d| &d.kind)
        else {
            return false;
        };
        let elem_peeled = self.table.peeled(*element);
        let is_w64 = matches!(
            self.table.get(elem_peeled).map(|d| &d.kind),
            Some(TypeKind::Integer {
                width: IntWidth::W64,
                ..
            })
        );
        let is_flat_small_array = flat_fields.is_some_and(|p| !p.is_empty())
            && *length <= crate::plan::flat_fields::MAX_FLAT_ARRAY_LEN as u64;
        *length > 0
            && !self.table.is_zst(*element)
            && !is_w64
            && !is_flat_small_array
            && !(self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                && crate::analysis::utf16_str::is_u16_ty(self.table, *element))
    }

    fn is_union_ty(&self, ty: TypeId) -> bool {
        super::js::byte_layout_union::byte_layout_union_size_table(self.table, ty).is_some()
            || matches!(
                self.table.get(ty).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
            || matches!(
                self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    }

    /// True iff a `BorrowView`/`RawView` produces a plain array reference/pointer (`&[T; N]`) or
    /// subslice of a plain array (`&arr[a..b]`) without crossing a union.
    fn is_plain_array_or_subslice_view(&self, root: Root, path: &[Proj], want_slice: bool) -> bool {
        let Some(mut cur_ty) = self.scan.func.root_ty(root) else {
            return false;
        };
        let mut saw_subslice = false;
        for (i, step) in path.iter().enumerate() {
            if self.is_union_ty(cur_ty) {
                return false;
            }
            let peeled = self.table.peeled(cur_ty);
            match *step {
                Proj::Deref => {
                    let Some(pt) = self.table.pointee(cur_ty) else {
                        return false;
                    };
                    cur_ty = pt;
                }
                Proj::Downcast { .. } => {}
                Proj::Field { ty, .. } => {
                    cur_ty = ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                        self.table.get(peeled).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    cur_ty = *e;
                }
                Proj::Subslice { .. } => {
                    if !want_slice || i + 1 != path.len() || !self.is_plain_array_ty(cur_ty) {
                        return false;
                    }
                    saw_subslice = true;
                }
            }
        }
        if self.is_union_ty(cur_ty) {
            return false;
        }
        if want_slice {
            saw_subslice
        } else {
            self.is_plain_array_ty(cur_ty)
        }
    }

    /// True iff `ptr` (the data pointer operand of `OpKind::SliceView`) is statically proven to
    /// produce a plain `{ $b: object, $o: number }` backing buffer without `$s`/`$pr`/`$ps`/`$es`/
    /// `$fp` metadata or a numeric/dangling `$b`.
    fn is_proven_plain_slice_view_base(&self, mut ptr: ValueId) -> bool {
        let func = self.scan.func;
        for _ in 0..8 {
            if func.values[ptr].carrier != Carrier::Baseline {
                return false;
            }
            if self.is_slice_value(ptr) {
                return self.is_proven_safe_slice(ptr);
            }
            let ty = func.values[ptr].ty;
            match self.scan.defs[ptr.0 as usize] {
                Some(Def::Param(RBlockId(0))) => {
                    return matches!(
                        self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { pointee, .. }) if self.is_plain_array_ty(*pointee)
                    );
                }
                Some(Def::Param(_)) | None => return false,
                Some(Def::Op(blk, idx)) => {
                    let Some(op) = func.blocks[blk].op(idx as usize) else {
                        return false;
                    };
                    match &op.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        } => ptr = *src,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            v: src,
                            from,
                            to,
                        } => {
                            if same_elem_slice_to_slot(self.table, *from, *to) {
                                return self.is_proven_safe_slice(*src);
                            }
                            if same_plain_slot_pointee(self.table, *from, *to) {
                                ptr = *src;
                                continue;
                            }
                            let arr_to_elem = self
                                .table
                                .pointee(*from)
                                .zip(self.table.pointee(*to))
                                .is_some_and(|(fp, tp)| {
                                    self.is_plain_array_ty(fp)
                                        && matches!(
                                            self.table.get(self.table.peeled(fp)).map(|d| &d.kind),
                                            Some(TypeKind::Array { element, .. })
                                                if self.table.peeled(*element) == self.table.peeled(tp)
                                        )
                                });
                            if arr_to_elem {
                                ptr = *src;
                            } else {
                                return false;
                            }
                        }
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeVecAsPtr
                                    | StandardOperation::NativeVecAsMutPtr,
                                ),
                            args,
                            ..
                        } => return self.is_active_native_vec_call(args),
                        OpKind::NativeVec(nv)
                            if matches!(
                                nv.action,
                                mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                                    | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                            ) =>
                        {
                            return !matches!(
                                nv.meta.storage,
                                mires_jir_ssa::repr::NativeVecStorage::Zst
                                    | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                            ) && !(self.policy.slice_policy
                                == SliceCarrierPolicy::Utf16StrBare
                                && crate::analysis::utf16_str::is_u16_ty(
                                    self.table,
                                    nv.meta.elem_ty,
                                ));
                        }
                        OpKind::SoaVec(soa)
                            if matches!(
                                soa.action,
                                mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                                    | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                            ) =>
                        {
                            return true;
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            return self.is_plain_indexed_view(*root, path, ptr)
                                || self.is_plain_array_or_subslice_view(*root, path, false);
                        }
                        _ => return false,
                    }
                }
            }
        }
        false
    }

    /// True iff `v` is statically guaranteed to evaluate to a valid, non-null, non-`undefined`
    /// plain fat-slice `{ $b: object, $o: number, $l: number }` record carrying no `$s`/`$pr`/
    /// `$ps`/`$es`/`$fp` metadata (never a JS string, UTF-16 bare string, null/dangling numeric
    /// `$b`, raw `from_raw_parts` over a scaled/field/prefix pointer, or inactive PEA dummy).
    fn is_proven_safe_slice(&self, mut v: ValueId) -> bool {
        let SlotScalarPolicy::Expanded { byte_views, .. } = self.policy.slot_policy else {
            return false;
        };
        let func = self.scan.func;
        for _ in 0..8 {
            if !self.is_slice_value(v) || func.values[v].carrier != Carrier::Baseline {
                return false;
            }
            let ty = func.values[v].ty;
            let is_safe_ref = matches!(
                self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            );
            if self.physical_slices.contains(&v) {
                return is_safe_ref;
            }
            match self.scan.defs[v.0 as usize] {
                Some(Def::Param(RBlockId(0))) => {
                    return is_safe_ref && byte_views.elide_scale_scalar();
                }
                Some(Def::Param(_)) | None => return false,
                Some(Def::Op(blk, idx)) => {
                    let Some(op) = func.blocks[blk].op(idx as usize) else {
                        return false;
                    };
                    match &op.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        } => v = *src,
                        OpKind::SliceView { ptr, .. } => {
                            if self.is_slice_value(*ptr) {
                                v = *ptr;
                            } else {
                                return self.is_proven_plain_slice_view_base(*ptr);
                            }
                        }
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeVecAsSlice
                                    | StandardOperation::NativeVecAsMutSlice,
                                ),
                            args,
                            ..
                        } => return self.is_active_native_vec_call(args),
                        OpKind::NativeVec(nv)
                            if matches!(
                                nv.action,
                                mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            ) =>
                        {
                            return !matches!(
                                nv.meta.storage,
                                mires_jir_ssa::repr::NativeVecStorage::Zst
                                    | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                            ) && !(self.policy.slice_policy
                                == SliceCarrierPolicy::Utf16StrBare
                                && crate::analysis::utf16_str::is_u16_ty(
                                    self.table,
                                    nv.meta.elem_ty,
                                ));
                        }
                        OpKind::SoaVec(soa)
                            if matches!(
                                soa.action,
                                mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                            ) =>
                        {
                            return true;
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            return self.is_plain_array_or_subslice_view(*root, path, true)
                                || (is_safe_ref && byte_views.elide_scale_scalar());
                        }
                        OpKind::Call { .. }
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::Deref(_)
                        | OpKind::CellLoad(_) => {
                            return is_safe_ref && byte_views.elide_scale_scalar();
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            ..
                        } => {
                            if !is_safe_ref || !byte_views.elide_scale_scalar() {
                                return false;
                            }
                            return match self.scan.defs[base.0 as usize] {
                                Some(Def::Param(RBlockId(0))) => true,
                                Some(Def::Op(bb, bi)) => matches!(
                                    func.blocks[bb].op(bi as usize).map(|o| &o.kind),
                                    Some(
                                        OpKind::Deref(_)
                                            | OpKind::Call { .. }
                                            | OpKind::NativeRc(_)
                                            | OpKind::NativeVec(_)
                                            | OpKind::SoaVec(_)
                                            | OpKind::CellLoad(_)
                                            | OpKind::BorrowView { .. }
                                    )
                                ),
                                _ => false,
                            };
                        }
                        _ => return false,
                    }
                }
            }
        }
        false
    }

    /// True iff a `BorrowView`/`RawView` ending in `Proj::Index` or `Proj::ConstantIndex`
    /// statically lowers to a plain 2-lane numeric-offset `{ $b, $o }` slot (excluding unions,
    /// `FlatFields` small arrays, `FlatI64Array`/`PairArray` `W64` arrays, and UTF-16 bare views).
    fn is_plain_indexed_view(&self, root: Root, path: &[Proj], result: ValueId) -> bool {
        let SlotScalarPolicy::Expanded {
            byte_views,
            soa,
            flat_fields,
            ptr_world,
            ..
        } = self.policy.slot_policy
        else {
            return false;
        };
        if let (Some(pw), Root::Value(v)) = (ptr_world, root) {
            let world = pw.summary_of(v).world;
            if world.is_world2_linear() || world.needs_w2_guard() {
                return false;
            }
        }
        if path.is_empty()
            || !matches!(
                path.last(),
                Some(Proj::Index(_) | Proj::ConstantIndex { .. })
            )
        {
            return false;
        }
        let Some(res_pt) = self.table.pointee(self.scan.func.values[result].ty) else {
            return false;
        };
        let Some(mut cur_ty) = self.scan.func.root_ty(root) else {
            return false;
        };
        for step in &path[..path.len() - 1] {
            if self.is_union_ty(cur_ty)
                || soa.is_some_and(|p| {
                    p.get(self.table, cur_ty).is_some() || p.contains_sub_agg(self.table, cur_ty)
                })
            {
                return false;
            }
            let peeled = self.table.peeled(cur_ty);
            match *step {
                Proj::Deref => {
                    let Some(pt) = self.table.pointee(cur_ty) else {
                        return false;
                    };
                    cur_ty = pt;
                }
                Proj::Downcast { .. } => {}
                Proj::Field { ty, .. } => {
                    cur_ty = ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                        self.table.get(peeled).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    cur_ty = *e;
                }
                Proj::Subslice { .. } => return false,
            }
        }
        if self.is_union_ty(cur_ty) {
            return false;
        }
        let container_peeled = self.table.peeled(cur_ty);
        let res_pt_peeled = self.table.peeled(res_pt);
        match self.table.get(container_peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(elem)) => {
                let slice_plain = byte_views.elide_scale_scalar()
                    || (path.len() == 2
                        && matches!(path[0], Proj::Deref)
                        && matches!(root, Root::Value(s) if self.is_proven_safe_slice(s)));
                slice_plain
                    && !self.table.is_zst(*elem)
                    && self.table.peeled(*elem) == res_pt_peeled
                    && !(self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                        && crate::analysis::utf16_str::is_u16_ty(self.table, *elem))
            }
            Some(TypeKind::Array { element, length }) => {
                let elem_peeled = self.table.peeled(*element);
                let is_w64 = matches!(
                    self.table.get(elem_peeled).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        width: IntWidth::W64,
                        ..
                    })
                );
                let is_flat_small_array = flat_fields.is_some_and(|p| !p.is_empty())
                    && *length <= crate::plan::flat_fields::MAX_FLAT_ARRAY_LEN as u64;
                *length > 0
                    && !self.table.is_zst(*element)
                    && elem_peeled == res_pt_peeled
                    && !is_w64
                    && !is_flat_small_array
                    && !(self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                        && crate::analysis::utf16_str::is_u16_ty(self.table, *element))
            }
            _ => false,
        }
    }

    /// True iff an empty-path `BorrowView`/`RawView` of `root` targets a boxed direct-scalar
    /// `Root::Cell(c)` that statically lowers to `{ $b: cell, $o: 0 }`.
    fn is_plain_boxed_cell_view(&self, root: Root, result: ValueId) -> bool {
        let SlotScalarPolicy::Expanded {
            soa,
            pod_flat,
            flat_fields,
            flat_i64_array,
            ..
        } = self.policy.slot_policy
        else {
            return false;
        };
        let Root::Cell(cell_id) = root else {
            return false;
        };
        let Some(cell) = self.scan.func.cells.get(cell_id) else {
            return false;
        };
        let Some(res_pt) = self.table.pointee(self.scan.func.values[result].ty) else {
            return false;
        };
        let res_pt_peeled = self.table.peeled(res_pt);
        cell.boxed
            && !self.table.is_indirect(res_pt)
            && !self.table.is_indirect(res_pt_peeled)
            && !self.table.is_indirect(cell.ty)
            && !self.table.is_zst(cell.ty)
            && !self.is_union_ty(cell.ty)
            && !self.table.crosses_transparent_union(cell.ty)
            && !self.is_union_ty(res_pt)
            && !self.table.crosses_transparent_union(res_pt)
            && self.table.peeled(cell.ty) == res_pt_peeled
            && !soa.is_some_and(|p| p.get(self.table, cell.ty).is_some())
            && !pod_flat.is_some_and(|p| p.get(self.table, cell.ty).is_some())
            && !flat_fields.is_some_and(|p| p.get(self.table, cell.ty).is_some())
            && !flat_i64_array.is_some_and(|p| p.contains(self.table, cell.ty))
    }

    /// True iff a `BorrowView` ending in a non-transparent, non-`"__proto__"` `Proj::Field`
    /// statically lowers to a plain 2-property `{ $b: obj, $o: key }` slot (never a prefix slot,
    /// window slot, union, `SoaPlan`, `PodFlatPlan`, `FlatFieldsPlan`, `FlatI64ArrayPlan`,
    /// `split_i64_fields`, `smi_u32_fields`, `bare_arr_vec`, `TaggedInt`, transparent field, or
    /// `"__proto__"`).
    fn is_plain_field_borrow_view(&self, root: Root, path: &[Proj], result: ValueId) -> bool {
        let SlotScalarPolicy::Expanded {
            byte_views,
            soa,
            pod_flat,
            flat_fields,
            flat_i64_array,
            heap,
            ptr_world,
        } = self.policy.slot_policy
        else {
            return false;
        };
        if !matches!(path.last(), Some(Proj::Field { .. })) {
            return false;
        }
        if let Root::Value(v) = root {
            if self.scan.func.values[v].carrier != Carrier::Baseline {
                return false;
            }
            if let Some(pw) = ptr_world {
                let world = pw.summary_of(v).world;
                if world.is_world2_linear() || world.needs_w2_guard() {
                    return false;
                }
            }
        }
        let Some(res_pt) = self.table.pointee(self.scan.func.values[result].ty) else {
            return false;
        };
        let res_pt_peeled = self.table.peeled(res_pt);
        if self.table.is_indirect(res_pt)
            || self.table.is_indirect(res_pt_peeled)
            || self.is_union_ty(res_pt)
            || self.table.crosses_transparent_union(res_pt)
        {
            return false;
        }
        let Some(mut cur_ty) = self.scan.func.root_ty(root) else {
            return false;
        };
        let is_special_ty = |ty: TypeId| {
            self.is_union_ty(ty)
                || self.table.crosses_transparent_union(ty)
                || soa.is_some_and(|p| {
                    p.get(self.table, ty).is_some() || p.contains_sub_agg(self.table, ty)
                })
                || pod_flat.is_some_and(|p| p.get(self.table, ty).is_some())
                || flat_fields.is_some_and(|p| p.get(self.table, ty).is_some())
                || flat_i64_array.is_some_and(|p| p.contains(self.table, ty))
        };
        let mut variant: Option<u32> = None;
        for (idx, step) in path.iter().enumerate() {
            let is_last = idx + 1 == path.len();
            if is_special_ty(cur_ty) {
                return false;
            }
            let peeled = self.table.peeled(cur_ty);
            match *step {
                Proj::Deref => {
                    if is_last {
                        return false;
                    }
                    let Some(pt) = self.table.pointee(cur_ty) else {
                        return false;
                    };
                    let pt_peeled = self.table.peeled(pt);
                    if self.table.is_zst(pt)
                        || self.table.unsized_tail(pt_peeled).is_some()
                        || matches!(
                            self.table.get(pt_peeled).map(|d| &d.kind),
                            Some(TypeKind::Str | TypeKind::Dynamic { .. })
                        )
                    {
                        return false;
                    }
                    if let Some(TypeKind::Slice(elem)) = self.table.get(pt_peeled).map(|d| &d.kind)
                    {
                        let slice_plain = byte_views.elide_scale_scalar()
                            || (idx == 0
                                && matches!(root, Root::Value(s) if self.is_proven_safe_slice(s)));
                        if !slice_plain
                            || self.table.is_zst(*elem)
                            || (self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                                && crate::analysis::utf16_str::is_u16_ty(self.table, *elem))
                        {
                            return false;
                        }
                    }
                    cur_ty = pt;
                    variant = None;
                }
                Proj::Downcast { variant: v } => {
                    if is_last
                        || matches!(self.table.enum_repr(peeled), Some(EnumRepr::Specialized(_)))
                    {
                        return false;
                    }
                    variant = Some(v);
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    if is_last {
                        return false;
                    }
                    match self.table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Slice(elem)) => {
                            if self.table.is_zst(*elem)
                                || (self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                                    && crate::analysis::utf16_str::is_u16_ty(self.table, *elem))
                            {
                                return false;
                            }
                            cur_ty = *elem;
                        }
                        Some(TypeKind::Array { element, length }) => {
                            let is_flat_small_array = flat_fields.is_some_and(|p| !p.is_empty())
                                && *length <= crate::plan::flat_fields::MAX_FLAT_ARRAY_LEN as u64;
                            if *length == 0
                                || self.table.is_zst(*element)
                                || is_flat_small_array
                                || (self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                                    && crate::analysis::utf16_str::is_u16_ty(self.table, *element))
                            {
                                return false;
                            }
                            cur_ty = *element;
                        }
                        _ => return false,
                    }
                    variant = None;
                }
                Proj::Field { field, ty } => {
                    let Some(parent_desc) = self.table.get(peeled) else {
                        return false;
                    };
                    if parent_desc.candidate().is_special_repr()
                        || parent_desc.candidate().is_rc_cell()
                        || matches!(
                            parent_desc.boundary_kind(),
                            crate::jir::types::BoundaryKind::StdHashMap
                                | crate::jir::types::BoundaryKind::StdHashSet
                                | crate::jir::types::BoundaryKind::HostHashMap
                        )
                    {
                        return false;
                    }
                    if variant.is_none()
                        && heap.is_some_and(|h| {
                            h.is_bare_arr_vec(self.table, peeled)
                                || h.split_i64_fields().contains(&(peeled, field))
                                || h.smi_u32_fields().contains(&(peeled, field))
                        })
                    {
                        return false;
                    }
                    let Some(fd) =
                        self.table
                            .field(cur_ty, variant.map(VariantIdx), FieldIdx(field))
                    else {
                        return false;
                    };
                    if self.table.is_zst(ty)
                        || !self.table.get(ty).is_some_and(|d| d.layout.is_sized())
                    {
                        return false;
                    }
                    if is_last {
                        if !self.table.is_indirect(peeled)
                            || self.table.peeled(ty) != res_pt_peeled
                            || is_special_ty(ty)
                        {
                            return false;
                        }
                        return match fd.key {
                            FieldKey::Name(name_id) => self
                                .interns
                                .str(name_id)
                                .is_some_and(|name| name != jsast::PROTO_KEY),
                            FieldKey::Index(_) => true,
                            FieldKey::Transparent => false,
                        };
                    }
                    if matches!(fd.key, FieldKey::Transparent) {
                        return false;
                    }
                    cur_ty = ty;
                    variant = None;
                }
                Proj::Subslice { .. } => return false,
            }
        }
        false
    }

    fn is_const_unit_val(&self, mut v: ValueId) -> bool {
        let func = self.scan.func;
        for _ in 0..4 {
            if func.values[v].carrier != Carrier::Baseline {
                return false;
            }
            let Some(Def::Op(blk, idx)) = self.scan.defs[v.0 as usize] else {
                return false;
            };
            match func.blocks[blk].op(idx as usize).map(|o| &o.kind) {
                Some(OpKind::Const(ConstTree::Unit)) => return true,
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                _ => return false,
            }
        }
        false
    }

    fn classify_plain_slot_op(&self, op: &Op, result: ValueId) -> PlainSlotOp {
        match &op.kind {
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: src,
                from,
                to,
            } => {
                if same_elem_slice_to_slot(self.table, *from, *to) {
                    if self.is_proven_safe_slice(*src) {
                        PlainSlotOp::SeedNumeric
                    } else {
                        PlainSlotOp::None
                    }
                } else if same_plain_slot_pointee(self.table, *from, *to) {
                    PlainSlotOp::RequireNumeric(*src)
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                from,
                to,
            } => {
                if same_plain_slot_pointee(self.table, *from, *to) {
                    PlainSlotOp::Propagate(*src)
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::Copy(src) | OpKind::Move(src) => PlainSlotOp::Propagate(*src),
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr,
                    ),
                args,
                ..
            } => {
                if self.is_active_native_vec_call(args) {
                    PlainSlotOp::SeedNumeric
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                ) =>
            {
                if !matches!(
                    nv.meta.storage,
                    mires_jir_ssa::repr::NativeVecStorage::Zst
                        | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                ) && !(self.policy.slice_policy == SliceCarrierPolicy::Utf16StrBare
                    && crate::analysis::utf16_str::is_u16_ty(self.table, nv.meta.elem_ty))
                {
                    PlainSlotOp::SeedNumeric
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if self.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                let [slice, idx] = args.as_slice() else {
                    return PlainSlotOp::None;
                };
                let slice_ok = self.is_proven_safe_slice(*slice)
                    && self.scan.func.ty(*slice).is_some_and(|st| {
                        same_elem_slice_to_slot(self.table, st, self.scan.func.values[result].ty)
                    })
                    && self
                        .scan
                        .func
                        .ty(*idx)
                        .is_some_and(|it| self.table.int_repr(it) == IntRepr::Number);
                if slice_ok {
                    PlainSlotOp::SeedNumeric
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                if self
                    .scan
                    .func
                    .ty(*r)
                    .is_some_and(|rt| self.table.int_repr(rt) == IntRepr::Number)
                {
                    PlainSlotOp::OffsetFrom(*l)
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::BorrowView { root, path, .. } => {
                if self.is_plain_indexed_view(*root, path, result) {
                    PlainSlotOp::SeedNumeric
                } else if path.is_empty() && self.is_plain_boxed_cell_view(*root, result) {
                    PlainSlotOp::SeedFieldOrCell
                } else if path.as_slice() == [Proj::Deref]
                    && matches!(root, Root::Value(src) if self.scan.func.ty(*src).is_some_and(|st| {
                        same_plain_slot_pointee(self.table, st, self.scan.func.values[result].ty)
                    }))
                {
                    let Root::Value(src) = *root else {
                        unreachable!("checked above");
                    };
                    PlainSlotOp::Propagate(src)
                } else if self.is_plain_field_borrow_view(*root, path, result) {
                    PlainSlotOp::SeedFieldOrCell
                } else {
                    PlainSlotOp::None
                }
            }
            OpKind::RawView { root, path, .. } => {
                if self.is_plain_indexed_view(*root, path, result) {
                    PlainSlotOp::SeedNumeric
                } else if path.is_empty() && self.is_plain_boxed_cell_view(*root, result) {
                    PlainSlotOp::SeedFieldOrCell
                } else {
                    PlainSlotOp::None
                }
            }
            _ => PlainSlotOp::None,
        }
    }

    /// Computes the greatest fixed point of values guaranteed on every reachable path from entry
    /// to hold either a valid plain 2-property `{ $b, $o }` slot (`Numeric` or `FieldOrCell`) or
    /// an inactive PEA `ConstTree::Unit` (`undefined`) dummy on a `BlockParam` edge that also has
    /// at least one genuine proven slot predecessor.
    fn compute_proven_plain_slots(
        &self,
        rpo: &[RBlockId],
        reachable: &[bool],
        has_i64_array: bool,
    ) -> (Vec<SlotProvenance>, Vec<PlainSlotOp>) {
        let func = self.scan.func;
        let has_invoke = self.scan.features.has_invoke();
        let n_vals = func.values.len();
        let mut proven = vec![SlotProvenance::None; n_vals];
        let mut op_class = vec![PlainSlotOp::None; n_vals];
        let mut any = false;
        for &b in rpo {
            let block = &func.blocks[b];
            if b != RBlockId(0) && !self.scan.preds[b.0 as usize].is_empty() {
                for &param in &block.params {
                    if self.is_plain_physical_slot_candidate(param, has_i64_array) {
                        proven[param.0 as usize] = SlotProvenance::Numeric;
                        any = true;
                    }
                }
            }
            for (op_idx, op) in block.all_ops().enumerate() {
                if has_invoke && block.is_invoke_op(op_idx) {
                    continue;
                }
                let Some(res) = op.result else { continue };
                if !self.is_plain_physical_slot_candidate(res, has_i64_array) {
                    continue;
                }
                let cls = self.classify_plain_slot_op(op, res);
                op_class[res.0 as usize] = cls;
                match cls {
                    PlainSlotOp::None => {}
                    PlainSlotOp::SeedFieldOrCell => {
                        proven[res.0 as usize] = SlotProvenance::FieldOrCell;
                        any = true;
                    }
                    PlainSlotOp::SeedNumeric
                    | PlainSlotOp::Propagate(_)
                    | PlainSlotOp::RequireNumeric(_)
                    | PlainSlotOp::OffsetFrom(_) => {
                        proven[res.0 as usize] = SlotProvenance::Numeric;
                        any = true;
                    }
                }
            }
        }
        if !any {
            return (proven, op_class);
        }
        loop {
            let mut changed = false;
            for &b in rpo {
                let block = &func.blocks[b];
                if b != RBlockId(0) && !block.params.is_empty() {
                    for (pos, &param) in block.params.iter().enumerate() {
                        let cur = proven[param.0 as usize];
                        if !cur.is_some() {
                            continue;
                        }
                        let mut acc: Option<SlotProvenance> = None;
                        let mut bad = false;
                        for &pred in self.scan.preds[b.0 as usize].as_slice() {
                            if !reachable[pred.0 as usize] {
                                continue;
                            }
                            if let RTerm::Invoke { unwind, .. } = &func.blocks[pred].term {
                                if unwind.block == b {
                                    bad = true;
                                    break;
                                }
                            }
                            func.blocks[pred].term.for_each_target(|edge| {
                                if edge.block == b {
                                    match edge.args.get(pos).copied() {
                                        None => bad = true,
                                        Some(arg) => {
                                            let ap = proven[arg.0 as usize];
                                            if ap.is_some() {
                                                acc = Some(match acc {
                                                    None => ap,
                                                    Some(prev) => prev.meet(ap),
                                                });
                                            } else if !self.is_const_unit_val(arg) {
                                                bad = true;
                                            }
                                        }
                                    }
                                }
                            });
                            if bad {
                                break;
                            }
                        }
                        let next = if bad {
                            SlotProvenance::None
                        } else {
                            acc.unwrap_or(SlotProvenance::None)
                        };
                        if next != cur {
                            proven[param.0 as usize] = next;
                            changed = true;
                        }
                    }
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    let cur = proven[res.0 as usize];
                    if !cur.is_some() {
                        continue;
                    }
                    let next = match op_class[res.0 as usize] {
                        PlainSlotOp::None => SlotProvenance::None,
                        PlainSlotOp::SeedNumeric => SlotProvenance::Numeric,
                        PlainSlotOp::SeedFieldOrCell => SlotProvenance::FieldOrCell,
                        PlainSlotOp::Propagate(src) => proven[src.0 as usize],
                        PlainSlotOp::RequireNumeric(src) | PlainSlotOp::OffsetFrom(src) => {
                            if proven[src.0 as usize].is_numeric() {
                                SlotProvenance::Numeric
                            } else {
                                SlotProvenance::None
                            }
                        }
                    };
                    if next != cur {
                        proven[res.0 as usize] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.prune_unseeded_plain_slots(rpo, &op_class, &mut proven);
        (proven, op_class)
    }

    /// Eliminates vacuous `ConstTree::Unit`-only cycles (for example, a loop `BlockParam` fed
    /// only by `ConstTree::Unit` and itself) so every surviving `BlockParam` has at least one
    /// genuine reachable plain-slot producer.
    fn prune_unseeded_plain_slots(
        &self,
        rpo: &[RBlockId],
        op_class: &[PlainSlotOp],
        proven: &mut [SlotProvenance],
    ) {
        let func = self.scan.func;
        let mut seeded = vec![false; proven.len()];
        let mut any_unseeded = false;
        for (idx, &p) in proven.iter().enumerate() {
            if p.is_some() {
                if matches!(
                    op_class[idx],
                    PlainSlotOp::SeedNumeric | PlainSlotOp::SeedFieldOrCell
                ) {
                    seeded[idx] = true;
                } else {
                    any_unseeded = true;
                }
            }
        }
        if !any_unseeded {
            return;
        }
        loop {
            let mut changed = false;
            for &b in rpo {
                let block = &func.blocks[b];
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    let idx = res.0 as usize;
                    if !proven[idx].is_some() || seeded[idx] {
                        continue;
                    }
                    let src_seeded = match op_class[idx] {
                        PlainSlotOp::Propagate(src)
                        | PlainSlotOp::RequireNumeric(src)
                        | PlainSlotOp::OffsetFrom(src) => seeded[src.0 as usize],
                        PlainSlotOp::None
                        | PlainSlotOp::SeedNumeric
                        | PlainSlotOp::SeedFieldOrCell => false,
                    };
                    if src_seeded {
                        seeded[idx] = true;
                        changed = true;
                    }
                }
                block.term.for_each_target(|edge| {
                    let target = edge.block;
                    if target == RBlockId(0) {
                        return;
                    }
                    for (&param, &arg) in func.blocks[target].params.iter().zip(&edge.args) {
                        let pidx = param.0 as usize;
                        if proven[pidx].is_some() && !seeded[pidx] && seeded[arg.0 as usize] {
                            seeded[pidx] = true;
                            changed = true;
                        }
                    }
                });
            }
            if !changed {
                break;
            }
        }
        for (idx, p) in proven.iter_mut().enumerate() {
            if p.is_some() && !seeded[idx] {
                *p = SlotProvenance::None;
            }
        }
    }

    /// Expands [`Self::physical_slots`] to non-escaping plain 2-lane `PointerForm::Slot` offsets,
    /// indexed views, plain field/cell views, `slice_get_unchecked`, copies/moves, slice-to-element
    /// casts, `NativeVecAsPtr`, and loop-carried / `Option<&T>` `BlockParam`s whose uses never
    /// observe the `{ $b, $o }` object identity.
    fn physicalize_slots(&mut self, rpo: &[RBlockId], doms: Option<&Dominators>) {
        let func = self.scan.func;
        let has_any_slot_val = func
            .values
            .iter()
            .any(|v| self.table.pointer_form(v.ty) == Some(PointerForm::Slot));
        if !has_any_slot_val {
            return;
        }
        let mut reachable = vec![false; func.blocks.len()];
        for &b in rpo {
            reachable[b.0 as usize] = true;
        }
        let has_i64_array = self.func_has_i64_array();
        let (mut proven_plain, op_class) =
            self.compute_proven_plain_slots(rpo, &reachable, has_i64_array);

        let n_vals = func.values.len();
        let mut slot_bits = vec![false; n_vals];
        let mut slot_count = 0usize;
        let mut has_slot_param = false;

        for &v in &self.physical_slots {
            if !self.scan.uses[v.0 as usize].is_empty() && !slot_bits[v.0 as usize] {
                slot_bits[v.0 as usize] = true;
                proven_plain[v.0 as usize] = SlotProvenance::Numeric;
                slot_count += 1;
            }
        }
        for (idx, &prov) in proven_plain.iter().enumerate() {
            if !prov.is_some() || slot_bits[idx] {
                continue;
            }
            let uses = self.scan.uses[idx].as_slice();
            if uses.is_empty() {
                continue;
            }
            match self.scan.defs[idx] {
                Some(Def::Param(_)) => {
                    slot_bits[idx] = true;
                    slot_count += 1;
                    has_slot_param = true;
                }
                Some(Def::Op(blk, op_idx)) => {
                    // Keep single-use inline ops inlined so `unfold_inline_view`,
                    // `unwrap_offset_cond`, and `try_emit_direct_native_rc_deref` avoid extra
                    // lane locals; only un-inline an `Offset` feeding a physical `EdgeCopy`.
                    let admit = if !self.inline_bits[idx] {
                        true
                    } else if let [only] = uses {
                        matches!(only.site, UseSite::EdgeCopy(_))
                            && matches!(
                                func.blocks[blk].op(op_idx as usize).map(|o| &o.kind),
                                Some(OpKind::Binary {
                                    op: BinaryOp::Offset,
                                    ..
                                })
                            )
                    } else {
                        false
                    };
                    if admit {
                        slot_bits[idx] = true;
                        slot_count += 1;
                    }
                }
                None => {}
            }
        }
        if slot_count == 0 {
            return;
        }
        let local_doms = (doms.is_none() && has_slot_param).then(|| Dominators::of(func));
        let eff_doms = doms.or(local_doms.as_ref());
        self.prune_and_finalize_physical_slots(
            eff_doms,
            &proven_plain,
            &op_class,
            slot_bits,
            slot_count,
        );
    }

    fn prune_and_finalize_physical_slots(
        &mut self,
        doms: Option<&Dominators>,
        proven: &[SlotProvenance],
        op_class: &[PlainSlotOp],
        mut slot_bits: Vec<bool>,
        mut slot_count: usize,
    ) {
        let func = self.scan.func;
        let has_invoke = self.scan.features.has_invoke();
        let mut refused: Vec<ValueId> = Vec::new();
        loop {
            refused.clear();
            for (block_id, block) in func.blocks.iter_enumerated() {
                for (op_idx, op) in block.all_ops().enumerate() {
                    let is_invoke_op = has_invoke && block.is_invoke_op(op_idx);
                    op.kind.for_each_use(|used| {
                        if slot_bits[used.0 as usize]
                            && (is_invoke_op
                                || !self.slot_use_allowed(
                                    &op.kind,
                                    used,
                                    op.result,
                                    proven[used.0 as usize],
                                    &slot_bits,
                                ))
                        {
                            refused.push(used);
                        }
                    });
                }
                if let RTerm::Invoke { unwind, .. } = &block.term {
                    for (&param, &arg) in func.blocks[unwind.block].params.iter().zip(&unwind.args)
                    {
                        if slot_bits[param.0 as usize] {
                            refused.push(param);
                        }
                        if slot_bits[arg.0 as usize] {
                            refused.push(arg);
                        }
                    }
                }
                block.term.for_each_target(|edge| {
                    let target = edge.block;
                    for (&param, &arg) in func.blocks[target].params.iter().zip(&edge.args) {
                        if slot_bits[arg.0 as usize] && !slot_bits[param.0 as usize] {
                            refused.push(arg);
                        }
                        let is_inline_seed = self.inline_bits[arg.0 as usize]
                            && matches!(
                                op_class[arg.0 as usize],
                                PlainSlotOp::SeedNumeric | PlainSlotOp::SeedFieldOrCell
                            );
                        if slot_bits[param.0 as usize]
                            && !slot_bits[arg.0 as usize]
                            && !self.is_const_unit_val(arg)
                            && !is_inline_seed
                            && doms.is_some_and(|d| d.dominates(target, block_id))
                        {
                            refused.push(param);
                        }
                    }
                });
                match &block.term {
                    RTerm::Switch { scrut, .. }
                    | RTerm::Return(Some(scrut))
                    | RTerm::Throw(Some(scrut))
                        if slot_bits[scrut.0 as usize] =>
                    {
                        refused.push(*scrut);
                    }
                    _ => {}
                }
            }
            let mut removed_any = false;
            for &v in &refused {
                let idx = v.0 as usize;
                if slot_bits[idx] {
                    slot_bits[idx] = false;
                    slot_count -= 1;
                    removed_any = true;
                }
            }
            if !removed_any || slot_count == 0 {
                break;
            }
        }
        let mut slots = BTreeSet::new();
        for (idx, &is_slot) in slot_bits.iter().enumerate() {
            if is_slot {
                let value = ValueId(idx as u32);
                self.unmark_inline(value);
                slots.insert(value);
            }
        }
        self.physical_slots = slots;
    }

    /// Whether `kind` consumes a scalar-carried thin pointer without observing its record.
    fn slot_use_allowed(
        &self,
        kind: &OpKind,
        value: ValueId,
        result: Option<ValueId>,
        provenance: SlotProvenance,
        slot_bits: &[bool],
    ) -> bool {
        match kind {
            OpKind::Copy(source) | OpKind::Move(source) => {
                *source == value
                    && result.is_some_and(|r| slot_bits.get(r.0 as usize).copied().unwrap_or(false))
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                v,
                from,
                to,
            } => {
                *v == value
                    && result.is_some_and(|r| slot_bits.get(r.0 as usize).copied().unwrap_or(false))
                    && same_plain_slot_pointee(self.table, *from, *to)
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v,
                from,
                to,
            } => {
                provenance.is_numeric()
                    && *v == value
                    && result.is_some_and(|r| slot_bits.get(r.0 as usize).copied().unwrap_or(false))
                    && same_plain_slot_pointee(self.table, *from, *to)
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            }
            | OpKind::Deref(v) => *v == value,
            OpKind::StoreThrough { ptr, v } => *ptr == value && *v != value,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => provenance.is_numeric() && *l == value && *r != value,
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(root),
                path,
                ..
            } => {
                if *root != value
                    || !matches!(path.first(), Some(Proj::Deref))
                    || path
                        .iter()
                        .any(|step| matches!(step, Proj::Index(idx) if *idx == value))
                {
                    return false;
                }
                if provenance.is_numeric() {
                    return true;
                }
                // For `FieldOrCell` slots, ensure a single-deref reborrow cannot escape to an
                // address-observing op (which would attach `$bo`/`$ps` metadata on the originating
                // `BorrowView` field slot). Multi-deref paths dereference an inner loaded pointer
                // and never observe `value`'s own address.
                if path.iter().filter(|p| matches!(p, Proj::Deref)).count() >= 2 {
                    return true;
                }
                let Some(res) = result else {
                    return true;
                };
                if slot_bits.get(res.0 as usize).copied().unwrap_or(false) {
                    return true;
                }
                let res_uses = self.scan.uses[res.0 as usize].as_slice();
                !res_uses.is_empty()
                    && res_uses.iter().all(|u| {
                        u.site
                            .op_index()
                            .and_then(|pos| self.scan.func.blocks[u.block].op(pos))
                            .is_some_and(|uop| match &uop.kind {
                                OpKind::Deref(p) => *p == res,
                                OpKind::StoreThrough { ptr, v } => *ptr == res && *v != res,
                                OpKind::Unary {
                                    op: UnaryOp::PtrMetadata,
                                    v,
                                    ..
                                } => *v == res,
                                OpKind::Drop {
                                    root: Root::Value(r),
                                    path,
                                    glue: DropGlue::None,
                                } => *r == res && path.is_empty(),
                                _ => false,
                            })
                    })
            }
            OpKind::Drop {
                root: Root::Value(root),
                path,
                glue: DropGlue::None,
            } => *root == value && path.is_empty(),
            _ => false,
        }
    }

    // -- inlining -----------------------------------------------------------------------------

    /// The successor a block hands control to in a straight line: its `Goto` target when that
    /// target has no other predecessor. Such a pair is emitted back to back (a call's result is
    /// defined at the end of one block and used in the next), so a value may be inlined across
    /// it exactly as within a block.
    fn chain_next(&self, block: RBlockId) -> Option<RBlockId> {
        let RTerm::Goto(target) = &self.scan.func.blocks[block].term else {
            return None;
        };
        (self.scan.preds[target.block.0 as usize].as_slice() == [block]).then_some(target.block)
    }

    /// Synthetic views can carry a placeholder type and must remain places at their load/store.
    /// Keep every operand materialized and only fuse adjacent operations in the same block, so
    /// no evaluation crosses a protected call or a normal/exceptional edge.
    fn inline_adjacent_place_views(&mut self) {
        for (block_id, block) in self.scan.func.blocks.iter_enumerated() {
            for (index, pair) in block.plain_ops.windows(2).enumerate() {
                let Some(value) = pair[0].result else {
                    continue;
                };
                if !matches!(
                    pair[0].kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. }
                ) {
                    continue;
                }
                let [use_] = self.scan.uses[value.0 as usize].as_slice() else {
                    continue;
                };
                if use_.block != block_id || use_.site != UseSite::Op((index + 1) as u32) {
                    continue;
                }
                if matches!(pair[1].kind,
                    OpKind::Deref(pointer) | OpKind::StoreThrough { ptr: pointer, .. }
                    if pointer == value)
                {
                    self.mark_inline(value);
                }
            }
        }
    }

    fn mark_inline(&mut self, value: ValueId) {
        if let Some(bit) = self.inline_bits.get_mut(value.0 as usize) {
            *bit = true;
        }
    }

    fn unmark_inline(&mut self, value: ValueId) {
        if let Some(bit) = self.inline_bits.get_mut(value.0 as usize) {
            *bit = false;
        }
    }

    fn decide_inline(&mut self, rpo: &[RBlockId]) {
        // Blocks in reverse postorder, so a chain's head is decided before its tail and every
        // operand of a candidate has been classified when the candidate is.
        for &block_id in rpo {
            let block = &self.scan.func.blocks[block_id];
            for (index, op) in block.all_ops().enumerate() {
                let mut purity = op_purity_with_ctx(self.scan.func, op, self.interns, self.table);
                if purity != Purity::Effect {
                    op.kind.for_each_use(|v| {
                        let idx = v.0 as usize;
                        if self.inline_bits.get(idx).copied().unwrap_or(false) {
                            purity = purity.max(
                                self.purity
                                    .get(idx)
                                    .copied()
                                    .flatten()
                                    .unwrap_or(Purity::Effect),
                            );
                        }
                    });
                }
                let Some(result) = op.result else {
                    continue;
                };
                if let Some(slot) = self.purity.get_mut(result.0 as usize) {
                    *slot = Some(purity);
                }
                if self.inlinable(result, block_id, index, &op.kind, purity) {
                    self.mark_inline(result);
                }
            }
        }
    }

    /// A closure environment handed to a host marker call (`mires.host.*`) is a
    /// value the marker takes ownership of at the call, spelled inside the thunk the host runs
    /// later: it has to be materialized before the call, so such an argument stays a named value
    /// whatever the purity ladder says.
    fn pin_host_environments(&mut self) {
        let func = self.scan.func;
        for block in &func.blocks {
            for op in block.all_ops() {
                let OpKind::Call {
                    args,
                    semantic: CallSemantic::Host(_),
                    ..
                } = &op.kind
                else {
                    continue;
                };
                for arg in args {
                    let ty = func.values[*arg].ty;
                    if !self.table.needs_clone(ty) {
                        continue;
                    }
                    // Through the `Move` a MIR `move` operand became: the value that carries the
                    // MIR local (and its name, `_19`) is the one to materialize; the rename stays
                    // inline and spells that name.
                    let mut root = *arg;
                    for _ in 0..8 {
                        match self.scan.defs[root.0 as usize] {
                            Some(Def::Op(block, index)) => {
                                match func.blocks[block].op(index as usize).map(|op| &op.kind) {
                                    Some(OpKind::Move(inner)) => root = *inner,
                                    _ => break,
                                }
                            }
                            _ => break,
                        }
                    }
                    self.unmark_inline(root);
                }
            }
        }
    }

    /// The purity an op's expression would have if everything it reads were spelled inline: its
    /// own class joined with its operands' (a decided operand contributes its inline purity or,
    /// declared, nothing; an undecided one its own bound). What a candidate must commute with
    /// when the op sits between its definition and its use, since the op's evaluation — or the
    /// evaluation of what it inlines — happens there.
    fn bound(&mut self, op: &crate::jir::repr::Op, epoch: u32, depth: usize) -> Purity {
        let mut purity = op_purity_with_ctx(self.scan.func, op, self.interns, self.table);
        if purity == Purity::Effect || depth > 32 {
            return Purity::Effect;
        }
        op.kind.for_each_use(|v| {
            if purity != Purity::Effect {
                purity = purity.max(self.value_bound(v, epoch, depth + 1));
            }
        });
        if let Some(res) = op.result {
            let idx = res.0 as usize;
            if idx < self.bound_memo.stamp.len() {
                self.bound_memo.stamp[idx] = epoch + 2;
                self.bound_memo.val[idx] = purity;
            }
        }
        purity
    }

    fn value_bound(&mut self, v: ValueId, epoch: u32, depth: usize) -> Purity {
        let idx = v.0 as usize;
        if let Some(Some(purity)) = self.purity.get(idx).copied() {
            // Decided: an inline value moves with its reader, a declared one is a name.
            return if self.inline_bits.get(idx).copied().unwrap_or(false) {
                purity
            } else {
                Purity::Const
            };
        }
        if idx < self.bound_memo.stamp.len() {
            let stamp = self.bound_memo.stamp[idx];
            if stamp == epoch + 2 {
                return self.bound_memo.val[idx];
            }
            if stamp == epoch + 1 {
                return Purity::Effect;
            }
        }
        if depth > 32 {
            return Purity::Effect;
        }
        if idx < self.bound_memo.stamp.len() {
            self.bound_memo.stamp[idx] = epoch + 1;
        }
        let purity = match self.scan.defs.get(idx).copied().flatten() {
            Some(Def::Op(block, index)) => self.scan.func.blocks[block]
                .op(index as usize)
                .map_or(Purity::Const, |op| self.bound(op, epoch, depth)),
            _ => Purity::Const,
        };
        if idx < self.bound_memo.stamp.len() {
            self.bound_memo.stamp[idx] = epoch + 2;
            self.bound_memo.val[idx] = purity;
        }
        purity
    }

    /// Recognizes a single-use byte `SliceView` chain (`SliceView` -> optional `Copy`/`Move`/
    /// pointer `Cast` / zero-offset transparent `BorrowView`|`RawView`) feeding
    /// `copy_nonoverlapping`'s `dst` argument so `copy.rs` can defer `slice_from_parts` /
    /// `pod_field_byte` onto its cold fallback branch.
    fn is_copy_dst_byte_slice_view_chain(&self, mut cur: ValueId) -> bool {
        let func = self.scan.func;
        for _ in 0..16 {
            let Some(Def::Op(b, pos)) = self.scan.defs.get(cur.0 as usize).copied().flatten()
            else {
                return false;
            };
            let Some(op) = func.blocks[b].op(pos as usize) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v,
                    ..
                } => cur = *v,
                OpKind::Cast {
                    kind: kind @ (CastKind::Transmute | CastKind::Subtype),
                    v,
                    from,
                    to,
                } => {
                    if !super::js::value::is_pointer(self.table, *from)
                        || !super::js::value::is_pointer(self.table, *to)
                    {
                        return false;
                    }
                    if matches!(kind, CastKind::Transmute)
                        && self.table.pointer_form(*from) != self.table.pointer_form(*to)
                    {
                        return false;
                    }
                    cur = *v;
                }
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(u),
                    path,
                    ..
                } => {
                    if !is_zero_offset_transparent_deref_path(self.table, func.values[*u].ty, path)
                    {
                        return false;
                    }
                    cur = *u;
                }
                OpKind::SliceView { .. } => {
                    let Some(pt) = super::js::value::pointee_of(self.table, func.values[cur].ty)
                    else {
                        return false;
                    };
                    let Some(TypeKind::Slice(elem)) =
                        super::js::value::kind(self.table, self.table.peeled(pt))
                    else {
                        return false;
                    };
                    return super::js::value::size_of(self.table, *elem) == Some(1)
                        && !self.table.is_indirect(*elem);
                }
                _ => return false,
            }
        }
        false
    }

    fn const_small_byte_count(&self, mut cur: ValueId) -> Option<u32> {
        let func = self.scan.func;
        for _ in 0..8 {
            let Def::Op(b, pos) = self.scan.defs.get(cur.0 as usize).copied().flatten()? else {
                return None;
            };
            let op = func.blocks[b].op(pos as usize)?;
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                OpKind::Const(ConstTree::Scalar { bits, .. }) if (1..=8).contains(bits) => {
                    return Some(*bits as u32);
                }
                _ => return None,
            }
        }
        None
    }

    fn is_fresh_local_byte_array_op(&self, val: ValueId) -> Option<u32> {
        let func = self.scan.func;
        let vdef = func.values.get(val)?;
        if vdef.carrier != Carrier::Baseline || self.table.crosses_transparent_union(vdef.ty) {
            return None;
        }
        let TypeKind::Array { element, length } = self.table.get(vdef.ty)?.kind else {
            return None;
        };
        if !(1..=8).contains(&length) {
            return None;
        }
        // Unpeeled element check excludes `UnsafeCell`/`Cell<u8>`/`MaybeUninit<u8>`.
        if !matches!(
            self.table.get(element).map(|d| &d.kind),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        ) {
            return None;
        }
        let Def::Op(b, pos) = self.scan.defs.get(val.0 as usize).copied().flatten()? else {
            return None;
        };
        let op = func.blocks[b].op(pos as usize)?;
        match &op.kind {
            OpKind::Aggregate {
                variant: 0,
                active_field: None,
                fields,
                ..
            } if fields.len() == length as usize => Some(length as u32),
            OpKind::Cast {
                kind: CastKind::Transmute,
                from,
                to,
                ..
            } => is_scalar_int_to_byte_array_transmute(self.table, *from, *to),
            OpKind::Intrinsic {
                name, types, args, ..
            } if args.len() == 1
                && types.len() == 2
                && matches!(
                    self.interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) =>
            {
                is_scalar_int_to_byte_array_transmute(self.table, types[0], types[1])
            }
            _ => None,
        }
    }

    fn view_feeds_only_copy_src(&self, start_view: ValueId) -> Option<u32> {
        let func = self.scan.func;
        let mut cur = start_view;
        let mut min_subslice_len: Option<u64> = None;
        for _ in 0..16 {
            let [u] = self.scan.uses.get(cur.0 as usize)?.as_slice() else {
                return None;
            };
            let op = u
                .site
                .op_index()
                .and_then(|pos| func.blocks[u.block].op(pos))?;
            match &op.kind {
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("copy_nonoverlapping")
                        && args.len() == 3
                        && args[0] == cur
                        && args[1] != cur
                        && args[2] != cur =>
                {
                    let count = self.const_small_byte_count(args[2])?;
                    if min_subslice_len.is_some_and(|m| m < u64::from(count)) {
                        return None;
                    }
                    return Some(count);
                }
                OpKind::Copy(v)
                | OpKind::Move(v)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    ..
                } if *v == cur => {
                    cur = op.result?;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if *v == cur => {
                    match path.as_slice() {
                        [Proj::Deref]
                        | [Proj::Deref, Proj::ConstantIndex {
                            offset: 0,
                            from_end: false,
                            ..
                        }] => {}
                        [Proj::Deref, Proj::Subslice {
                            from: 0,
                            to,
                            from_end: false,
                        }] => {
                            min_subslice_len = Some(min_subslice_len.map_or(*to, |m| m.min(*to)));
                        }
                        _ => return None,
                    }
                    cur = op.result?;
                }
                _ => return None,
            }
        }
        None
    }

    fn is_copy_src_fresh_byte_array_view(&self, value: ValueId, op: &Op) -> bool {
        let (root, path) = match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(root),
                path,
                mutable: false,
            } => (*root, path.as_slice()),
            _ => return false,
        };
        if root != value {
            return false;
        }
        let Some(arr_len) = self.is_fresh_local_byte_array_op(value) else {
            return false;
        };
        let Some(view_res) = op.result else {
            return false;
        };
        let Some(copy_count) = self.view_feeds_only_copy_src(view_res) else {
            return false;
        };
        copy_count <= arr_len && is_zero_offset_byte_arr_path(path, copy_count)
    }

    fn is_copy_src_fresh_byte_array_chain(&self, mut cur: ValueId, count_val: ValueId) -> bool {
        let func = self.scan.func;
        let Some(count) = self.const_small_byte_count(count_val) else {
            return false;
        };
        for _ in 0..16 {
            if self
                .scan
                .uses
                .get(cur.0 as usize)
                .is_none_or(|u| u.len() != 1)
            {
                return false;
            }
            let Some(Def::Op(b, pos)) = self.scan.defs.get(cur.0 as usize).copied().flatten()
            else {
                return false;
            };
            let Some(op) = func.blocks[b].op(pos as usize) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    ..
                } => cur = *v,
                OpKind::BorrowView {
                    root: Root::Value(u),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(u),
                    path,
                    mutable: false,
                } => {
                    if matches!(path.first(), Some(Proj::Deref))
                        && is_zero_offset_byte_arr_path(&path[1..], count)
                    {
                        cur = *u;
                    } else if is_zero_offset_byte_arr_path(path, count) {
                        return self
                            .scan
                            .uses
                            .get(u.0 as usize)
                            .is_some_and(|uses| uses.len() == 1)
                            && self
                                .is_fresh_local_byte_array_op(*u)
                                .is_some_and(|len| len >= count);
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether the emitter at `use_` requires an already captured operand.
    /// Intrinsics share their evaluation contract with final lowering. Unknown contracts
    /// are conservative even when the JIR operand has only one use.
    ///
    /// `js/value.rs::clone_expr` rebuilds an aggregate field by field and an enum variant by
    /// variant, so a `Copy` of such a type mentions its operand once per field and once per tag
    /// test — eight times for a two-variant enum with three cloned fields. Inlining an expression
    /// there multiplies its text, and a chain of them squares it: on
    /// `core-tests/39_native_vec_drop` one such chain took `RawVec::grow_amortized` from 4.2 KB
    /// to 10.9 KB. Such a reader gets a named local to read instead.
    ///
    /// A slot dereference or store also reads both `p.buf` and `p.off`. An effectful slot
    /// expression must be materialized even when its SSA use count is one: otherwise an inlined
    /// call under that expression is invoked twice. Pure synthetic views stay inline so a field
    /// store remains `object.field = value`; materializing one as `{ buf, off }` would hide that
    /// alias from the final local-expression optimizer. The effectful shape is produced by
    /// `BTreeMap::values()` after MIR inlining, where one iterator advance returns a tuple
    /// containing a value pointer.
    ///
    /// Aggregate copy counts are taken from the spelling itself rather than from a second copy of
    /// its rules: `clone_expr` is asked for the clone of a placeholder and the mentions are
    /// counted.
    fn requires_captured_operand(&mut self, value: ValueId, use_: &Use, purity: Purity) -> bool {
        let func = self.scan.func;
        let block = &func.blocks[use_.block];
        let Some(op) = use_.site.op_index().and_then(|pos| block.op(pos)) else {
            return false;
        };
        if uses_as_storage(&op.kind, value)
            && !(purity != Purity::Effect && self.is_copy_src_fresh_byte_array_view(value, op))
        {
            return true;
        }
        // Zero-sized expressions erase their operands from the final spelling. Keep those
        // operands at their definitions, where calls and other effects still execute.
        if !matches!(
            op.kind,
            OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
        ) && op
            .result
            .is_some_and(|result| self.table.is_zst(func.values[result].ty))
        {
            return true;
        }
        // `DropGlue::None`, ordinary `RCallee::Nop` calls, and no-op `NativeRc` drops emit
        // nothing (`call.rs` / `emit/native_rc.rs`), erasing their operands from the final
        // spelling. Keep those operands materialized at their definitions so effectful calls
        // (e.g. `Vec::remove` whose returned value has a no-op drop) still run.
        if matches!(
            op.kind,
            OpKind::Drop {
                glue: mires_object::jir::semantic::DropGlue::None,
                ..
            } | OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Ordinary,
                ..
            }
        ) || matches!(
            &op.kind,
            OpKind::NativeRc(rc)
                if (rc.meta.ephemeral_weak
                    && matches!(rc.action, mires_jir_ssa::repr::NativeRcAction::WeakDrop { .. }))
                    || (rc.meta.is_count_free()
                        && matches!(rc.action, mires_jir_ssa::repr::NativeRcAction::Drop { .. }))
        ) {
            return true;
        }
        // So does a place walk that reaches an element with no storage: the index that selected
        // it is not spelled, and a read or write of it spells nothing (`js::place::reaches_unit`).
        if let OpKind::BorrowView { root, path, .. }
        | OpKind::RawView { root, path, .. }
        | OpKind::Drop { root, path, .. } = &op.kind
        {
            let root_ty = match root {
                Root::Value(base) => func.values[*base].ty,
                Root::Cell(cell) => func.cells[*cell].ty,
            };
            let operand = matches!(root, Root::Value(base) if *base == value)
                || path
                    .iter()
                    .any(|proj| matches!(proj, Proj::Index(v) if *v == value));
            if operand && super::js::place::reaches_unit(self.table, root_ty, path) {
                return true;
            }
        }
        if purity == Purity::Effect && self.effect_operand_must_precede_container(value, op) {
            return true;
        }
        if self.cast_reads_reference_spelling(value, op) {
            return true;
        }
        if let OpKind::Intrinsic { name, args, .. } = &op.kind {
            let name_str = self.interns.str(*name).unwrap_or("");
            if name_str == "copy_nonoverlapping" && args.len() == 3 {
                if ((args[1] == value && args[0] != value && args[2] != value)
                    || (args[0] == value && args[1] != value && args[2] != value))
                    && self.is_copy_dst_byte_slice_view_chain(value)
                {
                    return false;
                }
                if purity != Purity::Effect
                    && args[0] == value
                    && args[1] != value
                    && args[2] != value
                    && self.is_copy_src_fresh_byte_array_chain(value, args[2])
                {
                    return false;
                }
            }
            return OperandEvaluation::intrinsic(name_str) == OperandEvaluation::Materialize;
        }
        if matches!(
            &op.kind,
            OpKind::SoaVec(soa) if soa.action.intrinsic_name().is_some()
        ) {
            return true;
        }
        if matches!(op.kind, OpKind::Host { .. }) {
            return true;
        }
        if let OpKind::Call {
            semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
            ..
        } = &op.kind
        {
            if let Some(intrinsic) = self
                .interns
                .str(*section)
                .and_then(HostIntrinsic::from_section)
            {
                let eval = match intrinsic {
                    HostIntrinsic::ObjLit
                    | HostIntrinsic::ArrLit
                    | HostIntrinsic::SlotGet
                    | HostIntrinsic::SlotSet
                    | HostIntrinsic::PropGet
                    | HostIntrinsic::PropSet
                    | HostIntrinsic::RawToJs
                    | HostIntrinsic::RawFromJs
                    | HostIntrinsic::OpaqueToJs
                    | HostIntrinsic::OpaqueFromJs
                    | HostIntrinsic::BoxVal
                    | HostIntrinsic::VecArr => OperandEvaluation::EagerOnce,
                    HostIntrinsic::Map(_) => OperandEvaluation::Materialize,
                    other => mires_jsast::host::HostOperation::from_marker(other.marker_name())
                        .map(|operation| operation.evaluation())
                        .unwrap_or(OperandEvaluation::Materialize),
                };
                return eval == OperandEvaluation::Materialize;
            }
        }
        // Descriptor and opaque host operations may look up a member, coerce a key, or
        // enter a catch boundary before their JavaScript argument positions are reached.
        // Their Rust arguments have already run outside those operations.
        if matches!(
            op.kind,
            OpKind::Call {
                semantic: CallSemantic::Host(_),
                ..
            }
        ) {
            return true;
        }
        if let OpKind::Binary {
            op: BinaryOp::Cmp, ..
        } = op.kind
        {
            return OperandEvaluation::comparison(BinaryOp::Cmp) == OperandEvaluation::Materialize;
        }
        // A discriminant may be a constant or a chain of tag tests. In either case the
        // original enum producer must execute once before selecting its discriminant.
        if matches!(op.kind, OpKind::Discriminant(_)) {
            return true;
        }
        // Unsizing an aggregate rebuilds its fields and can read the source for each one.
        if let OpKind::Cast {
            kind: CastKind::PointerCoercion | CastKind::DynUpcast { .. },
            from,
            ..
        } = op.kind
        {
            if matches!(
                self.table.get(self.table.peeled(from)).map(|ty| &ty.kind),
                Some(TypeKind::Adt { .. })
            ) {
                return true;
            }
        }
        if let OpKind::Repeat { v, .. } = &op.kind {
            let is_constant = self.scan.defs[v.0 as usize].is_some_and(|def| {
                let Def::Op(block, index) = def else {
                    return false;
                };
                func.blocks[block]
                    .op(index as usize)
                    .is_some_and(|op| matches!(op.kind, OpKind::Const(_)))
            });
            return OperandEvaluation::repeat(
                self.table.needs_clone(func.values[*v].ty),
                is_constant,
            ) == OperandEvaluation::Materialize;
        }
        if purity == Purity::Effect
            && matches!(
                self.table.pointer_form(func.values[value].ty),
                Some(PointerForm::Slot)
            )
        {
            match &op.kind {
                OpKind::Deref(pointer) | OpKind::StoreThrough { ptr: pointer, .. }
                    if *pointer == value =>
                {
                    return true;
                }
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(root),
                    path,
                    ..
                } if *root == value && matches!(path.first(), Some(Proj::Deref)) => {
                    return true;
                }
                _ => {}
            }
        }

        let OpKind::Copy(_) = op.kind else {
            return false;
        };
        let Some(result) = op.result else {
            return false;
        };
        let ty = func.values[result].ty;
        if let Some(&multi) = self.copy_multi_mention.get(&ty) {
            return multi;
        }
        if !self.table.needs_clone(ty) {
            self.copy_multi_mention.insert(ty, false);
            return false;
        }
        const PLACEHOLDER: &str = "$operand";
        let clone = crate::lower::js::value::clone_expr(
            self.table,
            self.interns,
            ty,
            crate::jsast::Expr::Ident(PLACEHOLDER.to_owned()),
        );
        let mut mentions = 0usize;
        crate::jsast::visit_idents(&crate::jsast::Stmt::ExprStmt(clone), &mut |ident| {
            if ident == PLACEHOLDER {
                mentions += 1;
            }
        });
        let multi = mentions > 1;
        self.copy_multi_mention.insert(ty, multi);
        multi
    }

    /// True iff an effectful operand (`Purity::Effect`) used as a mutable/cell/raw/drop place
    /// index (`arr[effect()] = ...`), stored RHS (`obj.cells[i] = effect()`), or non-receiver
    /// argument to a mutating standard container operation (`v.push(effect())`,
    /// `s.push_str(effect())`, `map.insert(k, effect())`) must execute before the container base,
    /// length, or buffer is evaluated in JS.
    fn effect_operand_must_precede_container(&self, value: ValueId, op: &Op) -> bool {
        let func = self.scan.func;
        match &op.kind {
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                path.iter()
                    .any(|proj| matches!(proj, Proj::Index(v) if *v == value))
                    && !matches!(
                        (root, path.as_slice()),
                        (Root::Value(rv), [Proj::Deref, Proj::Index(v)])
                            if *v == value
                                && matches!(
                                    super::js::value::kind(self.table, func.values[*rv].ty),
                                    Some(TypeKind::Reference { pointee, .. })
                                        if matches!(
                                            super::js::value::kind(
                                                self.table,
                                                self.table.peeled(*pointee)
                                            ),
                                            Some(TypeKind::Slice(_) | TypeKind::Array { .. })
                                        )
                                )
                    )
            }
            OpKind::Drop { path, .. } => path
                .iter()
                .any(|proj| matches!(proj, Proj::Index(v) if *v == value)),
            OpKind::SetField { v, .. } | OpKind::StoreThrough { v, .. } => *v == value,
            OpKind::Call {
                semantic: CallSemantic::Standard(_),
                args,
                ..
            } => {
                args.len() >= 2
                    && args[1..].contains(&value)
                    && args.first().is_some_and(|&recv| {
                        matches!(
                            super::js::value::kind(self.table, func.values[recv].ty),
                            Some(
                                TypeKind::Reference { mutable: true, .. }
                                    | TypeKind::RawPointer { .. }
                            )
                        )
                    })
            }
            OpKind::NativeMap(nm) => {
                if !nm.action.is_mutating() {
                    return false;
                }
                let map_op = nm.action.map_operand();
                let mut used_non_map = false;
                nm.action.for_each_use(&mut |u| {
                    if u == value && Some(u) != map_op {
                        used_non_map = true;
                    }
                });
                used_non_map
            }
            OpKind::NativeVec(nv) => {
                if !nv.effects().writes_mem() {
                    return false;
                }
                let recv = nv.action.vec_recv();
                let mut used_non_recv = false;
                nv.action.for_each_use(|u| {
                    if u == value && Some(u) != recv {
                        used_non_recv = true;
                    }
                });
                used_non_recv
            }
            OpKind::SoaVec(soa) => {
                if !soa.effects().writes_mem() {
                    return false;
                }
                let recv = soa.action.vec_recv();
                let mut used_non_recv = false;
                soa.action.for_each_use(|u| {
                    if u == value && Some(u) != recv {
                        used_non_recv = true;
                    }
                });
                used_non_recv
            }
            _ => false,
        }
    }

    /// Whether `op` is a reference-to-raw cast of `value` to a pointer to an aggregate, which
    /// `js::ptr::ref_to_raw` builds from the operand's *spelling* rather than its value.
    ///
    /// A reference to an aggregate is the object itself, and the raw pointer made from it is the
    /// object's one `__rt.box` slot. `ref_to_raw` reads the reference's expression, though: `x.f`
    /// becomes `{ buf: x, off: "f" }` and `x[i]` becomes `{ buf: x, off: i }`, the slot of the
    /// place that expression names. Spelled inline, a reference loaded from a field or an element
    /// is exactly such an expression, and the cast would answer the address of the field that
    /// *holds* the reference (`&a.r`, a `*const &P`) instead of the pointer stored in it. The
    /// operand is captured, so the cast sees a name. A raw view of a reference's pointee
    /// (`&raw const *r`, which is how rustc spells `r as *const P`) does not depend on the spelling
    /// (`js::place::Walk::object`), so only this cast (`js::rvalue::cast`) is left to guard here.
    ///
    /// No lowered program reaches it today: MIR's `PtrToPtr` is raw to raw, so a reference-typed
    /// operand only arrives from a JIR pass or a hand-built body. It is kept because the cast's
    /// lowering accepts one and would answer the field's slot silently;
    /// `js::tests::a_reference_to_raw_cast_reads_a_loaded_reference_through_a_name` builds the
    /// shape and is what exercises this rule.
    fn cast_reads_reference_spelling(&self, value: ValueId, op: &crate::jir::repr::Op) -> bool {
        use super::js::value::{is_raw, is_slot_pointee, pointee_of};
        let OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::FnPtrToPtr,
            v,
            from,
            to,
        } = &op.kind
        else {
            return false;
        };
        let table = self.table;
        *v == value
            && !is_raw(table, *from)
            && is_raw(table, *to)
            && pointee_of(table, *from).is_some_and(|pointee| {
                is_slot_pointee(table, pointee)
                    && table.is_indirect(pointee)
                    && table.unsized_tail(pointee).is_none()
            })
    }

    /// Whether the value `result`, defined by op `index` of `block` with effective purity
    /// `purity`, may be spelled at its single use: the use follows the definition in the same
    /// block or down a straight-line chain of blocks, and everything evaluated in between
    /// commutes with it (a pending expression cannot cross a statement that does not commute with
    /// it).
    fn inlinable(
        &mut self,
        result: ValueId,
        block: RBlockId,
        index: usize,
        op_kind: &OpKind,
        purity: Purity,
    ) -> bool {
        let func = self.scan.func;
        let use_ = match self.scan.uses[result.0 as usize].as_slice() {
            [u] => *u,
            _ => return false,
        };
        if matches!(use_.site, UseSite::AssertMsg(_)) {
            return false;
        }
        if self.scan.features.has_invoke() {
            if func.blocks[block].is_invoke_op(index)
                || use_.block != block
                || matches!(use_.site, UseSite::EdgeCopy(_))
            {
                return false;
            }
            // Keep operands of the protected operation (and edge copies) materialized before `try`.
            let use_block = &func.blocks[use_.block];
            if use_block.invoke_op().is_some()
                && use_
                    .site
                    .op_index()
                    .is_none_or(|pos| pos >= use_block.plain_ops.len())
            {
                return false;
            }
        }
        if use_.block == block && use_.site.op_index().is_some_and(|pos| pos <= index) {
            return false;
        }
        // A use or return of a zero-sized value reads `undefined`, so its producer must
        // execute at its definition instead of disappearing with that value. Synthetic views
        // can use the pointee type as a placeholder, including a zero-sized closure field.
        // They describe places, so the emitter must still fuse them into their dereference/store.
        if !matches!(
            op_kind,
            OpKind::BorrowView { .. } | OpKind::RawView { .. } | OpKind::SliceView { .. }
        ) && self.table.is_zst(func.values[result].ty)
        {
            return false;
        }
        // Do not inline an effectful producer into a dead (zero-use) or ZST value-producing
        // consumer (`let _ = ManuallyDrop::new(arc.clone())`): the consumer may be unnamed/omitted
        // at emission time, and keeping the effectful producer standalone avoids allocating a dead
        // wrapper object solely to execute the side effect.
        if purity == Purity::Effect {
            if let Some(use_op) = use_
                .site
                .op_index()
                .and_then(|pos| func.blocks[use_.block].op(pos))
            {
                if let Some(u_res) = use_op.result {
                    if self.scan.uses[u_res.0 as usize].is_empty()
                        || self.table.is_zst(func.values[u_res].ty)
                    {
                        return false;
                    }
                }
            }
        }
        if self.requires_captured_operand(result, &use_, purity) {
            return false;
        }
        // `Purity::Const` commutes with every intervening operation and scrutinee, so only
        // positional / straight-line-chain reachability needs to be checked.
        let need_commute = purity != Purity::Const;
        let mut epoch: Option<u32> = None;
        let mut check_slice = |this: &mut Self, b: RBlockId, start: usize, end: usize| {
            if !need_commute || start >= end {
                return true;
            }
            let n_vals = this.scan.func.values.len();
            let ep = *epoch.get_or_insert_with(|| this.bound_memo.next_epoch(n_vals));
            for i in start..end {
                let op = &this.scan.func.blocks[b].plain_ops[i];
                if !commutes(purity, this.bound(op, ep, 0)) {
                    return false;
                }
            }
            true
        };
        if use_.block == block {
            let end = use_.site.plain_ops_end(func.blocks[block].plain_ops.len());
            if !check_slice(self, block, index + 1, end) {
                return false;
            }
        } else {
            // Down the chain: the rest of the defining block, every block on the way, and the
            // start of the using block.
            let len = func.blocks[block].plain_ops.len();
            if !check_slice(self, block, index + 1, len) {
                return false;
            }
            let mut current = self.chain_next(block);
            let mut hops = 0;
            loop {
                let Some(b) = current else {
                    return false;
                };
                if b == use_.block {
                    let end = use_.site.plain_ops_end(func.blocks[b].plain_ops.len());
                    if !check_slice(self, b, 0, end) {
                        return false;
                    }
                    break;
                }
                hops += 1;
                let b_len = func.blocks[b].plain_ops.len();
                if hops > 8 || !check_slice(self, b, 0, b_len) {
                    return false;
                }
                current = self.chain_next(b);
            }
        }
        // An edge copy runs after the terminator's scrutinee is evaluated and only along the taken
        // branch. Never sink an effectful producer into a conditional branch's edge copy (that
        // would skip its side effects when another branch is taken).
        if matches!(use_.site, UseSite::EdgeCopy(_)) {
            if purity == Purity::Effect && !matches!(func.blocks[use_.block].term, RTerm::Goto(_)) {
                return false;
            }
            if need_commute {
                if let RTerm::Switch { scrut, .. } = &func.blocks[use_.block].term {
                    let scrut = *scrut;
                    let n_vals = func.values.len();
                    let ep = *epoch.get_or_insert_with(|| self.bound_memo.next_epoch(n_vals));
                    if !commutes(purity, self.value_bound(scrut, ep, 0)) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------
// Phase 3: NameAllocator -> Plan — value/cell/edge/invoke naming, scrutinees, ErrBox reuse
// ---------------------------------------------------------------------------------------------

/// Bitmask recording whether any external host global collides with synthetic local prefixes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GlobalPrefixFlags(u8);

impl GlobalPrefixFlags {
    const UNDERSCORE_DIGIT: u8 = 1 << 0;
    const DOLLAR: u8 = 1 << 1;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has_underscore_digit(self) -> bool {
        (self.0 & Self::UNDERSCORE_DIGIT) != 0
    }

    #[inline]
    const fn has_dollar(self) -> bool {
        (self.0 & Self::DOLLAR) != 0
    }
}

/// Collision scope checked when claiming a JavaScript identifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CollisionScope {
    /// Reject `CALLER_LOCATION_NAME`, reserved `_0.._L` MIR local slots, and previously claimed names.
    LocalOnly,
    /// Additionally reject every string in `Interns` (for `Invoke` / `catch` bindings that could
    /// shadow free identifiers inside a catch handler).
    AvoidInterns,
}

/// Phase 3: allocates unique JavaScript identifiers, sequentializes parallel edge copies, names
/// `Invoke` catch bindings, classifies switch scrutinees, and detects `ErrBox` reuse before
/// returning the finished [`Plan`].
struct NameAllocator<'a> {
    scan: &'a FuncScan<'a>,
    origins: Option<&'a OriginTable>,
    table: &'a TypeTable,
    interns: &'a Interns,
    /// O(1) mirror of `Plan::inline` (may un-inline an edge-copy cycle participant in `sequence_edge_copies`).
    inline_bits: Vec<bool>,
    /// Lookup-only set of names taken so far (excluding the virtual `_0.._L` range and
    /// `CALLER_LOCATION_NAME`).
    taken: HashSet<String>,
    /// Next `$n` suffix to try per colliding base name in [`Self::unique`].
    next_suffix: HashMap<String, u32>,
    global_prefixes: GlobalPrefixFlags,
    /// Virtual reservation for `_0.._L` MIR local spellings: `0` means bare `_index` is still
    /// available; `k >= 1` means the next suffix `_index$k` to assign (used directly without
    /// touching `taken` whenever `!global_prefixes.has_underscore_digit()`).
    reserved_local_next: Vec<u32>,
    /// Fast `OriginId -> first MIR local index` table built once in [`Self::assign_value_and_cell_names`].
    origin_to_local: OriginLocalLookup,
    plan: Plan,
}

impl<'a> NameAllocator<'a> {
    fn new(
        scan: &'a FuncScan<'a>,
        origins: Option<&'a OriginTable>,
        table: &'a TypeTable,
        interns: &'a Interns,
        inline: InlineResult,
    ) -> Self {
        let plan = Plan {
            physical_slices: inline.physical_slices,
            physical_slots: inline.physical_slots,
            fresh_allocs: inline.fresh_allocs,
            ..Plan::default()
        };
        Self {
            scan,
            origins,
            table,
            interns,
            inline_bits: inline.inline_bits,
            taken: HashSet::new(),
            next_suffix: HashMap::new(),
            global_prefixes: GlobalPrefixFlags::default(),
            reserved_local_next: Vec::new(),
            origin_to_local: OriginLocalLookup::Linear,
            plan,
        }
    }

    #[inline]
    fn is_inline(&self, value: ValueId) -> bool {
        self.inline_bits
            .get(value.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    fn unmark_inline(&mut self, value: ValueId) {
        if let Some(bit) = self.inline_bits.get_mut(value.0 as usize) {
            *bit = false;
        }
    }

    // -- names --------------------------------------------------------------------------------

    fn origin(&self, id: Option<OriginId>) -> Option<&'a crate::jir::origin::Origin> {
        let id = id?;
        self.origins.and_then(|origins| origins.origin(id))
    }

    /// The MIR local an origin id belongs to (the first local whose origin it is).
    fn local_of_origin(&self, id: Option<OriginId>) -> Option<usize> {
        let id = id?;
        match &self.origin_to_local {
            OriginLocalLookup::Empty => None,
            OriginLocalLookup::Linear => self
                .origins
                .and_then(|origins| origins.locals.iter().position(|local| *local == id)),
            OriginLocalLookup::Dense(map) => map
                .get(id.0 as usize)
                .copied()
                .filter(|&local| local != u32::MAX)
                .map(|local| local as usize),
            OriginLocalLookup::Sparse(map) => map.get(&id).copied(),
        }
    }

    /// The user's name for a value or cell with origin `id`, rescued into a JavaScript name.
    fn user_name(&self, id: Option<OriginId>) -> Option<(String, String)> {
        let origin = self.origin(id)?;
        let raw = self.interns.str(origin.local_name?)?;
        rescue(raw).map(|name| (name, raw.to_owned()))
    }

    fn unique(&mut self, base: String, scope: CollisionScope) -> String {
        if self.claim(&base, scope) {
            return base;
        }
        let start = self.next_suffix.get(&base).copied().unwrap_or(1);
        for n in start.. {
            let candidate = suffixed_u32(&base, n);
            if self.claim(&candidate, scope) {
                self.next_suffix.insert(base, n + 1);
                return candidate;
            }
        }
        base
    }

    /// Takes `name` unless an earlier name holds it or, under [`CollisionScope::AvoidInterns`],
    /// it is an interned string.
    fn claim(&mut self, name: &str, scope: CollisionScope) -> bool {
        if name == CALLER_LOCATION_NAME {
            return false;
        }
        if parse_underscore_index(name).is_some_and(|idx| idx < self.reserved_local_next.len()) {
            return false;
        }
        if self.taken.contains(name) {
            return false;
        }
        if scope == CollisionScope::AvoidInterns {
            crate::profile::bump(crate::profile::Counter::CatchReserveStrings);
            if self.interns.contains_str(name) {
                return false;
            }
        }
        self.taken.insert(name.to_owned())
    }

    /// Names each `Invoke`'s outcome flag, then the handler's exception and catch bindings.
    ///
    /// A catch binding also shadows free names in its handler, so these names avoid every
    /// interned string besides the names taken so far. The table is crate-sized and only a few
    /// `$`-prefixed candidates are asked about, so [`Self::claim`] checks `Interns` on demand
    /// under [`CollisionScope::AvoidInterns`] rather than copying the table into `taken`.
    fn name_invokes(&mut self) {
        if !self.scan.features.has_invoke() {
            return;
        }
        crate::profile::bump(crate::profile::Counter::CatchReserveCalls);
        let func = self.scan.func;
        let mut blocks = BTreeMap::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            if matches!(block.term, RTerm::Invoke { .. }) {
                let name = self.unique(
                    prefixed_usize("$invoke", block_id.0 as usize),
                    CollisionScope::AvoidInterns,
                );
                blocks.insert(block_id, name);
            }
        }
        if !blocks.is_empty() {
            let exception = self.unique("$exception".to_owned(), CollisionScope::AvoidInterns);
            let catch = self.unique("$caught".to_owned(), CollisionScope::AvoidInterns);
            self.plan.invoke = Some(InvokePlan {
                blocks,
                exception,
                catch,
            });
        }
    }

    /// Whether the value needs a name: an entry parameter, a block parameter, or an op result
    /// that is used and not inline.
    fn needs_name(&self, v: ValueId) -> bool {
        match self.scan.defs[v.0 as usize] {
            Some(Def::Param(_)) => true,
            Some(Def::Op(..)) => !self.is_inline(v) && !self.scan.uses[v.0 as usize].is_empty(),
            None => false,
        }
    }

    fn assign_value_and_cell_names(&mut self) {
        let func = self.scan.func;
        if self.scan.features.has_extern_host() {
            for op in func.blocks.iter().flat_map(|block| block.all_ops()) {
                let bytes = match &op.kind {
                    OpKind::Call {
                        semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                        ..
                    }
                    | OpKind::Host {
                        payload: HostPayload::Extern(bytes),
                        ..
                    } => *bytes,
                    _ => continue,
                };
                let Some(bytes) = self.interns.bytes(bytes) else {
                    continue;
                };
                let Ok(section) = std::str::from_utf8(bytes) else {
                    continue;
                };
                let Ok(descriptor) = crate::descriptor::Descriptor::decode(section) else {
                    continue;
                };
                if descriptor.root() != crate::descriptor::Root::Module
                    && !descriptor.acts_on_argument()
                {
                    if let Some(head) = descriptor.segments().first() {
                        self.plan.globals.insert((*head).to_owned());
                    }
                }
            }
            if !self.plan.globals.is_empty() {
                for global in &self.plan.globals {
                    if global.starts_with('_')
                        && global.as_bytes().get(1).is_some_and(u8::is_ascii_digit)
                    {
                        self.global_prefixes
                            .set(GlobalPrefixFlags::UNDERSCORE_DIGIT);
                    }
                    if global.starts_with('$') {
                        self.global_prefixes.set(GlobalPrefixFlags::DOLLAR);
                    }
                }
                self.taken.extend(self.plan.globals.iter().cloned());
            }
        }
        // The names nothing may take: reserved words and the globals the emitted code reads are
        // handled by `rescue`; the numbered spellings of every MIR local are reserved up front so
        // a user name that happens to read `_7` cannot take one.
        if let Some(origins) = self.origins {
            let num_locals = origins.locals.len();
            if num_locals == 0 {
                self.origin_to_local = OriginLocalLookup::Empty;
            } else {
                self.reserved_local_next = vec![0; num_locals];
                if self.global_prefixes.has_underscore_digit() {
                    for global in &self.plan.globals {
                        if let Some(idx) = parse_underscore_index(global) {
                            if let Some(slot) = self.reserved_local_next.get_mut(idx) {
                                *slot = 1;
                            }
                        }
                    }
                }
                if num_locals <= 16 {
                    self.origin_to_local = OriginLocalLookup::Linear;
                } else {
                    let origin_len = origins.origins.len();
                    let all_in_bounds = origin_len > 0
                        && origins.locals.iter().all(|&oid| {
                            oid == super::plan::NO_ORIGIN || (oid.0 as usize) < origin_len
                        });
                    if all_in_bounds {
                        let mut dense = vec![u32::MAX; origin_len];
                        for (idx, &oid) in origins.locals.iter().enumerate() {
                            if oid != super::plan::NO_ORIGIN && dense[oid.0 as usize] == u32::MAX {
                                dense[oid.0 as usize] = idx as u32;
                            }
                        }
                        self.origin_to_local = OriginLocalLookup::Dense(dense);
                    } else {
                        let mut sparse = HashMap::with_capacity(num_locals);
                        for (idx, &oid) in origins.locals.iter().enumerate() {
                            if oid != super::plan::NO_ORIGIN {
                                sparse.entry(oid).or_insert(idx);
                            }
                        }
                        self.origin_to_local = OriginLocalLookup::Sparse(sparse);
                    }
                }
            }
        } else {
            self.origin_to_local = OriginLocalLookup::Empty;
        }
        let caller_location = func.sig.abi.caller_location;
        // Entry parameters first, in order.
        let num_params = func.params().len();
        for index in 0..num_params {
            let param = func.params()[index];
            let name = if caller_location && index + 1 == num_params {
                CALLER_LOCATION_NAME.to_owned()
            } else {
                self.fresh_name(origin_opt(func.values[param].origin), Some(param))
            };
            self.plan.names.insert(param, name);
        }
        // Then every other value that needs a name, in id order.
        for (v, def) in func.values.iter_enumerated() {
            if !self.needs_name(v) {
                continue;
            }
            if num_params > 0
                && (if num_params <= 16 {
                    func.params().contains(&v)
                } else {
                    self.plan.names.contains_key(&v)
                })
            {
                continue;
            }
            let name = self.fresh_name(origin_opt(def.origin), Some(v));
            self.plan.names.insert(v, name);
        }
        // Cells: a cell that holds an entry parameter shares the parameter's name.
        let mut param_cells: BTreeMap<CellId, ValueId> = BTreeMap::new();
        if !func.cells.is_empty() {
            if let Some(entry) = func.blocks.first() {
                let mut touched: Vec<bool> = vec![false; func.cells.len()];
                for op in entry.all_ops() {
                    match &op.kind {
                        OpKind::CellAlloc(_) => {}
                        OpKind::CellStore { cell, v }
                            if !touched.get(cell.0 as usize).copied().unwrap_or(false) =>
                        {
                            if let Some(slot) = touched.get_mut(cell.0 as usize) {
                                *slot = true;
                            }
                            // The prelude's store of a parameter into its own cell: the parameter is
                            // read nowhere else, and (when origins are known) the cell is the
                            // parameter's local. `x = [x]` is then a rebinding nothing observes.
                            let same_local = func.values[*v].origin == func.cells[*cell].origin;
                            if func.params().contains(v)
                                && self.scan.uses[v.0 as usize].len() == 1
                                && same_local
                                && !param_cells.values().any(|p| p == v)
                            {
                                param_cells.insert(*cell, *v);
                            }
                        }
                        other => {
                            // Any other touch of a cell (a load, a borrow, a store of a non-parameter)
                            // ends the prelude for it.
                            if let Some(cell) = cells_touched(other) {
                                if let Some(slot) = touched.get_mut(cell.0 as usize) {
                                    *slot = true;
                                }
                            }
                        }
                    }
                }
            }
            for (id, cell) in func.cells.iter_enumerated() {
                let name = match param_cells.get(&id) {
                    Some(param) => self.plan.names[param].clone(),
                    None => self.fresh_name(origin_opt(cell.origin), None),
                };
                self.plan.cell_names.insert(id, name);
            }
        }
        self.plan.param_cells = param_cells;
    }

    /// A fresh unique name for a value or cell with origin `origin`: the user's name when it
    /// has one, `_N` after its MIR local when known, `$v{id}` (or `$cell`) otherwise.
    fn fresh_name(&mut self, origin: Option<OriginId>, value: Option<ValueId>) -> String {
        if let Some((base, raw)) = self.user_name(origin) {
            let name = self.unique(base, CollisionScope::LocalOnly);
            if name != raw {
                self.plan.source_names.push((name.clone(), raw));
            }
            return name;
        }
        if let Some(local) = self.local_of_origin(origin) {
            // The numbered spelling was reserved for its first value; later values of the same
            // local get suffixes. Since `rescue` prefixes `_[0-9]` with `x` and no other generated
            // namespace starts with `_[0-9]`, `_local` and `_local$k` are disjoint from `taken`
            // whenever no global starts with `_[0-9]`.
            if let Some(next_slot) = self.reserved_local_next.get_mut(local) {
                let next = *next_slot;
                if next == 0 {
                    *next_slot = 1;
                    return prefixed_usize("_", local);
                }
                if !self.global_prefixes.has_underscore_digit() {
                    *next_slot = next + 1;
                    return prefixed_local_suffixed(local, next);
                }
            }
            let base = prefixed_usize("_", local);
            return self.unique(base, CollisionScope::LocalOnly);
        }
        let Some(value) = value else {
            return self.unique("$cell".to_owned(), CollisionScope::LocalOnly);
        };
        let base = prefixed_usize("$v", value.0 as usize);
        if !self.global_prefixes.has_dollar() {
            return base;
        }
        self.unique(base, CollisionScope::LocalOnly)
    }

    // -- copies -------------------------------------------------------------------------------

    /// The names an inline value's expression reads: the non-inline values it (transitively)
    /// mentions.
    fn read_set(&self, v: ValueId, out: &mut SmallReadSet, depth: usize) {
        if depth > 64 {
            return;
        }
        if !self.is_inline(v) {
            out.insert(v);
            return;
        }
        if let Some(Def::Op(block, index)) = self.scan.defs[v.0 as usize] {
            if let Some(op) = self.scan.func.blocks[block].op(index as usize) {
                op.kind.for_each_use(|operand| {
                    self.read_set(operand, out, depth + 1);
                });
            }
        }
    }

    fn sequence_edge_copies(&mut self) {
        let func = self.scan.func;
        let mut edges: Vec<(EdgeKey, RBlockId, &'a [ValueId])> = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let mut edge_idx = 0u32;
            block.term.for_each_target(|edge| {
                if !edge.args.is_empty() {
                    edges.push((
                        EdgeKey::new(block_id, edge_idx),
                        edge.block,
                        edge.args.as_slice(),
                    ));
                }
                edge_idx += 1;
            });
        }
        // Group consecutive edges from the same block sharing identical `(to, args)` so large
        // switches only sequentialize each distinct copy list once while still populating every
        // `EdgeKey` (allowing `structure.rs` to look up cases in any order, e.g. bool switches).
        type EdgeCopyCache<'a> = Vec<((RBlockId, &'a [ValueId]), Vec<EdgeCopy>)>;
        let mut prev_block: Option<RBlockId> = None;
        let mut block_cache: EdgeCopyCache<'a> = Vec::new();
        for (edge_key, to, args) in edges {
            if prev_block != Some(edge_key.from) {
                prev_block = Some(edge_key.from);
                block_cache.clear();
            }
            if let Some((_, cached)) = block_cache.iter().find(|(k, _)| *k == (to, args)) {
                if !cached.is_empty() {
                    self.plan.copies.insert(edge_key, cached.clone());
                }
                continue;
            }
            let params: &'a [ValueId] = func.blocks[to].params.as_slice();
            // Retry after un-inlining a source that would need a temporary.
            let sequence = loop {
                match self.sequence(params, args) {
                    Ok(copies) => break copies,
                    Err(v) => {
                        self.unmark_inline(v);
                        let origin = origin_opt(func.values[v].origin);
                        let name = self.fresh_name(origin, Some(v));
                        self.plan.names.insert(v, name);
                    }
                }
            };
            block_cache.push(((to, args), sequence.clone()));
            if !sequence.is_empty() {
                self.plan.copies.insert(edge_key, sequence);
            }
        }
    }

    /// Sequentializes the parallel copy `params = args`. `Err(v)` names an inline source that
    /// has to be declared before the edge can be sequenced.
    fn sequence(&mut self, params: &[ValueId], args: &[ValueId]) -> Result<Vec<EdgeCopy>, ValueId> {
        let mut pairs: Vec<(ValueId, ValueId)> = Vec::new();
        for (&dst, &src) in params.iter().zip(args) {
            // `x = x` says nothing.
            if dst != src {
                pairs.push((dst, src));
            }
        }
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        if pairs.len() == 1 {
            let (dst, src) = pairs[0];
            return Ok(vec![EdgeCopy {
                dst: CopyOperand::Value(dst),
                src: CopyOperand::Value(src),
            }]);
        }
        // A pending copy: destination, source, and what the source reads.
        struct Pending {
            dst: ValueId,
            src: CopyOperand,
            reads: SmallReadSet,
            /// The inline source value, when the copy's source is spelled inline.
            inline: Option<ValueId>,
        }
        let mut pending: Vec<Pending> = Vec::with_capacity(pairs.len());
        for (dst, src) in pairs {
            let mut reads = SmallReadSet::Empty;
            self.read_set(src, &mut reads, 0);
            let inline = self.is_inline(src).then_some(src);
            pending.push(Pending {
                dst,
                src: CopyOperand::Value(src),
                reads,
                inline,
            });
        }
        let mut out = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            // A copy whose destination no other pending copy still reads can go now.
            let ready = pending.iter().position(|copy| {
                !pending
                    .iter()
                    .any(|other| !std::ptr::eq(other, copy) && other.reads.contains(copy.dst))
            });
            if let Some(index) = ready {
                let copy = pending.remove(index);
                out.push(EdgeCopy {
                    dst: CopyOperand::Value(copy.dst),
                    src: copy.src,
                });
                continue;
            }
            // Every destination is still read: a cycle. Save the first destination's old value
            // in a temporary and let its readers read that instead. A reader spelled inline
            // cannot be redirected: it is declared and the edge sequenced again.
            let victim = pending[0].dst;
            if let Some(reader) = pending
                .iter()
                .find(|copy| copy.reads.contains(victim) && copy.inline.is_some())
            {
                return Err(reader.inline.expect("checked"));
            }
            let temp = self.plan.copy_temps.len() as u32;
            let name = self.unique(
                prefixed_usize("$c", temp as usize),
                CollisionScope::LocalOnly,
            );
            self.plan.copy_temps.push(name);
            out.push(EdgeCopy {
                dst: CopyOperand::Temp(temp),
                src: CopyOperand::Value(victim),
            });
            for copy in pending.iter_mut() {
                if copy.reads.remove(victim) {
                    // A plain-name source that read the victim now reads the temporary.
                    if copy.src == CopyOperand::Value(victim) {
                        copy.src = CopyOperand::Temp(temp);
                    }
                }
            }
        }
        Ok(out)
    }

    // -- scrutinees ---------------------------------------------------------------------------

    fn analyze_scrutinees(&mut self) {
        let func = self.scan.func;
        // A `Discriminant` of a tagged, multi-variant enum whose every use is a
        // switch scrutinee reads the tag directly.
        for &(result, base) in &self.scan.discriminants {
            let base_ty = func.values[base].ty;
            if !matches!(
                self.table.enum_repr(base_ty),
                Some(
                    EnumRepr::Wire(WireEnumRepr::Tag { .. })
                        | EnumRepr::Specialized(
                            SpecializedEnumRepr::IntTag { .. }
                                | SpecializedEnumRepr::NullNiche { .. }
                                | SpecializedEnumRepr::SentinelNiche { .. }
                                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                                | SpecializedEnumRepr::ErrBox { .. }
                                | SpecializedEnumRepr::TypeofUnion(_)
                                | SpecializedEnumRepr::TaggedInt(_)
                        )
                )
            ) {
                continue;
            }
            if !has_multiple_variants(self.table, base_ty) {
                continue;
            }
            let uses = &self.scan.uses[result.0 as usize];
            let all_switches = !uses.is_empty()
                && uses.iter().all(|use_| {
                    use_.site == UseSite::Terminator
                        && matches!(
                            &func.blocks[use_.block].term,
                            RTerm::Switch { scrut, .. } if *scrut == result
                        )
                });
            if all_switches {
                self.plan.tag_values.insert(result);
            }
        }
        for (block_id, block) in func.blocks.iter_enumerated() {
            let RTerm::Switch {
                scrut, scrut_ty, ..
            } = &block.term
            else {
                continue;
            };
            let tag_enum =
                if !self.plan.tag_values.is_empty() && self.plan.tag_values.contains(scrut) {
                    match self.scan.defs[scrut.0 as usize] {
                        Some(Def::Op(b, index)) => {
                            match func.blocks[b].op(index as usize).map(|op| &op.kind) {
                                Some(OpKind::Discriminant(base)) => Some(func.values[*base].ty),
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
            self.plan.scrutinees.insert(
                block_id,
                RScrut::Value {
                    value: *scrut,
                    ty: *scrut_ty,
                    tag_enum,
                },
            );
        }
    }

    /// Identifies `ErrBox` `Err(e)` constructions (`Aggregate(Result<B, E>, err_variant, [e])`)
    /// whose payload was extracted directly from another `ErrBox` (`Field(src, Some(src_err), 0)`)
    /// so JS lowering can reuse `src` directly without allocating a fresh `new $er(e)` on `?`.
    fn detect_reuse_err(&mut self) {
        let func = self.scan.func;
        for block in &func.blocks {
            for op in &block.plain_ops {
                let Some(res) = op.result else {
                    continue;
                };
                let OpKind::Aggregate {
                    ty,
                    variant,
                    active_field: None,
                    fields,
                } = &op.kind
                else {
                    continue;
                };
                if fields.len() != 1 {
                    continue;
                }
                if self
                    .table
                    .get(*ty)
                    .is_none_or(|d| d.js.transparent.is_some())
                {
                    continue;
                }
                let Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                    err_variant,
                    err_field: FieldIdx(0),
                    ..
                })) = self.table.enum_repr(*ty)
                else {
                    continue;
                };
                if *variant != err_variant.as_u32() {
                    continue;
                }
                let payload = fields[0];
                let mut cur = payload;
                let mut chain_single_use = true;
                for _ in 0..8 {
                    if self.scan.uses[cur.0 as usize].len() != 1 {
                        chain_single_use = false;
                    }
                    let Some(Def::Op(b, idx)) =
                        self.scan.defs.get(cur.0 as usize).copied().flatten()
                    else {
                        break;
                    };
                    match func.blocks[b].op(idx as usize).map(|o| &o.kind) {
                        Some(OpKind::Move(inner) | OpKind::Copy(inner)) => cur = *inner,
                        Some(OpKind::Aggregate {
                            ty: agg_ty,
                            variant: agg_v,
                            active_field: None,
                            fields: agg_fields,
                        }) => {
                            let agg_peeled = self.table.peeled(*agg_ty);
                            if let Some((_, some_v, some_f)) = self
                                .table
                                .enum_repr(agg_peeled)
                                .and_then(EnumRepr::niche_variants)
                            {
                                if *agg_v == some_v.as_u32() {
                                    if let Some(&inner) = agg_fields.get(some_f.as_usize()) {
                                        cur = inner;
                                        continue;
                                    }
                                }
                            }
                            if let Some(tf) = self.table.transparent_field(*agg_ty) {
                                if let Some(&inner) = agg_fields.get(tf.field.as_usize()) {
                                    cur = inner;
                                    continue;
                                }
                            }
                            break;
                        }
                        Some(OpKind::Field {
                            base,
                            variant: fv,
                            field: ff,
                        }) => {
                            let base_ty = func.values[*base].ty;
                            if self
                                .table
                                .field(base_ty, fv.map(VariantIdx), FieldIdx(*ff))
                                .is_some_and(|fd| fd.key == FieldKey::Transparent)
                            {
                                cur = *base;
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                let extracted = cur;
                let Some(Def::Op(ext_block, ext_idx)) =
                    self.scan.defs.get(extracted.0 as usize).copied().flatten()
                else {
                    continue;
                };
                let Some(OpKind::Field {
                    base: src,
                    variant: Some(src_v),
                    field: src_f,
                }) = func.blocks[ext_block].op(ext_idx as usize).map(|o| &o.kind)
                else {
                    continue;
                };
                let src = *src;
                if self.is_inline(src) || func.values[src].carrier != Carrier::Baseline {
                    continue;
                }
                let src_peeled = self.table.peeled(func.values[src].ty);
                let Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                    ok_variant: src_ok_v,
                    err_variant: src_err_v,
                    err_field: src_err_f,
                    ..
                })) = self.table.enum_repr(src_peeled)
                else {
                    continue;
                };
                if *src_v != src_err_v.as_u32() || *src_f != src_err_f.as_u32() {
                    continue;
                }
                if self.table.peeled(func.values[extracted].ty)
                    != self.table.peeled(func.values[payload].ty)
                {
                    continue;
                }
                let both_immutable =
                    !self.table.needs_clone(src_peeled) && !self.table.needs_clone(*ty);
                if !both_immutable {
                    if !chain_single_use || self.scan.uses[extracted.0 as usize].len() != 1 {
                        continue;
                    }
                    let src_uniquely_owned = self.table.needs_clone(src_peeled)
                        || match self.scan.defs.get(src.0 as usize).copied().flatten() {
                            Some(Def::Op(sb, si)) => matches!(
                                func.blocks[sb].op(si as usize).map(|o| &o.kind),
                                Some(OpKind::Call { .. } | OpKind::Aggregate { .. })
                            ),
                            _ => false,
                        };
                    if !src_uniquely_owned {
                        continue;
                    }
                    let all_uses_non_conflicting = self.scan.uses[src.0 as usize].iter().all(|u| {
                        let UseSite::Op(op_i) = u.site else {
                            return false;
                        };
                        if u.block == ext_block && op_i == ext_idx {
                            return true;
                        }
                        match func.blocks[u.block].op(op_i as usize).map(|o| &o.kind) {
                            Some(OpKind::Discriminant(b)) if *b == src => true,
                            Some(OpKind::Field {
                                base: b,
                                variant: Some(v),
                                ..
                            }) if *b == src && *v == src_ok_v.as_u32() => true,
                            Some(OpKind::Drop {
                                root: Root::Value(b),
                                glue: crate::jir::semantic::DropGlue::None,
                                ..
                            }) if *b == src => true,
                            _ => false,
                        }
                    });
                    if !all_uses_non_conflicting {
                        continue;
                    }
                }
                self.plan.reuse_err_sources.insert(res, src);
            }
        }
    }

    // -- finishing ----------------------------------------------------------------------------

    fn finish(mut self) -> Plan {
        self.plan.inline = self
            .inline_bits
            .iter()
            .enumerate()
            .filter_map(|(i, &is_inlined)| is_inlined.then_some(ValueId(i as u32)))
            .collect();
        let params = self.scan.func.params();
        if params.len() <= 16 {
            for &v in self.plan.names.keys() {
                if !params.contains(&v) {
                    self.plan.declared_order.push(v);
                }
            }
        } else {
            let param_set: HashSet<ValueId> = params.iter().copied().collect();
            for &v in self.plan.names.keys() {
                if !param_set.contains(&v) {
                    self.plan.declared_order.push(v);
                }
            }
        }
        self.plan
    }
}

/// Whether `kind` consumes the fat-slice `value` without needing its record identity.
fn slice_use_allowed(
    kind: &OpKind,
    value: ValueId,
    result: Option<ValueId>,
    candidates: &[bool],
) -> bool {
    match kind {
        OpKind::Copy(source) | OpKind::Move(source) => {
            *source == value && result.is_some_and(|result| candidates[result.0 as usize])
        }
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v,
            ..
        }
        | OpKind::Deref(v) => *v == value,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ..
        } => *l == value,
        // Pointer lowering immediately projects the data pointer from this logical slice. jsast
        // folds its `buf`/`off` member reads to the scalar lanes. If the cast result itself needs
        // a name, that result is the real canonical materialization boundary.
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v,
            ..
        } => *v == value,
        OpKind::SliceView { ptr, .. } => *ptr == value,
        OpKind::BorrowView {
            root: Root::Value(root),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(root),
            path,
            ..
        } => *root == value && matches!(path.first(), Some(Proj::Deref)),
        _ => false,
    }
}

/// True iff `from -> to` is a plain same-element slice-to-element cast (`&/* [E] -> *const/mut E`),
/// excluding fixed-size array and Tier-1 `BYTE_LAYOUT` union window targets.
fn same_elem_slice_to_slot(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    table
        .pointee(from)
        .and_then(|pt| table.get(table.peeled(pt)))
        .zip(table.pointee(to))
        .is_some_and(|(from_pt, to_pt)| {
            let TypeKind::Slice(from_elem) = from_pt.kind else {
                return false;
            };
            let to_peeled = table.peeled(to_pt);
            !matches!(
                table.get(to_peeled).map(|d| &d.kind),
                Some(TypeKind::Array { .. })
            ) && super::js::byte_layout_union::byte_layout_union_size_table(table, to_pt).is_none()
                && table.peeled(from_elem) == to_peeled
        })
}

/// True iff `from -> to` is an identity cast between two plain `PointerForm::Slot` pointers with
/// the exact same non-indirect, non-transparent-union pointee (`*mut T -> *const T`, `&T -> *const T`).
fn same_plain_slot_pointee(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if table.pointer_form(from) != Some(PointerForm::Slot)
        || table.pointer_form(to) != Some(PointerForm::Slot)
        || table.crosses_transparent_union(from)
        || table.crosses_transparent_union(to)
    {
        return false;
    }
    table
        .pointee(from)
        .zip(table.pointee(to))
        .is_some_and(|(fp, tp)| {
            fp == tp && !table.crosses_transparent_union(fp) && !table.is_indirect(fp)
        })
}

/// The `CellAlloc` ops that must create their cell's container ([`Plan::fresh_allocs`]).
///
/// A cell is storage, and an aggregate's storage is its JavaScript object, so bringing an
/// aggregate cell into existence is making its container -- but only where something writes into
/// that storage before a whole store replaces it: a mutable view rooted at the cell with a path
/// (how `ssa.rs` spells a field, element or variant write into a cell), or a `SetDiscriminant` or
/// `SetField` on a load of the cell (how it sets the variant of a whole one). That is the shape
/// `lower/assembly.rs` gives a `CellAlloc` for. Everywhere else, which is nearly every cell, the
/// container would be dead and the alloc emits nothing: a read before any store is
/// only a drop-flag-guarded path that never runs. A backward liveness over the function: such a
/// write needs the container, a store or another alloc ends the question.
pub fn fresh_cell_allocs(func: &Func, table: &TypeTable) -> BTreeSet<(RBlockId, u32)> {
    let mut fresh = BTreeSet::new();
    if func.cells.is_empty() {
        return fresh;
    }
    let candidate: Vec<bool> = func
        .cells
        .iter()
        .map(|cell| !cell.boxed && super::js::value::fresh_container(table, cell.ty).is_some())
        .collect();
    if !candidate.iter().any(|candidate| *candidate) {
        return fresh;
    }
    let is_candidate = |cell: CellId| candidate.get(cell.0 as usize).copied().unwrap_or(false);
    // The candidate cell each `CellLoad` result reads, for the writes made on a loaded whole value.
    let mut loads: Vec<Option<CellId>> = Vec::new();
    let mut has_mut_view = false;
    let mut has_set_op = false;
    let mut has_candidate_load = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellLoad(cell) if is_candidate(*cell) => {
                    if let Some(result) = op.result {
                        if loads.is_empty() {
                            loads.resize(func.values.len(), None);
                        }
                        if let Some(slot) = loads.get_mut(result.0 as usize) {
                            *slot = Some(*cell);
                            has_candidate_load = true;
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if !path.is_empty() && is_candidate(*cell) => {
                    has_mut_view = true;
                }
                OpKind::SetDiscriminant { .. } | OpKind::SetField { .. } => {
                    has_set_op = true;
                }
                _ => {}
            }
        }
    }
    if !has_mut_view && (!has_set_op || !has_candidate_load) {
        return fresh;
    }

    let words = func.cells.len().div_ceil(64);
    let set_bit = |bits: &mut [u64], cell: CellId| {
        let idx = cell.0 as usize;
        bits[idx >> 6] |= 1u64 << (idx & 63);
    };
    let clear_bit = |bits: &mut [u64], cell: CellId| {
        let idx = cell.0 as usize;
        bits[idx >> 6] &= !(1u64 << (idx & 63));
    };
    let has_bit = |bits: &[u64], cell: CellId| -> bool {
        let idx = cell.0 as usize;
        (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    };

    let transfer = |kind: &OpKind, need: &mut [u64]| match kind {
        OpKind::CellAlloc(cell) | OpKind::CellStore { cell, .. } => {
            if (cell.0 as usize) < func.cells.len() {
                clear_bit(need, *cell);
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path,
            mutable: true,
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            path,
            mutable: true,
        } if !path.is_empty() && is_candidate(*cell) => {
            set_bit(need, *cell);
        }
        OpKind::SetDiscriminant { base, .. } | OpKind::SetField { base, .. } => {
            if let Some(cell) = loads.get(base.0 as usize).copied().flatten() {
                set_bit(need, cell);
            }
        }
        _ => {}
    };

    let block_need = |block_id: RBlockId,
                      block: &crate::jir::repr::RBlock,
                      need_in: &[u64],
                      need: &mut [u64],
                      fresh: &mut Option<&mut BTreeSet<(RBlockId, u32)>>| {
        need.fill(0);
        block.term.for_each_succ(|successor| {
            let start = successor.0 as usize * words;
            if let Some(succ_slice) = need_in.get(start..start + words) {
                for (dst, &src) in need.iter_mut().zip(succ_slice) {
                    *dst |= src;
                }
            }
        });
        for (index, op) in block.all_ops().enumerate().rev() {
            if let (OpKind::CellAlloc(cell), Some(fresh)) = (&op.kind, fresh.as_deref_mut()) {
                if (cell.0 as usize) < func.cells.len() && has_bit(need, *cell) {
                    fresh.insert((block_id, index as u32));
                }
            }
            transfer(&op.kind, need);
        }
    };

    let mut need_in: Vec<u64> = vec![0; func.blocks.len() * words];
    let mut scratch: Vec<u64> = vec![0; words];
    let mut changed = true;
    while changed {
        changed = false;
        for (block_id, block) in func.blocks.iter_enumerated().rev() {
            block_need(block_id, block, &need_in, &mut scratch, &mut None);
            let start = block_id.0 as usize * words;
            let dst = &mut need_in[start..start + words];
            if dst != scratch.as_slice() {
                dst.copy_from_slice(&scratch);
                changed = true;
            }
        }
    }
    for (block_id, block) in func.blocks.iter_enumerated() {
        block_need(
            block_id,
            block,
            &need_in,
            &mut scratch,
            &mut Some(&mut fresh),
        );
    }
    fresh
}

/// The cell an op touches (loads, stores, borrows, drops), if any.
fn cells_touched(kind: &OpKind) -> Option<CellId> {
    match kind {
        OpKind::CellAlloc(cell)
        | OpKind::CellLoad(cell)
        | OpKind::CellStore { cell, .. }
        | OpKind::BorrowView {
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

/// Whether `kind` uses `value` as storage rather than only reading it: it writes a field or the
/// variant of `value` in place (`SetField`/`SetDiscriminant` with `value` as `base`), or it takes
/// a view of a place inside `value` itself (a `BorrowView`/`RawView`/`Drop` rooted at `value`
/// whose path never dereferences), through which a later store, or a callee/drop glue handed the
/// view, may write.
///
/// Such a use needs `value` declared. Inlining substitutes a value's defining expression for its
/// name, which is sound for a read: the expression evaluates to the value. A write lands in
/// whatever the spelled expression designates instead, and an inline value has no storage of its
/// own to designate. The expression of a `Copy` that clones is a fresh `{ x: s.x, y: s.y }`, which
/// `jsast::member`'s read-only fold turns into the source's own field (`s.x = 99`); a `Copy` that
/// does not clone, or an `Aggregate`, spells the very names and places it was built from, so the
/// write overwrites one of them (`n = 99`, `table[i] = 99`) or fails to form a slot for a direct
/// field (e.g. a field-projected `Drop` after `drop_inline`).
///
/// A view counts whatever its mutability. A shared reference writes through interior mutability
/// (`Cell::set`, `RefCell::borrow_mut`, an atomic store, `UnsafeCell::get`), and a raw pointer is
/// written once it is cast to `*mut` (`UnsafeCell::raw_get`). Whether the place holds an
/// `UnsafeCell` is not a fact the type table records, and after MIR inlining the write is a store
/// in this very body (`let q = C { a: Cell::new(n), b: m }; q.a.set(99)` wrote `n = 99`).
fn uses_as_storage(kind: &OpKind, value: ValueId) -> bool {
    match kind {
        OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => *base == value,
        OpKind::BorrowView {
            root: Root::Value(root),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(root),
            path,
            ..
        }
        | OpKind::Drop {
            root: Root::Value(root),
            path,
            ..
        } => *root == value && !path.iter().any(|proj| matches!(proj, Proj::Deref)),
        _ => false,
    }
}

/// Whether the enum's layout tells its variants apart at run time: a direct tag on every variant,
/// or a niche.
fn has_multiple_variants(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(descriptor) = table.get(peeled) else {
        return false;
    };
    match &descriptor.kind {
        TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Enum { tag_layout, .. },
            ..
        } => !tag_layout.is_untagged(),
        TypeKind::Coroutine(_) => true,
        _ => false,
    }
}

/// Globals the emitted JavaScript reads, which a local of the same name would shadow.
fn is_reserved_global(name: &str) -> bool {
    matches!(
        name,
        "__rt"
            | "Array"
            | "ArrayBuffer"
            | "BigInt"
            | "BigInt64Array"
            | "BigUint64Array"
            | "Boolean"
            | "CompressionStream"
            | "DataView"
            | "DecompressionStream"
            | "Error"
            | "Float32Array"
            | "Float64Array"
            | "Infinity"
            | "Int16Array"
            | "Int32Array"
            | "Int8Array"
            | "Map"
            | "Math"
            | "NaN"
            | "Number"
            | "Object"
            | "Set"
            | "String"
            | "Symbol"
            | "Uint16Array"
            | "Uint32Array"
            | "Uint8Array"
            | "Uint8ClampedArray"
            | "WeakMap"
            | "WeakSet"
            | "arguments"
            | "bb"
            | "console"
            | "eval"
            | "globalThis"
            | "undefined"
    )
}

/// Turns a Rust binding name into one that is safe to declare beside the backend's own names.
/// `None` leaves the value numbered.
pub fn rescue(raw: &str) -> Option<String> {
    if raw.is_empty() || raw == "_" {
        return None;
    }
    let mut name = jsast::sanitize_ident(raw);
    let looks_like_local =
        name.starts_with('_') && name[1..].starts_with(|c: char| c.is_ascii_digit());
    if name.starts_with('$') || looks_like_local {
        name.insert(0, 'x');
    }
    if is_reserved_global(name.as_str()) {
        name.push('_');
    }
    Some(name)
}

/// The values a `Proj` path reads, for callers that inspect a view's operands.
#[expect(
    dead_code,
    reason = "public helper preserved for callers that inspect a view's operand uses"
)]
pub fn path_uses(path: &[Proj]) -> Vec<ValueId> {
    path.iter()
        .filter_map(|proj| match proj {
            Proj::Index(v) => Some(*v),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rescued_names_stay_out_of_the_backend_namespaces() {
        assert_eq!(rescue("count").as_deref(), Some("count"));
        assert_eq!(rescue("_").as_deref(), None);
        assert_eq!(rescue("").as_deref(), None);
        assert_eq!(rescue("_0").as_deref(), Some("x_0"));
        assert_eq!(rescue("bb").as_deref(), Some("bb_"));
        assert_eq!(rescue("__rt").as_deref(), Some("__rt_"));
        assert_eq!(rescue("class").as_deref(), Some("_class"));
        assert_eq!(rescue("$weird").as_deref(), Some("x$weird"));
        assert_eq!(rescue("_unused").as_deref(), Some("_unused"));
    }

    /// Two `Invoke`s (blocks 0 and 1) whose unwind edges share one handler.
    fn invoking() -> Func {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, FuncBuilder, RCallee, ThrowingOpKind};
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, DefinitionId, InlineHint, ItemId, Signature,
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: TypeId(0),
        };
        let mut b = FuncBuilder::new(item, sig);
        let entry = FuncBuilder::ENTRY;
        let second = b.block();
        let done = b.block();
        let handler = b.block();
        let nop_call = || ThrowingOpKind::Call {
            callee: RCallee::Nop,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        };
        b.invoke_effect(
            entry,
            nop_call(),
            OriginId(0),
            BlockTarget::bare(second),
            BlockTarget::bare(handler),
        );
        b.invoke_effect(
            second,
            nop_call(),
            OriginId(0),
            BlockTarget::bare(done),
            BlockTarget::bare(handler),
        );
        b.terminate(done, RTerm::Return(None));
        b.terminate(handler, RTerm::Throw(None));
        b.finish()
    }

    fn catch_names(plan: &Plan) -> Option<InvokePlan> {
        plan.invoke.clone()
    }

    /// The catch-name reservation as it was before the interned strings were consulted lazily:
    /// every one of them copied into `taken`, then named through the plain `unique`.
    fn eager_catch_names(namer: &mut NameAllocator<'_>) -> Option<InvokePlan> {
        namer.taken.extend(namer.interns.strings.iter().cloned());
        let func = namer.scan.func;
        let mut blocks = BTreeMap::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            if matches!(block.term, RTerm::Invoke { .. }) {
                let name =
                    namer.unique(format!("$invoke{}", block_id.0), CollisionScope::LocalOnly);
                blocks.insert(block_id, name);
            }
        }
        if !blocks.is_empty() {
            let exception = namer.unique("$exception".to_owned(), CollisionScope::LocalOnly);
            let catch = namer.unique("$caught".to_owned(), CollisionScope::LocalOnly);
            namer.plan.invoke = Some(InvokePlan {
                blocks,
                exception,
                catch,
            });
        }
        catch_names(&namer.plan)
    }

    /// Names taken before the reservation, as `assign_value_and_cell_names` and
    /// `sequence_edge_copies` would leave them.
    fn seed(namer: &mut NameAllocator<'_>, earlier: &[&str]) {
        namer.taken.insert(CALLER_LOCATION_NAME.to_owned());
        namer
            .taken
            .extend(earlier.iter().map(|name| (*name).to_owned()));
    }

    fn empty_inline_result(func: &Func) -> InlineResult {
        InlineResult {
            inline_bits: vec![false; func.values.len()],
            physical_slices: BTreeSet::new(),
            physical_slots: BTreeSet::new(),
            fresh_allocs: BTreeSet::new(),
        }
    }

    #[test]
    fn catch_names_avoid_interned_strings_exactly_as_the_eager_copy_did() {
        let func = invoking();
        let scan = FuncScan::scan(&func);
        let table = TypeTable::default();
        let opts = Opts::default();
        let strings = [
            "$invoke0",
            "$invoke0$1",
            "$exception",
            "$caught",
            "foo",
            "$caught$1",
        ];
        let mut indexed = Interns::new();
        for string in strings {
            indexed.intern_str(string);
        }
        // Built via `InternPool::from_entries`: lookup index is constructed automatically.
        let from_entries = Interns {
            strings: crate::jir::interns::InternPool::from_entries(
                strings.map(str::to_owned).to_vec(),
            ),
            ..Interns::new()
        };
        let mut appended = indexed.clone();
        appended.intern_str("$invoke1");
        let empty = Interns::new();
        let earlier: [&[&str]; 3] = [&[], &["$invoke1", "$exception$1"], &["$caught$2"]];
        for interns in [&indexed, &from_entries, &appended, &empty] {
            for taken in earlier {
                let mut eager =
                    NameAllocator::new(&scan, None, &table, interns, empty_inline_result(&func));
                seed(&mut eager, taken);
                let expected = eager_catch_names(&mut eager);
                let mut lazy =
                    NameAllocator::new(&scan, None, &table, interns, empty_inline_result(&func));
                seed(&mut lazy, taken);
                lazy.name_invokes();
                assert_eq!(
                    catch_names(&lazy.plan),
                    expected,
                    "strings {:?}, taken {taken:?}",
                    interns.strings
                );
                if let Some(inv) = &expected {
                    for name in inv.all_names() {
                        assert!(!interns.strings.contains(name));
                        assert!(!taken.contains(&name));
                    }
                }
            }
        }
        // Through the public entry point.
        assert_eq!(
            catch_names(&plan_raw(&func, None, &table, &indexed, &opts)),
            Some(InvokePlan {
                blocks: BTreeMap::from([
                    (RBlockId(0), "$invoke0$2".to_owned()),
                    (RBlockId(1), "$invoke1".to_owned()),
                ]),
                exception: "$exception$1".to_owned(),
                catch: "$caught$2".to_owned(),
            })
        );
        let mut straight = func;
        straight.blocks.truncate(1);
        straight.blocks[RBlockId(0)].term = RTerm::Return(None);
        assert_eq!(
            catch_names(&plan_raw(&straight, None, &table, &indexed, &opts)),
            None
        );
    }

    #[test]
    fn the_ladder_commutes_like_v1() {
        assert!(commutes(Purity::Const, Purity::Effect));
        assert!(commutes(Purity::Read, Purity::Read));
        assert!(!commutes(Purity::Read, Purity::Effect));
        assert!(!commutes(Purity::Effect, Purity::Effect));
    }

    #[test]
    fn scoped_fusion_fuses_inside_invoke_function_without_crossing_boundary() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{BlockTarget, CallLikeThrowingOpKind, FuncBuilder, RCallee};
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{
            IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
        };

        let mut table = TypeTable::default();
        let u32_ty = TypeId(0);
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: u32_js,
        });
        let mut interns = Interns::new();
        let target_str = interns.intern_str("helper_fn");
        let sig = Signature {
            arguments: Vec::new(),
            result: u32_ty,
            abi: AbiSignature::default(),
        };
        let item_1 = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let item_2 = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let o = OriginId(0);
        let mut b = FuncBuilder::new(item_1, sig);
        let b0 = FuncBuilder::ENTRY;
        let b_norm = b.block();
        let b_unw = b.block();

        let v_before = b.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            u32_ty,
            o,
        );
        let v_arg = b.op(
            b0,
            OpKind::Unary {
                op: UnaryOp::Neg,
                v: v_before,
                ty: u32_ty,
            },
            u32_ty,
            o,
        );
        let v_live_across = b.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            u32_ty,
            o,
        );
        let v_call_res = b.invoke_op(
            b0,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item_2,
                    link_name: target_str,
                },
                args: vec![v_arg],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            o,
            BlockTarget::bare(b_norm),
            BlockTarget::bare(b_unw),
        );
        let v_after = b.op(
            b_norm,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            o,
        );
        let v_tmp = b.op(
            b_norm,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v_call_res,
                r: v_after,
                ty: u32_ty,
            },
            u32_ty,
            o,
        );
        let v_ret = b.op(
            b_norm,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v_tmp,
                r: v_live_across,
                ty: u32_ty,
            },
            u32_ty,
            o,
        );
        b.terminate(b_norm, RTerm::Return(Some(v_ret)));
        b.terminate(b_unw, RTerm::Throw(None));

        let func = b.finish();
        let off_plan = plan_raw(&func, None, &table, &interns, &Opts::default());
        assert!(
            off_plan.inline.is_empty(),
            "OptimizerMode::Off must leave Invoke functions un-fused (except adjacent place views)"
        );

        let on_opts = mires_object::opts::Opts::default()
            .with_optimizer(mires_object::opts::OptimizerConfig::on());
        let p = plan_raw(&func, None, &table, &interns, &on_opts);
        assert!(
            p.inline.contains(&v_before),
            "pure expression before protected op should fuse"
        );
        assert!(
            !p.inline.contains(&v_arg),
            "operand of protected Invoke call must stay materialized outside try"
        );
        assert!(
            !p.inline.contains(&v_live_across),
            "value live across Invoke must not fuse into normal continuation"
        );
        assert!(
            !p.inline.contains(&v_call_res),
            "protected Invoke call result must not be fused"
        );
        assert!(
            p.inline.contains(&v_after),
            "pure expression in non-Invoke block inside Invoke function should fuse"
        );
    }

    #[test]
    fn effectful_call_feeding_noop_drop_is_never_inlined() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{FuncBuilder, RCallee};
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, DefinitionId, DropGlue, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{
            IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let unit_ty = TypeId(0);
        let u32_ty = TypeId(1);
        let callee_name = interns.intern_str("vec_remove");
        let mut table = TypeTable::default();
        let mut unit_js = JsFacts::plain(unit_ty);
        unit_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: unit_js,
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: u32_js,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let o = OriginId(0);
        let b0 = FuncBuilder::ENTRY;
        let v_removed = b.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: callee_name,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            o,
        );
        b.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(v_removed),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            o,
        );
        b.terminate(b0, RTerm::Return(None));

        let func = b.finish();
        let on_opts = mires_object::opts::Opts::default()
            .with_optimizer(mires_object::opts::OptimizerConfig::on());
        let p = plan_raw(&func, None, &table, &interns, &on_opts);
        assert!(
            !p.inline.contains(&v_removed),
            "effectful call feeding DropGlue::None must stay materialized so its side effect is never dropped"
        );
    }

    #[test]
    fn direct_drop_with_field_path_keeps_aggregate_root_declared() {
        use crate::jir::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{
            AbiSignature, DefinitionId, DirectItemRef, DropGlue, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let drop_name = interns.intern_str("drop_g$h0000000000000001");
        let struct_name = interns.intern_str("HoldsG");
        let g_field = interns.intern_str("_g");
        let k_field = interns.intern_str("k");
        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let holds_ty = TypeId(3);
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(unit_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        let fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(g_field),
                ty: u32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(k_field),
                ty: u32_ty,
                offset: 4,
            },
        ]);
        let mut holds_js = JsFacts::plain(holds_ty);
        holds_js.is_indirect = true;
        holds_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: holds_ty,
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
                    name: struct_name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: holds_js,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![u32_ty, u32_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let o = OriginId(0);
        let b0 = FuncBuilder::ENTRY;
        let n = b.param(u32_ty, o);
        let k = b.param(u32_ty, o);
        let agg = b.op(
            b0,
            OpKind::Aggregate {
                ty: holds_ty,
                variant: 0,
                active_field: None,
                fields: vec![n, k],
            },
            holds_ty,
            o,
        );
        b.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(agg),
                path: vec![Proj::Field {
                    field: 0,
                    ty: u32_ty,
                }],
                glue: DropGlue::Direct(DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 3,
                        },
                        instantiation: 0,
                    },
                    link_name: drop_name,
                }),
            },
            o,
        );
        b.terminate(b0, RTerm::Return(None));

        let func = b.finish();
        let on_opts = mires_object::opts::Opts::default()
            .with_optimizer(mires_object::opts::OptimizerConfig::on());
        let p = plan_raw(&func, None, &table, &interns, &on_opts);
        assert!(
            !p.inline.contains(&agg),
            "Aggregate dropped via field path must stay declared so step_field forms a real slot instead of folding to the direct field operand"
        );
    }

    #[test]
    fn pure_sysroot_runtime_call_fuses_across_effect_while_impure_does_not() {
        use crate::jir::origin::OriginId;
        use crate::jir::repr::{FuncBuilder, RCallee};
        use crate::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
        };
        use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

        let mut table = TypeTable::default();
        let f64_ty = TypeId(0);
        table.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::unknown(true),
            js: JsFacts::plain(f64_ty),
        });

        let mut interns = Interns::new();
        let math_tan = interns.intern_str("__mires_math_tan");
        let rt_addr = interns.intern_str("addr");
        let side_effect = interns.intern_str("side_effect");

        let sig = Signature {
            arguments: vec![f64_ty],
            result: f64_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig,
        );
        let o = OriginId(0);
        let b0 = FuncBuilder::ENTRY;
        let x = b.param(f64_ty, o);
        let v_pure = b.op(
            b0,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: math_tan,
                    sysroot: true,
                },
                args: vec![x],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            f64_ty,
            o,
        );
        let v_impure = b.op(
            b0,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: rt_addr,
                    sysroot: true,
                },
                args: vec![x],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            f64_ty,
            o,
        );
        // Intervening opaque effectful call blocks non-Const expressions from fusing across it.
        b.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: side_effect,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            o,
        );
        let v_sum = b.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v_pure,
                r: v_impure,
                ty: f64_ty,
            },
            f64_ty,
            o,
        );
        let _ = ConstTree::Unit;
        b.terminate(b0, RTerm::Return(Some(v_sum)));

        let func = b.finish();
        let p = plan_raw(&func, None, &table, &interns, &Opts::default());
        assert!(
            p.inline.contains(&v_pure),
            "pure sysroot __mires_math_tan should have Purity::Const and fuse across effects"
        );
        assert!(
            !p.inline.contains(&v_impure),
            "non-pure sysroot addr must stay Purity::Effect and not fuse across effects"
        );
    }

    #[test]
    fn physicalize_slices_excludes_entry_param_and_non_slice_deref_source() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
        };

        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let slice_ty = TypeId(3);
        let ref_slice_ty = TypeId(4);
        let mut_ref_ref_slice_ty = TypeId(5);
        let mut table = TypeTable::new();
        let make_js = |shape, peeled| {
            let mut js = JsFacts::plain(peeled);
            js.shape = shape;
            js
        };
        table.insert(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::unknown(true),
            js: make_js(
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                u8_ty,
            ),
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: make_js(
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                u32_ty,
            ),
        });
        table.insert(TypeDescriptor {
            id: slice_ty,
            name: None,
            kind: TypeKind::Slice(u8_ty),
            layout: LayoutFacts::default(),
            js: make_js(JsShape::Plain, slice_ty),
        });
        table.insert(TypeDescriptor {
            id: ref_slice_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_ty,
                mutable: false,
            },
            layout: LayoutFacts::unknown(true),
            js: make_js(JsShape::Pointer(PointerForm::FatSlice), ref_slice_ty),
        });
        table.insert(TypeDescriptor {
            id: mut_ref_ref_slice_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: ref_slice_ty,
                mutable: true,
            },
            layout: LayoutFacts::unknown(true),
            js: make_js(JsShape::Pointer(PointerForm::Slot), mut_ref_ref_slice_ty),
        });

        let interns = Interns::new();
        let sig = Signature {
            arguments: vec![mut_ref_ref_slice_ty, ref_slice_ty],
            result: u32_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig,
        );
        let o = OriginId(0);
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let exit = b.block();
        let slot_param = b.param(mut_ref_ref_slice_ty, o);
        let slice_entry_param = b.param(ref_slice_ty, o);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(hdr, vec![slice_entry_param])),
        );
        let carried = b.block_param(hdr, ref_slice_ty, o);
        let derefed = b.op(hdr, OpKind::Deref(slot_param), ref_slice_ty, o);
        let len = b.op(
            hdr,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: carried,
                ty: u32_ty,
            },
            u32_ty,
            o,
        );
        let zero = b.op(
            hdr,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            o,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: len,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(exit, Vec::new()),
                }],
                default: BlockTarget::new(hdr, vec![derefed]),
            },
        );
        b.terminate(exit, RTerm::Return(Some(zero)));

        let func = b.finish();
        let p = plan_raw(&func, None, &table, &interns, &Opts::default());
        assert!(
            !p.physical_slices.contains(&slot_param),
            "non-slice entry parameter dereferenced to a slice must never become a physical slice"
        );
        assert!(
            !p.physical_slices.contains(&slice_entry_param),
            "entry parameter slice must never become a physical slice"
        );
    }

    #[test]
    fn window_slot_array_ptr_to_ptr_cast_excluded_from_physical_slots() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
        };

        let mut table = TypeTable::new();
        let u8_ty = TypeId(1);
        let arr4_ty = TypeId(2);
        let slice_u8_ty = TypeId(3);
        let ptr_slice_u8_ty = TypeId(4);
        let ptr_arr4_ty = TypeId(5);
        let make_js = |shape: JsShape, peeled: TypeId| {
            let mut f = JsFacts::plain(peeled);
            f.shape = shape;
            f
        };
        table.insert(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: make_js(
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                u8_ty,
            ),
        });
        let mut arr_js = JsFacts::plain(arr4_ty);
        arr_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: arr4_ty,
            name: None,
            kind: TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
            js: arr_js,
        });
        table.insert(TypeDescriptor {
            id: slice_u8_ty,
            name: None,
            kind: TypeKind::Slice(u8_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(slice_u8_ty),
        });
        table.insert(TypeDescriptor {
            id: ptr_slice_u8_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: slice_u8_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: make_js(JsShape::Pointer(PointerForm::FatSlice), ptr_slice_u8_ty),
        });
        table.insert(TypeDescriptor {
            id: ptr_arr4_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: arr4_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: make_js(JsShape::Pointer(PointerForm::Slot), ptr_arr4_ty),
        });

        let interns = Interns::new();
        let sig = Signature {
            arguments: vec![ptr_slice_u8_ty, arr4_ty],
            result: u8_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            sig,
        );
        let o = OriginId(0);
        let entry = FuncBuilder::ENTRY;
        let p_slice = b.param(ptr_slice_u8_ty, o);
        let arr_val = b.param(arr4_ty, o);
        let p_arr = b.op(
            entry,
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                v: p_slice,
                from: ptr_slice_u8_ty,
                to: ptr_arr4_ty,
            },
            ptr_arr4_ty,
            o,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_arr,
                v: arr_val,
            },
            o,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            u8_ty,
            o,
        );
        b.terminate(entry, RTerm::Return(Some(zero)));

        let func = b.finish();
        let p = plan_raw(&func, None, &table, &interns, &Opts::default());
        assert!(
            !p.physical_slots.contains(&p_arr),
            "*mut [u8] -> *mut [u8; 4] window-slot cast must NOT enter physical_slots (drops $w)"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers positive plain-slot scalarization and negative fail-closed invariants in one matrix"
    )]
    fn expanded_physical_slots_admits_plain_offsets_views_and_loop_params_and_fails_closed() {
        use crate::analysis::byte_views::ByteViewPlan;
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
        };

        let mut table = TypeTable::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let u64_ty = TypeId(3);
        let bool_ty = TypeId(4);
        let slice_u32_ty = TypeId(5);
        let ref_mut_slice_u32 = TypeId(6);
        let ptr_mut_u32 = TypeId(7);
        let ref_mut_u32 = TypeId(8);
        let slice_u8_ty = TypeId(9);
        let ref_mut_slice_u8 = TypeId(10);
        let ptr_mut_u8 = TypeId(11);
        let slice_u64_ty = TypeId(12);
        let ref_mut_slice_u64 = TypeId(13);
        let ptr_mut_u64 = TypeId(14);
        let arr_u64_4 = TypeId(15);
        let make_js = |shape: JsShape, peeled: TypeId| {
            let mut f = JsFacts::plain(peeled);
            f.shape = shape;
            f
        };
        for (id, width, bytes) in [
            (u8_ty, IntWidth::W8, 1u64),
            (u32_ty, IntWidth::W32, 4u64),
            (u64_ty, IntWidth::W64, 8u64),
        ] {
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width,
                },
                layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
                js: make_js(
                    JsShape::Int(IntFacts {
                        signed: false,
                        width,
                    }),
                    id,
                ),
            });
        }
        table.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        for (sid, elem, align) in [
            (slice_u32_ty, u32_ty, 4u64),
            (slice_u8_ty, u8_ty, 1u64),
            (slice_u64_ty, u64_ty, 8u64),
        ] {
            table.insert(TypeDescriptor {
                id: sid,
                name: None,
                kind: TypeKind::Slice(elem),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(align).unwrap()),
                js: JsFacts::plain(sid),
            });
        }
        for (rid, slice_ty) in [
            (ref_mut_slice_u32, slice_u32_ty),
            (ref_mut_slice_u8, slice_u8_ty),
            (ref_mut_slice_u64, slice_u64_ty),
        ] {
            table.insert(TypeDescriptor {
                id: rid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: slice_ty,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::FatSlice), rid),
            });
        }
        for (pid, elem, is_raw) in [
            (ptr_mut_u32, u32_ty, true),
            (ref_mut_u32, u32_ty, false),
            (ptr_mut_u8, u8_ty, true),
            (ptr_mut_u64, u64_ty, true),
        ] {
            table.insert(TypeDescriptor {
                id: pid,
                name: None,
                kind: if is_raw {
                    TypeKind::RawPointer {
                        pointee: elem,
                        mutable: true,
                    }
                } else {
                    TypeKind::Reference {
                        pointee: elem,
                        mutable: true,
                    }
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::Slot), pid),
            });
        }
        let mut arr_u64_js = JsFacts::plain(arr_u64_4);
        arr_u64_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: arr_u64_4,
            name: None,
            kind: TypeKind::Array {
                element: u64_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(8).unwrap()),
            js: arr_u64_js,
        });

        let interns = Interns::new();
        let o = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let expanded = FusePolicy {
            str_repr: crate::lower::StrWireRepr::Bytes,
            slice_policy: SliceCarrierPolicy::Standard,
            slot_policy: SlotScalarPolicy::Expanded {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                soa: None,
                pod_flat: None,
                flat_fields: None,
                flat_i64_array: None,
                heap: None,
                ptr_world: None,
            },
        };

        // 1. Positive: safe `&mut [u32]` -> `PtrToPtr` -> loop-carried `BlockParam` + `Offset`
        //    + `Copy` + `Deref` + `StoreThrough`, plus multi-use indexed `BorrowView`.
        {
            let mut b = FuncBuilder::new(
                mk_item(101),
                Signature {
                    arguments: vec![ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(ref_mut_slice_u32, o);
            let n = b.param(u32_ty, o);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            let elem_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(c0)],
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let cur0 = b.op(entry, OpKind::Deref(elem_ref), u32_ty, o);
            let bumped = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur0,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                o,
            );
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: elem_ref,
                    v: bumped,
                },
                o,
            );
            let base = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice,
                    from: ref_mut_slice_u32,
                    to: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let hdr = b.block();
            let p_param = b.block_param(hdr, ptr_mut_u32, o);
            let i_param = b.block_param(hdr, u32_ty, o);
            let body = b.block();
            let exit = b.block();
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![base, c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i_param,
                    r: n,
                    ty: u32_ty,
                },
                bool_ty,
                o,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );
            let p_alias = b.op(body, OpKind::Copy(p_param), ptr_mut_u32, o);
            let val = b.op(body, OpKind::Deref(p_alias), u32_ty, o);
            let inc = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: val,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                o,
            );
            b.effect(
                body,
                OpKind::StoreThrough {
                    ptr: p_alias,
                    v: inc,
                },
                o,
            );
            let p_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p_param,
                    r: c1,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let i_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i_param,
                    r: c1,
                    ty: u32_ty,
                },
                u32_ty,
                o,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(hdr, vec![p_next, i_next])),
            );
            b.terminate(exit, RTerm::Return(Some(i_param)));

            let func = b.finish();
            let p = plan_inner(&func, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                p.physical_slots.contains(&elem_ref),
                "multi-use indexed BorrowView on &[u32] must enter physical_slots"
            );
            assert!(
                p.physical_slots.contains(&p_param),
                "loop-carried plain pointer BlockParam must enter physical_slots"
            );
            assert!(
                p.physical_slots.contains(&p_alias),
                "multi-use Copy of physical_slot must enter physical_slots"
            );
            assert!(
                p.physical_slots.contains(&p_next),
                "BinaryOp::Offset feeding physical_slot backedge must enter physical_slots"
            );
        }

        // 2. Negative: unproven raw `*mut u32` entry param -> `Offset` must FAIL CLOSED.
        {
            let mut b = FuncBuilder::new(
                mk_item(102),
                Signature {
                    arguments: vec![ptr_mut_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let raw_in = b.param(ptr_mut_u32, o);
            let idx = b.param(u32_ty, o);
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: raw_in,
                    r: idx,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let v1 = b.op(entry, OpKind::Deref(off), u32_ty, o);
            b.effect(entry, OpKind::StoreThrough { ptr: off, v: v1 }, o);
            b.terminate(entry, RTerm::Return(Some(v1)));
            let func = b.finish();
            let p = plan_inner(&func, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                !p.physical_slots.contains(&off),
                "Offset on unproven entry raw pointer must fail closed (could be null/field/$pr)"
            );
        }

        // 3. Negative: 1-byte `*mut u8` fails closed when `ByteViewPlan::DirectInline` needs `$s`.
        {
            let mut b = FuncBuilder::new(
                mk_item(103),
                Signature {
                    arguments: vec![ref_mut_slice_u8, u32_ty],
                    result: u8_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let s8 = b.param(ref_mut_slice_u8, o);
            let idx = b.param(u32_ty, o);
            let base = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s8,
                    from: ref_mut_slice_u8,
                    to: ptr_mut_u8,
                },
                ptr_mut_u8,
                o,
            );
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: ptr_mut_u8,
                },
                ptr_mut_u8,
                o,
            );
            let v1 = b.op(entry, OpKind::Deref(off), u8_ty, o);
            b.effect(entry, OpKind::StoreThrough { ptr: off, v: v1 }, o);
            b.terminate(entry, RTerm::Return(Some(v1)));
            let func = b.finish();
            let direct_inline = FusePolicy {
                slot_policy: SlotScalarPolicy::Expanded {
                    byte_views: ByteViewPlan::DirectInline,
                    soa: None,
                    pod_flat: None,
                    flat_fields: None,
                    flat_i64_array: None,
                    heap: None,
                    ptr_world: None,
                },
                ..expanded
            };
            let p_no = plan_inner(
                &func,
                None,
                &table,
                &interns,
                &Opts::default(),
                direct_inline,
            );
            assert!(
                !p_no.physical_slots.contains(&off),
                "1-byte slot must fail closed when ByteViewPlan::DirectInline retains $s"
            );
            let p_yes = plan_inner(&func, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                p_yes.physical_slots.contains(&off),
                "1-byte slot may enter physical_slots under ByteViewPlan::ProxyFreeElideScalar"
            );
        }

        // 4. Negative: `W64` pointer stays out when function contains `[u64; 4]` (PairArray).
        {
            let mut b = FuncBuilder::new(
                mk_item(104),
                Signature {
                    arguments: vec![ref_mut_slice_u64, u32_ty],
                    result: u64_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let _arr_cell = b.cell(arr_u64_4, false, o);
            let s64 = b.param(ref_mut_slice_u64, o);
            let idx = b.param(u32_ty, o);
            let base = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s64,
                    from: ref_mut_slice_u64,
                    to: ptr_mut_u64,
                },
                ptr_mut_u64,
                o,
            );
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: ptr_mut_u64,
                },
                ptr_mut_u64,
                o,
            );
            let v1 = b.op(entry, OpKind::Deref(off), u64_ty, o);
            b.effect(entry, OpKind::StoreThrough { ptr: off, v: v1 }, o);
            b.terminate(entry, RTerm::Return(Some(v1)));
            let func = b.finish();
            let p = plan_inner(&func, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                !p.physical_slots.contains(&off),
                "W64 pointer must stay out of physical_slots when function has [u64; N] PairArray"
            );
        }

        // 5. `n01` regression: `NativeVecAsPtr`/`NativeVecAsMutPtr`/`NativeVecAsSlice` MUST gate
        //    on `heap.is_native_vec_ty(table, vec_ty)` so a disqualified `Vec<u32>` (whose
        //    `Vec::new().as_ptr()` returns dangling numeric `4`) never enters `physical_slots`.
        //    Also verify arbitrary `SliceView` (raw `from_raw_parts`) and opaque `&[u32]` under
        //    `RawByteDerefs` fail closed.
        {
            use mires_object::jir::types::{HeapAllocator, StructCandidate};

            let vec_u32 = TypeId(20);
            let ref_vec_u32 = TypeId(21);
            let ptr_mut_slice_u32 = TypeId(22);
            let page_u32 = TypeId(23);
            let slice_page = TypeId(24);
            let ref_slice_page = TypeId(25);
            let ptr_page = TypeId(26);

            let mut vec_js = JsFacts::plain(vec_u32);
            vec_js.is_indirect = true;
            table.insert(TypeDescriptor {
                id: vec_u32,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 777,
                    },
                    args: vec![u32_ty],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::interns::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
                js: vec_js,
            });
            table.insert(TypeDescriptor {
                id: ref_vec_u32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vec_u32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::Thin), ref_vec_u32),
            });
            table.insert(TypeDescriptor {
                id: ptr_mut_slice_u32,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: slice_u32_ty,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::FatSlice), ptr_mut_slice_u32),
            });
            table.insert(TypeDescriptor {
                id: page_u32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4096).unwrap()),
                js: make_js(
                    JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    page_u32,
                ),
            });
            table.insert(TypeDescriptor {
                id: slice_page,
                name: None,
                kind: TypeKind::Slice(page_u32),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4096).unwrap()),
                js: JsFacts::plain(slice_page),
            });
            table.insert(TypeDescriptor {
                id: ref_slice_page,
                name: None,
                kind: TypeKind::Reference {
                    pointee: slice_page,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::FatSlice), ref_slice_page),
            });
            table.insert(TypeDescriptor {
                id: ptr_page,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: page_u32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: make_js(JsShape::Pointer(PointerForm::Slot), ptr_page),
            });

            // 5a. `NativeVecAsPtr` -> `Offset` + `Deref` + `StoreThrough`:
            //     admitted ONLY when `heap.is_native_vec_ty(table, vec_u32)` is true!
            let mut b = FuncBuilder::new(
                mk_item(105),
                Signature {
                    arguments: vec![ref_vec_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let vec_ref = b.param(ref_vec_u32, o);
            let idx = b.param(u32_ty, o);
            let base = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(1050),
                        link_name: mires_object::jir::interns::StrId(0),
                    },
                    args: vec![vec_ref],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                    track_caller: mires_object::jir::CallerLocation::None,
                },
                ptr_mut_u32,
                o,
            );
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let v1 = b.op(entry, OpKind::Deref(off), u32_ty, o);
            b.effect(entry, OpKind::StoreThrough { ptr: off, v: v1 }, o);
            b.terminate(entry, RTerm::Return(Some(v1)));
            let func = b.finish();

            let disq_heap = crate::analysis::heap::HeapPlan::default().with_native_vec(false);
            let active_heap = crate::analysis::heap::HeapPlan::default()
                .with_native_vec(true)
                .with_clean_ext();

            let p_no_heap = plan_inner(&func, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                !p_no_heap.physical_slots.contains(&base)
                    && !p_no_heap.physical_slots.contains(&off),
                "NativeVecAsPtr without HeapPlan must fail closed out of physical_slots"
            );
            let p_disq = plan_inner(
                &func,
                None,
                &table,
                &interns,
                &Opts::default(),
                FusePolicy {
                    slot_policy: SlotScalarPolicy::Expanded {
                        byte_views: ByteViewPlan::ProxyFreeElideScalar,
                        soa: None,
                        pod_flat: None,
                        flat_fields: None,
                        flat_i64_array: None,
                        heap: Some(&disq_heap),
                        ptr_world: None,
                    },
                    ..expanded
                },
            );
            assert!(
                !p_disq.physical_slots.contains(&base) && !p_disq.physical_slots.contains(&off),
                "disqualified Vec<u32> NativeVecAsPtr must fail closed out of physical_slots (n01)"
            );
            let p_active = plan_inner(
                &func,
                None,
                &table,
                &interns,
                &Opts::default(),
                FusePolicy {
                    slot_policy: SlotScalarPolicy::Expanded {
                        byte_views: ByteViewPlan::ProxyFreeElideScalar,
                        soa: None,
                        pod_flat: None,
                        flat_fields: None,
                        flat_i64_array: None,
                        heap: Some(&active_heap),
                        ptr_world: None,
                    },
                    ..expanded
                },
            );
            assert!(
                p_active.physical_slots.contains(&off),
                "active NativeVec NativeVecAsPtr offset may enter physical_slots"
            );

            // 5b. Arbitrary `SliceView(raw_ptr, len)` -> `PtrToPtr` must fail closed (raw_ptr
            //     may be null/dangling/scaled/field/prefix).
            let mut b2 = FuncBuilder::new(
                mk_item(106),
                Signature {
                    arguments: vec![ptr_mut_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let raw_in = b2.param(ptr_mut_u32, o);
            let len_in = b2.param(u32_ty, o);
            let sv = b2.op(
                entry,
                OpKind::SliceView {
                    ptr: raw_in,
                    len: len_in,
                },
                ptr_mut_slice_u32,
                o,
            );
            let base2 = b2.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sv,
                    from: ptr_mut_slice_u32,
                    to: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let off2 = b2.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base2,
                    r: len_in,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let v2 = b2.op(entry, OpKind::Deref(off2), u32_ty, o);
            b2.effect(entry, OpKind::StoreThrough { ptr: off2, v: v2 }, o);
            b2.terminate(entry, RTerm::Return(Some(v2)));
            let f2 = b2.finish();
            let p2 = plan_inner(&f2, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                !p2.physical_slots.contains(&base2) && !p2.physical_slots.contains(&off2),
                "SliceView over unproven raw pointer must fail closed out of physical_slots"
            );

            // 5c. Opaque `&mut [u32]` param under `ByteViewPlan::RawByteDerefs` must fail closed
            //     (slice may carry `$s`/`$fp` metadata).
            let mut b3 = FuncBuilder::new(
                mk_item(107),
                Signature {
                    arguments: vec![ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let s3 = b3.param(ref_mut_slice_u32, o);
            let idx3 = b3.param(u32_ty, o);
            let base3 = b3.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s3,
                    from: ref_mut_slice_u32,
                    to: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let off3 = b3.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base3,
                    r: idx3,
                    ty: ptr_mut_u32,
                },
                ptr_mut_u32,
                o,
            );
            let v3 = b3.op(entry, OpKind::Deref(off3), u32_ty, o);
            b3.effect(entry, OpKind::StoreThrough { ptr: off3, v: v3 }, o);
            b3.terminate(entry, RTerm::Return(Some(v3)));
            let f3 = b3.finish();
            let p3 = plan_inner(
                &f3,
                None,
                &table,
                &interns,
                &Opts::default(),
                FusePolicy {
                    slot_policy: SlotScalarPolicy::Expanded {
                        byte_views: ByteViewPlan::RawByteDerefs,
                        soa: None,
                        pod_flat: None,
                        flat_fields: None,
                        flat_i64_array: None,
                        heap: Some(&active_heap),
                        ptr_world: None,
                    },
                    ..expanded
                },
            );
            assert!(
                !p3.physical_slots.contains(&base3) && !p3.physical_slots.contains(&off3),
                "opaque &[u32] param under RawByteDerefs must fail closed out of physical_slots"
            );

            // 5d. `align >= 4096` pointee must fail closed (dangling empty slice keeps numeric `$b`).
            let mut b4 = FuncBuilder::new(
                mk_item(108),
                Signature {
                    arguments: vec![ref_slice_page, u32_ty],
                    result: page_u32,
                    abi: AbiSignature::default(),
                },
            );
            let s4 = b4.param(ref_slice_page, o);
            let idx4 = b4.param(u32_ty, o);
            let base4 = b4.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s4,
                    from: ref_slice_page,
                    to: ptr_page,
                },
                ptr_page,
                o,
            );
            let off4 = b4.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base4,
                    r: idx4,
                    ty: ptr_page,
                },
                ptr_page,
                o,
            );
            let v4a = b4.op(entry, OpKind::Deref(off4), page_u32, o);
            let v4b = b4.op(entry, OpKind::Deref(off4), page_u32, o);
            let sum4 = b4.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v4a,
                    r: v4b,
                    ty: page_u32,
                },
                page_u32,
                o,
            );
            b4.terminate(entry, RTerm::Return(Some(sum4)));
            let f4 = b4.finish();
            let p4 = plan_inner(&f4, None, &table, &interns, &Opts::default(), expanded);
            assert!(
                !p4.physical_slots.contains(&base4) && !p4.physical_slots.contains(&off4),
                "align >= 4096 pointee must fail closed out of physical_slots"
            );
        }
    }

    #[test]
    fn effectful_call_feeding_conditional_switch_edge_copy_is_not_sunk() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee, SwitchCase};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
        let u32_ty = TypeId(7001);
        let bool_ty = TypeId(7002);
        let mut interns = Interns::default();
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        let callee_name = interns.intern_str("side_effect_fn");
        let mk_id = |h| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let o = OriginId(0);
        let mut fb = FuncBuilder::new(
            mk_id(701),
            Signature {
                arguments: vec![bool_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let cond = fb.param(bool_ty, o);
        let entry = FuncBuilder::ENTRY;
        let join = fb.block();
        let out_param = fb.block_param(join, u32_ty, o);
        let call_res = fb.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(702),
                    link_name: callee_name,
                },
                args: Vec::new(),
                track_caller: mires_object::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            o,
        );
        let zero = fb.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            o,
        );
        fb.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: join,
                        args: vec![zero],
                    },
                }],
                default: BlockTarget {
                    block: join,
                    args: vec![call_res],
                },
            },
        );
        fb.terminate(join, RTerm::Return(Some(out_param)));
        let func = fb.finish();
        let plan = plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        assert!(
            !plan.inline.contains(&call_res),
            "Purity::Effect call feeding only one arm of RTerm::Switch MUST NOT sink into EdgeCopy"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies per-type SoaPlan, FlatFieldsPlan, FlatI64ArrayPlan, and per-value World-2 physical_slots filtering"
    )]
    fn physical_slots_per_type_soa_flat_and_world2_exemptions() {
        use std::num::NonZeroU64;

        use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
        use crate::analysis::heap::{HeapPlan, World2Mode};
        use crate::analysis::ptr_world::{
            solve_ptr_world, ComponentFlags, PtrNode, PtrWorldPartitionSummary, PtrWorldSolveConfig,
        };
        use crate::item::JsName;
        use crate::plan::flat_fields::{
            FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeafKind,
        };
        use crate::plan::flat_i64_array::{FlatI64ArrayInfo, FlatI64ArrayPlan};
        use crate::plan::soa_vec::{SoaAggregate, SoaAggregateKind, SoaFields, SoaLayout, SoaPlan};
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            FieldDescriptor, FloatWidth, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, StructMeta, TypeDescriptor,
        };

        let mut interns = Interns::new();
        let s_soa = interns.intern_str("SoaPair");
        let s_plain = interns.intern_str("PlainPair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");

        let u32_ty = TypeId(1);
        let u64_ty = TypeId(2);
        let f64_ty = TypeId(3);
        let arr_f64_2 = TypeId(4);
        let arr_u64_2 = TypeId(5);
        let soa_pair = TypeId(6);
        let plain_pair = TypeId(7);
        let slice_soa = TypeId(8);
        let ref_mut_slice_soa = TypeId(9);
        let ptr_mut_soa = TypeId(10);
        let slice_plain = TypeId(11);
        let ref_mut_slice_plain = TypeId(12);
        let ptr_mut_plain = TypeId(13);
        let slice_u64 = TypeId(14);
        let ref_mut_slice_u64 = TypeId(15);
        let ptr_mut_u64 = TypeId(16);
        let slice_u32 = TypeId(17);
        let ref_mut_slice_u32 = TypeId(18);
        let ptr_mut_u32 = TypeId(19);

        let mk_js = |peeled: TypeId, shape: JsShape, is_indirect: bool| JsFacts {
            is_indirect,
            shape,
            ..JsFacts::plain(peeled)
        };
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: u64_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: mk_js(
                u64_ty,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_f64_2,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: mk_js(arr_f64_2, JsShape::Plain, true),
        });
        interns.intern_type(TypeDescriptor {
            id: arr_u64_2,
            name: None,
            kind: TypeKind::Array {
                element: u64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: mk_js(arr_u64_2, JsShape::Plain, true),
        });
        for (id, name, hash) in [(soa_pair, s_soa, 1u64), (plain_pair, s_plain, 2u64)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_x),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_y),
                                ty: u32_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: mk_js(id, JsShape::Plain, true),
            });
        }
        for (sid, rid, pid, elem, align) in [
            (slice_soa, ref_mut_slice_soa, ptr_mut_soa, soa_pair, 4u64),
            (
                slice_plain,
                ref_mut_slice_plain,
                ptr_mut_plain,
                plain_pair,
                4u64,
            ),
            (slice_u64, ref_mut_slice_u64, ptr_mut_u64, u64_ty, 8u64),
            (slice_u32, ref_mut_slice_u32, ptr_mut_u32, u32_ty, 4u64),
        ] {
            interns.intern_type(TypeDescriptor {
                id: sid,
                name: None,
                kind: TypeKind::Slice(elem),
                layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(align).unwrap()),
                js: JsFacts::plain(sid),
            });
            interns.intern_type(TypeDescriptor {
                id: rid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: sid,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: mk_js(rid, JsShape::Pointer(PointerForm::FatSlice), false),
            });
            interns.intern_type(TypeDescriptor {
                id: pid,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: elem,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: mk_js(pid, JsShape::Pointer(PointerForm::Slot), false),
            });
        }

        let o = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let build_offset_fn = |item_h: u64, ref_slice: TypeId, ptr_ty: TypeId, elem_ty: TypeId| {
            let mut b = FuncBuilder::new(
                mk_item(item_h),
                Signature {
                    arguments: vec![ref_slice, u32_ty],
                    result: elem_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(ref_slice, o);
            let idx = b.param(u32_ty, o);
            let base = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s,
                    from: ref_slice,
                    to: ptr_ty,
                },
                ptr_ty,
                o,
            );
            let off = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: ptr_ty,
                },
                ptr_ty,
                o,
            );
            let val = b.op(e, OpKind::Deref(off), elem_ty, o);
            b.effect(e, OpKind::StoreThrough { ptr: off, v: val }, o);
            b.terminate(e, RTerm::Return(Some(val)));
            (b.finish(), off)
        };

        // 1. Per-type SoaPlan exemption: `PlainPair` enters `physical_slots` while `SoaPair` is
        //    in `SoaPlan`, and `SoaPair` itself stays out.
        let mut soa_layouts = BTreeMap::new();
        soa_layouts.insert(
            soa_pair,
            SoaLayout {
                elem_ty: soa_pair,
                root: SoaAggregate {
                    ty: soa_pair,
                    kind: SoaAggregateKind::Struct,
                    children: Vec::new(),
                    field_to_child: BTreeMap::new(),
                },
                fields: SoaFields::new(),
                elem_size: NonZeroU64::new(8).unwrap(),
                min_cap: 4,
                max_elems: 1024,
                id: 0,
                empty_name: JsName::from("$soa_empty"),
                alloc_name: JsName::from("$soa_alloc"),
                zeroed_name: JsName::from("$soa_zeroed"),
                grow_name: JsName::from("$soa_grow"),
                reserve_name: JsName::from("$soa_reserve"),
                try_reserve_name: JsName::from("$soa_try_reserve"),
                shrink_name: JsName::from("$soa_shrink"),
                copy_name: JsName::from("$soa_copy"),
            },
        );
        let soa_plan = SoaPlan::from_layouts_for_test(soa_layouts);
        let (f_plain, off_plain) =
            build_offset_fn(10, ref_mut_slice_plain, ptr_mut_plain, plain_pair);
        let (f_soa, off_soa) = build_offset_fn(11, ref_mut_slice_soa, ptr_mut_soa, soa_pair);
        let soa_policy = FusePolicy {
            str_repr: crate::lower::StrWireRepr::Bytes,
            slice_policy: SliceCarrierPolicy::Standard,
            slot_policy: SlotScalarPolicy::Expanded {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                soa: Some(&soa_plan),
                pod_flat: None,
                flat_fields: None,
                flat_i64_array: None,
                heap: None,
                ptr_world: None,
            },
        };
        let p_plain = plan_inner(
            &f_plain,
            None,
            &interns.types,
            &interns,
            &Opts::default(),
            soa_policy,
        );
        let p_soa = plan_inner(
            &f_soa,
            None,
            &interns.types,
            &interns,
            &Opts::default(),
            soa_policy,
        );
        assert!(
            p_plain.physical_slots.contains(&off_plain),
            "non-SoA indirect struct pointer must enter physical_slots when unrelated struct is in SoaPlan"
        );
        assert!(
            !p_soa.physical_slots.contains(&off_soa),
            "SoA struct pointer itself must stay out of physical_slots"
        );

        // 2. Non-empty `FlatFieldsPlan` does NOT ban `W64` pointers, while `FlatI64ArrayPlan` does.
        let mut ff_entries = BTreeMap::new();
        ff_entries.insert(
            arr_f64_2,
            FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                len: 2,
                elem_ty: f64_ty,
                elem_kind: FlatLeafKind::DirectScalar,
                keys: vec!["_0".into(), "_1".into()],
            }),
        );
        let ff_plan = FlatFieldsPlan::from_entries(ff_entries);
        let mut fi64_infos = BTreeMap::new();
        fi64_infos.insert(
            arr_u64_2,
            FlatI64ArrayInfo {
                len: 2,
                signed: false,
                elem_ty: u64_ty,
            },
        );
        let fi64_plan = FlatI64ArrayPlan::from_infos(fi64_infos);
        let (f_u64, off_u64) = build_offset_fn(12, ref_mut_slice_u64, ptr_mut_u64, u64_ty);
        let p_u64_ff = plan_inner(
            &f_u64,
            None,
            &interns.types,
            &interns,
            &Opts::default(),
            FusePolicy {
                slot_policy: SlotScalarPolicy::Expanded {
                    byte_views: ByteViewPlan::ProxyFreeElideScalar,
                    soa: None,
                    pod_flat: None,
                    flat_fields: Some(&ff_plan),
                    flat_i64_array: None,
                    heap: None,
                    ptr_world: None,
                },
                ..soa_policy
            },
        );
        assert!(
            p_u64_ff.physical_slots.contains(&off_u64),
            "W64 pointer must still enter physical_slots when only FlatFieldsPlan is non-empty"
        );
        let p_u64_fi64 = plan_inner(
            &f_u64,
            None,
            &interns.types,
            &interns,
            &Opts::default(),
            FusePolicy {
                slot_policy: SlotScalarPolicy::Expanded {
                    byte_views: ByteViewPlan::ProxyFreeElideScalar,
                    soa: None,
                    pod_flat: None,
                    flat_fields: Some(&ff_plan),
                    flat_i64_array: Some(&fi64_plan),
                    heap: None,
                    ptr_world: None,
                },
                ..soa_policy
            },
        );
        assert!(
            !p_u64_fi64.physical_slots.contains(&off_u64),
            "W64 pointer must stay out of physical_slots when FlatI64ArrayPlan is non-empty"
        );

        // 3. World-2 per-value filtering and fail-closed `SliceCastOnly` without `FnPtrWorld`.
        let w2_item = mk_item(13);
        let mut b_w2 = FuncBuilder::new(
            w2_item,
            Signature {
                arguments: vec![ref_mut_slice_u32, ref_mut_slice_u32, u32_ty],
                result: u32_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let s_w1 = b_w2.param(ref_mut_slice_u32, o);
        let s_w2 = b_w2.param(ref_mut_slice_u32, o);
        let idx = b_w2.param(u32_ty, o);
        let base_w1 = b_w2.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s_w1,
                from: ref_mut_slice_u32,
                to: ptr_mut_u32,
            },
            ptr_mut_u32,
            o,
        );
        let off_w1 = b_w2.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_w1,
                r: idx,
                ty: ptr_mut_u32,
            },
            ptr_mut_u32,
            o,
        );
        let v_w1 = b_w2.op(e, OpKind::Deref(off_w1), u32_ty, o);
        b_w2.effect(
            e,
            OpKind::StoreThrough {
                ptr: off_w1,
                v: v_w1,
            },
            o,
        );
        let base_w2 = b_w2.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s_w2,
                from: ref_mut_slice_u32,
                to: ptr_mut_u32,
            },
            ptr_mut_u32,
            o,
        );
        let off_w2 = b_w2.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_w2,
                r: idx,
                ty: ptr_mut_u32,
            },
            ptr_mut_u32,
            o,
        );
        let v_w2 = b_w2.op(e, OpKind::Deref(off_w2), u32_ty, o);
        b_w2.effect(
            e,
            OpKind::StoreThrough {
                ptr: off_w2,
                v: v_w2,
            },
            o,
        );
        let sum = b_w2.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v_w1,
                r: v_w2,
                ty: u32_ty,
            },
            u32_ty,
            o,
        );
        b_w2.terminate(e, RTerm::Return(Some(sum)));
        let f_w2 = b_w2.finish();

        let mut pw_summary = PtrWorldPartitionSummary::default();
        pw_summary.record_item_node(
            w2_item,
            3,
            PtrNode::FnParam {
                item: w2_item,
                param_idx: 0,
            },
        );
        let w2_param_node = PtrNode::FnParam {
            item: w2_item,
            param_idx: 1,
        };
        pw_summary.record_item_node(w2_item, 3, w2_param_node);
        pw_summary.add_flags(
            w2_param_node,
            ComponentFlags::from_bits(
                ComponentFlags::HAS_W2_DEMAND | ComponentFlags::MAY_BE_RAW_ALLOC,
            ),
        );
        let pw_plan = solve_ptr_world(
            &pw_summary,
            PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Active { all_raw: false },
                ByteViewMode::ProxyFreeElideScalar,
                true,
                false,
            ),
        );
        let w2_heap = HeapPlan::default().with_world2_mode(World2Mode::Active { all_raw: false });
        let resolved_pw = pw_plan.resolve_func(
            w2_item,
            &f_w2,
            &interns,
            crate::lower::js::host::EMPTY_ITEMS,
            &w2_heap,
        );

        let js_name = JsName::from("w2_test");
        let summary_item = ItemSummary::synthetic_available(js_name.clone(), Some(w2_item));
        let dummy_body = Body::Function(FnBody {
            item: w2_item,
            signature: f_w2.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let opts = Opts::default();
        let plans = crate::lower::WholeProgramPlans {
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &w2_heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary_item,
            body: crate::item::BodyRef::Decoded(&dummy_body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        assert!(
            matches!(
                FusePolicy::from_input(&input, None).slot_policy,
                SlotScalarPolicy::SliceCastOnly
            ),
            "World-2 active without FnPtrWorld must fail closed to SliceCastOnly"
        );
        let w2_policy = FusePolicy::from_input(&input, Some(&resolved_pw));
        let p_w2 = plan_inner(&f_w2, None, &interns.types, &interns, &opts, w2_policy);
        assert!(
            p_w2.physical_slots.contains(&off_w1),
            "pure World-1 value in World-2-active function must enter physical_slots"
        );
        assert!(
            !p_w2.physical_slots.contains(&off_w2),
            "World-2 / needs_w2_guard value must stay out of physical_slots"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers ConstTree::Unit phi edges, slice_get_unchecked, and plain field/cell views with Offset/proto/transparent fail-closed checks"
    )]
    fn physical_slots_admits_const_unit_phi_slice_get_unchecked_and_field_cell_views() {
        use std::num::NonZeroU64;

        use crate::analysis::byte_views::ByteViewPlan;
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            FieldDescriptor, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            StructMeta, TransparentField, TypeDescriptor,
        };

        let mut interns = Interns::new();
        let s_sgu = interns.intern_str("slice_get_unchecked");
        let s_pair = interns.intern_str("Pair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_proto_holder = interns.intern_str("ProtoHolder");
        let s_proto = interns.intern_str("__proto__");
        let s_wrap = interns.intern_str("WrapU32");
        let s_inner = interns.intern_str("inner");

        let u32_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let slice_u32 = TypeId(3);
        let ref_mut_slice_u32 = TypeId(4);
        let ref_mut_u32 = TypeId(5);
        let ptr_mut_u32 = TypeId(6);
        let pair_ty = TypeId(7);
        let ref_mut_pair = TypeId(8);
        let proto_ty = TypeId(9);
        let ref_mut_proto = TypeId(10);
        let wrap_ty = TypeId(11);
        let ref_mut_wrap = TypeId(12);

        let mk_js = |peeled: TypeId, shape: JsShape, is_indirect: bool| JsFacts {
            is_indirect,
            shape,
            ..JsFacts::plain(peeled)
        };
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(bool_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: slice_u32,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(slice_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_slice_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(
                ref_mut_slice_u32,
                JsShape::Pointer(PointerForm::FatSlice),
                false,
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_u32, JsShape::Pointer(PointerForm::Slot), false),
        });
        interns.intern_type(TypeDescriptor {
            id: ptr_mut_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ptr_mut_u32, JsShape::Pointer(PointerForm::Slot), false),
        });
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 8,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(pair_ty, JsShape::Plain, true),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_pair,
            name: None,
            kind: TypeKind::Reference {
                pointee: pair_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_pair, JsShape::Pointer(PointerForm::Thin), false),
        });
        interns.intern_type(TypeDescriptor {
            id: proto_ty,
            name: Some(s_proto_holder),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 8,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_proto_holder,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_proto),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: mk_js(proto_ty, JsShape::Plain, true),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_proto,
            name: None,
            kind: TypeKind::Reference {
                pointee: proto_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_proto, JsShape::Pointer(PointerForm::Thin), false),
        });
        let mut wrap_js = JsFacts::plain(u32_ty);
        wrap_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: u32_ty,
        });
        interns.intern_type(TypeDescriptor {
            id: wrap_ty,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 8,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: wrap_js,
        });
        interns.intern_type(TypeDescriptor {
            id: ref_mut_wrap,
            name: None,
            kind: TypeKind::Reference {
                pointee: wrap_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: mk_js(ref_mut_wrap, JsShape::Pointer(PointerForm::Slot), false),
        });

        let o = OriginId(0);
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 8,
                local_hash: h,
            },
            instantiation: 0,
        };
        let expanded = FusePolicy {
            str_repr: crate::lower::StrWireRepr::Bytes,
            slice_policy: SliceCarrierPolicy::Standard,
            slot_policy: SlotScalarPolicy::Expanded {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                soa: None,
                pod_flat: None,
                flat_fields: None,
                flat_i64_array: None,
                heap: None,
                ptr_world: None,
            },
        };

        // 1a. `BlockParam` with `ConstTree::Unit` on the `None` edge and a plain slot on `Some`
        //     enters `physical_slots`.
        {
            let mut b = FuncBuilder::new(
                mk_item(1),
                Signature {
                    arguments: vec![bool_ty, ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(bool_ty, o);
            let slice = b.param(ref_mut_slice_u32, o);
            let idx = b.param(u32_ty, o);
            let b_some = b.block();
            let b_none = b.block();
            let join = b.block();
            let p_phi = b.block_param(join, ref_mut_u32, o);
            let tag_phi = b.block_param(join, bool_ty, o);
            let b_use = b.block();
            let b_done = b.block();
            let res_phi = b.block_param(b_done, u32_ty, o);
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                u32_ty,
                o,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let elem = b.op(
                b_some,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let t_true = b.op(
                b_some,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                bool_ty,
                o,
            );
            b.terminate(
                b_some,
                RTerm::Goto(BlockTarget::new(join, vec![elem, t_true])),
            );
            let undef = b.op(b_none, OpKind::Const(ConstTree::Unit), ref_mut_u32, o);
            let t_false = b.op(
                b_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                bool_ty,
                o,
            );
            b.terminate(
                b_none,
                RTerm::Goto(BlockTarget::new(join, vec![undef, t_false])),
            );
            b.terminate(
                join,
                RTerm::Switch {
                    scrut: tag_phi,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, b_use)],
                    default: BlockTarget::new(b_done, vec![c0]),
                },
            );
            let val = b.op(b_use, OpKind::Deref(p_phi), u32_ty, o);
            b.effect(b_use, OpKind::StoreThrough { ptr: p_phi, v: val }, o);
            b.terminate(b_use, RTerm::Goto(BlockTarget::new(b_done, vec![val])));
            b.terminate(b_done, RTerm::Return(Some(res_phi)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                p.physical_slots.contains(&p_phi),
                "Option<&mut u32> BlockParam with ConstTree::Unit None edge must enter physical_slots"
            );
        }

        // 1b. Negative: all-`ConstTree::Unit` `BlockParam` stays out of `physical_slots`.
        {
            let mut b = FuncBuilder::new(
                mk_item(2),
                Signature {
                    arguments: vec![bool_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(bool_ty, o);
            let b1 = b.block();
            let b2 = b.block();
            let join = b.block();
            let p_phi = b.block_param(join, ref_mut_u32, o);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(1, b1)],
                    default: BlockTarget::bare(b2),
                },
            );
            let u1 = b.op(b1, OpKind::Const(ConstTree::Unit), ref_mut_u32, o);
            b.terminate(b1, RTerm::Goto(BlockTarget::new(join, vec![u1])));
            let u2 = b.op(b2, OpKind::Const(ConstTree::Unit), ref_mut_u32, o);
            b.terminate(b2, RTerm::Goto(BlockTarget::new(join, vec![u2])));
            let v = b.op(join, OpKind::Deref(p_phi), u32_ty, o);
            b.terminate(join, RTerm::Return(Some(v)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                !p.physical_slots.contains(&p_phi),
                "all-ConstTree::Unit BlockParam must stay out of physical_slots"
            );
        }

        // 2. `Intrinsic("slice_get_unchecked")` enters `physical_slots`.
        {
            let mut b = FuncBuilder::new(
                mk_item(3),
                Signature {
                    arguments: vec![ref_mut_slice_u32, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let slice = b.param(ref_mut_slice_u32, o);
            let idx = b.param(u32_ty, o);
            let sgu = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_sgu,
                    types: vec![u32_ty],
                    fallback: None,
                    args: vec![slice, idx],
                    track_caller: CallerLocation::None,
                },
                ptr_mut_u32,
                o,
            );
            let v = b.op(e, OpKind::Deref(sgu), u32_ty, o);
            b.effect(e, OpKind::StoreThrough { ptr: sgu, v }, o);
            b.terminate(e, RTerm::Return(Some(v)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                p.physical_slots.contains(&sgu),
                "Intrinsic(slice_get_unchecked) on safe slice must enter physical_slots"
            );
        }

        // 3a. Plain `Proj::Field` `BorrowView` enters `physical_slots` for Deref/StoreThrough
        //     and FAILS CLOSED when fed into `BinaryOp::Offset`.
        {
            let mut b = FuncBuilder::new(
                mk_item(4),
                Signature {
                    arguments: vec![ref_mut_pair],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let pair = b.param(ref_mut_pair, o);
            let fv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(pair),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let v = b.op(e, OpKind::Deref(fv), u32_ty, o);
            b.effect(e, OpKind::StoreThrough { ptr: fv, v }, o);
            b.terminate(e, RTerm::Return(Some(v)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                p.physical_slots.contains(&fv),
                "plain Proj::Field BorrowView used by Deref/StoreThrough must enter physical_slots"
            );

            // Feed the same `Proj::Field` BorrowView into `BinaryOp::Offset` -> must fail closed!
            let mut b_off = FuncBuilder::new(
                mk_item(5),
                Signature {
                    arguments: vec![ref_mut_pair, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e2 = FuncBuilder::ENTRY;
            let pair2 = b_off.param(ref_mut_pair, o);
            let step = b_off.param(u32_ty, o);
            let fv2 = b_off.op(
                e2,
                OpKind::BorrowView {
                    root: Root::Value(pair2),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let off = b_off.op(
                e2,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: fv2,
                    r: step,
                    ty: ref_mut_u32,
                },
                ref_mut_u32,
                o,
            );
            let v2 = b_off.op(e2, OpKind::Deref(off), u32_ty, o);
            b_off.effect(e2, OpKind::StoreThrough { ptr: off, v: v2 }, o);
            b_off.terminate(e2, RTerm::Return(Some(v2)));
            let func_off = b_off.finish();
            let p_off = plan_inner(
                &func_off,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                !p_off.physical_slots.contains(&fv2) && !p_off.physical_slots.contains(&off),
                "FieldOrCell slot fed into BinaryOp::Offset must fail closed out of physical_slots"
            );
        }

        // 3b. Empty-path boxed `Root::Cell` view enters `physical_slots` for Deref/StoreThrough
        //     and FAILS CLOSED when fed into `BinaryOp::Offset`.
        {
            let mut b = FuncBuilder::new(
                mk_item(6),
                Signature {
                    arguments: vec![u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let init = b.param(u32_ty, o);
            let cell = b.cell(u32_ty, true, o);
            b.effect(e, OpKind::CellStore { cell, v: init }, o);
            let cv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let v = b.op(e, OpKind::Deref(cv), u32_ty, o);
            b.effect(e, OpKind::StoreThrough { ptr: cv, v }, o);
            b.terminate(e, RTerm::Return(Some(v)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                p.physical_slots.contains(&cv),
                "empty-path boxed Root::Cell view must enter physical_slots for Deref/StoreThrough"
            );

            // Feed the same `Root::Cell` view into `BinaryOp::Offset` -> must fail closed!
            let mut b_off = FuncBuilder::new(
                mk_item(16),
                Signature {
                    arguments: vec![u32_ty, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e2 = FuncBuilder::ENTRY;
            let init2 = b_off.param(u32_ty, o);
            let step = b_off.param(u32_ty, o);
            let cell2 = b_off.cell(u32_ty, true, o);
            b_off.effect(
                e2,
                OpKind::CellStore {
                    cell: cell2,
                    v: init2,
                },
                o,
            );
            let cv2 = b_off.op(
                e2,
                OpKind::BorrowView {
                    root: Root::Cell(cell2),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let off = b_off.op(
                e2,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: cv2,
                    r: step,
                    ty: ref_mut_u32,
                },
                ref_mut_u32,
                o,
            );
            let v2 = b_off.op(e2, OpKind::Deref(off), u32_ty, o);
            b_off.effect(e2, OpKind::StoreThrough { ptr: off, v: v2 }, o);
            b_off.terminate(e2, RTerm::Return(Some(v2)));
            let func_off = b_off.finish();
            let p_off = plan_inner(
                &func_off,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                !p_off.physical_slots.contains(&cv2) && !p_off.physical_slots.contains(&off),
                "Root::Cell FieldOrCell slot fed into BinaryOp::Offset must fail closed out of physical_slots"
            );
        }

        // 3c. Negative: `"__proto__"` field and `FieldKey::Transparent` field fail closed.
        for (h, param_ty, desc) in [
            (7u64, ref_mut_proto, "__proto__ field"),
            (8u64, ref_mut_wrap, "transparent field"),
        ] {
            let mut b = FuncBuilder::new(
                mk_item(h),
                Signature {
                    arguments: vec![param_ty],
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(param_ty, o);
            let fv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: true,
                },
                ref_mut_u32,
                o,
            );
            let v = b.op(e, OpKind::Deref(fv), u32_ty, o);
            b.effect(e, OpKind::StoreThrough { ptr: fv, v }, o);
            b.terminate(e, RTerm::Return(Some(v)));
            let func = b.finish();
            let p = plan_inner(
                &func,
                None,
                &interns.types,
                &interns,
                &Opts::default(),
                expanded,
            );
            assert!(
                !p.physical_slots.contains(&fv),
                "{desc} BorrowView must fail closed out of physical_slots"
            );
        }
    }
}
