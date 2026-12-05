//! JIR-R: the representation-level SSA form one JIR-S body is lowered through on its way to
//! JavaScript.
//!
//! A [`Func`] is a CFG of blocks with block parameters (no phi nodes), each block a straight
//! sequence of [`Op`]s and one [`RTerm`]. Every op that produces a value defines a fresh
//! [`ValueId`] exactly once; the [`ValueDef`] beside it records the value's Rust type, its
//! [`Carrier`] (the JavaScript shape it travels in) and its diagnostic origin. Storage that MIR
//! addressed as a local and that SSA cannot carry (an address-taken primitive, an aggregate written
//! through projections on several paths, a spread argument) is a [`CellDef`] with explicit
//! `CellAlloc`/`CellLoad`/`CellStore` ops. Places are gone: a borrow is a [`OpKind::BorrowView`]
//! from a [`Root`] through a [`Proj`] path, and a read or write through a pointer is
//! [`OpKind::Deref`]/[`OpKind::StoreThrough`].
//!
//! # Value semantics
//!
//! JIR-R keeps Rust's value semantics: an op reads its operands and produces a new value. An
//! aggregate value carries no identity of its own; the one way to alias storage is a pointer value
//! made by `BorrowView`/`RawView` (or a `SliceView`), and the one way to observe storage is
//! `Deref`/`StoreThrough`/`Field`/`SetField`/cell ops on the thing the pointer names.
//! `SetField`/`SetDiscriminant` mutate the storage of their `base` value in place; that is sound
//! because the borrow checker already proved nothing else observes the old contents (a moved-from
//! or overwritten value is dead). `Move(v)` renames `v` and ends its live range; the verifier
//! rejects any later use of `v`. `Copy(v)` is a value duplicate: for a JS object it is v1's
//! `clone_expr`, for a primitive it is nothing. Block arguments alias like `Move`: passing `v` to
//! a block parameter does not duplicate it.
//!
//! The lowerer is what maps this onto JavaScript object identity (`Carrier::Baseline`), and the
//! two interpreters in the `rcgjs-interp` dev crate are what check that a lowering from JIR-S preserved the
//! meaning: they evaluate a JIR-S `Body` and a JIR-R `Func` on one abstract heap and compare
//! results and traces.
//!
//! # Schema discipline
//!
//! Every enum here is **append-only** (postcard serializes a variant by index): add at the end,
//! never reorder, rename in place, remove, or change a payload; struct fields are positional. A
//! change that cannot be expressed that way bumps [`rcgjs_object::jir::JIR_SCHEMA`]. JIR-R is derived from
//! JIR-S at link time and is not stored in objects today; the derives are there so a lane dump,
//! a cache, or a test fixture can serialize one.
//!
//! # Carrier restrictions (verified)
//!
//! - Every value's carrier is one [`CarrierPolicy`] allows. [`Func::verify`] allows
//!   [`Carrier::Baseline`] alone, which is what every phase before a committed representation plan
//!   verifies under; [`Func::verify_carriers`] is what a plan that has committed other carriers
//!   verifies its rewrite with, naming the carriers it committed. A carrier no plan committed is
//!   still a verify failure, so a lowering can never be handed a shape it has no emission for.
//! - `Host` is accepted by the verifier (it type-checks) when emitted by lowering passes.
//! - An intrinsic is always [`OpKind::Intrinsic`]; `Call` with [`Callee::Intrinsic`] is rejected so
//!   a lowerer has one place to dispatch on the name.

use std::collections::BTreeSet;
use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

use rcgjs_object::index_vec::{Idx, IndexVec};
use rcgjs_object::jir::interns::{Interns, StrId};
use rcgjs_object::jir::origin::{CallerLocation, OriginId};
use rcgjs_object::jir::semantic::{
    AssertMessage, BinaryOp, CallSemantic, Callee, CastKind, ConstTree, DirectItemRef, DropGlue,
    HostPayload, ItemId, Signature, TypeId, UnaryOp,
};
use rcgjs_object::jir::types::{NominalForm, SigAbi, SigTable, TypeKind, TypeTable};
use rcgjs_object::jir::verify::{VerifyError, VerifyErrorKind};

/// An SSA value: an index into [`Func::values`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ValueId(pub u32);

impl Idx for ValueId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("ValueId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// A storage cell: an index into [`Func::cells`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct CellId(pub u32);

impl Idx for CellId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("CellId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// A JIR-R block: an index into [`Func::blocks`]. Block 0 is the entry.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct RBlockId(pub u32);

impl Idx for RBlockId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("RBlockId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// A one-based module-scope spill register slot (`$r1`, `$r2`, ...).
///
/// Backed by [`NonZeroU32`] so invalid slot `0` is unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SpillSlot(pub NonZeroU32);

impl SpillSlot {
    /// Creates a one-based spill slot from a non-zero integer.
    #[inline]
    pub const fn new(index: u32) -> Option<Self> {
        match NonZeroU32::new(index) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Creates a one-based spill slot from a zero-based offset (`0` -> slot `1`, `1` -> slot `2`).
    ///
    /// # Panics
    /// Panics if `zero_based == u32::MAX`.
    #[inline]
    pub const fn from_zero_based(zero_based: u32) -> Self {
        match zero_based.checked_add(1) {
            Some(one_based) => match NonZeroU32::new(one_based) {
                Some(nz) => Self(nz),
                None => unreachable!(),
            },
            None => panic!("SpillSlot overflows u32"),
        }
    }

    /// Returns the one-based register number (`1..=u32::MAX`).
    #[inline]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// Returns the zero-based array index (`0..u32::MAX`).
    #[inline]
    pub const fn zero_based(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// One lowered function.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Func {
    pub item: ItemId,
    /// The Rust signature and JavaScript ABI shape, exactly the JIR-S body's.
    pub sig: Signature,
    /// The parameters in JavaScript ABI order: one per MIR argument, a spread tuple already
    /// counted as its arity by `sig.abi`. Equal to block 0's `params`.
    pub params: Vec<ValueId>,
    /// Indexed by [`ValueId`].
    pub values: IndexVec<ValueId, ValueDef>,
    /// Indexed by [`CellId`].
    pub cells: IndexVec<CellId, CellDef>,
    /// Indexed by [`RBlockId`].
    pub blocks: IndexVec<RBlockId, RBlock>,
}

impl AsRef<Func> for Func {
    #[inline]
    fn as_ref(&self) -> &Func {
        self
    }
}

/// Default stage marker when a consumer accepts any verified [`Func`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AnyStage;

/// Stage marker for a verified JIR-R function before physical ABI rewriting (`AbiPlan::rewrite`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreAbi;

/// Stage marker for a verified JIR-R function after physical ABI rewriting, ready for Phase C
/// lowering.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AbiRewritten;

/// Outcome returned by an in-place pass closure run through [`VerifiedFunc::try_pass`] or
/// [`VerifiedFunc::try_pass_with_interns`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PassResult<T, E> {
    /// The pass left the function unmodified; the existing verification witness stays valid.
    Unchanged(T),
    /// The pass modified the function and requires re-verification before committing.
    Changed(T),
    /// The pass declined or aborted with `E`; the function is discarded without re-verification.
    Abort(E),
}

/// Compile-time capability witness that the wrapped [`Func`] passed IR verification and sits at
/// phantom compiler lifecycle stage `S`.
///
/// Both fields are private so outside code can never construct a `VerifiedFunc` without going
/// through one of the verifying constructors on [`Func`].
///
/// # Compile-time invariants
///
/// Direct construction from outside [`crate::repr`] is rejected:
///
/// ```compile_fail
/// use std::marker::PhantomData;
/// use mires_jir_ssa::repr::{AnyStage, Func, VerifiedFunc};
///
/// fn forge(func: Func) -> VerifiedFunc<AnyStage> {
///     VerifiedFunc {
///         func,
///         _stage: PhantomData,
///     }
/// }
/// ```
///
/// Passing a [`PreAbi`] function where an [`AbiRewritten`] function is required is rejected:
///
/// ```compile_fail
/// use mires_jir_ssa::repr::{AbiRewritten, PreAbi, VerifiedFunc};
///
/// fn lower_phase_c(_func: &VerifiedFunc<AbiRewritten>) {}
///
/// fn bad(func: &VerifiedFunc<PreAbi>) {
///     lower_phase_c(func);
/// }
/// ```
#[derive(Debug)]
pub struct VerifiedFunc<S = AnyStage> {
    func: Func,
    _stage: std::marker::PhantomData<fn(S) -> S>,
}

impl<S> Clone for VerifiedFunc<S> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            func: self.func.clone(),
            _stage: std::marker::PhantomData,
        }
    }
}

impl<S> PartialEq for VerifiedFunc<S> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.func == other.func
    }
}

impl<S> Eq for VerifiedFunc<S> {}

impl<S> VerifiedFunc<S> {
    /// Borrows the verified [`Func`].
    #[inline]
    pub fn as_func(&self) -> &Func {
        &self.func
    }

    /// Unwraps the inner [`Func`] so a pass can mutate and re-verify it.
    #[inline]
    pub fn into_inner(self) -> Func {
        self.func
    }

    /// Erases the phantom stage marker into [`AnyStage`] while preserving the verification witness.
    #[inline]
    pub fn erase_stage(self) -> VerifiedFunc<AnyStage> {
        VerifiedFunc {
            func: self.func,
            _stage: std::marker::PhantomData,
        }
    }

    /// Retags the function's [`ItemId`] metadata without altering any CFG, SSA value, or carrier
    /// checked by [`Func::verify`].
    #[inline]
    #[must_use]
    pub fn with_item(mut self, item: ItemId) -> Self {
        self.func.item = item;
        self
    }

    /// Retargets direct `Call` and `Drop` [`ItemId`]s in place.
    ///
    /// [`Func::verify`] never inspects [`Callee::Direct::item`] or [`DropGlue::Direct::item`], so
    /// updating direct call/drop target item IDs (e.g. for region-scoped clones) preserves every
    /// verified invariant without re-running the verifier.
    pub fn retarget_direct_items(
        &mut self,
        mut map_call: impl FnMut(ItemId, StrId) -> Option<ItemId>,
        mut map_drop: impl FnMut(ItemId, StrId) -> Option<ItemId>,
    ) {
        for block in &mut self.func.blocks {
            for op in block.all_ops_mut() {
                match &mut op.kind {
                    OpKind::Call {
                        callee: Callee::Direct { item, link_name },
                        ..
                    } => {
                        if let Some(new_item) = map_call(*item, *link_name) {
                            *item = new_item;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct { item, link_name },
                        ..
                    } => {
                        if let Some(new_item) = map_drop(*item, *link_name) {
                            *item = new_item;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Rewrites [`CallSemantic`] tags on `OpKind::Call` operations in place.
    ///
    /// [`Func::verify`] never inspects [`CallSemantic`], so updating call semantic annotations
    /// preserves every verified invariant without re-running the verifier.
    pub fn map_call_semantics(&mut self, mut map: impl FnMut(&mut CallSemantic)) {
        for block in &mut self.func.blocks {
            for op in block.all_ops_mut() {
                if let OpKind::Call { semantic, .. } = &mut op.kind {
                    map(semantic);
                }
            }
        }
    }

    /// Runs an in-place pass over the verified [`Func`], re-verifying against `table` iff `mutate`
    /// reports [`PassResult::Changed`].
    ///
    /// In debug builds, [`PassResult::Unchanged`] also `debug_assert!`s that the function still
    /// passes verification so a pass that mutates while claiming no change is caught immediately.
    pub fn try_pass<T, E>(
        mut self,
        table: &TypeTable,
        carriers: impl FnOnce(&Func) -> CarrierPolicy,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, E>,
        map_verify_err: impl FnOnce(VerifyError) -> E,
    ) -> Result<(Self, T), E> {
        match mutate(&mut self.func) {
            PassResult::Unchanged(out) => {
                debug_assert!(
                    self.func
                        .verify_carriers(table, carriers(&self.func))
                        .is_ok(),
                    "pass reported PassResult::Unchanged after leaving Func invalid",
                );
                Ok((self, out))
            }
            PassResult::Changed(out) => {
                let policy = carriers(&self.func);
                self.func
                    .verify_carriers(table, policy)
                    .map_err(map_verify_err)?;
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }

    /// Runs an in-place pass over the verified [`Func`], re-verifying against `interns` iff
    /// `mutate` reports [`PassResult::Changed`].
    ///
    /// In debug builds, [`PassResult::Unchanged`] also `debug_assert!`s that the function still
    /// passes verification so a pass that mutates while claiming no change is caught immediately.
    pub fn try_pass_with_interns<T, E>(
        mut self,
        interns: &Interns,
        carriers: impl FnOnce(&Func) -> CarrierPolicy,
        mutate: impl FnOnce(&mut Func) -> PassResult<T, E>,
        map_verify_err: impl FnOnce(VerifyError) -> E,
    ) -> Result<(Self, T), E> {
        match mutate(&mut self.func) {
            PassResult::Unchanged(out) => {
                debug_assert!(
                    self.func
                        .verify_carriers_with_interns(interns, carriers(&self.func))
                        .is_ok(),
                    "pass reported PassResult::Unchanged after leaving Func invalid",
                );
                Ok((self, out))
            }
            PassResult::Changed(out) => {
                let policy = carriers(&self.func);
                self.func
                    .verify_carriers_with_interns(interns, policy)
                    .map_err(map_verify_err)?;
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }
}

impl VerifiedFunc<PreAbi> {
    /// Advances an unmodified [`PreAbi`] function to [`AbiRewritten`] without re-running the
    /// verifier.
    ///
    /// Callers may only use this when physical ABI rewriting was a no-op for this function.
    /// Modified functions must instead unwrap via [`Self::into_inner`] and re-verify into
    /// `VerifiedFunc<AbiRewritten>`.
    #[inline]
    pub fn into_abi_rewritten_unchanged(self) -> VerifiedFunc<AbiRewritten> {
        VerifiedFunc {
            func: self.func,
            _stage: std::marker::PhantomData,
        }
    }
}

impl<S> std::ops::Deref for VerifiedFunc<S> {
    type Target = Func;

    #[inline]
    fn deref(&self) -> &Func {
        &self.func
    }
}

impl<S> AsRef<Func> for VerifiedFunc<S> {
    #[inline]
    fn as_ref(&self) -> &Func {
        &self.func
    }
}

impl<S> std::borrow::Borrow<Func> for VerifiedFunc<S> {
    #[inline]
    fn borrow(&self) -> &Func {
        &self.func
    }
}

/// The definition-site facts of one SSA value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ValueDef {
    pub ty: TypeId,
    pub carrier: Carrier,
    /// The origin of the op or block parameter defining the value: the local's user name
    /// (`Origin::local_name`) is what the lowerer names a `let` after.
    pub origin: OriginId,
}

/// One storage cell: a MIR local that stays memory rather than becoming SSA values.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CellDef {
    pub ty: TypeId,
    /// Whether the cell is a `[v]` box in the baseline lowering (v1 `uses.rs` `boxed`): an
    /// address-taken direct value whose references need a slot to point at. An unboxed cell is a
    /// plain `let` the lowerer reads and writes by name.
    pub boxed: bool,
    /// The origin of the MIR local the cell stands for.
    pub origin: OriginId,
}

/// The JavaScript shape a value travels in.
///
/// `Baseline` is the canonical ABI shape of the value's Rust type; the remaining variants name
/// committed native carriers accepted by [`Func::verify_carriers`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum Carrier {
    /// Append-only: postcard serializes this enum by index.
    Baseline,
    /// A `String` (or format-kernel argument) carried as a host string.
    HostString,
    /// A default-allocator `Box<T>` whose pointer shape stays canonical while compiler-owned
    /// drop glue releases it without observable allocator or address effects.
    NativeBox,
    /// An order-unobserved default-allocator `BTreeMap<K, V>` backed by a native JavaScript `Map`.
    NativeMap,
}

impl Carrier {
    /// Every carrier variant in discriminant order.
    const ALL: [Self; 4] = [
        Self::Baseline,
        Self::HostString,
        Self::NativeBox,
        Self::NativeMap,
    ];

    /// This carrier's bit in a [`CarrierPolicy`].
    ///
    /// Exhaustively matches every variant so appending a variant beyond [`CarrierPolicy`]'s
    /// 16-bit capacity fails at compile time.
    const fn bit(self) -> u16 {
        const fn checked_bit(variant: Carrier) -> u16 {
            let shift = variant as u32;
            assert!(
                shift < u16::BITS,
                "Carrier variant exceeds CarrierPolicy(u16) bit capacity",
            );
            1u16 << shift
        }

        match self {
            Self::Baseline => const { checked_bit(Self::Baseline) },
            Self::HostString => const { checked_bit(Self::HostString) },
            Self::NativeBox => const { checked_bit(Self::NativeBox) },
            Self::NativeMap => const { checked_bit(Self::NativeMap) },
        }
    }
}

const _: () = {
    assert!(
        Carrier::ALL.len() <= u16::BITS as usize,
        "Carrier variants exceed CarrierPolicy(u16) bit capacity",
    );
    let mut i = 0;
    while i < Carrier::ALL.len() {
        assert!(
            Carrier::ALL[i] as usize == i,
            "Carrier::ALL must list variants in discriminant order",
        );
        assert!(
            (Carrier::ALL[i] as u32) < u16::BITS,
            "Carrier discriminant overflows CarrierPolicy(u16)",
        );
        i += 1;
    }
};

/// The carriers a verified [`Func`] may give its values.
///
/// The plan that commits a carrier is what widens this, and it widens it to exactly what it
/// committed: a value carrying a shape nothing planned for is a bug in the plan, and catching it
/// at the commit is what makes the commit transactional rather than a miscompile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarrierPolicy(u16);

impl CarrierPolicy {
    /// The baseline alone: the v1 ABI shape of every value's Rust type.
    pub const BASELINE: CarrierPolicy = CarrierPolicy(Carrier::Baseline.bit());

    /// Whether a value may carry `carrier`.
    #[must_use]
    pub fn allows(self, carrier: Carrier) -> bool {
        self.0 & carrier.bit() != 0
    }

    /// This policy widened by `carrier`.
    #[must_use]
    pub fn with(self, carrier: Carrier) -> CarrierPolicy {
        CarrierPolicy(self.0 | carrier.bit())
    }
}

/// One block: parameters, straight-line plain ops, and one terminator.
///
/// Any unwind-protected operation lives inside [`RTerm::Invoke::op`] rather than in `plain_ops`,
/// so appending to or retaining `plain_ops` can never displace or delete a protected op.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RBlock {
    pub id: RBlockId,
    /// The values bound on entry from the incoming edge's arguments.
    pub params: Vec<ValueId>,
    /// Non-protected operations executed before [`Self::term`].
    pub plain_ops: Vec<Op>,
    pub term: RTerm,
}

/// Iterator over every [`Op`] in an [`RBlock`] in execution order (`plain_ops`, followed by the
/// embedded [`RTerm::Invoke::op`] if present).
#[derive(Clone, Debug)]
pub struct BlockOps<'a> {
    plain: std::slice::Iter<'a, Op>,
    invoke: Option<&'a Op>,
}

impl<'a> Iterator for BlockOps<'a> {
    type Item = &'a Op;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.plain.next().or_else(|| self.invoke.take())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for BlockOps<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.invoke.take().or_else(|| self.plain.next_back())
    }
}

impl ExactSizeIterator for BlockOps<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.plain.len() + usize::from(self.invoke.is_some())
    }
}

impl std::iter::FusedIterator for BlockOps<'_> {}

/// Mutable iterator over every [`Op`] in an [`RBlock`] in execution order (`plain_ops`, followed
/// by the embedded [`RTerm::Invoke::op`] if present).
#[derive(Debug)]
pub struct BlockOpsMut<'a> {
    plain: std::slice::IterMut<'a, Op>,
    invoke: Option<&'a mut Op>,
}

impl<'a> Iterator for BlockOpsMut<'a> {
    type Item = &'a mut Op;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.plain.next().or_else(|| self.invoke.take())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for BlockOpsMut<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.invoke.take().or_else(|| self.plain.next_back())
    }
}

impl ExactSizeIterator for BlockOpsMut<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.plain.len() + usize::from(self.invoke.is_some())
    }
}

impl std::iter::FusedIterator for BlockOpsMut<'_> {}

impl RBlock {
    /// The operation protected by [`RTerm::Invoke`], if this block terminates with `Invoke`.
    #[inline]
    pub fn invoke_op(&self) -> Option<&Op> {
        self.term.invoke_op()
    }

    /// Mutable access to the operation protected by [`RTerm::Invoke`], if any.
    #[inline]
    pub fn invoke_op_mut(&mut self) -> Option<&mut Op> {
        self.term.invoke_op_mut()
    }

    /// Iterates over every op executed by this block (`plain_ops`, then `invoke_op` if any).
    #[inline]
    pub fn all_ops(&self) -> BlockOps<'_> {
        BlockOps {
            plain: self.plain_ops.iter(),
            invoke: self.term.invoke_op(),
        }
    }

    /// Mutably iterates over every op executed by this block (`plain_ops`, then `invoke_op` if
    /// any).
    #[inline]
    pub fn all_ops_mut(&mut self) -> BlockOpsMut<'_> {
        BlockOpsMut {
            plain: self.plain_ops.iter_mut(),
            invoke: self.term.invoke_op_mut(),
        }
    }

    /// Total number of ops in this block (`plain_ops.len()` plus 1 if terminated by `Invoke`).
    #[inline]
    pub fn op_count(&self) -> usize {
        self.plain_ops.len() + usize::from(self.term.invoke_op().is_some())
    }

    /// Returns the op at logical index `idx` (`0..plain_ops.len()` for plain ops, `plain_ops.len()`
    /// for the embedded `Invoke` op).
    #[inline]
    pub fn op(&self, idx: usize) -> Option<&Op> {
        if idx < self.plain_ops.len() {
            Some(&self.plain_ops[idx])
        } else if idx == self.plain_ops.len() {
            self.term.invoke_op()
        } else {
            None
        }
    }

    /// Returns a mutable reference to the op at logical index `idx`.
    #[inline]
    pub fn op_mut(&mut self, idx: usize) -> Option<&mut Op> {
        if idx < self.plain_ops.len() {
            Some(&mut self.plain_ops[idx])
        } else if idx == self.plain_ops.len() {
            self.term.invoke_op_mut()
        } else {
            None
        }
    }

    /// Whether logical index `idx` refers to the embedded [`RTerm::Invoke::op`].
    #[inline]
    pub fn is_invoke_op(&self, idx: usize) -> bool {
        self.term.invoke_op().is_some() && idx == self.plain_ops.len()
    }

    /// Visits every [`ValueId`] read by this block (all ops in order, then terminator uses).
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        for op in self.all_ops() {
            op.kind.for_each_use(&mut f);
        }
        self.term.for_each_use(f);
    }

    /// Mutably visits every [`ValueId`] read by this block (all ops in order, then terminator
    /// uses).
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        for op in self.all_ops_mut() {
            op.kind.visit_values_mut(&mut f);
        }
        self.term.visit_values_mut(f);
    }
}

/// One operation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Op {
    /// The value defined, for an op that produces one. Which kinds do is fixed by
    /// [`OpKind::produces_value`]; the verifier checks the agreement.
    pub result: Option<ValueId>,
    pub origin: OriginId,
    pub kind: OpKind,
}

/// The operations. See the module documentation for the value semantics.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OpKind {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// A constant at the result's type: a scalar, a string, an aggregate tree, or a global
    /// reference. `ConstTree::Unit` at an aggregate type is that type's zero-sized value.
    Const(ConstTree),
    /// A value duplicate (v1 `clone_expr` when the type `needs_clone`; nothing for a primitive).
    Copy(ValueId),
    /// A rename that ends the operand's live range: the operand is dead after this op.
    Move(ValueId),
    /// A fresh aggregate of type `ty`: struct, tuple, array, closure environment, or the enum
    /// variant `variant` (`0` for a non-enum). `active_field` is the field a union aggregate
    /// initializes; `fields` are the field values in declaration order (one for a union).
    Aggregate {
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: Vec<ValueId>,
    },
    /// An array of `count` copies of `v`.
    Repeat { v: ValueId, count: u64 },
    /// Reads field `field` of `base`, downcast to `variant` first when `Some`. Result type is
    /// the field's type; the JavaScript key is `TypeTable::field(base_ty, variant, field)`.
    Field {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    },
    /// Writes `v` into field `field` of `base`'s storage, downcast to `variant` first when
    /// `Some`. `base` is a value, not a pointer; to write through a pointer, `Deref`-free code
    /// uses `StoreThrough` with a `BorrowView` path instead.
    SetField {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        v: ValueId,
    },
    /// The logical discriminant of `base` at the result's integer type.
    Discriminant(ValueId),
    /// Sets the active variant of `base`'s storage, keeping the fields already written.
    SetDiscriminant { base: ValueId, variant: u32 },
    /// Brings `cell` into existence, uninitialized. Executing it again gives the cell fresh
    /// storage; every load, store, or borrow of the cell must be dominated by an alloc.
    CellAlloc(CellId),
    /// Reads the cell's whole value.
    CellLoad(CellId),
    /// Overwrites the cell's whole value.
    CellStore { cell: CellId, v: ValueId },
    /// A reference to the place `root` then `path`. Result type is the reference type; the
    /// baseline lowering picks the [`rcgjs_object::jir::types::PointerForm`] from it.
    BorrowView {
        root: Root,
        path: Vec<Proj>,
        mutable: bool,
    },
    /// A raw pointer to the place `root` then `path`.
    RawView {
        root: Root,
        path: Vec<Proj>,
        mutable: bool,
    },
    /// A slice pointer over `len` elements starting where `ptr` points (a pointer to an element,
    /// to an array, or another slice pointer). Result type is the slice reference or raw pointer
    /// type; from a slice pointer this re-lengthens it (`from_raw_parts` after `RawParts`).
    SliceView { ptr: ValueId, len: ValueId },
    /// Reads the value `ptr` points at.
    Deref(ValueId),
    /// Writes `v` where `ptr` points.
    StoreThrough { ptr: ValueId, v: ValueId },
    /// `l op r` at operand type `ty` (the type of `l`; `r` differs only for shifts and `Offset`).
    /// The result type is the op's: `bool` for comparisons, `Ordering` for `Cmp`, `(ty, bool)`
    /// for the `WithOverflow` ops, `ty` otherwise.
    Binary {
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    },
    /// `op v` at operand type `ty`.
    Unary { op: UnaryOp, v: ValueId, ty: TypeId },
    /// `v as to`, `v` being of type `from`. A pointer coercion is told apart by its two types
    /// (array pointer to slice pointer, concrete pointer to `dyn` pointer, closure to `fn`).
    Cast {
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    },
    /// A call. `function` is the callee operand for [`Callee::Indirect`] (the function pointer
    /// value) and `None` otherwise. `result` is `None` when the callee returns `()`, never, or
    /// the result is unused. Exceptions propagate unless this op is embedded inside
    /// [`RTerm::Invoke::op`].
    Call {
        callee: Callee,
        function: Option<ValueId>,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
        semantic: CallSemantic,
        host: Option<HostPayload>,
    },
    /// A compiler intrinsic by name with its type arguments and, when it has one, the MIR body
    /// the lowering falls back to.
    Intrinsic {
        name: StrId,
        types: Vec<TypeId>,
        fallback: Option<DirectItemRef>,
        args: Vec<ValueId>,
        track_caller: CallerLocation,
    },
    /// A host operation with no Rust callee. Invoke/construct markers consume a proven private
    /// fixed array as their last argument, rather than the Rust slice a `Call` consumes.
    /// Other host families remain calls until their payload-only contract is supported.
    Host {
        payload: HostPayload,
        args: Vec<ValueId>,
    },
    /// Runs the drop glue of the place `root` then `path`.
    Drop {
        root: Root,
        path: Vec<Proj>,
        glue: DropGlue,
    },
    /// Panics with `msg` unless `cond == expected`.
    Assert {
        cond: ValueId,
        expected: bool,
        msg: RAssertMessage,
        track_caller: CallerLocation,
    },
    /// A construct the lowering could not translate: emits v1's zombie abort at run time. `msg`
    /// is the reason.
    Zombie(StrId),
    /// Reads spill register `slot` (preferred name `$r{slot}`, allocated unique by the plan):
    /// the extra out-parameter of a flat direct call (`jsc_link::plan::abi_flat`). Registers
    /// are one-based ([`SpillSlot`]) and module-scope `let`s, so a read is only meaningful between
    /// the call that wrote it and the next call that may write it — which is what the `Read` purity
    /// in `lower::fuse::op_purity` says.
    SpillRead(SpillSlot),
    /// Writes spill register `index` (preferred name `$r{index}`): how a flat callee returns its
    /// out-fields beyond the first, which the primary return carries.
    SpillWrite { index: SpillSlot, v: ValueId },
}

impl OpKind {
    /// Whether an op of this kind defines a value.
    ///
    /// `Call` and `Intrinsic` may or may not (`result` decides); everything else is fixed.
    pub fn produces_value(&self) -> Option<bool> {
        Some(match self {
            Self::Const(_)
            | Self::Copy(_)
            | Self::Move(_)
            | Self::Aggregate { .. }
            | Self::Repeat { .. }
            | Self::Field { .. }
            | Self::Discriminant(_)
            | Self::CellLoad(_)
            | Self::BorrowView { .. }
            | Self::RawView { .. }
            | Self::SliceView { .. }
            | Self::Deref(_)
            | Self::Binary { .. }
            | Self::Unary { .. }
            | Self::Cast { .. }
            | Self::SpillRead(_) => true,
            Self::SetField { .. }
            | Self::SetDiscriminant { .. }
            | Self::CellAlloc(_)
            | Self::CellStore { .. }
            | Self::StoreThrough { .. }
            | Self::Drop { .. }
            | Self::Assert { .. }
            | Self::Zombie(_)
            | Self::SpillWrite { .. } => false,
            Self::Call { .. } | Self::Intrinsic { .. } | Self::Host { .. } => return None,
        })
    }

    /// Every value this op reads, in operand order.
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }

    /// The value this op moves out of, if it is a `Move`.
    pub fn moved(&self) -> Option<ValueId> {
        match self {
            Self::Move(v) => Some(*v),
            _ => None,
        }
    }

    /// Invokes `f` with every [`ValueId`] operand read by this op, in operand order.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        let path_uses = |path: &[Proj], f: &mut dyn FnMut(ValueId)| {
            for proj in path {
                if let Proj::Index(v) = proj {
                    f(*v);
                }
            }
        };
        let root_uses = |root: &Root, f: &mut dyn FnMut(ValueId)| {
            if let Root::Value(v) = root {
                f(*v);
            }
        };
        match self {
            Self::Const(_)
            | Self::CellAlloc(_)
            | Self::CellLoad(_)
            | Self::Zombie(_)
            | Self::SpillRead(_) => {}
            Self::Copy(v)
            | Self::Move(v)
            | Self::Repeat { v, .. }
            | Self::Field { base: v, .. }
            | Self::Discriminant(v)
            | Self::SetDiscriminant { base: v, .. }
            | Self::CellStore { v, .. }
            | Self::Deref(v)
            | Self::Unary { v, .. }
            | Self::Cast { v, .. }
            | Self::SpillWrite { v, .. } => f(*v),
            Self::Aggregate { fields, .. } => fields.iter().copied().for_each(f),
            Self::SetField { base, v, .. } => {
                f(*base);
                f(*v);
            }
            Self::BorrowView { root, path, .. }
            | Self::RawView { root, path, .. }
            | Self::Drop { root, path, .. } => {
                root_uses(root, &mut f);
                path_uses(path, &mut f);
            }
            Self::SliceView { ptr, len } => {
                f(*ptr);
                f(*len);
            }
            Self::StoreThrough { ptr, v } => {
                f(*ptr);
                f(*v);
            }
            Self::Binary { l, r, .. } => {
                f(*l);
                f(*r);
            }
            Self::Call { function, args, .. } => {
                if let Some(function) = function {
                    f(*function);
                }
                args.iter().copied().for_each(f);
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                args.iter().copied().for_each(f)
            }
            Self::Assert { cond, msg, .. } => {
                f(*cond);
                msg.for_each_use(f);
            }
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this op, in operand order.
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Const(_)
            | Self::CellAlloc(_)
            | Self::CellLoad(_)
            | Self::Zombie(_)
            | Self::SpillRead(_) => {}
            Self::Copy(v)
            | Self::Move(v)
            | Self::Repeat { v, .. }
            | Self::Field { base: v, .. }
            | Self::Discriminant(v)
            | Self::SetDiscriminant { base: v, .. }
            | Self::CellStore { v, .. }
            | Self::Deref(v)
            | Self::Unary { v, .. }
            | Self::Cast { v, .. }
            | Self::SpillWrite { v, .. } => f(v),
            Self::Aggregate { fields, .. } => {
                for field in fields {
                    f(field);
                }
            }
            Self::SetField { base, v, .. } => {
                f(base);
                f(v);
            }
            Self::BorrowView { root, path, .. }
            | Self::RawView { root, path, .. }
            | Self::Drop { root, path, .. } => {
                if let Root::Value(v) = root {
                    f(v);
                }
                for proj in path {
                    if let Proj::Index(v) = proj {
                        f(v);
                    }
                }
            }
            Self::SliceView { ptr, len } => {
                f(ptr);
                f(len);
            }
            Self::StoreThrough { ptr, v } => {
                f(ptr);
                f(v);
            }
            Self::Binary { l, r, .. } => {
                f(l);
                f(r);
            }
            Self::Call { function, args, .. } => {
                if let Some(function) = function {
                    f(function);
                }
                for arg in args {
                    f(arg);
                }
            }
            Self::Intrinsic { args, .. } | Self::Host { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            Self::Assert { cond, msg, .. } => {
                f(cond);
                msg.visit_values_mut(f);
            }
        }
    }

    /// Mutably visits every [`CellId`] referenced by this op.
    pub fn visit_cells_mut(&mut self, mut f: impl FnMut(&mut CellId)) {
        match self {
            Self::CellAlloc(cell)
            | Self::CellLoad(cell)
            | Self::CellStore { cell, .. }
            | Self::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | Self::RawView {
                root: Root::Cell(cell),
                ..
            }
            | Self::Drop {
                root: Root::Cell(cell),
                ..
            } => f(cell),
            _ => {}
        }
    }
}

/// The base of a borrowed, raw-viewed, or dropped place.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Root {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// The storage of an SSA value. With an empty path the value's type must be indirect (an
    /// aggregate: something with storage to point at); a reference to a primitive needs a cell.
    Value(ValueId),
    Cell(CellId),
}

/// One step of a place path. Mirrors [`rcgjs_object::jir::semantic::Projection`] with the index operand an
/// SSA value and the binder casts (which change no storage) left out.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Proj {
    /// Append-only: postcard serializes this enum by index.
    Deref,
    /// Field `field` of the current place; `ty` is the field's type.
    Field {
        field: u32,
        ty: TypeId,
    },
    /// Element `v` (a `usize` value) of an array or slice.
    Index(ValueId),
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

/// [`rcgjs_object::jir::semantic::AssertMessage`] specialized to SSA [`ValueId`] operands.
pub type RAssertMessage = AssertMessage<ValueId>;

/// A block terminator.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RTerm {
    /// Append-only: postcard serializes this enum by index.
    Goto(RBlockId, Vec<ValueId>),
    /// A multi-way branch on the raw unsigned bits of `scrut` (of type `scrut_ty`: an integer,
    /// `bool`, or `char`), as MIR's `SwitchInt` carries them.
    Switch {
        scrut: ValueId,
        scrut_ty: TypeId,
        cases: Vec<(u128, RBlockId, Vec<ValueId>)>,
        default: (RBlockId, Vec<ValueId>),
    },
    /// Returns `Some(v)` or, for a `()`-returning function, `None`.
    Return(Option<ValueId>),
    Unreachable,
    /// Throws `Some(v)` or rethrows the exception in flight (`UnwindResume`).
    Throw(Option<ValueId>),
    /// Protects `op` (a call, intrinsic, host op, drop, or assert) with an unwind handler.
    /// `op.result` is defined at the private `normal` successor, never on the `unwind` edge.
    /// Operations in [`RBlock::plain_ops`] execute outside the protected region.
    Invoke {
        op: Box<Op>,
        normal: (RBlockId, Vec<ValueId>),
        unwind: (RBlockId, Vec<ValueId>),
    },
}

impl RTerm {
    /// Returns the protected operation if this terminator is [`Self::Invoke`].
    #[inline]
    pub fn invoke_op(&self) -> Option<&Op> {
        match self {
            Self::Invoke { op, .. } => Some(op),
            _ => None,
        }
    }

    /// Returns a mutable reference to the protected operation if this terminator is
    /// [`Self::Invoke`].
    #[inline]
    pub fn invoke_op_mut(&mut self) -> Option<&mut Op> {
        match self {
            Self::Invoke { op, .. } => Some(op),
            _ => None,
        }
    }

    /// The successor blocks with the arguments passed on each edge, in order.
    pub fn edges(&self) -> Vec<(RBlockId, &[ValueId])> {
        match self {
            Self::Goto(block, args) => vec![(*block, args.as_slice())],
            Self::Switch { cases, default, .. } => cases
                .iter()
                .map(|(_, block, args)| (*block, args.as_slice()))
                .chain(std::iter::once((default.0, default.1.as_slice())))
                .collect(),
            Self::Invoke { normal, unwind, .. } => vec![
                (normal.0, normal.1.as_slice()),
                (unwind.0, unwind.1.as_slice()),
            ],
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => Vec::new(),
        }
    }

    /// Invokes `f` with every successor block target in terminator order without allocating.
    pub fn for_each_succ(&self, mut f: impl FnMut(RBlockId)) {
        match self {
            Self::Goto(block, _) => f(*block),
            Self::Switch { cases, default, .. } => {
                for (_, block, _) in cases {
                    f(*block);
                }
                f(default.0);
            }
            Self::Invoke { normal, unwind, .. } => {
                f(normal.0);
                f(unwind.0);
            }
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => {}
        }
    }

    /// The successor blocks, in order, without their arguments.
    pub fn successors(&self) -> Vec<RBlockId> {
        let mut succs = Vec::new();
        self.for_each_succ(|block| succs.push(block));
        succs
    }

    /// Mutably visits every outgoing `(target, edge_args)` pair in order.
    pub fn edges_mut(&mut self, mut f: impl FnMut(&mut RBlockId, &mut Vec<ValueId>)) {
        match self {
            Self::Goto(block, args) => f(block, args),
            Self::Switch { cases, default, .. } => {
                for (_, block, args) in cases {
                    f(block, args);
                }
                f(&mut default.0, &mut default.1);
            }
            Self::Invoke { normal, unwind, .. } => {
                f(&mut normal.0, &mut normal.1);
                f(&mut unwind.0, &mut unwind.1);
            }
            Self::Return(_) | Self::Unreachable | Self::Throw(_) => {}
        }
    }

    /// Mutably visits every successor block target in order.
    pub fn targets_mut(&mut self, mut f: impl FnMut(&mut RBlockId)) {
        self.edges_mut(|block, _| f(block));
    }

    /// Invokes `f` with every [`ValueId`] read by this terminator itself (scrutinee,
    /// returned/thrown value, and edge arguments), excluding any embedded [`Self::Invoke::op`]
    /// (which [`RBlock::all_ops`] visits).
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Goto(_, args) => args.iter().copied().for_each(f),
            Self::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                f(*scrut);
                for (_, _, args) in cases {
                    args.iter().copied().for_each(&mut f);
                }
                default.1.iter().copied().for_each(f);
            }
            Self::Invoke { normal, unwind, .. } => {
                normal.1.iter().copied().for_each(&mut f);
                unwind.1.iter().copied().for_each(f);
            }
            Self::Return(v) | Self::Throw(v) => {
                if let Some(v) = v {
                    f(*v);
                }
            }
            Self::Unreachable => {}
        }
    }

    /// Mutably visits every [`ValueId`] read by this terminator itself (scrutinee,
    /// returned/thrown value, and edge arguments), excluding any embedded [`Self::Invoke::op`]
    /// (which [`RBlock::all_ops_mut`] visits).
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Goto(_, args) => {
                for v in args {
                    f(v);
                }
            }
            Self::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                f(scrut);
                for (_, _, args) in cases {
                    for v in args {
                        f(v);
                    }
                }
                for v in &mut default.1 {
                    f(v);
                }
            }
            Self::Invoke { normal, unwind, .. } => {
                for v in &mut normal.1 {
                    f(v);
                }
                for v in &mut unwind.1 {
                    f(v);
                }
            }
            Self::Return(v) | Self::Throw(v) => {
                if let Some(v) = v {
                    f(v);
                }
            }
            Self::Unreachable => {}
        }
    }

    /// Every value the terminator itself reads (the scrutinee, the returned or thrown value, and
    /// every edge argument).
    pub fn uses(&self) -> Vec<ValueId> {
        let mut uses = Vec::new();
        self.for_each_use(|v| uses.push(v));
        uses
    }
}

/// Builds a [`Func`] without hand-rolled ids.
///
/// `new` creates block 0; `param` adds an entry parameter; `block` adds a block; `op` pushes an
/// op that defines a value and returns its id; `effect` pushes one that does not; `terminate`
/// sets a terminator; `finish` returns the `Func`. Nothing here verifies: call [`Func::verify`]
/// on the result.
#[derive(Clone, Debug)]
pub struct FuncBuilder {
    func: Func,
}

impl FuncBuilder {
    /// A function with an empty entry block.
    pub fn new(item: ItemId, sig: Signature) -> Self {
        Self {
            func: Func {
                item,
                sig,
                params: Vec::new(),
                values: IndexVec::new(),
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    id: RBlockId(0),
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Unreachable,
                }]),
            },
        }
    }

    /// The entry block.
    pub const ENTRY: RBlockId = RBlockId(0);

    /// The function built so far, for inspection.
    pub fn func(&self) -> &Func {
        &self.func
    }

    /// Defines a value; the caller is responsible for an op or block parameter binding it.
    pub fn value(&mut self, ty: TypeId, origin: OriginId) -> ValueId {
        self.func.push_value(ty, Carrier::Baseline, origin)
    }

    /// Adds an entry parameter (a block 0 parameter listed in `Func::params`).
    pub fn param(&mut self, ty: TypeId, origin: OriginId) -> ValueId {
        let id = self.value(ty, origin);
        self.func.params.push(id);
        self.func.blocks[Self::ENTRY].params.push(id);
        id
    }

    /// Declares a cell.
    pub fn cell(&mut self, ty: TypeId, boxed: bool, origin: OriginId) -> CellId {
        self.func.cells.push(CellDef { ty, boxed, origin })
    }

    /// Adds an empty block terminated by `Unreachable` until `terminate` replaces that.
    pub fn block(&mut self) -> RBlockId {
        let id = self.func.blocks.next_idx();
        self.func.blocks.push(RBlock {
            id,
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        })
    }

    /// Adds a parameter to `block` (not the entry: use `param` for that).
    pub fn block_param(&mut self, block: RBlockId, ty: TypeId, origin: OriginId) -> ValueId {
        let id = self.value(ty, origin);
        self.func.blocks[block].params.push(id);
        id
    }

    /// Pushes an op that defines a value of type `ty` and returns the value.
    pub fn op(&mut self, block: RBlockId, kind: OpKind, ty: TypeId, origin: OriginId) -> ValueId {
        let result = self.value(ty, origin);
        self.func.blocks[block].plain_ops.push(Op {
            result: Some(result),
            origin,
            kind,
        });
        result
    }

    /// Pushes an op that defines no value.
    pub fn effect(&mut self, block: RBlockId, kind: OpKind, origin: OriginId) {
        self.func.blocks[block].plain_ops.push(Op {
            result: None,
            origin,
            kind,
        });
    }

    /// Terminates `block` with an [`RTerm::Invoke`] whose protected op defines a value of type
    /// `ty`.
    pub fn invoke_op(
        &mut self,
        block: RBlockId,
        kind: OpKind,
        ty: TypeId,
        origin: OriginId,
        normal: (RBlockId, Vec<ValueId>),
        unwind: (RBlockId, Vec<ValueId>),
    ) -> ValueId {
        let result = self.value(ty, origin);
        self.terminate(
            block,
            RTerm::Invoke {
                op: Box::new(Op {
                    result: Some(result),
                    origin,
                    kind,
                }),
                normal,
                unwind,
            },
        );
        result
    }

    /// Terminates `block` with an [`RTerm::Invoke`] whose protected op defines no value.
    pub fn invoke_effect(
        &mut self,
        block: RBlockId,
        kind: OpKind,
        origin: OriginId,
        normal: (RBlockId, Vec<ValueId>),
        unwind: (RBlockId, Vec<ValueId>),
    ) {
        self.terminate(
            block,
            RTerm::Invoke {
                op: Box::new(Op {
                    result: None,
                    origin,
                    kind,
                }),
                normal,
                unwind,
            },
        );
    }

    pub fn terminate(&mut self, block: RBlockId, term: RTerm) {
        self.func.blocks[block].term = term;
    }

    pub fn finish(self) -> Func {
        self.func
    }
}

/// Reverse postorder, adjacency lists, and immediate dominators of a [`Func`]'s CFG from block 0.
///
/// Blocks the entry does not reach are absent from `rpo` and have no dominator; `preds` and
/// `succs` are populated for every block `0..func.blocks.len()`.
#[derive(Clone, Debug)]
pub struct Dominators {
    /// Reachable blocks in reverse postorder.
    pub rpo: Vec<RBlockId>,
    /// Immediate dominator of each block by [`RBlockId`]; `None` for the entry and unreachable blocks.
    pub idom: IndexVec<RBlockId, Option<RBlockId>>,
    /// Position of each block in `rpo`; `None` for unreachable blocks.
    pub order: IndexVec<RBlockId, Option<u32>>,
    /// Deduplicated predecessor blocks for each block, in ascending block-id order.
    pub preds: IndexVec<RBlockId, Vec<RBlockId>>,
    /// Deduplicated in-range successor blocks for each block, in terminator order.
    pub succs: IndexVec<RBlockId, Vec<RBlockId>>,
}

impl Dominators {
    /// Bound on the number of dominator-tree passes. A run needs one pass per nesting level of
    /// irreducible loops, so this is never hit on valid CFGs; it keeps a corrupt graph from
    /// spinning forever.
    const MAX_PASSES: usize = 1000;

    /// Cooper, Harvey and Kennedy's iterative algorithm over reverse postorder.
    pub fn of(func: &Func) -> Self {
        let n = func.blocks.len();
        let mut succs: IndexVec<RBlockId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n);
        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n);
        for (from, block) in func.blocks.iter_enumerated() {
            block.term.for_each_succ(|target| {
                if target.index() < n && !succs[from].contains(&target) {
                    succs[from].push(target);
                    preds[target].push(from);
                }
            });
        }

        let mut order: IndexVec<RBlockId, Option<u32>> = IndexVec::from_elem(None, n);
        let mut rpo = Vec::with_capacity(n);
        if n > 0 {
            // Iterative postorder walk over the prebuilt successor lists (zero per-frame allocs).
            let mut visited: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n);
            let mut stack: Vec<(RBlockId, usize)> = Vec::new();
            visited[FuncBuilder::ENTRY] = true;
            stack.push((FuncBuilder::ENTRY, 0));
            while let Some((block, next)) = stack.last_mut() {
                let b = *block;
                if *next < succs[b].len() {
                    let successor = succs[b][*next];
                    *next += 1;
                    if !visited[successor] {
                        visited[successor] = true;
                        stack.push((successor, 0));
                    }
                } else {
                    rpo.push(b);
                    stack.pop();
                }
            }
            rpo.reverse();
            for (position, &block) in rpo.iter().enumerate() {
                order[block] = Some(position as u32);
            }
        }
        // idom in rpo-position space.
        let mut idom: Vec<Option<u32>> = vec![None; rpo.len()];
        if !rpo.is_empty() {
            idom[0] = Some(0);
            let mut passes = 0usize;
            loop {
                let mut changed = false;
                for (position, &block) in rpo.iter().enumerate().skip(1) {
                    let mut new_idom: Option<u32> = None;
                    for &predecessor in &preds[block] {
                        let Some(p) = order[predecessor] else {
                            continue;
                        };
                        if idom[p as usize].is_none() {
                            continue;
                        }
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(current) => Self::intersect(&idom, p, current),
                        });
                    }
                    if new_idom.is_some() && idom[position] != new_idom {
                        idom[position] = new_idom;
                        changed = true;
                    }
                }
                passes += 1;
                if !changed || passes >= Self::MAX_PASSES {
                    break;
                }
            }
        }
        let mut by_block: IndexVec<RBlockId, Option<RBlockId>> = IndexVec::from_elem(None, n);
        for (position, &block) in rpo.iter().enumerate() {
            if position == 0 {
                continue;
            }
            by_block[block] = idom[position].map(|p| rpo[p as usize]);
        }
        Self {
            rpo,
            idom: by_block,
            order,
            preds,
            succs,
        }
    }

    fn intersect(idom: &[Option<u32>], mut a: u32, mut b: u32) -> u32 {
        let max_steps = 4 * idom.len() + 8;
        let mut steps = 0usize;
        while a != b {
            if steps >= max_steps {
                return 0;
            }
            steps += 1;
            if a > b {
                a = idom[a as usize].unwrap_or(0);
            } else {
                b = idom[b as usize].unwrap_or(0);
            }
        }
        a
    }

    /// Whether `a` dominates `b` (reflexively). Unreachable blocks dominate nothing and are
    /// dominated by nothing.
    pub fn dominates(&self, a: RBlockId, b: RBlockId) -> bool {
        let (Some(oa), Some(mut ob)) = (
            self.order.get(a).copied().flatten(),
            self.order.get(b).copied().flatten(),
        ) else {
            return false;
        };
        let mut current = b;
        // Immediate dominators always strictly precede their children in RPO.
        while ob > oa {
            match self.idom.get(current).copied().flatten() {
                Some(next) if next != current => match self.order.get(next).copied().flatten() {
                    Some(onext) if onext < ob => {
                        current = next;
                        ob = onext;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        current == a
    }

    pub fn is_reachable(&self, block: RBlockId) -> bool {
        self.order.get(block).copied().flatten().is_some()
    }
}

/// Compact bitset backed by `Vec<u64>` for verifier dataflow analyses.
#[derive(Clone, Debug, Eq, PartialEq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn word_count(bits: usize) -> usize {
        bits.div_ceil(64)
    }

    fn empty(bits: usize) -> Self {
        Self {
            words: vec![0; Self::word_count(bits)],
        }
    }

    fn full(bits: usize) -> Self {
        let mut words = vec![u64::MAX; Self::word_count(bits)];
        let rem = bits % 64;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Self { words }
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        let word = bit / 64;
        self.words
            .get(word)
            .is_some_and(|&w| (w & (1u64 << (bit % 64))) != 0)
    }

    #[inline]
    fn insert(&mut self, bit: usize) {
        let word = bit / 64;
        if let Some(slot) = self.words.get_mut(word) {
            *slot |= 1u64 << (bit % 64);
        }
    }

    #[inline]
    fn remove(&mut self, bit: usize) {
        let word = bit / 64;
        if let Some(slot) = self.words.get_mut(word) {
            *slot &= !(1u64 << (bit % 64));
        }
    }

    #[inline]
    fn copy_from(&mut self, other: &Self) {
        self.words.clear();
        self.words.extend_from_slice(&other.words);
    }

    /// Sets `self |= other`. Returns whether any bit changed from 0 to 1.
    #[inline]
    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    /// Sets `self &= other`. Returns whether any bit changed from 1 to 0.
    #[inline]
    fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst & src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }
}

/// Where a value is defined: a block parameter or the `index`-th op of a block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DefSite {
    Param(RBlockId),
    Op(RBlockId, usize),
}

struct Verifier<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    sigs: Option<&'a SigTable>,
    carriers: CarrierPolicy,
    defs: Vec<Option<DefSite>>,
    doms: Dominators,
}

impl<'a> Verifier<'a> {
    fn err(message: impl fmt::Display) -> VerifyError {
        VerifyError::new(format!("JIR-R {message}"))
    }

    fn err_kind(kind: VerifyErrorKind, message: impl fmt::Display) -> VerifyError {
        VerifyError::with_kind(kind, format!("JIR-R {message}"))
    }

    fn value_def(&self, v: ValueId) -> Result<&'a ValueDef, VerifyError> {
        self.func
            .values
            .get(v)
            .ok_or_else(|| Self::err(format!("references missing value v{}", v.0)))
    }

    fn cell_def(&self, c: CellId) -> Result<&'a CellDef, VerifyError> {
        self.func
            .cells
            .get(c)
            .ok_or_else(|| Self::err(format!("references missing cell c{}", c.0)))
    }

    fn block(&self, b: RBlockId) -> Result<&'a RBlock, VerifyError> {
        self.func
            .blocks
            .get(b)
            .ok_or_else(|| Self::err(format!("references missing block b{}", b.0)))
    }

    fn ty(&self, ty: TypeId, context: &str) -> Result<(), VerifyError> {
        self.table.require(ty, context).map(|_| ())
    }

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

    fn is_opaque_ty(&self, ty: TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        matches!(
            self.table.get(peeled).map(|d| &d.kind),
            Some(
                TypeKind::Opaque
                    | TypeKind::Adt {
                        form: NominalForm::Opaque,
                        ..
                    }
            )
        )
    }

    fn is_int_or_opaque(&self, ty: TypeId) -> bool {
        let peeled = self.table.peeled(ty);
        self.table.int_info(peeled).is_some()
            || matches!(
                self.table.get(peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Integer { .. }
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            form: NominalForm::Opaque,
                            ..
                        }
                )
            )
    }

    fn check_binary(
        &self,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        self.ty(ty, "binary operand")?;
        self.expect_type(l, ty, "binary left operand")?;
        let r_ty = self.value_def(r)?.ty;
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
                if self.table.pointee(ty).is_none() && !self.is_opaque_ty(ty) {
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
                    let lp = self.table.peeled(ty);
                    let rp = self.table.peeled(r_ty);
                    let compatible_subtyped = matches!(
                        (
                            self.table.get(lp).map(|d| &d.kind),
                            self.table.get(rp).map(|d| &d.kind),
                        ),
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
                self.expect_type(r, ty, "binary right operand")?;
            }
        }
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.value_def(result)?.ty;
        let res_peeled = self.table.peeled(res_ty);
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
                self.expect_type(result, ty, "binary result")?;
            }
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
                if !self.is_opaque_ty(res_ty) {
                    match self.table.get(res_peeled).map(|d| &d.kind) {
                        Some(TypeKind::Tuple(elems)) if elems.len() == 2 => {
                            if elems[0] != ty && !self.is_opaque_ty(elems[0]) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} tuple element 0 has type {:032x}, expected {:032x}",
                                    result.0, elems[0].0, ty.0
                                )));
                            }
                            let flag_peeled = self.table.peeled(elems[1]);
                            if !matches!(
                                self.table.get(flag_peeled).map(|d| &d.kind),
                                Some(TypeKind::Bool | TypeKind::Opaque)
                            ) {
                                return Err(Self::err(format!(
                                    "checked binary result v{} overflow flag has non-bool type {:032x}",
                                    result.0, elems[1].0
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
                let ok = matches!(
                    self.table.get(res_peeled).map(|d| &d.kind),
                    Some(
                        TypeKind::Bool
                            | TypeKind::Integer { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                form: NominalForm::Opaque,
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
                let ok = matches!(
                    self.table.get(res_peeled).map(|d| &d.kind),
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
        &self,
        v: ValueId,
        count: u64,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let Some(result) = result else {
            return Ok(());
        };
        let res_ty = self.value_def(result)?.ty;
        if self.is_opaque_ty(res_ty) {
            return Ok(());
        }
        let res_peeled = self.table.peeled(res_ty);
        match self.table.get(res_peeled).map(|d| &d.kind) {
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
        &self,
        base: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let base_ty = self.value_def(base)?.ty;
        let base_peeled = self.table.peeled(base_ty);
        // In Rust MIR, `Rvalue::Discriminant(place)` is well-typed for ANY type `T: ?Sized`
        // (e.g., `core::mem::discriminant(&1u32)` in `dev` builds evaluates to `0`), so only
        // verify that the base type is present in the type table.
        let _ = self.table.require(base_peeled, "discriminant base")?;
        if let Some(result) = result {
            let res_ty = self.value_def(result)?.ty;
            let res_peeled = self.table.peeled(res_ty);
            let res_ok = matches!(
                self.table.get(res_peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Opaque
                        | TypeKind::Adt {
                            form: NominalForm::Opaque,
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

    fn check_set_discriminant(&self, base: ValueId, variant: u32) -> Result<(), VerifyError> {
        let base_ty = self.value_def(base)?.ty;
        let base_peeled = self.table.peeled(base_ty);
        let base_desc = self.table.require(base_peeled, "set discriminant base")?;
        match &base_desc.kind {
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            }
            | TypeKind::Coroutine { variants, .. } => {
                if !variants.is_empty() && (variant as usize) >= variants.len() {
                    return Err(Self::err(format!(
                        "SetDiscriminant on v{} variant {variant} out of range (len {})",
                        base.0,
                        variants.len()
                    )));
                }
                Ok(())
            }
            TypeKind::Adt {
                form: NominalForm::Opaque,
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
        &self,
        ptr: ValueId,
        len: ValueId,
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.value_def(ptr)?.ty;
        if self.table.pointee(ptr_ty).is_none()
            && !self.is_view_op(ptr)
            && !self.is_opaque_ty(ptr_ty)
        {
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
            let res_ty = self.value_def(result)?.ty;
            if !self.is_opaque_ty(res_ty) {
                let res_ok = self.table.pointee(res_ty).is_some_and(|pt| {
                    let mut cur = self.table.peeled(pt);
                    for _ in 0..16 {
                        if let Some(tail) = self.table.unsized_tail(cur) {
                            cur = self.table.peeled(tail.ty);
                            continue;
                        }
                        break;
                    }
                    match self.table.get(cur).map(|d| &d.kind) {
                        Some(TypeKind::Slice(_) | TypeKind::Str) => true,
                        Some(
                            TypeKind::Dynamic { .. }
                            | TypeKind::Opaque
                            | TypeKind::Adt {
                                form: NominalForm::Opaque,
                                ..
                            },
                        ) => {
                            is_dyn_meta = true;
                            true
                        }
                        _ => false,
                    }
                });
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
        let len_ty = self.value_def(len)?.ty;
        let len_ok = self.is_int_or_opaque(len_ty)
            || (is_dyn_meta
                && matches!(
                    self.table.get(self.table.peeled(len_ty)).map(|d| &d.kind),
                    Some(
                        TypeKind::RawPointer { .. }
                            | TypeKind::Reference { .. }
                            | TypeKind::Adt {
                                form: NominalForm::Struct | NominalForm::Opaque,
                                ..
                            }
                            | TypeKind::Opaque
                    )
                ));
        if !len_ok {
            return Err(Self::err(format!(
                "SliceView length v{} has non-integer type {:032x}",
                len.0, len_ty.0
            )));
        }
        Ok(())
    }

    fn check_call(
        &self,
        callee: &Callee,
        function: Option<ValueId>,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), VerifyError> {
        if matches!(callee, Callee::Intrinsic { .. }) {
            return Err(Self::err(
                "Call with Callee::Intrinsic; intrinsics are OpKind::Intrinsic",
            ));
        }
        match (callee, function) {
            (Callee::Indirect { signature }, Some(function)) => {
                self.ty(*signature, "indirect callee signature")?;
                self.expect_type(function, *signature, "indirect callee")?;
                let sig_peeled = self.table.peeled(*signature);
                let sig_id = match self.table.get(sig_peeled).map(|d| &d.kind) {
                    Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => Some(*sig),
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            form: NominalForm::Opaque,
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
                        if sig_desc.abi != SigAbi::RustCall
                            && sig_desc.spread_arity.is_none()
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
                                if self.table.get(expected).is_some()
                                    && !self.is_opaque_ty(expected)
                                {
                                    self.expect_type(arg, expected, "indirect call argument")?;
                                }
                            }
                            if let Some(res) = result {
                                if self.table.get(sig_desc.output).is_some()
                                    && !self.is_opaque_ty(sig_desc.output)
                                {
                                    self.expect_type(res, sig_desc.output, "indirect call result")?;
                                }
                            }
                        }
                    }
                }
            }
            (Callee::Indirect { .. }, None) => {
                return Err(Self::err("indirect call without a function value"));
            }
            (_, Some(_)) => {
                return Err(Self::err(
                    "call with a function value but a non-indirect callee",
                ));
            }
            (Callee::Virtual { receiver, .. }, None) => {
                self.ty(*receiver, "virtual call receiver")?;
                if args.is_empty() {
                    return Err(Self::err("virtual call has no receiver argument"));
                }
            }
            (_, None) => {}
        }
        Ok(())
    }

    /// Records definitions and checks structure: ids in range, results agree with kinds, each
    /// value defined exactly once, every op has a valid type and origin-bearing definition.
    fn collect_defs(&mut self) -> Result<(), VerifyError> {
        let func = self.func;
        for (index, def) in func.values.iter().enumerate() {
            self.ty(def.ty, &format!("value v{index}"))?;
            if !self.carriers.allows(def.carrier) {
                return Err(Self::err(format!(
                    "value v{index} has carrier {:?}, which no committed plan allows here",
                    def.carrier
                )));
            }
        }
        for (index, cell) in func.cells.iter().enumerate() {
            self.ty(cell.ty, &format!("cell c{index}"))?;
        }
        self.ty(func.sig.result, "signature result")?;
        for argument in &func.sig.arguments {
            self.ty(*argument, "signature argument")?;
        }
        if func.blocks.is_empty() {
            return Err(Self::err("function has no entry block"));
        }
        if func.blocks[RBlockId(0)].params != func.params {
            return Err(Self::err(
                "entry block parameters differ from the function parameters",
            ));
        }
        if usize::from(func.sig.abi.parameters) != func.params.len() {
            return Err(Self::err(format!(
                "signature declares {} JavaScript parameters but the function has {}",
                func.sig.abi.parameters,
                func.params.len()
            )));
        }
        let define = |v: ValueId, site: DefSite, defs: &mut Vec<Option<DefSite>>| {
            let slot = defs
                .get_mut(v.0 as usize)
                .ok_or_else(|| Self::err(format!("defines missing value v{}", v.0)))?;
            if slot.is_some() {
                return Err(Self::err(format!("value v{} is defined twice", v.0)));
            }
            *slot = Some(site);
            Ok(())
        };
        let check_produces = |index: usize, position: usize, op: &Op| -> Result<(), VerifyError> {
            match (op.kind.produces_value(), op.result) {
                (Some(true), None) => Err(Self::err(format!(
                    "op {position} of b{index} ({}) must define a value",
                    op_name(&op.kind)
                ))),
                (Some(false), Some(_)) => Err(Self::err(format!(
                    "op {position} of b{index} ({}) cannot define a value",
                    op_name(&op.kind)
                ))),
                _ => Ok(()),
            }
        };
        let mut defs = vec![None; func.values.len()];
        for (index, block) in func.blocks.iter().enumerate() {
            if block.id.0 as usize != index {
                return Err(Self::err(format!(
                    "block b{} is stored at index {index}",
                    block.id.0
                )));
            }
            for param in &block.params {
                define(*param, DefSite::Param(block.id), &mut defs)?;
            }
            for (position, op) in block.plain_ops.iter().enumerate() {
                check_produces(index, position, op)?;
                if let Some(result) = op.result {
                    define(result, DefSite::Op(block.id, position), &mut defs)?;
                }
            }
            if let RTerm::Invoke { op, normal, unwind } = &block.term {
                self.block(normal.0)?;
                self.block(unwind.0)?;
                if normal.0 == RBlockId(0)
                    || normal.0 == block.id
                    || normal.0 == unwind.0
                    || func.blocks.iter().any(|predecessor| {
                        let mut targets_normal = false;
                        if predecessor.id != block.id {
                            predecessor.term.for_each_succ(|succ| {
                                if succ == normal.0 {
                                    targets_normal = true;
                                }
                            });
                        }
                        targets_normal
                    })
                {
                    return Err(Self::err("invoke normal successor must be private"));
                }
                if !matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                ) {
                    return Err(Self::err("invoke must protect a call, drop, or assert"));
                }
                check_produces(index, block.plain_ops.len(), op)?;
                if let Some(result) = op.result {
                    define(result, DefSite::Param(normal.0), &mut defs)?;
                }
            }
        }
        for (index, def) in defs.iter().enumerate() {
            if def.is_none() {
                return Err(Self::err(format!("value v{index} is never defined")));
            }
        }
        self.defs = defs;
        Ok(())
    }

    /// Whether the definition of `v` dominates a use at op `position` of `block` (a use in the
    /// terminator is `position == ops.len()`).
    fn dominated(&self, v: ValueId, block: RBlockId, position: usize) -> Result<(), VerifyError> {
        let site = self.defs[v.0 as usize].expect("collect_defs ran");
        let ok = match site {
            DefSite::Param(def_block) => self.doms.dominates(def_block, block),
            DefSite::Op(def_block, def_position) => {
                if def_block == block {
                    def_position < position
                } else {
                    self.doms.dominates(def_block, block)
                }
            }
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
        for (arg, param) in args.iter().zip(&target.params) {
            self.same_type(*arg, *param, "block argument")?;
            let actual = self.value_def(*arg)?.carrier;
            let expected = self.value_def(*param)?.carrier;
            if actual != expected {
                return Err(Self::err(format!(
                    "edge b{} -> b{} passes v{} as {actual:?} to v{} as {expected:?}",
                    from.0, to.0, arg.0, param.0,
                )));
            }
        }
        Ok(())
    }

    fn check_place(&self, root: &Root, path: &[Proj]) -> Result<(), VerifyError> {
        match root {
            Root::Value(v) => {
                let def = self.value_def(*v)?;
                if path.is_empty() && !self.table.is_indirect(def.ty) {
                    return Err(Self::err(format!(
                        "borrow of v{} takes the address of a direct value; use a cell",
                        v.0
                    )));
                }
            }
            Root::Cell(c) => {
                self.cell_def(*c)?;
            }
        }
        for proj in path {
            match proj {
                Proj::Index(v) => {
                    self.value_def(*v)?;
                }
                Proj::Field { ty, .. } => self.ty(*ty, "projection field")?,
                Proj::Deref
                | Proj::ConstantIndex { .. }
                | Proj::Subslice { .. }
                | Proj::Downcast { .. } => {}
            }
        }
        Ok(())
    }

    fn is_view_op(&self, v: ValueId) -> bool {
        matches!(
            self.defs.get(v.0 as usize).copied().flatten(),
            Some(DefSite::Op(block, pos))
                if matches!(
                    self.func.blocks[block].plain_ops[pos].kind,
                    OpKind::BorrowView { .. } | OpKind::RawView { .. }
                )
        )
    }

    fn check_field_access(
        &self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let base_def = self.value_def(base)?;
        if base_def.carrier == Carrier::HostString {
            return Err(Self::err(format!(
                "{what} base v{} has HostString carrier and cannot be field-projected",
                base.0
            )));
        }
        let base_ty = base_def.ty;
        if let Some(descriptor) = self.table.field(base_ty, variant, field) {
            if let Some(v) = value {
                self.expect_type(v, descriptor.ty, what)?;
            }
            return Ok(());
        }
        // `TypeTable::field` does not peel `TypeKind::Pattern`; unwrap any pattern layers first.
        let mut resolved_ty = base_ty;
        for _ in 0..16 {
            let Some(desc) = self.table.get(resolved_ty) else {
                break;
            };
            let TypeKind::Pattern(inner) = desc.kind else {
                break;
            };
            if inner == resolved_ty {
                break;
            }
            resolved_ty = inner;
            if let Some(descriptor) = self.table.field(resolved_ty, variant, field) {
                if let Some(v) = value {
                    self.expect_type(v, descriptor.ty, what)?;
                }
                return Ok(());
            }
        }
        let descriptor = self.table.require(resolved_ty, what)?;
        match &descriptor.kind {
            // Legitimately opaque types have no field descriptors in the type table.
            TypeKind::Opaque
            | TypeKind::Adt {
                form: NominalForm::Opaque,
                ..
            } => Ok(()),
            // Error-tainted coroutines have empty `variants` when `coroutine_layout` failed.
            TypeKind::Coroutine { variants, .. } if variant.is_some() && variants.is_empty() => {
                Ok(())
            }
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
            // Hand-built test descriptors may omit `js.fields` while still populating the element
            // or upvar lists in `TypeKind`; resolve and validate against those directly.
            TypeKind::Tuple(elements) if variant.is_none() && descriptor.js.fields.is_empty() => {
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
            TypeKind::Closure { upvars, .. }
            | TypeKind::CoroutineClosure { upvars, .. }
            | TypeKind::Coroutine { upvars, .. }
                if variant.is_none() && descriptor.js.fields.is_empty() =>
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
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float { .. }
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
            | TypeKind::Coroutine { .. }
            | TypeKind::CoroutineClosure { .. } => Err(Self::err(format!(
                "{what}: v{} of type {:032x} has no field {field} (variant {variant:?})",
                base.0, base_ty.0
            ))),
        }
    }

    fn check_deref_access(
        &self,
        ptr: ValueId,
        value: Option<ValueId>,
        what: &str,
    ) -> Result<(), VerifyError> {
        let ptr_ty = self.value_def(ptr)?.ty;
        match self.table.pointee(ptr_ty) {
            Some(pointee) => {
                if let Some(v) = value {
                    self.expect_type(v, pointee, what)?;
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
                let peeled_ty = self.table.peeled(ptr_ty);
                match self.table.get(peeled_ty).map(|d| &d.kind) {
                    // Opaque/unnormalized pointer types have no pointee descriptor in the table.
                    Some(
                        TypeKind::Opaque
                        | TypeKind::Adt {
                            form: NominalForm::Opaque,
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

    fn check_op(&self, block: RBlockId, position: usize, op: &Op) -> Result<(), VerifyError> {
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
                if let Some(result) = result {
                    self.same_type(*v, result, op_name(&op.kind))?;
                    let from = self.value_def(*v)?.carrier;
                    let to = self.value_def(result)?.carrier;
                    if from != to {
                        return Err(Self::err(format!(
                            "{} reads v{} as {from:?} but writes v{} as {to:?}",
                            op_name(&op.kind),
                            v.0,
                            result.0,
                        )));
                    }
                }
            }
            OpKind::Aggregate { ty, fields, .. } => {
                self.ty(*ty, "aggregate")?;
                if let Some(result) = result {
                    self.expect_type(result, *ty, "aggregate result")?;
                }
                for field in fields {
                    self.value_def(*field)?;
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
                if let Some(result) = result {
                    self.expect_type(result, def.ty, "cell load")?;
                }
            }
            OpKind::CellStore { cell, v } => {
                let def = self.cell_def(*cell)?;
                self.expect_type(*v, def.ty, "cell store")?;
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
                self.ty(*ty, "unary operand")?;
                self.expect_type(*v, *ty, "unary operand")?;
            }
            OpKind::Cast { v, from, to, .. } => {
                self.ty(*from, "cast source")?;
                self.ty(*to, "cast target")?;
                self.expect_type(*v, *from, "cast operand")?;
                if let Some(result) = result {
                    self.expect_type(result, *to, "cast result")?;
                }
            }
            OpKind::Call {
                callee,
                function,
                args,
                ..
            } => {
                self.check_call(callee, *function, args, result)?;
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
            OpKind::Const(_)
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::Zombie(_)
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => {}
        }
        Ok(())
    }

    fn check_term(&self, block: &RBlock) -> Result<(), VerifyError> {
        let position = block.plain_ops.len();
        let mut use_err = None;
        block.term.for_each_use(|v| {
            if use_err.is_none() {
                if let Err(err) = self
                    .value_def(v)
                    .and_then(|_| self.dominated(v, block.id, position))
                {
                    use_err = Some(err);
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
        match &block.term {
            RTerm::Goto(target, args) => self.check_edge(block.id, *target, args)?,
            RTerm::Invoke { normal, unwind, .. } => {
                self.check_edge(block.id, normal.0, &normal.1)?;
                self.check_edge(block.id, unwind.0, &unwind.1)?;
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                self.ty(*scrut_ty, "switch scrutinee")?;
                self.expect_type(*scrut, *scrut_ty, "switch scrutinee")?;
                let mut seen = BTreeSet::new();
                for (value, target, args) in cases {
                    if !seen.insert(*value) {
                        return Err(Self::err(format!(
                            "switch in b{} has duplicate case {value}",
                            block.id.0
                        )));
                    }
                    self.check_edge(block.id, *target, args)?;
                }
                self.check_edge(block.id, default.0, &default.1)?;
            }
            RTerm::Return(v) => match v {
                Some(v) => self.expect_type(*v, self.func.sig.result, "return")?,
                None => {
                    if !self.table.is_zst(self.func.sig.result) {
                        return Err(Self::err(format!(
                            "b{} returns nothing from a function with a non-zero-sized result",
                            block.id.0
                        )));
                    }
                }
            },
            RTerm::Unreachable | RTerm::Throw(_) => {}
        }
        Ok(())
    }

    /// A rethrow needs an exception on every incoming path. Successful protected
    /// cleanup preserves the current exception; a throwing cleanup replaces it.
    fn check_exception_flow(&self) -> Result<(), VerifyError> {
        if !self.func.has_invoke() {
            return Ok(());
        }
        let mut pending = vec![true; self.func.blocks.len()];
        pending[0] = false;
        loop {
            let mut changed = false;
            for &id in &self.doms.rpo {
                let block = &self.func.blocks[id];
                block.term.for_each_succ(|target| {
                    let caught = matches!(&block.term, RTerm::Invoke { unwind, .. }
                        if unwind.0 == target);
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
        for &id in &self.doms.rpo {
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
    /// that point. Also a forward must-be-allocated dataflow for cells.
    fn check_moves_and_cells(&self) -> Result<(), VerifyError> {
        let n = self.func.blocks.len();
        let values = self.func.values.len();
        let cells = self.func.cells.len();
        // Per block: the set of moved values on entry (union over predecessors) and the set of
        // allocated cells on entry (intersection over predecessors; the entry starts empty).
        let mut moved_in: Vec<BitSet> = (0..n).map(|_| BitSet::empty(values)).collect();
        let mut alloc_in: Vec<BitSet> = (0..n).map(|_| BitSet::full(cells)).collect();
        alloc_in[0] = BitSet::empty(cells);

        let mut moved = BitSet::empty(values);
        let mut allocated = BitSet::empty(cells);
        // Iterate to a fixed point over rpo.
        loop {
            let mut changed = false;
            for &block_id in &self.doms.rpo {
                let block_idx = block_id.0 as usize;
                let block = &self.func.blocks[block_id];
                moved.copy_from(&moved_in[block_idx]);
                for param in &block.params {
                    moved.remove(param.0 as usize);
                }
                allocated.copy_from(&alloc_in[block_idx]);
                for op in block.all_ops() {
                    if let OpKind::CellAlloc(cell) = op.kind {
                        allocated.insert(cell.0 as usize);
                    }
                    if let Some(def) = op.result {
                        moved.remove(def.0 as usize);
                    }
                    if let Some(v) = op.kind.moved() {
                        moved.insert(v.0 as usize);
                    }
                }
                for &successor in &self.doms.succs[block_id] {
                    let index = successor.0 as usize;
                    if moved_in[index].union_with(&moved) {
                        changed = true;
                    }
                    if alloc_in[index].intersect_with(&allocated) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for &block_id in &self.doms.rpo {
            let block_idx = block_id.0 as usize;
            let block = &self.func.blocks[block_id];
            moved.copy_from(&moved_in[block_idx]);
            for param in &block.params {
                moved.remove(param.0 as usize);
            }
            allocated.copy_from(&alloc_in[block_idx]);
            for (position, op) in block.all_ops().enumerate() {
                let mut moved_use = None;
                op.kind.for_each_use(|v| {
                    if moved_use.is_none() && moved.contains(v.0 as usize) {
                        moved_use = Some(v);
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
                let cell = match &op.kind {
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
                };
                if let Some(cell) = cell {
                    if !allocated.contains(cell.0 as usize) {
                        return Err(Self::err(format!(
                            "c{} is used at op {position} of b{} before being allocated on \
                             every path",
                            cell.0, block_id.0
                        )));
                    }
                }
                if let OpKind::CellAlloc(cell) = op.kind {
                    allocated.insert(cell.0 as usize);
                }
                if let Some(def) = op.result {
                    moved.remove(def.0 as usize);
                }
                if let Some(v) = op.kind.moved() {
                    moved.insert(v.0 as usize);
                }
            }
            let mut moved_term_use = None;
            block.term.for_each_use(|v| {
                if moved_term_use.is_none() && moved.contains(v.0 as usize) {
                    moved_term_use = Some(v);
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
        OpKind::Zombie(_) => "Zombie",
        OpKind::SpillRead(_) => "SpillRead",
        OpKind::SpillWrite { .. } => "SpillWrite",
    }
}

impl Func {
    /// Whether this function contains protected calls or drops.
    pub fn has_invoke(&self) -> bool {
        self.blocks
            .iter()
            .any(|block| matches!(block.term, RTerm::Invoke { .. }))
    }

    /// Checks the function's SSA and structural invariants against `table`.
    ///
    /// Checked: block 0 exists and its parameters are `params` (as many as the ABI declares);
    /// every value is defined exactly once, by a block parameter or an op whose kind produces a
    /// value; every use is dominated by its definition (RPO dominators; a use in the same block
    /// must come after the definition); every `Goto`/`Switch` edge passes as many arguments as
    /// the target has parameters, with equal types and carriers; `Switch` cases are unique and the
    /// scrutinee has `scrut_ty`; a moved value is not used again on any path (forward
    /// may-be-moved dataflow); a cell is loaded, stored, borrowed, or dropped only where a
    /// `CellAlloc` reaches it on every path; `Copy`/`Move` keep both type and carrier; `CellLoad`/
    /// `CellStore` agree with `CellDef::ty`; `Field`/`SetField` name a valid field and agree with
    /// its type (except on opaque types); `Deref`/`StoreThrough` name a pointer (or synthetic view)
    /// and agree with its pointee; `Cast` operand and
    /// result carry `from` and `to`; `Return` matches the signature; a borrow of a value with an
    /// empty path names an indirect type; every carrier is one the policy allows; `Call` never
    /// carries `Callee::Intrinsic`; every referenced type resolves.
    ///
    /// Not checked (the lowerer declines these itself): intern ids, origin ids (origins live in
    /// the JIR-S origin table beside the function), and the shape of `Const` trees.
    pub fn verify(&self, table: &TypeTable) -> Result<(), VerifyError> {
        self.verify_carriers(table, CarrierPolicy::BASELINE)
    }

    /// [`Func::verify`], additionally validating indirect call signatures against `interns.sigs`.
    pub fn verify_with_interns(&self, interns: &Interns) -> Result<(), VerifyError> {
        self.verify_carriers_with_interns(interns, CarrierPolicy::BASELINE)
    }

    /// [`Func::verify_carriers`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn verify_carriers_with_interns(
        &self,
        interns: &Interns,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        self.verify_inner(&interns.types, Some(&interns.sigs), carriers)
    }

    /// [`Func::verify`], with the carriers a committed representation plan allows.
    ///
    /// This is the one door a non-baseline carrier comes through: a plan widens the policy to
    /// exactly what it committed and verifies its rewritten clone with it, so a carrier the plan
    /// did not choose is a verify failure and therefore a rollback rather than an emission.
    pub fn verify_carriers(
        &self,
        table: &TypeTable,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        self.verify_inner(table, None, carriers)
    }

    /// Verifies this function under [`CarrierPolicy::BASELINE`] and returns a [`VerifiedFunc`]
    /// capability token at stage `S`.
    pub fn into_verified<S>(self, table: &TypeTable) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify(table)?;
        Ok(VerifiedFunc {
            func: self,
            _stage: std::marker::PhantomData,
        })
    }

    /// Verifies this function against `interns` under [`CarrierPolicy::BASELINE`] and returns a
    /// [`VerifiedFunc`] capability token at stage `S`.
    pub fn into_verified_with_interns<S>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_with_interns(interns)?;
        Ok(VerifiedFunc {
            func: self,
            _stage: std::marker::PhantomData,
        })
    }

    /// Like [`Self::into_verified_with_interns`], returning `self` alongside the error on failure
    /// so callers such as SSA construction can inspect the unverified IR before retrying.
    pub fn try_into_verified_with_interns<S>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, Box<(Self, VerifyError)>> {
        match self.verify_with_interns(interns) {
            Ok(()) => Ok(VerifiedFunc {
                func: self,
                _stage: std::marker::PhantomData,
            }),
            Err(err) => Err(Box::new((self, err))),
        }
    }

    /// Verifies this function under `carriers` and returns a [`VerifiedFunc`] capability token at
    /// stage `S`.
    pub fn into_verified_carriers<S>(
        self,
        table: &TypeTable,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_carriers(table, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            _stage: std::marker::PhantomData,
        })
    }

    /// Verifies this function against `interns` under `carriers` and returns a [`VerifiedFunc`]
    /// capability token at stage `S`.
    pub fn into_verified_carriers_with_interns<S>(
        self,
        interns: &Interns,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_carriers_with_interns(interns, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            _stage: std::marker::PhantomData,
        })
    }

    fn verify_inner(
        &self,
        table: &TypeTable,
        sigs: Option<&SigTable>,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        let doms = Dominators::of(self);
        let mut verifier = Verifier {
            func: self,
            table,
            sigs,
            carriers,
            defs: Vec::new(),
            doms,
        };
        verifier.collect_defs()?;
        for block in &self.blocks {
            if !verifier.doms.is_reachable(block.id) {
                // Unreachable blocks are checked for structure only: dominance is undefined there.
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
                for (target, args) in block.term.edges() {
                    verifier.check_edge(block.id, target, args)?;
                }
                continue;
            }
            for (position, op) in block.all_ops().enumerate() {
                verifier.check_op(block.id, position, op)?;
            }
            verifier.check_term(block)?;
        }
        verifier.check_exception_flow()?;
        verifier.check_moves_and_cells()
    }

    /// Returns the definition of SSA value `id`.
    #[inline]
    pub fn value(&self, id: ValueId) -> &ValueDef {
        &self.values[id]
    }

    /// Returns a mutable reference to the definition of SSA value `id`.
    #[inline]
    pub fn value_mut(&mut self, id: ValueId) -> &mut ValueDef {
        &mut self.values[id]
    }

    /// Returns the definition of storage cell `id`.
    #[inline]
    pub fn cell(&self, id: CellId) -> &CellDef {
        &self.cells[id]
    }

    /// Returns a mutable reference to the definition of storage cell `id`.
    #[inline]
    pub fn cell_mut(&mut self, id: CellId) -> &mut CellDef {
        &mut self.cells[id]
    }

    /// Returns basic block `id`.
    #[inline]
    pub fn block(&self, id: RBlockId) -> &RBlock {
        &self.blocks[id]
    }

    /// Returns a mutable reference to basic block `id`.
    #[inline]
    pub fn block_mut(&mut self, id: RBlockId) -> &mut RBlock {
        &mut self.blocks[id]
    }

    /// Allocates and appends a new SSA value definition, returning its [`ValueId`].
    pub fn push_value(&mut self, ty: TypeId, carrier: Carrier, origin: OriginId) -> ValueId {
        self.values.push(ValueDef {
            ty,
            carrier,
            origin,
        })
    }

    /// The type of `v`.
    pub fn ty(&self, v: ValueId) -> Option<TypeId> {
        self.values.get(v).map(|def| def.ty)
    }

    /// The type of a place [`Root`] (either an SSA value or a storage cell).
    pub fn root_ty(&self, root: Root) -> Option<TypeId> {
        match root {
            Root::Value(v) => self.values.get(v).map(|def| def.ty),
            Root::Cell(c) => self.cells.get(c).map(|def| def.ty),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId};

    #[test]
    fn repr_mut_visitors_and_func_helpers() {
        let sig = Signature {
            arguments: Vec::new(),
            result: TypeId(1),
            abi: AbiSignature::default(),
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let mut builder = FuncBuilder::new(item, sig);
        let c0 = builder.cell(TypeId(2), false, OriginId(0));
        let mut func = builder.finish();
        let v0 = func.push_value(TypeId(1), Carrier::Baseline, OriginId(0));
        let v1 = func.push_value(TypeId(1), Carrier::Baseline, OriginId(0));
        assert_eq!(func.root_ty(Root::Value(v0)), Some(TypeId(1)));
        assert_eq!(func.root_ty(Root::Cell(c0)), Some(TypeId(2)));

        let mut op = OpKind::BorrowView {
            root: Root::Cell(c0),
            path: vec![Proj::Index(v0)],
            mutable: false,
        };
        let mut seen = Vec::new();
        op.for_each_use(|v| seen.push(v));
        assert_eq!(seen, vec![v0]);
        op.visit_values_mut(|v| *v = v1);
        op.visit_cells_mut(|c| *c = CellId(3));
        assert_eq!(
            op,
            OpKind::BorrowView {
                root: Root::Cell(CellId(3)),
                path: vec![Proj::Index(v1)],
                mutable: false,
            }
        );

        let mut term = RTerm::Switch {
            scrut: v0,
            scrut_ty: TypeId(1),
            cases: vec![(0, RBlockId(1), vec![v0])],
            default: (RBlockId(2), vec![v1]),
        };
        term.visit_values_mut(|v| {
            if *v == v0 {
                *v = v1;
            }
        });
        term.targets_mut(|b| b.0 += 10);
        assert_eq!(term.uses(), vec![v1, v1, v1]);
        assert_eq!(term.successors(), vec![RBlockId(11), RBlockId(12)]);
    }

    fn dummy_op(result: Option<ValueId>, kind: OpKind) -> Op {
        Op {
            result,
            origin: OriginId(0),
            kind,
        }
    }

    fn invoke_term(op: Op) -> RTerm {
        RTerm::Invoke {
            op: Box::new(op),
            normal: (RBlockId(1), Vec::new()),
            unwind: (RBlockId(2), Vec::new()),
        }
    }

    #[test]
    fn rblock_all_ops_and_invoke_op_preserve_separation() {
        let op0 = dummy_op(Some(ValueId(0)), OpKind::Const(ConstTree::Unit));
        let op1 = dummy_op(Some(ValueId(1)), OpKind::Copy(ValueId(0)));
        let protected_call = dummy_op(
            Some(ValueId(2)),
            OpKind::Call {
                callee: Callee::Nop,
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
        );

        let mut plain = RBlock {
            id: RBlockId(0),
            params: Vec::new(),
            plain_ops: vec![op0.clone()],
            term: RTerm::Return(None),
        };
        assert_eq!(plain.invoke_op(), None);
        assert_eq!(plain.op_count(), 1);
        assert!(!plain.is_invoke_op(0));
        plain.plain_ops.push(op1.clone());
        assert_eq!(
            plain.all_ops().cloned().collect::<Vec<_>>(),
            vec![op0.clone(), op1.clone()]
        );

        // Invoke block keeps the protected op inside RTerm::Invoke so plain_ops mutation
        // can never displace or drop it.
        let mut invoke = RBlock {
            id: RBlockId(0),
            params: Vec::new(),
            plain_ops: vec![op0.clone()],
            term: invoke_term(protected_call.clone()),
        };
        assert_eq!(invoke.invoke_op(), Some(&protected_call));
        assert_eq!(invoke.op_count(), 2);
        assert_eq!(invoke.op(0), Some(&op0));
        assert_eq!(invoke.op(1), Some(&protected_call));
        assert!(!invoke.is_invoke_op(0));
        assert!(invoke.is_invoke_op(1));

        invoke.plain_ops.push(op1.clone());
        assert_eq!(invoke.op_count(), 3);
        assert_eq!(
            invoke.all_ops().cloned().collect::<Vec<_>>(),
            vec![op0.clone(), op1.clone(), protected_call.clone()]
        );
        assert_eq!(
            invoke.all_ops().rev().cloned().collect::<Vec<_>>(),
            vec![protected_call.clone(), op1, op0]
        );

        // Clearing plain_ops still leaves the protected invoke op intact.
        invoke.plain_ops.clear();
        assert_eq!(invoke.op_count(), 1);
        assert_eq!(invoke.op(0), Some(&protected_call));
        assert!(invoke.is_invoke_op(0));
    }

    #[test]
    fn carrier_policy_covers_every_carrier_variant() {
        let mut policy = CarrierPolicy::BASELINE;
        assert!(policy.allows(Carrier::Baseline));
        for &carrier in &Carrier::ALL[1..] {
            assert!(!policy.allows(carrier), "unexpectedly allowed {carrier:?}");
            policy = policy.with(carrier);
            assert!(policy.allows(carrier), "should allow {carrier:?}");
        }
    }

    fn test_type_table() -> TypeTable {
        use rcgjs_object::jir::types::{
            FieldDescriptor, FieldKey, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeMeta,
            VariantDescriptor,
        };

        let make = |id: u128, kind: TypeKind, is_indirect: bool| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };

        let mut table = TypeTable::new();
        // 1: i32, 2: bool
        table.insert(make(
            1,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            false,
        ));
        table.insert(make(2, TypeKind::Bool, false));
        // 3: struct Pair { a: i32, b: bool }
        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(StrId(0)),
                ty: TypeId(1),
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(StrId(1)),
                ty: TypeId(2),
                offset: 4,
            },
        ];
        let mut pair = make(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(2),
                    fields: pair_fields.clone(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            true,
        );
        pair.js.fields = pair_fields;
        table.insert(pair);
        // 4: [i32; 2] (only Index(0) in js.fields, matching backend encoding)
        let mut arr = make(
            4,
            TypeKind::Array {
                element: TypeId(1),
                length: 2,
            },
            true,
        );
        arr.js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: TypeId(1),
            offset: 0,
        }];
        table.insert(arr);
        // 5: &mut i32
        let mut ref_i32 = make(
            5,
            TypeKind::Reference {
                pointee: TypeId(1),
                mutable: true,
            },
            false,
        );
        ref_i32.js.pointer_form = Some(PointerForm::Slot);
        table.insert(ref_i32);
        // 6: TypeKind::Opaque
        table.insert(make(6, TypeKind::Opaque, false));
        // 7: Adt { form: NominalForm::Opaque }
        table.insert(make(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                form: NominalForm::Opaque,
                variants: Vec::new(),
                niche: None,
            },
            false,
        ));
        table
    }

    fn verify_single_block_func(
        arg_tys: Vec<TypeId>,
        result_ty: TypeId,
        build: impl FnOnce(&mut FuncBuilder, &[ValueId]) -> ValueId,
    ) -> Func {
        let sig = Signature {
            arguments: arg_tys.clone(),
            result: result_ty,
            abi: AbiSignature {
                parameters: arg_tys.len() as u16,
                ..AbiSignature::default()
            },
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let mut builder = FuncBuilder::new(item, sig);
        let params: Vec<ValueId> = arg_tys
            .into_iter()
            .map(|ty| builder.param(ty, OriginId(0)))
            .collect();
        let ret = build(&mut builder, &params);
        builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret)));
        builder.finish()
    }

    #[test]
    fn verifier_rejects_invalid_field_and_deref_none_cases() {
        let table = test_type_table();
        const I32: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const PAIR: TypeId = TypeId(3);
        const ARR: TypeId = TypeId(4);
        const REF_I32: TypeId = TypeId(5);
        const OPAQUE: TypeId = TypeId(6);
        const OPAQUE_ADT: TypeId = TypeId(7);

        // Field on non-aggregate scalar must fail.
        let scalar_field = verify_single_block_func(vec![I32], I32, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 0,
                },
                I32,
                OriginId(0),
            )
        });
        assert!(scalar_field.verify(&table).is_err());

        // SetField on non-aggregate scalar must fail.
        let scalar_set_field = verify_single_block_func(vec![I32], I32, |b, p| {
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::SetField {
                    base: p[0],
                    variant: None,
                    field: 0,
                    v: p[0],
                },
                OriginId(0),
            );
            p[0]
        });
        assert!(scalar_set_field.verify(&table).is_err());

        // Out-of-range struct field must fail.
        let bad_pair_field = verify_single_block_func(vec![PAIR], I32, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 2,
                },
                I32,
                OriginId(0),
            )
        });
        assert!(bad_pair_field.verify(&table).is_err());

        // Array field < length verifies and checks element type; field >= length fails.
        let good_arr_field = verify_single_block_func(vec![ARR], I32, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 1,
                },
                I32,
                OriginId(0),
            )
        });
        good_arr_field
            .verify(&table)
            .expect("array element field 1 < length verifies");

        let bad_arr_ty = verify_single_block_func(vec![ARR], BOOL, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 1,
                },
                BOOL,
                OriginId(0),
            )
        });
        assert!(bad_arr_ty.verify(&table).is_err());

        let bad_arr_oob = verify_single_block_func(vec![ARR], I32, |b, p| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p[0],
                    variant: None,
                    field: 2,
                },
                I32,
                OriginId(0),
            )
        });
        assert!(bad_arr_oob.verify(&table).is_err());

        // Legitimately opaque types remain accepted for Field.
        for opaque_ty in [OPAQUE, OPAQUE_ADT] {
            let opaque_field = verify_single_block_func(vec![opaque_ty], I32, |b, p| {
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: p[0],
                        variant: None,
                        field: 0,
                    },
                    I32,
                    OriginId(0),
                )
            });
            opaque_field
                .verify(&table)
                .expect("opaque type field projection verifies");
        }

        // Deref / StoreThrough on non-pointer parameter must fail.
        let bad_deref = verify_single_block_func(vec![I32], I32, |b, p| {
            b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
        });
        assert!(bad_deref.verify(&table).is_err());

        let bad_store = verify_single_block_func(vec![I32], I32, |b, p| {
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr: p[0], v: p[0] },
                OriginId(0),
            );
            p[0]
        });
        assert!(bad_store.verify(&table).is_err());

        // Real pointer Deref verifies matching pointee and rejects mismatched pointee.
        let good_deref = verify_single_block_func(vec![REF_I32], I32, |b, p| {
            b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
        });
        good_deref.verify(&table).expect("valid ref deref verifies");

        let wrong_deref_ty = verify_single_block_func(vec![REF_I32], BOOL, |b, p| {
            b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), BOOL, OriginId(0))
        });
        assert!(wrong_deref_ty.verify(&table).is_err());

        // Synthetic BorrowView with a non-pointer placeholder type remains accepted for
        // Deref and StoreThrough.
        let synthetic_view = verify_single_block_func(vec![PAIR], I32, |b, p| {
            let view = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(p[0]),
                    path: vec![Proj::Field { field: 0, ty: I32 }],
                    mutable: true,
                },
                I32,
                OriginId(0),
            );
            let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(view), I32, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: view,
                    v: loaded,
                },
                OriginId(0),
            );
            loaded
        });
        synthetic_view
            .verify(&table)
            .expect("synthetic BorrowView deref/store verifies");

        // Opaque pointer Deref remains accepted.
        let opaque_deref = verify_single_block_func(vec![OPAQUE], I32, |b, p| {
            b.op(FuncBuilder::ENTRY, OpKind::Deref(p[0]), I32, OriginId(0))
        });
        opaque_deref
            .verify(&table)
            .expect("opaque pointer deref verifies");
    }

    #[test]
    fn dominators_exposes_deduped_preds_succs_and_guards_corrupt_idom() {
        let sig = Signature {
            arguments: vec![TypeId(1)],
            result: TypeId(1),
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 42,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(item, sig);
        let p0 = b.param(TypeId(1), OriginId(0));
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        let dead = b.block();

        // Duplicate edges to `left` in Switch must be deduplicated in `succs` and `preds`.
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: TypeId(1),
                cases: vec![(0, left, Vec::new()), (1, left, Vec::new())],
                default: (right, Vec::new()),
            },
        );
        b.terminate(left, RTerm::Goto(merge, Vec::new()));
        b.terminate(right, RTerm::Goto(merge, Vec::new()));
        b.terminate(merge, RTerm::Return(Some(p0)));
        b.terminate(dead, RTerm::Goto(dead, Vec::new()));

        let mut func = b.finish();
        // Exercise typed Func accessors.
        assert_eq!(func.value(p0).ty, TypeId(1));
        func.value_mut(p0).origin = OriginId(1);
        assert_eq!(func.value(p0).origin, OriginId(1));
        assert_eq!(func.block(merge).id, merge);
        func.block_mut(merge).plain_ops.clear();
        let cell_id = func.cells.push(CellDef {
            ty: TypeId(1),
            boxed: false,
            origin: OriginId(0),
        });
        assert!(!func.cell(cell_id).boxed);
        func.cell_mut(cell_id).boxed = true;
        assert!(func.cell(cell_id).boxed);

        let mut term_succs = Vec::new();
        func.block(FuncBuilder::ENTRY)
            .term
            .for_each_succ(|s| term_succs.push(s));
        assert_eq!(term_succs, vec![left, left, right]);

        let doms = Dominators::of(&func);
        assert_eq!(doms.succs[FuncBuilder::ENTRY], vec![left, right]);
        assert_eq!(doms.preds[left], vec![FuncBuilder::ENTRY]);
        assert_eq!(doms.preds[merge], vec![left, right]);
        assert_eq!(doms.succs[dead], vec![dead]);
        assert_eq!(doms.preds[dead], vec![dead]);
        assert_eq!(doms.idom[merge], Some(FuncBuilder::ENTRY));
        assert!(!doms.is_reachable(dead));
        assert!(doms.dominates(FuncBuilder::ENTRY, merge));
        assert!(!doms.dominates(left, merge));

        // Corrupt self-looping `idom` must terminate in `intersect` instead of spinning forever.
        let corrupt = [Some(0), Some(1), Some(2)];
        assert_eq!(Dominators::intersect(&corrupt, 1, 2), 0);
    }

    #[test]
    fn bitset_and_verifier_handle_more_than_64_values_and_cells() {
        let mut a = BitSet::empty(130);
        let mut b = BitSet::full(130);
        assert!(!a.contains(0));
        assert!(!a.contains(129));
        assert!(b.contains(0));
        assert!(b.contains(63));
        assert!(b.contains(64));
        assert!(b.contains(129));
        assert!(!b.contains(130));

        a.insert(0);
        a.insert(64);
        a.insert(129);
        assert!(a.contains(0) && a.contains(64) && a.contains(129));
        assert!(b.intersect_with(&a));
        assert_eq!(b, a);
        assert!(!b.intersect_with(&a));
        a.remove(64);
        assert!(a.union_with(&b));
        assert!(a.contains(64));
        assert!(!a.union_with(&b));

        // Build a diamond CFG with >64 values and >64 cells, moving value 65 on one branch and
        // allocating cell 65 on only one branch.
        let table = test_type_table();
        const I32: TypeId = TypeId(1);
        let sig = Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let mut builder = FuncBuilder::new(item, sig);
        let p0 = builder.param(I32, OriginId(0));
        let mut last_v = p0;
        let mut last_c = CellId(0);
        for _ in 0..70 {
            last_v = builder.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                I32,
                OriginId(0),
            );
            last_c = builder.cell(I32, false, OriginId(0));
        }
        let left = builder.block();
        let right = builder.block();
        let merge = builder.block();
        builder.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p0,
                scrut_ty: I32,
                cases: vec![(0, left, Vec::new())],
                default: (right, Vec::new()),
            },
        );
        // Move `last_v` only in `left`, and allocate `last_c` only in `left`.
        let _moved = builder.op(left, OpKind::Move(last_v), I32, OriginId(0));
        builder.effect(left, OpKind::CellAlloc(last_c), OriginId(0));
        builder.terminate(left, RTerm::Goto(merge, Vec::new()));
        builder.terminate(right, RTerm::Goto(merge, Vec::new()));
        builder.terminate(merge, RTerm::Return(Some(last_v)));

        let mut func = builder.finish();
        let err = func
            .verify(&table)
            .expect_err("use of v70 after move on left branch must fail");
        assert_eq!(err.kind, VerifyErrorKind::UseAfterMove);

        // Fix the move use, then load `last_c` in `merge`: must fail because `right` never
        // allocated `last_c`.
        let loaded = func.push_value(I32, Carrier::Baseline, OriginId(0));
        func.block_mut(merge).plain_ops.push(Op {
            result: Some(loaded),
            origin: OriginId(0),
            kind: OpKind::CellLoad(last_c),
        });
        func.block_mut(merge).term = RTerm::Return(Some(loaded));
        let err = func
            .verify(&table)
            .expect_err("load of cell 69 allocated on only one branch must fail");
        assert!(err.message.contains("before being allocated"), "{err}");

        // Allocating `last_c` on `right` too makes it verify cleanly.
        func.block_mut(right).plain_ops.push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::CellAlloc(last_c),
        });
        func.verify(&table)
            .expect("cell allocated on both branches verifies");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "covers Binary, Repeat, Discriminant, SliceView, Intrinsic, Spill, and Call verifier rejections"
    )]
    fn tightened_verify_checks_reject_invalid_ops_and_signatures() {
        use rcgjs_object::jir::types::{
            IntFacts, IntRepr, JsFacts, LayoutFacts, SigDescriptor, TypeDescriptor, TypeMeta,
            VariantDescriptor,
        };

        const I32: TypeId = TypeId(10);
        const U32: TypeId = TypeId(11);
        const BOOL: TypeId = TypeId(12);
        const ARR4_I32: TypeId = TypeId(13);
        const ENUM_TY: TypeId = TypeId(14);
        const SLICE_I32: TypeId = TypeId(15);
        const REF_SLICE_I32: TypeId = TypeId(16);
        const REF_I32: TypeId = TypeId(17);
        const FN_PTR: TypeId = TypeId(18);
        const UNIT: TypeId = TypeId(19);

        let mut interns = Interns::new();
        let fn_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![I32, U32],
            output: I32,
            abi: SigAbi::Rust,
            spread_arity: None,
            track_caller: false,
            unwind: false,
        });
        let mk_js = |peeled, int| JsFacts {
            int,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let insert = |interns: &mut Interns, id, kind, int| {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: mk_js(id, int),
            });
        };
        insert(
            &mut interns,
            I32,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            Some(IntFacts {
                signed: true,
                bits: 32,
                repr: IntRepr::Number,
            }),
        );
        insert(
            &mut interns,
            U32,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            Some(IntFacts {
                signed: false,
                bits: 32,
                repr: IntRepr::Number,
            }),
        );
        insert(&mut interns, BOOL, TypeKind::Bool, None);
        insert(
            &mut interns,
            ARR4_I32,
            TypeKind::Array {
                element: I32,
                length: 4,
            },
            None,
        );
        insert(
            &mut interns,
            ENUM_TY,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                form: NominalForm::Enum,
                args: Vec::new(),
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            None,
        );
        insert(&mut interns, SLICE_I32, TypeKind::Slice(I32), None);
        insert(
            &mut interns,
            REF_SLICE_I32,
            TypeKind::Reference {
                pointee: SLICE_I32,
                mutable: false,
            },
            None,
        );
        insert(
            &mut interns,
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            None,
        );
        insert(&mut interns, FN_PTR, TypeKind::FnPtr { sig: fn_sig }, None);
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts {
                size: Some(0),
                align: Some(1),
                zst: true,
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js(UNIT, None),
        });

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        };

        // 1. Binary right operand type mismatch rejected.
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![I32, U32], I32));
            let p0 = b.param(I32, OriginId(0));
            let p1 = b.param(U32, OriginId(0));
            let bad = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p0,
                    r: p1,
                    ty: I32,
                },
                I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
            assert!(b.finish().verify(&interns.types).is_err());
        }

        // 2. Repeat count mismatch rejected.
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![I32], ARR4_I32));
            let p0 = b.param(I32, OriginId(0));
            let bad = b.op(
                FuncBuilder::ENTRY,
                OpKind::Repeat { v: p0, count: 5 },
                ARR4_I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
            assert!(b.finish().verify(&interns.types).is_err());
        }

        // 3. Discriminant on bare scalar is valid in Rust MIR (`core::mem::discriminant(&1i32)`),
        //    non-integer Discriminant result is rejected, and SetDiscriminant out-of-range is rejected.
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
            let p0 = b.param(I32, OriginId(0));
            let ok = b.op(
                FuncBuilder::ENTRY,
                OpKind::Discriminant(p0),
                I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
            assert!(b.finish().verify(&interns.types).is_ok());
        }
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![I32], REF_I32));
            let p0 = b.param(I32, OriginId(0));
            let bad = b.op(
                FuncBuilder::ENTRY,
                OpKind::Discriminant(p0),
                REF_I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
            assert!(b.finish().verify(&interns.types).is_err());
        }
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![ENUM_TY], UNIT));
            let p0 = b.param(ENUM_TY, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::SetDiscriminant {
                    base: p0,
                    variant: 5,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            assert!(b.finish().verify(&interns.types).is_err());
        }

        // 4. SliceView with non-integer length rejected; valid SliceView accepted.
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![REF_I32, BOOL], REF_SLICE_I32));
            let ptr = b.param(REF_I32, OriginId(0));
            let len = b.param(BOOL, OriginId(0));
            let bad = b.op(
                FuncBuilder::ENTRY,
                OpKind::SliceView { ptr, len },
                REF_SLICE_I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
            assert!(b.finish().verify(&interns.types).is_err());
        }

        // 5. SpillSlot(NonZeroU32) rejects slot 0 at construction; SpillSlot(1) verifies cleanly.
        assert_eq!(SpillSlot::new(0), None);
        {
            let slot1 = SpillSlot::new(1).expect("slot 1 is non-zero");
            let mut b = FuncBuilder::new(item, mk_sig(vec![I32], I32));
            let p0 = b.param(I32, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::SpillWrite {
                    index: slot1,
                    v: p0,
                },
                OriginId(0),
            );
            let ok = b.op(
                FuncBuilder::ENTRY,
                OpKind::SpillRead(slot1),
                I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
            assert!(b.finish().verify(&interns.types).is_ok());
        }

        // 6. Indirect call argument count / type mismatch caught by `verify_with_interns`.
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![FN_PTR, I32], I32));
            let f = b.param(FN_PTR, OriginId(0));
            let x = b.param(I32, OriginId(0));
            let bad = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: Callee::Indirect { signature: FN_PTR },
                    function: Some(f),
                    args: vec![x], // signature expects (I32, U32)!
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad)));
            assert!(b.finish().verify_with_interns(&interns).is_err());
        }
        {
            let mut b = FuncBuilder::new(item, mk_sig(vec![FN_PTR, I32, U32], I32));
            let f = b.param(FN_PTR, OriginId(0));
            let x = b.param(I32, OriginId(0));
            let y = b.param(U32, OriginId(0));
            let ok = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: Callee::Indirect { signature: FN_PTR },
                    function: Some(f),
                    args: vec![x, y],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                I32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
            assert!(b.finish().verify_with_interns(&interns).is_ok());
        }
    }

    #[test]
    fn verified_func_enforces_verification_and_stage_transitions() {
        use rcgjs_object::jir::semantic::InlineHint;
        use rcgjs_object::jir::types::{
            IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeMeta,
        };

        let mut interns = Interns::new();
        let i32_ty = TypeId(1);
        interns.intern_type(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: i32_ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let sig = Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: i32_ty,
        };

        // Invalid IR cannot enter `VerifiedFunc`.
        let mut bad = FuncBuilder::new(item, sig.clone());
        bad.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ValueId(99))));
        assert!(bad
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .is_err());

        // Valid IR enters `VerifiedFunc<PreAbi>`, supports `with_item` and `try_pass_with_interns`,
        // and advances to `VerifiedFunc<AbiRewritten>`.
        let mut good = FuncBuilder::new(item, sig);
        let c = good.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            i32_ty,
            OriginId(0),
        );
        good.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        let pre: VerifiedFunc<PreAbi> = good
            .finish()
            .into_verified_with_interns(&interns)
            .expect("valid func verifies");
        let retagged = pre.with_item(ItemId {
            instantiation: 9,
            ..item
        });
        assert_eq!(retagged.item.instantiation, 9);

        let (retagged, out) = retagged
            .try_pass_with_interns(
                &interns,
                |_| CarrierPolicy::BASELINE,
                |func| {
                    func.blocks[RBlockId(0)].plain_ops[0].kind =
                        OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 });
                    PassResult::<u32, VerifyError>::Changed(42)
                },
                |e| e,
            )
            .expect("valid rewrite re-verifies");
        assert_eq!(out, 42);

        // An invalid rewrite fails re-verification.
        let invalid_rewrite = retagged.clone().try_pass_with_interns(
            &interns,
            |_| CarrierPolicy::BASELINE,
            |func| {
                func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
                PassResult::<(), VerifyError>::Changed(())
            },
            |e| e,
        );
        assert!(invalid_rewrite.is_err());

        let rewritten: VerifiedFunc<AbiRewritten> = retagged.into_abi_rewritten_unchanged();
        let erased: VerifiedFunc<AnyStage> = rewritten.erase_stage();
        assert_eq!(
            erased.blocks[RBlockId(0)].plain_ops[0].kind,
            OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 })
        );
    }
}
