//! Compile-time verification capability tokens, lifecycle stages, carrier-widening commits, and
//! zero-trust pass handles for JIR-R [`Func`]s.
//!
//! Keeping [`VerifiedFunc`], [`CarrierCommit`], [`FuncMut`], and [`RBlockMut`] inside this module
//! isolates the trusted computing base: outside code can neither construct a [`VerifiedFunc`]
//! without passing verification, nor widen its [`CarrierPolicy`] without an explicit
//! [`CarrierCommit`], nor mutate a verified [`Func`] without triggering unconditional
//! re-verification.

use std::borrow::Borrow;
use std::marker::PhantomData;
use std::ops::Deref;

use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{CallSemantic, DropGlue, ItemId, Signature, TypeId};
use mires_object::jir::types::TypeTable;
use mires_object::jir::verify::VerifyError;

use super::{
    BlockOpsMut, Carrier, CarrierPolicy, CellDef, CellId, Func, InvokeOp, Op, OpLoc, OpMut, OpSlot,
    RBlock, RBlockId, RCallee, RTerm, ThrowingOpMut, ValueDef, ValueId,
};

mod private {
    pub trait Sealed {}
    impl Sealed for super::AnyStage {}
    impl Sealed for super::PreAbi {}
    impl Sealed for super::AbiRewritten {}
}

/// Sealed marker trait for valid [`VerifiedFunc`] compiler lifecycle stages.
pub trait FuncStage: private::Sealed {
    /// Whether [`super::OpKind::SpillRead`] and [`super::OpKind::SpillWrite`] are allowed at this
    /// stage.
    ///
    /// Physical ABI rewriting (`AbiPlan::rewrite`) is the sole compiler phase that introduces
    /// module-scope spill ops, so [`PreAbi`] rejects them (`false`) while [`AbiRewritten`] and
    /// stage-erased [`AnyStage`] accept them (`true`).
    const ALLOWS_SPILLS: bool;
}

impl FuncStage for AnyStage {
    const ALLOWS_SPILLS: bool = true;
}

impl FuncStage for PreAbi {
    const ALLOWS_SPILLS: bool = false;
}

impl FuncStage for AbiRewritten {
    const ALLOWS_SPILLS: bool = true;
}

/// Sealed marker trait for initial [`VerifiedFunc`] stages that may be entered directly from a
/// freshly verified [`Func`] ([`AnyStage`] or [`PreAbi`]).
///
/// [`AbiRewritten`] intentionally does **not** implement `InitialStage`: a raw [`Func`] cannot
/// construct `VerifiedFunc<AbiRewritten>` directly and must transition through
/// [`VerifiedFunc<PreAbi>`](VerifiedFunc).
pub trait InitialStage: FuncStage {}

impl InitialStage for AnyStage {}
impl InitialStage for PreAbi {}

/// Default stage marker when a consumer accepts any verified [`Func`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AnyStage;

/// Stage marker for a verified JIR-R function before physical ABI rewriting (`AbiPlan::rewrite`).
///
/// Rejects [`super::OpKind::SpillRead`] and [`super::OpKind::SpillWrite`] during verification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreAbi;

/// Stage marker for a verified JIR-R function after physical ABI rewriting, ready for Phase C
/// lowering.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AbiRewritten;

/// Explicit capability token authorizing [`VerifiedFunc::try_commit_carriers`] and
/// [`VerifiedFunc::try_commit_carriers_with_interns`] to widen a verified function's
/// [`CarrierPolicy`].
///
/// Ordinary optimization passes do not accept a `CarrierCommit` and are always re-verified under
/// the function's existing [`VerifiedFunc::carrier_policy`], so an accidental carrier mutation
/// fails verification rather than silently widening the policy. Only a representation plan that
/// has committed to emitting a non-baseline [`Carrier`] should mint a `CarrierCommit`.
///
/// # Compile-time invariants
///
/// Direct construction from outside this module is rejected because the backing policy field is
/// private:
///
/// ```compile_fail,E0451
/// use mires_jir_ssa::repr::{CarrierCommit, CarrierPolicy};
///
/// let _ = CarrierCommit {
///     policy: CarrierPolicy::BASELINE,
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarrierCommit {
    policy: CarrierPolicy,
}

impl CarrierCommit {
    /// Mints a carrier-widening token authorizing every carrier in `policy`.
    ///
    /// When committed onto a [`VerifiedFunc`], the function's policy becomes
    /// `func.carrier_policy().union(commit.policy())` (monotone widening; previously committed
    /// carriers are preserved).
    #[inline]
    #[must_use]
    pub const fn new(policy: CarrierPolicy) -> Self {
        Self { policy }
    }

    /// Mints a carrier-widening token authorizing `carrier` (in addition to
    /// [`Carrier::Baseline`]).
    #[inline]
    #[must_use]
    pub const fn allowing(carrier: Carrier) -> Self {
        Self {
            policy: CarrierPolicy::BASELINE.with(carrier),
        }
    }

    /// Widens this commit token to also authorize `carrier`.
    #[inline]
    #[must_use]
    pub const fn with(self, carrier: Carrier) -> Self {
        Self {
            policy: self.policy.with(carrier),
        }
    }

    /// Combines two commit tokens into one authorizing the union of both policies.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self {
            policy: self.policy.union(other.policy),
        }
    }

    /// Returns the [`CarrierPolicy`] carried by this commit token.
    #[inline]
    #[must_use]
    pub const fn policy(self) -> CarrierPolicy {
        self.policy
    }
}

/// Outcome of the read-only analysis phase in [`VerifiedFunc::run_plan`] or
/// [`VerifiedFunc::run_plan_with_interns`].
///
/// Separating immutable analysis (`&Func -> Decision<T, P>`) from mutation (`(&mut Func, P) -> T`)
/// makes it a compile-time error for a skipping pass to mutate the function, while skipping
/// re-verification with zero cost on [`Self::Skip`].
///
/// # Compile-time invariants
///
/// An analysis closure returning [`Decision::Skip`] only receives `&Func` and cannot mutate the IR:
///
/// ```compile_fail,E0596
/// use mires_jir_ssa::repr::{Decision, PreAbi, RBlockId, RTerm, VerifiedFunc};
/// use mires_object::jir::types::TypeTable;
///
/// fn sneaky_skip(vf: VerifiedFunc<PreAbi>, table: &TypeTable) {
///     let _ = vf.run_plan(
///         table,
///         |func| {
///             func.blocks[RBlockId(0)].term = RTerm::Unreachable;
///             Decision::<(), ()>::Skip(())
///         },
///         |_func, ()| {},
///     );
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Decision<T, P> {
    /// No rewrite is needed; return `T` and preserve the existing [`VerifiedFunc`] without
    /// re-verifying.
    Skip(T),
    /// Commit to applying rewrite plan `P` and unconditionally re-verifying the mutated function.
    Rewrite(P),
}

/// Outcome returned by an in-place pass closure run through legacy [`VerifiedFunc::try_pass`] or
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

/// RAII guard ensuring child dirty flags propagate into a parent [`FuncMut`] even across unwinds.
struct PropagateDirty<'a> {
    parent: &'a mut bool,
    child: bool,
}

impl Drop for PropagateDirty<'_> {
    fn drop(&mut self) {
        if self.child {
            *self.parent = true;
        }
    }
}

/// Dirty-tracking mutable handle to a [`Func`] inside a verified streaming pass.
///
/// Implements [`Deref<Target = Func>`] so read-only inspection has zero overhead and never marks
/// the function dirty. Does **not** implement [`DerefMut`](std::ops::DerefMut), and all fields are
/// private: every mutating accessor sets the dirty flag **before** returning a mutable reference.
///
/// A pass run through [`VerifiedFunc::try_pass_tracked`],
/// [`VerifiedFunc::try_pass_tracked_with_interns`], [`VerifiedFunc::try_commit_carriers`], or
/// [`VerifiedFunc::try_commit_carriers_with_interns`] therefore cannot mutate the function without
/// triggering unconditional re-verification in both debug and release builds.
///
/// # Compile-time invariants
///
/// Direct construction from outside this module is rejected:
///
/// ```compile_fail,E0451
/// use mires_jir_ssa::repr::{Func, FuncMut};
///
/// fn forge<'a>(func: &'a mut Func, dirty: &'a mut bool) -> FuncMut<'a> {
///     FuncMut { func, dirty }
/// }
/// ```
///
/// Bypassing dirty tracking through `DerefMut` is rejected:
///
/// ```compile_fail,E0596
/// use mires_jir_ssa::repr::{Func, FuncMut};
///
/// fn bypass<'a>(fm: &'a mut FuncMut<'_>) -> &'a mut Func {
///     &mut *fm
/// }
/// ```
///
/// Directly mutating a dereferenced field without a tracking accessor is rejected:
///
/// ```compile_fail,E0596
/// use mires_jir_ssa::repr::{FuncMut, RBlockId, RTerm};
///
/// fn direct_field_write(fm: &mut FuncMut<'_>) {
///     fm.blocks[RBlockId(0)].term = RTerm::Unreachable;
/// }
/// ```
///
/// Higher-ranked scoping prevents swapping a tracked [`FuncMut`] with another clean handle to
/// clear its dirty flag:
///
/// ```compile_fail,E0521
/// use mires_jir_ssa::repr::{Func, FuncMut, PreAbi, VerifiedFunc};
/// use mires_object::jir::types::TypeTable;
///
/// fn swap_handles(vf: VerifiedFunc<PreAbi>, other: &mut Func, table: &TypeTable) {
///     let _ = vf.try_pass_tracked(table, |outer| {
///         outer.mark_dirty();
///         let _ = FuncMut::track(other, |inner| {
///             std::mem::swap(outer, inner);
///         });
///     });
/// }
/// ```
#[derive(Debug)]
pub struct FuncMut<'a> {
    func: &'a mut Func,
    dirty: &'a mut bool,
}

impl<'a> FuncMut<'a> {
    /// Runs `f` with a scoped dirty-tracking [`FuncMut`] over a raw `&mut Func` (for unit tests
    /// or non-verified scratch probes), returning `(output, dirty)`.
    ///
    /// Because `f` receives a higher-ranked `&mut FuncMut<'_>`, callers cannot unify its lifetime
    /// with an outer [`VerifiedFunc::try_pass_tracked`] handle to swap out or clear a dirty flag.
    #[inline]
    pub fn track<T>(func: &mut Func, f: impl FnOnce(&mut FuncMut<'_>) -> T) -> (T, bool) {
        let mut dirty = false;
        let mut handle = FuncMut {
            func,
            dirty: &mut dirty,
        };
        let out = f(&mut handle);
        (out, dirty)
    }

    /// Borrows the underlying [`Func`] read-only without marking it dirty.
    #[inline]
    pub fn as_func(&self) -> &Func {
        self.func
    }

    /// Whether any mutating accessor has been invoked on this handle (or any child handle).
    #[inline]
    pub fn is_dirty(&self) -> bool {
        *self.dirty
    }

    /// Explicitly marks the function dirty so the enclosing pass will re-verify it.
    ///
    /// This latch is strictly monotone (`false -> true`) and can never clear a dirty flag.
    #[inline]
    pub fn mark_dirty(&mut self) {
        *self.dirty = true;
    }

    /// Runs a sub-pass with a fresh child [`FuncMut`] that reports whether that sub-pass itself
    /// mutated the function, propagating any mutation into `self` even if `f` unwinds.
    ///
    /// Useful for fixpoint loops (such as `dce` or `partial_escape`) that need per-round progress
    /// tracking while preserving the outer function's cumulative dirty flag.
    pub fn track_subpass<T>(&mut self, f: impl FnOnce(&mut FuncMut<'_>) -> T) -> (T, bool) {
        let mut guard = PropagateDirty {
            parent: self.dirty,
            child: false,
        };
        let out = {
            let mut sub = FuncMut {
                func: self.func,
                dirty: &mut guard.child,
            };
            f(&mut sub)
        };
        let sub_dirty = guard.child;
        drop(guard);
        (out, sub_dirty)
    }

    /// Marks the function dirty and returns a raw `&mut Func`.
    #[inline]
    pub fn raw_mut(&mut self) -> &mut Func {
        *self.dirty = true;
        self.func
    }

    /// Marks the function dirty and returns mutable access to [`Func::item`].
    #[inline]
    pub fn item_mut(&mut self) -> &mut ItemId {
        *self.dirty = true;
        &mut self.func.item
    }

    /// Marks the function dirty and returns mutable access to [`Func::sig`].
    #[inline]
    pub fn sig_mut(&mut self) -> &mut Signature {
        *self.dirty = true;
        &mut self.func.sig
    }

    /// Marks the function dirty and returns mutable access to [`Func::blocks`].
    #[inline]
    pub fn blocks_mut(&mut self) -> &mut IndexVec<RBlockId, RBlock> {
        *self.dirty = true;
        &mut self.func.blocks
    }

    /// Returns a dirty-tracking [`RBlockMut`] for basic block `id`.
    ///
    /// Does **not** mark the function dirty until a mutating accessor on the returned
    /// [`RBlockMut`] is called.
    #[inline]
    pub fn block_mut(&mut self, id: RBlockId) -> RBlockMut<'_> {
        RBlockMut {
            block: &mut self.func.blocks[id],
            dirty: self.dirty,
        }
    }

    /// Checked version of [`Self::block_mut`], returning `None` if `id` is out of range without
    /// marking the function dirty.
    #[inline]
    pub fn get_block_mut(&mut self, id: RBlockId) -> Option<RBlockMut<'_>> {
        let block = self.func.blocks.get_mut(id)?;
        Some(RBlockMut {
            block,
            dirty: self.dirty,
        })
    }

    /// Marks the function dirty and returns mutable access to [`Func::values`].
    #[inline]
    pub fn values_mut(&mut self) -> &mut IndexVec<ValueId, ValueDef> {
        *self.dirty = true;
        &mut self.func.values
    }

    /// Marks the function dirty and returns mutable access to the definition of SSA value `id`.
    #[inline]
    pub fn value_mut(&mut self, id: ValueId) -> &mut ValueDef {
        let def = self.func.value_mut(id);
        *self.dirty = true;
        def
    }

    /// Marks the function dirty and returns mutable access to [`Func::cells`].
    #[inline]
    pub fn cells_mut(&mut self) -> &mut IndexVec<CellId, CellDef> {
        *self.dirty = true;
        &mut self.func.cells
    }

    /// Marks the function dirty and returns mutable access to the definition of storage cell `id`.
    #[inline]
    pub fn cell_mut(&mut self, id: CellId) -> &mut CellDef {
        let def = self.func.cell_mut(id);
        *self.dirty = true;
        def
    }

    /// Marks the function dirty and returns mutable access to the entry block's parameters.
    #[inline]
    pub fn params_mut(&mut self) -> &mut Vec<ValueId> {
        let params = self.func.params_mut();
        *self.dirty = true;
        params
    }

    /// Marks the function dirty and appends a new SSA value definition, returning its [`ValueId`].
    #[inline]
    pub fn push_value(&mut self, ty: TypeId, carrier: Carrier, origin: OriginId) -> ValueId {
        *self.dirty = true;
        self.func.push_value(ty, carrier, origin)
    }

    /// Returns a mutable handle to the operation at `loc`, marking the function dirty iff an
    /// operation exists at `loc`.
    #[inline]
    pub fn op_mut(&mut self, loc: OpLoc) -> Option<OpMut<'_>> {
        let op = self.func.op_mut(loc)?;
        *self.dirty = true;
        Some(op)
    }

    /// Marks the function dirty and returns mutable access to block `id`'s [`RBlock::plain_ops`].
    #[inline]
    pub fn plain_ops_mut(&mut self, id: RBlockId) -> &mut Vec<Op> {
        let ops = &mut self.func.blocks[id].plain_ops;
        *self.dirty = true;
        ops
    }

    /// Marks the function dirty and returns mutable access to block `id`'s [`RBlock::term`].
    #[inline]
    pub fn term_mut(&mut self, id: RBlockId) -> &mut RTerm {
        let term = &mut self.func.blocks[id].term;
        *self.dirty = true;
        term
    }
}

impl Deref for FuncMut<'_> {
    type Target = Func;

    #[inline]
    fn deref(&self) -> &Func {
        self.func
    }
}

impl AsRef<Func> for FuncMut<'_> {
    #[inline]
    fn as_ref(&self) -> &Func {
        self.func
    }
}

/// Dirty-tracking mutable handle to a single [`RBlock`] borrowed from a [`FuncMut`].
///
/// Implements [`Deref<Target = RBlock>`] for zero-cost read-only inspection without marking the
/// owning [`FuncMut`] dirty. Does **not** implement [`DerefMut`](std::ops::DerefMut); every
/// mutating accessor marks the owning function dirty **before** returning a mutable reference.
///
/// # Compile-time invariants
///
/// Direct construction from outside this module is rejected:
///
/// ```compile_fail,E0451
/// use mires_jir_ssa::repr::{RBlock, RBlockMut};
///
/// fn forge<'a>(block: &'a mut RBlock, dirty: &'a mut bool) -> RBlockMut<'a> {
///     RBlockMut { block, dirty }
/// }
/// ```
///
/// Bypassing dirty tracking through `DerefMut` is rejected:
///
/// ```compile_fail,E0596
/// use mires_jir_ssa::repr::{RBlock, RBlockMut};
///
/// fn bypass<'a>(block: &'a mut RBlockMut<'_>) -> &'a mut RBlock {
///     &mut *block
/// }
/// ```
#[derive(Debug)]
pub struct RBlockMut<'a> {
    block: &'a mut RBlock,
    dirty: &'a mut bool,
}

impl RBlockMut<'_> {
    /// Borrows the underlying [`RBlock`] read-only without marking the owning function dirty.
    #[inline]
    pub fn as_block(&self) -> &RBlock {
        self.block
    }

    /// Whether the owning [`FuncMut`] has been marked dirty.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        *self.dirty
    }

    /// Marks the owning function dirty and returns a raw `&mut RBlock`.
    #[inline]
    pub fn raw_mut(&mut self) -> &mut RBlock {
        *self.dirty = true;
        self.block
    }

    /// Marks the owning function dirty and returns mutable access to [`RBlock::params`].
    #[inline]
    pub fn params_mut(&mut self) -> &mut Vec<ValueId> {
        *self.dirty = true;
        &mut self.block.params
    }

    /// Marks the owning function dirty and returns mutable access to [`RBlock::plain_ops`].
    #[inline]
    pub fn plain_ops_mut(&mut self) -> &mut Vec<Op> {
        *self.dirty = true;
        &mut self.block.plain_ops
    }

    /// Marks the owning function dirty and returns mutable access to [`RBlock::term`].
    #[inline]
    pub fn term_mut(&mut self) -> &mut RTerm {
        *self.dirty = true;
        &mut self.block.term
    }

    /// Returns mutable access to the embedded [`RTerm::Invoke`] op, marking the owning function
    /// dirty iff this block terminates with [`RTerm::Invoke`].
    #[inline]
    pub fn invoke_op_mut(&mut self) -> Option<&mut InvokeOp> {
        let op = self.block.invoke_op_mut()?;
        *self.dirty = true;
        Some(op)
    }

    /// Returns a mutable handle to the op at logical index `idx`, marking the owning function
    /// dirty iff `idx` is in range.
    #[inline]
    pub fn op_mut(&mut self, idx: usize) -> Option<OpMut<'_>> {
        let op = self.block.op_mut(idx)?;
        *self.dirty = true;
        Some(op)
    }

    /// Returns a mutable handle to the op at typed slot `slot`, marking the owning function dirty
    /// iff an op exists at `slot`.
    #[inline]
    pub fn op_at_mut(&mut self, slot: OpSlot) -> Option<OpMut<'_>> {
        let op = self.block.op_at_mut(slot)?;
        *self.dirty = true;
        Some(op)
    }

    /// Marks the owning function dirty and returns a mutable iterator over every op in this block.
    #[inline]
    pub fn all_ops_mut(&mut self) -> BlockOpsMut<'_> {
        *self.dirty = true;
        self.block.all_ops_mut()
    }

    /// Marks the owning function dirty and mutably visits every [`ValueId`] read by this block.
    #[inline]
    pub fn visit_values_mut(&mut self, f: impl FnMut(&mut ValueId)) {
        *self.dirty = true;
        self.block.visit_values_mut(f);
    }
}

impl Deref for RBlockMut<'_> {
    type Target = RBlock;

    #[inline]
    fn deref(&self) -> &RBlock {
        self.block
    }
}

impl AsRef<RBlock> for RBlockMut<'_> {
    #[inline]
    fn as_ref(&self) -> &RBlock {
        self.block
    }
}

/// Compile-time capability witness that the wrapped [`Func`] passed IR verification under the
/// recorded [`CarrierPolicy`] and sits at phantom compiler lifecycle stage `S`.
///
/// All fields are private so outside code can never construct a `VerifiedFunc` without going
/// through one of the verifying constructors on [`Func`] (which require `S:` [`InitialStage`]) or
/// a valid stage transition method.
///
/// # Compile-time invariants
///
/// Direct construction from outside this module is rejected:
///
/// ```compile_fail,E0451
/// use std::marker::PhantomData;
/// use mires_jir_ssa::repr::{AnyStage, CarrierPolicy, Func, VerifiedFunc};
///
/// fn forge(func: Func) -> VerifiedFunc<AnyStage> {
///     VerifiedFunc {
///         func,
///         policy: CarrierPolicy::BASELINE,
///         _stage: PhantomData,
///     }
/// }
/// ```
///
/// Passing a [`PreAbi`] function where an [`AbiRewritten`] function is required is rejected:
///
/// ```compile_fail,E0308
/// use mires_jir_ssa::repr::{AbiRewritten, PreAbi, VerifiedFunc};
///
/// fn lower_phase_c(_func: &VerifiedFunc<AbiRewritten>) {}
///
/// fn bad(func: &VerifiedFunc<PreAbi>) {
///     lower_phase_c(func);
/// }
/// ```
///
/// Constructing `VerifiedFunc<AbiRewritten>` directly from a raw [`Func`] is rejected because
/// [`AbiRewritten`] does not implement [`InitialStage`]:
///
/// ```compile_fail,E0277
/// use mires_jir_ssa::repr::{AbiRewritten, Func, VerifiedFunc};
/// use mires_object::jir::types::TypeTable;
///
/// fn forge_abi_rewritten(func: Func, table: &TypeTable) -> VerifiedFunc<AbiRewritten> {
///     func.into_verified::<AbiRewritten>(table).unwrap()
/// }
/// ```
///
/// Stage traits are sealed so outside code cannot forge custom stages:
///
/// ```compile_fail,E0277
/// use mires_jir_ssa::repr::FuncStage;
///
/// struct CustomStage;
/// impl FuncStage for CustomStage {}
/// ```
#[derive(Debug)]
pub struct VerifiedFunc<S = AnyStage> {
    func: Func,
    policy: CarrierPolicy,
    _stage: PhantomData<fn(S) -> S>,
}

impl<S> Clone for VerifiedFunc<S> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            func: self.func.clone(),
            policy: self.policy,
            _stage: PhantomData,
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

    /// Returns the [`CarrierPolicy`] under which this function was last verified.
    #[inline]
    pub fn carrier_policy(&self) -> CarrierPolicy {
        self.policy
    }

    /// Unwraps the inner [`Func`] so a pass can mutate and re-verify it.
    #[inline]
    pub fn into_inner(self) -> Func {
        self.func
    }

    /// Erases the phantom stage marker into [`AnyStage`] while preserving the verification witness
    /// and [`CarrierPolicy`].
    #[inline]
    pub fn erase_stage(self) -> VerifiedFunc<AnyStage> {
        VerifiedFunc {
            func: self.func,
            policy: self.policy,
            _stage: PhantomData,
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
    /// [`Func::verify`] never inspects [`RCallee::Direct`] or [`DropGlue::Direct`] item IDs, so
    /// updating direct call/drop target item IDs (e.g. for region-scoped clones) preserves every
    /// verified invariant without re-running the verifier.
    pub fn retarget_direct_items(
        &mut self,
        mut map_call: impl FnMut(ItemId, StrId) -> Option<ItemId>,
        mut map_drop: impl FnMut(ItemId, StrId) -> Option<ItemId>,
    ) {
        for block in &mut self.func.blocks {
            for mut op in block.all_ops_mut() {
                match op.as_throwing_mut() {
                    Some(ThrowingOpMut::Call {
                        callee: RCallee::Direct { item, link_name },
                        ..
                    }) => {
                        if let Some(new_item) = map_call(*item, *link_name) {
                            *item = new_item;
                        }
                    }
                    Some(ThrowingOpMut::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    }) => {
                        if let Some(new_item) = map_drop(target.item, target.link_name) {
                            target.item = new_item;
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
            for mut op in block.all_ops_mut() {
                if let Some(ThrowingOpMut::Call { semantic, .. }) = op.as_throwing_mut() {
                    map(semantic);
                }
            }
        }
    }

    /// Runs an in-place pass over the verified [`Func`], re-verifying against `table` iff `mutate`
    /// reports [`PassResult::Changed`].
    ///
    /// Prefer [`Self::run_plan`], [`Self::apply_checked`], [`Self::try_pass_tracked`], or
    /// [`Self::try_commit_carriers`] for new code: those APIs enforce re-verification and
    /// carrier-policy monotonicity structurally in both debug and release builds.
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
                self.policy = policy;
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }

    /// Runs an in-place pass over the verified [`Func`], re-verifying against `interns` iff
    /// `mutate` reports [`PassResult::Changed`].
    ///
    /// Prefer [`Self::run_plan_with_interns`], [`Self::apply_checked_with_interns`],
    /// [`Self::try_pass_tracked_with_interns`], or [`Self::try_commit_carriers_with_interns`] for
    /// new code: those APIs enforce re-verification and carrier-policy monotonicity structurally
    /// in both debug and release builds.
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
                self.policy = policy;
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }
}

impl<S: FuncStage> VerifiedFunc<S> {
    /// Consumes this verified function, applies rewrite `plan` via `apply`, and unconditionally
    /// re-verifies against `table` under the function's existing [`CarrierPolicy`] and stage `S`
    /// (never widening carriers).
    ///
    /// On failure, returns the unverified [`Func`] alongside the [`VerifyError`] boxed (matching
    /// [`Func::try_into_verified_with_interns`]).
    pub fn apply_checked<P, T>(
        mut self,
        table: &TypeTable,
        plan: P,
        apply: impl FnOnce(&mut Func, P) -> T,
    ) -> Result<(Self, T), Box<(Func, VerifyError)>> {
        let out = apply(&mut self.func, plan);
        match self.func.verify_stage::<S>(table, self.policy) {
            Ok(()) => Ok((self, out)),
            Err(err) => Err(Box::new((self.func, err))),
        }
    }

    /// [`Self::apply_checked`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn apply_checked_with_interns<P, T>(
        mut self,
        interns: &Interns,
        plan: P,
        apply: impl FnOnce(&mut Func, P) -> T,
    ) -> Result<(Self, T), Box<(Func, VerifyError)>> {
        let out = apply(&mut self.func, plan);
        match self
            .func
            .verify_stage_with_interns::<S>(interns, self.policy)
        {
            Ok(()) => Ok((self, out)),
            Err(err) => Err(Box::new((self.func, err))),
        }
    }

    /// Runs a two-phase zero-trust pass: immutable `analyze(&Func) -> Decision<T, P>`, followed
    /// (only on [`Decision::Rewrite`]) by `apply(&mut Func, P) -> T` and unconditional
    /// re-verification against `table` under `self.carrier_policy()` and stage `S` (never widening
    /// carriers).
    ///
    /// On [`Decision::Skip`], `analyze` only ever held `&Func`, so returning `(self, out)` skips
    /// re-verification with zero chance of unobserved mutation.
    pub fn run_plan<P, T>(
        self,
        table: &TypeTable,
        analyze: impl FnOnce(&Func) -> Decision<T, P>,
        apply: impl FnOnce(&mut Func, P) -> T,
    ) -> Result<(Self, T), Box<(Func, VerifyError)>> {
        match analyze(&self.func) {
            Decision::Skip(out) => Ok((self, out)),
            Decision::Rewrite(plan) => self.apply_checked(table, plan, apply),
        }
    }

    /// [`Self::run_plan`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn run_plan_with_interns<P, T>(
        self,
        interns: &Interns,
        analyze: impl FnOnce(&Func) -> Decision<T, P>,
        apply: impl FnOnce(&mut Func, P) -> T,
    ) -> Result<(Self, T), Box<(Func, VerifyError)>> {
        match analyze(&self.func) {
            Decision::Skip(out) => Ok((self, out)),
            Decision::Rewrite(plan) => self.apply_checked_with_interns(interns, plan, apply),
        }
    }

    /// Runs an in-place streaming pass over a dirty-tracking [`FuncMut`] handle, returning
    /// `(verified_func, output, changed)`.
    ///
    /// Read-only inspection through [`FuncMut`]'s [`Deref`] leaves the dirty flag false and skips
    /// re-verification. Any mutable access marks the function dirty before returning `&mut`,
    /// triggering unconditional re-verification against `table` under `self.carrier_policy()` and
    /// stage `S` in **both** debug and release builds (never widening carriers).
    pub fn try_pass_tracked<T>(
        mut self,
        table: &TypeTable,
        f: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), VerifyError> {
        let (out, dirty) = FuncMut::track(&mut self.func, f);
        if dirty {
            self.func.verify_stage::<S>(table, self.policy)?;
        }
        Ok((self, out, dirty))
    }

    /// [`Self::try_pass_tracked`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn try_pass_tracked_with_interns<T>(
        mut self,
        interns: &Interns,
        f: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), VerifyError> {
        let (out, dirty) = FuncMut::track(&mut self.func, f);
        if dirty {
            self.func
                .verify_stage_with_interns::<S>(interns, self.policy)?;
        }
        Ok((self, out, dirty))
    }

    /// Runs a carrier-widening rewrite authorized by `commit`, verifying against `table` under
    /// `self.carrier_policy().union(commit.policy())` and stage `S` iff any mutation occurred.
    ///
    /// This is the sole in-place API on [`VerifiedFunc`] that widens [`Self::carrier_policy`]. If
    /// `f` never mutates the function (tracked via [`FuncMut`]), the existing verification witness
    /// and [`CarrierPolicy`] are preserved unchanged without re-verifying or widening. If `f`
    /// mutates the function, re-verification runs unconditionally under the widened policy in both
    /// debug and release builds before updating `self.carrier_policy()`.
    pub fn try_commit_carriers<T>(
        mut self,
        table: &TypeTable,
        commit: CarrierCommit,
        f: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), VerifyError> {
        let (out, dirty) = FuncMut::track(&mut self.func, f);
        if dirty {
            let next_policy = self.policy.union(commit.policy());
            self.func.verify_stage::<S>(table, next_policy)?;
            self.policy = next_policy;
        }
        Ok((self, out, dirty))
    }

    /// [`Self::try_commit_carriers`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn try_commit_carriers_with_interns<T>(
        mut self,
        interns: &Interns,
        commit: CarrierCommit,
        f: impl FnOnce(&mut FuncMut<'_>) -> T,
    ) -> Result<(Self, T, bool), VerifyError> {
        let (out, dirty) = FuncMut::track(&mut self.func, f);
        if dirty {
            let next_policy = self.policy.union(commit.policy());
            self.func
                .verify_stage_with_interns::<S>(interns, next_policy)?;
            self.policy = next_policy;
        }
        Ok((self, out, dirty))
    }
}

impl VerifiedFunc<PreAbi> {
    /// Advances an unmodified [`PreAbi`] function to [`AbiRewritten`] without re-running the
    /// verifier, preserving its verified [`CarrierPolicy`].
    ///
    /// Callers may only use this when physical ABI rewriting was a no-op for this function.
    /// Modified functions must instead transition through [`Self::try_rewrite_to_abi`] or
    /// [`Self::try_rewrite_to_abi_with_interns`].
    #[inline]
    pub fn into_abi_rewritten_unchanged(self) -> VerifiedFunc<AbiRewritten> {
        VerifiedFunc {
            func: self.func,
            policy: self.policy,
            _stage: PhantomData,
        }
    }

    /// Mutates a [`PreAbi`] function into physical ABI form, verifies it against `table` under
    /// `carriers` (with [`AbiRewritten`] spill rules enabled), and advances its capability token
    /// to [`AbiRewritten`].
    ///
    /// Raw [`Func`]s cannot enter [`AbiRewritten`] directly because [`AbiRewritten`] does not
    /// implement [`InitialStage`].
    pub fn try_rewrite_to_abi<T>(
        mut self,
        table: &TypeTable,
        carriers: CarrierPolicy,
        mutate: impl FnOnce(&mut Func) -> T,
    ) -> Result<(VerifiedFunc<AbiRewritten>, T), Box<VerifyError>> {
        let out = mutate(&mut self.func);
        self.func
            .verify_stage::<AbiRewritten>(table, carriers)
            .map_err(Box::new)?;
        Ok((
            VerifiedFunc {
                func: self.func,
                policy: carriers,
                _stage: PhantomData,
            },
            out,
        ))
    }

    /// Mutates a [`PreAbi`] function into physical ABI form, verifies it against `interns` under
    /// `self.carrier_policy()` (never widening carriers, with [`AbiRewritten`] spill rules
    /// enabled), and advances its capability token to [`AbiRewritten`].
    pub fn try_rewrite_to_abi_with_interns<T>(
        mut self,
        interns: &Interns,
        mutate: impl FnOnce(&mut Func) -> T,
    ) -> Result<(VerifiedFunc<AbiRewritten>, T), Box<VerifyError>> {
        let out = mutate(&mut self.func);
        let policy = self.policy;
        self.func
            .verify_stage_with_interns::<AbiRewritten>(interns, policy)
            .map_err(Box::new)?;
        Ok((
            VerifiedFunc {
                func: self.func,
                policy,
                _stage: PhantomData,
            },
            out,
        ))
    }
}

impl<S> Deref for VerifiedFunc<S> {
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

impl<S> Borrow<Func> for VerifiedFunc<S> {
    #[inline]
    fn borrow(&self) -> &Func {
        &self.func
    }
}

impl Func {
    /// Checks structural, SSA, carrier-policy, and stage-`S` invariants against `table`.
    ///
    /// Unlike [`Self::verify_carriers`], this enforces stage-specific legality (for example,
    /// [`PreAbi`] rejects [`super::OpKind::SpillRead`] and [`super::OpKind::SpillWrite`]).
    pub fn verify_stage<S: FuncStage>(
        &self,
        table: &TypeTable,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        self.verify_inner(table, None, carriers, S::ALLOWS_SPILLS)
    }

    /// [`Self::verify_stage`], additionally validating indirect call signatures against
    /// `interns.sigs`.
    pub fn verify_stage_with_interns<S: FuncStage>(
        &self,
        interns: &Interns,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        self.verify_inner(
            &interns.types,
            Some(&interns.sigs),
            carriers,
            S::ALLOWS_SPILLS,
        )
    }

    /// Verifies this function under [`CarrierPolicy::BASELINE`] and stage `S`, returning a
    /// [`VerifiedFunc`] capability token at initial stage `S`.
    pub fn into_verified<S: InitialStage>(
        self,
        table: &TypeTable,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_stage::<S>(table, CarrierPolicy::BASELINE)?;
        Ok(VerifiedFunc {
            func: self,
            policy: CarrierPolicy::BASELINE,
            _stage: PhantomData,
        })
    }

    /// Verifies this function against `interns` under [`CarrierPolicy::BASELINE`] and stage `S`,
    /// returning a [`VerifiedFunc`] capability token at initial stage `S`.
    pub fn into_verified_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_stage_with_interns::<S>(interns, CarrierPolicy::BASELINE)?;
        Ok(VerifiedFunc {
            func: self,
            policy: CarrierPolicy::BASELINE,
            _stage: PhantomData,
        })
    }

    /// Like [`Self::into_verified_with_interns`], returning `self` alongside the error on failure
    /// so callers such as SSA construction can inspect the unverified IR before retrying.
    pub fn try_into_verified_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, Box<(Self, VerifyError)>> {
        match self.verify_stage_with_interns::<S>(interns, CarrierPolicy::BASELINE) {
            Ok(()) => Ok(VerifiedFunc {
                func: self,
                policy: CarrierPolicy::BASELINE,
                _stage: PhantomData,
            }),
            Err(err) => Err(Box::new((self, err))),
        }
    }

    /// Verifies this function under `carriers` and stage `S`, returning a [`VerifiedFunc`]
    /// capability token at initial stage `S`.
    pub fn into_verified_carriers<S: InitialStage>(
        self,
        table: &TypeTable,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_stage::<S>(table, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            policy: carriers,
            _stage: PhantomData,
        })
    }

    /// Verifies this function against `interns` under `carriers` and stage `S`, returning a
    /// [`VerifiedFunc`] capability token at initial stage `S`.
    pub fn into_verified_carriers_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_stage_with_interns::<S>(interns, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            policy: carriers,
            _stage: PhantomData,
        })
    }
}
