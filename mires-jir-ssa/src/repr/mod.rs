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
//! rejects any later use of `v`. `Copy(v)` is a value duplicate: for a JS object it is a structural
//! clone, for a primitive it is nothing. Block arguments alias like `Move`: passing `v` to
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
//! - An intrinsic is always [`OpKind::Intrinsic`]; [`OpKind::Call`] carries [`RCallee`], which
//!   has no intrinsic variant and embeds the callee [`ValueId`] inside [`RCallee::Indirect`].

mod block;
mod builder;
mod ops;
#[cfg(test)]
mod tests;
mod verify;

pub use block::{BlockOps, BlockOpsMut, BlockTarget, OpMut, RBlock, RTerm, SwitchCase};
pub use builder::{Dominators, FuncBuilder};
pub use ops::{
    InvokeOp, Op, OpKind, Proj, RAssertMessage, RCallee, Root, ThrowingOpKind, ThrowingOpMut,
    ThrowingOpRef,
};

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

use rcgjs_object::index_vec::{Idx, IndexVec};
use rcgjs_object::jir::interns::{Interns, StrId};
use rcgjs_object::jir::origin::OriginId;
use rcgjs_object::jir::semantic::{CallSemantic, DropGlue, ItemId, Signature, TypeId};
use rcgjs_object::jir::types::{SigTable, TypeTable};
use rcgjs_object::jir::verify::VerifyError;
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
    /// Indexed by [`ValueId`].
    pub values: IndexVec<ValueId, ValueDef>,
    /// Indexed by [`CellId`].
    pub cells: IndexVec<CellId, CellDef>,
    /// Indexed by [`RBlockId`]. Block 0 is the entry block whose [`RBlock::params`] are the
    /// function's parameters in JavaScript ABI order (accessible via [`Func::params`]).
    pub blocks: IndexVec<RBlockId, RBlock>,
}

impl AsRef<Func> for Func {
    #[inline]
    fn as_ref(&self) -> &Func {
        self
    }
}

mod private {
    pub trait Sealed {}
    impl Sealed for super::AnyStage {}
    impl Sealed for super::PreAbi {}
    impl Sealed for super::AbiRewritten {}
}

/// Sealed marker trait for valid [`VerifiedFunc`] compiler lifecycle stages.
pub trait FuncStage: private::Sealed {}

impl FuncStage for AnyStage {}
impl FuncStage for PreAbi {}
impl FuncStage for AbiRewritten {}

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

/// Compile-time capability witness that the wrapped [`Func`] passed IR verification under the
/// recorded [`CarrierPolicy`] and sits at phantom compiler lifecycle stage `S`.
///
/// All fields are private so outside code can never construct a `VerifiedFunc` without going
/// through one of the verifying constructors on [`Func`] (which require `S:` [`InitialStage`]) or
/// a valid stage transition method.
///
/// # Compile-time invariants
///
/// Direct construction from outside [`crate::repr`] is rejected:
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
/// use rcgjs_object::jir::types::TypeTable;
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
    _stage: std::marker::PhantomData<fn(S) -> S>,
}

impl<S> Clone for VerifiedFunc<S> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            func: self.func.clone(),
            policy: self.policy,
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
                self.policy = policy;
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
                self.policy = policy;
                Ok((self, out))
            }
            PassResult::Abort(err) => Err(err),
        }
    }
}

impl VerifiedFunc<PreAbi> {
    /// Advances an unmodified [`PreAbi`] function to [`AbiRewritten`] without re-running the
    /// verifier, preserving its verified [`CarrierPolicy`].
    ///
    /// Callers may only use this when physical ABI rewriting was a no-op for this function.
    /// Modified functions must instead transition through [`Self::try_rewrite_to_abi`].
    #[inline]
    pub fn into_abi_rewritten_unchanged(self) -> VerifiedFunc<AbiRewritten> {
        VerifiedFunc {
            func: self.func,
            policy: self.policy,
            _stage: std::marker::PhantomData,
        }
    }

    /// Mutates a [`PreAbi`] function into physical ABI form, verifies it against `table` under
    /// `carriers`, and advances its capability token to [`AbiRewritten`].
    ///
    /// This is the sole verifying transition into `VerifiedFunc<AbiRewritten>`; raw [`Func`]s
    /// cannot enter [`AbiRewritten`] directly because [`AbiRewritten`] does not implement
    /// [`InitialStage`].
    pub fn try_rewrite_to_abi<T>(
        mut self,
        table: &TypeTable,
        carriers: CarrierPolicy,
        mutate: impl FnOnce(&mut Func) -> T,
    ) -> Result<(VerifiedFunc<AbiRewritten>, T), Box<VerifyError>> {
        let out = mutate(&mut self.func);
        self.func
            .verify_carriers(table, carriers)
            .map_err(Box::new)?;
        Ok((
            VerifiedFunc {
                func: self.func,
                policy: carriers,
                _stage: std::marker::PhantomData,
            },
            out,
        ))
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

impl Func {
    /// Whether this function contains protected calls or drops.
    pub fn has_invoke(&self) -> bool {
        self.blocks
            .iter()
            .any(|block| matches!(block.term, RTerm::Invoke { .. }))
    }

    /// Checks the function's SSA and structural invariants against `table`.
    ///
    /// Checked: block 0 exists and its parameters match the ABI parameter count;
    /// every value is defined exactly once, by a block parameter or an op whose kind produces a
    /// value; every use is dominated by its definition (RPO dominators; a use in the same block
    /// must come after the definition); every `Goto`/`Switch`/`Invoke` edge passes as many
    /// arguments as the target has parameters, with equal types and carriers; `Switch` cases are
    /// unique and the scrutinee has `scrut_ty`; a moved value is not used again on any path
    /// (forward may-be-moved dataflow); a cell is loaded, stored, borrowed, or dropped only where
    /// a `CellAlloc` reaches it on every path; `Copy`/`Move` keep both type and carrier;
    /// `CellLoad`/`CellStore` agree with `CellDef::ty`; `Field`/`SetField` name a valid field and
    /// agree with its type (except on opaque types); `Deref`/`StoreThrough` name a pointer (or
    /// synthetic view) and agree with its pointee; `Cast` operand and result carry `from` and
    /// `to`; `Return` matches the signature; a borrow of a value with an empty path names an
    /// indirect type; every carrier is one the policy allows; every referenced type resolves.
    ///
    /// Additional invariants (no intrinsics in [`OpKind::Call`], indirect callee operands present
    /// iff [`RCallee::Indirect`], only throwing ops in [`RTerm::Invoke`], block IDs matching their
    /// [`IndexVec`] indices, and entry parameters being the sole source of function parameters)
    /// are enforced at compile time by the IR types themselves.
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
    /// capability token at initial stage `S`.
    pub fn into_verified<S: InitialStage>(
        self,
        table: &TypeTable,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify(table)?;
        Ok(VerifiedFunc {
            func: self,
            policy: CarrierPolicy::BASELINE,
            _stage: std::marker::PhantomData,
        })
    }

    /// Verifies this function against `interns` under [`CarrierPolicy::BASELINE`] and returns a
    /// [`VerifiedFunc`] capability token at initial stage `S`.
    pub fn into_verified_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_with_interns(interns)?;
        Ok(VerifiedFunc {
            func: self,
            policy: CarrierPolicy::BASELINE,
            _stage: std::marker::PhantomData,
        })
    }

    /// Like [`Self::into_verified_with_interns`], returning `self` alongside the error on failure
    /// so callers such as SSA construction can inspect the unverified IR before retrying.
    pub fn try_into_verified_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
    ) -> Result<VerifiedFunc<S>, Box<(Self, VerifyError)>> {
        match self.verify_with_interns(interns) {
            Ok(()) => Ok(VerifiedFunc {
                func: self,
                policy: CarrierPolicy::BASELINE,
                _stage: std::marker::PhantomData,
            }),
            Err(err) => Err(Box::new((self, err))),
        }
    }

    /// Verifies this function under `carriers` and returns a [`VerifiedFunc`] capability token at
    /// initial stage `S`.
    pub fn into_verified_carriers<S: InitialStage>(
        self,
        table: &TypeTable,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_carriers(table, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            policy: carriers,
            _stage: std::marker::PhantomData,
        })
    }

    /// Verifies this function against `interns` under `carriers` and returns a [`VerifiedFunc`]
    /// capability token at initial stage `S`.
    pub fn into_verified_carriers_with_interns<S: InitialStage>(
        self,
        interns: &Interns,
        carriers: CarrierPolicy,
    ) -> Result<VerifiedFunc<S>, VerifyError> {
        self.verify_carriers_with_interns(interns, carriers)?;
        Ok(VerifiedFunc {
            func: self,
            policy: carriers,
            _stage: std::marker::PhantomData,
        })
    }

    fn verify_inner(
        &self,
        table: &TypeTable,
        sigs: Option<&SigTable>,
        carriers: CarrierPolicy,
    ) -> Result<(), VerifyError> {
        verify::verify_func(self, table, sigs, carriers)
    }

    /// The function's entry parameters in JavaScript ABI order (`blocks[ENTRY].params`).
    ///
    /// Returns an empty slice if the function has no entry block.
    #[inline]
    pub fn params(&self) -> &[ValueId] {
        self.blocks
            .get(FuncBuilder::ENTRY)
            .map_or(&[], |entry| entry.params.as_slice())
    }

    /// Mutable access to the function's entry parameters (`blocks[ENTRY].params`).
    ///
    /// # Panics
    /// Panics if the function has no entry block (`blocks` is empty).
    #[inline]
    pub fn params_mut(&mut self) -> &mut Vec<ValueId> {
        &mut self.blocks[FuncBuilder::ENTRY].params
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
