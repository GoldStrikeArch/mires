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
//! two interpreters in the `mires-interp` dev crate are what check that a lowering from JIR-S preserved the
//! meaning: they evaluate a JIR-S `Body` and a JIR-R `Func` on one abstract heap and compare
//! results and traces.
//!
//! # Schema discipline
//!
//! Every enum here is **append-only** (postcard serializes a variant by index): add at the end,
//! never reorder, rename in place, remove, or change a payload; struct fields are positional. A
//! change that cannot be expressed that way bumps [`mires_object::jir::JIR_SCHEMA`]. JIR-R is derived from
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
mod effects;
mod loc;
mod native_map;
mod native_rc;
mod native_vec;
mod ops;
mod soa_vec;
#[cfg(test)]
mod tests;
mod verified;
mod verify;

pub use block::{BlockOps, BlockOpsMut, BlockTarget, OpMut, OpRef, RBlock, RTerm, SwitchCase};
pub use builder::{Dominators, FuncBuilder};
pub use effects::{OpEffects, Purity};
pub use loc::{DefSite, Defs, OpLoc, OpSlot, OpSlotKind};
pub use native_map::{
    NativeMapAction, NativeMapKey, NativeMapKind, NativeMapMeta, NativeMapOp, NativeMapStorage,
    Tier1ArrayField, Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind,
};
pub use native_rc::{NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape, NativeRcTier};
pub use native_vec::{
    NativeVecAction, NativeVecArrayMode, NativeVecMeta, NativeVecOp, NativeVecStorage,
};
pub use ops::{
    CallLikeThrowingOpKind, InvokeOp, Op, OpKind, Proj, RAssertMessage, RCallee, Root,
    ThrowingOpKind, ThrowingOpMut, ThrowingOpRef,
};
pub use soa_vec::{SoaVecAction, SoaVecMeta, SoaVecOp};
pub use verified::{
    AbiRewritten, AnyStage, CarrierCommit, Decision, FuncMut, FuncStage, InitialStage, PreAbi,
    RBlockMut, VerifiedFunc,
};

use std::num::NonZeroU32;

use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{ItemId, Signature, TypeId};
use mires_object::jir::types::{SigTable, TypeTable};
use mires_object::jir::verify::VerifyError;
/// An SSA value: an index into [`Func::values`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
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
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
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
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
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
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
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
#[derive(Clone, Debug, Eq, PartialEq)]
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

/// The definition-site facts of one SSA value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ValueDef {
    pub ty: TypeId,
    pub carrier: Carrier,
    /// The origin of the op or block parameter defining the value: the local's user name
    /// (`Origin::local_name`) is what the lowerer names a `let` after.
    pub origin: OriginId,
}

/// One storage cell: a MIR local that stays memory rather than becoming SSA values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellDef {
    pub ty: TypeId,
    /// Whether the cell is a `[v]` box in the baseline lowering: an address-taken direct value
    /// whose references need a slot to point at. An unboxed cell is a plain `let` the lowerer
    /// reads and writes by name.
    pub boxed: bool,
    /// Whether an unboxed indirect cell must overwrite its JS object in place on subsequent
    /// `CellStore`s to keep synthetic addresses stable. Set only when every `Move` out of this
    /// cell has been cloned via `OpKind::Copy` during SSA construction (or in targeted unit tests),
    /// so post-SSA transforms such as `drop_inline`, inlining, or loop unrolling can never turn a
    /// clean-rebinding cell into an in-place overwrite that aliases a moved-out value.
    pub preserve_identity: bool,
    /// The origin of the MIR local the cell stands for.
    pub origin: OriginId,
}

/// The JavaScript shape a value travels in.
///
/// `Baseline` is the canonical ABI shape of the value's Rust type; the remaining variants name
/// committed native carriers accepted by [`Func::verify_carriers`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Carrier {
    Baseline,
    /// A format-kernel argument or `fmt::Arguments` value carried as a host string.
    FmtKernel,
    /// A default-allocator `Box<T>` whose pointer shape stays canonical while compiler-owned
    /// drop glue releases it without observable allocator or address effects.
    NativeBox,
    /// An order-unobserved default-allocator `BTreeMap<K, V>` backed by a native JavaScript `Map`.
    NativeMap,
    /// A default-allocator `Rc<T>`/`Arc<T>`/`Weak<T>` lowered to explicit [`OpKind::NativeRc`]
    /// operations (handles remain `Carrier::Baseline`; this carrier policy bit gates op legality).
    NativeRc,
    /// A default-allocator flat `Vec<T, Global>` lowered to explicit [`OpKind::NativeVec`] /
    /// [`ThrowingOpKind::NativeVec`] operations (handles remain `Carrier::Baseline`; this carrier
    /// policy bit gates op legality).
    NativeVec,
    /// A Structure-of-Arrays (SoA) `Vec<T, Global>`, slice, or pointer lowered to explicit
    /// [`OpKind::SoaVec`] / [`ThrowingOpKind::SoaVec`] operations (handles remain
    /// `Carrier::Baseline`; this carrier policy bit gates op legality).
    SoaVec,
}

impl Carrier {
    /// Every carrier variant in discriminant order.
    const ALL: [Self; 7] = [
        Self::Baseline,
        Self::FmtKernel,
        Self::NativeBox,
        Self::NativeMap,
        Self::NativeRc,
        Self::NativeVec,
        Self::SoaVec,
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
            Self::FmtKernel => const { checked_bit(Self::FmtKernel) },
            Self::NativeBox => const { checked_bit(Self::NativeBox) },
            Self::NativeMap => const { checked_bit(Self::NativeMap) },
            Self::NativeRc => const { checked_bit(Self::NativeRc) },
            Self::NativeVec => const { checked_bit(Self::NativeVec) },
            Self::SoaVec => const { checked_bit(Self::SoaVec) },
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
    /// The baseline alone: the default ABI shape of every value's Rust type.
    pub const BASELINE: CarrierPolicy = CarrierPolicy(Carrier::Baseline.bit());

    /// Whether a value may carry `carrier`.
    #[must_use]
    pub const fn allows(self, carrier: Carrier) -> bool {
        self.0 & carrier.bit() != 0
    }

    /// Alias for [`Self::allows`]: whether `self` permits values to carry `carrier`.
    #[must_use]
    pub const fn contains(self, carrier: Carrier) -> bool {
        self.allows(carrier)
    }

    /// This policy widened by `carrier`.
    #[must_use]
    pub const fn with(self, carrier: Carrier) -> CarrierPolicy {
        CarrierPolicy(self.0 | carrier.bit())
    }

    /// The union of two policies: allows every carrier allowed by either `self` or `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        CarrierPolicy(self.0 | other.0)
    }

    /// Whether `self` allows every carrier allowed by `other` (`other ⊆ self`).
    #[must_use]
    pub const fn is_superset_of(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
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
        self.verify_inner(&interns.types, Some(&interns.sigs), carriers, true)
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
        self.verify_inner(table, None, carriers, true)
    }

    pub(super) fn verify_inner(
        &self,
        table: &TypeTable,
        sigs: Option<&SigTable>,
        carriers: CarrierPolicy,
        allows_spills: bool,
    ) -> Result<(), VerifyError> {
        verify::verify_func(self, table, sigs, carriers, allows_spills)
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

    /// Returns the operation at `loc` (plain op or [`RTerm::Invoke`] op), or `None` if `loc.block`
    /// is out of range or has no op at `loc.slot`.
    #[inline]
    pub fn op(&self, loc: OpLoc) -> Option<OpRef<'_>> {
        self.blocks.get(loc.block)?.op_at(loc.slot)
    }

    /// Returns a mutable handle to the operation at `loc`, or `None` if `loc.block` is out of
    /// range or has no op at `loc.slot`.
    #[inline]
    pub fn op_mut(&mut self, loc: OpLoc) -> Option<OpMut<'_>> {
        self.blocks.get_mut(loc.block)?.op_at_mut(loc.slot)
    }

    /// Returns the plain operation at `loc`, or `None` if `loc` refers to an invoke slot, is out
    /// of range for `plain_ops`, or `loc.block` is out of range.
    #[inline]
    pub fn plain_op(&self, loc: OpLoc) -> Option<&Op> {
        self.blocks.get(loc.block)?.plain_op(loc.slot)
    }

    /// Iterates over every operation in every block in block-id, execution order, paired with its
    /// typed [`OpLoc`].
    pub fn ops_with_loc(&self) -> impl DoubleEndedIterator<Item = (OpLoc, OpRef<'_>)> + '_ {
        self.blocks
            .iter_enumerated()
            .flat_map(|(block_id, block)| block.ops_with_loc(block_id))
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
