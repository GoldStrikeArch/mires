//! The contract between the SSA side of the lowerer (`ssa.rs`, `fuse.rs`, `structure.rs`) and
//! the JavaScript side (`js/*`): what a lowered item's plan says, and the few helpers both sides
//! spell the same way.
//!
//! The JavaScript side receives three things per item: the JIR-R [`Func`] (`ssa::build`), a
//! [`Plan`] (`fuse::plan`) that says which values are spelled inline, what everything else is
//! called and how block arguments become assignments, and a [`Structured`] region tree
//! (`structure::structure`) whose block payloads point back into the function's ops. This file is
//! frozen once the JavaScript side codes against it; anything added later is added, never
//! changed.
//!
//! # Emission conventions
//!
//! * **Names.** [`Plan::names`] names every entry parameter, every block parameter, and every op
//!   result that is used and not inline; those (parameters aside) are [`Plan::declared_order`], the
//!   `let` prelude. An inline value has no name (its expression is spelled at its use site), and
//!   neither has an op result nothing uses: the emitter runs such an op for its effects only (a
//!   call) or drops it (anything pure). Cells are named in [`Plan::cell_names`]; a boxed cell is
//!   `let x = []` and an unboxed one a plain `let x`. Every name is unique across values, cells and
//!   copy temporaries, never starts with `$s` (the structurizer's `$s{n}` temporaries), never
//!   spells `$loc` for anything but the caller location, and is a plain JavaScript identifier. Rust
//!   names come from `Origin::local_name`; a compiler temporary is `_N` after
//!   its MIR local, an intermediate with no local `$v{n}`, and a copy temporary `$c{n}`.
//! * **Inline values** ([`Plan::inline`]) are defined by an op that produces a value, used exactly
//!   once, in the same block, at an op (or the terminator, or an edge copy) that follows the
//!   definition with only commuting ops in between (according to [`super::fuse::Purity`]). The emitter
//!   spells the defining op's expression at the use site and emits nothing at the definition. An
//!   inline value's expression must be spelled once; duplicating it is not the emitter's call to
//!   make.
//! * **Edge copies** ([`Plan::copies`]) are the out-of-SSA form of block arguments: for the edge
//!   `(from, to)` the listed assignments run in order, `dst = src`, after every op of `from` and
//!   before control transfers. They are already sequentialized (a cycle is broken through a
//!   temporary named in [`Plan::copy_temps`]), so a straight run of assignments is correct. The
//!   structurizer payload says where they go: a [`BlockPayload::Block`] with
//!   `trailing_edge: Some(b)` runs `copies[&(id, b)]` after its ops, and a `Switch` or `Invoke`
//!   edge with copies gets a synthesized [`BlockPayload::EdgeSplit`] on that edge.
//! * **Entry parameters** are `Func.params` in order; the trailing one is the caller `Location`
//!   when `sig.abi.caller_location` (named [`CALLER_LOCATION_NAME`]). A spread tuple arrives as its
//!   `arity` parameters and the SSA form rebuilds the tuple as an `Aggregate` in the entry block. A
//!   parameter whose MIR local is a cell shares its name with the cell ([`Plan::param_cells`]): the
//!   `CellAlloc` + `CellStore` pair at the top of the entry block is the prelude rebinding, `x =
//!   [x]` for a boxed cell and nothing at all for an unboxed one.
//! * **Synthetic views.** A MIR read or write of a projected place that needs an element or pointer
//!   step is a `BorrowView` consumed by exactly one `Deref`/`StoreThrough` right after it; such a
//!   view is always inline. Its type is a real reference type to the place when the type table has
//!   one, the place's own type when that is not a pointer type, and a stand-in non-pointer type of
//!   the table otherwise: the emitter must spell `Deref`/`StoreThrough` of an inline view as a
//!   direct read/write of the walked place, taking the pointee type from the `Deref` result or the stored
//!   value, and never build a pointer record from the view's type. [`view_pointee`] answers for a
//!   value whose type really is a pointer type.
//! * **Discriminants.** A `Discriminant` value listed in [`Plan::tag_values`] reads a tagged enum's
//!   tag (`v.TAG`) and its only uses are switch scrutinees; every other `Discriminant` yields the
//!   numeric discriminant. [`RScrut::tag_enum`] carries the enum for such a switch, so case values
//!   are spelled as tag literals.
//! * **Switch cases** in the region tree are sign-biased: spell a case or
//!   test bound through [`decode`]/[`case_value`] with the scrutinee's type.
//! * **Store-back idiom.** `discriminant(*p) = k` on an object-form enum lowers to `v = Deref(p);
//!   SetDiscriminant{v}` and nothing else: under the baseline carrier the `Deref` of a pointer to
//!   an indirect pointee is the object itself, so the write lands on the pointee. A primitive
//!   enum's discriminant is the whole value and is written back (`StoreThrough` / `CellStore`); the
//!   same on a cell is `CellLoad; SetDiscriminant; CellStore` (an `x = x`).

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::origin::OriginId;
use crate::jir::repr::{CellId, RBlockId, ValueId};
use crate::jir::semantic::TypeId;
use crate::jir::types::{TypeKind, TypeTable};

/// Wire/IR sentinel origin carried by `mires_jir_ssa` ops encoded without an origin table.
///
/// Prefer [`origin_opt`] to convert raw [`OriginId`] values to `Option<OriginId>` at the lowering
/// boundary rather than comparing against this sentinel directly.
pub const NO_ORIGIN: OriginId = OriginId(u32::MAX);

const DEFERRED_ORIGIN_MASK: u32 = 0xC000_0000;
const DEFERRED_ORIGIN_PAYLOAD: u32 = 0x3FFF_FFFF;
const DEFERRED_STMT_TAG: u32 = 0x4000_0000;
const DEFERRED_TERM_TAG: u32 = 0x8000_0000;

/// Encodes a flat JIR-S statement index inside an [`OriginId`] when `OriginPolicy::None` skipped
/// eager S5 decoding, allowing cold Phase-C lookups (`zombie`, `slice::align_to`, untracked
/// `Location::caller`) to resolve exact origins lazily without allocating per-item `OriginTable`s.
#[must_use]
pub const fn deferred_stmt_origin(flat_index: usize) -> OriginId {
    if flat_index < DEFERRED_ORIGIN_PAYLOAD as usize {
        OriginId(DEFERRED_STMT_TAG | (flat_index as u32))
    } else {
        NO_ORIGIN
    }
}

/// Encodes a JIR-S block terminator index as a deferred [`OriginId`] under `OriginPolicy::None`.
#[must_use]
pub const fn deferred_term_origin(block: mires_object::jir::semantic::BlockId) -> OriginId {
    if block.0 < DEFERRED_ORIGIN_PAYLOAD {
        OriginId(DEFERRED_TERM_TAG | block.0)
    } else {
        NO_ORIGIN
    }
}

/// Resolves either a direct S5 [`OriginId`] or a deferred positional coordinate against `table`.
#[must_use]
pub fn resolve_origin(
    table: &mires_object::jir::origin::OriginTable,
    id: OriginId,
) -> Option<&mires_object::jir::origin::Origin> {
    if id.0 == NO_ORIGIN.0 {
        return None;
    }
    let payload = id.0 & DEFERRED_ORIGIN_PAYLOAD;
    match id.0 & DEFERRED_ORIGIN_MASK {
        0 => table.origin(id),
        DEFERRED_STMT_TAG => table.statement(payload as usize),
        DEFERRED_TERM_TAG => table.terminator(mires_object::jir::semantic::BlockId(payload)),
        _ => None,
    }
}

/// Converts a raw [`OriginId`] from JIR-R into `Option<OriginId>`, turning [`NO_ORIGIN`] into
/// `None`.
#[must_use]
pub const fn origin_opt(id: OriginId) -> Option<OriginId> {
    if id.0 == NO_ORIGIN.0 {
        None
    } else {
        Some(id)
    }
}

/// Collision-safe control names allocated together for functions containing `RTerm::Invoke`.
///
/// Guarantees that whenever a function has any protected invoke block, its per-block success flags,
/// shared `$exception` binding, and `$caught` catch parameter are all present together.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InvokePlan {
    /// Per-invoke-block boolean/numeric completion flag name (`$invokeN`).
    pub blocks: BTreeMap<RBlockId, String>,
    /// Shared local holding the caught exception across cleanup blocks (`$exception`).
    pub exception: String,
    /// Catch-clause parameter name (`$caught`).
    pub catch: String,
}

impl InvokePlan {
    /// Returns `(success_flag, exception_local, catch_param)` for invoke block `block`.
    #[must_use]
    pub fn for_block(&self, block: RBlockId) -> Option<(&str, &str, &str)> {
        let success = self.blocks.get(&block)?.as_str();
        Some((success, self.exception.as_str(), self.catch.as_str()))
    }

    /// Returns the completion flag name for invoke block `block`.
    #[must_use]
    pub fn block_flag(&self, block: RBlockId) -> Option<&str> {
        self.blocks.get(&block).map(String::as_str)
    }

    /// Iterates every prelude-declared local introduced for invoke lowering (all block flags plus
    /// the shared exception binding; excludes the catch-clause parameter).
    pub fn declared_locals(&self) -> impl Iterator<Item = &str> {
        self.blocks
            .values()
            .map(String::as_str)
            .chain(std::iter::once(self.exception.as_str()))
    }

    /// Iterates every control name introduced for invoke lowering (block flags, exception
    /// binding, and catch parameter).
    pub fn all_names(&self) -> impl Iterator<Item = &str> {
        self.declared_locals()
            .chain(std::iter::once(self.catch.as_str()))
    }
}

/// The JavaScript name of the trailing caller `Location` parameter.
pub const CALLER_LOCATION_NAME: &str = "$loc";

/// One side of an edge copy: a value's name, or a temporary the sequentialization introduced
/// (an index into [`Plan::copy_temps`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyOperand {
    Value(ValueId),
    Temp(u32),
}

/// One assignment of an edge's copy sequence: `dst = src`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EdgeCopy {
    pub dst: CopyOperand,
    pub src: CopyOperand,
}

/// Identifies one outgoing terminator edge of a JIR-R block in `for_each_target` order
/// (`Goto`: `0`; `Switch`: `0..cases.len()` for cases and `cases.len()` for default;
/// `Invoke`: `0` for normal and `1` for unwind).
///
/// Keying edge copies by `(from, edge)` rather than `(from, to)` preserves distinct block
/// argument lists when multiple arms of a `Switch` (or `Invoke`) target the same block.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct EdgeKey {
    pub from: RBlockId,
    pub edge: u32,
}

impl EdgeKey {
    pub const fn new(from: RBlockId, edge: u32) -> Self {
        Self { from, edge }
    }

    pub const fn goto(from: RBlockId) -> Self {
        Self { from, edge: 0 }
    }
}

/// The statement payload of one structurizer block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockPayload {
    /// A JIR-R block whose ops `0..op_count` run in order (inline definitions included: the
    /// emitter skips those), followed by its terminator statements and optional trailing `Goto`
    /// edge copies.
    Block {
        id: RBlockId,
        op_count: u32,
        trailing_edge: Option<EdgeKey>,
    },
    /// A synthesized critical-edge split block carrying only the copies for one outgoing edge.
    EdgeSplit(EdgeKey),
}

impl BlockPayload {
    /// The outgoing edge whose copies ([`Plan::copies`]) run at the end of this payload.
    pub fn edge(self) -> Option<EdgeKey> {
        match self {
            Self::Block { trailing_edge, .. } => trailing_edge,
            Self::EdgeSplit(edge) => Some(edge),
        }
    }
}

impl structurizer::Payload for BlockPayload {
    /// One unit per op, one for a copy run: how much duplicating this block would duplicate.
    fn cost(&self) -> i32 {
        match *self {
            Self::Block {
                op_count,
                trailing_edge,
                ..
            } => op_count as i32 + i32::from(trailing_edge.is_some()),
            Self::EdgeSplit { .. } => 1,
        }
    }
}

/// The value a branching block tests, along with the metadata controlling how branch tests read it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RScrut {
    Value {
        value: ValueId,
        ty: TypeId,
        tag_enum: Option<TypeId>,
    },
    /// Whether the protected operation of this block returned normally.
    Invoke(RBlockId),
}

/// What `fuse::plan` decided for one function.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Plan {
    /// Host globals whose lexical bindings the emitted body reads.
    pub globals: BTreeSet<String>,
    /// Values whose expression is spelled at their single use site and never declared.
    pub inline: BTreeSet<ValueId>,
    /// Collision-safe control names for protected operations and their exception, populated
    /// together iff the function contains at least one `RTerm::Invoke`.
    pub invoke: Option<InvokePlan>,
    /// The JavaScript name of every value.
    pub names: BTreeMap<ValueId, String>,
    /// Fat-slice values carried as local `buf`/`off`/`len` lanes. Uses that need the canonical
    /// Rust value read an object literal over those lanes, so materialization happens only at the
    /// actual escape rather than on every loop back edge.
    pub physical_slices: BTreeSet<ValueId>,
    /// Thin pointers derived from physical slices and carried as local `buf`/`off` lanes. This
    /// keeps the compiler-internal pointer record out of a hot loop after a slice-to-element cast.
    pub physical_slots: BTreeSet<ValueId>,
    /// The JavaScript name of every cell.
    pub cell_names: BTreeMap<CellId, String>,
    /// The temporaries the edge copies use, by index; all need a `let`.
    pub copy_temps: Vec<String>,
    /// The out-of-SSA assignments per outgoing terminator edge, already sequentialized.
    pub copies: BTreeMap<EdgeKey, Vec<EdgeCopy>>,
    /// The values that need a `let`: not inline, not entry parameters. Deterministic order.
    pub declared_order: Vec<ValueId>,
    /// The scrutinee of every `Switch` block, by block.
    pub scrutinees: BTreeMap<RBlockId, RScrut>,
    /// `Discriminant` values that read a tagged enum's tag rather than its number.
    pub tag_values: BTreeSet<ValueId>,
    /// `ErrBox` `Err(e)` `Aggregate` results that reuse an existing `ErrBox` source value directly
    /// (zero-allocation `?` propagation without re-boxing `new $er(e)`).
    pub reuse_err_sources: BTreeMap<ValueId, ValueId>,
    /// Cells that hold an entry parameter, with the parameter value: the cell and the parameter
    /// share a name and the entry `CellAlloc`+`CellStore` is the prelude rebinding.
    pub param_cells: BTreeMap<CellId, ValueId>,
    /// The `CellAlloc` ops, by block and index, that create their cell's container: the cell holds
    /// an aggregate that is written in place before anything stores it whole (`lower/assembly.rs`),
    /// so the alloc is spelled `x = []` or `x = {}` rather than nothing.
    pub fresh_allocs: BTreeSet<(RBlockId, u32)>,
    /// JavaScript name to Rust name, for every name whose spelling had to change (the source
    /// map's `names` table).
    pub source_names: Vec<(String, String)>,
}

/// The structurizer's output for one function.
#[derive(Debug)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "stats field is report-only until the lane report reads it"
    )
)]
pub struct Structured {
    pub region: structurizer::Region<BlockPayload, RScrut>,
    pub stats: structurizer::StructureStats,
}

/// The bias that maps the values of `ty` onto the unsigned order: the sign bit, or nothing at
/// all for a type that is already unsigned.
fn bias(table: &TypeTable, ty: TypeId) -> u128 {
    match table.int_info(ty) {
        Some((true, bits)) if bits > 0 && bits <= 128 => 1u128 << (bits - 1),
        _ => 0,
    }
}

/// A MIR case value as the structurizer should order it: the sign bit flipped for a signed type,
/// so two's complement order becomes unsigned order.
pub fn encode(table: &TypeTable, ty: TypeId, raw: u128) -> u128 {
    raw ^ bias(table, ty)
}

/// The MIR bit pattern an encoded case value stands for.
pub fn decode(table: &TypeTable, ty: TypeId, encoded: u128) -> u128 {
    encoded ^ bias(table, ty)
}

/// Re-signs raw bits through `(signed, bits)`.
pub fn resign(signed: bool, bits: u32, raw: u128) -> i128 {
    if bits == 0 || bits >= 128 {
        return raw as i128;
    }
    let mask = (1u128 << bits) - 1;
    let raw = raw & mask;
    if signed && raw & (1u128 << (bits - 1)) != 0 {
        (raw | !mask) as i128
    } else {
        raw as i128
    }
}

/// The Rust value an encoded case value stands for, sign included.
pub fn case_value(table: &TypeTable, ty: TypeId, encoded: u128) -> i128 {
    let raw = decode(table, ty, encoded);
    match table.int_info(ty) {
        Some((signed, bits)) => resign(signed, bits, raw),
        None => raw as i128,
    }
}

/// The pointee of a `BorrowView`/`RawView` value of type `view_ty`.
///
/// A real reference or raw pointer type answers its pointee (after peeling transparent
/// wrappers); anything else is a synthetic view, answered with its own type. `ssa.rs` only ever
/// gives a synthetic view a non-pointer type, so the two cases never collide; a synthetic view is
/// consumed by the op after it, which is where its pointee is read from.
pub fn view_pointee(table: &TypeTable, view_ty: TypeId) -> TypeId {
    let peeled = table.peeled(view_ty);
    match table.get(peeled).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => view_ty,
    }
}

/// Whether `ty` may type a synthetic view: its peeled kind is not a pointer, so
/// [`view_pointee`] and the verifier's `Deref` check both read it as the pointee itself.
pub fn placeholder_view_ok(table: &TypeTable, ty: TypeId) -> bool {
    view_pointee(table, ty) == ty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resign_reads_the_sign_bit() {
        assert_eq!(resign(true, 8, 0xff), -1);
        assert_eq!(resign(false, 8, 0xff), 255);
        assert_eq!(resign(true, 32, 5), 5);
        assert_eq!(resign(true, 128, u128::MAX), -1);
    }
}
