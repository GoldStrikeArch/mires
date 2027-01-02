//! Physical ABI shapes ([`FlatParam`], [`FlatResult`], [`FlatSig`]) and shape discovery/validation.

use std::collections::BTreeSet;

use crate::analysis::heap::is_unsafe_cell_descriptor;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, OpKind, RCallee, ValueId};
use crate::jir::semantic::{ConstTree, TypeId};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth, NominalAbi, PinnedBoundary,
    PointerForm, SpecializedEnumRepr, TypeDescriptor, TypeKind, TypeTable, VariantIdx,
    WireEnumRepr,
};
use crate::opt::candidates;

#[inline]
fn is_i64_with_desc(table: &TypeTable, desc: &TypeDescriptor) -> bool {
    let peeled_kind = if desc.js.peeled == desc.id {
        &desc.kind
    } else {
        let Some(peeled) = table.get(desc.js.peeled) else {
            return false;
        };
        &peeled.kind
    };
    matches!(
        peeled_kind,
        TypeKind::Integer {
            width: IntWidth::W64,
            ..
        }
    )
}

#[inline]
fn is_opaque_native_type(
    opaque_types: Option<&BTreeSet<TypeId>>,
    table: &TypeTable,
    ty: TypeId,
) -> bool {
    opaque_types.is_some_and(|set| set.contains(&ty) || set.contains(&table.peeled(ty)))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum ByteStrParam {
    /// Whole `&str`-backed `&[u8]` passed as 1 JS parameter `p` (a Latin-1 byte string with
    /// `off === 0` and `len === p.length`).
    Full,
    /// Subslice of a `&str`-backed `&[u8]` passed as 3 flat JS parameters `(p$buf, p$off, p$len)`
    /// where `p$buf` is a Latin-1 byte string.
    Sub,
}

impl ByteStrParam {
    /// Lattice join: `Full ⊔ Full = Full`, any `Sub` yields `Sub`.
    pub(crate) fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Full, Self::Full) => Self::Full,
            _ => Self::Sub,
        }
    }
}

/// How an aggregate flat parameter is passed across the Rust boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParamAccess {
    /// Passed by value (`T`).
    ByValue,
    /// Passed by shared reference (`&T`): read-only, no copy-back.
    SharedRef,
    /// Passed by mutable reference (`&mut T`): copies fields whose bits are set in `written_mask`
    /// back at every `Return`. `0` means read-only (no copy-back and no spill registers).
    MutRef { written_mask: u16 },
}

impl ParamAccess {
    /// Bitmask with a 1 bit for every passed field index `< 16`.
    pub const fn all_written_mask(passed: &[u32]) -> u16 {
        let mut mask = 0u16;
        let mut i = 0;
        while i < passed.len() {
            let field = passed[i];
            if field < 16 {
                mask |= 1u16 << field;
            }
            i += 1;
        }
        mask
    }

    /// Whether field `field` requires copy-back across this parameter's reference boundary.
    pub const fn field_written(self, field: u32) -> bool {
        match self {
            Self::MutRef { written_mask } => field < 16 && (written_mask & (1u16 << field)) != 0,
            Self::ByValue | Self::SharedRef => false,
        }
    }
}

/// Mutability and write-back mode for a 1-lane flattened scalar reference parameter
/// (`&Scalar` / `&mut Scalar`), making the impossible `(mutable: false, written: true)` state
/// unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarRefAccess {
    /// Immutable `&Scalar` (passed by value, never copied back).
    Shared,
    /// Mutable `&mut Scalar` proven read-only by the callee (passed by value, no copy-back).
    MutReadOnly,
    /// Mutable `&mut Scalar` written by the callee (passed by value and copied back at `Return`).
    MutWritten,
}

impl ScalarRefAccess {
    /// Builds a canonical [`ScalarRefAccess`] from legacy `(mutable, written)` booleans.
    #[inline]
    pub const fn from_flags(mutable: bool, written: bool) -> Self {
        match (mutable, written) {
            (false, _) => Self::Shared,
            (true, false) => Self::MutReadOnly,
            (true, true) => Self::MutWritten,
        }
    }

    /// Whether the underlying Rust parameter is `&mut Scalar`.
    #[inline]
    pub const fn is_mutable(self) -> bool {
        matches!(self, Self::MutReadOnly | Self::MutWritten)
    }
}

/// Recursive read-only capture tree for a JIR-flattened closure parameter (`Closure`,
/// `&Closure`, or `&mut Closure` proven read-only), flattening nested closures and immutable
/// `&Scalar` captures (depth `<= 3`) straight into flat JIR parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClosureNode {
    /// Zero-sized upvar omitted from the flattened parameter list and rebuilt as `Const(Unit)`.
    Zst { ty: TypeId },
    /// Direct non-cloning leaf value passed as one JIR parameter of type `ty`.
    Value { ty: TypeId },
    /// Immutable `&Scalar` (`Freeze`, `PointerForm::Slot`) capture: caller dereferences the
    /// reference to pass `pointee_ty` by value; callee re-wraps in a local cell borrow that
    /// `promote_cell_borrows` + `unbox_cells` immediately eliminates.
    ScalarRef { ref_ty: TypeId, pointee_ty: TypeId },
    /// Closure aggregate (`TypeKind::Closure`) passed either by value (`by_ref == None`) or by
    /// reference (`by_ref == Some((ref_ty, mutable))`).
    Closure {
        ty: TypeId,
        by_ref: Option<(TypeId, bool)>,
        upvars: Vec<ClosureNode>,
    },
}

impl ClosureNode {
    /// Returns the outermost Rust parameter/field type represented by this node.
    pub fn outer_ty(&self) -> TypeId {
        match self {
            Self::Zst { ty } | Self::Value { ty } => *ty,
            Self::ScalarRef { ref_ty, .. } => *ref_ty,
            Self::Closure { ty, by_ref, .. } => by_ref.map_or(*ty, |(ref_ty, _)| ref_ty),
        }
    }
}

/// Physical descriptor for a non-reassigned `Option<&T>` (`NullNiche`) parameter rewritten to
/// pass `Option<T>` (`opt_owned_ty`, `NullNiche`) directly as a bare nullable JS handle (`null` or
/// `T`), eliminating `{ $b, $o }` slot allocation at the caller without taking ownership or
/// running drops in the callee.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptDirectRefShape {
    pub opt_owned_ty: TypeId,
    pub pointee_ty: TypeId,
    pub ref_ty: TypeId,
    pub discr_ty: TypeId,
    pub discr_width: IntWidth,
    pub none_variant: u32,
    pub some_variant: u32,
    pub none_discr: u128,
    pub some_field: u32,
    pub owned_none_variant: u32,
    pub owned_some_variant: u32,
    pub owned_some_field: u32,
}

/// Exclusive physical representation of a flattened parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlatParamKind {
    /// A fixed-shape aggregate (`struct`, tuple, array) expanded at JIR level into its non-ZST
    /// scalar fields.
    Aggregate {
        /// The field types, in **declaration** order — the shape the callee rebuilds.
        field_tys: Vec<TypeId>,
        /// The fields that become JavaScript parameters, by index into `field_tys`.
        passed: Vec<u32>,
        access: ParamAccess,
    },
    /// A read-only closure parameter expanded at JIR level through nested `Closure`s and
    /// immutable `&Scalar` captures (depth `<= 3`). Never written or copied back.
    /// `i64_pair_lanes` marks which expanded JIR sub-lanes (`bit k` for `lanes[k]`) carry
    /// 64-bit integers split into `(lo, hi)` `Int32` lanes in Phase C.
    ClosureFlat {
        node: ClosureNode,
        lanes: Vec<TypeId>,
        i64_pair_lanes: u64,
    },
    /// A 1-lane scalar reference (`&Scalar` / `&mut Scalar`) passed by value (and copied back iff
    /// [`ScalarRefAccess::MutWritten`]).
    ScalarRef { access: ScalarRefAccess },
    /// A 1-lane non-reassigned direct-value reference (`&T` / `&mut T` with `PointerForm::Slot`)
    /// where `T` is a committed `rc_direct` `Rc<U>` / `Arc<U>` or a `PointerForm::Thin` indirect
    /// reference (`&U` / `&mut U`), passed directly as `T` with zero copy-back.
    DirectRef { mutable: bool },
    /// A 1-lane `Option<&T>` (`NullNiche`) where `&T` is an immutable [`Self::DirectRef`]
    /// pointee, passed directly as `Option<T>` (`NullNiche`: `null` or bare `T`) with zero
    /// slot wrapper allocation and zero copy-back.
    OptDirectRef(OptDirectRefShape),
    /// A `&mut Enum` (`EnumRepr::Tag | IntTag`, 2..=4 variants) passed as `(tag, payload_lanes...)`
    /// and copied back at `Return` iff `written`.
    MutEnum {
        field_tys: Vec<TypeId>,
        passed: Vec<u32>,
        written: bool,
    },
    /// A slice pointer carried as physical `(buf, off, len)` lanes, or `(buf, len)` when
    /// `zero_offset` is proven whole-program (`off === 0`). Remains one semantic JIR parameter
    /// until Phase C.
    Slice {
        field_tys: Vec<TypeId>,
        zero_offset: bool,
    },
    /// Keep the slice as one semantic parameter until JS lowering.
    ByteStr {
        mode: ByteStrParam,
        usize_ty: TypeId,
    },
    /// A 64-bit integer (`i64`/`u64`) traveling as two signed-`Int32` `(lo, hi)` lanes. Remains
    /// one semantic JIR parameter until Phase C.
    I64Pair,
    /// A two-variant enum carried as `tag, payload...`. Remains one semantic JIR parameter until
    /// Phase C.
    Tagged(TaggedShape),
    /// A nested fixed product carried as recursively flattened scalar/pointer lanes. Remains one
    /// semantic JIR parameter until Phase C.
    Recursive(RecursiveShape),
}

/// One parameter the plan flattens.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlatParam {
    /// The aggregate/scalar/enum type the parameter carries, or that a reference parameter points
    /// at (or the slice reference type itself for `Slice`/`ByteStr`).
    pub ty: TypeId,
    /// Exclusive physical representation for this parameter.
    pub kind: FlatParamKind,
}

impl FlatParam {
    /// Builds a flat `i64`/`u64` `(lo, hi)` pair parameter.
    pub fn i64_pair(ty: TypeId) -> Self {
        Self {
            ty,
            kind: FlatParamKind::I64Pair,
        }
    }

    /// Builds a physical read-only byte-string `&[u8]` parameter.
    pub(crate) fn byte_str_param(ty: TypeId, usize_ty: TypeId, mode: ByteStrParam) -> Self {
        Self {
            ty,
            kind: FlatParamKind::ByteStr { mode, usize_ty },
        }
    }

    pub(crate) fn aggregate(
        ty: TypeId,
        field_tys: Vec<TypeId>,
        passed: Vec<u32>,
        access: ParamAccess,
    ) -> Self {
        Self {
            ty,
            kind: FlatParamKind::Aggregate {
                field_tys,
                passed,
                access,
            },
        }
    }

    pub(crate) fn closure_flat(
        ty: TypeId,
        node: ClosureNode,
        lanes: Vec<TypeId>,
        i64_pair_lanes: u64,
    ) -> Self {
        Self {
            ty,
            kind: FlatParamKind::ClosureFlat {
                node,
                lanes,
                i64_pair_lanes,
            },
        }
    }

    pub(crate) fn scalar_ref(ty: TypeId, mutable: bool, written: bool) -> Self {
        Self {
            ty,
            kind: FlatParamKind::ScalarRef {
                access: ScalarRefAccess::from_flags(mutable, written),
            },
        }
    }

    pub(crate) fn direct_ref(ty: TypeId, mutable: bool) -> Self {
        Self {
            ty,
            kind: FlatParamKind::DirectRef { mutable },
        }
    }

    pub(crate) fn opt_direct_ref(ty: TypeId, shape: OptDirectRefShape) -> Self {
        Self {
            ty,
            kind: FlatParamKind::OptDirectRef(shape),
        }
    }

    pub(crate) fn mut_enum(
        ty: TypeId,
        field_tys: Vec<TypeId>,
        passed: Vec<u32>,
        written: bool,
    ) -> Self {
        Self {
            ty,
            kind: FlatParamKind::MutEnum {
                field_tys,
                passed,
                written,
            },
        }
    }

    pub(crate) fn slice(ty: TypeId, field_tys: Vec<TypeId>) -> Self {
        Self {
            ty,
            kind: FlatParamKind::Slice {
                field_tys,
                zero_offset: false,
            },
        }
    }

    pub(crate) fn tagged_param(ty: TypeId, shape: TaggedShape) -> Self {
        Self {
            ty,
            kind: FlatParamKind::Tagged(shape),
        }
    }

    pub(crate) fn recursive_param(ty: TypeId, shape: RecursiveShape) -> Self {
        Self {
            ty,
            kind: FlatParamKind::Recursive(shape),
        }
    }

    /// Whether the Rust parameter is passed by reference (`&T` / `&mut T`).
    pub fn by_ref(&self) -> bool {
        matches!(
            self.kind,
            FlatParamKind::Aggregate {
                access: ParamAccess::SharedRef | ParamAccess::MutRef { .. },
                ..
            } | FlatParamKind::ClosureFlat {
                node: ClosureNode::Closure {
                    by_ref: Some(_),
                    ..
                },
                ..
            } | FlatParamKind::ScalarRef { .. }
                | FlatParamKind::DirectRef { .. }
                | FlatParamKind::MutEnum { .. }
        )
    }

    /// Whether this parameter is a mutable reference (`&mut T`).
    pub fn mutable(&self) -> bool {
        matches!(
            self.kind,
            FlatParamKind::Aggregate {
                access: ParamAccess::MutRef { .. },
                ..
            } | FlatParamKind::ScalarRef {
                access: ScalarRefAccess::MutReadOnly | ScalarRefAccess::MutWritten,
            } | FlatParamKind::DirectRef { mutable: true }
                | FlatParamKind::MutEnum { .. }
        )
    }

    /// Whether the callee writes through this mutable reference and therefore copies fields back
    /// at every `Return`.
    #[cfg(test)]
    pub fn written(&self) -> bool {
        matches!(
            self.kind,
            FlatParamKind::Aggregate {
                access: ParamAccess::MutRef { written_mask },
                ..
            } if written_mask != 0
        ) || matches!(
            self.kind,
            FlatParamKind::ScalarRef {
                access: ScalarRefAccess::MutWritten,
            } | FlatParamKind::MutEnum { written: true, .. }
        )
    }

    /// Updates whether a mutable reference parameter is written by the callee.
    pub(crate) fn set_written(&mut self, value: bool) {
        match &mut self.kind {
            FlatParamKind::Aggregate {
                passed,
                access: ParamAccess::MutRef { written_mask },
                ..
            } => {
                *written_mask = if value {
                    ParamAccess::all_written_mask(passed)
                } else {
                    0
                };
            }
            FlatParamKind::ScalarRef { access } if access.is_mutable() => {
                *access = if value {
                    ScalarRefAccess::MutWritten
                } else {
                    ScalarRefAccess::MutReadOnly
                };
            }
            FlatParamKind::MutEnum { written, .. } => {
                *written = value;
            }
            _ => {}
        }
    }

    /// Restricts copy-back of a `&mut Struct` (`Aggregate`) parameter to the passed fields whose
    /// bits are set in `mask`.
    pub(crate) fn set_written_mask(&mut self, mask: u16) {
        if let FlatParamKind::Aggregate {
            passed,
            access: ParamAccess::MutRef { written_mask },
            ..
        } = &mut self.kind
        {
            *written_mask = mask & ParamAccess::all_written_mask(passed);
        }
    }

    /// Whether this parameter is a JIR-expanded read-only closure capture tree.
    pub fn is_closure_flat(&self) -> bool {
        matches!(self.kind, FlatParamKind::ClosureFlat { .. })
    }

    /// Whether this parameter is a flattened 1-lane scalar reference (`&T` / `&mut T`).
    pub fn is_scalar_ref(&self) -> bool {
        matches!(self.kind, FlatParamKind::ScalarRef { .. })
    }

    /// Whether this parameter is a flattened 1-lane non-reassigned direct-value reference.
    pub fn is_direct_ref(&self) -> bool {
        matches!(self.kind, FlatParamKind::DirectRef { .. })
    }

    /// Whether this parameter is a flattened 1-lane `Option<&T>` -> `Option<T>` bare-handle param.
    pub fn is_opt_direct_ref(&self) -> bool {
        matches!(self.kind, FlatParamKind::OptDirectRef(_))
    }

    /// Returns the [`OptDirectRefShape`] when this parameter is [`FlatParamKind::OptDirectRef`].
    pub fn opt_direct_ref_shape(&self) -> Option<&OptDirectRefShape> {
        match &self.kind {
            FlatParamKind::OptDirectRef(shape) => Some(shape),
            _ => None,
        }
    }

    /// Whether this parameter is a flattened `&mut Enum`.
    pub fn is_mut_enum(&self) -> bool {
        matches!(self.kind, FlatParamKind::MutEnum { .. })
    }

    /// Whether this parameter is a flattened slice (`(buf, off, len)` or `(buf, len)`).
    pub fn is_slice(&self) -> bool {
        matches!(self.kind, FlatParamKind::Slice { .. })
    }

    /// Whether this parameter is a zero-offset specialized slice (`off === 0`), carried as 2 JS
    /// parameters `(buf, len)` with `off` reconstructed as constant `0` in the callee.
    pub fn is_off_zero_slice(&self) -> bool {
        matches!(
            self.kind,
            FlatParamKind::Slice {
                zero_offset: true,
                ..
            }
        )
    }

    /// Marks this slice parameter as zero-offset (`off === 0`). Returns `true` if transitioned.
    pub(crate) fn set_off_zero_slice(&mut self) -> bool {
        if let FlatParamKind::Slice { zero_offset, .. } = &mut self.kind {
            if !*zero_offset {
                *zero_offset = true;
                return true;
            }
        }
        false
    }

    /// The read-only byte-string mode when this is a `ByteStr` parameter.
    pub fn byte_str(&self) -> Option<ByteStrParam> {
        match self.kind {
            FlatParamKind::ByteStr { mode, .. } => Some(mode),
            _ => None,
        }
    }

    /// Whether this parameter travels as an `i64`/`u64` `(lo, hi)` pair.
    pub fn is_i64_pair(&self) -> bool {
        matches!(self.kind, FlatParamKind::I64Pair)
    }

    /// Whether this parameter carries any `i64`/`u64` `(lo, hi)` pair lanes (either directly as
    /// [`FlatParamKind::I64Pair`] or via expanded sub-lanes of [`FlatParamKind::ClosureFlat`]).
    pub fn has_i64_pair_lanes(&self) -> bool {
        matches!(
            self.kind,
            FlatParamKind::I64Pair
                | FlatParamKind::ClosureFlat {
                    i64_pair_lanes: 1..,
                    ..
                }
        )
    }

    /// The tagged-product shape when this is a `Tagged` parameter.
    pub fn tagged(&self) -> Option<&TaggedShape> {
        match &self.kind {
            FlatParamKind::Tagged(shape) => Some(shape),
            _ => None,
        }
    }

    /// The recursive fixed-product shape when this is a `Recursive` parameter.
    pub fn recursive(&self) -> Option<&RecursiveShape> {
        match &self.kind {
            FlatParamKind::Recursive(shape) => Some(shape),
            _ => None,
        }
    }

    pub(crate) fn recursive_mut(&mut self) -> Option<&mut RecursiveShape> {
        match &mut self.kind {
            FlatParamKind::Recursive(shape) => Some(shape),
            _ => None,
        }
    }

    /// How many JavaScript parameters the flat parameter takes.
    pub fn fields(&self) -> u32 {
        match &self.kind {
            FlatParamKind::Aggregate { passed, .. } | FlatParamKind::MutEnum { passed, .. } => {
                passed.len() as u32
            }
            FlatParamKind::ClosureFlat {
                lanes,
                i64_pair_lanes,
                ..
            } => lanes.len() as u32 + i64_pair_lanes.count_ones(),
            FlatParamKind::ScalarRef { .. }
            | FlatParamKind::DirectRef { .. }
            | FlatParamKind::OptDirectRef(_) => 1,
            FlatParamKind::Slice { zero_offset, .. } => {
                if *zero_offset {
                    2
                } else {
                    3
                }
            }
            FlatParamKind::ByteStr { mode, .. } => match mode {
                ByteStrParam::Full => 1,
                ByteStrParam::Sub => 3,
            },
            FlatParamKind::I64Pair => 2,
            FlatParamKind::Tagged(shape) => shape.fields(),
            FlatParamKind::Recursive(shape) => shape.fields(),
        }
    }

    /// Number of JIR-R parameters this parameter occupies after `rewrite_callee_with`.
    pub(crate) fn jir_param_arity(&self) -> usize {
        match &self.kind {
            FlatParamKind::Aggregate { passed, .. } | FlatParamKind::MutEnum { passed, .. } => {
                passed.len()
            }
            FlatParamKind::ClosureFlat { lanes, .. } => lanes.len(),
            FlatParamKind::ScalarRef { .. }
            | FlatParamKind::DirectRef { .. }
            | FlatParamKind::OptDirectRef(_)
            | FlatParamKind::Slice { .. }
            | FlatParamKind::ByteStr { .. }
            | FlatParamKind::I64Pair
            | FlatParamKind::Tagged(_)
            | FlatParamKind::Recursive(_) => 1,
        }
    }
}

/// One physical component of a semantic leaf value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaneComponent {
    /// The JavaScript value itself.
    Value,
    /// The backing buffer of a slot or fat slice pointer.
    Buffer,
    /// The element offset of a slot or fat slice pointer.
    Offset,
    /// The element length of a fat slice pointer.
    Length,
}

/// A recursively physical fixed product.
///
/// `Product` preserves the source aggregate's declaration-order fields, while `Leaf` describes
/// the one-to-three JavaScript lanes that carry an indivisible semantic leaf. Zero-sized fields
/// remain in the tree so canonical reconstruction retains the source shape without spending an
/// ABI lane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProductNode {
    Zst {
        ty: TypeId,
    },
    Leaf {
        ty: TypeId,
        components: Vec<LaneComponent>,
    },
    Product {
        ty: TypeId,
        fields: Vec<ProductNode>,
    },
}

impl ProductNode {
    pub(crate) fn fields(&self) -> u32 {
        match self {
            ProductNode::Zst { .. } => 0,
            ProductNode::Leaf { components, .. } => components.len() as u32,
            ProductNode::Product { fields, .. } => fields.iter().map(ProductNode::fields).sum(),
        }
    }

    pub(crate) fn has_off_zero_slice_leaf(&self) -> bool {
        match self {
            ProductNode::Zst { .. } => false,
            ProductNode::Leaf { components, .. } => {
                components.as_slice() == [LaneComponent::Buffer, LaneComponent::Length]
            }
            ProductNode::Product { fields, .. } => fields.iter().any(Self::has_off_zero_slice_leaf),
        }
    }
}

/// A fixed product whose nested fields cross a private direct edge as physical leaves.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecursiveShape {
    pub ty: TypeId,
    pub root: ProductNode,
    /// Top-level semantic fields accepted by the result-use proof.
    pub fields: Vec<u32>,
}

impl RecursiveShape {
    pub fn fields(&self) -> u32 {
        self.root.fields()
    }
}

/// One packed sub-lane of a [`TaggedLane`], pairing its physical payload slot offset with its
/// object-holding GC flag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TaggedSubLane {
    pub slot_offset: u32,
    pub may_hold_object: bool,
}

/// One payload property of a tagged physical product.
///
/// `variant` and `field` name a representative declaration whose JavaScript key carries the
/// lane. When multiple variants use the same key with physically compatible shapes (such as
/// `Result<char, u8>`), they share one lane. Disjoint variants with distinct keys may also share
/// physical spill slots via `slot_offset`. Missing properties are `undefined` and are never read
/// on an inactive variant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaggedLane {
    pub variant: u32,
    pub field: u32,
    /// Variants carrying the same canonical property with this exact physical product shape.
    pub present_variants: Vec<u32>,
    pub node: ProductNode,
    /// Per-sub-lane flags (length `node.fields()`) OR'd across every merged variant sharing this
    /// lane, indicating whether the physical spill register may hold a JS heap object.
    pub may_hold_object: Vec<bool>,
    /// Zero-based physical payload-lane offset (`0..payload_lanes`).
    pub slot_offset: u32,
}

impl TaggedLane {
    /// Constructs a [`TaggedLane`] verifying `may_hold_object.len() == node.fields()`.
    pub(crate) fn new(
        variant: u32,
        field: u32,
        node: ProductNode,
        may_hold_object: Vec<bool>,
    ) -> Self {
        debug_assert_eq!(
            may_hold_object.len(),
            node.fields() as usize,
            "TaggedLane may_hold_object length must match node.fields()"
        );
        Self {
            variant,
            field,
            present_variants: vec![variant],
            node,
            may_hold_object,
            slot_offset: 0,
        }
    }

    /// Merges another compatible variant sharing the same canonical property into this lane.
    pub(crate) fn merge_variant(&mut self, variant: u32, node_may_hold_object: Vec<bool>) {
        debug_assert_eq!(self.may_hold_object.len(), node_may_hold_object.len());
        for (dst, src) in self.may_hold_object.iter_mut().zip(node_may_hold_object) {
            *dst |= src;
        }
        self.present_variants.push(variant);
    }

    /// Iterates zipped `(slot_offset, may_hold_object)` sub-lane descriptors for this lane.
    #[expect(
        dead_code,
        reason = "zipped TaggedLane sub-lane accessor prepared for lower/js/value.rs follow-up"
    )]
    pub fn sub_lanes(&self) -> impl Iterator<Item = TaggedSubLane> + '_ {
        self.may_hold_object
            .iter()
            .enumerate()
            .map(|(k, &may_hold_object)| TaggedSubLane {
                slot_offset: self.slot_offset + k as u32,
                may_hold_object,
            })
    }
}

/// The common product description for a small tagged value: `tag, payload...`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaggedShape {
    pub ty: TypeId,
    pub lanes: Vec<TaggedLane>,
    /// Total physical payload lanes (excluding the leading tag lane).
    pub payload_lanes: u32,
    /// Every semantic payload projection accepted by the shape, including zero-sized fields and
    /// fields that share another variant's physical property lane.
    pub fields: Vec<(u32, u32)>,
}

impl TaggedShape {
    /// The JavaScript arity: one tag plus the packed payload slots.
    pub fn fields(&self) -> u32 {
        1 + self.payload_lanes
    }

    /// Whether two or more distinct lanes share a physical payload slot across disjoint variants.
    pub fn has_slot_reuse(&self) -> bool {
        self.lanes
            .iter()
            .map(|lane| lane.node.fields())
            .sum::<u32>()
            > self.payload_lanes
    }

    /// Whether copying a value of this shape requires cloning any payload lane.
    pub(crate) fn payload_needs_clone(&self, table: &TypeTable) -> bool {
        if self
            .lanes
            .iter()
            .any(|lane| product_node_leaf_needs_clone(table, &lane.node))
        {
            return true;
        }
        // Two variants sharing a key may merge a primitive leaf (`u32`) and an opaque `needs_clone`
        // leaf into one `TaggedLane` whose `node` stores only the first variant's `TypeId`.
        let peeled = table.peeled(self.ty);
        table
            .variants(peeled)
            .iter()
            .enumerate()
            .any(|(vi, vdesc)| {
                vdesc.fields.iter().enumerate().any(|(fi, fdesc)| {
                    !table.is_zst(fdesc.ty)
                        && self
                            .lane_for_field(table, vi as u32, fi as u32)
                            .is_some_and(|lane| {
                                matches!(
                                    &lane.node,
                                    ProductNode::Leaf { components, .. }
                                        if components.as_slice() == [LaneComponent::Value]
                                ) && table.needs_clone(fdesc.ty)
                            })
                })
            })
    }

    /// Whether this tagged shape is a 2..=8-variant `Tag`/`IntTag` enum eligible for virtualized
    /// Phase-C multi-return (`TAG` returned directly + packed payloads in spill registers, zero
    /// sentinel `$se`, zero allocation across `Phi`/recursive/escaping boundaries with canonical
    /// per-variant materialization at escaping call sites).
    pub(crate) fn is_small_virtual_enum(&self, table: &TypeTable) -> bool {
        let peeled = table.peeled(self.ty);
        matches!(
            table.enum_repr(peeled),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            )
        ) && (2..=8).contains(&table.variants(peeled).len())
    }

    /// Resolves the physical [`TaggedLane`] carrying `(variant, field)`, matching both variant
    /// membership (`present_variants`) and canonical `FieldKey` so variants sharing a field key at
    /// different field indices resolve cleanly.
    pub(crate) fn lane_for_field(
        &self,
        table: &TypeTable,
        variant: u32,
        field: u32,
    ) -> Option<&TaggedLane> {
        let target_key = table
            .field(
                self.ty,
                Some(VariantIdx(variant)),
                mires_object::jir::types::FieldIdx(field),
            )?
            .key;
        self.lanes.iter().find(|lane| {
            lane.present_variants.contains(&variant)
                && table
                    .field(
                        self.ty,
                        Some(VariantIdx(lane.variant)),
                        mires_object::jir::types::FieldIdx(lane.field),
                    )
                    .is_some_and(|f| f.key == target_key)
        })
    }

    /// Sorted, deduplicated variant indices whose payload populates physical spill slot `slot_idx`
    /// (`0..payload_lanes`).
    pub(crate) fn active_variants_for_slot(&self, slot_idx: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for lane in &self.lanes {
            let start = lane.slot_offset;
            let end = start + lane.node.fields();
            if slot_idx >= start && slot_idx < end {
                for &v in &lane.present_variants {
                    if !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Whether physical payload slot `slot_idx` (`0..payload_lanes`) may hold a GC-managed JS heap
    /// object in any variant that writes it.
    pub(crate) fn slot_may_hold_object(&self, slot_idx: u32) -> bool {
        self.lanes.iter().any(|lane| {
            let start = lane.slot_offset;
            let end = start + lane.node.fields();
            slot_idx >= start
                && slot_idx < end
                && lane
                    .may_hold_object
                    .get((slot_idx - start) as usize)
                    .copied()
                    .unwrap_or(false)
        })
    }
}

/// Multi-lane payload representation carried inside a [`NicheProductResultShape`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NichePayloadShape {
    /// Fixed multi-lane product (`2..=8` lanes: tuples, small structs, slices, slot refs).
    Product(ProductNode),
    /// Nested 2..=4-variant tagged enum (`2..=8` lanes: e.g. `Result<char, u8>`).
    Tagged(TaggedShape),
}

impl NichePayloadShape {
    /// Total physical lanes of the `Some` payload (`2..=8`).
    pub fn fields(&self) -> u32 {
        match self {
            Self::Product(node) => node.fields(),
            Self::Tagged(tagged) => tagged.fields(),
        }
    }
}

pub(crate) fn product_node_leaf_needs_clone(table: &TypeTable, node: &ProductNode) -> bool {
    match node {
        ProductNode::Zst { .. } => false,
        ProductNode::Leaf { ty, components } => {
            components.as_slice() == [LaneComponent::Value] && table.needs_clone(*ty)
        }
        ProductNode::Product { fields, .. } => fields
            .iter()
            .any(|field| product_node_leaf_needs_clone(table, field)),
    }
}

pub(crate) fn niche_payload_needs_clone(table: &TypeTable, payload: &NichePayloadShape) -> bool {
    match payload {
        NichePayloadShape::Product(node) => product_node_leaf_needs_clone(table, node),
        NichePayloadShape::Tagged(tagged) => tagged
            .lanes
            .iter()
            .any(|lane| product_node_leaf_needs_clone(table, &lane.node)),
    }
}

/// A two-variant `NullNiche` or `SentinelNiche` enum whose `Some` payload is a multi-lane
/// product or nested tagged enum (`2..=8` lanes), returned without allocating either wrapper or
/// payload: `None` returns the private module-scope sentinel `$se`, and `Some(v)` writes
/// `lanes[1..]` to `$r1..$r(k-1)` and returns `lanes[0]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NicheProductResultShape {
    pub ty: TypeId,
    pub none_variant: u32,
    pub some_variant: u32,
    pub some_field: u32,
    pub payload: NichePayloadShape,
}

impl NicheProductResultShape {
    /// Physical result lanes (`2..=8`: primary return + `1..=7` spill registers).
    pub fn fields(&self) -> u32 {
        self.payload.fields()
    }
}

/// Physical representation of the `Ok` payload of a [`SentinelResultShape`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SentinelOkPayload {
    /// Zero-sized `Ok` payload (`undefined` primary return).
    Zst,
    /// Single-lane `Ok` payload returned directly as the primary return value.
    Single { field: u32, ty: TypeId },
    /// Multi-lane (`2..=8`) product or nested 2..=4-variant tagged enum `Ok` payload:
    /// `lanes[0]` travels as the primary return value (disjoint from `$se`) and `lanes[1..]`
    /// travel in spill registers `$r1..$r(k-1)`.
    Multi {
        field: u32,
        payload: NichePayloadShape,
    },
}

impl SentinelOkPayload {
    /// Field index of the active non-ZST `Ok` payload field, if any.
    #[inline]
    pub const fn field(&self) -> Option<u32> {
        match self {
            Self::Zst => None,
            Self::Single { field, .. } | Self::Multi { field, .. } => Some(*field),
        }
    }

    /// Physical lanes occupied by the `Ok` variant (`1` for `Zst`/`Single`, `2..=8` for `Multi`).
    #[inline]
    pub fn lanes(&self) -> u32 {
        match self {
            Self::Zst | Self::Single { .. } => 1,
            Self::Multi { payload, .. } => payload.fields(),
        }
    }

    /// Whether copying the `Ok` payload requires cloning any JS heap container.
    pub(crate) fn needs_clone(&self, table: &TypeTable) -> bool {
        match self {
            Self::Zst => false,
            Self::Single { ty, .. } => table.needs_clone(*ty),
            Self::Multi { payload, .. } => niche_payload_needs_clone(table, payload),
        }
    }
}

/// A two-variant payload-bearing enum returned without allocating a `{ TAG, ... }` wrapper:
/// `Ok(v)` returns `v` directly (`undefined` when the `Ok` payload is ZST, or decomposed into
/// primary return `lanes[0]` plus spill registers `$r1..$r(k-1)` when [`SentinelOkPayload::Multi`])
/// and `Err(e)` writes `e` to spill register 1 (when the `Err` payload is non-ZST) and returns a
/// private module-scope sentinel object (`const $se = {};`).
///
/// Unlike [`TaggedShape`], this allows `needs_drop == true` (returning moves ownership without
/// cloning), recursive / mutually-recursive SCCs, `RTerm::Invoke` call sites, and escaping callers
/// (which materialize canonical `{ TAG, ... }` at the call site).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SentinelResultShape {
    pub ty: TypeId,
    pub ok_variant: u32,
    pub ok_payload: SentinelOkPayload,
    pub err_variant: u32,
    pub err_field: Option<(u32, TypeId)>,
}

impl SentinelResultShape {
    /// Physical result lanes: `max(ok_lanes, err_lanes)` since `Ok` and `Err` share `$r1`.
    pub fn fields(&self) -> u32 {
        let ok_lanes = self.ok_payload.lanes();
        let err_lanes = if self.err_field.is_some() { 2 } else { 1 };
        ok_lanes.max(err_lanes)
    }

    /// Physical lanes carried by the `Ok` variant (`1..=8`).
    #[inline]
    pub fn ok_lanes(&self) -> u32 {
        self.ok_payload.lanes()
    }

    /// Whether `Ok`'s second lane (`$r1`) and `Err`'s payload (`$r1`) share a single caller local
    /// variable so the caller can read `$r1` unconditionally with zero extra branch.
    #[inline]
    pub fn shares_err_slot(&self) -> bool {
        self.ok_payload.lanes() == 2 && self.err_field.is_some()
    }

    /// Whether copying a value of this shape requires cloning any `Ok` or `Err` payload.
    pub(crate) fn payload_needs_clone(&self, table: &TypeTable) -> bool {
        self.ok_payload.needs_clone(table)
            || self.err_field.is_some_and(|(_, ty)| table.needs_clone(ty))
    }
}

/// Guaranteed non-empty sequence of non-ZST field indices for a flattened aggregate result,
/// making zero-lane `FlatResultKind::Aggregate` unrepresentable by construction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NonEmptyFields {
    pub first: u32,
    pub rest: Vec<u32>,
}

impl NonEmptyFields {
    /// Builds [`NonEmptyFields`] from a field-index vector, returning `None` if empty.
    pub fn from_vec(passed: Vec<u32>) -> Option<Self> {
        let mut iter = passed.into_iter();
        let first = iter.next()?;
        Some(Self {
            first,
            rest: iter.collect(),
        })
    }

    /// Total number of passed field lanes (`>= 1`).
    #[inline]
    pub fn len(&self) -> usize {
        1 + self.rest.len()
    }

    /// The primary returned field index.
    #[inline]
    pub const fn first(&self) -> u32 {
        self.first
    }

    /// Iterates every passed field index in lane order (`first`, then `rest`).
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.first).chain(self.rest.iter().copied())
    }

    /// Returns `true` iff `field` is among the passed field indices.
    #[inline]
    pub fn contains(&self, field: u32) -> bool {
        self.first == field || self.rest.contains(&field)
    }

    /// Checks elementwise equality against a plain slice of field indices.
    #[inline]
    pub fn matches_slice(&self, slice: &[u32]) -> bool {
        slice.first() == Some(&self.first) && slice[1..] == self.rest[..]
    }
}

/// Identity-free `Option<&T>` flat-return shape (`null` for `None`, dereferenced `*p` directly for
/// `Some(p)` — 1 lane, 0 spills, 0 `{ $b, $o }` allocations, 0 `$se` sentinel).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ByValueOptRefResultShape {
    pub ty: TypeId,
    pub none_variant: u32,
    pub some_variant: u32,
    pub some_field: u32,
    pub ref_ty: TypeId,
    pub pointee: TypeId,
}

/// Exclusive physical representation of a flattened return value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlatResultKind {
    /// A fixed-shape aggregate whose non-ZST fields return via primary return + spill registers.
    Aggregate {
        /// The fields in declaration order, which is also the caller's rebuild order.
        field_tys: Vec<TypeId>,
        /// The non-zero-sized fields (`>= 1`) that travel as result lanes, by index into `field_tys`.
        passed: NonEmptyFields,
    },
    /// A 64-bit integer (`i64`/`u64`) returned as `(lo, hi)` (`lo` primary, `hi` in spill 1).
    I64Pair,
    /// A small two-variant enum returned as `(tag, payload...)` with payloads in spill lanes.
    Tagged(TaggedShape),
    /// A nested fixed product that expands only at Phase C JS lowering.
    Recursive(RecursiveShape),
    /// Sentinel flat-return form for two-variant `Result`-shaped enums under `OptimizerMode::On`.
    Sentinel(SentinelResultShape),
    /// Flat-return form for `NullNiche`/`SentinelNiche` enums with multi-lane product or nested
    /// tagged payloads (`Option<(usize, T)>`, `Option<SmallStruct>`, `Option<&[T]>`,
    /// `Option<Result<char, u8>>`).
    NicheProduct(NicheProductResultShape),
    /// Top-level slice reference (`&[T]` / `&mut [T]`) returned as `(buf, $r1=off, $r2=len)`, or
    /// `(buf, $r1=len)` when whole-program zero-offset analysis proves `off === 0`.
    Slice { zero_offset: bool },
    /// Identity-free shared `&T` (`PointerForm::Slot`, `Freeze` + `Copy` pointee) returned directly
    /// as `*p` by value (1 lane, 0 spills, 0 `{ $b, $o }` wrapper).
    ByValueRef { pointee: TypeId },
    /// Identity-free `Option<&T>` (`NullNiche`, `PointerForm::Slot`, non-null `Freeze` + `Copy`
    /// pointee) returned directly as `null` or `*p` (1 lane, 0 spills, 0 `{ $b, $o }` wrapper).
    ByValueOptRef(ByValueOptRefResultShape),
}

/// One aggregate/enum/scalar result the plan returns as independent physical lanes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlatResult {
    /// The type the baseline signature returns.
    pub ty: TypeId,
    /// Exclusive physical return representation.
    pub kind: FlatResultKind,
}

impl FlatResult {
    pub fn aggregate(ty: TypeId, field_tys: Vec<TypeId>, passed: NonEmptyFields) -> Self {
        Self {
            ty,
            kind: FlatResultKind::Aggregate { field_tys, passed },
        }
    }

    pub fn i64_pair(ty: TypeId) -> Self {
        Self {
            ty,
            kind: FlatResultKind::I64Pair,
        }
    }

    pub fn tagged_result(ty: TypeId, shape: TaggedShape) -> Self {
        Self {
            ty,
            kind: FlatResultKind::Tagged(shape),
        }
    }

    pub fn recursive_result(ty: TypeId, shape: RecursiveShape) -> Self {
        Self {
            ty,
            kind: FlatResultKind::Recursive(shape),
        }
    }

    pub fn sentinel_result(ty: TypeId, shape: SentinelResultShape) -> Self {
        Self {
            ty,
            kind: FlatResultKind::Sentinel(shape),
        }
    }

    pub fn niche_product_result(ty: TypeId, shape: NicheProductResultShape) -> Self {
        Self {
            ty,
            kind: FlatResultKind::NicheProduct(shape),
        }
    }

    pub fn slice_result(ty: TypeId, zero_offset: bool) -> Self {
        Self {
            ty,
            kind: FlatResultKind::Slice { zero_offset },
        }
    }

    pub fn by_value_ref(ty: TypeId, pointee: TypeId) -> Self {
        Self {
            ty,
            kind: FlatResultKind::ByValueRef { pointee },
        }
    }

    pub fn by_value_opt_ref(ty: TypeId, shape: ByValueOptRefResultShape) -> Self {
        Self {
            ty,
            kind: FlatResultKind::ByValueOptRef(shape),
        }
    }

    #[cfg(test)]
    pub fn is_by_value_opt_ref(&self) -> bool {
        matches!(self.kind, FlatResultKind::ByValueOptRef(_))
    }

    pub fn by_value_opt_ref_shape(&self) -> Option<ByValueOptRefResultShape> {
        match self.kind {
            FlatResultKind::ByValueOptRef(shape) => Some(shape),
            _ => None,
        }
    }

    pub fn is_aggregate(&self) -> bool {
        matches!(self.kind, FlatResultKind::Aggregate { .. })
    }

    pub fn is_i64_pair(&self) -> bool {
        matches!(self.kind, FlatResultKind::I64Pair)
    }

    pub fn is_slice(&self) -> bool {
        matches!(self.kind, FlatResultKind::Slice { .. })
    }

    pub fn is_off_zero_slice(&self) -> bool {
        matches!(self.kind, FlatResultKind::Slice { zero_offset: true })
    }

    pub(crate) fn set_off_zero_slice(&mut self) -> bool {
        if let FlatResultKind::Slice { zero_offset } = &mut self.kind {
            if !*zero_offset {
                *zero_offset = true;
                return true;
            }
        }
        false
    }

    /// Exposes a top-level `FlatResultKind::Slice` as a leaf `RecursiveShape` so Phase C return
    /// and call lowering reuse `value::recursive_product_*`.
    pub fn slice_as_recursive(&self) -> Option<RecursiveShape> {
        let FlatResultKind::Slice { zero_offset } = self.kind else {
            return None;
        };
        let components = if zero_offset {
            vec![LaneComponent::Buffer, LaneComponent::Length]
        } else {
            vec![
                LaneComponent::Buffer,
                LaneComponent::Offset,
                LaneComponent::Length,
            ]
        };
        Some(RecursiveShape {
            ty: self.ty,
            root: ProductNode::Leaf {
                ty: self.ty,
                components,
            },
            fields: Vec::new(),
        })
    }

    pub fn tagged(&self) -> Option<&TaggedShape> {
        match &self.kind {
            FlatResultKind::Tagged(shape) => Some(shape),
            _ => None,
        }
    }

    pub fn recursive(&self) -> Option<&RecursiveShape> {
        match &self.kind {
            FlatResultKind::Recursive(shape) => Some(shape),
            _ => None,
        }
    }

    pub fn sentinel(&self) -> Option<&SentinelResultShape> {
        match &self.kind {
            FlatResultKind::Sentinel(shape) => Some(shape),
            _ => None,
        }
    }

    pub fn niche_product(&self) -> Option<&NicheProductResultShape> {
        match &self.kind {
            FlatResultKind::NicheProduct(shape) => Some(shape),
            _ => None,
        }
    }

    /// How many physical result lanes this semantic result takes.
    pub fn fields(&self) -> u32 {
        match &self.kind {
            FlatResultKind::Aggregate { passed, .. } => passed.len() as u32,
            FlatResultKind::I64Pair => 2,
            FlatResultKind::Tagged(shape) => shape.fields(),
            FlatResultKind::Recursive(shape) => shape.fields(),
            FlatResultKind::Sentinel(shape) => shape.fields(),
            FlatResultKind::NicheProduct(shape) => shape.fields(),
            FlatResultKind::Slice { zero_offset } => {
                if *zero_offset {
                    2
                } else {
                    3
                }
            }
            FlatResultKind::ByValueRef { .. } | FlatResultKind::ByValueOptRef(_) => 1,
        }
    }

    /// Whether a value returned with this result shape can be forwarded whole into `param`.
    pub(crate) fn matches_by_value_param(&self, param: &FlatParam) -> bool {
        if self.ty != param.ty {
            return false;
        }
        match (&self.kind, &param.kind) {
            (
                FlatResultKind::Aggregate {
                    field_tys: rf,
                    passed: rp,
                },
                FlatParamKind::Aggregate {
                    field_tys: pf,
                    passed: pp,
                    access: ParamAccess::ByValue,
                },
            ) => rf == pf && rp.matches_slice(pp),
            (FlatResultKind::Tagged(rt), FlatParamKind::Tagged(pt)) => rt == pt,
            (FlatResultKind::Recursive(rr), FlatParamKind::Recursive(pr)) => rr == pr,
            (FlatResultKind::Slice { .. }, FlatParamKind::Slice { .. }) => true,
            _ => false,
        }
    }
}

/// Exclusive physical return-channel mode of a [`FlatSig`], eliminating the impossible
/// `(result: Some(_), returns_out_field: true)` combination.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum FlatReturnMode {
    /// Return value stays canonical; any out-fields go purely through spill registers.
    #[default]
    Canonical,
    /// Return value is flattened into primary return + `result.fields() - 1` spill lanes.
    Direct(FlatResult),
    /// Callee returned `()`, so the first mutable-reference out-field rides the primary return.
    OutFieldPrimary,
}

/// Borrowed view of [`FlatReturnMode`] for zero-allocation matching on [`FlatSig`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlatReturnModeRef<'a> {
    Canonical,
    Direct(&'a FlatResult),
    OutFieldPrimary,
}

/// One callee's flat signature: what happens to each parameter, and how many spill registers its
/// out-fields need.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FlatSig {
    /// One entry per JavaScript parameter of the baseline signature; `None` is unchanged.
    pub params: Vec<Option<FlatParam>>,
    /// The aggregate result returned as lanes, or `None` when the result stays canonical.
    pub result: Option<FlatResult>,
    /// How many spill registers the callee writes. Registers are numbered from 1.
    pub spill: u32,
    /// Whether the callee's `()` return carries the first out-field instead.
    pub returns_out_field: bool,
}

impl FlatSig {
    /// Constructs a [`FlatSig`] from its canonical [`FlatReturnMode`], deriving `spill` directly
    /// from the parameters and return mode so `spill`, `result`, and `returns_out_field` cannot
    /// drift out of sync.
    pub fn from_parts(params: Vec<Option<FlatParam>>, mode: FlatReturnMode) -> Self {
        let (result, returns_out_field) = match mode {
            FlatReturnMode::Canonical => (None, false),
            FlatReturnMode::Direct(res) => (Some(res), false),
            FlatReturnMode::OutFieldPrimary => (None, true),
        };
        let mut sig = Self {
            params,
            result,
            spill: 0,
            returns_out_field,
        };
        sig.recompute_spill();
        sig
    }

    /// Projects `(self.result, self.returns_out_field)` into the exclusive [`FlatReturnModeRef`].
    #[inline]
    pub fn return_mode(&self) -> FlatReturnModeRef<'_> {
        if let Some(res) = &self.result {
            debug_assert!(
                !self.returns_out_field,
                "FlatSig cannot carry both a direct FlatResult and OutFieldPrimary"
            );
            FlatReturnModeRef::Direct(res)
        } else if self.returns_out_field {
            FlatReturnModeRef::OutFieldPrimary
        } else {
            FlatReturnModeRef::Canonical
        }
    }

    /// Derives the exact spill-register count required by `self.params` and `self.return_mode()`.
    pub fn derived_spill(&self) -> u32 {
        let outs = self.out_fields().len() as u32;
        match self.return_mode() {
            FlatReturnModeRef::Canonical => outs,
            FlatReturnModeRef::Direct(res) => (res.fields() - 1) + outs,
            FlatReturnModeRef::OutFieldPrimary => outs.saturating_sub(1),
        }
    }

    /// Re-synchronizes `self.spill` with [`Self::derived_spill`] after in-place parameter/result
    /// refinement (e.g. zero-offset slice specialization).
    pub(crate) fn recompute_spill(&mut self) {
        self.spill = self.derived_spill();
    }
    /// Yields `(jir_position, &FlatParam)` for each flattened parameter after JIR-level parameter
    /// expansion (`Aggregate` / `MutEnum` / `ScalarRef` expand in JIR; physical-only params remain
    /// 1 semantic JIR parameter).
    pub(crate) fn jir_param_positions(&self) -> impl Iterator<Item = (usize, &FlatParam)> {
        let mut cursor = 0usize;
        self.params.iter().filter_map(move |param| match param {
            Some(flat) => {
                let pos = cursor;
                cursor += flat.jir_param_arity();
                Some((pos, flat))
            }
            None => {
                cursor += 1;
                None
            }
        })
    }

    /// Whether post-ABI JIR parameter `post_idx` carries a whole unsplit JS value across direct
    /// calls (`None` or a scalarized field of `FlatParamKind::Aggregate`), preserving `$w` on
    /// windowed chunk slices. Returns `false` (fail-closed) for Phase-C-split or non-slice flat
    /// parameter forms (`Slice`, `Recursive`, `ByteStr`, `I64Pair`, `Tagged`, `MutEnum`,
    /// `ScalarRef`) and out-of-range indices.
    pub fn is_post_abi_param_unsplit_slice(&self, post_idx: usize) -> bool {
        let mut cursor = 0usize;
        for param in &self.params {
            let arity = param.as_ref().map_or(1, FlatParam::jir_param_arity);
            if post_idx < cursor + arity {
                return matches!(
                    param,
                    None | Some(FlatParam {
                        kind: FlatParamKind::Aggregate { .. },
                        ..
                    })
                );
            }
            cursor += arity;
        }
        false
    }

    /// Maps a post-ABI JIR parameter index back to its original pre-ABI parameter index iff
    /// `AddrFreeRefParams` for that pre-ABI parameter soundly covers this post-ABI JIR argument:
    /// - `None` (unflattened): exact 1:1 parameter.
    /// - `Slice` / `ByteStr` / `Tagged` / `Recursive`: single unsplit JIR argument representing
    ///   the exact same pre-ABI value.
    /// - By-value `Aggregate` (`ParamAccess::ByValue`) or pure by-value `ClosureFlat` (containing
    ///   no `ScalarRef` or `by_ref: Some(_)` nested closures): every expanded JIR lane is a
    ///   field/upvar of the pre-ABI by-value aggregate, which `AddrFreeRefParams` verified across
    ///   all pointer-bearing fields in `WrappedInAgg` mode.
    ///
    /// Fails closed (`None`) for by-ref flattened params (`Aggregate` ref, `ClosureFlat` with any
    /// by-ref dereference, `ScalarRef`, `MutEnum`), `I64Pair`, and out-of-range indices.
    pub fn pre_abi_param_index(&self, post_idx: usize) -> Option<usize> {
        fn closure_node_pure_by_value(root: &ClosureNode) -> bool {
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                match node {
                    ClosureNode::Zst { .. } | ClosureNode::Value { .. } => {}
                    ClosureNode::ScalarRef { .. } => return false,
                    ClosureNode::Closure {
                        by_ref: Some(_), ..
                    } => return false,
                    ClosureNode::Closure {
                        by_ref: None,
                        upvars,
                        ..
                    } => {
                        stack.extend(upvars.iter());
                    }
                }
            }
            true
        }

        let mut cursor = 0usize;
        for (orig_idx, param) in self.params.iter().enumerate() {
            let arity = param.as_ref().map_or(1, FlatParam::jir_param_arity);
            if post_idx < cursor + arity {
                let allowed = match param {
                    None => true,
                    Some(FlatParam { kind, .. }) => match kind {
                        FlatParamKind::Slice { .. }
                        | FlatParamKind::ByteStr { .. }
                        | FlatParamKind::Tagged(_)
                        | FlatParamKind::Recursive(_)
                        | FlatParamKind::Aggregate {
                            access: ParamAccess::ByValue,
                            ..
                        } => true,
                        FlatParamKind::ClosureFlat {
                            node,
                            i64_pair_lanes,
                            ..
                        } => {
                            let sub_idx = post_idx - cursor;
                            let is_i64_lane =
                                sub_idx < 64 && (*i64_pair_lanes & (1u64 << sub_idx)) != 0;
                            !is_i64_lane && closure_node_pure_by_value(node)
                        }
                        FlatParamKind::Aggregate { .. }
                        | FlatParamKind::ScalarRef { .. }
                        | FlatParamKind::DirectRef { .. }
                        | FlatParamKind::OptDirectRef(_)
                        | FlatParamKind::MutEnum { .. }
                        | FlatParamKind::I64Pair => false,
                    },
                };
                return allowed.then_some(orig_idx);
            }
            cursor += arity;
        }
        None
    }

    /// Positions of 3-lane `(buf, off, len)` slice values after aggregate parameters have already
    /// expanded in JIR-R. Phase C uses these positions to expand only canonical 3-lane slices;
    /// zero-offset 2-lane slices (`is_off_zero_slice`) expand through
    /// [`Self::off_zero_slice_jir_positions`] in the callee and [`Self::recursive_jir_positions`]
    /// at direct call sites.
    pub(crate) fn slice_jir_positions(&self) -> Vec<usize> {
        self.jir_param_positions()
            .filter_map(|(pos, param)| {
                matches!(
                    param.kind,
                    FlatParamKind::Slice {
                        zero_offset: false,
                        ..
                    }
                )
                .then_some(pos)
            })
            .collect()
    }

    /// Positions of zero-offset 2-lane `(buf, len)` slice values in JIR parameter numbering.
    pub(crate) fn off_zero_slice_jir_positions(&self) -> Vec<usize> {
        self.jir_param_positions()
            .filter_map(|(pos, param)| {
                matches!(
                    param.kind,
                    FlatParamKind::Slice {
                        zero_offset: true,
                        ..
                    }
                )
                .then_some(pos)
            })
            .collect()
    }

    /// Positions of read-only byte-string `&[u8]` parameters in JIR parameter numbering.
    pub(crate) fn byte_str_jir_positions(&self) -> Vec<(usize, ByteStrParam)> {
        self.jir_param_positions()
            .filter_map(|(pos, param)| match param.kind {
                FlatParamKind::ByteStr { mode, .. } => Some((pos, mode)),
                _ => None,
            })
            .collect()
    }

    /// Tagged values keep one semantic JIR parameter, just as slices do, while phase C expands
    /// that position to `tag, payload...` in the JavaScript declaration and direct calls.
    pub(crate) fn tagged_jir_positions(&self) -> Vec<(usize, TaggedShape)> {
        self.jir_param_positions()
            .filter_map(|(pos, param)| match &param.kind {
                FlatParamKind::Tagged(shape) => Some((pos, shape.clone())),
                _ => None,
            })
            .collect()
    }

    /// Recursive products also remain one semantic JIR value and expand only in JavaScript.
    /// Zero-offset 2-lane slices (`is_off_zero_slice`) expose their `[Buffer, Length]` leaf shape
    /// here so direct call lowering emits `(buf, len)` with `reread` evaluation protection.
    pub(crate) fn recursive_jir_positions(&self) -> Vec<(usize, RecursiveShape)> {
        self.jir_param_positions()
            .filter_map(|(pos, param)| match &param.kind {
                FlatParamKind::Recursive(shape) => Some((pos, shape.clone())),
                FlatParamKind::Slice {
                    zero_offset: true, ..
                } => Some((
                    pos,
                    RecursiveShape {
                        ty: param.ty,
                        root: ProductNode::Leaf {
                            ty: param.ty,
                            components: vec![LaneComponent::Buffer, LaneComponent::Length],
                        },
                        fields: Vec::new(),
                    },
                )),
                _ => None,
            })
            .collect()
    }

    /// Positions of 64-bit integer `(lo, hi)` pair parameters in JIR parameter numbering
    /// (both top-level [`FlatParamKind::I64Pair`] parameters and `i64`/`u64` sub-lanes expanded
    /// from [`FlatParamKind::ClosureFlat`]).
    pub(crate) fn i64_pair_jir_positions(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (pos, param) in self.jir_param_positions() {
            match &param.kind {
                FlatParamKind::I64Pair => out.push(pos),
                FlatParamKind::ClosureFlat {
                    lanes,
                    i64_pair_lanes,
                    ..
                } if *i64_pair_lanes != 0 => {
                    for lane_idx in 0..lanes.len().min(64) {
                        if (*i64_pair_lanes & (1u64 << lane_idx)) != 0 {
                            out.push(pos + lane_idx);
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The out-fields the callee copies back, as `(parameter position, field index)`, in the order
    /// both ends walk them.
    pub(crate) fn out_fields(&self) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        for (position, param) in self.params.iter().enumerate() {
            let Some(param) = param else { continue };
            match &param.kind {
                FlatParamKind::Aggregate {
                    passed,
                    access: ParamAccess::MutRef { written_mask },
                    ..
                } if *written_mask != 0 => {
                    out.extend(
                        passed
                            .iter()
                            .copied()
                            .filter(|&field| field < 16 && (*written_mask & (1u16 << field)) != 0)
                            .map(|field| (position, field)),
                    );
                }
                FlatParamKind::MutEnum {
                    passed,
                    written: true,
                    ..
                } => {
                    out.extend(passed.iter().map(|field| (position, *field)));
                }
                FlatParamKind::ScalarRef {
                    access: ScalarRefAccess::MutWritten,
                } => {
                    out.push((position, 0));
                }
                _ => {}
            }
        }
        out
    }

    /// The type of out-field `out`.
    pub(crate) fn out_ty(&self, out: (usize, u32)) -> TypeId {
        let param = self.params[out.0]
            .as_ref()
            .expect("an out-field names a flat parameter");
        match &param.kind {
            FlatParamKind::Aggregate { field_tys, .. }
            | FlatParamKind::MutEnum { field_tys, .. } => field_tys[out.1 as usize],
            FlatParamKind::ScalarRef { .. } => param.ty,
            _ => unreachable!("non-out parameter in out_fields"),
        }
    }

    /// Result lanes beyond the primary JavaScript return.
    pub(crate) fn result_spills(&self) -> u32 {
        self.result.as_ref().map_or(0, |result| result.fields() - 1)
    }
}

/// Formats a compact human-readable signature shape descriptor for sidecar reports.
pub(crate) fn signature_shape(sig: &FlatSig) -> String {
    let mut parts = Vec::new();
    for param in sig.params.iter().flatten() {
        let kind = match &param.kind {
            FlatParamKind::Slice { .. } => "slice",
            FlatParamKind::ByteStr {
                mode: ByteStrParam::Full,
                ..
            } => "bstr-full",
            FlatParamKind::ByteStr {
                mode: ByteStrParam::Sub,
                ..
            } => "bstr-sub",
            FlatParamKind::I64Pair => "i64-pair",
            FlatParamKind::Tagged(_) => "tagged",
            FlatParamKind::MutEnum { .. } => "mut-enum",
            FlatParamKind::ScalarRef { .. } => "scalar-ref",
            FlatParamKind::DirectRef { .. } => "direct-ref",
            FlatParamKind::OptDirectRef(_) => "opt-direct-ref",
            FlatParamKind::ClosureFlat { .. } => "closure-flat",
            FlatParamKind::Recursive(_) => "recursive-product",
            FlatParamKind::Aggregate { .. } => "product",
        };
        parts.push(format!("{kind}({})", param.fields()));
    }
    if let Some(result) = &sig.result {
        let kind = match &result.kind {
            FlatResultKind::I64Pair => "i64-pair-result",
            FlatResultKind::Sentinel(_) => "sentinel-result",
            FlatResultKind::NicheProduct(_) => "niche-product-result",
            FlatResultKind::Slice { .. } => "slice-result",
            FlatResultKind::ByValueRef { .. } => "by-value-ref-result",
            FlatResultKind::ByValueOptRef(_) => "by-value-opt-ref-result",
            FlatResultKind::Tagged(_) => "tagged-result",
            FlatResultKind::Recursive(_) => "recursive-product-result",
            FlatResultKind::Aggregate { .. } => "product-result",
        };
        parts.push(format!("{kind}({})", result.fields()));
    }
    parts.join("+")
}

/// The flat shape of a parameter of type `ty`, or `None` when it has none.
///
/// A candidate aggregate by value, or a reference to one. The field types come from
/// [`crate::opt::candidates::shape`], so the flat ABI and the escape analysis agree about which
/// aggregates have fields worth naming — which is the point: the callee's rebuilt aggregate is
/// only worth building because the escape analysis takes it apart again.
#[cfg(test)]
pub(super) fn flat_param(table: &TypeTable, ty: TypeId, written: bool) -> Option<FlatParam> {
    flat_param_with(None, table, ty, written)
}

#[cfg(test)]
pub(super) fn flat_param_with(
    func: Option<&Func>,
    table: &TypeTable,
    ty: TypeId,
    written: bool,
) -> Option<FlatParam> {
    flat_param_with_opaque(func, table, ty, written, None)
}

#[cfg(test)]
pub(super) fn flat_param_with_opaque(
    func: Option<&Func>,
    table: &TypeTable,
    ty: TypeId,
    written: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<FlatParam> {
    flat_param_with_opaque_and_opt(func, table, ty, written, opaque_types, None)
}

pub(super) fn flat_param_with_opaque_and_opt(
    func: Option<&Func>,
    table: &TypeTable,
    ty: TypeId,
    written: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    opt_owned_map: Option<&OptDirectOwnedMap>,
) -> Option<FlatParam> {
    let unpeeled_desc = table.get(ty)?;
    let (aggregate, by_ref, mutable) = match (
        &unpeeled_desc.kind,
        unpeeled_desc.boundary(),
        unpeeled_desc.js.transparent,
    ) {
        (TypeKind::Reference { pointee, mutable }, PinnedBoundary::None, None) => {
            (*pointee, true, *mutable)
        }
        _ => (ty, false, false),
    };
    if by_ref {
        let agg_desc = table.get(aggregate)?;
        let is_slot = unpeeled_desc.js.pointer_form() == Some(PointerForm::Slot);
        if is_slot && is_flattenable_scalar(table, aggregate) {
            return Some(FlatParam::scalar_ref(aggregate, mutable, written));
        }
        if is_slot && is_flattenable_direct_ref(table, aggregate, opaque_types) {
            return Some(FlatParam::direct_ref(aggregate, mutable));
        }
        if mutable
            && matches!(
                agg_desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Enum { .. },
                    ..
                }
            )
        {
            if let Some(mut_enum) = mut_enum_shape(func, table, aggregate, None) {
                let mut field_tys = Vec::with_capacity(1 + mut_enum.payload_tys.len());
                field_tys.push(mut_enum.discr_ty);
                field_tys.extend_from_slice(&mut_enum.payload_tys);
                let passed = (0..field_tys.len() as u32).collect();
                return Some(FlatParam::mut_enum(aggregate, field_tys, passed, written));
            }
        }
        // The rewrite spells the reference as a borrow of the rebuilt aggregate with an empty path,
        // which the verifier allows only for a value with storage to point at.
        if !agg_desc.js.is_indirect {
            return None;
        }
        if !matches!(
            agg_desc.kind,
            TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
        ) {
            return None;
        }
        if matches!(agg_desc.kind, TypeKind::Closure { .. }) {
            if let Some((node, lanes)) = closure_flat_shape_with_opaque(table, ty, opaque_types) {
                let i64_lanes = closure_flat_i64_lane_mask(table, &lanes);
                return Some(FlatParam::closure_flat(aggregate, node, lanes, i64_lanes));
            }
        }
        let (field_tys, passed) = flat_shape_with_opaque(table, aggregate, opaque_types)?;
        let access = if mutable {
            ParamAccess::MutRef {
                written_mask: if written {
                    ParamAccess::all_written_mask(&passed)
                } else {
                    0
                },
            }
        } else {
            ParamAccess::SharedRef
        };
        return Some(FlatParam::aggregate(aggregate, field_tys, passed, access));
    }

    if is_i64_with_desc(table, unpeeled_desc) {
        return Some(FlatParam::i64_pair(aggregate));
    }
    match &unpeeled_desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => {
            if let Some(tagged) = tagged_shape_with_opaque(table, aggregate, opaque_types) {
                return Some(FlatParam::tagged_param(aggregate, tagged));
            }
            let opt = opt_direct_ref_shape_with_opaque(
                func,
                table,
                aggregate,
                opaque_types,
                opt_owned_map,
            )?;
            Some(FlatParam::opt_direct_ref(aggregate, opt))
        }
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => {
            if matches!(unpeeled_desc.kind, TypeKind::Closure { .. }) {
                if let Some((node, lanes)) = closure_flat_shape_with_opaque(table, ty, opaque_types)
                {
                    let i64_lanes = closure_flat_i64_lane_mask(table, &lanes);
                    return Some(FlatParam::closure_flat(aggregate, node, lanes, i64_lanes));
                }
            }
            if let Some(recursive) = recursive_shape_with_opaque(table, aggregate, opaque_types) {
                return Some(FlatParam::recursive_param(aggregate, recursive));
            }
            let (field_tys, passed) = flat_shape_with_opaque(table, aggregate, opaque_types)?;
            Some(FlatParam::aggregate(
                aggregate,
                field_tys,
                passed,
                ParamAccess::ByValue,
            ))
        }
        _ => None,
    }
}

pub(super) fn find_u32_type(table: &TypeTable) -> Option<TypeId> {
    table.iter().find_map(|descriptor| {
        matches!(
            descriptor.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        )
        .then_some(descriptor.id)
    })
}

/// A slice pointer that can travel as its JavaScript buffer, offset, and scalar length.
pub(super) fn slice_param_with_u32(
    func: &Func,
    table: &TypeTable,
    param: ValueId,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
    cached_u32: impl FnOnce() -> Option<TypeId>,
) -> Option<FlatParam> {
    if opaque_types.is_some_and(|set| set.contains(&ty) || set.contains(&table.peeled(ty))) {
        return None;
    }
    let desc = table.get(ty)?;
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        table.get(desc.js.peeled)?
    };
    let pointee = match &peeled_desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => *pointee,
        _ => return None,
    };
    let pointee_desc = table.get(pointee)?;
    let pointee_peeled = if pointee_desc.js.peeled == pointee {
        pointee_desc
    } else {
        table.get(pointee_desc.js.peeled)?
    };
    if !matches!(pointee_peeled.kind, TypeKind::Slice(elem) if !table.is_zst(elem)) {
        return None;
    }
    let usize_ty = func
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .find_map(|op| match op.kind {
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v,
                ..
            } if v == param => op.result.and_then(|result| func.ty(result)),
            _ => None,
        })
        .or_else(cached_u32)?;
    // The first type is an opaque physical buffer lane. It deliberately retains the slice's
    // stable type identity in JIR reporting; JavaScript lowering never treats it as a Rust
    // pointer value on its own.
    Some(FlatParam::slice(ty, vec![ty, usize_ty, usize_ty]))
}

/// The flat result shape of `ty`, or `None` when it must stay one materialized value.
#[cfg(test)]
pub(super) fn flat_result(table: &TypeTable, ty: TypeId) -> Option<FlatResult> {
    flat_result_with(table, ty, false)
}

/// The flat result shape of `ty`, optionally enabling [`SentinelResultShape`] under
/// `OptimizerMode::On` when `opts.chunks.is_empty()`.
#[cfg(test)]
pub(super) fn flat_result_with(
    table: &TypeTable,
    ty: TypeId,
    allow_sentinel: bool,
) -> Option<FlatResult> {
    flat_result_with_opaque(table, ty, allow_sentinel, None)
}

pub(super) fn flat_result_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    allow_sentinel: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<FlatResult> {
    let desc = table.get(ty)?;
    if is_i64_with_desc(table, desc) {
        return Some(FlatResult::i64_pair(ty));
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => {
            if allow_sentinel {
                if let Some(sentinel) = sentinel_result_shape_with_opaque(table, ty, opaque_types) {
                    return Some(FlatResult::sentinel_result(ty, sentinel));
                }
                if let Some(niche_product) =
                    niche_product_result_shape_with_opaque(table, ty, opaque_types)
                {
                    return Some(FlatResult::niche_product_result(ty, niche_product));
                }
            }
            let tagged = tagged_result_shape_with_opaque(table, ty, opaque_types)?;
            Some(FlatResult::tagged_result(ty, tagged))
        }
        TypeKind::Reference { .. } => slice_result_shape_with_opaque(table, ty, opaque_types),
        TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => {
            if let Some(recursive) = recursive_shape_with_opaque(table, ty, opaque_types) {
                return Some(FlatResult::recursive_result(ty, recursive));
            }
            let (field_tys, passed) = flat_shape_with_opaque(table, ty, opaque_types)?;
            let passed = NonEmptyFields::from_vec(passed)?;
            Some(FlatResult::aggregate(ty, field_tys, passed))
        }
        _ => None,
    }
}

/// Checks whether `ty` is an eligible two-variant payload-bearing enum for [`SentinelResultShape`].
///
/// Unlike [`tagged_shape`], this deliberately allows `descriptor.layout.needs_drop() == true`
/// because returning `Ok(v)` / `Err(e)` moves ownership without copying or cloning.
#[cfg(test)]
pub(crate) fn sentinel_result_shape(table: &TypeTable, ty: TypeId) -> Option<SentinelResultShape> {
    sentinel_result_shape_with_opaque(table, ty, None)
}

pub(crate) fn sentinel_result_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<SentinelResultShape> {
    if is_opaque_native_type(opaque_types, table, ty) {
        return None;
    }
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.unsized_tail().is_some()
        || !matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(
                        SpecializedEnumRepr::IntTag { fieldless: false }
                            | SpecializedEnumRepr::ErrBox { .. }
                    )
            )
        )
    {
        return None;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout,
                result_ok_variant,
                ..
            },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if variants.len() != 2 || tag_layout.is_untagged() {
        return None;
    }
    let single_non_zst = |variant_index: VariantIdx| -> Option<Option<(u32, TypeId)>> {
        let variant = variants.get(variant_index)?;
        if variant
            .fields
            .iter()
            .any(|f| crate::lower::js::value::is_uninhabited(table, f.ty))
        {
            return None;
        }
        let mut found = None;
        for (fi, field) in variant.fields.iter_enumerated() {
            table.field(ty, Some(variant_index), fi)?;
            if table.is_zst(field.ty) {
                continue;
            }
            if field.key == FieldKey::Transparent || found.is_some() {
                return None;
            }
            found = Some((fi.as_u32(), field.ty));
        }
        Some(found)
    };
    let f0 = single_non_zst(VariantIdx(0))?;
    let f1 = single_non_zst(VariantIdx(1))?;
    let (ok_variant, ok_raw, err_variant, err_field) = match result_ok_variant {
        Some(VariantIdx(0)) => (0, f0, 1, f1),
        Some(VariantIdx(1)) => (1, f1, 0, f0),
        _ if f0.is_some() && f1.is_none() => (0, f0, 1, None),
        _ if f1.is_some() && f0.is_none() => (1, f1, 0, None),
        _ => (0, f0, 1, f1),
    };
    let ok_payload = match ok_raw {
        None => SentinelOkPayload::Zst,
        Some((field, ok_ty)) => {
            if is_opaque_native_type(opaque_types, table, ok_ty) {
                SentinelOkPayload::Single { field, ty: ok_ty }
            } else if let Some(node) = niche_product_node(table, ok_ty, 0, opaque_types)
                .filter(|n| (2..=MAX_NICHE_PRODUCT_LANES).contains(&n.fields()))
            {
                SentinelOkPayload::Multi {
                    field,
                    payload: NichePayloadShape::Product(node),
                }
            } else if let Some(tagged) = niche_tagged_shape(table, ok_ty, opaque_types)
                .filter(|t| (2..=MAX_NICHE_PRODUCT_LANES).contains(&t.fields()))
            {
                SentinelOkPayload::Multi {
                    field,
                    payload: NichePayloadShape::Tagged(tagged),
                }
            } else {
                SentinelOkPayload::Single { field, ty: ok_ty }
            }
        }
    };
    Some(SentinelResultShape {
        ty,
        ok_variant,
        ok_payload,
        err_variant,
        err_field,
    })
}

/// Whether a leaf tagged consumer returns one scalar JavaScript value.
///
/// `flat_result == None` is not this test: it also means an unsupported aggregate such as
/// `ControlFlow`, which is precisely the tag-to-tag boundary this tranche must leave canonical.
pub(super) fn scalar_leaf_result(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table
            .get(table.peeled(ty))
            .map(|descriptor| &descriptor.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
                | TypeKind::Str
                | TypeKind::Never
        )
    ) || table.is_primitive_enum(ty)
        || matches!(
            table.enum_repr(ty),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_)
            ))
        )
}

/// Whether an operation in a tagged leaf stays inside scalar computation.
pub(super) fn scalar_leaf_op(table: &TypeTable, func: &Func, op: &Op) -> bool {
    let scalar_signature = |args: &[ValueId]| {
        args.iter().all(|argument| {
            func.ty(*argument)
                .is_some_and(|ty| scalar_leaf_result(table, ty))
        }) && op.result.is_none_or(|result| {
            func.ty(result)
                .is_some_and(|ty| table.is_zst(ty) || scalar_leaf_result(table, ty))
        })
    };
    match &op.kind {
        OpKind::Call {
            callee: RCallee::Direct { .. },
            args,
            semantic,
            ..
        } if !semantic.is_host() => scalar_signature(args),
        OpKind::Intrinsic { args, .. } => scalar_signature(args),
        OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_) => false,
        _ => true,
    }
}

/// Maximum physical lanes for [`NicheProductResultShape`].
const MAX_NICHE_PRODUCT_LANES: u32 = 8;

/// Checks whether `ty` is a two-variant `NullNiche`/`SentinelNiche` enum whose `Some` payload is
/// a multi-lane product (`2..=8` lanes: tuple, small struct, slice, slot ref) or a nested
/// small tagged enum (e.g. `Option<Result<char, u8>>`).
#[cfg(test)]
pub(crate) fn niche_product_result_shape(
    table: &TypeTable,
    ty: TypeId,
) -> Option<NicheProductResultShape> {
    niche_product_result_shape_with_opaque(table, ty, None)
}

pub(super) fn niche_product_result_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<NicheProductResultShape> {
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.unsized_tail().is_some()
    {
        return None;
    }
    let repr = table.enum_repr(ty)?;
    let (none_variant, some_variant, some_field) = repr.niche_variants()?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let none_v = variants.get(none_variant)?;
    if none_v
        .fields
        .iter()
        .any(|f| !table.is_zst(f.ty) || crate::lower::js::value::is_uninhabited(table, f.ty))
    {
        return None;
    }
    let some_v = variants.get(some_variant)?;
    let mut non_zst = None;
    for (fi, field) in some_v.fields.iter_enumerated() {
        if crate::lower::js::value::is_uninhabited(table, field.ty) {
            return None;
        }
        if table.is_zst(field.ty) {
            continue;
        }
        if field.key == FieldKey::Transparent || non_zst.is_some() {
            return None;
        }
        non_zst = Some((fi, field.ty));
    }
    let (found_field, some_ty) = non_zst?;
    if found_field != some_field {
        return None;
    }
    let payload = if let Some(node) = niche_product_node(table, some_ty, 0, opaque_types) {
        let lanes = node.fields();
        if !(2..=MAX_NICHE_PRODUCT_LANES).contains(&lanes) {
            return None;
        }
        NichePayloadShape::Product(node)
    } else {
        let tagged = niche_tagged_shape(table, some_ty, opaque_types)?;
        let lanes = tagged.fields();
        if !(2..=MAX_NICHE_PRODUCT_LANES).contains(&lanes) {
            return None;
        }
        NichePayloadShape::Tagged(tagged)
    };
    Some(NicheProductResultShape {
        ty,
        none_variant: none_variant.as_u32(),
        some_variant: some_variant.as_u32(),
        some_field: some_field.as_u32(),
        payload,
    })
}

/// Checks whether `ref_ty` is an immutable `PointerForm::Slot` shared reference `&T` whose
/// pointee `T` is `Freeze` (no `UnsafeCell` along any transparent chain), `Copy`, sized, non-ZST,
/// and never represented as JavaScript `null`/`undefined` (so it safely travels by value in 1 lane
/// and can also occupy the non-null payload of `Option<&T>`).
pub(super) fn by_value_ref_pointee_ok(
    table: &TypeTable,
    interns: Option<&Interns>,
    ref_ty: TypeId,
) -> Option<TypeId> {
    let outer = table.get(ref_ty)?;
    if outer.boundary() != PinnedBoundary::None
        || outer.js.transparent.is_some()
        || outer.js.pointer_form() != Some(PointerForm::Slot)
    {
        return None;
    }
    let TypeKind::Reference {
        mutable: false,
        pointee,
    } = outer.kind
    else {
        return None;
    };
    let mut cur = pointee;
    let mut leaf = None;
    for _ in 0..16 {
        let desc = table.get(cur)?;
        if desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.js.crosses_transparent_union
            || desc.abi() == NominalAbi::C
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
        {
            return None;
        }
        if let Some(interns) = interns {
            if is_unsafe_cell_descriptor(desc, interns) {
                return None;
            }
        } else if desc.js.transparent.is_some() {
            return None;
        }
        if let Some(inner) = desc.js.transparent {
            if inner.ty == cur {
                return None;
            }
            cur = inner.ty;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            if base == cur {
                return None;
            }
            cur = base;
            continue;
        }
        leaf = Some(desc);
        break;
    }
    let peeled = leaf?;
    if peeled.js.is_indirect || peeled.js.needs_clone {
        return None;
    }
    let ok_scalar = peeled.js.pointer_form().is_none() && is_flattenable_scalar(table, peeled.id);
    let ok_non_null_thin_ref = peeled.js.pointer_form() == Some(PointerForm::Thin)
        && matches!(peeled.kind, TypeKind::Reference { mutable: false, .. });
    (ok_scalar || ok_non_null_thin_ref).then_some(pointee)
}

/// Top-level identity-free shared `&T` flat-return shape.
pub(super) fn by_value_ref_result_shape(
    table: &TypeTable,
    interns: Option<&Interns>,
    ty: TypeId,
) -> Option<FlatResult> {
    by_value_ref_pointee_ok(table, interns, ty).map(|pointee| FlatResult::by_value_ref(ty, pointee))
}

/// Top-level identity-free `Option<&T>` (`NullNiche`) flat-return shape.
pub(super) fn by_value_opt_ref_result_shape(
    table: &TypeTable,
    interns: Option<&Interns>,
    ty: TypeId,
) -> Option<ByValueOptRefResultShape> {
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.unsized_tail().is_some()
    {
        return None;
    }
    let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    })) = table.enum_repr(ty)
    else {
        return None;
    };
    let some_field = 0u32;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let none_v = variants.get(none_variant)?;
    if none_v
        .fields
        .iter()
        .any(|f| !table.is_zst(f.ty) || crate::lower::js::value::is_uninhabited(table, f.ty))
    {
        return None;
    }
    let some_v = variants.get(some_variant)?;
    let mut non_zst = None;
    for (fi, field) in some_v.fields.iter().enumerate() {
        if crate::lower::js::value::is_uninhabited(table, field.ty) {
            return None;
        }
        if table.is_zst(field.ty) {
            continue;
        }
        if field.key == FieldKey::Transparent || non_zst.is_some() {
            return None;
        }
        non_zst = Some((fi as u32, field.ty));
    }
    let (found_field, ref_ty) = non_zst?;
    if found_field != some_field {
        return None;
    }
    let pointee = by_value_ref_pointee_ok(table, interns, ref_ty)?;
    Some(ByValueOptRefResultShape {
        ty,
        none_variant: none_variant.as_u32(),
        some_variant: some_variant.as_u32(),
        some_field,
        ref_ty,
        pointee,
    })
}

/// Top-level slice reference (`&[T]` / `&mut [T]`) flat-return shape.
pub(super) fn slice_result_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<FlatResult> {
    if opaque_types.is_some_and(|set| set.contains(&ty) || set.contains(&table.peeled(ty))) {
        return None;
    }
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.pointer_form() != Some(PointerForm::FatSlice)
    {
        return None;
    }
    let TypeKind::Reference { pointee, .. } = descriptor.kind else {
        return None;
    };
    if !matches!(
        table.get(table.peeled(pointee)).map(|d| &d.kind),
        Some(TypeKind::Slice(elem)) if !table.is_zst(*elem)
    ) {
        return None;
    }
    Some(FlatResult::slice_result(ty, false))
}

fn product_nodes_compatible(a: &ProductNode, b: &ProductNode) -> bool {
    match (a, b) {
        (ProductNode::Zst { .. }, ProductNode::Zst { .. }) => true,
        (ProductNode::Leaf { components: ca, .. }, ProductNode::Leaf { components: cb, .. }) => {
            ca == cb
        }
        (
            ProductNode::Product { ty: ta, fields: fa },
            ProductNode::Product { ty: tb, fields: fb },
        ) => {
            ta == tb
                && fa.len() == fb.len()
                && fa
                    .iter()
                    .zip(fb)
                    .all(|(x, y)| product_nodes_compatible(x, y))
        }
        _ => false,
    }
}

fn pack_tagged_lanes(lanes: &mut [TaggedLane], max_lanes: u32) -> Option<u32> {
    let mut payload_lanes = 0u32;
    for i in 0..lanes.len() {
        let width = lanes[i].node.fields();
        let mut offset = 0u32;
        loop {
            let conflict = lanes[..i].iter().any(|prev| {
                let prev_end = prev.slot_offset + prev.node.fields();
                let overlaps = offset < prev_end && prev.slot_offset < offset + width;
                overlaps
                    && prev
                        .present_variants
                        .iter()
                        .any(|v| lanes[i].present_variants.contains(v))
            });
            if !conflict {
                break;
            }
            offset += 1;
            if 1 + offset + width > max_lanes {
                return None;
            }
        }
        lanes[i].slot_offset = offset;
        payload_lanes = payload_lanes.max(offset + width);
        if 1 + payload_lanes > max_lanes {
            return None;
        }
    }
    Some(payload_lanes)
}

fn tagged_shape_inner(
    table: &TypeTable,
    ty: TypeId,
    allow_needs_drop: bool,
    allow_state: bool,
    max_variants: usize,
    max_lanes: u32,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<TaggedShape> {
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || (!allow_needs_drop && descriptor.layout.needs_drop())
        || descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.unsized_tail().is_some()
        || !matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            ) | Some(EnumRepr::Wire(WireEnumRepr::State))
                if allow_state
                    || !matches!(
                        table.enum_repr(ty),
                        Some(EnumRepr::Wire(WireEnumRepr::State))
                    )
        )
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if !(2..=max_variants).contains(&variants.len()) {
        return None;
    }

    let mut keyed: Vec<(FieldKey, TaggedLane)> = Vec::new();
    let mut fields = Vec::new();
    for (variant, vdesc) in variants.iter().enumerate() {
        for (field, fdesc) in vdesc.fields.iter().enumerate() {
            if crate::lower::js::value::is_uninhabited(table, fdesc.ty) {
                return None;
            }
            fields.push((variant as u32, field as u32));
            if table.is_zst(fdesc.ty) {
                continue;
            }
            if fdesc.key == FieldKey::Transparent {
                return None;
            }
            let node = if allow_needs_drop {
                niche_product_node(table, fdesc.ty, 1, opaque_types)?
            } else {
                product_node_with_opaque(table, fdesc.ty, 1, opaque_types)?
            };
            let node_may_hold_object =
                crate::lower::js::value::product_node_lane_may_hold_object(table, &node);
            if let Some((_, lane)) = keyed.iter_mut().find(|(key, _)| *key == fdesc.key) {
                if !product_nodes_compatible(&lane.node, &node) {
                    return None;
                }
                lane.merge_variant(variant as u32, node_may_hold_object);
                continue;
            }
            keyed.push((
                fdesc.key,
                TaggedLane::new(variant as u32, field as u32, node, node_may_hold_object),
            ));
        }
    }
    if keyed.is_empty() {
        return None;
    }
    let mut lanes: Vec<TaggedLane> = keyed.into_iter().map(|(_, lane)| lane).collect();
    let payload_lanes = pack_tagged_lanes(&mut lanes, max_lanes)?;
    Some(TaggedShape {
        ty,
        lanes,
        payload_lanes,
        fields,
    })
}

fn niche_tagged_shape(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<TaggedShape> {
    tagged_shape_inner(
        table,
        ty,
        true,
        false,
        4,
        MAX_NICHE_PRODUCT_LANES,
        opaque_types,
    )
}

/// The bounded tagged-product shape shared by `Option`, `Result`, and small 2..=6-variant enums.
#[cfg(test)]
pub(super) fn tagged_shape(table: &TypeTable, ty: TypeId) -> Option<TaggedShape> {
    tagged_shape_with_opaque(table, ty, None)
}

pub(super) fn tagged_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<TaggedShape> {
    const MAX_TAGGED_VARIANTS: usize = 6;
    const MAX_TAGGED_LANES: u32 = 12;
    tagged_shape_inner(
        table,
        ty,
        false,
        true,
        MAX_TAGGED_VARIANTS,
        MAX_TAGGED_LANES,
        opaque_types,
    )
}

/// Unboxed multi-lane enum return shape (`Result<T, E>`, `Option<Struct>`, `Poll<T>`, lexer
/// tokens) supporting up to 8 variants and `needs_drop` payloads (spill registers holding heap
/// objects are cleared to `undefined` after unpacking at the call site).
pub(super) fn tagged_result_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<TaggedShape> {
    const MAX_TAGGED_RESULT_VARIANTS: usize = 8;
    const MAX_TAGGED_LANES: u32 = 12;
    tagged_shape_inner(
        table,
        ty,
        true,
        true,
        MAX_TAGGED_RESULT_VARIANTS,
        MAX_TAGGED_LANES,
        opaque_types,
    )
}

fn niche_product_node(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<ProductNode> {
    if depth > MAX_RECURSIVE_DEPTH {
        let descriptor = table.get(ty)?;
        if !descriptor.layout.is_sized() || crate::lower::js::value::is_uninhabited(table, ty) {
            return None;
        }
        if descriptor.layout.is_zst() {
            return Some(ProductNode::Zst { ty });
        }
        return Some(ProductNode::Leaf {
            ty,
            components: vec![LaneComponent::Value],
        });
    }
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized() || crate::lower::js::value::is_uninhabited(table, ty) {
        return None;
    }
    if descriptor.layout.is_zst() {
        return Some(ProductNode::Zst { ty });
    }
    if let Some(pointer) = descriptor.js.pointer_form() {
        let components = match pointer {
            PointerForm::Thin | PointerForm::Str => vec![LaneComponent::Value],
            PointerForm::Slot => {
                let is_non_zst_ref = matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. }) if !table.is_zst(*pointee)
                );
                if is_non_zst_ref {
                    vec![LaneComponent::Buffer, LaneComponent::Offset]
                } else {
                    vec![LaneComponent::Value]
                }
            }
            PointerForm::FatSlice => {
                let is_zst_slice = matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                        if matches!(
                            table.get(table.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Slice(elem)) if table.is_zst(*elem)
                        )
                );
                if is_zst_slice
                    || opaque_types
                        .is_some_and(|set| set.contains(&ty) || set.contains(&table.peeled(ty)))
                {
                    vec![LaneComponent::Value]
                } else if descriptor.js.transparent.is_none()
                    && descriptor.boundary() == PinnedBoundary::None
                {
                    vec![
                        LaneComponent::Buffer,
                        LaneComponent::Offset,
                        LaneComponent::Length,
                    ]
                } else if depth > 0 {
                    vec![LaneComponent::Value]
                } else {
                    return None;
                }
            }
            PointerForm::FatDyn | PointerForm::FatTail => {
                if depth > 0 {
                    vec![LaneComponent::Value]
                } else {
                    return None;
                }
            }
        };
        return Some(ProductNode::Leaf { ty, components });
    }

    if matches!(
        descriptor.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::FnPtr { .. }
    ) || table.is_primitive_enum(ty)
        || matches!(
            table.enum_repr(ty),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_)
            ))
        )
    {
        return Some(ProductNode::Leaf {
            ty,
            components: vec![LaneComponent::Value],
        });
    }

    let can_expand_product = descriptor.abi() != NominalAbi::C
        && descriptor.boundary() == PinnedBoundary::None
        && !descriptor.candidate().is_special_repr()
        && descriptor.boundary_kind() == BoundaryKind::None
        && !is_opaque_native_type(opaque_types, table, ty)
        && descriptor.js.transparent.is_none()
        && descriptor.js.unsized_tail().is_none()
        && matches!(
            descriptor.kind,
            TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
        );

    if can_expand_product {
        let field_tys: Option<Vec<TypeId>> = match &descriptor.kind {
            TypeKind::Tuple(_)
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } => Some(descriptor.aggregate_fields().iter().map(|f| f.ty).collect()),
            TypeKind::Array { element, length } => {
                (*length <= MAX_RECURSIVE_FIELDS as u64).then(|| vec![*element; *length as usize])
            }
            TypeKind::Closure { upvars, .. } => Some(upvars.clone()),
            _ => None,
        };
        if let Some(field_tys) = field_tys {
            if !field_tys.is_empty()
                && field_tys.len() <= MAX_RECURSIVE_FIELDS
                && candidates::field_reads_resolve(table, ty, 0, field_tys.len())
            {
                if let Some(fields) = field_tys
                    .into_iter()
                    .map(|field| niche_product_node(table, field, depth + 1, opaque_types))
                    .collect::<Option<Vec<_>>>()
                {
                    let node = ProductNode::Product { ty, fields };
                    if node.fields() <= MAX_NICHE_PRODUCT_LANES {
                        return Some(node);
                    }
                }
            }
        }
    }

    // At depth >= 1, any remaining sized non-ZST Rust type (e.g. `String`, `Vec`, `Box`,
    // nested enum, `Drop` struct) travels as one opaque JS value lane.
    if depth > 0 {
        return Some(ProductNode::Leaf {
            ty,
            components: vec![LaneComponent::Value],
        });
    }
    None
}

const MAX_RECURSIVE_DEPTH: usize = 4;
const MAX_RECURSIVE_FIELDS: usize = 8;
const MAX_RECURSIVE_LANES: u32 = 12;

/// A nested fixed product worth expanding at the JavaScript ABI boundary.
#[cfg(test)]
pub(super) fn recursive_shape(table: &TypeTable, ty: TypeId) -> Option<RecursiveShape> {
    recursive_shape_with_opaque(table, ty, None)
}

pub(super) fn recursive_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<RecursiveShape> {
    // At depth 0, only expandable fixed products can form a `RecursiveShape`; bail before
    // `product_node_with_opaque` allocates leaf `Vec<LaneComponent>`s for scalars or pointers.
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.needs_drop()
        || descriptor.layout.is_zst()
        || descriptor.js.pointer_form().is_some()
        || !matches!(
            descriptor.kind,
            TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
        )
    {
        return None;
    }
    let root = product_node_with_opaque(table, ty, 0, opaque_types)?;
    let ProductNode::Product { fields, .. } = &root else {
        return None;
    };
    if root.fields() == 0
        || root.fields() > MAX_RECURSIVE_LANES
        || fields.iter().all(simple_product_field)
    {
        return None;
    }
    let semantic_fields = fields
        .iter()
        .enumerate()
        .filter_map(|(field, node)| (node.fields() > 0).then_some(field as u32))
        .collect();
    Some(RecursiveShape {
        ty,
        root,
        fields: semantic_fields,
    })
}

fn simple_product_field(node: &ProductNode) -> bool {
    match node {
        ProductNode::Zst { .. } => true,
        ProductNode::Leaf { components, .. } => components.as_slice() == [LaneComponent::Value],
        ProductNode::Product { .. } => false,
    }
}

/// The physical tree of one copyable semantic value.
#[cfg(test)]
pub(super) fn product_node(table: &TypeTable, ty: TypeId, depth: usize) -> Option<ProductNode> {
    product_node_with_opaque(table, ty, depth, None)
}

fn product_node_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<ProductNode> {
    if depth > MAX_RECURSIVE_DEPTH {
        return None;
    }
    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized() || descriptor.layout.needs_drop() {
        return None;
    }
    if descriptor.layout.is_zst() {
        return Some(ProductNode::Zst { ty });
    }

    if let Some(pointer) = descriptor.js.pointer_form() {
        let components = match pointer {
            PointerForm::Thin | PointerForm::Str => vec![LaneComponent::Value],
            PointerForm::Slot => {
                // Only Rust references (`&T` / `&mut T`) to non-ZST pointees are guaranteed to be
                // plain `{ buf, off }` slot records. Raw pointers and transparent wrappers may
                // carry bare integer addresses or scaled byte-view records (`sc`/`w`/`es`).
                let is_non_zst_ref = matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. }) if !table.is_zst(*pointee)
                );
                if is_non_zst_ref {
                    vec![LaneComponent::Buffer, LaneComponent::Offset]
                } else {
                    vec![LaneComponent::Value]
                }
            }
            PointerForm::FatSlice => {
                let is_zst_slice = matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                        if matches!(
                            table.get(table.peeled(*pointee)).map(|d| &d.kind),
                            Some(TypeKind::Slice(elem)) if table.is_zst(*elem)
                        )
                );
                if is_zst_slice
                    || opaque_types
                        .is_some_and(|set| set.contains(&ty) || set.contains(&table.peeled(ty)))
                {
                    vec![LaneComponent::Value]
                } else {
                    vec![
                        LaneComponent::Buffer,
                        LaneComponent::Offset,
                        LaneComponent::Length,
                    ]
                }
            }
            PointerForm::FatDyn | PointerForm::FatTail => return None,
        };
        return Some(ProductNode::Leaf { ty, components });
    }

    if matches!(
        descriptor.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::FnPtr { .. }
    ) || table.is_primitive_enum(ty)
        || matches!(
            table.enum_repr(ty),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_)
            ))
        )
    {
        return Some(ProductNode::Leaf {
            ty,
            components: vec![LaneComponent::Value],
        });
    }

    if descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.candidate().is_special_repr()
        || descriptor.boundary_kind() != BoundaryKind::None
        || is_opaque_native_type(opaque_types, table, ty)
        || descriptor.js.unsized_tail().is_some()
    {
        return None;
    }
    if descriptor.js.transparent.is_some() {
        // At `depth > 0`, allow transparent single-value direct scalar newtypes (e.g.
        // `struct MatchId(u32)` inside `struct ContentMatch<'a> { schema: &'a Rc<Schema>, id: MatchId }`)
        // to ride as a single `LaneComponent::Value` leaf so the enclosing product flattens.
        if depth > 0
            && !descriptor.js.is_indirect
            && !descriptor.js.needs_clone
            && !descriptor.js.crosses_transparent_union
        {
            let peeled = table.peeled(ty);
            if let Some(peeled_desc) = table.get(peeled) {
                if peeled_desc.layout.is_sized()
                    && !peeled_desc.layout.is_zst()
                    && !peeled_desc.layout.needs_drop()
                    && !peeled_desc.js.is_indirect
                    && !peeled_desc.js.needs_clone
                    && peeled_desc.js.pointer_form().is_none()
                    && (matches!(
                        peeled_desc.kind,
                        TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Integer { .. }
                            | TypeKind::Float(_)
                            | TypeKind::Str
                            | TypeKind::FnPtr { .. }
                    ) || table.is_primitive_enum(peeled)
                        || matches!(
                            table.enum_repr(peeled),
                            Some(EnumRepr::Specialized(
                                SpecializedEnumRepr::ZeroNicheU32 { .. }
                                    | SpecializedEnumRepr::TaggedInt(_)
                            ))
                        ))
                {
                    return Some(ProductNode::Leaf {
                        ty,
                        components: vec![LaneComponent::Value],
                    });
                }
            }
        }
        return None;
    }
    if !matches!(
        descriptor.kind,
        TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
    ) {
        return None;
    }
    let field_tys = candidates::variant_shape(table, ty, 0)?;
    if field_tys.len() > MAX_RECURSIVE_FIELDS {
        return None;
    }
    let fields = field_tys
        .into_iter()
        .map(|field| product_node_with_opaque(table, field, depth + 1, opaque_types))
        .collect::<Option<Vec<_>>>()?;
    let node = ProductNode::Product { ty, fields };
    (node.fields() <= MAX_RECURSIVE_LANES).then_some(node)
}

const MAX_CLOSURE_FLAT_DEPTH: usize = 3;
const MAX_CLOSURE_FLAT_LANES: usize = 8;

fn is_freeze_flattenable_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.js.transparent.is_none() && is_flattenable_scalar(table, ty)
}

fn build_closure_node(
    table: &TypeTable,
    ty: TypeId,
    depth: usize,
    opaque_types: Option<&BTreeSet<TypeId>>,
    lanes: &mut Vec<TypeId>,
    has_nested_or_scalar_ref: &mut bool,
) -> Option<ClosureNode> {
    let desc = table.get(ty)?;
    if !desc.layout.is_sized() || desc.layout.needs_drop() {
        return None;
    }
    if desc.layout.is_zst() {
        return Some(ClosureNode::Zst { ty });
    }
    let (inner_ty, by_ref) = match (&desc.kind, desc.boundary(), desc.js.transparent) {
        (TypeKind::Reference { pointee, mutable }, PinnedBoundary::None, None) => {
            (*pointee, Some((ty, *mutable)))
        }
        _ => (ty, None),
    };
    if let Some((ref_ty, false)) = by_ref {
        if desc.js.pointer_form() == Some(PointerForm::Slot)
            && is_freeze_flattenable_scalar(table, inner_ty)
        {
            if lanes.len() >= MAX_CLOSURE_FLAT_LANES {
                return None;
            }
            lanes.push(inner_ty);
            *has_nested_or_scalar_ref = true;
            return Some(ClosureNode::ScalarRef {
                ref_ty,
                pointee_ty: inner_ty,
            });
        }
    }
    let inner_desc = table.get(inner_ty)?;
    if depth < MAX_CLOSURE_FLAT_DEPTH
        && matches!(inner_desc.kind, TypeKind::Closure { .. })
        && inner_desc.layout.is_sized()
        && !inner_desc.layout.is_zst()
        && !inner_desc.layout.needs_drop()
        && inner_desc.abi() != NominalAbi::C
        && inner_desc.boundary() == PinnedBoundary::None
        && !inner_desc.candidate().is_special_repr()
        && inner_desc.boundary_kind() == BoundaryKind::None
        && inner_desc.js.transparent.is_none()
        && inner_desc.js.unsized_tail().is_none()
        && !is_opaque_native_type(opaque_types, table, inner_ty)
        && (by_ref.is_none() || inner_desc.js.is_indirect)
    {
        let upvar_tys = candidates::variant_shape(table, inner_ty, 0)?;
        if upvar_tys.len() <= MAX_CLOSURE_FLAT_LANES
            && candidates::field_reads_resolve(table, inner_ty, 0, upvar_tys.len())
        {
            if depth > 0 {
                *has_nested_or_scalar_ref = true;
            }
            let mut upvars = Vec::with_capacity(upvar_tys.len());
            for upvar_ty in upvar_tys {
                let child = build_closure_node(
                    table,
                    upvar_ty,
                    depth + 1,
                    opaque_types,
                    lanes,
                    has_nested_or_scalar_ref,
                )?;
                upvars.push(child);
            }
            return Some(ClosureNode::Closure {
                ty: inner_ty,
                by_ref,
                upvars,
            });
        }
    }
    // Depth 0 must be a Closure root.
    if depth == 0 {
        return None;
    }
    if desc.js.needs_clone || lanes.len() >= MAX_CLOSURE_FLAT_LANES {
        return None;
    }
    lanes.push(ty);
    Some(ClosureNode::Value { ty })
}

fn closure_flat_i64_lane_mask(table: &TypeTable, lanes: &[TypeId]) -> u64 {
    let mut mask = 0u64;
    let mut js_lanes = lanes.len();
    for (idx, &lane_ty) in lanes.iter().enumerate().take(64) {
        if js_lanes < MAX_CLOSURE_FLAT_LANES && crate::lower::js::i64_pair::is_i64(table, lane_ty) {
            mask |= 1u64 << idx;
            js_lanes += 1;
        }
    }
    mask
}

/// Builds a recursive read-only `ClosureFlat` capture tree for a `Closure`, `&Closure`, or
/// `&mut Closure` parameter when it contains at least one nested `Closure` (depth `<= 3`) or
/// immutable `Freeze` `&Scalar` capture.
pub(super) fn closure_flat_shape_with_opaque(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<(ClosureNode, Vec<TypeId>)> {
    let mut lanes = Vec::new();
    let mut has_nested_or_scalar_ref = false;
    let node = build_closure_node(
        table,
        ty,
        0,
        opaque_types,
        &mut lanes,
        &mut has_nested_or_scalar_ref,
    )?;
    if !has_nested_or_scalar_ref || lanes.is_empty() || lanes.len() > MAX_CLOSURE_FLAT_LANES {
        return None;
    }
    Some((node, lanes))
}

/// Fallback flat parameter shape for a `Closure` when strict read-only `ClosureFlat` auditing
/// rejects it (falls back to 1-level `Aggregate` or `Recursive` if valid).
pub(super) fn flat_param_fallback_without_closure_flat(
    table: &TypeTable,
    ty: TypeId,
    written: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<FlatParam> {
    let unpeeled_desc = table.get(ty)?;
    let (aggregate, by_ref, mutable) = match (
        &unpeeled_desc.kind,
        unpeeled_desc.boundary(),
        unpeeled_desc.js.transparent,
    ) {
        (TypeKind::Reference { pointee, mutable }, PinnedBoundary::None, None) => {
            (*pointee, true, *mutable)
        }
        _ => (ty, false, false),
    };
    if by_ref {
        let agg_desc = table.get(aggregate)?;
        if !agg_desc.js.is_indirect || !matches!(agg_desc.kind, TypeKind::Closure { .. }) {
            return None;
        }
        let (field_tys, passed) = flat_shape_with_opaque(table, aggregate, opaque_types)?;
        let access = if mutable {
            ParamAccess::MutRef {
                written_mask: if written {
                    ParamAccess::all_written_mask(&passed)
                } else {
                    0
                },
            }
        } else {
            ParamAccess::SharedRef
        };
        return Some(FlatParam::aggregate(aggregate, field_tys, passed, access));
    }
    if !matches!(unpeeled_desc.kind, TypeKind::Closure { .. }) {
        return None;
    }
    if let Some(recursive) = recursive_shape_with_opaque(table, aggregate, opaque_types) {
        return Some(FlatParam::recursive_param(aggregate, recursive));
    }
    let (field_tys, passed) = flat_shape_with_opaque(table, aggregate, opaque_types)?;
    Some(FlatParam::aggregate(
        aggregate,
        field_tys,
        passed,
        ParamAccess::ByValue,
    ))
}

/// Declaration-order fields and the non-zero-sized lanes of a fixed aggregate shape.
fn flat_shape_with_opaque(
    table: &TypeTable,
    aggregate: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> Option<(Vec<TypeId>, Vec<u32>)> {
    if is_opaque_native_type(opaque_types, table, aggregate) {
        return None;
    }
    if !matches!(
        table.get(aggregate).map(|d| &d.kind),
        Some(TypeKind::Tuple(_) | TypeKind::Array { .. } | TypeKind::Closure { .. })
            | Some(TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            })
    ) {
        return None;
    }
    let shape = candidates::scalar_shape(table, aggregate)?;
    if !shape.survives_copy {
        return None;
    }
    let field_tys = shape.fields;
    if !candidates::field_reads_resolve(table, aggregate, 0, field_tys.len()) {
        return None;
    }
    let passed: Vec<u32> = (0..field_tys.len() as u32)
        .filter(|field| !table.is_zst(field_tys[*field as usize]))
        .collect();
    if passed.is_empty() {
        return None;
    }
    Some((field_tys, passed))
}

/// The reference type of `(pointee, mutable)` this program has, if any.
fn reference_ty(table: &TypeTable, pointee: TypeId, mutable: bool) -> Option<TypeId> {
    let mut fallback = None;
    for descriptor in table.iter() {
        if let TypeKind::Reference {
            pointee: p,
            mutable: m,
        } = descriptor.kind
        {
            if p == pointee {
                if m == mutable {
                    return Some(descriptor.id);
                }
                if fallback.is_none() {
                    fallback = Some(descriptor.id);
                }
            }
        }
    }
    fallback
}

/// The type to give the view a copy-back stores through.
pub(super) fn store_view_ty(table: &TypeTable, field: TypeId) -> Option<TypeId> {
    reference_ty(table, field, true).or_else(|| {
        match table.get(table.peeled(field)).map(|d| &d.kind) {
            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. }) => None,
            _ => Some(field),
        }
    })
}

/// Fast O(1) predicate equivalent to `store_view_ty(table, field).is_some()`.
///
/// Non-pointer/non-reference fields always fall back to `Some(field)` without scanning
/// `table.iter()`. For reference/raw-pointer fields, checks the lazily built
/// `ref_pointees` set (all `pointee`s with any `TypeKind::Reference` in `table`).
pub(super) fn has_store_view_ty<'a>(
    table: &'a TypeTable,
    field: TypeId,
    ref_pointees: impl FnOnce() -> &'a LookupSet<TypeId>,
) -> bool {
    let peeled = table.peeled(field);
    if !matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    ) {
        return true;
    }
    ref_pointees().contains(&field)
}

/// Collects every `pointee` that has at least one `TypeKind::Reference` descriptor in `table`.
pub(super) fn build_ref_pointees(table: &TypeTable) -> LookupSet<TypeId> {
    let mut set = LookupSet::new();
    for descriptor in table.iter() {
        if let TypeKind::Reference { pointee, .. } = descriptor.kind {
            set.insert(pointee);
        }
    }
    set
}

/// Whether `types` spells the same fields the plan chose, and (when `check_copy_back` is true)
/// has a type for every view the copy-back needs.
#[cfg(test)]
pub(super) fn shape_agrees(types: &TypeTable, shape: &FlatParam, check_copy_back: bool) -> bool {
    shape_agrees_with_opaque(types, shape, check_copy_back, None)
}

#[cfg(test)]
pub(super) fn shape_agrees_with_opaque(
    types: &TypeTable,
    shape: &FlatParam,
    check_copy_back: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> bool {
    let mut cached_refs: Option<LookupSet<TypeId>> = None;
    shape_agrees_with_ref_check(
        types,
        shape,
        check_copy_back,
        opaque_types,
        false,
        |field| {
            let peeled = types.peeled(field);
            if !matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
            ) {
                return true;
            }
            cached_refs
                .get_or_insert_with(|| build_ref_pointees(types))
                .contains(&field)
        },
    )
}

pub(super) fn shape_agrees_with_ref_check(
    types: &TypeTable,
    shape: &FlatParam,
    check_copy_back: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    same_table_as_callee: bool,
    mut check_store_view: impl FnMut(TypeId) -> bool,
) -> bool {
    if same_table_as_callee {
        // Every non-copy-back shape invariant was already established when constructing `shape`
        // from this identical `TypeTable`; only `store_view_ty` copy-back availability remains.
        return match &shape.kind {
            FlatParamKind::Aggregate {
                field_tys,
                passed,
                access,
            } if check_copy_back => passed.iter().all(|&field| {
                !access.field_written(field) || check_store_view(field_tys[field as usize])
            }),
            _ => true,
        };
    }
    match &shape.kind {
        FlatParamKind::I64Pair => crate::lower::js::i64_pair::is_i64(types, shape.ty),
        FlatParamKind::Slice { field_tys, .. } => {
            types.get(shape.ty).is_some()
                && field_tys[1..].iter().all(|ty| types.get(*ty).is_some())
        }
        FlatParamKind::ByteStr { usize_ty, .. } => {
            types.get(shape.ty).is_some() && types.get(*usize_ty).is_some()
        }
        FlatParamKind::ScalarRef { .. } => is_flattenable_scalar(types, shape.ty),
        FlatParamKind::DirectRef { .. } => is_flattenable_direct_ref(types, shape.ty, opaque_types),
        FlatParamKind::OptDirectRef(opt_shape) => {
            opt_direct_ref_shape_matches(types, shape.ty, opt_shape, opaque_types)
        }
        FlatParamKind::MutEnum { field_tys, .. } => {
            mut_enum_shape(None, types, shape.ty, Some(field_tys)).is_some()
        }
        FlatParamKind::Tagged(tagged) => {
            tagged_shape_with_opaque(types, shape.ty, opaque_types).as_ref() == Some(tagged)
        }
        FlatParamKind::Recursive(recursive) => {
            recursive_shape_with_opaque(types, shape.ty, opaque_types).as_ref() == Some(recursive)
        }
        FlatParamKind::ClosureFlat {
            node,
            lanes,
            i64_pair_lanes,
        } => closure_flat_shape_with_opaque(types, node.outer_ty(), opaque_types).is_some_and(
            |(other_node, other_lanes)| {
                other_node == *node
                    && other_lanes == *lanes
                    && (0..other_lanes.len().min(64)).all(|idx| {
                        (*i64_pair_lanes & (1u64 << idx)) == 0
                            || crate::lower::js::i64_pair::is_i64(types, other_lanes[idx])
                    })
            },
        ),
        FlatParamKind::Aggregate {
            field_tys,
            passed,
            access,
        } => {
            !is_opaque_native_type(opaque_types, types, shape.ty)
                && candidates::scalar_shape(types, shape.ty).is_some_and(|s| s.fields == *field_tys)
                && candidates::field_reads_resolve(types, shape.ty, 0, field_tys.len())
                && (!check_copy_back
                    || passed.iter().all(|&field| {
                        !access.field_written(field) || check_store_view(field_tys[field as usize])
                    }))
        }
    }
}

/// Whether `types` spells the same fields the plan chose, and has a type for every view the
/// copy-back needs.
#[cfg(test)]
pub(super) fn shapes_agree(types: &TypeTable, shapes: &[Option<FlatParam>]) -> bool {
    shapes
        .iter()
        .flatten()
        .all(|shape| shape_agrees(types, shape, true))
}

/// Whether `ty` is a non-ZST, sized direct single-JS-value pointee eligible for non-reassigned
/// `DirectRef` (`&T` / `&mut T` with `PointerForm::Slot`) parameter flattening:
/// 1. A committed `rc_direct` `Rc<U, Global>` / `Arc<U, Global>` (`!is_indirect(ty)` and present
///    in `opaque_types` from `plan::rc_cell`), OR
/// 2. A bare thin JS object reference (`&U` / `&mut U` with `PointerForm::Thin`, sized indirect
///    pointee `U`, non-Drop), such as `&Row` inside `&&Row`.
pub(super) fn is_flattenable_direct_ref(
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> bool {
    let Some(outer) = table.get(ty) else {
        return false;
    };
    if !outer.layout.is_sized()
        || outer.layout.is_zst()
        || outer.js.crosses_transparent_union
        || outer.boundary() != PinnedBoundary::None
        || outer.abi() == NominalAbi::C
        || outer.js.is_indirect
    {
        return false;
    }
    if let Some(rc_ty) = find_direct_rc_ty(table, ty) {
        if is_opaque_native_type(opaque_types, table, ty)
            || opaque_types.is_some_and(|set| set.contains(&rc_ty))
        {
            return true;
        }
    }
    is_thin_indirect_ref_ty(table, ty)
}

/// Resolves `ty` (or a chain of `#[repr(transparent)]` newtypes wrapping it) to the underlying
/// direct-represented (`!is_indirect`) `Rc<U, Global>` / `Arc<U, Global>` `TypeId`.
///
/// Stops as soon as `Rc`/`Arc` is reached so an `Rc` whose own transparent field peels further to
/// internal `NonNull`/`*const` is never misclassified as a raw pointer.
pub(super) fn find_direct_rc_ty(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let desc = table.get(ty)?;
        if desc.js.is_indirect
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.js.crosses_transparent_union
            || desc.boundary() != PinnedBoundary::None
            || desc.abi() == NominalAbi::C
        {
            return None;
        }
        if desc.abi() == NominalAbi::Rust
            && desc.allocator() == mires_object::jir::types::AllocatorIdentity::Global
            && matches!(
                desc.candidate(),
                mires_object::jir::types::RepresentationCandidate::Rc
                    | mires_object::jir::types::RepresentationCandidate::Arc
            )
        {
            return Some(ty);
        }
        let next = desc.js.transparent?.ty;
        if next == ty {
            return None;
        }
        ty = next;
    }
    None
}

/// Whether `ty` is a direct-represented (`!is_indirect`) `Rc<U, Global>` / `Arc<U, Global>`
/// (including `#[repr(transparent)]` newtypes around one).
pub(super) fn is_direct_rc_ty(table: &TypeTable, ty: TypeId) -> bool {
    find_direct_rc_ty(table, ty).is_some()
}

/// Key indexing `NullNiche` 2-variant owned option enums (`Option<T>`) in one [`TypeTable`] so
/// `Option<&T>` -> `Option<T>` lookup runs in O(1) per parameter.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct OptDirectOwnedKey {
    pointee_ty: TypeId,
    none_variant: u32,
    some_variant: u32,
    none_discr: i128,
    some_discr: i128,
}

pub(super) type OptDirectOwnedMap = LookupMap<OptDirectOwnedKey, (TypeId, u32)>;

fn inspect_null_niche_option(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(u32, u32, i128, i128, u32, TypeId)> {
    let desc = table.get(ty)?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.js.is_indirect
        || desc.js.needs_clone
        || desc.js.crosses_transparent_union
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.js.transparent.is_some()
        || desc.js.unsized_tail().is_some()
    {
        return None;
    }
    let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    })) = table.enum_repr(ty)
    else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let none_v = variants.get(none_variant)?;
    if !none_v.fields.is_empty() {
        return None;
    }
    let some_v = variants.get(some_variant)?;
    if some_v.fields.len() != 1 {
        return None;
    }
    let field = &some_v.fields[mires_object::jir::types::FieldIdx(0)];
    if field.key == FieldKey::Transparent
        || table.is_zst(field.ty)
        || crate::lower::js::value::is_uninhabited(table, field.ty)
    {
        return None;
    }
    Some((
        none_variant.as_u32(),
        some_variant.as_u32(),
        none_v.logical_discr,
        some_v.logical_discr,
        0,
        field.ty,
    ))
}

/// Builds a per-[`TypeTable`] map from `(pointee_ty, variant indices, logical discriminants)` to
/// an owned `NullNiche` `Option<T>` type id and payload field index.
pub(super) fn build_opt_direct_owned_map(table: &TypeTable) -> OptDirectOwnedMap {
    let mut map = OptDirectOwnedMap::new();
    for desc in table.iter() {
        let Some((none_v, some_v, none_d, some_d, some_f, payload_ty)) =
            inspect_null_niche_option(table, desc.id)
        else {
            continue;
        };
        let key = OptDirectOwnedKey {
            pointee_ty: payload_ty,
            none_variant: none_v,
            some_variant: some_v,
            none_discr: none_d,
            some_discr: some_d,
        };
        map.entry(key).or_insert((desc.id, some_f));
    }
    map
}

/// Discovers an [`OptDirectRefShape`] for an `Option<&T>` (`NullNiche`) parameter where `&T` is an
/// immutable `PointerForm::Slot` reference to a [`is_flattenable_direct_ref`] pointee `T` and a
/// matching owned `NullNiche` `Option<T>` exists in `table`.
pub(super) fn opt_direct_ref_shape_with_opaque(
    func: Option<&Func>,
    table: &TypeTable,
    ty: TypeId,
    opaque_types: Option<&BTreeSet<TypeId>>,
    opt_owned_map: Option<&OptDirectOwnedMap>,
) -> Option<OptDirectRefShape> {
    let (none_variant, some_variant, none_discr, some_discr, some_field, ref_ty) =
        inspect_null_niche_option(table, ty)?;
    let ref_desc = table.get(ref_ty)?;
    if ref_desc.boundary() != PinnedBoundary::None
        || ref_desc.js.transparent.is_some()
        || ref_desc.js.pointer_form() != Some(PointerForm::Slot)
    {
        return None;
    }
    let TypeKind::Reference {
        pointee: pointee_ty,
        mutable: false,
    } = ref_desc.kind
    else {
        return None;
    };
    if !is_flattenable_direct_ref(table, pointee_ty, opaque_types) {
        return None;
    }
    let key = OptDirectOwnedKey {
        pointee_ty,
        none_variant,
        some_variant,
        none_discr,
        some_discr,
    };
    let (opt_owned_ty, owned_some_field) = match opt_owned_map {
        Some(map) => *map.get(&key)?,
        None => table.iter().find_map(|desc| {
            let (nv, sv, nd, sd, sf, payload_ty) = inspect_null_niche_option(table, desc.id)?;
            (payload_ty == pointee_ty
                && nv == none_variant
                && sv == some_variant
                && nd == none_discr
                && sd == some_discr)
                .then_some((desc.id, sf))
        })?,
    };
    let discr_variants = [
        MutEnumVariant {
            logical_discr: none_discr,
            field_tys: Vec::new(),
        },
        MutEnumVariant {
            logical_discr: some_discr,
            field_tys: Vec::new(),
        },
    ];
    let (discr_ty, discr_width) = enum_discr_type(func, table, ty, &discr_variants)?;
    Some(OptDirectRefShape {
        opt_owned_ty,
        pointee_ty,
        ref_ty,
        discr_ty,
        discr_width,
        none_variant,
        some_variant,
        none_discr: discr_width.truncate(none_discr as u128),
        some_field,
        owned_none_variant: none_variant,
        owned_some_variant: some_variant,
        owned_some_field,
    })
}

/// Verifies in O(1) that `table` agrees on both `ty` (`Option<&T>`) and `shape.opt_owned_ty`
/// (`Option<T>`).
pub(super) fn opt_direct_ref_shape_matches(
    table: &TypeTable,
    ty: TypeId,
    shape: &OptDirectRefShape,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> bool {
    let Some((nv, sv, nd, sd, sf, ref_ty)) = inspect_null_niche_option(table, ty) else {
        return false;
    };
    if nv != shape.none_variant
        || sv != shape.some_variant
        || sf != shape.some_field
        || ref_ty != shape.ref_ty
    {
        return false;
    }
    let Some(ref_desc) = table.get(ref_ty) else {
        return false;
    };
    if ref_desc.boundary() != PinnedBoundary::None
        || ref_desc.js.transparent.is_some()
        || ref_desc.js.pointer_form() != Some(PointerForm::Slot)
        || !matches!(
            ref_desc.kind,
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if pointee == shape.pointee_ty
        )
        || !is_flattenable_direct_ref(table, shape.pointee_ty, opaque_types)
    {
        return false;
    }
    let Some((onv, osv, ond, osd, osf, owned_payload)) =
        inspect_null_niche_option(table, shape.opt_owned_ty)
    else {
        return false;
    };
    if onv != shape.owned_none_variant
        || osv != shape.owned_some_variant
        || osf != shape.owned_some_field
        || ond != nd
        || osd != sd
        || owned_payload != shape.pointee_ty
    {
        return false;
    }
    let discr_variants = [
        MutEnumVariant {
            logical_discr: nd,
            field_tys: Vec::new(),
        },
        MutEnumVariant {
            logical_discr: sd,
            field_tys: Vec::new(),
        },
    ];
    fits_discr_ty(table, shape.discr_ty, &discr_variants) == Some(shape.discr_width)
        && shape.discr_width.truncate(nd as u128) == shape.none_discr
}

/// Whether `ty` is a non-Drop `PointerForm::Thin` reference (`&U` / `&mut U`) to a sized indirect
/// JS object `U` (so `&ty` / `&mut ty` has `PointerForm::Slot`).
pub(super) fn is_thin_indirect_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(outer) = table.get(ty) else {
        return false;
    };
    if !outer.layout.is_sized()
        || outer.layout.is_zst()
        || outer.layout.needs_drop()
        || outer.js.crosses_transparent_union
        || outer.boundary() != PinnedBoundary::None
        || outer.abi() == NominalAbi::C
        || outer.js.is_indirect
        || outer.js.needs_clone
    {
        return false;
    }
    let Some(peeled) = table.get(table.peeled(ty)) else {
        return false;
    };
    peeled.js.pointer_form() == Some(PointerForm::Thin)
        && !peeled.js.is_indirect
        && !peeled.js.needs_clone
        && !peeled.layout.needs_drop()
        && matches!(
            peeled.kind,
            TypeKind::Reference { pointee, .. }
                if table
                    .get(pointee)
                    .is_some_and(|pd| pd.layout.is_sized() && pd.js.is_indirect)
        )
}

/// Whether `ty` is a non-ZST `Copy` 1-lane scalar eligible for `&Scalar` / `&mut Scalar`
/// flattening (`Bool`, `Char`, `Integer { bits <= 32 }`, `Float`, `is_primitive_enum`).
pub(super) fn is_flattenable_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let Some(outer) = table.get(ty) else {
        return false;
    };
    if !outer.layout.is_sized()
        || outer.layout.is_zst()
        || outer.layout.needs_drop()
        || outer.js.crosses_transparent_union
        || outer.boundary() != PinnedBoundary::None
        || outer.abi() == NominalAbi::C
    {
        return false;
    }
    let Some(peeled) = table.get(table.peeled(ty)) else {
        return false;
    };
    if !peeled.layout.is_sized()
        || peeled.layout.is_zst()
        || peeled.layout.needs_drop()
        || peeled.js.is_indirect
        || peeled.js.needs_clone
        || peeled.js.pointer_form().is_some()
    {
        return false;
    }
    matches!(
        peeled.kind,
        TypeKind::Bool | TypeKind::Char | TypeKind::Float(_)
    ) || matches!(
        peeled.kind,
        TypeKind::Integer {
            width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
            ..
        }
    ) || table.is_primitive_enum(peeled.id)
        || matches!(
            table.enum_repr(peeled.id),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_)
            ))
        )
}

fn has_pattern_type(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..16 {
        let Some(desc) = table.get(cur) else {
            return true;
        };
        if matches!(desc.kind, TypeKind::Pattern(_)) {
            return true;
        }
        if let Some(inner) = desc.js.transparent {
            cur = inner.ty;
            continue;
        }
        return false;
    }
    true
}

#[derive(Clone, Debug)]
pub(super) struct MutEnumVariant {
    pub(super) logical_discr: i128,
    pub(super) field_tys: Vec<TypeId>,
}

#[derive(Clone, Debug)]
pub(super) struct MutEnumShape {
    pub(super) ty: TypeId,
    pub(super) discr_ty: TypeId,
    pub(super) discr_width: IntWidth,
    pub(super) variants: Vec<MutEnumVariant>,
    pub(super) payload_tys: Vec<TypeId>,
}

pub(super) fn mut_enum_shape(
    func: Option<&Func>,
    table: &TypeTable,
    ty: TypeId,
    expected_field_tys: Option<&[TypeId]>,
) -> Option<MutEnumShape> {
    const MAX_MUT_ENUM_VARIANTS: usize = 4;
    const MAX_MUT_ENUM_PAYLOADS: usize = 8;

    let descriptor = table.get(ty)?;
    if !descriptor.layout.is_sized()
        || descriptor.layout.is_zst()
        || descriptor.layout.needs_drop()
        || descriptor.abi() == NominalAbi::C
        || descriptor.boundary() != PinnedBoundary::None
        || descriptor.js.transparent.is_some()
        || descriptor.js.unsized_tail().is_some()
        || !table.is_indirect(ty)
        || !matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
            )
        )
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &descriptor.kind
    else {
        return None;
    };
    if !(2..=MAX_MUT_ENUM_VARIANTS).contains(&variants.len()) {
        return None;
    }

    let mut payload_tys = Vec::new();
    let mut out_variants = Vec::with_capacity(variants.len());
    for (variant_index, variant) in variants.iter().enumerate() {
        if !candidates::field_reads_resolve(table, ty, variant_index as u32, variant.fields.len()) {
            return None;
        }
        let mut field_tys = Vec::with_capacity(variant.fields.len());
        for field in &variant.fields {
            field_tys.push(field.ty);
            if table.is_zst(field.ty) {
                continue;
            }
            if !is_flattenable_scalar(table, field.ty)
                || has_pattern_type(table, field.ty)
                || default_const_tree(table, field.ty).is_none()
            {
                return None;
            }
            payload_tys.push(field.ty);
            if payload_tys.len() > MAX_MUT_ENUM_PAYLOADS {
                return None;
            }
        }
        out_variants.push(MutEnumVariant {
            logical_discr: variant.logical_discr,
            field_tys,
        });
    }
    if payload_tys.is_empty() {
        return None;
    }

    let (discr_ty, discr_width) = if let Some(expected) = expected_field_tys {
        let (&discr_ty, rest) = expected.split_first()?;
        if rest != payload_tys.as_slice() {
            return None;
        }
        let width = fits_discr_ty(table, discr_ty, &out_variants)?;
        (discr_ty, width)
    } else {
        enum_discr_type(func, table, ty, &out_variants)?
    };

    Some(MutEnumShape {
        ty,
        discr_ty,
        discr_width,
        variants: out_variants,
        payload_tys,
    })
}

fn fits_int(value: i128, signed: bool, bits: u32) -> bool {
    if bits == 0 {
        return false;
    }
    if signed {
        bits >= 128 || {
            let bound = 1i128 << (bits - 1);
            value >= -bound && value < bound
        }
    } else {
        value >= 0 && (bits >= 128 || (value as u128) < (1u128 << bits))
    }
}

fn fits_discr_ty(table: &TypeTable, ty: TypeId, variants: &[MutEnumVariant]) -> Option<IntWidth> {
    let int = table.get(table.peeled(ty))?.js.int()?;
    if int.bits() > 32 {
        return None;
    }
    variants
        .iter()
        .all(|v| fits_int(v.logical_discr, int.signed, int.bits()))
        .then_some(int.width)
}

fn enum_discr_type(
    func: Option<&Func>,
    table: &TypeTable,
    enum_ty: TypeId,
    variants: &[MutEnumVariant],
) -> Option<(TypeId, IntWidth)> {
    if let Some(func) = func {
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Discriminant(v) = op.kind {
                    if func.values.get(v).is_some_and(|d| d.ty == enum_ty) {
                        if let Some(res) = op.result {
                            let res_ty = func.values[res].ty;
                            if let Some(width) = fits_discr_ty(table, res_ty, variants) {
                                return Some((res_ty, width));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut fallback: Option<(TypeId, IntWidth)> = None;
    for d in table.iter() {
        let Some(int) = d.js.int() else { continue };
        if int.bits() > 32 {
            continue;
        }
        if !variants
            .iter()
            .all(|v| fits_int(v.logical_discr, int.signed, int.bits()))
        {
            continue;
        }
        if matches!(
            d.kind,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            }
        ) {
            return Some((d.id, int.width));
        }
        if fallback.is_none() {
            fallback = Some((d.id, int.width));
        }
    }
    fallback
}

pub(super) fn default_const_tree(table: &TypeTable, ty: TypeId) -> Option<ConstTree> {
    let descriptor = table.get(ty)?;
    if descriptor.layout.is_zst() {
        return candidates::is_inhabited_zst(table, ty).then_some(ConstTree::Unit);
    }
    if let Some(inner) = descriptor.js.transparent {
        return default_const_tree(table, inner.ty);
    }
    match &descriptor.kind {
        TypeKind::Bool => Some(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W8,
        }),
        TypeKind::Char => Some(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        TypeKind::Integer { width, .. } if width.bits() <= 64 => Some(ConstTree::Scalar {
            bits: 0,
            width: *width,
        }),
        TypeKind::Float(width @ (FloatWidth::F16 | FloatWidth::F32 | FloatWidth::F64)) => {
            let width = match width {
                FloatWidth::F16 => IntWidth::W16,
                FloatWidth::F32 => IntWidth::W32,
                FloatWidth::F64 => IntWidth::W64,
                FloatWidth::F128 => unreachable!(),
            };
            Some(ConstTree::Scalar { bits: 0, width })
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if table.is_primitive_enum(ty) && !variants.is_empty() => {
            for (idx, variant) in variants.iter_enumerated() {
                if let Some(fields) = variant
                    .fields
                    .iter()
                    .map(|field| {
                        candidates::is_inhabited_zst(table, field.ty).then_some(ConstTree::Unit)
                    })
                    .collect::<Option<Vec<_>>>()
                {
                    return Some(ConstTree::Variant {
                        variant: idx,
                        fields,
                    });
                }
            }
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::jir::semantic::DefinitionId;
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
    };
    use mires_object::index_vec::IndexVec;

    #[test]
    fn flat_param_flattens_closure_by_value_shared_ref_and_mut_ref() {
        let mut table = TypeTable::new();
        let i32_ty = TypeId(1);
        let closure_ty = TypeId(2);
        let ref_closure_ty = TypeId(3);
        let mut_ref_closure_ty = TypeId(4);

        table.insert(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(i32_ty)
            },
        });
        table.insert(TypeDescriptor {
            id: closure_ty,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                upvars: vec![i32_ty, i32_ty],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: i32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: i32_ty,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(closure_ty)
            },
        });
        for (id, mutable) in [(ref_closure_ty, false), (mut_ref_closure_ty, true)] {
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: closure_ty,
                    mutable,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(id)
                },
            });
        }

        // By-value Closure
        let by_val = flat_param(&table, closure_ty, false).expect("by-value Closure must flatten");
        assert!(matches!(
            by_val.kind,
            FlatParamKind::Aggregate {
                ref passed,
                access: ParamAccess::ByValue,
                ..
            } if passed == &[0, 1]
        ));
        // &Closure (`Fn::call`)
        let shared = flat_param(&table, ref_closure_ty, false).expect("&Closure must flatten");
        assert!(matches!(
            shared.kind,
            FlatParamKind::Aggregate {
                ref passed,
                access: ParamAccess::SharedRef,
                ..
            } if passed == &[0, 1]
        ));
        // &mut Closure (`FnMut::call_mut`)
        let mutable =
            flat_param(&table, mut_ref_closure_ty, true).expect("&mut Closure must flatten");
        assert!(matches!(
            mutable.kind,
            FlatParamKind::Aggregate {
                ref passed,
                access: ParamAccess::MutRef { written_mask: 0b11 },
                ..
            } if passed == &[0, 1]
        ));
    }

    #[test]
    fn closure_flat_flattens_nested_closures_and_readonly_scalar_refs_with_depth_bound() {
        use std::num::NonZeroU64;
        let mut table = TypeTable::new();
        let bool_ty = TypeId(10);
        let u32_ty = TypeId(11);
        let ref_bool_ty = TypeId(12);
        let ref_u32_ty = TypeId(13);
        let mut_ref_u32_ty = TypeId(14);
        let inner_clos = TypeId(15);
        let outer_clos = TypeId(16);
        let mut_ref_outer = TypeId(17);

        let plain_js = |id: TypeId, is_indirect: bool, ptr: Option<PointerForm>| JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape: ptr.map_or(JsShape::Plain, JsShape::Pointer),
            ..JsFacts::plain(id)
        };
        table.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: plain_js(bool_ty, false, None),
        });
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..plain_js(u32_ty, false, None)
            },
        });
        table.insert(TypeDescriptor {
            id: ref_bool_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: bool_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(ref_bool_ty, false, Some(PointerForm::Slot)),
        });
        table.insert(TypeDescriptor {
            id: ref_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(ref_u32_ty, false, Some(PointerForm::Slot)),
        });
        table.insert(TypeDescriptor {
            id: mut_ref_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(mut_ref_u32_ty, false, Some(PointerForm::Slot)),
        });
        table.insert(TypeDescriptor {
            id: inner_clos,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 0x1111,
                },
                upvars: vec![ref_bool_ty, ref_u32_ty, mut_ref_u32_ty],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: ref_bool_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: ref_u32_ty,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(2),
                        ty: mut_ref_u32_ty,
                        offset: 8,
                    },
                ])),
                ..plain_js(inner_clos, true, None)
            },
        });
        table.insert(TypeDescriptor {
            id: outer_clos,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 0x2222,
                },
                upvars: vec![inner_clos],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: inner_clos,
                    offset: 0,
                }])),
                ..plain_js(outer_clos, true, None)
            },
        });
        table.insert(TypeDescriptor {
            id: mut_ref_outer,
            name: None,
            kind: TypeKind::Reference {
                pointee: outer_clos,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(mut_ref_outer, false, Some(PointerForm::Thin)),
        });

        let flat = flat_param(&table, mut_ref_outer, true)
            .expect("&mut OuterClosure(InnerClosure(&bool, &u32, &mut u32)) must flatten");
        match flat.kind {
            FlatParamKind::ClosureFlat { node, lanes, .. } => {
                // `&bool` -> `bool`, `&u32` -> `u32`, `&mut u32` -> kept as `&mut u32` Value!
                assert_eq!(lanes, vec![bool_ty, u32_ty, mut_ref_u32_ty]);
                assert!(matches!(
                    node,
                    ClosureNode::Closure {
                        ty,
                        by_ref: Some((_, true)),
                        ref upvars,
                    } if ty == outer_clos && upvars.len() == 1
                ));
            }
            other => panic!("expected FlatParamKind::ClosureFlat, got {other:?}"),
        }
    }
}
