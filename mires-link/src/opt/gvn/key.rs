//! Canonical expression, operand, projection, and load keys for GVN and shared LICM helpers.

use mires_marker_abi::host::HostIntrinsic;

use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, CellId, RCallee, ValueDef, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, HostPayload, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, EnumRepr, SpecializedEnumRepr, TypeDescriptor, TypeKind, WireEnumRepr,
};
use crate::jir::TypeTable;

use crate::opt::cfg::{mask, mask_bits};
use crate::opt::witness::IntBytes;

#[inline]
pub(in crate::opt) fn peeled_desc(table: &TypeTable, ty: TypeId) -> Option<&TypeDescriptor> {
    let desc = table.get(ty)?;
    if desc.js.peeled == ty {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    }
}

/// Canonical operand key used inside expression and projection keys so duplicate scalar literals
/// match without un-inlining `OpKind::Const`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in crate::opt) enum OperandKey {
    Val(ValueId),
    Const { bits: u128, ty: TypeId },
}

/// Pure, non-trapping subset of [`BinaryOp`] eligible for SSA expression GVN.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum PureBinOp {
    Add,
    AddUnchecked,
    Sub,
    SubUnchecked,
    Mul,
    MulUnchecked,
    FloatDiv,
    FloatRem,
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
    pub(super) fn from_binary(op: BinaryOp) -> Option<Self> {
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

    /// Type-aware pure binary op classification: additionally admits IEEE-754 float `Div`/`Rem`,
    /// which never trap in Rust or JavaScript.
    pub(super) fn from_binary_typed(
        table: &TypeTable,
        op: BinaryOp,
        op_ty: TypeId,
    ) -> Option<Self> {
        if let Some(p) = Self::from_binary(op) {
            return Some(p);
        }
        if matches!(
            peeled_desc(table, op_ty).map(|d| &d.kind),
            Some(TypeKind::Float(_))
        ) {
            return match op {
                BinaryOp::Div => Some(Self::FloatDiv),
                BinaryOp::Rem => Some(Self::FloatRem),
                _ => None,
            };
        }
        None
    }

    pub(super) fn is_commutative(self) -> bool {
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
    pub(super) fn negated_int_cmp(self) -> Option<Self> {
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
pub(super) enum PureUnaryOp {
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
pub(super) enum PureCastKind {
    IntToInt,
    FloatToInt,
    FloatToFloat,
    IntToFloat,
    Subtype,
    StrToBytes,
    IntTransmute,
}

/// Whether `kind` is a pure, non-trapping integer-to-integer `Transmute` (such as unwrapping a
/// `#[repr(transparent)]` integer newtype like `NonZeroU32 -> u32`) with equal bit widths and no
/// union crossing.
pub(in crate::opt) fn is_pure_int_transmute(
    table: &TypeTable,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    kind == CastKind::Transmute
        && matches!(
            (table.int_info(from), table.int_info(to)),
            (Some((_, fb)), Some((_, tb))) if fb == tb
        )
        && !table.crosses_transparent_union(from)
        && !table.crosses_transparent_union(to)
}

/// Whether `kind` converts an immutable `&str` reference into an immutable byte-slice or raw byte
/// pointer (`&[u8]`, `*const [u8]`, `*const u8`). Rust `&str` is guaranteed valid, immutable UTF-8,
/// so viewing its bytes is pure, non-trapping, and invariant across memory mutations.
pub(in crate::opt) fn is_pure_str_to_bytes_cast(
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
    pub(super) fn from_cast_typed(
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
            CastKind::Transmute if is_pure_int_transmute(table, kind, from, to) => {
                Self::IntTransmute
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
pub(super) enum ExprKey {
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
    /// Pure projection from an immutable, non-indirect SSA aggregate/newtype value (e.g.
    /// `NonZeroU32` unwrap or `AddWithOverflow` tuple element), surviving calls and merges.
    PureField {
        base: OperandKey,
        variant: Option<u32>,
        field: u32,
        res_ty: TypeId,
    },
    /// Pure 1-arg or 2-arg arithmetic/bit/float compiler intrinsic.
    PureIntrinsic {
        name: StrId,
        args: [OperandKey; 2],
        arity: u8,
        res_ty: TypeId,
    },
    /// Pure SoA `slice_get_unchecked(slice, index)` pointer offset.
    SoaSliceGetUnchecked {
        meta: mires_jir_ssa::repr::SoaVecMeta,
        slice: OperandKey,
        index: OperandKey,
        res_ty: TypeId,
    },
}

/// Key identifying a condition or bounds check already established by a dominating
/// `OpKind::Assert`, used to eliminate dominated redundant assertions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum AssertKey {
    /// Exact boolean SSA value and expected truth value from a dominating `OpKind::Assert`.
    Cond { cond: ValueId, expected: bool },
    /// Canonical `(index, length)` bounds check (`index < length` expected true) established by a
    /// dominating `RAssertMessage::BoundsCheck` assert.
    BoundsCheck {
        index: OperandKey,
        length: OperandKey,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in crate::opt) enum PlaceRoot {
    Value(ValueId),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(in crate::opt) enum ProjKey {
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
pub(in crate::opt) enum StdReadOp {
    VecLen,
    VecCapacity,
    VecIsEmpty,
    VecAsSlice,
    VecAsMutSlice,
    VecAsPtr,
    VecAsMutPtr,
    StringLen,
    StringCapacity,
    StringAsStr,
    StrLen,
    StrIsAscii,
    BTreeMapLen,
    BTreeMapIsEmpty,
    RcDeref,
}

impl StdReadOp {
    pub(in crate::opt) fn from_standard(op: StandardOperation) -> Option<Self> {
        Some(match op {
            StandardOperation::VecLen => Self::VecLen,
            StandardOperation::VecCapacity | StandardOperation::NativeVecCapacity => {
                Self::VecCapacity
            }
            StandardOperation::VecIsEmpty => Self::VecIsEmpty,
            StandardOperation::VecAsSlice | StandardOperation::NativeVecAsSlice => Self::VecAsSlice,
            StandardOperation::VecAsMutSlice | StandardOperation::NativeVecAsMutSlice => {
                Self::VecAsMutSlice
            }
            StandardOperation::NativeVecAsPtr => Self::VecAsPtr,
            StandardOperation::NativeVecAsMutPtr => Self::VecAsMutPtr,
            StandardOperation::StringLen | StandardOperation::NativeStrLen => Self::StringLen,
            StandardOperation::StringCapacity | StandardOperation::NativeStrCapacity => {
                Self::StringCapacity
            }
            StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr => Self::StringAsStr,
            StandardOperation::StrLen => Self::StrLen,
            StandardOperation::StrIsAscii => Self::StrIsAscii,
            StandardOperation::BTreeMapLen => Self::BTreeMapLen,
            StandardOperation::BTreeMapIsEmpty => Self::BTreeMapIsEmpty,
            StandardOperation::RcDeref | StandardOperation::NativeRcDeref => Self::RcDeref,
            _ => return None,
        })
    }

    #[inline]
    pub(in crate::opt) const fn is_vec_read(self) -> bool {
        matches!(
            self,
            Self::VecLen
                | Self::VecCapacity
                | Self::VecIsEmpty
                | Self::VecAsSlice
                | Self::VecAsMutSlice
                | Self::VecAsPtr
                | Self::VecAsMutPtr
        )
    }

    /// Returns `true` iff this read-only standard container query takes a shared `&Container`
    /// receiver (never `&mut Container`) and reads strictly metadata/pointers owned by the
    /// container header itself (which cannot mutate while `&Container` is live when
    /// `Container: Freeze`).
    #[inline]
    pub(in crate::opt) const fn is_shared_ref_read(self) -> bool {
        !matches!(self, Self::VecAsMutSlice | Self::VecAsMutPtr)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum RecvKey {
    Place { root: PlaceRoot, path: Vec<ProjKey> },
    Val(ValueId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum NativeMapKeyKey {
    Direct {
        val: OperandKey,
        is_bool: bool,
    },
    PackedPair {
        first: OperandKey,
        second: OperandKey,
        a_bits: u8,
        b_bits: u8,
        a_bool: bool,
        b_bool: bool,
    },
    StrRef {
        val: OperandKey,
    },
    OwnedString {
        val: OperandKey,
    },
    U16SliceRef {
        val: OperandKey,
    },
    OwnedU16Vec {
        val: OperandKey,
    },
    U8SliceRef {
        val: OperandKey,
    },
    OwnedU8Vec {
        val: OperandKey,
    },
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum LoadKey {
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
        key: NativeMapKeyKey,
        ty: TypeId,
    },
    NativeMapProbe {
        recv: RecvKey,
        key: NativeMapKeyKey,
        ty: TypeId,
    },
    NativeMapSlotReadVal {
        recv: RecvKey,
        slot: ValueId,
        ty: TypeId,
    },
    NativeMapSlotReadRef {
        recv: RecvKey,
        slot: ValueId,
        ty: TypeId,
    },
    /// Canonical thin reference borrow to an indirect field/container (e.g. `a.graph.nodes.slots`
    /// or SoA column object `f.f5[c]`).
    ThinBorrow {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ty: TypeId,
    },
    /// Read-only field projection yielding a canonical tagged-object JS enum (`{ TAG, ... }`)
    /// whose uses are strictly `Discriminant` / `Field` projections. Shares the JS object
    /// reference across repeated reads and survives strictly deeper subfield `StoreThrough`s
    /// into variant fields (which mutate properties inside the same object).
    IndirectObjectField {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ty: TypeId,
    },
    /// Read-only or dead-handoff `OpKind::Deref(ptr)` of an indirect (`d.js.is_indirect`)
    /// `Carrier::Baseline` value over a safe/plain place. Kept distinct from [`Self::Place`] so
    /// indirect JS objects never leak into scalar load lookups, `CellLoad` CSE, or diamond
    /// outer-load expansion.
    IndirectDerefPlace {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ty: TypeId,
    },
    /// Same as [`Self::IndirectDerefPlace`] for a `RawView`-backed `OpKind::Deref(ptr)`.
    IndirectDerefRawPlace {
        root: PlaceRoot,
        path: Vec<ProjKey>,
        ptr_ty: TypeId,
        ty: TypeId,
    },
    NativeMapTier1Field {
        recv: RecvKey,
        field: mires_jir_ssa::repr::Tier1ArrayField,
        ty: TypeId,
    },
    NativeRcPtrEq {
        lhs: RecvKey,
        rhs: RecvKey,
        check_meta: bool,
        ty: TypeId,
    },
    NativeRcWeakPtrEq {
        lhs: RecvKey,
        rhs: RecvKey,
        ty: TypeId,
    },
}

/// Canonical projection step inside a pure/read-only diamond-arm `BorrowView`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum DiamondProj {
    Deref,
    Field { field: u32, ty: TypeId },
    Downcast { variant: u32 },
    ConstIndex { offset: u64, from_end: bool },
    Index(Box<DiamondArmExpr>),
}

/// Bounded recursive canonical expression computed inside a clean 2-arm diamond branch.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum DiamondArmExpr {
    Operand(OperandKey),
    UnitConst(TypeId),
    StrConst(StrId, TypeId),
    AddrConst(u64, TypeId),
    Binary {
        op: PureBinOp,
        l: Box<DiamondArmExpr>,
        r: Box<DiamondArmExpr>,
        op_ty: TypeId,
        res_ty: TypeId,
    },
    Unary {
        op: PureUnaryOp,
        v: Box<DiamondArmExpr>,
        op_ty: TypeId,
        res_ty: TypeId,
    },
    Cast {
        kind: PureCastKind,
        v: Box<DiamondArmExpr>,
        from: TypeId,
        to: TypeId,
    },
    VtableEq {
        fat: Box<DiamondArmExpr>,
        vtable: StrId,
        res_ty: TypeId,
    },
    Field {
        base: Box<DiamondArmExpr>,
        variant: Option<u32>,
        field: u32,
        ty: TypeId,
    },
    Discriminant {
        base: Box<DiamondArmExpr>,
        ty: TypeId,
    },
    Deref {
        ptr: Box<DiamondArmExpr>,
        ty: TypeId,
    },
    BorrowVal {
        base: Box<DiamondArmExpr>,
        path: Vec<DiamondProj>,
        ty: TypeId,
    },
    BorrowCell {
        cell: CellId,
        path: Vec<DiamondProj>,
        ty: TypeId,
    },
    CellLoad {
        cell: CellId,
        ty: TypeId,
    },
    NativeMapRead {
        op: DiamondNativeMapRead,
        ty: TypeId,
    },
}

/// Canonical read-only `OpKind::NativeMap` op inside a diamond arm.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum DiamondNativeMapRead {
    Len(Box<DiamondArmExpr>),
    IsEmpty(Box<DiamondArmExpr>),
    SlotIsHit(Box<DiamondArmExpr>),
    SlotReadVal {
        map: Box<DiamondArmExpr>,
        slot: Box<DiamondArmExpr>,
    },
    SlotReadRef {
        map: Box<DiamondArmExpr>,
        slot: Box<DiamondArmExpr>,
    },
    Tier1Field {
        map: Box<DiamondArmExpr>,
        field: mires_jir_ssa::repr::Tier1ArrayField,
    },
}

/// Canonical key for a pure/read-only 2-arm diamond merge parameter (`Switch(scrut) -> arm_a | arm_b -> join(phi)`).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct DiamondKey {
    pub(super) scrut: ValueId,
    pub(super) scrut_ty: TypeId,
    pub(super) case_val: u128,
    pub(super) then_expr: DiamondArmExpr,
    pub(super) else_expr: DiamondArmExpr,
    pub(super) res_ty: TypeId,
}

/// Whether a value of `def` is a direct, non-cloned, non-ZST `Baseline` value safe to share across
/// dominated uses without introducing JS object-identity aliasing.
#[inline]
pub(in crate::opt) fn is_cse_result_ty(table: &TypeTable, def: ValueDef) -> bool {
    def.carrier == Carrier::Baseline
        && table
            .get(def.ty)
            .is_none_or(|d| !d.js.is_indirect && !d.js.needs_clone && !d.layout.is_zst())
}

/// Returns `Some(needs_clone)` iff `def` is a sized, non-ZST, non-union, non-opaque
/// `Carrier::Baseline` indirect JS value (`d.js.is_indirect == true`) eligible for read-only or
/// dead-handoff `OpKind::Deref` CSE.
#[inline]
pub(super) fn indirect_deref_needs_clone(table: &TypeTable, def: ValueDef) -> Option<bool> {
    if def.carrier != Carrier::Baseline || table.crosses_transparent_union(def.ty) {
        return None;
    }
    let desc = table.get(def.ty)?;
    if !desc.js.is_indirect || !desc.layout.is_sized() || desc.layout.is_zst() {
        return None;
    }
    let peeled = peeled_desc(table, def.ty)?;
    if matches!(
        peeled.kind,
        TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        } | TypeKind::Opaque
            | TypeKind::Foreign(_)
            | TypeKind::Slice(_)
            | TypeKind::Str
            | TypeKind::Dynamic { .. }
    ) {
        return None;
    }
    Some(desc.js.needs_clone)
}

/// Whether `ty` is a pure non-pointer, non-reference, non-indirect scalar (or ZST) whose runtime
/// value cannot possibly carry an alias or reference into an indirect JS object.
#[inline]
pub(super) fn is_pure_non_ptr_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.layout.is_zst() {
        return true;
    }
    if desc.js.is_indirect || desc.js.needs_clone {
        return false;
    }
    let Some(peeled) = peeled_desc(table, ty) else {
        return false;
    };
    match peeled.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_) => true,
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => matches!(
            table.enum_repr(peeled.id),
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
            )
        ),
        _ => false,
    }
}

/// Whether `def` is a canonical tagged-object JS enum (`{ TAG, ... }`, never niche-specialized
/// and never a flattened struct/tuple aggregate) whose by-value `OpKind::Field` read yields a
/// live JS object reference without cloning or materializing.
#[inline]
pub(super) fn is_tagged_object_enum_ty(table: &TypeTable, def: ValueDef) -> bool {
    if def.carrier != Carrier::Baseline || table.crosses_transparent_union(def.ty) {
        return false;
    }
    let peeled = table.peeled(def.ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.js.is_indirect || desc.layout.is_zst() {
        return false;
    }
    if !matches!(
        desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }
    ) {
        return false;
    }
    matches!(
        table.enum_repr(peeled),
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
        )
    )
}

/// Strict variant of [`is_cse_result_ty`] requiring a known non-indirect, non-cloned, non-ZST,
/// non-`&mut` `Baseline` descriptor so rewriting `OpKind::Move(v)` -> `OpKind::Copy(v)` is
/// guaranteed to produce an identical JS value without cloning or aliasing a unique reference.
#[inline]
pub(in crate::opt) fn is_move_to_copy_safe(table: &TypeTable, def: ValueDef) -> bool {
    def.carrier == Carrier::Baseline
        && table
            .get(def.ty)
            .is_some_and(|d| !d.js.is_indirect && !d.js.needs_clone && !d.layout.is_zst())
        && !matches!(
            peeled_desc(table, def.ty).map(|d| &d.kind),
            Some(TypeKind::Reference { mutable: true, .. })
        )
}

#[inline]
pub(super) fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

#[inline]
pub(super) fn scrut_byte_width(table: &TypeTable, ty: TypeId) -> Option<IntBytes> {
    match peeled_desc(table, ty).map(|d| &d.kind)? {
        TypeKind::Bool => Some(IntBytes::B1),
        TypeKind::Char => Some(IntBytes::B4),
        TypeKind::Integer { width, .. } => IntBytes::from_bits(width.bits()),
        _ => None,
    }
}

#[inline]
pub(super) fn canonical_scalar_bits(table: &TypeTable, ty: TypeId, bits: u128, bytes: u8) -> u128 {
    let masked = mask(bits, bytes);
    let Some(desc) = peeled_desc(table, ty) else {
        return masked;
    };
    if let Some(int) = desc.js.int() {
        mask_bits(masked, int.bits())
    } else if matches!(desc.kind, TypeKind::Bool) {
        u128::from(masked != 0)
    } else {
        masked
    }
}

pub(super) fn host_marker_intrinsic(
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
