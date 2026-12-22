//! Canonical expression, operand, projection, and load keys for GVN and shared LICM helpers.

use mires_marker_abi::host::HostIntrinsic;

use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, CellId, RCallee, ValueDef, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, HostPayload, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{TypeDescriptor, TypeKind};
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
    StringLen,
    StringCapacity,
    StringAsStr,
    StrLen,
    StrIsAscii,
    BTreeMapLen,
    BTreeMapIsEmpty,
}

impl StdReadOp {
    pub(in crate::opt) fn from_standard(op: StandardOperation) -> Option<Self> {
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
    NativeMapTier1Field {
        recv: RecvKey,
        field: mires_jir_ssa::repr::Tier1ArrayField,
        ty: TypeId,
    },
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
