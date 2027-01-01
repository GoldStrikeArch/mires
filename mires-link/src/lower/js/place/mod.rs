//! Places: the JavaScript that reads and writes the storage named by a [`Root`] and a [`Proj`]
//! path.
//!
//! `Deref` picks the pointer form from the type table, `Field` asks `TypeTable::field`,
//! `Index`/`ConstantIndex`/`Subslice` spell element and window reads, and `Downcast` is a no-op;
//! the walk produces a `JsPlace`, builds references and raw pointers by running backwards
//! (`borrow_view`/`raw_view`), and applies the write-through rules.

mod borrow;
mod pod_flat;
mod read_write;
mod slice;
mod tail;
mod walk;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::Proj;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, OFF};
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntWidth, NominalAbi, TypeDescriptor, TypeId,
    TypeKind, TypeTable,
};

use super::value;
use super::Res;

/// Element access mode for a [`JsPlace::Slot`] dereference.
///
/// Replaces the `(indirect: bool, byte_access: SlotByteAccess)` product so the illegal
/// `(indirect: true, byte_access: Unsigned | Signed)` state is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlotAccess {
    /// Regular direct scalar element access (`pointer.$b[pointer.$o]`), carrying pointee `TypeId`
    /// so `World2Linear` / `needs_w2_guard` reads dispatch to typed `_w2_*` views even after fusion.
    DirectScalar(TypeId),
    /// Read-only `u16` slot under `Utf16StrPlan`: `$b` may be either a bare JS `string`
    /// (`$b.charCodeAt($o)`) or a JS/TypedArray buffer (`$b[$o]`).
    DirectU16,
    /// Aliasing 1-byte read/write (`__rt.read_byte(p[, true])` / `__rt.write_byte(p, v)`).
    DirectByte { signed: bool },
    /// Indirect aggregate element stored at `pointer.$b[pointer.$o]` (writes go through
    /// `write_indirect`), carrying pointee `TypeId` so `MixedStraddling { needs_w2_guard: true }`
    /// reads/writes of W2-POD aggregates (including tail-padded `#[repr(C)]` structs) guard
    /// World-2 numeric addresses via `try_emit_world2_pod_{read,write}_val`.
    IndirectAggregate(TypeId),
}

/// How a `str` place was reached by dereferencing its pointer or projecting a custom DST tail.
///
/// Eliminates the invalid `(fat: false, from_mut: true)` combination: an immutable `&str` is a
/// JavaScript string (`Thin`), while `&mut str` / `*mut str` / `*const str` / `NonNull<str>` /
/// `Unique<str>` / `Box<str>` / DST `str` tails (`Fat`) are live `{ $b, $o, $l }` UTF-8 byte
/// slices.
#[derive(Clone, Debug)]
pub enum StrPlace {
    /// Immutable thin `&str` (JS string) with its pointer/reference identity expression.
    Thin { identity: Expr },
    /// Live fat `{ $b, $o, $l }` `str` buffer dereferenced from `*const str` (`mutable: false`,
    /// must detach memoized byte views before mutating) or `&mut str` / `*mut str` / DST `str`
    /// tail (`mutable: true`).
    Fat {
        mutable: bool,
        identity: Option<Expr>,
    },
}

/// Multi-field `AdtKind::Union` field selection metadata recorded on [`FieldPlaceMeta`] so
/// `StoreThrough` writes clear stale sibling fields before assigning the newly active field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnionFieldAccess {
    /// Peeled `TypeId` of the enclosing multi-field `AdtKind::Union`.
    pub union_ty: TypeId,
    /// Selected field index within `union_ty`.
    pub field_idx: u32,
}

/// Field-projection metadata carried on [`PlaceMeta::Field`].
#[derive(Clone, Debug)]
pub struct FieldPlaceMeta {
    /// Whether the final projection landed on a `heap.smi_u32_fields` struct field stored as
    /// signed `Int32`.
    pub smi_u32: bool,
    /// Whether the last storage-selecting step was a non-transparent `Proj::Field` (as opposed to
    /// an array/slice element or union aggregate step) so `&raw const s.agg` emits an owned field
    /// slot `{ $b, $o, $f: 1 }` when `walk.ty` is indirect.
    pub owned_slot: bool,
    /// When the last non-transparent step projected a non-ZST, non-zero-offset field out of a
    /// slot-pointed container (`&raw const (*ptr).data`), records `(parent_slot, key, offset)` so
    /// [`JsCx::raw_view`] emits `__rt.field_ptr` and keeps the container recoverable across
    /// `byte_sub(offset)` (`Arc::from_raw`, `Rc::from_raw`, `container_of`).
    pub parent_slot: Option<(Expr, FieldKey, u64)>,
    /// Enclosing slot pointer when the last non-transparent step projected any field (including
    /// offset 0) out of a `JsPlace::Slot` container, passed as the 5th argument to
    /// `__rt._track_field` so heap/Box/Vec prefix reverse casts recover the enclosing slot.
    pub track_parent_slot: Option<Expr>,
    /// Rust layout byte offset of this field within its enclosing container.
    pub field_offset: u64,
    /// Byte size of the enclosing container type (used to size synthetic address granules for
    /// structs larger than the 16-byte minimum granule).
    pub parent_size: u64,
    /// Whether this field requires explicit `$bo` address metadata even at `field_offset == 0`
    /// and `parent_size <= 16`: true for numeric tuple indexes (`$o: 0/1/...`, where numeric
    /// indexing would otherwise be misinterpreted as array stride) or offset-zero fields of
    /// non-transparent aggregates. Pointer equality needs to distinguish a known zero byte
    /// offset from a named field whose layout is unknown, even for scalar fields.
    pub needs_zero_offset_addr_meta: bool,
    /// When the final non-transparent storage step selected a field of a multi-field
    /// `AdtKind::Union` (modulo trailing transparent wrappers like `ManuallyDrop`), records the
    /// union type and field index so `StoreThrough` clears stale sibling fields before storing.
    pub union_field: Option<UnionFieldAccess>,
}

impl FieldPlaceMeta {
    pub(self) const fn needs_addr_meta(&self) -> bool {
        self.field_offset > 0 || self.parent_size > 16 || self.needs_zero_offset_addr_meta
    }
}

/// Exhaustive algebraic metadata describing how a walked place was reached.
///
/// Replaces the 6-field `(identity, object, str_kind, smi_u32, field_slot, field_parent_slot)`
/// matrix so mutually exclusive states (e.g. `ObjectValue` + `FatIdentity`, `Str` + `Field`,
/// `FatIdentity` + `Field`) are unrepresentable at compile time.
#[derive(Clone, Debug, Default)]
pub enum PlaceMeta {
    /// Ordinary storage place (array/slice element, local cell, slot scalar, unit, SoA non-smi).
    #[default]
    Plain,
    /// Aggregate held as an object *value* rather than as storage: the pointee of a reference to
    /// an aggregate, or an SSA value root of one, before any step reaches into storage. Its raw
    /// pointer is the object's `__rt.box` ([`JsCx::raw_view`]), never the slot of that expression.
    ObjectValue,
    /// Pointee of a non-`str` fat pointer (`dyn Trait`, `[T]`, or custom DST struct): carries the
    /// pointer identity expression that `&*p` / `&raw *p` returns.
    FatIdentity(Expr),
    /// Dereferenced `str` place or custom DST `str` tail.
    Str(StrPlace),
    /// Non-object-slot `heap.smi_u32_fields` field (e.g. an SoA `u32` column).
    SmiU32Field,
    /// Place reached by a non-transparent `Proj::Field` step.
    Field(FieldPlaceMeta),
}

impl PlaceMeta {
    /// Returns `true` when this place is held as an aggregate value (`PlaceMeta::ObjectValue`).
    #[must_use]
    pub const fn is_object_value(&self) -> bool {
        matches!(self, Self::ObjectValue)
    }

    /// Returns `true` when the final projection landed on a `heap.smi_u32_fields` `u32` field.
    #[must_use]
    pub const fn is_smi_u32(&self) -> bool {
        matches!(
            self,
            Self::SmiU32Field | Self::Field(FieldPlaceMeta { smi_u32: true, .. })
        )
    }

    /// Returns enclosing multi-field union access metadata when the final storage step selected a
    /// non-transparent field of a multi-field `AdtKind::Union` (modulo transparent wrappers).
    #[must_use]
    pub const fn union_field(&self) -> Option<UnionFieldAccess> {
        match self {
            Self::Field(FieldPlaceMeta { union_field, .. }) => *union_field,
            _ => None,
        }
    }
}

/// Metadata carried from a `Proj::Deref` across transparent `Proj::Field` and `Proj::Downcast`
/// steps to the projection that consumes it. Keeping all carried variants in one enum ensures
/// transparent and downcast steps restore every piece of metadata atomically.
enum DerefCarry {
    None,
    UnsizedTail { meta: Expr, raw: Option<Expr> },
    RawByteSlice { signed: bool },
}

/// A place, lowered to the JavaScript that reads and writes it (`place.rs::JsPlace`).
#[derive(Clone, Debug)]
pub enum JsPlace {
    /// A JS local binding (`name`): an unboxed `Root::Cell` or named `Root::Value` identifier.
    Local(String),
    /// A named object property (`base.name`): a `Proj::Field` with `FieldKey::Name` or a
    /// `SetField` property write.
    Field { base: Expr, name: String },
    /// A computed element/slot access (`base[index]`): a boxed `Root::Cell` (`x[0]`), a tuple
    /// `Proj::Field`, an array/slice element, a `PodFlat` byte leaf, or an unwindowed element.
    Elem { base: Expr, index: Expr },
    /// A computed / read-only non-storage expression (inlined SSA value, `charCodeAt`,
    /// `__rt.union_field`, `__rt.track_field`, `__rt.track_elem`, SoA subslice, or zombie).
    Value(Expr),
    /// The pointee of a reference to an aggregate: reading is the value itself, writing overwrites
    /// in place.
    Deref(Expr),
    /// The pointee of a slot pointer (`{ buf, off }`, optionally carrying `.sc`/`.w`/`.es` or a
    /// null/dangling address). Kept as the pointer expression until a read, write, or non-transparent
    /// projection actually dereferences it, so `&*p` / `&raw *p` / `addr_of!((*p).0)` return `p`
    /// intact without allocating a temp or stripping metadata, while actual reads/writes hoist
    /// non-duplicable `pointer` expressions once via `reread`.
    Slot { pointer: Expr, access: SlotAccess },
    /// One byte element indexed out of a raw `*const [u8]` / `*mut [u8]` / `*const [i8]` /
    /// `*mut [i8]` slice when whole-program analysis sees potential wide-to-byte aliasing.
    ByteAt { buf: Expr, off: Expr, signed: bool },
    /// An element (or nested flattened sub-aggregate at `sub_path`) of a Structure-of-Arrays
    /// (SoA) `Vec<T>` / `&[T]` / `&T`: `buf` is the `{ f0: TA0, f1: TA1, ... }` columns object
    /// and `off` is the element index.
    SoaElem {
        buf: Expr,
        off: Expr,
        elem_ty: TypeId,
        sub_path: Vec<u32>,
    },
    /// A `bool` field stored as `0`/`1` inside an SoA `Uint8Array` column.
    SoaBool { buf: Expr, col: String, off: Expr },
    /// The `N` elements a pointer to `[E; N]` or a `PodFlat` aggregate names, reached through
    /// `__rt.read_array` (or inlined by [`JsCx::try_inline_read_array`]) and `__rt.write_array`.
    Array {
        pointer: Expr,
        element: TypeId,
        length: u64,
        pod_flat: Option<crate::plan::pod_flat::PodFlatElem>,
    },
    /// A byte-slice sub-aggregate (nested `PodFlat` struct/tuple or `[u8; M]`/`[i8; M]` field)
    /// projected inside a `PodFlat` flat byte buffer, collapsing chained `Proj::Field` /
    /// `Proj::Index` / `Proj::ConstantIndex` / `Proj::Subslice` offsets with zero intermediate
    /// allocations.
    FlatSub {
        buf: Expr,
        off: Expr,
        width: u64,
        ty: TypeId,
    },
    /// A sub-place projected inside a Tier-1 `BYTE_LAYOUT` pure-data POD union's flat
    /// `Uint8Array(size)` backing buffer at byte offset `off`.
    ByteLayoutSub { buf: Expr, off: Expr, ty: TypeId },
    /// A `PointerForm::Slot` pointing to a whole Tier-1 `BYTE_LAYOUT` pure-data POD union
    /// (`*const U`, `*mut U`, `&MaybeUninit<U>`, `Box<U>`), kept as the pointer expression until
    /// read/written whole or unwrapped for a field projection.
    ByteLayoutSlot { pointer: Expr, size: u64 },
    /// One `u64` / `i64` element indexed out of a whole-program `FlatI64ArrayPlan`
    /// interleaved `Int32Array(2 * N)` buffer (`[lo0, hi0, lo1, hi1, ...]`), used whenever
    /// an element read/write falls outside `i64_pair`.
    FlatI64Elem {
        buf: Expr,
        index: Expr,
        signed: bool,
    },
    /// One `u64` / `i64` struct field in `HeapPlan::split_i64_fields`, stored directly on `base`
    /// as signed-`Int32` properties `base.<key_lo>` and `base.<key_hi>`.
    SplitI64Field {
        base: Expr,
        key_lo: String,
        key_hi: String,
        signed: bool,
    },
    /// An embedded `[T; 2..=4]` array or child struct flattened inline onto an enclosing JS object
    /// `base` under property prefix `prefix` (`FlatFieldsPlan`), collapsing chained `Proj::Field`
    /// and `Proj::ConstantIndex` steps directly to `base.<prefix>$<subkey>` with zero intermediate
    /// object or TypedArray allocations.
    FlatFieldsSub {
        base: Expr,
        prefix: String,
        ty: TypeId,
    },
    /// A dynamically indexed element of a committed small fixed array (`2 <= keys.len() <= 4`,
    /// either a `FlatFieldsPlan` `StandaloneArray` or a `FlatFieldsSub` embedded `FlatArray`).
    ///
    /// Reads lower to a compact nested ternary (`idx === 0 ? base.k0 : ...`) and writes lower to
    /// an `if`/`else if` chain. Escaping borrows, raw pointers, and slot construction decline
    /// fail-closed.
    FlatArrayDynElem {
        base: Expr,
        keys: Vec<String>,
        idx: Expr,
        elem_ty: TypeId,
    },
    /// One UTF-16 code unit read out of an immutable `&[u16]` backed by a bare JS `string`
    /// (`Utf16StrPlan`): reads as `str_expr.charCodeAt(idx_expr)`.
    Utf16CodeUnit { str_expr: Expr, idx_expr: Expr },
    /// Decoded read-only payload extracted from a packed [`SpecializedEnumRepr::TaggedInt`]
    /// numeric enum (`(e as Variant).field`).
    TaggedIntPayload(Expr),
    /// A place with no storage (`place.rs::JsPlace::Unit`): a zero-sized element of an array or
    /// slice, or anything projected out of a zero-sized array. Reading it is `undefined` and a
    /// write to it stores nothing. The expression is the pointer every reference or raw pointer to
    /// it is: the data pointer of the slice (its `buf`), or the reference form of the array.
    Unit(Expr),
}

impl JsPlace {
    /// Classifies a projected field/storage expression into its structured [`JsPlace`] variant
    /// (`Local`, `Field`, `Elem`, or `Value`), preserving constant folds performed by
    /// `value::field_expr` / `jsast::member`.
    pub(super) fn from_expr(expr: Expr) -> Self {
        match expr {
            Expr::Ident(name) => Self::Local(name),
            Expr::Member(base, name) => Self::Field { base: *base, name },
            Expr::Index(base, index) => Self::elem(*base, *index),
            other => Self::Value(other),
        }
    }

    /// Constructs a [`JsPlace::Elem`] (or [`JsPlace::Field`] when `index` is a plain-identifier
    /// string literal, matching `jsast::index` canonicalization).
    pub(super) fn elem(base: Expr, index: Expr) -> Self {
        if let Expr::Str(name) = &index {
            if jsast::is_plain_ident(name) {
                return Self::Field {
                    base,
                    name: name.clone(),
                };
            }
        }
        Self::Elem { base, index }
    }
}

/// The result of walking a place.
pub struct Walk {
    pub place: JsPlace,
    pub ty: TypeId,
    /// Algebraic origin/representation metadata for this walked place.
    pub meta: PlaceMeta,
    /// Whether the final projection landed directly on a committed
    /// [`crate::plan::flat_fields::FlatStructField::UnboxedString`] property (bare JS string).
    pub unboxed_string: bool,
}

impl Walk {
    /// Returns `true` when the final projection landed on a `heap.smi_u32_fields` `u32` field.
    #[must_use]
    pub const fn is_smi_u32(&self) -> bool {
        self.meta.is_smi_u32()
    }

    /// Returns `true` when the final projection landed on an unboxed `NativeString` struct field.
    #[must_use]
    pub const fn is_unboxed_string(&self) -> bool {
        self.unboxed_string
    }
}

/// Whether a place walk is lowering a pure value read (`Deref`) or an assignable/addressable place
/// (`StoreThrough`, `BorrowView`, `RawView`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WalkPurpose {
    Place,
    ReadValue,
}

/// Mutable walk cursor threaded across projection steps in [`JsCx::walk_place`].
struct WalkState<'p> {
    current: JsPlace,
    ty: TypeId,
    variant: Option<u32>,
    carry: DerefCarry,
    meta: PlaceMeta,
    unboxed_string: bool,
    track_addr: bool,
    purpose: WalkPurpose,
    flat_fields: Option<&'p crate::plan::flat_fields::FlatFieldsPlan>,
}

impl<'a> super::JsCx<'a> {
    /// Returns the active [`crate::plan::flat_fields::FlatFieldsPlan`], if any.
    #[inline]
    pub(in crate::lower::js) fn flat_fields_plan(
        &self,
    ) -> Option<&'a crate::plan::flat_fields::FlatFieldsPlan> {
        self.plans.flat_fields
    }
}

fn field_descriptors(
    table: &TypeTable,
    parent_ty: TypeId,
    variant: Option<u32>,
) -> Option<&[mires_object::jir::types::FieldDescriptor]> {
    table.get(parent_ty).and_then(|d| match &d.kind {
        TypeKind::Adt { kind, .. } => match kind {
            mires_object::jir::types::AdtKind::Struct { fields, .. }
            | mires_object::jir::types::AdtKind::Union { fields, .. } => Some(fields.as_slice()),
            mires_object::jir::types::AdtKind::Enum { variants, .. } => variants
                .get(mires_object::jir::types::VariantIdx(variant.unwrap_or(0)))
                .map(|v| v.fields.as_slice()),
            mires_object::jir::types::AdtKind::Opaque => None,
        },
        _ => Some(d.js.positional_fields()),
    })
}

pub(super) fn assign_slot_target_stmt(target: jsast::AssignTarget, value: Expr) -> Stmt {
    match target {
        jsast::AssignTarget::Index(obj, key) if matches!(key.as_ref(), Expr::Str(k) if k == jsast::PROTO_KEY) => {
            jsast::expr_stmt(value::define_proto_prop(*obj, value))
        }
        other => jsast::assign_stmt(other, value),
    }
}

fn field_key_expr(interns: &mires_object::jir::interns::Interns, key: FieldKey) -> Res<Expr> {
    match key {
        FieldKey::Name(id) => Ok(jsast::string(super::require_interned_str(
            interns,
            id,
            OpClass::Place,
            "tracked field key",
        )?)),
        FieldKey::Index(i) => Ok(jsast::num(f64::from(i))),
        FieldKey::Transparent => Ok(jsast::string(String::new())),
    }
}

fn attach_field_addr_meta(slot: Expr, f: &FieldPlaceMeta) -> Expr {
    match slot {
        Expr::Object(mut entries)
            if entries.iter().any(|(k, _)| k == BUF) && entries.iter().any(|(k, _)| k == OFF) =>
        {
            entries.push((
                jsast::PropKey::Plain(jsast::PropName::from_static(ptr::PtrProp::ByteOff.as_str())),
                jsast::num(f.field_offset as f64),
            ));
            if f.parent_size > 16 {
                entries.push((
                    jsast::PropKey::Plain(jsast::PropName::from_static(
                        ptr::PtrProp::PrefixStride.as_str(),
                    )),
                    jsast::num(f.parent_size as f64),
                ));
            }
            Expr::Object(entries)
        }
        other => other,
    }
}

fn flat_offset_const(base: Expr, delta: u64) -> Expr {
    const SAFE_OFFSET_LIMIT: f64 = 4_503_599_627_370_495.0;
    if delta == 0 {
        return base;
    }
    if let Expr::Num(n) = base {
        if n.is_finite() && n.fract() == 0.0 && n.abs() <= SAFE_OFFSET_LIMIT {
            return jsast::num(n + delta as f64);
        }
    }
    if let Expr::Binary(BinOp::Add, lhs, rhs) = &base {
        if let Expr::Num(k) = rhs.as_ref() {
            if k.is_finite() && k.fract() == 0.0 && k.abs() <= SAFE_OFFSET_LIMIT {
                return jsast::binary(BinOp::Add, (**lhs).clone(), jsast::num(k + delta as f64));
            }
        }
    }
    jsast::binary(BinOp::Add, base, jsast::num(delta as f64))
}

fn flat_offset_expr(base: Expr, index: Expr) -> Expr {
    if base == jsast::num(0) {
        return index;
    }
    if index == jsast::num(0) {
        return base;
    }
    jsast::binary(BinOp::Add, base, index)
}

fn w2_pod_struct_is_packed(
    table: &TypeTable,
    desc: &TypeDescriptor,
    fields: &[FieldDescriptor],
) -> bool {
    let Some(struct_align) = desc.layout.align() else {
        return false;
    };
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        let field_align = table
            .get(table.peeled(f.ty))
            .and_then(|d| d.layout.align())
            .unwrap_or(1);
        if field_align > struct_align || (field_align > 1 && f.offset % field_align != 0) {
            return true;
        }
    }
    false
}

/// Whether `ty` (after transparent peeling) is a pointer-free, pure-data indirect POD aggregate
/// (`#[repr(C)]`/`#[repr(transparent)]`/`#[repr(packed)]` struct, positioned tuple, or fixed-size
/// array) storable directly in World-2 linear memory via inline `DataView` pack/unpack.
///
/// Mirrors `analysis::ptr_world::graph::types::ty_is_w2_pod_aggregate`.
pub(in crate::lower::js) fn is_w2_pod_aggregate(table: &TypeTable, ty: TypeId) -> bool {
    let root = table.peeled(ty);
    if !table.is_indirect(root) {
        return false;
    }
    let mut stack: Vec<(TypeId, u8)> = vec![(root, 0)];
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut saw_non_zst_leaf = false;
    while let Some((cur, depth)) = stack.pop() {
        if depth > 24 {
            return false;
        }
        let p = table.peeled(cur);
        let Some(desc) = table.get(p) else {
            return false;
        };
        if !desc.layout.is_sized() {
            return false;
        }
        if desc.layout.is_zst() {
            continue;
        }
        if desc.candidate().is_special_repr() {
            return false;
        }
        let Some(total_size) = desc.layout.size() else {
            return false;
        };
        if total_size == 0 {
            return false;
        }
        if !table.is_indirect(p) {
            if matches!(
                &desc.kind,
                TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                        ..
                    }
            ) {
                saw_non_zst_leaf = true;
                continue;
            }
            return false;
        }
        if !visited.insert(p) {
            continue;
        }
        match &desc.kind {
            TypeKind::Adt {
                abi,
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if !matches!(abi, NominalAbi::C | NominalAbi::Transparent)
                    && !w2_pod_struct_is_packed(table, desc, fields.as_slice())
                {
                    return false;
                }
                for f in fields {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let Some(fsz) = value::size_of(table, f.ty) else {
                        return false;
                    };
                    if f.offset.checked_add(fsz).is_none_or(|end| end > total_size) {
                        return false;
                    }
                    stack.push((f.ty, depth + 1));
                }
            }
            TypeKind::Tuple(elems) => {
                let pos = desc.js.positional_fields();
                if elems.is_empty() || pos.len() != elems.len() {
                    return false;
                }
                for f in pos {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let Some(fsz) = value::size_of(table, f.ty) else {
                        return false;
                    };
                    if f.offset.checked_add(fsz).is_none_or(|end| end > total_size) {
                        return false;
                    }
                    stack.push((f.ty, depth + 1));
                }
            }
            TypeKind::Array { element, length } => {
                if *length == 0 {
                    return false;
                }
                let Some(esz) = value::size_of(table, *element) else {
                    return false;
                };
                if esz == 0 || esz.checked_mul(*length) != Some(total_size) {
                    return false;
                }
                stack.push((*element, depth + 1));
            }
            _ => return false,
        }
    }
    saw_non_zst_leaf
}

/// Adds a constant byte offset to a World-2 numeric address `(base + off) >>> 0`, constant-folding
/// nested `((inner + a) >>> 0) + b` field chains.
pub(super) fn w2_add_byte_offset(base: Expr, off: u64) -> Expr {
    if off == 0 {
        return base;
    }
    if let Expr::Binary(BinOp::UShr, lhs, rhs) = &base {
        if matches!(rhs.as_ref(), Expr::Num(n) if *n == 0.0) {
            if let Expr::Binary(BinOp::Add, inner, c_expr) = lhs.as_ref() {
                if let Expr::Num(c) = c_expr.as_ref() {
                    if c.is_finite() && c.fract() == 0.0 && *c >= 0.0 {
                        let combined = *c + off as f64;
                        if combined <= 2_147_483_647.0 {
                            return jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, (**inner).clone(), jsast::num(combined)),
                                jsast::num(0),
                            );
                        }
                    }
                }
            }
        }
    }
    jsast::binary(
        BinOp::UShr,
        jsast::binary(BinOp::Add, base, jsast::num(off as f64)),
        jsast::num(0),
    )
}

/// Whether a raw pointer to a place of type `ty` held as a value is the object's `__rt.box`
/// (`ptr.rs::ref_to_raw`): a sized, non-zero-sized aggregate whose reference is the object itself.
pub(super) fn is_object(table: &TypeTable, ty: TypeId) -> bool {
    table.is_indirect(ty) && value::is_slot_pointee(table, ty) && table.unsized_tail(ty).is_none()
}

/// Whether an element of an array or slice of type `base_ty` has no storage to name
/// ([`JsPlace::Unit`], `place.rs::element_is_unit`): the base is a zero-sized array, which is
/// `undefined` like every zero-sized value, or the element is zero-sized, which a slice holds
/// nowhere at all: its `buf` is only the data pointer it was built from (`undefined` when it was
/// unsized from such an array, a dangling address under a collection that never allocated).
pub fn element_is_unit(table: &TypeTable, base_ty: TypeId, element: TypeId) -> bool {
    table.is_zst(base_ty) || table.is_zst(element)
}

/// Whether the walk of `path` from a root of type `root_ty` reaches a place with no storage. Such
/// a place does not spell the index that selected it, and is not spelled at all where it is only
/// read or written, so the plan keeps every operand of the view (its root value and its indices)
/// out of the inline set: an inline value is evaluated where it is spelled or not at all. A step
/// whose type the table cannot answer counts as reaching one, which costs a name, never an
/// evaluation.
pub fn reaches_unit(table: &TypeTable, root_ty: TypeId, path: &[Proj]) -> bool {
    let mut ty = Some(root_ty);
    for proj in path {
        match proj {
            Proj::Deref => ty = ty.and_then(|ty| value::pointee_of(table, ty)),
            Proj::Field { ty: field, .. } => ty = Some(*field),
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let element = ty.and_then(|ty| match value::kind(table, ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                        Some(*element)
                    }
                    _ => None,
                });
                match (ty, element) {
                    (Some(base), Some(element)) if !element_is_unit(table, base, element) => {
                        ty = Some(element);
                    }
                    _ => return true,
                }
            }
            Proj::Subslice { .. } if ty.is_none_or(|ty| table.is_zst(ty)) => return true,
            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
        }
    }
    false
}

/// The pointer `p` of a `p.buf[p.off]` place.
fn reborrowed<'e>(base: &'e Expr, key: &'e Expr) -> Option<&'e Expr> {
    let (Expr::Member(buffer, buf), Expr::Member(offset, off)) = (base, key) else {
        return None;
    };
    (buf == BUF && off == OFF && buffer == offset).then_some(&**buffer)
}

/// `base + index`, with the `+ 0` of an unshifted slice folded away.
pub fn offset(base: Expr, index: Expr) -> Expr {
    if index == jsast::num(0) {
        return base;
    }
    jsast::binary(BinOp::Add, base, index)
}

#[cfg(test)]
mod flat_fields_tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{Carrier, Func, Proj, RBlock, RTerm, Root, ValueDef, ValueId};
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, FloatWidth, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId,
        TypeKind,
    };

    use super::JsPlace;
    use crate::lower::js::JsCx;
    use crate::plan::flat_fields::{
        FlatArrayLayout, FlatFieldsEntry, FlatFieldsPlan, FlatLeaf, FlatLeafKind, FlatStep,
        FlatStructField, FlatStructLayout,
    };

    struct PlaceFixture {
        interns: Interns,
        ff_plan: FlatFieldsPlan,
        func: Func,
        f64_ty: TypeId,
        arr2_ty: TypeId,
        aabb_ty: TypeId,
        bbox_ty: TypeId,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic Node/AABB/BBox/Item/arr2 type table and FlatFieldsPlan fixture"
    )]
    fn build_flat_fields_place_fixture() -> PlaceFixture {
        let mut interns = Interns::new();
        let f64_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let arr2_ty = TypeId(3);
        let aabb_ty = TypeId(4);
        let node_ty = TypeId(5);
        let bbox_ty = TypeId(6);
        let item_ty = TypeId(7);
        let ref_node = TypeId(8);
        let ref_item = TypeId(9);
        let ref_arr2 = TypeId(10);

        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_count = interns.intern_str("count");
        let s_min_x = interns.intern_str("min_x");
        let s_min_y = interns.intern_str("min_y");
        let s_id = interns.intern_str("id");
        let s_aabb = interns.intern_str("AABB");
        let s_node = interns.intern_str("Node");
        let s_bbox_name = interns.intern_str("BBox");
        let s_item = interns.intern_str("Item");

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            width: IntWidth::W32,
            signed: false,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_lower),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_upper),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_bbox),
                            ty: aabb_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_count),
                            ty: u32_ty,
                            offset: 32,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(node_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: bbox_ty,
            name: Some(s_bbox_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_bbox_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_min_x),
                            ty: f64_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_min_y),
                            ty: f64_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(bbox_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_bbox),
                            ty: bbox_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: u32_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(item_ty)
            },
        });
        for (ref_id, pt) in [
            (ref_node, node_ty),
            (ref_item, item_ty),
            (ref_arr2, arr2_ty),
        ] {
            let mut rjs = JsFacts::plain(ref_id);
            rjs.shape = JsShape::Pointer(PointerForm::Thin);
            interns.types.insert(TypeDescriptor {
                id: ref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: rjs,
            });
        }

        let mut entries = BTreeMap::new();
        entries.insert(
            arr2_ty,
            FlatFieldsEntry::StandaloneArray(FlatArrayLayout {
                len: 2,
                elem_ty: f64_ty,
                elem_kind: FlatLeafKind::DirectScalar,
                keys: vec!["_0".into(), "_1".into()],
            }),
        );
        entries.insert(
            aabb_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatArray {
                        prefix: "lower".into(),
                        array_ty: arr2_ty,
                        len: 2,
                        elem_ty: f64_ty,
                        elem_kind: FlatLeafKind::DirectScalar,
                        keys: vec!["lower$0".into(), "lower$1".into()],
                    },
                    FlatStructField::FlatArray {
                        prefix: "upper".into(),
                        array_ty: arr2_ty,
                        len: 2,
                        elem_ty: f64_ty,
                        elem_kind: FlatLeafKind::DirectScalar,
                        keys: vec!["upper$0".into(), "upper$1".into()],
                    },
                ],
                total_js_keys: 4,
            }),
        );
        entries.insert(
            node_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatStruct {
                        prefix: "bbox".into(),
                        child_ty: aabb_ty,
                        child_is_flattened: true,
                        leaves: vec![
                            FlatLeaf {
                                suffix: "lower$0".into(),
                                full_key: "bbox$lower$0".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(0), FlatStep::ConstIndex(0)],
                            },
                            FlatLeaf {
                                suffix: "lower$1".into(),
                                full_key: "bbox$lower$1".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(0), FlatStep::ConstIndex(1)],
                            },
                            FlatLeaf {
                                suffix: "upper$0".into(),
                                full_key: "bbox$upper$0".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1), FlatStep::ConstIndex(0)],
                            },
                            FlatLeaf {
                                suffix: "upper$1".into(),
                                full_key: "bbox$upper$1".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1), FlatStep::ConstIndex(1)],
                            },
                        ],
                    },
                    FlatStructField::Direct {
                        key: "count".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 5,
            }),
        );
        entries.insert(
            item_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatStruct {
                        prefix: "bbox".into(),
                        child_ty: bbox_ty,
                        child_is_flattened: false,
                        leaves: vec![
                            FlatLeaf {
                                suffix: "min_x".into(),
                                full_key: "bbox$min_x".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(0)],
                            },
                            FlatLeaf {
                                suffix: "min_y".into(),
                                full_key: "bbox$min_y".into(),
                                ty: f64_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1)],
                            },
                        ],
                    },
                    FlatStructField::Direct {
                        key: "id".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 3,
            }),
        );
        let ff_plan = FlatFieldsPlan::from_entries(entries);

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_node, ref_item, ref_arr2, u32_ty],
                result: f64_ty,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ref_node,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ref_item,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ref_arr2,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: u32_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };

        PlaceFixture {
            interns,
            ff_plan,
            func,
            f64_ty,
            arr2_ty,
            aabb_ty,
            bbox_ty,
        }
    }

    #[test]
    fn flat_fields_place_walks_reads_writes_and_declines_fail_closed() {
        let PlaceFixture {
            interns,
            ff_plan,
            func,
            f64_ty,
            arr2_ty,
            aabb_ty,
            bbox_ty,
        } = build_flat_fields_place_fixture();

        let mut plan = crate::lower::plan::Plan::default();
        plan.names.insert(ValueId(0), "node".into());
        plan.names.insert(ValueId(1), "item".into());
        plan.names.insert(ValueId(2), "arr".into());
        plan.names.insert(ValueId(3), "idx".into());
        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("ff_place_test"), None);
        let whole = crate::lower::WholeProgramPlans::default();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &whole,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // 1. Nested `node.bbox.lower[1]` -> `node.bbox$lower$1` with zero intermediate objects!
        let w_nested = cx
            .walk_place_with_flat_fields(
                &Root::Value(ValueId(0)),
                &[
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                Some(&ff_plan),
            )
            .expect("nested walk must succeed");
        assert!(
            matches!(
                &w_nested.place,
                JsPlace::Field { name, .. } if name == "bbox$lower$1"
            ),
            "expected node.bbox$lower$1, got {:?}",
            w_nested.place
        );

        // 2. Embedded plain child struct `item.bbox.min_x` -> `item.bbox$min_x`.
        let w_bbox = cx
            .walk_place_with_flat_fields(
                &Root::Value(ValueId(1)),
                &[
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                Some(&ff_plan),
            )
            .expect("embedded bbox walk");
        assert!(
            matches!(
                &w_bbox.place,
                JsPlace::Field { name, .. } if name == "bbox$min_x"
            ),
            "expected item.bbox$min_x, got {:?}",
            w_bbox.place
        );

        // 3. Standalone `[f64; 2]` constant index `arr[1]` -> `arr._1`.
        let w_arr = cx
            .walk_place_with_flat_fields(
                &Root::Value(ValueId(2)),
                &[
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                Some(&ff_plan),
            )
            .expect("standalone array walk");
        assert!(
            matches!(&w_arr.place, JsPlace::Field { name, .. } if name == "_1"),
            "expected arr._1, got {:?}",
            w_arr.place
        );

        // 4. Whole-field read & write of embedded `item.bbox` reconstructs / unpacks leaf props.
        let read_bbox = cx.read_flat_fields_sub(jsast::id("item"), "bbox", bbox_ty, Some(&ff_plan));
        let read_bbox_js = jsast::expr_to_string(&read_bbox);
        assert!(
            read_bbox_js.contains("min_x: item.bbox$min_x")
                && read_bbox_js.contains("min_y: item.bbox$min_y"),
            "embedded BBox whole-field read:\n{read_bbox_js}"
        );
        let write_bbox = cx
            .write_flat_fields_sub_stmts(
                jsast::id("item"),
                "bbox",
                bbox_ty,
                jsast::id("val"),
                Some(&ff_plan),
            )
            .expect("write embedded BBox");
        let write_bbox_js = jsast::program_to_string(&write_bbox);
        assert!(
            write_bbox_js.contains("item.bbox$min_x = val.min_x")
                && write_bbox_js.contains("item.bbox$min_y = val.min_y"),
            "embedded BBox whole-field write:\n{write_bbox_js}"
        );

        // 5. Whole-field read/write of embedded `[f64; 2]` in both standalone (`{ _0, _1 }`) and
        //    non-standalone (`Float64Array`) modes.
        let read_arr_flat =
            cx.read_flat_fields_sub(jsast::id("node"), "bbox$lower", arr2_ty, Some(&ff_plan));
        let read_arr_flat_js = jsast::expr_to_string(&read_arr_flat);
        assert!(
            read_arr_flat_js.contains("_0: node.bbox$lower$0")
                && read_arr_flat_js.contains("_1: node.bbox$lower$1"),
            "standalone-flattened array read:\n{read_arr_flat_js}"
        );
        let read_arr_ta = cx.read_flat_fields_sub(jsast::id("node"), "bbox$lower", arr2_ty, None);
        let read_arr_ta_js = jsast::expr_to_string(&read_arr_ta);
        assert!(
            read_arr_ta_js.contains("new Float64Array([node.bbox$lower$0, node.bbox$lower$1])"),
            "non-standalone array read must reconstruct Float64Array:\n{read_arr_ta_js}"
        );

        // 6. Dynamic `Proj::Index` on committed FlatFields standalone and embedded arrays produces
        //    `JsPlace::FlatArrayDynElem` with compact ternary reads and `if/else` writes, while
        //    escaping borrows / raw views / slots and `Proj::Subslice` still decline fail-closed.
        let w_dyn_standalone = cx
            .walk_place_with_flat_fields(
                &Root::Value(ValueId(2)),
                &[Proj::Deref, Proj::Index(ValueId(3))],
                Some(&ff_plan),
            )
            .expect("dynamic index on standalone FlatFields array");
        assert!(
            matches!(
                &w_dyn_standalone.place,
                JsPlace::FlatArrayDynElem { keys, .. } if keys == &["_0", "_1"]
            ),
            "expected FlatArrayDynElem {{ _0, _1 }}, got {:?}",
            w_dyn_standalone.place
        );
        let dyn_read_js = jsast::expr_to_string(&cx.read_place(&w_dyn_standalone.place));
        assert!(
            dyn_read_js.contains("=== 0")
                && dyn_read_js.contains("._0")
                && dyn_read_js.contains("._1"),
            "standalone dynamic read should emit ternary:\n{dyn_read_js}"
        );
        let dyn_write_stmts = cx
            .write_place(w_dyn_standalone.place.clone(), f64_ty, jsast::num(42.0))
            .expect("standalone dynamic write");
        let dyn_write_js = jsast::program_to_string(&dyn_write_stmts);
        assert!(
            dyn_write_js.contains("=== 0")
                && dyn_write_js.contains("._0 = 42")
                && dyn_write_js.contains("._1 = 42"),
            "standalone dynamic write should emit if/else:\n{dyn_write_js}"
        );
        assert!(
            cx.slot_of(w_dyn_standalone.place, f64_ty).is_err(),
            "slot_of on FlatArrayDynElem must decline fail-closed"
        );

        let w_dyn_embed = cx
            .walk_place_with_flat_fields(
                &Root::Value(ValueId(0)),
                &[
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::Index(ValueId(3)),
                ],
                Some(&ff_plan),
            )
            .expect("dynamic index on embedded FlatFields array");
        assert!(
            matches!(
                &w_dyn_embed.place,
                JsPlace::FlatArrayDynElem { keys, .. } if keys == &["bbox$lower$0", "bbox$lower$1"]
            ),
            "expected embedded FlatArrayDynElem, got {:?}",
            w_dyn_embed.place
        );
        let dyn_embed_read_js = jsast::expr_to_string(&cx.read_place(&w_dyn_embed.place));
        assert!(
            dyn_embed_read_js.contains(".bbox$lower$0")
                && dyn_embed_read_js.contains(".bbox$lower$1"),
            "embedded dynamic read should emit ternary:\n{dyn_embed_read_js}"
        );

        assert!(
            cx.walk_place_with_flat_fields(
                &Root::Value(ValueId(0)),
                &[
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::Subslice {
                        from: 0,
                        to: 1,
                        from_end: false,
                    },
                ],
                Some(&ff_plan),
            )
            .is_err(),
            "subslice of committed FlatFields embedded array must decline"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end FlatFields analysis + lowering + Node execution test covering AABB inside Node, standalone [f64; 2], Repeat, ConstTree, reads, writes, and clones"
    )]
    fn end_to_end_flat_fields_aabb_inside_node_lowers_flat_and_executes_in_node() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RBlockId, RTerm, Root};
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{BinaryOp, Body, BodySemantic, ConstTree, FnBody};
        use mires_object::object::ItemKind;
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let mut interns = Interns::default();
        let f64_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let arr2_ty = TypeId(3);
        let aabb_ty = TypeId(4);
        let node_ty = TypeId(5);
        let ref_f64 = TypeId(6);
        let ref_mut_f64 = TypeId(7);
        let ref_u32 = TypeId(8);
        let tup_ret = TypeId(9);

        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_id = interns.intern_str("id");
        let s_aabb = interns.intern_str("AABB");
        let s_node = interns.intern_str("Node");

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            width: IntWidth::W32,
            signed: false,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_lower),
                            ty: arr2_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_upper),
                            ty: arr2_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_bbox),
                            ty: aabb_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: u32_ty,
                            offset: 32,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(node_ty)
            },
        });
        for (id, pointee, mutable) in [
            (ref_f64, f64_ty, false),
            (ref_mut_f64, f64_ty, true),
            (ref_u32, u32_ty, false),
        ] {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js,
            });
        }
        // Return tuple `(f64, f64, f64, f64, f64, f64, u32)` to observe all runtime values.
        let mut tup_js = JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(tup_ret)
        };
        let mut pos_fields = IndexVec::new();
        for (i, ty) in [f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, u32_ty]
            .into_iter()
            .enumerate()
        {
            pos_fields.push(FieldDescriptor {
                key: FieldKey::Index(i as u32),
                ty,
                offset: (i as u64) * 8,
            });
        }
        tup_js.shape = JsShape::PositionalFields(pos_fields);
        interns.types.insert(TypeDescriptor {
            id: tup_ret,
            name: None,
            kind: TypeKind::Tuple(vec![f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, u32_ty]),
            layout: LayoutFacts::sized(56, NonZeroU64::new(8).unwrap()),
            js: tup_js,
        });

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 42,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![f64_ty, f64_ty, f64_ty, f64_ty, u32_ty],
            result: tup_ret,
            abi: AbiSignature {
                parameters: 5,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let entry = RBlockId(0);
        let p_x = b.param(f64_ty, OriginId(0));
        let p_y = b.param(f64_ty, OriginId(0));
        let p_z = b.param(f64_ty, OriginId(0));
        let p_w = b.param(f64_ty, OriginId(0));
        let p_id = b.param(u32_ty, OriginId(0));

        // 1. Construct `lower = [x, y]` (`Aggregate`), `upper = [z; 2]` (`Repeat`),
        //    `aabb = AABB { lower, upper }`, `node = Node { bbox: aabb, id }`.
        let lower_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: arr2_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_x, p_y],
            },
            arr2_ty,
            OriginId(0),
        );
        let upper_rep = b.op(
            entry,
            OpKind::Repeat { v: p_z, count: 2 },
            arr2_ty,
            OriginId(0),
        );
        let aabb_val = b.op(
            entry,
            OpKind::Aggregate {
                ty: aabb_ty,
                variant: 0,
                active_field: None,
                fields: vec![lower_agg, upper_rep],
            },
            aabb_ty,
            OriginId(0),
        );
        let node_val = b.op(
            entry,
            OpKind::Aggregate {
                ty: node_ty,
                variant: 0,
                active_field: None,
                fields: vec![aabb_val, p_id],
            },
            node_ty,
            OriginId(0),
        );

        // 2. Store `node` in a cell, clone it via `Copy`, then mutate the cell's
        //    `node.bbox.lower[0] = p_w` and `node.bbox.upper[1] = p_x + p_y`.
        let c_node = b.cell(node_ty, false, OriginId(0));
        b.effect(entry, OpKind::CellAlloc(c_node), OriginId(0));
        b.effect(
            entry,
            OpKind::CellStore {
                cell: c_node,
                v: node_val,
            },
            OriginId(0),
        );
        let loaded_node = b.op(entry, OpKind::CellLoad(c_node), node_ty, OriginId(0));
        let cloned_node = b.op(entry, OpKind::Copy(loaded_node), node_ty, OriginId(0));

        let p_low0_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c_node),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_low0_mut,
                v: p_w,
            },
            OriginId(0),
        );
        let sum_xy = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_x,
                r: p_y,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let p_up1_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c_node),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 1,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_up1_mut,
                v: sum_xy,
            },
            OriginId(0),
        );

        // 3. Standalone `[f64; 2]` cell + clone + mutate original cell[0] = 99.5.
        let c_arr = b.cell(arr2_ty, false, OriginId(0));
        b.effect(entry, OpKind::CellAlloc(c_arr), OriginId(0));
        let arr_init = b.op(
            entry,
            OpKind::Aggregate {
                ty: arr2_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_x, p_w],
            },
            arr2_ty,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: c_arr,
                v: arr_init,
            },
            OriginId(0),
        );
        let loaded_arr = b.op(entry, OpKind::CellLoad(c_arr), arr2_ty, OriginId(0));
        let cloned_arr = b.op(entry, OpKind::Copy(loaded_arr), arr2_ty, OriginId(0));
        let c99 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(99.5_f64.to_bits()),
                width: IntWidth::W64,
            }),
            f64_ty,
            OriginId(0),
        );
        let p_arr0_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c_arr),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 2,
                    from_end: false,
                }],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_arr0_mut,
                v: c99,
            },
            OriginId(0),
        );

        // 4. Constant `Node { bbox: AABB { lower: [1.5, 2.5], upper: [3.5, 4.5] }, id: 7 }`.
        let const_node = b.op(
            entry,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Aggregate(vec![
                    ConstTree::Aggregate(vec![
                        ConstTree::Scalar {
                            bits: u128::from(1.5_f64.to_bits()),
                            width: IntWidth::W64,
                        },
                        ConstTree::Scalar {
                            bits: u128::from(2.5_f64.to_bits()),
                            width: IntWidth::W64,
                        },
                    ]),
                    ConstTree::Aggregate(vec![
                        ConstTree::Scalar {
                            bits: u128::from(3.5_f64.to_bits()),
                            width: IntWidth::W64,
                        },
                        ConstTree::Scalar {
                            bits: u128::from(4.5_f64.to_bits()),
                            width: IntWidth::W64,
                        },
                    ]),
                ]),
                ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                },
            ])),
            node_ty,
            OriginId(0),
        );

        // 5. Read back mutated cell, independent clone, standalone array clone, and const node.
        let read_leaf = |b: &mut FuncBuilder, root: Root, f_aabb: u32, idx: u64| {
            let p = b.op(
                entry,
                OpKind::BorrowView {
                    root,
                    path: vec![
                        Proj::Field {
                            field: 0,
                            ty: aabb_ty,
                        },
                        Proj::Field {
                            field: f_aabb,
                            ty: arr2_ty,
                        },
                        Proj::ConstantIndex {
                            offset: idx,
                            min_length: 2,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                ref_f64,
                OriginId(0),
            );
            b.op(entry, OpKind::Deref(p), f64_ty, OriginId(0))
        };
        let r_mut_low0 = read_leaf(&mut b, Root::Cell(c_node), 0, 0);
        let r_mut_up1 = read_leaf(&mut b, Root::Cell(c_node), 1, 1);
        let r_clone_low0 = read_leaf(&mut b, Root::Value(cloned_node), 0, 0);
        let r_clone_up1 = read_leaf(&mut b, Root::Value(cloned_node), 1, 1);
        let p_carr0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(cloned_arr),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 2,
                    from_end: false,
                }],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let r_clone_arr0 = b.op(entry, OpKind::Deref(p_carr0), f64_ty, OriginId(0));
        let r_const_up1 = read_leaf(&mut b, Root::Value(const_node), 1, 1);
        let p_id_read = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c_node),
                path: vec![Proj::Field {
                    field: 1,
                    ty: u32_ty,
                }],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let r_id = b.op(entry, OpKind::Deref(p_id_read), u32_ty, OriginId(0));

        let ret_tup = b.op(
            entry,
            OpKind::Aggregate {
                ty: tup_ret,
                variant: 0,
                active_field: None,
                fields: vec![
                    r_mut_low0,
                    r_mut_up1,
                    r_clone_low0,
                    r_clone_up1,
                    r_clone_arr0,
                    r_const_up1,
                    r_id,
                ],
            },
            tup_ret,
            OriginId(0),
        );
        b.terminate(entry, RTerm::Return(Some(ret_tup)));
        let func = b.finish();

        // Run real `FlatFieldsPlan::analyze` on the function to prove end-to-end discovery!
        let interns_arc = Arc::new(interns);
        let fn_name = JsName::new("node_aabb_work".to_owned());
        let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(crate::item::Linkage::internal());
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let jir = crate::item::LinkJir::from_decoded(
            summary.clone(),
            body.clone(),
            OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::clone(&interns_arc),
        );
        let mut table = BTreeMap::new();
        table.insert(
            fn_name.clone(),
            crate::item::LinkItem {
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: crate::item::Linkage::internal(),
                debug_path: "node_aabb_work".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        funcs_map.insert(fn_name.clone(), Ok(&func));
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let live = BTreeSet::from([fn_name.clone()]);
        let opts =
            crate::opts::Opts::default().with_optimizer(mires_object::opts::OptimizerConfig::on());

        let ff_plan =
            FlatFieldsPlan::analyze(&table, &funcs_map, &repr_bodies, &live, &opts, None, None);
        assert!(
            ff_plan
                .standalone_array(&interns_arc.types, arr2_ty)
                .is_some(),
            "[f64; 2] must commit as StandaloneArray"
        );
        assert!(
            ff_plan.struct_layout(&interns_arc.types, aabb_ty).is_some(),
            "AABB must commit as FlattenedStruct"
        );
        assert!(
            ff_plan.struct_layout(&interns_arc.types, node_ty).is_some(),
            "Node must commit as recursively FlattenedStruct"
        );

        let plans = crate::lower::WholeProgramPlans {
            flat_fields: Some(&ff_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let origins = OriginTable::empty(mires_object::jir::StrId(0));
        let verified = func
            .clone()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns_arc.types)
            .expect("verified func")
            .into_abi_rewritten_unchanged();
        let input = crate::lower::LowerInput {
            name: &fn_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: Some(&origins),
            origin_object: None,
            interns: &interns_arc,
            table: &interns_arc.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = crate::lower::lower_func_final_verified(
            &input,
            &verified,
            crate::lower::FinalPhase {
                abi: None,
                bigints: None,
            },
        )
        .expect("FlatFields end-to-end lowering must succeed");
        let js = jsast::stmt_to_string(&lowered.item.decl);

        assert!(
            !js.contains("Float64Array"),
            "FlatFields lowering must emit ZERO Float64Array:\n{js}"
        );
        assert!(
            !js.contains(".slice("),
            "FlatFields lowering must emit ZERO .slice():\n{js}"
        );
        assert!(
            !js.contains("bbox:") && !js.contains("lower:") && !js.contains("upper:"),
            "FlatFields lowering must emit ZERO nested bbox/lower/upper objects:\n{js}"
        );
        assert!(
            js.contains("bbox$upper$1"),
            "FlatFields lowering must emit flattened Node/AABB properties:\n{js}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             {js}\n\
             const out = node_aabb_work(10.5, 20.25, 30.0, 40.75, 42);\n\
             assert.deepStrictEqual(out, [40.75, 30.75, 10.5, 30.0, 10.5, 4.5, 42]);\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node executable must be available");
        assert!(
            output.status.success(),
            "Node execution failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node-executed test covering Field/SetField, StoreThrough, repeated bare-borrowed CellStore, and multi-use local FlatFieldsSub borrows"
    )]
    fn end_to_end_flat_fields_field_set_field_store_through_and_local_sub_borrow_node() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm, Root};
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{BinaryOp, Body, BodySemantic, ConstTree, FnBody};
        use mires_object::object::ItemKind;
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let mut interns = Interns::default();
        let f64_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let arr2_ty = TypeId(3);
        let aabb_ty = TypeId(4);
        let bbox_ty = TypeId(5);
        let node_ty = TypeId(6);
        let parent_ty = TypeId(7);
        let ref_mut_node = TypeId(8);
        let ref_mut_parent = TypeId(9);
        let ref_mut_bbox = TypeId(10);
        let ref_mut_aabb = TypeId(11);
        let ref_mut_arr2 = TypeId(12);
        let ref_f64 = TypeId(13);
        let ref_mut_f64 = TypeId(14);
        let ref_node = TypeId(15);
        let ref_u32 = TypeId(16);
        let tup_ret = TypeId(17);

        let s_min_x = interns.intern_str("min_x");
        let s_min_y = interns.intern_str("min_y");
        let s_max_x = interns.intern_str("max_x");
        let s_max_y = interns.intern_str("max_y");
        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_id = interns.intern_str("id");
        let s_bbox_t = interns.intern_str("BBox");
        let s_aabb_t = interns.intern_str("AABB");
        let s_node_t = interns.intern_str("Node");
        let s_parent_t = interns.intern_str("ParentNode");

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        let mut u32_js = JsFacts::plain(u32_ty);
        u32_js.shape = JsShape::Int(IntFacts {
            width: IntWidth::W32,
            signed: false,
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: u32_js,
        });
        interns.types.insert(TypeDescriptor {
            id: arr2_ty,
            name: None,
            kind: TypeKind::Array {
                element: f64_ty,
                length: 2,
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(arr2_ty)
            },
        });
        let mut aabb_fields = IndexVec::new();
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_lower),
            ty: arr2_ty,
            offset: 0,
        });
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_upper),
            ty: arr2_ty,
            offset: 16,
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb_t),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb_t,
                    fields: aabb_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        let mut bbox_fields = IndexVec::new();
        for (i, &sym) in [s_min_x, s_min_y, s_max_x, s_max_y].iter().enumerate() {
            bbox_fields.push(FieldDescriptor {
                key: FieldKey::Name(sym),
                ty: f64_ty,
                offset: (i as u64) * 8,
            });
        }
        interns.types.insert(TypeDescriptor {
            id: bbox_ty,
            name: Some(s_bbox_t),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 102,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_bbox_t,
                    fields: bbox_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(bbox_ty)
            },
        });
        let mut node_fields = IndexVec::new();
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_bbox),
            ty: bbox_ty,
            offset: 0,
        });
        node_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_id),
            ty: u32_ty,
            offset: 32,
        });
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: Some(s_node_t),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 103,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node_t,
                    fields: node_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(node_ty)
            },
        });
        let mut parent_fields = IndexVec::new();
        parent_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_bbox),
            ty: aabb_ty,
            offset: 0,
        });
        parent_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_id),
            ty: u32_ty,
            offset: 32,
        });
        interns.types.insert(TypeDescriptor {
            id: parent_ty,
            name: Some(s_parent_t),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 104,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_parent_t,
                    fields: parent_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(parent_ty)
            },
        });

        let mut add_ref = |id: TypeId, pt: TypeId, mutable: bool, form: PointerForm| {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js,
            });
        };
        add_ref(ref_mut_node, node_ty, true, PointerForm::Thin);
        add_ref(ref_mut_parent, parent_ty, true, PointerForm::Thin);
        add_ref(ref_mut_bbox, bbox_ty, true, PointerForm::Thin);
        add_ref(ref_mut_aabb, aabb_ty, true, PointerForm::Thin);
        add_ref(ref_mut_arr2, arr2_ty, true, PointerForm::Thin);
        add_ref(ref_f64, f64_ty, false, PointerForm::Slot);
        add_ref(ref_mut_f64, f64_ty, true, PointerForm::Slot);
        add_ref(ref_node, node_ty, false, PointerForm::Thin);
        add_ref(ref_u32, u32_ty, false, PointerForm::Slot);

        interns.types.insert(TypeDescriptor {
            id: tup_ret,
            name: None,
            kind: TypeKind::Tuple(vec![f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, u32_ty]),
            layout: LayoutFacts::sized(56, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(tup_ret)
            },
        });

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 200,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![ref_mut_node, ref_mut_parent, f64_ty, f64_ty],
            result: tup_ret,
            abi: AbiSignature {
                parameters: 4,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let p_node = b.param(ref_mut_node, OriginId(0));
        let p_parent = b.param(ref_mut_parent, OriginId(0));
        let p_x = b.param(f64_ty, OriginId(0));
        let p_y = b.param(f64_ty, OriginId(0));
        let entry = FuncBuilder::ENTRY;

        let mk_f64 = |b: &mut FuncBuilder, v: f64| {
            b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(v.to_bits()),
                    width: IntWidth::W64,
                }),
                f64_ty,
                OriginId(0),
            )
        };
        let mk_u32 = |b: &mut FuncBuilder, v: u32| {
            b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(v),
                    width: IntWidth::W32,
                }),
                u32_ty,
                OriginId(0),
            )
        };

        // 1. Multi-use local `BorrowView` on `n.bbox`: `let b = &mut n.bbox; b.min_x = x; b.max_x = y;`
        let b_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_node),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                ],
                mutable: true,
            },
            ref_mut_bbox,
            OriginId(0),
        );
        let p_b_min_x = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(b_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_b_min_x,
                v: p_x,
            },
            OriginId(0),
        );
        let p_b_max_x = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(b_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 2,
                        ty: f64_ty,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_b_max_x,
                v: p_y,
            },
            OriginId(0),
        );
        // Inline `Deref(b_ref)` followed by `OpKind::Field(0)` -> peels directly to `b_ref.bbox$min_x`!
        let b_val_inline = b.op(entry, OpKind::Deref(b_ref), bbox_ty, OriginId(0));
        let r_b_min_x = b.op(
            entry,
            OpKind::Field {
                base: b_val_inline,
                variant: None,
                field: 0,
            },
            f64_ty,
            OriginId(0),
        );

        // 2. Chained multi-use local `BorrowView` on `parent.bbox` -> `.lower` -> `[0], [1]`.
        let a_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_parent),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                ],
                mutable: true,
            },
            ref_mut_aabb,
            OriginId(0),
        );
        let lo_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(a_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                ],
                mutable: true,
            },
            ref_mut_arr2,
            OriginId(0),
        );
        let c1 = mk_f64(&mut b, 1.0);
        let c2 = mk_f64(&mut b, 2.0);
        let x_plus_1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_x,
                r: c1,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let y_plus_2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_y,
                r: c2,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let p_lo0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(lo_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_lo0,
                v: x_plus_1,
            },
            OriginId(0),
        );
        let p_lo1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(lo_ref),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_lo1,
                v: y_plus_2,
            },
            OriginId(0),
        );
        let p_read_lo0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(a_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let r_lo0 = b.op(entry, OpKind::Deref(p_read_lo0), f64_ty, OriginId(0));

        // 3. `OpKind::Field` chained peeling (`node.bbox.max_x`) + `OpKind::SetField` on `node_val.bbox`
        //    + `OpKind::StoreThrough` overwriting `*p_node = node_val`.
        let node_val = b.op(entry, OpKind::Deref(p_node), node_ty, OriginId(0));
        let node_copy = b.op(entry, OpKind::Copy(node_val), node_ty, OriginId(0));
        let inline_bbox = b.op(
            entry,
            OpKind::Field {
                base: node_copy,
                variant: None,
                field: 0,
            },
            bbox_ty,
            OriginId(0),
        );
        let r_peeled_max_x = b.op(
            entry,
            OpKind::Field {
                base: inline_bbox,
                variant: None,
                field: 2,
            },
            f64_ty,
            OriginId(0),
        );
        let c11 = mk_f64(&mut b, 11.0);
        let c22 = mk_f64(&mut b, 22.0);
        let c33 = mk_f64(&mut b, 33.0);
        let c44 = mk_f64(&mut b, 44.0);
        let new_bbox = b.op(
            entry,
            OpKind::Aggregate {
                ty: bbox_ty,
                variant: 0,
                active_field: None,
                fields: vec![c11, c22, c33, c44],
            },
            bbox_ty,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: node_copy,
                variant: None,
                field: 0,
                v: new_bbox,
            },
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_node,
                v: node_copy,
            },
            OriginId(0),
        );

        // 4. Repeated `CellStore` on a bare-borrowed `Node` cell (`cell_preserves_identity`).
        let c_node = b.cell_preserving_identity(node_ty, false, OriginId(0));
        b.effect(entry, OpKind::CellAlloc(c_node), OriginId(0));
        let id_7 = mk_u32(&mut b, 7);
        let id_99 = mk_u32(&mut b, 99);
        let c5 = mk_f64(&mut b, 5.0);
        let c6 = mk_f64(&mut b, 6.0);
        let bbox_a = b.op(
            entry,
            OpKind::Aggregate {
                ty: bbox_ty,
                variant: 0,
                active_field: None,
                fields: vec![c1, c2, c5, c6],
            },
            bbox_ty,
            OriginId(0),
        );
        let node_a = b.op(
            entry,
            OpKind::Aggregate {
                ty: node_ty,
                variant: 0,
                active_field: None,
                fields: vec![bbox_a, id_7],
            },
            node_ty,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: c_node,
                v: node_a,
            },
            OriginId(0),
        );
        let alias_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(c_node),
                path: Vec::new(),
                mutable: false,
            },
            ref_node,
            OriginId(0),
        );
        let bbox_b = b.op(
            entry,
            OpKind::Aggregate {
                ty: bbox_ty,
                variant: 0,
                active_field: None,
                fields: vec![c11, c22, c33, c44],
            },
            bbox_ty,
            OriginId(0),
        );
        let node_b = b.op(
            entry,
            OpKind::Aggregate {
                ty: node_ty,
                variant: 0,
                active_field: None,
                fields: vec![bbox_b, id_99],
            },
            node_ty,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: c_node,
                v: node_b,
            },
            OriginId(0),
        );
        // Read through `alias_ref`: must see `node_b` because `cell_preserves_identity` overwrote in place!
        let p_alias_max_y = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(alias_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                    Proj::Field {
                        field: 3,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let r_alias_max_y = b.op(entry, OpKind::Deref(p_alias_max_y), f64_ty, OriginId(0));
        let p_alias_id = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(alias_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let r_alias_id = b.op(entry, OpKind::Deref(p_alias_id), u32_ty, OriginId(0));
        // Read `n.bbox.min_x` and `p.bbox.lower[1]` back after all mutations.
        let p_n_min_x_after = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_node),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: bbox_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: f64_ty,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let r_n_min_x_after = b.op(entry, OpKind::Deref(p_n_min_x_after), f64_ty, OriginId(0));
        let p_lo1_after = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_parent),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let r_lo1_after = b.op(entry, OpKind::Deref(p_lo1_after), f64_ty, OriginId(0));

        let ret_tup = b.op(
            entry,
            OpKind::Aggregate {
                ty: tup_ret,
                variant: 0,
                active_field: None,
                fields: vec![
                    r_b_min_x,
                    r_peeled_max_x,
                    r_n_min_x_after,
                    r_lo0,
                    r_lo1_after,
                    r_alias_max_y,
                    r_alias_id,
                ],
            },
            tup_ret,
            OriginId(0),
        );
        b.terminate(entry, RTerm::Return(Some(ret_tup)));
        let func = b.finish();

        let interns_arc = Arc::new(interns);
        let fn_name = JsName::new("flat_work_124".to_owned());
        let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(crate::item::Linkage::internal());
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let jir = crate::item::LinkJir::from_decoded(
            summary.clone(),
            body.clone(),
            OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::clone(&interns_arc),
        );
        let mut table = BTreeMap::new();
        table.insert(
            fn_name.clone(),
            crate::item::LinkItem {
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: crate::item::Linkage::internal(),
                debug_path: "flat_work_124".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        funcs_map.insert(fn_name.clone(), Ok(&func));
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let live = BTreeSet::from([fn_name.clone()]);
        let opts =
            crate::opts::Opts::default().with_optimizer(mires_object::opts::OptimizerConfig::on());

        let ff_plan =
            FlatFieldsPlan::analyze(&table, &funcs_map, &repr_bodies, &live, &opts, None, None);
        assert!(ff_plan.struct_layout(&interns_arc.types, node_ty).is_some());
        assert!(ff_plan.struct_layout(&interns_arc.types, aabb_ty).is_some());
        assert!(ff_plan
            .struct_layout(&interns_arc.types, parent_ty)
            .is_some());

        let plans = crate::lower::WholeProgramPlans {
            flat_fields: Some(&ff_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let origins = OriginTable::empty(mires_object::jir::StrId(0));
        let verified = func
            .clone()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns_arc.types)
            .expect("verified func")
            .into_abi_rewritten_unchanged();
        let input = crate::lower::LowerInput {
            name: &fn_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: Some(&origins),
            origin_object: None,
            interns: &interns_arc,
            table: &interns_arc.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = crate::lower::lower_func_final_verified(
            &input,
            &verified,
            crate::lower::FinalPhase {
                abi: None,
                bigints: None,
            },
        )
        .expect("FlatFields lowering must succeed");
        let js = jsast::stmt_to_string(&lowered.item.decl);

        assert!(
            !js.contains("Float64Array") && !js.contains(".slice("),
            "must emit zero Float64Array / .slice():\n{js}"
        );
        assert!(
            !js.contains("overwrite"),
            "StoreThrough & repeated CellStore must inline leaf writes without __rt.overwrite:\n{js}"
        );
        assert!(
            !js.contains("{ min_x:") && !js.contains("bbox:"),
            "multi-use local BorrowView + inline Field peeling must allocate zero temp BBox objects:\n{js}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             {js}\n\
             const node = {{ bbox$min_x: 0, bbox$min_y: 0, bbox$max_x: 0, bbox$max_y: 0, id: 5 }};\n\
             const parent = {{ bbox$lower$0: 0, bbox$lower$1: 0, bbox$upper$0: 0, bbox$upper$1: 0, id: 8 }};\n\
             const out = flat_work_124(node, parent, 3.5, 9.25);\n\
             assert.deepStrictEqual(out, [3.5, 9.25, 11.0, 4.5, 11.25, 44.0, 99]);\n\
             assert.strictEqual(node.bbox$min_x, 11.0);\n\
             assert.strictEqual(node.bbox$min_y, 22.0);\n\
             assert.strictEqual(node.bbox$max_x, 33.0);\n\
             assert.strictEqual(node.bbox$max_y, 44.0);\n\
             assert.strictEqual(node.id, 5);\n\
             assert.strictEqual(parent.bbox$lower$0, 4.5);\n\
             assert.strictEqual(parent.bbox$lower$1, 11.25);\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node executable must be available");
        assert!(
            output.status.success(),
            "Node execution failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node-executed test covering dynamic Proj::Index on [f64; 2..=3] / embedded AABB and typed raw-pointer swap + offset on FlattenedStruct"
    )]
    fn end_to_end_flat_fields_dyn_index_and_typed_raw_ptrs_execute_in_node() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm, Root};
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{
            BinaryOp, Body, BodySemantic, CastKind, ConstTree, FnBody,
        };
        use mires_object::object::ItemKind;
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let mut interns = Interns::default();
        let f64_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let unit_ty = TypeId(4);
        let arr2_ty = TypeId(5);
        let arr3_ty = TypeId(6);
        let aabb_ty = TypeId(7);
        let item_ty = TypeId(8);
        let slice_item_ty = TypeId(9);
        let ref_mut_arr2 = TypeId(10);
        let ref_mut_arr3 = TypeId(11);
        let ref_mut_aabb = TypeId(12);
        let ref_mut_slice_item = TypeId(13);
        let raw_mut_slice_item = TypeId(14);
        let raw_mut_item = TypeId(15);
        let raw_const_item = TypeId(16);
        let raw_const_unit = TypeId(17);
        let ref_f64 = TypeId(18);
        let ref_mut_f64 = TypeId(19);
        let ref_u32 = TypeId(20);
        let tup_ret = TypeId(21);

        let s_lower = interns.intern_str("lower");
        let s_upper = interns.intern_str("upper");
        let s_bbox = interns.intern_str("bbox");
        let s_id = interns.intern_str("id");
        let s_aabb = interns.intern_str("AABB");
        let s_item = interns.intern_str("Item");
        let sym_typed_swap = interns.intern_str("typed_swap_nonoverlapping");

        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(f64_ty),
        });
        for tid in [u32_ty, usize_ty] {
            let mut js = JsFacts::plain(tid);
            js.shape = JsShape::Int(IntFacts {
                width: IntWidth::W32,
                signed: false,
            });
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js,
            });
        }
        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        for (tid, len) in [(arr2_ty, 2u64), (arr3_ty, 3u64)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Array {
                    element: f64_ty,
                    length: len,
                },
                layout: LayoutFacts::sized(8 * len, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(tid)
                },
            });
        }
        let mut aabb_fields = IndexVec::new();
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_lower),
            ty: arr2_ty,
            offset: 0,
        });
        aabb_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_upper),
            ty: arr2_ty,
            offset: 16,
        });
        interns.types.insert(TypeDescriptor {
            id: aabb_ty,
            name: Some(s_aabb),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 10,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_aabb,
                    fields: aabb_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(aabb_ty)
            },
        });
        let mut item_fields = IndexVec::new();
        item_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_bbox),
            ty: aabb_ty,
            offset: 0,
        });
        item_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_id),
            ty: u32_ty,
            offset: 32,
        });
        interns.types.insert(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 10,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: item_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(item_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: slice_item_ty,
            name: None,
            kind: TypeKind::Slice(item_ty),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(slice_item_ty)
            },
        });

        {
            let mut add_ref = |id: TypeId, pt: TypeId, mutable: bool, form: PointerForm| {
                let mut js = JsFacts::plain(id);
                js.shape = JsShape::Pointer(form);
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: pt,
                        mutable,
                    },
                    layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                    js,
                });
            };
            add_ref(ref_mut_arr2, arr2_ty, true, PointerForm::Thin);
            add_ref(ref_mut_arr3, arr3_ty, true, PointerForm::Thin);
            add_ref(ref_mut_aabb, aabb_ty, true, PointerForm::Thin);
            add_ref(
                ref_mut_slice_item,
                slice_item_ty,
                true,
                PointerForm::FatSlice,
            );
            add_ref(ref_f64, f64_ty, false, PointerForm::Slot);
            add_ref(ref_mut_f64, f64_ty, true, PointerForm::Slot);
            add_ref(ref_u32, u32_ty, false, PointerForm::Slot);
        }
        {
            let mut add_raw = |id: TypeId, pt: TypeId, mutable: bool, form: PointerForm| {
                let mut js = JsFacts::plain(id);
                js.shape = JsShape::Pointer(form);
                interns.types.insert(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::RawPointer {
                        pointee: pt,
                        mutable,
                    },
                    layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                    js,
                });
            };
            add_raw(
                raw_mut_slice_item,
                slice_item_ty,
                true,
                PointerForm::FatSlice,
            );
            add_raw(raw_mut_item, item_ty, true, PointerForm::Slot);
            add_raw(raw_const_item, item_ty, false, PointerForm::Slot);
            add_raw(raw_const_unit, unit_ty, false, PointerForm::Slot);
        }

        interns.types.insert(TypeDescriptor {
            id: tup_ret,
            name: None,
            kind: TypeKind::Tuple(vec![f64_ty, f64_ty, f64_ty, f64_ty, f64_ty, u32_ty, u32_ty]),
            layout: LayoutFacts::sized(56, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(tup_ret)
            },
        });

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash: 201,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![
                ref_mut_arr2,
                ref_mut_arr3,
                ref_mut_aabb,
                ref_mut_slice_item,
                usize_ty,
                usize_ty,
                f64_ty,
            ],
            result: tup_ret,
            abi: AbiSignature {
                parameters: 7,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let p_arr2 = b.param(ref_mut_arr2, OriginId(0));
        let p_arr3 = b.param(ref_mut_arr3, OriginId(0));
        let p_aabb = b.param(ref_mut_aabb, OriginId(0));
        let p_items = b.param(ref_mut_slice_item, OriginId(0));
        let p_axis2 = b.param(usize_ty, OriginId(0));
        let p_axis3 = b.param(usize_ty, OriginId(0));
        let p_new_val = b.param(f64_ty, OriginId(0));
        let entry = FuncBuilder::ENTRY;

        let mk_f64 = |b: &mut FuncBuilder, v: f64| {
            b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(v.to_bits()),
                    width: IntWidth::W64,
                }),
                f64_ty,
                OriginId(0),
            )
        };
        let c1_usize = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            OriginId(0),
        );
        let c10 = mk_f64(&mut b, 10.0);
        let c20 = mk_f64(&mut b, 20.0);
        let val_plus_10 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_new_val,
                r: c10,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );
        let val_plus_20 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p_new_val,
                r: c20,
                ty: f64_ty,
            },
            f64_ty,
            OriginId(0),
        );

        // 1. Dynamic `Proj::Index` read + write on standalone `[f64; 2]`
        let p_r2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_arr2),
                path: vec![Proj::Deref, Proj::Index(p_axis2)],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let old2 = b.op(entry, OpKind::Deref(p_r2), f64_ty, OriginId(0));
        let p_w2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_arr2),
                path: vec![Proj::Deref, Proj::Index(p_axis2)],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_w2,
                v: p_new_val,
            },
            OriginId(0),
        );

        // 2. Dynamic `Proj::Index` read + write on standalone `[f64; 3]`
        let p_r3 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_arr3),
                path: vec![Proj::Deref, Proj::Index(p_axis3)],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let old3 = b.op(entry, OpKind::Deref(p_r3), f64_ty, OriginId(0));
        let p_w3 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_arr3),
                path: vec![Proj::Deref, Proj::Index(p_axis3)],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_w3,
                v: val_plus_10,
            },
            OriginId(0),
        );

        // 3. Dynamic `Proj::Index` read + write on embedded `aabb.lower[axis2]`
        let p_r_emb = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_aabb),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::Index(p_axis2),
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let old_emb = b.op(entry, OpKind::Deref(p_r_emb), f64_ty, OriginId(0));
        let p_w_emb = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_aabb),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::Index(p_axis2),
                ],
                mutable: true,
            },
            ref_mut_f64,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p_w_emb,
                v: val_plus_20,
            },
            OriginId(0),
        );

        // 4. Typed raw pointers on `Item` slice: `RawView` + `PtrToPtr` (`*mut [Item] -> *mut Item`)
        //    + `BinaryOp::Offset` + `typed_swap_nonoverlapping::<Item>(p0, p1)`!
        let raw_slice = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(p_items),
                path: vec![Proj::Deref],
                mutable: true,
            },
            raw_mut_slice_item,
            OriginId(0),
        );
        let p0 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: raw_mut_slice_item,
                to: raw_mut_item,
            },
            raw_mut_item,
            OriginId(0),
        );
        let p1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p0,
                r: c1_usize,
                ty: raw_mut_item,
            },
            raw_mut_item,
            OriginId(0),
        );
        let _erased = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p0,
                from: raw_mut_item,
                to: raw_const_unit,
            },
            raw_const_unit,
            OriginId(0),
        );
        b.effect(
            entry,
            OpKind::Intrinsic {
                name: sym_typed_swap,
                types: vec![item_ty],
                args: vec![p0, p1],
                fallback: None,
                track_caller: mires_object::jir::CallerLocation::None,
            },
            OriginId(0),
        );

        // Read back swapped items[0] and items[1] leaves.
        let p_s0_low0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_items),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let s0_low0 = b.op(entry, OpKind::Deref(p_s0_low0), f64_ty, OriginId(0));
        let p_s1_low0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_items),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: aabb_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: arr2_ty,
                    },
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            ref_f64,
            OriginId(0),
        );
        let s1_low0 = b.op(entry, OpKind::Deref(p_s1_low0), f64_ty, OriginId(0));
        let p_s0_id = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_items),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let s0_id = b.op(entry, OpKind::Deref(p_s0_id), u32_ty, OriginId(0));
        let p_s1_id = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p_items),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let s1_id = b.op(entry, OpKind::Deref(p_s1_id), u32_ty, OriginId(0));

        let ret_tup = b.op(
            entry,
            OpKind::Aggregate {
                ty: tup_ret,
                variant: 0,
                active_field: None,
                fields: vec![old2, old3, old_emb, s0_low0, s1_low0, s0_id, s1_id],
            },
            tup_ret,
            OriginId(0),
        );
        b.terminate(entry, RTerm::Return(Some(ret_tup)));
        let func = b.finish();

        let interns_arc = Arc::new(interns);
        let fn_name = JsName::new("flat_work_35".to_owned());
        let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(crate::item::Linkage::internal());
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let jir = crate::item::LinkJir::from_decoded(
            summary.clone(),
            body.clone(),
            OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::clone(&interns_arc),
        );
        let mut table = BTreeMap::new();
        table.insert(
            fn_name.clone(),
            crate::item::LinkItem {
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: crate::item::Linkage::internal(),
                debug_path: "flat_work_35".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<&Func, crate::jir::decline::Decline>> =
            BTreeMap::new();
        funcs_map.insert(fn_name.clone(), Ok(&func));
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let live = BTreeSet::from([fn_name.clone()]);
        let opts =
            crate::opts::Opts::default().with_optimizer(mires_object::opts::OptimizerConfig::on());

        let ff_plan =
            FlatFieldsPlan::analyze(&table, &funcs_map, &repr_bodies, &live, &opts, None, None);
        assert!(ff_plan
            .standalone_array(&interns_arc.types, arr2_ty)
            .is_some());
        assert!(ff_plan
            .standalone_array(&interns_arc.types, arr3_ty)
            .is_some());
        assert!(ff_plan.struct_layout(&interns_arc.types, aabb_ty).is_some());
        assert!(ff_plan.struct_layout(&interns_arc.types, item_ty).is_some());

        let plans = crate::lower::WholeProgramPlans {
            flat_fields: Some(&ff_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let origins = OriginTable::empty(mires_object::jir::StrId(0));
        let verified = func
            .clone()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns_arc.types)
            .expect("verified func")
            .into_abi_rewritten_unchanged();
        let input = crate::lower::LowerInput {
            name: &fn_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: Some(&origins),
            origin_object: None,
            interns: &interns_arc,
            table: &interns_arc.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = crate::lower::lower_func_final_verified(
            &input,
            &verified,
            crate::lower::FinalPhase {
                abi: None,
                bigints: None,
            },
        )
        .expect("FlatFields dyn-index + typed raw ptr lowering must succeed");
        let js = jsast::stmt_to_string(&lowered.item.decl);

        assert!(
            !js.contains("Float64Array") && !js.contains(".slice("),
            "must emit zero Float64Array / .slice():\n{js}"
        );
        assert!(
            js.contains("=== 0") && js.contains("=== 1"),
            "must emit compact ternary / if-else for dynamic index:\n{js}"
        );
        assert!(
            js.contains("bbox$lower$0"),
            "must emit flattened Item properties in swap and reads:\n{js}"
        );

        let script = format!(
            "const assert = require('assert');\n\
             const __rt = {{\n\
               offset(p, n) {{ return {{ $b: p.$b, $o: p.$o + n }}; }},\n\
               erase_indirect(p) {{ return p; }},\n\
               note_prefix(obj) {{ return obj; }},\n\
               _put(b, o, v) {{ b[o] = v; }},\n\
               swap(a, b) {{ const t = a.$b[a.$o]; a.$b[a.$o] = b.$b[b.$o]; b.$b[b.$o] = t; }},\n\
             }};\n\
             {js}\n\
             for (const [axis2, axis3] of [[0, 0], [1, 1], [0, 2], [1, 2]]) {{\n\
               const arr2 = {{ _0: 1.5, _1: 2.5 }};\n\
               const arr3 = {{ _0: 10.0, _1: 20.0, _2: 30.0 }};\n\
               const aabb = {{ lower$0: 100.0, lower$1: 200.0, upper$0: 300.0, upper$1: 400.0 }};\n\
               const it0 = {{ bbox$lower$0: 1, bbox$lower$1: 2, bbox$upper$0: 3, bbox$upper$1: 4, id: 11 }};\n\
               const it1 = {{ bbox$lower$0: 5, bbox$lower$1: 6, bbox$upper$0: 7, bbox$upper$1: 8, id: 22 }};\n\
               const items = {{ $b: [it0, it1], $o: 0, $l: 2 }};\n\
               const out = flat_work_35(arr2, arr3, aabb, items, axis2, axis3, 7.25);\n\
               const expOld2 = axis2 === 0 ? 1.5 : 2.5;\n\
               const expOld3 = axis3 === 0 ? 10.0 : axis3 === 1 ? 20.0 : 30.0;\n\
               const expOldEmb = axis2 === 0 ? 100.0 : 200.0;\n\
               assert.deepStrictEqual(out, [expOld2, expOld3, expOldEmb, 5, 1, 22, 11]);\n\
               assert.strictEqual(axis2 === 0 ? arr2._0 : arr2._1, 7.25);\n\
               assert.strictEqual(axis2 === 0 ? arr2._1 : arr2._0, axis2 === 0 ? 2.5 : 1.5);\n\
               assert.strictEqual(axis3 === 0 ? arr3._0 : axis3 === 1 ? arr3._1 : arr3._2, 17.25);\n\
               assert.strictEqual(axis2 === 0 ? aabb.lower$0 : aabb.lower$1, 27.25);\n\
               assert.strictEqual(items.$b[0].bbox$lower$0, 5);\n\
               assert.strictEqual(items.$b[0].bbox$upper$1, 8);\n\
               assert.strictEqual(items.$b[0].id, 22);\n\
               assert.strictEqual(items.$b[1].bbox$lower$0, 1);\n\
               assert.strictEqual(items.$b[1].bbox$upper$1, 4);\n\
               assert.strictEqual(items.$b[1].id, 11);\n\
             }}\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node executable must be available");
        assert!(
            output.status.success(),
            "Node execution failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
