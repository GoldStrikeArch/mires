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

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::Proj;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, OFF};
use mires_object::jir::types::{FieldKey, TypeId, TypeKind, TypeTable};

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
    /// `write_indirect`).
    IndirectAggregate,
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
    /// Rust layout byte offset of this field within its enclosing container.
    pub field_offset: u64,
    /// Byte size of the enclosing container type (used to size synthetic address granules for
    /// structs larger than the 16-byte minimum granule).
    pub parent_size: u64,
    /// Whether this field requires explicit `$bo` address metadata even at `field_offset == 0`
    /// and `parent_size <= 16`: true for numeric tuple indexes (`$o: 0/1/...`, where numeric
    /// indexing would otherwise be misinterpreted as array stride) or offset-0 indirect fields of
    /// non-transparent structs/tuples needing explicit `$bo: 0` so `addr()` resolves against the
    /// parent container instead of dereferencing `$f: 1`.
    pub needs_zero_offset_addr_meta: bool,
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
    /// One UTF-16 code unit read out of an immutable `&[u16]` backed by a bare JS `string`
    /// (`Utf16StrPlan`): reads as `str_expr.charCodeAt(idx_expr)`.
    Utf16CodeUnit { str_expr: Expr, idx_expr: Expr },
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
}

impl Walk {
    /// Returns `true` when the final projection landed on a `heap.smi_u32_fields` `u32` field.
    #[must_use]
    pub const fn is_smi_u32(&self) -> bool {
        self.meta.is_smi_u32()
    }
}

/// Mutable walk cursor threaded across projection steps in [`JsCx::walk_place`].
struct WalkState {
    current: JsPlace,
    ty: TypeId,
    variant: Option<u32>,
    carry: DerefCarry,
    meta: PlaceMeta,
    track_addr: bool,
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
