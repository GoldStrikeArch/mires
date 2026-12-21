//! Places: the JavaScript that reads and writes the storage named by a [`Root`] and a [`Proj`]
//! path.
//!
//! `Deref` picks the pointer form from the type table, `Field` asks `TypeTable::field`,
//! `Index`/`ConstantIndex`/`Subslice` spell element and window reads, and `Downcast` is a no-op;
//! the walk produces a `JsPlace`, builds references and raw pointers by running backwards
//! (`borrow_view`/`raw_view`), and applies the write-through rules.

use std::collections::BTreeSet;

use crate::jir::decline::OpClass;
use crate::opt::dynamic_witness::{self, WitnessPass};
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr::{self, BUF, META, OFF, PTR};
use mires_object::jir::semantic::{CastKind, DropGlue};
use mires_object::jir::types::{AdtKind, FieldKey, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::ptr::cast_aggregate::FieldRawViewMode;
use super::ptr::WindowSlotExpr;
use super::value::{self, field_expr, is_slot, is_slot_pointee};
use super::{decline, shim_call, JsCx, Res};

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
    /// Whether this field was projected by numeric tuple index (`$o: 0/1/...`), where numeric
    /// indexing would otherwise be misinterpreted as array stride.
    pub is_tuple_idx: bool,
    /// Whether an offset-0 indirect field belongs to a non-transparent struct/tuple that needs an
    /// explicit `$bo: 0` tag so `addr()` resolves against the parent container instead of
    /// dereferencing `$f: 1`.
    pub parent_needs_bo0: bool,
}

impl FieldPlaceMeta {
    const fn needs_addr_meta(&self) -> bool {
        self.field_offset > 0 || self.parent_size > 16 || self.is_tuple_idx || self.parent_needs_bo0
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
    /// A JS assignment target: a local, a property, an element, or the `p.buf[p.off]` a pointer
    /// names.
    Var(Expr),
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
                .get(variant.unwrap_or(0) as usize)
                .map(|v| v.fields.as_slice()),
            mires_object::jir::types::AdtKind::Opaque => None,
        },
        _ => Some(d.js.fields.as_slice()),
    })
}

impl<'a> JsCx<'a> {
    /// The place a root names, before any projection: an SSA value's storage or a cell.
    pub fn root_place(&mut self, root: &Root, path_is_empty: bool) -> Res<(JsPlace, TypeId)> {
        match root {
            Root::Value(v) => {
                let ty = self.ty_of(*v)?;
                if self.is_soa_boxed_value(*v) {
                    let name = self.name_of(*v).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            format!("SoA-boxed value {} has no name", v.0),
                        )
                    })?;
                    return Ok((
                        JsPlace::SoaElem {
                            buf: jsast::id(name),
                            off: jsast::num(0),
                            elem_ty: ty,
                            sub_path: Vec::new(),
                        },
                        ty,
                    ));
                }
                if path_is_empty && self.soa_layout(ty).is_some() {
                    return Err(decline(
                        OpClass::Place,
                        format!("unboxed SoA value {} reached empty-path root_place", v.0),
                    ));
                }
                let expr = self.expr_of(*v)?;
                Ok((JsPlace::Var(expr), ty))
            }
            Root::Cell(cell) => {
                let ty = self.cell_ty(*cell)?;
                if self.is_soa_boxed_cell(*cell) {
                    let name = self.cell_name(*cell)?.to_owned();
                    return Ok((
                        JsPlace::SoaElem {
                            buf: jsast::id(name),
                            off: jsast::num(0),
                            elem_ty: ty,
                            sub_path: Vec::new(),
                        },
                        ty,
                    ));
                }
                Ok((JsPlace::Var(self.cell_expr(*cell)?), ty))
            }
        }
    }

    /// Whether `v` is an inlined `BorrowView`/`RawView` whose place walk lands inside an SoA
    /// element (`JsPlace::SoaElem`). Used to unfold chained `&mut vec[i].sub` -> `&mut s.field`
    /// views in `walk_place` without materializing a forbidden sub-aggregate reference.
    fn is_inline_soa_view(&self, mut v: ValueId) -> bool {
        if self.soa.is_none_or(crate::plan::soa_vec::SoaPlan::is_empty) {
            return false;
        }
        for _ in 0..8 {
            if !self.is_inline(v) {
                return false;
            }
            let Some(Op {
                kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                ..
            }) = self.def_of(v)
            else {
                return false;
            };
            if let Root::Value(inner_v) = root {
                if self.state.has_soa_elem_or_sub(*inner_v) {
                    return true;
                }
            }
            if let Some(mut cur_ty) = self.func.root_ty(*root) {
                for step in path {
                    let peeled = self.table.peeled(cur_ty);
                    match step {
                        Proj::Deref => {
                            if let Some(pointee) = value::pointee_of(self.table, cur_ty) {
                                if self.soa_layout(pointee).is_some() {
                                    return true;
                                }
                                cur_ty = pointee;
                            } else {
                                break;
                            }
                        }
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            if let Some(
                                TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. },
                            ) = self.table.get(peeled).map(|d| &d.kind)
                            {
                                if self.soa_layout(*elem).is_some() {
                                    return true;
                                }
                                cur_ty = *elem;
                            } else {
                                break;
                            }
                        }
                        Proj::Field { ty, .. } => {
                            if self.soa_layout(*ty).is_some() {
                                return true;
                            }
                            cur_ty = *ty;
                        }
                        Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                    }
                }
            }
            match (root, path.first()) {
                (Root::Value(inner_v), Some(Proj::Deref)) => v = *inner_v,
                _ => return false,
            }
        }
        false
    }

    /// The place walk (`place.rs::walk_place`).
    pub fn walk_place(&mut self, root: &Root, path: &[Proj]) -> Res<Walk> {
        self.walk_place_with(root, path, false)
    }

    fn walk_place_with(&mut self, root: &Root, path: &[Proj], track_addr: bool) -> Res<Walk> {
        if let Some(walk) = self.try_walk_byte_view_place(root, path)? {
            return Ok(walk);
        }
        let (current, ty, meta, start_step) = match (root, path.first()) {
            (Root::Value(v), Some(Proj::Deref)) if self.state.has_soa_elem_or_sub(*v) => {
                let pointee = value::pointee_of(self.table, self.ty_of(*v)?)
                    .ok_or_else(|| decline(OpClass::Place, "SoA view without pointee"))?;
                let place = match self.state.soa_binding(*v).cloned() {
                    Some(super::SoaBinding::SubField(r)) => JsPlace::SoaElem {
                        buf: r.buf,
                        off: r.off,
                        elem_ty: r.elem_ty,
                        sub_path: r.sub_path,
                    },
                    Some(super::SoaBinding::Elem(r)) => JsPlace::SoaElem {
                        buf: r.buf,
                        off: r.off,
                        elem_ty: pointee,
                        sub_path: Vec::new(),
                    },
                    _ => unreachable!("checked has_soa_elem_or_sub"),
                };
                (place, pointee, PlaceMeta::Plain, 1usize)
            }
            (Root::Value(v), Some(Proj::Deref)) if self.is_inline_soa_view(*v) => {
                let Some(Op {
                    kind:
                        OpKind::BorrowView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        }
                        | OpKind::RawView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        },
                    ..
                }) = self.def_of(*v)
                else {
                    unreachable!("checked by is_inline_soa_view")
                };
                let inner = self.walk_place(inner_root, inner_path)?;
                let meta = if inner.meta.is_object_value() {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                (inner.place, inner.ty, meta, 1usize)
            }
            (Root::Value(v), Some(_))
                if !self.byte_views.raw_byte_derefs()
                    && self.is_inline(*v)
                    && self.is_pod_flat_alias_field(*v) =>
            {
                if let Some((root_base, total_off, width, sub_ty)) =
                    self.peel_inline_pod_flat_sub_value(*v)
                {
                    let buf = self.expr_of(root_base)?;
                    (
                        JsPlace::FlatSub {
                            buf,
                            off: jsast::num(total_off as f64),
                            width,
                            ty: sub_ty,
                        },
                        sub_ty,
                        PlaceMeta::Plain,
                        0usize,
                    )
                } else {
                    let (current, ty) = self.root_place(root, path.is_empty())?;
                    let meta = if matches!(root, Root::Value(_)) && is_object(self.table, ty) {
                        PlaceMeta::ObjectValue
                    } else {
                        PlaceMeta::Plain
                    };
                    (current, ty, meta, 0usize)
                }
            }
            _ => {
                let (current, ty) = self.root_place(root, path.is_empty())?;
                // An SSA value has no storage of its own: an aggregate one is held as the object.
                let meta = if matches!(root, Root::Value(_)) && is_object(self.table, ty) {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                (current, ty, meta, 0usize)
            }
        };
        let mut state = WalkState {
            current,
            ty,
            variant: None,
            carry: DerefCarry::None,
            meta,
        };

        for (step, proj) in path.iter().enumerate().skip(start_step) {
            let prev_meta = std::mem::take(&mut state.meta);
            let carried = std::mem::replace(&mut state.carry, DerefCarry::None);
            let has_more = step + 1 < path.len();

            match proj {
                Proj::Deref => self.step_deref(root, step, &mut state)?,
                Proj::Field {
                    field,
                    ty: field_ty,
                } => self.step_field(
                    *field, *field_ty, carried, prev_meta, has_more, track_addr, &mut state,
                )?,
                Proj::Index(index) => self.step_index(
                    root, step, *index, carried, has_more, track_addr, &mut state,
                )?,
                Proj::ConstantIndex {
                    offset: idx_offset,
                    from_end,
                    ..
                } => self.step_constant_index(
                    root,
                    step,
                    *idx_offset,
                    *from_end,
                    carried,
                    has_more,
                    track_addr,
                    &mut state,
                )?,
                Proj::Subslice { from, to, from_end } => {
                    self.step_subslice(*from, *to, *from_end, &mut state)?;
                }
                Proj::Downcast { variant: index } => {
                    Self::step_downcast(*index, carried, prev_meta, &mut state);
                }
            }
        }
        Ok(Walk {
            place: state.current,
            ty: state.ty,
            meta: state.meta,
        })
    }

    /// Each JS code unit of a byte view is one byte, even inside a multibyte character.
    fn try_walk_byte_view_place(&mut self, root: &Root, path: &[Proj]) -> Res<Option<Walk>> {
        let (
            Root::Value(view),
            [Proj::Deref, step @ (Proj::Index(_) | Proj::ConstantIndex { .. })],
        ) = (root, path)
        else {
            return Ok(None);
        };
        let Some(bv) = self.byte_view(*view) else {
            return Ok(None);
        };
        let table = self.table;
        let (base, off, index) = match bv {
            super::ByteView::FullSlice { .. } => {
                let string = self.expr_of(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => jsast::binary(
                        BinOp::Sub,
                        jsast::member(string.clone(), "length"),
                        jsast::num(*offset as f64),
                    ),
                    _ => unreachable!("matched above"),
                };
                (string, None, index)
            }
            super::ByteView::VarSlice { .. } => {
                let base = self.byte_view_base_expr(bv, *view)?;
                let off = self.byte_view_off_expr(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => {
                        let len = self.byte_view_len_expr(*view)?;
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, len, jsast::num(*offset as f64)),
                            jsast::num(0),
                        )
                    }
                    _ => unreachable!("matched above"),
                };
                (base, Some(off), index)
            }
            super::ByteView::ThinPtr { .. } => {
                let Some(arr_len) = super::byte_view_analysis::is_immutable_byte_array_ptr(
                    table,
                    self.ty_of(*view)?,
                ) else {
                    return Ok(None);
                };
                let base = self.byte_view_base_expr(bv, *view)?;
                let off = self.byte_view_off_expr(*view)?;
                let index = match step {
                    Proj::Index(index) => self.expr_of(*index)?,
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => jsast::num(*offset as f64),
                    Proj::ConstantIndex { offset, .. } => {
                        jsast::num(arr_len.saturating_sub(*offset) as f64)
                    }
                    _ => unreachable!("matched above"),
                };
                (base, Some(off), index)
            }
        };
        let total = match off {
            None => index,
            Some(Expr::Num(0.0)) => index,
            Some(off) if matches!(index, Expr::Num(n) if n == 0.0) => off,
            Some(off) => jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Add, off, index),
                jsast::num(0),
            ),
        };
        let pointee = value::pointee_of(table, self.ty_of(*view)?)
            .ok_or_else(|| decline(OpClass::Place, "a byte view that is not a pointer"))?;
        let element = self.element_ty(pointee)?;
        Ok(Some(Walk {
            place: JsPlace::Var(jsast::method_call(base, "charCodeAt", vec![total])),
            ty: element,
            meta: PlaceMeta::Plain,
        }))
    }

    fn step_deref(&mut self, root: &Root, step: usize, state: &mut WalkState) -> Res<()> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, state.ty) else {
            return Err(decline(
                OpClass::Place,
                format!(
                    "deref of non-pointer {:?} at projection {step} from {root:?}",
                    state.ty
                ),
            ));
        };
        // Nothing inside a place with no storage has storage either, and a pointer read out of no
        // storage is `undefined`.
        if matches!(state.current, JsPlace::Unit(_)) {
            state.current = JsPlace::Unit(jsast::undefined());
            state.ty = pointee;
            state.variant = None;
            return Ok(());
        }
        if self.soa_layout(pointee).is_some() {
            let cached = (step == 0)
                .then(|| match root {
                    Root::Value(v) => self
                        .state
                        .soa_ref(*v)
                        .map(|r| super::ptr::SlotParts::new(r.buf.clone(), r.off.clone())),
                    Root::Cell(_) => None,
                })
                .flatten();
            let super::ptr::SlotParts { buf, off } = match cached {
                Some(slot) => slot,
                None => {
                    let value = self.read_place(&state.current);
                    self.soa_unpack_slot_expr_for_place(value)
                }
            };
            state.current = JsPlace::SoaElem {
                buf,
                off,
                elem_ty: pointee,
                sub_path: Vec::new(),
            };
            state.meta = PlaceMeta::Plain;
            state.ty = pointee;
            state.variant = None;
            return Ok(());
        }
        let value = self.read_place(&state.current);
        let shape = table.peeled(pointee);
        state.current = match value::kind(table, shape) {
            Some(TypeKind::Dynamic { .. }) => {
                state.meta = PlaceMeta::FatIdentity(value.clone());
                JsPlace::Deref(jsast::member(value, PTR))
            }
            Some(TypeKind::Slice(element)) => {
                if self.byte_views.raw_byte_derefs() && value::is_raw(table, state.ty) {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(table, *element)
                    {
                        state.carry = DerefCarry::RawByteSlice { signed: *signed };
                    }
                }
                state.meta = PlaceMeta::FatIdentity(value.clone());
                JsPlace::Deref(value)
            }
            Some(TypeKind::Str) => {
                state.meta = PlaceMeta::Str(if value::is_mutable_ptr(table, state.ty) {
                    StrPlace::Fat {
                        mutable: true,
                        identity: Some(value.clone()),
                    }
                } else if self.is_fat_str_ptr(state.ty) {
                    StrPlace::Fat {
                        mutable: false,
                        identity: Some(value.clone()),
                    }
                } else {
                    StrPlace::Thin {
                        identity: value.clone(),
                    }
                });
                JsPlace::Deref(value)
            }
            _ if table.unsized_tail(shape).is_some() => {
                let is_raw_tail = value::is_raw(table, state.ty);
                let (raw, value) = if is_raw_tail {
                    (Some(value.clone()), self.raw_to_ref(pointee, value))
                } else {
                    (None, value)
                };
                state.meta = PlaceMeta::FatIdentity(value.clone());
                state.carry = DerefCarry::UnsizedTail {
                    meta: jsast::member(value.clone(), META),
                    raw,
                };
                JsPlace::Deref(jsast::member(value, PTR))
            }
            _ if is_slot(table, state.ty) && self.flat_i64_array_info(shape).is_some() => {
                return Err(decline(
                    OpClass::Place,
                    "slot pointer dereference of committed FlatI64Array",
                ));
            }
            _ if is_slot(table, state.ty) && self.flat_array_shape(shape).is_some() => {
                let (element, length) = self.flat_array_shape(shape).expect("checked");
                let pod_flat = self.pod_flat_layout(shape).map(|l| l.elem);
                JsPlace::Array {
                    pointer: value,
                    element,
                    length,
                    pod_flat,
                }
            }
            // Dereferencing a pointer to a zero-sized pointee (e.g. `*const ()`,
            // `&mut MaybeUninit<()>`, `Box<MaybeUninit<()>>`) has no storage; its address is
            // the pointer value itself, reading it is `undefined`, and writing it is a no-op.
            _ if table.is_zst(pointee) => JsPlace::Unit(value),
            _ if is_slot(table, state.ty) => {
                let indirect = table.is_indirect(pointee)
                    || (table.crosses_transparent_union(pointee)
                        && table.is_indirect(table.peeled(pointee)));
                let access = if self.byte_views.raw_byte_derefs() {
                    match value::kind(table, shape) {
                        Some(TypeKind::Integer {
                            width: mires_object::jir::types::IntWidth::W8,
                            signed,
                        }) => SlotAccess::DirectByte { signed: *signed },
                        _ if indirect => SlotAccess::IndirectAggregate,
                        _ => SlotAccess::DirectScalar(pointee),
                    }
                } else if indirect {
                    SlotAccess::IndirectAggregate
                } else if self.utf16_str_enabled()
                    && crate::analysis::utf16_str::is_u16_ty(table, pointee)
                {
                    SlotAccess::DirectU16
                } else {
                    SlotAccess::DirectScalar(pointee)
                };
                JsPlace::Slot {
                    pointer: value,
                    access,
                }
            }
            // A reference to an aggregate: the pointee is the reference value.
            _ => {
                state.meta = if is_object(table, pointee) {
                    PlaceMeta::ObjectValue
                } else {
                    PlaceMeta::Plain
                };
                JsPlace::Deref(value)
            }
        };
        state.ty = pointee;
        state.variant = None;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "projection step threads walk cursor and address-tracking flag across place forms"
    )]
    fn step_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        carried: DerefCarry,
        prev_meta: PlaceMeta,
        has_more: bool,
        track_addr: bool,
        state: &mut WalkState,
    ) -> Res<()> {
        let table = self.table;
        let (key, field_offset) = match table.field(state.ty, state.variant, field) {
            Some(descriptor) => (descriptor.key, descriptor.offset),
            None => {
                return Err(decline(
                    OpClass::Place,
                    format!("field {field} of a type with no such field"),
                ))
            }
        };
        // `TypeTable::field` short-circuits transparent wrappers to `FieldKey::Transparent` with
        // `offset: 0`, which is exact for the lone non-ZST field but loses the real byte offset of
        // a trailing ZST field (e.g. `struct S { head: u32, tail: () }` where `tail` is at +4).
        let field_offset = if matches!(key, FieldKey::Transparent) && table.is_zst(field_ty) {
            field_descriptors(table, state.ty, state.variant)
                .and_then(|fs| fs.get(field as usize))
                .map(|f| f.offset)
                .unwrap_or(field_offset)
        } else {
            field_offset
        };
        let is_smi = state.variant.is_none() && self.is_smi_u32_field(state.ty, field);
        let was_transparent_object =
            matches!(key, FieldKey::Transparent) && prev_meta.is_object_value();
        if matches!(state.current, JsPlace::SoaElem { .. }) {
            if matches!(key, FieldKey::Transparent) && !table.is_zst(field_ty) {
                state.meta = PlaceMeta::Plain;
                state.ty = field_ty;
                state.variant = None;
                return Ok(());
            }
            return self.step_soa_field(field, field_ty, field_offset, is_smi, state);
        }
        if matches!(state.current, JsPlace::Unit(_)) {
            // Still no storage, and still the same address.
            state.meta = if is_smi {
                PlaceMeta::SmiU32Field
            } else {
                PlaceMeta::Plain
            };
        } else if matches!(key, FieldKey::Transparent) && !table.is_zst(field_ty) {
            state.carry = carried;
            state.meta = match prev_meta {
                PlaceMeta::Field(mut f) => {
                    f.smi_u32 = is_smi;
                    PlaceMeta::Field(f)
                }
                PlaceMeta::Plain | PlaceMeta::SmiU32Field if is_smi => PlaceMeta::SmiU32Field,
                PlaceMeta::SmiU32Field => PlaceMeta::Plain,
                other => other,
            };
        } else if !table.get(field_ty).is_some_and(|d| d.layout.is_sized()) {
            let (tail, raw_tail) = match carried {
                DerefCarry::UnsizedTail { meta, raw } => (Some(meta), raw),
                _ => (None, None),
            };
            let base = self.read_place(&state.current);
            let (place, tail_carry, tail_meta) = self.tail_place(
                state.ty,
                base,
                key,
                field_ty,
                field_offset,
                tail,
                raw_tail,
                has_more,
                track_addr,
            )?;
            state.current = place;
            state.carry = tail_carry;
            state.meta = tail_meta;
        } else if table.is_zst(field_ty) {
            // A zero-sized field inside a non-ZST container (such as `ArcInner<Zst>::data` at
            // byte offset 8, or `slab::Entry::<()>::Occupied(())` inside `Vec<Entry<()>>`) has
            // no storage of its own. When whole-program heap analysis proves this ZST type's
            // address may be observed (e.g. `Arc::from_raw`, `ptr::byte_sub`, `Slab::key_of`),
            // preserve the enclosing container's byte-offset address (boxing bare indirect
            // containers via `__rt.box`). Otherwise, skip `__rt.box` so hot zero-sized fields
            // like `&self.alloc` (`Global`) and `HashSet`'s `()` pay zero WeakMap/slot overhead.
            let preserve_zst_addr = self
                .heap
                .is_none_or(|h| h.zst_field_needs_addr(table, field_ty));
            if let JsPlace::FlatSub { buf, off, .. } = &state.current {
                let addr = if preserve_zst_addr {
                    let (pre, buf_tail) = super::ptr::peel_seq(buf.clone());
                    super::ptr::sequenced_vec(
                        pre,
                        ptr::slot(buf_tail, flat_offset_const(off.clone(), field_offset)),
                    )
                } else {
                    jsast::undefined()
                };
                state.current = JsPlace::Unit(addr);
                state.meta = PlaceMeta::Plain;
                state.ty = field_ty;
                state.variant = None;
                return Ok(());
            }
            let parent_ty = table.peeled(state.ty);
            let parent_size = table
                .get(parent_ty)
                .and_then(|d| d.layout.size())
                .unwrap_or(0);
            let parent_slot = if parent_size > 0 {
                match &state.current {
                    JsPlace::Slot { pointer, .. } if preserve_zst_addr => Some(pointer.clone()),
                    JsPlace::Array { pointer, .. } if preserve_zst_addr => Some(pointer.clone()),
                    JsPlace::SoaElem { buf, off, .. } if preserve_zst_addr => {
                        Some(ptr::slot(buf.clone(), off.clone()))
                    }
                    JsPlace::Deref(value) if preserve_zst_addr && table.is_indirect(parent_ty) => {
                        Some(shim_call(ShimHelper::Box, vec![value.clone()]))
                    }
                    JsPlace::Var(value)
                        if preserve_zst_addr
                            && was_transparent_object
                            && table.is_indirect(parent_ty) =>
                    {
                        Some(shim_call(ShimHelper::Box, vec![value.clone()]))
                    }
                    JsPlace::Var(Expr::Index(base, idx)) if preserve_zst_addr => {
                        Some(reborrowed(base, idx).cloned().unwrap_or_else(|| {
                            ptr::slot(base.as_ref().clone(), idx.as_ref().clone())
                        }))
                    }
                    JsPlace::Var(Expr::Member(base, name)) if preserve_zst_addr => Some(ptr::slot(
                        base.as_ref().clone(),
                        jsast::string(name.clone()),
                    )),
                    JsPlace::Var(value) if preserve_zst_addr && table.is_indirect(parent_ty) => {
                        Some(shim_call(ShimHelper::Box, vec![value.clone()]))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(slot) = parent_slot {
                let addr = self.zst_field_addr(slot, parent_size, field_offset);
                state.current = JsPlace::Unit(addr);
                state.meta = PlaceMeta::Plain;
            } else if !preserve_zst_addr
                || matches!(
                    table.enum_repr(parent_ty),
                    Some(
                        mires_object::jir::types::EnumRepr::IntTag { fieldless: true }
                            | mires_object::jir::types::EnumRepr::NullNiche { .. }
                            | mires_object::jir::types::EnumRepr::SentinelNiche { .. }
                            | mires_object::jir::types::EnumRepr::ErrBox { .. }
                    )
                )
            {
                state.current = JsPlace::Unit(jsast::undefined());
                state.meta = PlaceMeta::Plain;
            } else {
                let base = self.read_place(&state.current);
                state.current = JsPlace::Var(field_expr(self.interns, base, key));
                state.meta = PlaceMeta::Field(FieldPlaceMeta {
                    smi_u32: false,
                    owned_slot: true,
                    parent_slot: None,
                    field_offset,
                    parent_size,
                    is_tuple_idx: false,
                    parent_needs_bo0: false,
                });
            }
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && self.pod_flat_layout(state.ty).is_some()
        {
            self.step_pod_flat_field(field, field_ty, state)?;
            return Ok(());
        } else if state.variant.is_none()
            && !matches!(key, FieldKey::Transparent)
            && self.is_split_i64_field(state.ty, field)
        {
            if let Some((key_lo, key_hi, signed)) = self.split_i64_field_keys_for(state.ty, field) {
                let base = self.read_place(&state.current);
                state.current = JsPlace::SplitI64Field {
                    base,
                    key_lo,
                    key_hi,
                    signed,
                };
                state.meta = PlaceMeta::Plain;
                state.ty = field_ty;
                state.variant = None;
                return Ok(());
            }
            return Err(decline(
                OpClass::Place,
                "split i64 field missing property key metadata",
            ));
        } else {
            let parent_peeled = table.peeled(state.ty);
            let parent_size = table
                .get(parent_peeled)
                .and_then(|d| d.layout.size())
                .unwrap_or(0);
            let is_tuple_idx = matches!(key, FieldKey::Index(_));
            let slot_parent = match &state.current {
                JsPlace::Slot { pointer, .. } => Some(pointer.clone()),
                _ => None,
            };
            let parent_slot = match &state.current {
                JsPlace::Slot { pointer, .. } if field_offset > 0 => {
                    Some((pointer.clone(), key, field_offset))
                }
                _ => None,
            };
            let base = self.read_place(&state.current);
            let is_union_agg_step = has_more
                && table.is_indirect(field_ty)
                && matches!(
                    value::kind(table, parent_peeled),
                    Some(TypeKind::Adt {
                        kind: mires_object::jir::types::AdtKind::Union { .. },
                        ..
                    })
                );
            state.current = if is_union_agg_step {
                let is_arr = self.flat_array_shape(field_ty).is_some();
                let key_expr = match key {
                    FieldKey::Name(id) => {
                        jsast::string(self.interns.str(id).unwrap_or("").to_owned())
                    }
                    FieldKey::Index(i) => jsast::string(format!("_{i}")),
                    FieldKey::Transparent => jsast::string(String::new()),
                };
                JsPlace::Var(shim_call(
                    ShimHelper::UnionField,
                    vec![base, key_expr, Expr::Bool(is_arr)],
                ))
            } else if track_addr
                && has_more
                && table.is_indirect(field_ty)
                && self.flat_i64_array_info(field_ty).is_none()
                && self.heap().ty_needs_field_box_tracking(table, field_ty)
            {
                let key_expr = field_key_expr(self.interns, key);
                let mut args = vec![
                    base,
                    key_expr,
                    jsast::num(field_offset as f64),
                    jsast::num(parent_size as f64),
                ];
                if let Some(ps) = slot_parent.filter(|e| matches!(e, Expr::Ident(_))) {
                    args.push(ps);
                }
                JsPlace::Var(shim_call(ShimHelper::TrackField, args))
            } else {
                JsPlace::Var(field_expr(self.interns, base, key))
            };
            let owned_slot = !is_union_agg_step;
            let parent_needs_bo0 = field_offset == 0
                && owned_slot
                && table.is_indirect(field_ty)
                && field_descriptors(table, parent_peeled, state.variant)
                    .is_some_and(|fs| fs.len() == 1 || fs.iter().any(|f| f.offset > 0));
            state.meta = if owned_slot || is_smi || parent_slot.is_some() {
                PlaceMeta::Field(FieldPlaceMeta {
                    smi_u32: is_smi,
                    owned_slot,
                    parent_slot,
                    field_offset,
                    parent_size,
                    is_tuple_idx,
                    parent_needs_bo0,
                })
            } else {
                PlaceMeta::Plain
            };
        }
        state.ty = field_ty;
        state.variant = None;
        Ok(())
    }

    fn step_soa_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        field_offset: u64,
        is_smi: bool,
        state: &mut WalkState,
    ) -> Res<()> {
        let JsPlace::SoaElem {
            buf,
            off,
            elem_ty,
            sub_path,
        } = &state.current
        else {
            unreachable!("step_soa_field called on non-SoaElem place");
        };
        let (buf, off, elem_ty, sub_path) = (buf.clone(), off.clone(), *elem_ty, sub_path.clone());
        let table = self.table;
        if table.is_zst(field_ty) {
            let preserve_zst_addr = self
                .heap
                .is_none_or(|h| h.zst_field_needs_addr(table, field_ty));
            let parent_size = table
                .get(table.peeled(elem_ty))
                .and_then(|d| d.layout.size())
                .unwrap_or(0);
            let mut total_offset = field_offset;
            let mut cur_t = table.peeled(elem_ty);
            for &fi in &sub_path {
                if let Some(fd) = table.field(cur_t, None, fi) {
                    total_offset = total_offset.saturating_add(fd.offset);
                    cur_t = table.peeled(fd.ty);
                }
            }
            let addr = if preserve_zst_addr && parent_size > 0 {
                self.zst_field_addr(ptr::slot(buf, off), parent_size, total_offset)
            } else {
                jsast::undefined()
            };
            state.current = JsPlace::Unit(addr);
        } else if let Some(layout) = self.soa_layout(elem_ty) {
            let Some(child) = layout.aggregate_at(&sub_path).and_then(|a| a.child(field)) else {
                return Err(decline(
                    OpClass::Place,
                    format!("SoA field {field} missing from layout"),
                ));
            };
            match child.kind {
                crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                    let col = &layout.fields[col_idx];
                    if col.scalar.is_bool() {
                        state.current = JsPlace::SoaBool {
                            buf,
                            col: col.col_name.clone(),
                            off,
                        };
                    } else {
                        state.current = JsPlace::Var(jsast::index(
                            jsast::member(buf, col.col_name.clone()),
                            off,
                        ));
                    }
                }
                crate::plan::soa_vec::SoaChildKind::Nested(_) => {
                    let mut next_path = sub_path;
                    next_path.push(field);
                    state.current = JsPlace::SoaElem {
                        buf,
                        off,
                        elem_ty,
                        sub_path: next_path,
                    };
                }
            }
        } else {
            return Err(decline(
                OpClass::Place,
                format!("SoA layout missing for field {field}"),
            ));
        }
        state.ty = field_ty;
        state.variant = None;
        state.meta = if is_smi {
            PlaceMeta::SmiU32Field
        } else {
            PlaceMeta::Plain
        };
        Ok(())
    }

    fn step_pod_flat_field(
        &mut self,
        field: u32,
        field_ty: TypeId,
        state: &mut WalkState,
    ) -> Res<()> {
        let Some(layout) = self.pod_flat_layout(state.ty) else {
            return Err(decline(
                OpClass::Place,
                format!("PodFlat layout missing for field {field}"),
            ));
        };
        let Some(field_kind) = layout.fields.get(field as usize).cloned() else {
            return Err(decline(
                OpClass::Place,
                format!("PodFlat field {field} out of bounds"),
            ));
        };
        let parent_len = layout.len;
        let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
        let (buf, base_off, exact_len) = match current {
            JsPlace::FlatSub { buf, off, .. } => (buf, off, None),
            JsPlace::Array {
                pointer, length, ..
            } => {
                let unwindowed = self
                    .lower_unwindow_cx(super::ptr::WindowSlotExpr::from_expr(pointer), length)
                    .into_expr();
                let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                (
                    super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                    ptr::slot_off(slot),
                    None,
                )
            }
            JsPlace::Slot { pointer, .. } => {
                let unwindowed = self
                    .lower_unwindow_cx(super::ptr::WindowSlotExpr::from_expr(pointer), parent_len)
                    .into_expr();
                let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                (
                    super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                    ptr::slot_off(slot),
                    None,
                )
            }
            JsPlace::Deref(expr) | JsPlace::Var(expr) => (expr, jsast::num(0), Some(parent_len)),
            other => (self.read_place(&other), jsast::num(0), None),
        };
        match field_kind {
            crate::plan::pod_flat::PodFlatFieldKind::Zst => {
                state.current = JsPlace::Unit(jsast::undefined());
            }
            crate::plan::pod_flat::PodFlatFieldKind::ByteLeaf { offset: byte_off } => {
                let total_off = flat_offset_const(base_off, byte_off);
                if dynamic_witness::enabled() {
                    let super::ptr::SlotParts {
                        buf: checked_buf,
                        off: checked_off,
                    } = self.pod_flat_guard_buf_expr(
                        buf,
                        exact_len,
                        total_off,
                        1,
                        "PodFlat place ByteLeaf length/bounds violated",
                    );
                    state.current = JsPlace::Var(jsast::index(checked_buf, checked_off));
                } else {
                    state.current = JsPlace::Var(jsast::index(buf, total_off));
                }
            }
            crate::plan::pod_flat::PodFlatFieldKind::SubBytes {
                offset: byte_off,
                len,
                ty: sub_ty,
            } => {
                let total_off = flat_offset_const(base_off, byte_off);
                let super::ptr::SlotParts {
                    buf,
                    off: total_off,
                } = if dynamic_witness::enabled() {
                    self.pod_flat_guard_buf_expr(
                        buf,
                        exact_len,
                        total_off,
                        len,
                        "PodFlat place SubBytes length/bounds violated",
                    )
                } else {
                    super::ptr::SlotParts::new(buf, total_off)
                };
                state.current = JsPlace::FlatSub {
                    buf,
                    off: total_off,
                    width: len,
                    ty: sub_ty,
                };
            }
        }
        state.ty = field_ty;
        state.variant = None;
        state.meta = PlaceMeta::Plain;
        Ok(())
    }

    /// Byte-offset address of a zero-sized field inside a `parent_size`-byte container slot.
    fn zst_field_addr(&mut self, pointer: Expr, parent_size: u64, field_offset: u64) -> Expr {
        let scaled = shim_call(
            ShimHelper::Scale,
            vec![pointer, jsast::num(parent_size as f64)],
        );
        if field_offset == 0 {
            return scaled;
        }
        let (setup, slot) = self.reread(scaled, &[BUF, OFF, ptr::SCALE]);
        let num_branch = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Add, slot.clone(), jsast::num(field_offset as f64)),
            jsast::num(0),
        );
        let slot_branch = Expr::Object(vec![
            (BUF.to_owned(), ptr::slot_buf(slot.clone())),
            (
                OFF.to_owned(),
                jsast::binary(
                    BinOp::Add,
                    ptr::slot_off(slot.clone()),
                    jsast::num(field_offset as f64),
                ),
            ),
            (
                ptr::SCALE.to_owned(),
                jsast::member(slot.clone(), ptr::SCALE),
            ),
        ]);
        let shifted = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::type_of(slot),
                jsast::string("number"),
            ),
            num_branch,
            slot_branch,
        );
        super::ptr::sequenced(setup, shifted)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "index step threads walk cursor and address-tracking flag"
    )]
    fn step_index(
        &mut self,
        root: &Root,
        step: usize,
        index: mires_jir_ssa::repr::ValueId,
        carried: DerefCarry,
        has_more: bool,
        track_addr: bool,
        state: &mut WalkState,
    ) -> Res<()> {
        let element = self.element_ty(state.ty)?;
        if let Some(address) = self.unit_element(&state.current, state.ty, element) {
            // The index is not spelled, so `fuse` never makes it an inline value
            // ([`reaches_unit`]): it was evaluated where it was defined.
            state.current = JsPlace::Unit(address);
        } else {
            let index = self.expr_of(index)?;
            let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
            state.current = match current {
                JsPlace::Array {
                    pointer, length, ..
                } => JsPlace::Var(self.unwindow_element(pointer, length, index)),
                JsPlace::FlatSub {
                    buf, off, width, ..
                } => {
                    if dynamic_witness::enabled() {
                        let super::ptr::SlotParts {
                            buf: checked_buf,
                            off: checked_off,
                        } = self.pod_flat_guard_index_expr(
                            buf,
                            off,
                            index,
                            width,
                            "PodFlat FlatSub dynamic index out of bounds",
                        );
                        JsPlace::Var(jsast::index(checked_buf, checked_off))
                    } else {
                        JsPlace::Var(jsast::index(buf, flat_offset_expr(off, index)))
                    }
                }
                other => {
                    let base = self.read_place(&other);
                    if let DerefCarry::RawByteSlice { signed } = carried {
                        let (setup, slot) = self.reread(base, &[BUF, OFF]);
                        JsPlace::ByteAt {
                            buf: super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                            off: offset(ptr::slot_off(slot), index),
                            signed,
                        }
                    } else if self.soa_slice_layout(state.ty).is_some() {
                        let super::ptr::SlotParts { buf, off: base_off } =
                            self.soa_unpack_slot_expr_for_place(base);
                        let total_off = if self.is_zero_slice_off(root, step, &base_off) {
                            index
                        } else {
                            offset(base_off, index)
                        };
                        JsPlace::SoaElem {
                            buf,
                            off: total_off,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.soa_array_layout(state.ty).is_some() {
                        JsPlace::SoaElem {
                            buf: base,
                            off: index,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if let Some(info) = self.flat_i64_array_info(state.ty) {
                        JsPlace::FlatI64Elem {
                            buf: base,
                            index,
                            signed: info.signed,
                        }
                    } else if self.is_utf16_str_slice_ty(state.ty) {
                        JsPlace::Utf16CodeUnit {
                            str_expr: base,
                            idx_expr: index,
                        }
                    } else {
                        JsPlace::Var(self.element_expr(state.ty, base, index))
                    }
                }
            };
            if track_addr
                && has_more
                && self.table.is_indirect(element)
                && self.heap().ty_needs_field_box_tracking(self.table, element)
            {
                let next = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
                state.current = match next {
                    JsPlace::Var(Expr::Index(base, idx)) => {
                        let elem_size = value::size_of(self.table, element).unwrap_or(1);
                        JsPlace::Var(shim_call(
                            ShimHelper::TrackElem,
                            vec![*base, *idx, jsast::num(elem_size as f64)],
                        ))
                    }
                    other => other,
                };
            }
        }
        state.ty = element;
        state.variant = None;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "constant-index step threads walk cursor and address-tracking flag"
    )]
    fn step_constant_index(
        &mut self,
        root: &Root,
        step: usize,
        idx_offset: u64,
        from_end: bool,
        carried: DerefCarry,
        has_more: bool,
        track_addr: bool,
        state: &mut WalkState,
    ) -> Res<()> {
        let element = self.element_ty(state.ty)?;
        if let Some(address) = self.unit_element(&state.current, state.ty, element) {
            state.current = JsPlace::Unit(address);
        } else {
            let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
            state.current = match current {
                JsPlace::Array {
                    pointer, length, ..
                } => {
                    let index = if from_end {
                        length.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    JsPlace::Var(self.unwindow_element(pointer, length, jsast::num(index as f64)))
                }
                JsPlace::FlatSub {
                    buf, off, width, ..
                } => {
                    let index = if from_end {
                        width.saturating_sub(idx_offset)
                    } else {
                        idx_offset
                    };
                    JsPlace::Var(jsast::index(buf, flat_offset_const(off, index)))
                }
                other => {
                    let base = self.read_place(&other);
                    if let Some(info) = self.flat_i64_array_info(state.ty) {
                        let idx = if from_end {
                            (info.len as u64).saturating_sub(idx_offset)
                        } else {
                            idx_offset
                        };
                        JsPlace::FlatI64Elem {
                            buf: base,
                            index: jsast::num(idx as f64),
                            signed: info.signed,
                        }
                    } else if let Some((_, length)) = self.soa_array_layout(state.ty) {
                        let idx = if from_end {
                            length.saturating_sub(idx_offset)
                        } else {
                            idx_offset
                        };
                        JsPlace::SoaElem {
                            buf: base,
                            off: jsast::num(idx as f64),
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.soa_slice_layout(state.ty).is_some() {
                        let (buf, base_off, index) = if from_end {
                            let (setup, slot) = self.reread(base, &[BUF, OFF, ptr::LEN]);
                            let buf = super::ptr::sequenced(setup, ptr::slot_buf(slot.clone()));
                            let base_off = ptr::slot_off(slot.clone());
                            let index = jsast::binary(
                                BinOp::Sub,
                                ptr::slot_len(slot),
                                jsast::num(idx_offset as f64),
                            );
                            (buf, base_off, index)
                        } else {
                            let super::ptr::SlotParts { buf, off: base_off } =
                                self.soa_unpack_slot_expr_for_place(base);
                            (buf, base_off, jsast::num(idx_offset as f64))
                        };
                        let total_off = if self.is_zero_slice_off(root, step, &base_off) {
                            index
                        } else {
                            offset(base_off, index)
                        };
                        JsPlace::SoaElem {
                            buf,
                            off: total_off,
                            elem_ty: element,
                            sub_path: Vec::new(),
                        }
                    } else if self.is_utf16_str_slice_ty(state.ty) {
                        if from_end {
                            let (setup, s) = self.reread(base, &[]);
                            let idx = jsast::binary(
                                BinOp::Sub,
                                jsast::member(s.clone(), "length"),
                                jsast::num(idx_offset as f64),
                            );
                            JsPlace::Utf16CodeUnit {
                                str_expr: super::ptr::sequenced(setup, s),
                                idx_expr: idx,
                            }
                        } else {
                            JsPlace::Utf16CodeUnit {
                                str_expr: base,
                                idx_expr: jsast::num(idx_offset as f64),
                            }
                        }
                    } else if from_end
                        && matches!(value::kind(self.table, state.ty), Some(TypeKind::Slice(_)))
                    {
                        let (setup, slot) = self.reread(base, &[BUF, OFF, ptr::LEN]);
                        let index = self.constant_index(state.ty, slot.clone(), idx_offset, true);
                        let buf = super::ptr::sequenced(setup, ptr::slot_buf(slot.clone()));
                        let off = offset(ptr::slot_off(slot), index);
                        if let DerefCarry::RawByteSlice { signed } = carried {
                            JsPlace::ByteAt { buf, off, signed }
                        } else {
                            JsPlace::Var(jsast::index(buf, off))
                        }
                    } else {
                        let index =
                            self.constant_index(state.ty, base.clone(), idx_offset, from_end);
                        if let DerefCarry::RawByteSlice { signed } = carried {
                            let (setup, slot) = self.reread(base, &[BUF, OFF]);
                            JsPlace::ByteAt {
                                buf: super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
                                off: offset(ptr::slot_off(slot), index),
                                signed,
                            }
                        } else {
                            JsPlace::Var(self.element_expr(state.ty, base, index))
                        }
                    }
                }
            };
            if track_addr
                && has_more
                && self.table.is_indirect(element)
                && self.heap().ty_needs_field_box_tracking(self.table, element)
            {
                let next = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
                state.current = match next {
                    JsPlace::Var(Expr::Index(base, idx)) => {
                        let elem_size = value::size_of(self.table, element).unwrap_or(1);
                        JsPlace::Var(shim_call(
                            ShimHelper::TrackElem,
                            vec![*base, *idx, jsast::num(elem_size as f64)],
                        ))
                    }
                    other => other,
                };
            }
        }
        state.ty = element;
        state.variant = None;
        Ok(())
    }

    fn step_subslice(
        &mut self,
        from: u64,
        to: u64,
        from_end: bool,
        state: &mut WalkState,
    ) -> Res<()> {
        // A run of a zero-sized array is a zero-sized array at the same address. A run of a slice
        // stays a fat slice whatever its element is, because its `len` is the element count.
        if matches!(state.current, JsPlace::Unit(_)) || self.table.is_zst(state.ty) {
            if !matches!(state.current, JsPlace::Unit(_)) {
                state.current = JsPlace::Unit(self.read_place(&state.current));
            }
            state.variant = None;
            return Ok(());
        }
        if self.flat_i64_array_info(state.ty).is_some() {
            return Err(decline(
                OpClass::Place,
                "subslice of committed FlatI64Array",
            ));
        }
        if let Some((layout, length)) = self.soa_array_layout(state.ty) {
            let base = self.read_place(&state.current);
            let end = if from_end {
                length.saturating_sub(to)
            } else {
                to
            };
            let sub = if from == 0 && end == length {
                base
            } else {
                let mut seq = Vec::new();
                let b = if matches!(base, Expr::Ident(_)) {
                    base
                } else {
                    let name = self.alloc_temp();
                    seq.push(jsast::assign(
                        jsast::AssignTarget::ident(name.clone()),
                        base,
                    ));
                    jsast::id(name)
                };
                let entries = layout
                    .fields
                    .iter()
                    .map(|f| {
                        (
                            f.col_name.clone(),
                            jsast::method_call(
                                jsast::member(b.clone(), f.col_name.clone()),
                                "subarray",
                                vec![jsast::num(from as f64), jsast::num(end as f64)],
                            ),
                        )
                    })
                    .collect();
                super::ptr::sequenced_vec(seq, jsast::object(entries))
            };
            state.current = JsPlace::Var(sub);
            state.variant = None;
            return Ok(());
        }
        let current = std::mem::replace(&mut state.current, JsPlace::Unit(jsast::undefined()));
        if let JsPlace::FlatSub {
            buf,
            off,
            width,
            ty,
        } = current
        {
            let end = if from_end {
                width.saturating_sub(to)
            } else {
                to
            };
            let sub_len = end.saturating_sub(from);
            state.current = JsPlace::FlatSub {
                buf,
                off: flat_offset_const(off, from),
                width: sub_len,
                ty,
            };
            state.variant = None;
            return Ok(());
        }
        let array_source = match current {
            JsPlace::Array {
                pointer,
                element,
                length,
                ..
            } => Ok((pointer, element, length)),
            other => match value::kind(self.table, state.ty) {
                Some(TypeKind::Array { element, length }) => {
                    Ok((self.read_place(&other), *element, *length))
                }
                _ => Err(other),
            },
        };
        match array_source {
            Ok((source, element, length)) => {
                let end = if from_end {
                    length.saturating_sub(to)
                } else {
                    to
                };
                let sub_len = end.saturating_sub(from);
                let width = if self.opts.is_optimized() { length } else { 0 };
                let unwindowed = self
                    .lower_unwindow_cx(WindowSlotExpr::from_expr(source), width)
                    .into_expr();
                let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
                let window = ptr::window_slot(
                    ptr::slot_buf(slot.clone()),
                    offset(ptr::slot_off(slot), jsast::num(from as f64)),
                    sub_len,
                );
                state.current = JsPlace::Array {
                    pointer: super::ptr::sequenced(setup, window),
                    element,
                    length: sub_len,
                    pod_flat: None,
                };
                state.variant = None;
            }
            Err(other) => {
                let base = self.read_place(&other);
                let (value, subslice_ty) = self.subslice(state.ty, base, from, to, from_end)?;
                state.current = JsPlace::Deref(value);
                state.ty = subslice_ty;
                state.variant = None;
            }
        }
        Ok(())
    }

    fn step_downcast(
        variant: u32,
        carried: DerefCarry,
        prev_meta: PlaceMeta,
        state: &mut WalkState,
    ) {
        state.variant = Some(variant);
        state.carry = carried;
        state.meta = match prev_meta {
            PlaceMeta::ObjectValue => PlaceMeta::ObjectValue,
            PlaceMeta::Field(mut f) => {
                f.smi_u32 = false;
                PlaceMeta::Field(f)
            }
            PlaceMeta::Plain
            | PlaceMeta::FatIdentity(_)
            | PlaceMeta::Str(_)
            | PlaceMeta::SmiU32Field => PlaceMeta::Plain,
        };
    }

    /// Projects the `dyn Trait` unsized tail of a custom DST struct into its `{ $p, $m }` fat
    /// pointer representation, preserving either an indirect object field or a direct field slot.
    fn tail_place_dynamic(
        &self,
        record: Expr,
        key: FieldKey,
        field_offset: u64,
        tail: Expr,
        raw_tail: Option<Expr>,
        track_addr: bool,
    ) -> (JsPlace, DerefCarry, PlaceMeta) {
        let is_js_obj = |expr: &Expr| {
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, expr.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let key_name = value::key_name(self.interns, key).expect("tail field key");
        let v_id = jsast::id("$v");
        let r_id = jsast::id("$r");
        let m_id = jsast::id("$m");
        let is_direct = jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(jsast::UnOp::TypeOf, v_id.clone()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(v_id.clone(), BUF),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(v_id.clone(), OFF),
                        jsast::undefined(),
                    ),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(v_id.clone(), PTR),
                        jsast::undefined(),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(v_id.clone(), META),
                        jsast::undefined(),
                    ),
                ),
            ),
        );
        let emit_bo = field_offset > 0 && track_addr;
        let track_dyn_boxes = emit_bo && self.heap().any_boxed;
        let bo_id = jsast::id("$bo");
        let aligned_bo_stmts = || -> Vec<Stmt> {
            // A `dyn Trait` unsized tail's actual byte offset inside its enclosing DST struct is
            // `round_up(field_offset, align)` where `align` is vtable slot 2 (`$m[2]`).
            let a_id = jsast::id("$a");
            let align_expr = jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::And,
                    m_id.clone(),
                    jsast::index(m_id.clone(), jsast::num(2.0)),
                ),
                jsast::num(1.0),
            );
            let aligned = jsast::binary(
                BinOp::UShr,
                jsast::binary(
                    BinOp::BitAnd,
                    jsast::binary(
                        BinOp::Add,
                        jsast::num(field_offset as f64),
                        jsast::binary(BinOp::Sub, a_id.clone(), jsast::num(1.0)),
                    ),
                    jsast::unary(jsast::UnOp::Neg, a_id),
                ),
                jsast::num(0.0),
            );
            vec![
                jsast::const_("$a", align_expr),
                jsast::const_("$bo", aligned),
            ]
        };
        let direct_slot = if emit_bo {
            jsast::object_of(vec![
                (ptr::BUF, r_id.clone()),
                (ptr::OFF, jsast::string(key_name.clone())),
                (ptr::PtrProp::ByteOff.as_str(), bo_id.clone()),
            ])
        } else {
            ptr::slot(r_id.clone(), jsast::string(key_name.clone()))
        };
        let d_id = jsast::id("$d");
        let data_ptr = jsast::cond(
            if track_dyn_boxes {
                d_id.clone()
            } else {
                is_direct.clone()
            },
            direct_slot,
            v_id,
        );
        let dyn_expr = if let Some(raw_ptr) = raw_tail {
            let rp_id = jsast::id("$rp");
            let s_id = jsast::id("$s");
            let rec = jsast::cond(
                is_js_obj(&s_id),
                jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                s_id.clone(),
            );
            let mut stmts = vec![
                jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                jsast::const_("$m", jsast::member(rp_id, META)),
                jsast::const_("$r", rec),
                jsast::if_(
                    jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                    vec![jsast::ret(ptr::fat_dyn(r_id.clone(), m_id.clone()))],
                ),
            ];
            if emit_bo {
                stmts.extend(aligned_bo_stmts());
            }
            stmts.push(jsast::const_(
                "$v",
                jsast::member(r_id.clone(), key_name.clone()),
            ));
            if track_dyn_boxes {
                stmts.push(jsast::const_("$d", is_direct));
                let boxes = jsast::member(jsast::id("__rt"), "_boxes");
                let set_parent = jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::StrictNe, boxes.clone(), jsast::null()),
                            is_js_obj(&s_id),
                        ),
                        jsast::unary(
                            jsast::UnOp::Not,
                            jsast::method_call(boxes.clone(), "has", vec![r_id.clone()]),
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::method_call(
                        boxes,
                        "set",
                        vec![r_id.clone(), s_id.clone()],
                    ))],
                );
                let track_field = jsast::expr_stmt(shim_call(
                    ShimHelper::TrackField,
                    vec![
                        r_id,
                        jsast::string(key_name),
                        bo_id,
                        jsast::undefined(),
                        s_id,
                    ],
                ));
                stmts.push(jsast::if_else(d_id, vec![set_parent], vec![track_field]));
            }
            stmts.push(jsast::ret(ptr::fat_dyn(data_ptr, m_id)));
            jsast::call(
                jsast::arrow_block(vec!["$rp".to_owned()], stmts),
                vec![raw_ptr],
            )
        } else {
            let mut stmts = vec![jsast::if_(
                jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                vec![jsast::ret(ptr::fat_dyn(r_id.clone(), m_id.clone()))],
            )];
            if emit_bo {
                stmts.extend(aligned_bo_stmts());
            }
            stmts.push(jsast::const_(
                "$v",
                jsast::member(r_id.clone(), key_name.clone()),
            ));
            if track_dyn_boxes {
                stmts.push(jsast::const_("$d", is_direct));
                stmts.push(jsast::if_(
                    jsast::unary(jsast::UnOp::Not, d_id),
                    vec![jsast::expr_stmt(shim_call(
                        ShimHelper::TrackField,
                        vec![r_id, jsast::string(key_name), bo_id],
                    ))],
                ));
            }
            stmts.push(jsast::ret(ptr::fat_dyn(data_ptr, m_id)));
            jsast::call(
                jsast::arrow_block(vec!["$r".to_owned(), "$m".to_owned()], stmts),
                vec![record, tail],
            )
        };
        (JsPlace::Deref(dyn_expr), DerefCarry::None, PlaceMeta::Plain)
    }

    /// The place a struct's unsized tail is (`place.rs::tail_place`), along with any `DerefCarry`
    /// and [`PlaceMeta`] the tail's JS representation needs (such as `PlaceMeta::Str(StrPlace::Fat)`
    /// for a live `str` byte-buffer tail, or propagating `DerefCarry::UnsizedTail` across
    /// arbitrarily nested custom DST structs).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "unsized tail projection handles dyn, nested DST, ZST slice, str, and heap-block slice cases together"
    )]
    fn tail_place(
        &mut self,
        owner_ty: TypeId,
        record: Expr,
        key: FieldKey,
        tail_ty: TypeId,
        field_offset: u64,
        tail: Option<Expr>,
        raw_tail: Option<Expr>,
        has_more: bool,
        track_addr: bool,
    ) -> Res<(JsPlace, DerefCarry, PlaceMeta)> {
        let Some(tail) = tail else {
            return Err(decline(
                OpClass::Place,
                "the unsized tail of a struct projected out of a place that is not behind a { ptr, meta } pointer",
            ));
        };
        let is_js_obj = |expr: &Expr| {
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, expr.clone(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, expr.clone()),
                    jsast::string("object"),
                ),
            )
        };
        let tail_peeled = self.table.peeled(tail_ty);
        let tail_kind = value::kind(self.table, tail_peeled);
        if matches!(tail_kind, Some(TypeKind::Dynamic { .. })) {
            return Ok(self.tail_place_dynamic(
                record,
                key,
                field_offset,
                tail,
                raw_tail,
                track_addr,
            ));
        }
        // Nested custom DST struct (e.g. `RcInner<RefCell<[isize]>>`, `Outer<Inner<dyn Trait>>`,
        // `P<P<[u8]>>`): peel one struct layer while carrying `{ ptr, meta }` forward to deeper
        // projections or returning the inner `{ $p, $m }` fat pointer at the end of the path.
        if self.table.unsized_tail(tail_peeled).is_some() {
            let key_name = value::key_name(self.interns, key).expect("tail field key");
            let r_id = jsast::id("$r");
            let read_inner_field = jsast::cond(
                is_js_obj(&r_id),
                value::field_expr(self.interns, r_id.clone(), key),
                r_id.clone(),
            );
            if has_more {
                let inner_record = jsast::call(
                    jsast::arrow(vec!["$r".to_owned()], read_inner_field),
                    vec![record],
                );
                let inner_raw = raw_tail.map(|raw_ptr| {
                    let rp_id = jsast::id("$rp");
                    let s_id = jsast::id("$s");
                    jsast::call(
                        jsast::arrow_block(
                            vec!["$rp".to_owned()],
                            vec![
                                jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                                jsast::if_(
                                    jsast::unary(jsast::UnOp::Not, is_js_obj(&s_id)),
                                    vec![jsast::ret(rp_id.clone())],
                                ),
                                jsast::const_(
                                    "$r",
                                    jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id)),
                                ),
                                jsast::if_(
                                    jsast::unary(jsast::UnOp::Not, is_js_obj(&r_id)),
                                    vec![jsast::ret(ptr::fat_dyn(
                                        r_id.clone(),
                                        jsast::member(rp_id.clone(), META),
                                    ))],
                                ),
                                jsast::ret(ptr::fat_dyn(
                                    ptr::slot(r_id, jsast::string(key_name)),
                                    jsast::member(rp_id, META),
                                )),
                            ],
                        ),
                        vec![raw_ptr],
                    )
                });
                return Ok((
                    JsPlace::Deref(inner_record),
                    DerefCarry::UnsizedTail {
                        meta: tail,
                        raw: inner_raw,
                    },
                    PlaceMeta::Plain,
                ));
            }
            let inner_fat = if let Some(raw_ptr) = raw_tail {
                let rp_id = jsast::id("$rp");
                let s_id = jsast::id("$s");
                let rec = jsast::cond(
                    is_js_obj(&s_id),
                    jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                    s_id.clone(),
                );
                jsast::call(
                    jsast::arrow_block(
                        vec!["$rp".to_owned()],
                        vec![
                            jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                            jsast::const_("$r", rec),
                            jsast::ret(ptr::fat_dyn(read_inner_field, jsast::member(rp_id, META))),
                        ],
                    ),
                    vec![raw_ptr],
                )
            } else {
                let m_id = jsast::id("$m");
                jsast::call(
                    jsast::arrow(
                        vec!["$r".to_owned(), "$m".to_owned()],
                        ptr::fat_dyn(read_inner_field, m_id),
                    ),
                    vec![record, tail],
                )
            };
            return Ok((
                JsPlace::Deref(inner_fat.clone()),
                DerefCarry::None,
                PlaceMeta::FatIdentity(inner_fat),
            ));
        }
        // A slice tail of ZST elements (e.g. `struct Fat<T: ?Sized> { ptr: T }` with `T = [Bar]`)
        // carries no element storage; a sized `Fat<[Bar; N]>` may itself be a ZST (`undefined` or
        // a dangling address), so build the fat slice directly without indexing `record[key]`.
        if let Some(TypeKind::Slice(element)) = tail_kind {
            if self.table.is_zst(*element) {
                let zst_slice = if let Some(raw_ptr) = raw_tail {
                    let rp_id = jsast::id("$rp");
                    if field_offset > 0 {
                        let p_id = jsast::id("$p");
                        let off_num = jsast::num(field_offset as f64);
                        let is_slot = jsast::binary(
                            BinOp::And,
                            jsast::binary(
                                BinOp::And,
                                is_js_obj(&p_id),
                                jsast::binary(
                                    BinOp::StrictNe,
                                    ptr::slot_buf(p_id.clone()),
                                    jsast::undefined(),
                                ),
                            ),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::unary(jsast::UnOp::TypeOf, ptr::slot_off(p_id.clone())),
                                jsast::string("number"),
                            ),
                        );
                        let has_scale = jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(p_id.clone(), ptr::SCALE),
                            jsast::undefined(),
                        );
                        let base_byte_off = jsast::cond(
                            has_scale.clone(),
                            ptr::slot_off(p_id.clone()),
                            jsast::binary(BinOp::Mul, ptr::slot_off(p_id.clone()), off_num.clone()),
                        );
                        let scaled_slot = jsast::object_of(vec![
                            (ptr::BUF, ptr::slot_buf(p_id.clone())),
                            (
                                ptr::OFF,
                                jsast::binary(BinOp::Add, base_byte_off, off_num.clone()),
                            ),
                            (
                                ptr::SCALE,
                                jsast::cond(
                                    has_scale,
                                    jsast::member(p_id.clone(), ptr::SCALE),
                                    off_num,
                                ),
                            ),
                        ]);
                        let scaled_slice = ptr::fat_slice(
                            scaled_slot,
                            jsast::num(0),
                            jsast::member(rp_id.clone(), META),
                        );
                        jsast::call(
                            jsast::arrow_block(
                                vec!["$rp".to_owned()],
                                vec![
                                    jsast::const_("$p", jsast::member(rp_id.clone(), PTR)),
                                    jsast::if_(is_slot, vec![jsast::ret(scaled_slice)]),
                                    jsast::ret(ptr::fat_slice(
                                        p_id,
                                        jsast::num(0),
                                        jsast::member(rp_id, META),
                                    )),
                                ],
                            ),
                            vec![raw_ptr],
                        )
                    } else {
                        jsast::call(
                            jsast::arrow(
                                vec!["$rp".to_owned()],
                                ptr::fat_slice(
                                    jsast::member(rp_id.clone(), PTR),
                                    jsast::num(0),
                                    jsast::member(rp_id, META),
                                ),
                            ),
                            vec![raw_ptr],
                        )
                    }
                } else {
                    ptr::fat_slice(record, jsast::num(0), tail)
                };
                return Ok((
                    JsPlace::Deref(zst_slice),
                    DerefCarry::None,
                    PlaceMeta::Plain,
                ));
            }
        }
        let is_str_tail = matches!(tail_kind, Some(TypeKind::Str));
        if !is_str_tail && !matches!(tail_kind, Some(TypeKind::Slice(_))) {
            return Ok((
                JsPlace::Var(self.zombie(format!(
                    "a struct with a `{}` tail is not supported by mires; only a slice, \
                     `str`, or `dyn` tail is supported",
                    self.type_display(tail_ty),
                ))),
                DerefCarry::None,
                PlaceMeta::Plain,
            ));
        }
        let tail_meta = if is_str_tail {
            PlaceMeta::Str(StrPlace::Fat {
                mutable: true,
                identity: None,
            })
        } else {
            PlaceMeta::Plain
        };
        let key_name = value::key_name(self.interns, key).expect("tail field key");
        let heap = self.heap();
        let owner_peeled = self.table.peeled(owner_ty);
        if heap.is_unregistered_typed_heap()
            && !heap.raw_alloc_reachable
            && !heap.is_rc_retyped(owner_peeled)
            && !heap.is_rc_retyped(tail_peeled)
        {
            let r_id = jsast::id("$r");
            let read_tail_buf = jsast::cond(
                is_js_obj(&r_id),
                value::field_expr(self.interns, r_id.clone(), key),
                r_id.clone(),
            );
            if let Some(raw_ptr) = raw_tail {
                let rp_id = jsast::id("$rp");
                let s_id = jsast::id("$s");
                let rec = jsast::cond(
                    is_js_obj(&s_id),
                    jsast::index(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id.clone())),
                    s_id.clone(),
                );
                let slice = jsast::call(
                    jsast::arrow_block(
                        vec!["$rp".to_owned()],
                        vec![
                            jsast::const_("$s", jsast::member(rp_id.clone(), PTR)),
                            jsast::const_("$r", rec),
                            jsast::ret(ptr::fat_slice(
                                read_tail_buf,
                                jsast::num(0),
                                jsast::member(rp_id, META),
                            )),
                        ],
                    ),
                    vec![raw_ptr],
                );
                return Ok((JsPlace::Deref(slice), DerefCarry::None, tail_meta));
            }
            let m_id = jsast::id("$m");
            let slice = jsast::call(
                jsast::arrow(
                    vec!["$r".to_owned(), "$m".to_owned()],
                    ptr::fat_slice(read_tail_buf, jsast::num(0), m_id),
                ),
                vec![record, tail],
            );
            return Ok((JsPlace::Deref(slice), DerefCarry::None, tail_meta));
        }
        let key_str = jsast::string(key_name);
        if let Some(raw_ptr) = raw_tail {
            return Ok((
                JsPlace::Deref(shim_call(ShimHelper::TailSliceRaw, vec![raw_ptr, key_str])),
                DerefCarry::None,
                tail_meta,
            ));
        }
        Ok((
            JsPlace::Deref(shim_call(
                ShimHelper::TailSlice,
                vec![record, key_str, tail],
            )),
            DerefCarry::None,
            tail_meta,
        ))
    }

    /// The address of an element of `base` (of type `base_ty`) when the element has no storage
    /// ([`element_is_unit`]), and `None` when it has. Every element of such a run is at one
    /// address: the one the base already had, the data pointer of a slice (its `buf`, which is
    /// what `as_ptr` answers), or the reference form of a zero-sized array. None of the three
    /// reads an element.
    fn unit_element(&mut self, base: &JsPlace, base_ty: TypeId, element: TypeId) -> Option<Expr> {
        if let JsPlace::Unit(address) = base {
            return Some(address.clone());
        }
        if !element_is_unit(self.table, base_ty, element) {
            return None;
        }
        let base = self.read_place(base);
        Some(match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => ptr::slot_buf(base),
            _ => base,
        })
    }

    /// `pointer.buf[pointer.off]`, hoisting non-duplicable `pointer` expressions once via `reread`.
    fn slot_element(&mut self, pointer: Expr) -> Expr {
        super::ptr::slot_element_unwrapped(self, pointer)
    }

    /// One element of a slot-pointed `[E; N]` (plain slot or window slot), normalized once
    /// through `lower_unwindow_cx` into a hoisted temporary so `buf` and `off` come from the same
    /// record without double evaluation.
    fn unwindow_element(&mut self, pointer: Expr, length: u64, index: Expr) -> Expr {
        let width = if self.opts.is_optimized() { length } else { 0 };
        let unwindowed = self
            .lower_unwindow_cx(WindowSlotExpr::from_expr(pointer), width)
            .into_expr();
        let (setup, slot) = self.reread(unwindowed, &[BUF, OFF]);
        jsast::index(
            super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
            offset(ptr::slot_off(slot), index),
        )
    }

    /// One element of an array or a slice: `base[i]` or `base.buf[base.off + i]`.
    pub fn element_expr(&mut self, base_ty: TypeId, base: Expr, index: Expr) -> Expr {
        match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => {
                let (setup, base) = self.reread(base, &[BUF, OFF]);
                jsast::index(
                    super::ptr::sequenced(setup, ptr::slot_buf(base.clone())),
                    offset(ptr::slot_off(base), index),
                )
            }
            _ => jsast::index(base, index),
        }
    }

    /// The index a `ConstantIndex` projection reads.
    fn constant_index(&self, base_ty: TypeId, base: Expr, offset: u64, from_end: bool) -> Expr {
        if !from_end {
            return jsast::num(offset as f64);
        }
        let length = match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => ptr::slot_len(base),
            _ => jsast::member(base, "length"),
        };
        jsast::binary(BinOp::Sub, length, jsast::num(offset as f64))
    }

    /// A `Subslice` projection (`place.rs::subslice`).
    fn subslice(
        &mut self,
        base_ty: TypeId,
        base: Expr,
        from: u64,
        to: u64,
        from_end: bool,
    ) -> Res<(Expr, TypeId)> {
        if self.is_utf16_str_slice_ty(base_ty) {
            let value = if !from_end {
                jsast::method_call(
                    base,
                    "slice",
                    vec![jsast::num(from as f64), jsast::num(to as f64)],
                )
            } else if to == 0 {
                if from == 0 {
                    base
                } else {
                    jsast::method_call(base, "slice", vec![jsast::num(from as f64)])
                }
            } else {
                let (setup, s) = self.reread(base, &[]);
                let end = jsast::binary(
                    BinOp::Sub,
                    jsast::member(s.clone(), "length"),
                    jsast::num(to as f64),
                );
                super::ptr::sequenced(
                    setup,
                    jsast::method_call(s, "slice", vec![jsast::num(from as f64), end]),
                )
            };
            return Ok((value, base_ty));
        }
        match value::kind(self.table, base_ty) {
            Some(TypeKind::Slice(_)) => {
                let len = ptr::slot_len(base.clone());
                let len = if from_end {
                    let trimmed = from + to;
                    if trimmed == 0 {
                        len
                    } else {
                        jsast::binary(BinOp::Sub, len, jsast::num(trimmed as f64))
                    }
                } else {
                    jsast::num(to.saturating_sub(from) as f64)
                };
                let value = ptr::fat_slice(
                    ptr::slot_buf(base.clone()),
                    offset(ptr::slot_off(base), jsast::num(from as f64)),
                    len,
                );
                Ok((value, base_ty))
            }
            Some(TypeKind::Array { length, .. }) => {
                let size = *length;
                let end = if from_end {
                    size.saturating_sub(to)
                } else {
                    to
                };
                let value = jsast::method_call(
                    base,
                    "slice",
                    vec![jsast::num(from as f64), jsast::num(end as f64)],
                );
                // The subslice of a fixed size array is another fixed size array; its type is not
                // in the table unless the body mentions it, and nothing after a `Subslice` asks
                // for it but a further projection, which reads the same element type.
                Ok((value, base_ty))
            }
            _ => Err(decline(OpClass::Place, "subslice of a non-array place")),
        }
    }

    /// The element type of an array or slice.
    pub fn element_ty(&self, ty: TypeId) -> Res<TypeId> {
        match value::kind(self.table, ty) {
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => Ok(*element),
            _ => Err(decline(OpClass::Place, "index of a non-array place")),
        }
    }

    /// The expression that reads a place.
    pub fn read_place(&mut self, place: &JsPlace) -> Expr {
        match place {
            JsPlace::Var(expr) | JsPlace::Deref(expr) => expr.clone(),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectByte { signed },
            } => self.emit_read_byte(pointer.clone(), *signed),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectU16,
            } => self.emit_read_u16_slot(pointer.clone()),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectScalar(pointee),
            } => self.slot_element_read_scalar_typed(*pointee, pointer.clone(), None),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate,
            } => self.slot_element_read_scalar(pointer.clone()),
            JsPlace::ByteAt { buf, off, signed } => {
                let mut args = vec![buf.clone(), off.clone()];
                if *signed {
                    args.push(Expr::Bool(true));
                }
                shim_call(ShimHelper::ReadByteAt, args)
            }
            JsPlace::SoaElem {
                buf,
                off,
                elem_ty,
                sub_path,
            } => {
                if let Some((layout, agg)) = self
                    .soa_layout(*elem_ty)
                    .and_then(|l| l.aggregate_at(sub_path).map(|a| (l, a)))
                {
                    self.soa_read_agg(layout, agg, buf.clone(), off.clone())
                } else {
                    jsast::undefined()
                }
            }
            JsPlace::SoaBool { buf, col, off } => super::soa::decode_bool(jsast::index(
                jsast::member(buf.clone(), col.clone()),
                off.clone(),
            )),
            JsPlace::Array {
                pointer,
                element,
                length,
                pod_flat,
            } => {
                if let Some(inlined) =
                    self.try_inline_read_array(*element, *length, *pod_flat, pointer)
                {
                    inlined
                } else if let Some(pf_elem) = *pod_flat {
                    if self.opts.is_optimized() && !self.byte_views.raw_byte_derefs() && *length > 0
                    {
                        self.emit_pod_flat_window_read(pointer.clone(), *length, pf_elem)
                    } else {
                        let raw_read = shim_call(
                            ShimHelper::ReadArray,
                            vec![pointer.clone(), jsast::num(*length as f64)],
                        );
                        self.coerce_pod_flat_typed_array(raw_read, pf_elem)
                    }
                } else {
                    shim_call(
                        ShimHelper::ReadArray,
                        vec![pointer.clone(), jsast::num(*length as f64)],
                    )
                }
            }
            JsPlace::FlatSub {
                buf,
                off,
                width,
                ty,
            } => self.read_flat_sub(buf.clone(), off.clone(), *width, *ty),
            JsPlace::FlatI64Elem { buf, index, signed } => {
                self.read_flat_i64_elem(buf.clone(), index.clone(), *signed)
            }
            JsPlace::SplitI64Field {
                base,
                key_lo,
                key_hi,
                signed,
            } => self.read_split_i64_field(base.clone(), key_lo, key_hi, *signed),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => {
                jsast::method_call(str_expr.clone(), "charCodeAt", vec![idx_expr.clone()])
            }
            JsPlace::Unit(_) => jsast::undefined(),
        }
    }

    pub(super) fn read_split_i64_field(
        &mut self,
        base: Expr,
        key_lo: &str,
        key_hi: &str,
        signed: bool,
    ) -> Expr {
        let mut seq = Vec::new();
        let base_ref = if matches!(base, Expr::Ident(_)) {
            base
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                base,
            ));
            jsast::id(name)
        };
        let pair = super::i64_pair::I64PairExpr::new(
            super::i64_pair::Int32Expr::split_field(base_ref.clone(), key_lo),
            super::i64_pair::Int32Expr::split_field(base_ref, key_hi),
        );
        let packed = pair.into_bigint(signed).into_expr();
        super::ptr::sequenced_vec(seq, packed)
    }

    fn read_flat_i64_elem(&mut self, buf: Expr, index: Expr, signed: bool) -> Expr {
        let mut seq = Vec::new();
        let buf_ref = if matches!(buf, Expr::Ident(_)) {
            buf
        } else {
            let name = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(name.clone()), buf));
            jsast::id(name)
        };
        let const_lane = match &index {
            Expr::Num(n) if n.fract() == 0.0 && *n >= 0.0 && *n <= u32::MAX as f64 => {
                Some(*n * 2.0)
            }
            _ => None,
        };
        let pair = if let Some(base_lane) = const_lane {
            super::i64_pair::I64PairExpr::new(
                super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref.clone(),
                    jsast::num(base_lane),
                ),
                super::i64_pair::Int32Expr::int32_array_elem(buf_ref, jsast::num(base_lane + 1.0)),
            )
        } else {
            let name = self.alloc_temp();
            let lane = jsast::binary(BinOp::Shl, index, jsast::num(1.0));
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(name.clone()),
                lane,
            ));
            let lane_id = jsast::id(name);
            super::i64_pair::I64PairExpr::new(
                super::i64_pair::Int32Expr::int32_array_elem(buf_ref.clone(), lane_id.clone()),
                super::i64_pair::Int32Expr::int32_array_elem(
                    buf_ref,
                    jsast::binary(BinOp::BitOr, lane_id, jsast::num(1.0)),
                ),
            )
        };
        let packed = pair.into_bigint(signed).into_expr();
        super::ptr::sequenced_vec(seq, packed)
    }

    /// The statements that write `value` to a place of type `ty` (`place.rs::write_place`).
    pub fn write_place(&mut self, place: JsPlace, ty: TypeId, value: Expr) -> Res<Vec<Stmt>> {
        match place {
            JsPlace::Var(Expr::Member(obj, key)) if key == "__proto__" => {
                Ok(vec![jsast::expr_stmt(value::define_proto_prop(
                    *obj, value,
                ))])
            }
            JsPlace::Var(target) => {
                let Ok(target) = jsast::AssignTarget::try_from_expr(target) else {
                    return Err(decline(
                        OpClass::Place,
                        "a write to a place whose expression is not assignable (an inlined value used as storage)",
                    ));
                };
                Ok(vec![jsast::assign_stmt(target, value)])
            }
            JsPlace::Deref(target) => {
                if self.flat_i64_array_info(ty).is_some() {
                    return Ok(vec![jsast::expr_stmt(jsast::method_call(
                        target,
                        "set",
                        vec![value],
                    ))]);
                }
                match target {
                    Expr::Index(..) => self.overwrite_indirect(ty, target, value),
                    _ => self.write_indirect(ty, target, value),
                }
            }
            JsPlace::Slot {
                access: SlotAccess::DirectU16,
                ..
            } => Err(decline(
                OpClass::Place,
                "write through read-only DirectU16 slot under Utf16StrPlan",
            )),
            JsPlace::Slot {
                pointer,
                access: SlotAccess::DirectByte { .. },
            } => {
                if let Some(stmts) = self.try_emit_world2_byte_store(&pointer, &value) {
                    return Ok(stmts);
                }
                Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::WriteByte,
                    vec![pointer, value],
                ))])
            }
            JsPlace::Slot { pointer, access } => {
                let indirect = matches!(access, SlotAccess::IndirectAggregate);
                if !indirect {
                    if self.opts.is_optimized() {
                        if let Some(stmts) =
                            self.try_inline_unscale_scalar_write(ty, &pointer, &value)
                        {
                            return Ok(stmts);
                        }
                    } else if let Some(stmts) =
                        self.try_emit_world2_scalar_write(ty, &pointer, &value)
                    {
                        return Ok(stmts);
                    }
                }
                let mut target = self.slot_element(pointer);
                let mut stmts = Vec::new();
                loop {
                    match target {
                        Expr::Seq(mut items) => {
                            if let Some(tail) = items.pop() {
                                for setup in items {
                                    stmts.push(jsast::expr_stmt(setup));
                                }
                                target = tail;
                            } else {
                                target = Expr::Seq(items);
                                break;
                            }
                        }
                        other => {
                            target = other;
                            break;
                        }
                    }
                }
                if indirect {
                    stmts.extend(self.write_indirect(ty, target, value)?);
                    Ok(stmts)
                } else if let Expr::Member(obj, key) = target {
                    if key == "__proto__" {
                        stmts.push(jsast::expr_stmt(value::define_proto_prop(*obj, value)));
                        Ok(stmts)
                    } else {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::Member(obj, key),
                            value,
                        ));
                        Ok(stmts)
                    }
                } else {
                    let Ok(target) = jsast::AssignTarget::try_from_expr(target) else {
                        return Err(decline(
                            OpClass::Place,
                            "a write to a place whose expression is not assignable (an inlined value used as storage)",
                        ));
                    };
                    stmts.push(jsast::assign_stmt(target, value));
                    Ok(stmts)
                }
            }
            JsPlace::ByteAt { buf, off, .. } => Ok(vec![jsast::expr_stmt(shim_call(
                ShimHelper::WriteByteAt,
                vec![buf, off, value],
            ))]),
            JsPlace::SoaElem {
                buf,
                off,
                elem_ty,
                sub_path,
            } => {
                let Some((layout, agg)) = self
                    .soa_layout(elem_ty)
                    .and_then(|l| l.aggregate_at(&sub_path).map(|a| (l, a)))
                else {
                    return Err(decline(OpClass::Place, "SoA layout missing on write"));
                };
                let maybe_uninit = self.table.crosses_transparent_union(ty);
                self.soa_write_agg_maybe_uninit(layout, agg, buf, off, value, maybe_uninit)
            }
            JsPlace::SoaBool { buf, col, off } => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::member(buf, col), off),
                super::soa::encode_bool(value),
            )]),
            JsPlace::Array {
                pointer,
                length,
                pod_flat,
                ..
            } => {
                if self.opts.is_optimized() && !self.byte_views.raw_byte_derefs() && length > 0 {
                    if let Some(pf_elem) = pod_flat.or_else(|| {
                        self.pod_flat_layout(ty)
                            .filter(|l| l.len == length)
                            .map(|l| l.elem)
                    }) {
                        return Ok(self.emit_pod_flat_deref_write(pointer, value, length, pf_elem));
                    }
                }
                let mut args = vec![pointer, value];
                if let Some((element, _)) = self.flat_array_shape(ty) {
                    if self.table.is_indirect(element) {
                        args.push(Expr::Bool(true));
                        if self.can_direct_plain_store(element) {
                            args.push(Expr::Bool(true));
                        }
                    }
                }
                Ok(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::WriteArray,
                    args,
                ))])
            }
            JsPlace::FlatSub {
                buf, off, width, ..
            } => Ok(self.write_flat_sub_stmts(buf, off, width, value)),
            JsPlace::FlatI64Elem { buf, index, .. } => {
                let mut stmts = Vec::new();
                let pair = super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut stmts);
                let const_idx = match &index {
                    Expr::Num(n)
                        if n.fract() == 0.0 && *n >= 0.0 && *n <= (usize::MAX / 2) as f64 =>
                    {
                        Some(*n as usize)
                    }
                    _ => None,
                };
                let dyn_idx = if const_idx.is_some() {
                    None
                } else {
                    Some(index)
                };
                super::i64_pair::emit_assign_interleaved_pair(
                    self, &mut stmts, buf, const_idx, dyn_idx, pair,
                );
                Ok(stmts)
            }
            JsPlace::SplitI64Field {
                base,
                key_lo,
                key_hi,
                ..
            } => {
                let mut stmts = Vec::new();
                let pair = super::i64_pair::BigIntExpr::from_bigint(value)
                    .materialize_and_unpack(self, &mut stmts);
                self.emit_assign_split_i64_field_pair(&mut stmts, base, key_lo, key_hi, pair);
                Ok(stmts)
            }
            JsPlace::Utf16CodeUnit { .. } => Err(decline(
                OpClass::Place,
                "write to immutable Utf16Str &[u16] code unit",
            )),
            // Nothing to store. A value with effects of its own is still evaluated.
            JsPlace::Unit(_) => Ok(match value {
                Expr::Undefined => Vec::new(),
                value => vec![jsast::expr_stmt(value)],
            }),
        }
    }

    /// `&place` / `&mut place` (`place.rs::codegen_ref`).
    pub fn borrow_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.borrow_view_for(None, root, path, mutable)
    }

    /// Like [`Self::borrow_view`], carrying the defining SSA [`ValueId`] when available so
    /// address-observation analysis inspects only this borrow's uses rather than unioning all
    /// identical-path borrows in the function.
    pub(in crate::lower::js) fn borrow_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if !mutable {
            if let Root::Cell(cell) = root {
                if path.is_empty() && self.is_unboxed_map_key_cell(*cell) {
                    return self.cell_expr(*cell);
                }
            } else if let Root::Value(v) = root {
                if path == [Proj::Deref] && self.unboxed_map_key_cell(*v).is_some() {
                    return self.expr_of(*v);
                }
            }
        }
        let track_addr = match result {
            Some(r) => !path.is_empty() && self.view_may_observe_addr(&[r]),
            None => self.borrow_view_may_observe_addr(root, path, mutable),
        };
        let walk = self.walk_place_with(root, path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: true,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![value])
                    } else {
                        value
                    }
                }
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    let live = shim_call(ShimHelper::DetachStrMemo, vec![value]);
                    if self.needs_byte_slice_ref() {
                        shim_call(ShimHelper::ByteSliceRef, vec![live])
                    } else {
                        live
                    }
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), false) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    if self.is_fat_str() {
                        if self.needs_byte_slice_ref() {
                            shim_call(ShimHelper::ByteSliceRef, vec![value])
                        } else {
                            value
                        }
                    } else {
                        self.bytes_to_str(value)
                    }
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => identity,
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::FatIdentity(identity), false) => identity,
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (_, false) => self.read_place(&walk.place),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            if self.needs_byte_slice_ref() {
                if let Some(TypeKind::Slice(element)) = value::kind(self.table, walk.ty) {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(self.table, *element)
                    {
                        let mut args = vec![identity];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Ok(shim_call(ShimHelper::ByteSliceRef, args));
                    }
                }
            }
            return Ok(identity);
        }
        if let JsPlace::Array {
            pointer,
            length: width,
            ..
        } = &walk.place
        {
            if self.table.is_indirect(walk.ty) {
                if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                    let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                    return Ok(self.raw_array_to_ref_for(
                        walk.ty,
                        element,
                        *width,
                        pointer.clone(),
                        seeds.as_deref(),
                    ));
                }
                return Ok(shim_call(
                    ShimHelper::ArrayRef,
                    vec![pointer.clone(), jsast::num(*width as f64)],
                ));
            }
            return Ok(pointer.clone());
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::ptr::peel_seq(buf);
            let window = super::ptr::sequenced_vec(pre, ptr::window_slot(buf_tail, off, width));
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                let seeds = self.matching_borrow_array_ref_seeds(walk.ty, root, path, mutable);
                return Ok(self.raw_array_to_ref_for(
                    walk.ty,
                    element,
                    width,
                    window,
                    seeds.as_deref(),
                ));
            }
            return Ok(shim_call(
                ShimHelper::ArrayRef,
                vec![window, jsast::num(width as f64), jsast::num(1.0)],
            ));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping borrow of SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(OpClass::Place, "escaping borrow of SoA bool field"));
        }
        if matches!(walk.place, JsPlace::FlatI64Elem { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of FlatI64Array element",
            ));
        }
        if matches!(walk.place, JsPlace::SplitI64Field { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping borrow of split i64 struct field",
            ));
        }
        if self.table.is_indirect(walk.ty) {
            let elide_pod_init = self.opts.is_optimized()
                && super::ptr::is_deeply_freeze_and_uninit_free(self.table, self.interns, walk.ty)
                && !self.path_crosses_union(root, path)
                && ((!mutable && !track_addr)
                    || self.is_initialized_container_slot_origin(root, path));
            if track_addr && !self.is_byte_slice_ref_ty(walk.ty) {
                return Ok(self.track_indirect_addr_place(
                    walk.place,
                    walk.ty,
                    walk.meta,
                    elide_pod_init,
                ));
            }
            let value = self.read_indirect_borrow_place(&walk.place, walk.ty, elide_pod_init);
            if self.needs_byte_slice_ref() {
                if let Some(TypeKind::Slice(element)) =
                    value::kind(self.table, self.table.peeled(walk.ty))
                {
                    if let Some(TypeKind::Integer {
                        width: mires_object::jir::types::IntWidth::W8,
                        signed,
                    }) = value::kind(self.table, self.table.peeled(*element))
                    {
                        let mut args = vec![value];
                        if *signed {
                            args.push(Expr::Bool(true));
                        }
                        return Ok(shim_call(ShimHelper::ByteSliceRef, args));
                    }
                }
            }
            return Ok(value);
        }
        let slot = self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
        if track_addr {
            if let PlaceMeta::Field(f) = &walk.meta {
                if f.needs_addr_meta() {
                    return Ok(attach_field_addr_meta(slot, f));
                }
            }
        }
        Ok(slot)
    }

    fn is_byte_slice_ref_ty(&self, ty: TypeId) -> bool {
        self.needs_byte_slice_ref()
            && matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Slice(element))
                    if matches!(
                        value::kind(self.table, self.table.peeled(*element)),
                        Some(TypeKind::Integer {
                            width: mires_object::jir::types::IntWidth::W8,
                            ..
                        })
                    )
            )
    }

    fn path_crosses_union(&self, root: &Root, path: &[Proj]) -> bool {
        let Some(mut cur_ty) = self.func.root_ty(*root) else {
            return true;
        };
        for step in path {
            if self.table.crosses_transparent_union(cur_ty)
                || matches!(
                    value::kind(self.table, self.table.peeled(cur_ty)),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    })
                )
            {
                return true;
            }
            match step {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = pt;
                }
                Proj::Field { ty, .. } => {
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Ok(elem) = self.element_ty(self.table.peeled(cur_ty)) else {
                        return true;
                    };
                    cur_ty = elem;
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        self.table.crosses_transparent_union(cur_ty)
            || matches!(
                value::kind(self.table, self.table.peeled(cur_ty)),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
    }

    /// True iff `root` + `path` provably originates from an already-initialized container
    /// (`Static`, `Box::new`, `Const`, initialized `[T; N]`, `Vec::from_elem`/`from_array`, or a
    /// slice of a `packed_arr_vec_types` `Vec<T>` where `set_len`/`as_mut_ptr` are disqualified
    /// program-wide), so even mutable or address-tracked borrows of deeply-`Freeze`,
    /// `MaybeUninit`-free elements never encounter an `undefined` slot.
    fn is_initialized_container_slot_origin(&self, root: &Root, path: &[Proj]) -> bool {
        use mires_object::jir::semantic::{BinaryOp, CallSemantic, StandardOperation as SO};

        if self.path_crosses_union(root, path) {
            return false;
        }
        let mut cur_root = *root;
        let mut seen = BTreeSet::new();
        for _ in 0..16 {
            match cur_root {
                Root::Cell(_) => return false,
                Root::Value(v) => {
                    if !seen.insert(v) {
                        return false;
                    }
                    let Some(def) = self.def_of(v) else {
                        return false;
                    };
                    match &def.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        }
                        | OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: src,
                            ..
                        }
                        | OpKind::SliceView { ptr: src, .. }
                        | OpKind::Field { base: src, .. } => {
                            cur_root = Root::Value(*src);
                        }
                        OpKind::BorrowView {
                            root: inner_root,
                            path: inner_path,
                            ..
                        } => {
                            if self.path_crosses_union(inner_root, inner_path) {
                                return false;
                            }
                            cur_root = *inner_root;
                        }
                        OpKind::Const(_) | OpKind::Repeat { .. } => {
                            return true;
                        }
                        OpKind::Aggregate { ty, fields, .. } => {
                            if matches!(
                                value::kind(self.table, self.table.peeled(*ty)),
                                Some(TypeKind::Array { .. })
                            ) {
                                return true;
                            }
                            let mut non_zst = fields.iter().copied().filter(|&f| {
                                self.func.ty(f).is_some_and(|t| !self.table.is_zst(t))
                            });
                            let Some(sole) = non_zst.next() else {
                                return false;
                            };
                            if non_zst.next().is_some() {
                                return false;
                            }
                            cur_root = Root::Value(sole);
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            args,
                            ..
                        } => match std_op {
                            SO::BoxNew
                            | SO::NativeVecFromElemZeroed
                            | SO::NativeVecFromArray
                            | SO::VecFromElem
                            | SO::VecFromBoxArray
                            | SO::SliceToVec => return true,
                            SO::NativeVecAsSlice
                            | SO::NativeVecAsMutSlice
                            | SO::VecAsSlice
                            | SO::VecAsMutSlice => {
                                let Some(&vec_arg) = args.first() else {
                                    return false;
                                };
                                let Some(arg_ty) = self.func.ty(vec_arg) else {
                                    return false;
                                };
                                let vec_ty =
                                    value::pointee_of(self.table, self.table.peeled(arg_ty))
                                        .unwrap_or(arg_ty);
                                return self
                                    .heap()
                                    .packed_arr_vec_types
                                    .contains(&self.table.peeled(vec_ty));
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                }
            }
        }
        false
    }

    fn read_indirect_borrow_place(
        &mut self,
        place: &JsPlace,
        ty: TypeId,
        elide_pod_init: bool,
    ) -> Expr {
        if !elide_pod_init {
            if let JsPlace::Slot {
                pointer,
                access: SlotAccess::IndirectAggregate,
            } = place
            {
                if let Some(dag) = self.pod_init_dag(ty) {
                    return match super::ptr::unwrap_rt_box(super::ptr::unwrap_offset_cond(
                        pointer.clone(),
                    )) {
                        Ok((prefix, inner)) => super::ptr::sequenced_vec(prefix, inner),
                        Err(raw) => self.emit_pod_init_ref_guarded(raw, dag),
                    };
                }
            }
        }
        self.read_place(place)
    }

    fn track_indirect_addr_place(
        &mut self,
        place: JsPlace,
        ty: TypeId,
        meta: PlaceMeta,
        elide_pod_init: bool,
    ) -> Expr {
        if self.flat_i64_array_info(ty).is_some() {
            return self.read_place(&place);
        }
        match meta {
            PlaceMeta::Field(f) => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                let (base, key) = match place {
                    JsPlace::Var(Expr::Member(base, name)) => (*base, jsast::string(name)),
                    JsPlace::Var(Expr::Index(base, key)) => (*base, *key),
                    other => return self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                };
                let mut args = vec![
                    base,
                    key,
                    jsast::num(f.field_offset as f64),
                    jsast::num(f.parent_size as f64),
                ];
                if let Some((ps, _, _)) = f
                    .parent_slot
                    .filter(|(e, _, _)| matches!(e, Expr::Ident(_)))
                {
                    args.push(ps);
                }
                shim_call(ShimHelper::TrackField, args)
            }
            PlaceMeta::Plain => {
                if !self.heap().ty_needs_field_box_tracking(self.table, ty) {
                    return self.read_indirect_borrow_place(&place, ty, elide_pod_init);
                }
                match place {
                    JsPlace::Var(Expr::Index(base, idx)) => {
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        shim_call(
                            ShimHelper::TrackElem,
                            vec![*base, *idx, jsast::num(elem_size as f64)],
                        )
                    }
                    JsPlace::Slot {
                        pointer,
                        access: SlotAccess::IndirectAggregate,
                    } => {
                        let elem_size = value::size_of(self.table, ty).unwrap_or(1);
                        let (setup, slot) = self.reread(pointer, &[BUF, OFF]);
                        let mut seq = Vec::new();
                        if let Some(s) = setup {
                            seq.push(s);
                        }
                        if !elide_pod_init {
                            if let Some(dag) = self.pod_init_dag(ty) {
                                let init_call =
                                    shim_call(ShimHelper::PodInitSlot, vec![slot.clone(), dag]);
                                if self.opts.is_optimized()
                                    && self.opts.profile
                                        != Some(mires_object::opts::Profile::ReleaseSize)
                                {
                                    let needs_init = jsast::binary(
                                        BinOp::Or,
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::unary(
                                                jsast::UnOp::TypeOf,
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::string("string"),
                                        ),
                                        jsast::binary(
                                            BinOp::StrictEq,
                                            jsast::index(
                                                ptr::slot_buf(slot.clone()),
                                                ptr::slot_off(slot.clone()),
                                            ),
                                            jsast::undefined(),
                                        ),
                                    );
                                    seq.push(jsast::binary(BinOp::And, needs_init, init_call));
                                } else {
                                    seq.push(init_call);
                                }
                            }
                        }
                        super::ptr::sequenced_vec(
                            seq,
                            shim_call(
                                ShimHelper::TrackElem,
                                vec![
                                    ptr::slot_buf(slot.clone()),
                                    ptr::slot_off(slot),
                                    jsast::num(elem_size as f64),
                                ],
                            ),
                        )
                    }
                    other => self.read_indirect_borrow_place(&other, ty, elide_pod_init),
                }
            }
            _ => self.read_indirect_borrow_place(&place, ty, elide_pod_init),
        }
    }

    /// Detects `&raw const agg.field` / `&agg.field as *const Leaf` where `agg` is a zero-padding
    /// homogeneous POD aggregate over `Leaf` (`count >= 2`, e.g. `&points[idx].x as *const f32` in
    /// `lyon_path::interpolated_attributes`) and lowers it to `__rt.pod_elem_view(agg_slot, count,
    /// dag[, elem_off])` so downstream `slice::from_raw_parts` and pointer arithmetic can walk across
    /// sibling fields and adjacent elements in the enclosing buffer.
    fn try_pod_elem_field_raw_view(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
    ) -> Res<Option<Expr>> {
        // Unfold single-use inlined `BorrowView`/`RawView` chains (e.g. `RawView([Deref])` over
        // `BorrowView([Deref, Index(idx), Field(0)])`), bounded to 8 hops.
        let mut cur_root = *root;
        let mut cur_path: Vec<Proj> = path.to_vec();
        for _ in 0..8 {
            if let (Root::Value(v), Some(Proj::Deref)) = (cur_root, cur_path.first()) {
                if self.is_inline(v) {
                    if let Some(Op {
                        kind:
                            OpKind::BorrowView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            }
                            | OpKind::RawView {
                                root: inner_root,
                                path: inner_path,
                                ..
                            },
                        ..
                    }) = self.def_of(v)
                    {
                        cur_root = *inner_root;
                        let mut combined = inner_path.clone();
                        combined.extend_from_slice(&cur_path[1..]);
                        cur_path = combined;
                        continue;
                    }
                }
            }
            break;
        }
        if cur_path.is_empty() {
            return Ok(None);
        }
        // Bail before emitting any AST if the place lands inside an SoA container.
        if let Root::Value(v) = cur_root {
            if self.state.has_soa_elem_or_sub(v) || self.is_inline_soa_view(v) {
                return Ok(None);
            }
        }
        // Symbolically walk types along `cur_path` to find the trailing pure-`Proj::Field` suffix.
        let Some(mut ty) = self.func.root_ty(cur_root) else {
            return Ok(None);
        };
        // `step_tys[i]` is the type *before* applying `cur_path[i]`; `step_tys[len]` is the leaf type.
        let mut step_tys: Vec<TypeId> = Vec::with_capacity(cur_path.len() + 1);
        let mut field_offsets: Vec<Option<u64>> = Vec::with_capacity(cur_path.len());
        let mut variant: Option<u32> = None;
        for proj in &cur_path {
            step_tys.push(ty);
            match proj {
                Proj::Downcast { variant: v } => {
                    variant = Some(*v);
                    field_offsets.push(None);
                }
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, ty) else {
                        return Ok(None);
                    };
                    if self.soa_layout(pt).is_some() {
                        return Ok(None);
                    }
                    ty = pt;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let peeled = self.table.peeled(ty);
                    let elem = match self.table.get(peeled).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            *element
                        }
                        _ => return Ok(None),
                    };
                    if self.soa_layout(elem).is_some() {
                        return Ok(None);
                    }
                    ty = elem;
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Subslice { .. } => {
                    variant = None;
                    field_offsets.push(None);
                }
                Proj::Field {
                    field,
                    ty: field_ty,
                } => {
                    if variant.is_some() {
                        field_offsets.push(None);
                    } else {
                        let off = self.table.field(ty, None, *field).map(|d| d.offset);
                        field_offsets.push(off);
                    }
                    if self.soa_layout(*field_ty).is_some() {
                        return Ok(None);
                    }
                    ty = *field_ty;
                    variant = None;
                }
            }
        }
        let leaf_ty = ty;
        if self.table.is_zst(leaf_ty) || !is_slot_pointee(self.table, leaf_ty) {
            return Ok(None);
        }
        let Some(elem_size) = value::size_of(self.table, leaf_ty).filter(|&s| s > 0) else {
            return Ok(None);
        };
        // Find the start of the contiguous trailing pure-`Proj::Field` suffix.
        let mut suffix_start = cur_path.len();
        while suffix_start > 0
            && matches!(cur_path[suffix_start - 1], Proj::Field { .. })
            && field_offsets[suffix_start - 1].is_some()
        {
            suffix_start -= 1;
        }
        if suffix_start == cur_path.len() {
            return Ok(None);
        }
        // Choose the outermost boundary `k` in `suffix_start..cur_path.len()` whose aggregate type
        // is a zero-padding homogeneous POD aggregate of `>= 2` elements of `leaf_ty`.
        let mut matched: Option<(usize, TypeId, u64, Expr, u64)> = None;
        for k in suffix_start..cur_path.len() {
            let agg_ty = step_tys[k];
            if !self.table.is_indirect(agg_ty)
                || self.soa_layout(agg_ty).is_some()
                || self.pod_flat_layout(agg_ty).is_some()
            {
                continue;
            }
            let suffix_byte_offset: u64 = field_offsets[k..].iter().flatten().sum();
            if !suffix_byte_offset.is_multiple_of(elem_size) {
                continue;
            }
            // Preserve `field_ptr` (`Arc::as_ptr` / `Rc::as_ptr` / `container_of`) when projecting
            // a non-zero-offset field out of a `Slot` pointer deref (e.g. `ArcInner<usize>::data`).
            if suffix_byte_offset > 0
                && k > 0
                && matches!(cur_path[k - 1], Proj::Deref)
                && value::is_slot(self.table, step_tys[k - 1])
            {
                continue;
            }
            if let Some((count, dag)) = self.classify_pod_elem_dag(agg_ty, leaf_ty, true) {
                if count >= 2 {
                    matched = Some((k, agg_ty, count, dag, suffix_byte_offset / elem_size));
                    break;
                }
            }
        }
        let Some((k, agg_ty, count, dag, elem_off)) = matched else {
            return Ok(None);
        };
        if self.opts.is_optimized()
            && result.is_some_and(|r| {
                matches!(
                    self.field_raw_view_mode(r),
                    FieldRawViewMode::SingleElementOnly { .. }
                )
            })
        {
            return Ok(None);
        }
        let track_addr = result.is_some_and(|r| self.view_may_observe_addr(&[r]));
        let walk_prefix = self.walk_place_with(&cur_root, &cur_path[..k], track_addr)?;
        if matches!(
            walk_prefix.place,
            JsPlace::SoaElem { .. }
                | JsPlace::SoaBool { .. }
                | JsPlace::Unit(_)
                | JsPlace::ByteAt { .. }
                | JsPlace::FlatSub { .. }
        ) {
            return Ok(None);
        }
        let parent_slot = match walk_prefix.meta {
            PlaceMeta::FatIdentity(identity)
            | PlaceMeta::Str(
                StrPlace::Thin { identity }
                | StrPlace::Fat {
                    identity: Some(identity),
                    ..
                },
            ) => self.ref_to_raw(agg_ty, identity),
            PlaceMeta::ObjectValue => {
                let obj = self.read_place(&walk_prefix.place);
                self.ref_to_raw(agg_ty, obj)
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(agg_ty) => {
                let slot = match walk_prefix.place {
                    JsPlace::Var(Expr::Member(base, name)) => {
                        ptr::owned_field_slot(*base, jsast::string(name))
                    }
                    JsPlace::Var(Expr::Index(base, key)) => ptr::owned_field_slot(*base, *key),
                    place => self.slot_of(place, agg_ty)?,
                };
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            PlaceMeta::Field(f) => {
                let slot = self.slot_of(walk_prefix.place, agg_ty)?;
                if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                }
            }
            _ => self.slot_of(walk_prefix.place, agg_ty)?,
        };
        let mut args = vec![parent_slot, jsast::num(count as f64), dag];
        if elem_off > 0 {
            args.push(jsast::num(elem_off as f64));
        }
        Ok(Some(shim_call(ShimHelper::PodElemView, args)))
    }

    /// `&raw const place` / `&raw mut place` (`place.rs::codegen_raw_ptr`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "conservative raw_view entrypoint preserved for unit tests and direct callers"
        )
    )]
    pub fn raw_view(&mut self, root: &Root, path: &[Proj], mutable: bool) -> Res<Expr> {
        self.raw_view_for(None, root, path, mutable)
    }

    /// Like [`Self::raw_view`], carrying the defining SSA [`ValueId`] when available so local
    /// single-element use analysis can skip `pod_elem_view` and safe same-block `field_ptr` calls.
    pub(in crate::lower::js) fn raw_view_for(
        &mut self,
        result: Option<ValueId>,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Res<Expr> {
        if let Some(view) = self.try_pod_elem_field_raw_view(result, root, path)? {
            return Ok(view);
        }
        let track_addr = result.is_some_and(|r| self.view_may_observe_addr(&[r]));
        let walk = self.walk_place_with(root, path, track_addr)?;
        if value::is_str(self.table, walk.ty) {
            return Ok(match (walk.meta, mutable) {
                (
                    PlaceMeta::Str(StrPlace::Fat {
                        mutable: false,
                        identity,
                    }),
                    true,
                ) => {
                    let value = identity.unwrap_or_else(|| self.read_place(&walk.place));
                    shim_call(ShimHelper::DetachStrMemo, vec![value])
                }
                (PlaceMeta::Str(StrPlace::Fat { identity, .. }), _) => {
                    identity.unwrap_or_else(|| self.read_place(&walk.place))
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), true) => {
                    self.str_to_bytes_mut(identity)
                }
                (PlaceMeta::Str(StrPlace::Thin { identity }), false) => self.str_to_bytes(identity),
                (PlaceMeta::FatIdentity(identity), true) => self.str_to_bytes_mut(identity),
                (PlaceMeta::FatIdentity(identity), false) => self.str_to_bytes(identity),
                (_, true) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes_mut(value)
                }
                (_, false) => {
                    let value = self.read_place(&walk.place);
                    self.str_to_bytes(value)
                }
            });
        }
        if let PlaceMeta::FatIdentity(identity) = walk.meta {
            return Ok(self.ref_to_raw(walk.ty, identity));
        }
        if let JsPlace::Unit(address) = walk.place {
            return Ok(address);
        }
        if let JsPlace::SoaElem {
            buf, off, sub_path, ..
        } = walk.place
        {
            if sub_path.is_empty() {
                return Ok(ptr::slot(buf, off));
            }
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA nested sub-aggregate",
            ));
        }
        if matches!(walk.place, JsPlace::SoaBool { .. }) {
            return Err(decline(
                OpClass::Place,
                "escaping raw pointer to SoA bool field",
            ));
        }
        if let JsPlace::FlatSub {
            buf, off, width, ..
        } = walk.place
        {
            let (pre, buf_tail) = super::ptr::peel_seq(buf);
            return Ok(super::ptr::sequenced_vec(
                pre,
                ptr::window_slot(buf_tail, off, width),
            ));
        }
        if let JsPlace::Array {
            pointer, length: 0, ..
        } = walk.place
        {
            let mut args = vec![pointer, jsast::num(0)];
            if let Some((element, _)) = self.flat_array_shape(walk.ty) {
                if let Some(elem_size) = self
                    .table
                    .get(element)
                    .and_then(|d| d.layout.size())
                    .filter(|&s| s > 0)
                {
                    args.push(jsast::num(elem_size as f64));
                }
            }
            return Ok(shim_call(ShimHelper::ArrayRef, args));
        }
        if !is_slot_pointee(self.table, walk.ty) {
            return Ok(self.read_place(&walk.place));
        }
        match walk.meta {
            // An aggregate held as a value: its box, whatever expression the value was read with.
            PlaceMeta::ObjectValue => {
                return Ok(shim_call(
                    ShimHelper::Box,
                    vec![self.read_place(&walk.place)],
                ));
            }
            PlaceMeta::Field(FieldPlaceMeta {
                parent_slot: Some((parent_slot, key, offset)),
                ..
            }) => {
                let elide_field_ptr = self.opts.is_optimized()
                    && !self.table.is_indirect(walk.ty)
                    && (value::size_of(self.table, walk.ty) != Some(1)
                        || !self.byte_views.raw_byte_derefs()
                        || result.is_some_and(|r| self.raw_view_only_atomic_uses(r)))
                    && result.is_some_and(|r| {
                        self.field_raw_view_mode(r)
                            == FieldRawViewMode::SingleElementOnly {
                                elide_field_ptr: true,
                            }
                    });
                if !elide_field_ptr {
                    let key_expr = match key {
                        FieldKey::Name(name) => jsast::string(self.interns.str(name).unwrap_or("")),
                        FieldKey::Index(index) => jsast::num(f64::from(index)),
                        FieldKey::Transparent => jsast::undefined(),
                    };
                    let indirect = self.table.is_indirect(walk.ty);
                    let mode = if indirect {
                        1.0
                    } else if value::size_of(self.table, walk.ty) == Some(1) {
                        2.0
                    } else {
                        0.0
                    };
                    return Ok(shim_call(
                        ShimHelper::FieldPtr,
                        vec![
                            parent_slot,
                            key_expr,
                            jsast::num(mode),
                            jsast::num(offset as f64),
                        ],
                    ));
                }
            }
            PlaceMeta::Field(
                f @ FieldPlaceMeta {
                    owned_slot: true, ..
                },
            ) if self.table.is_indirect(walk.ty) => {
                if !track_addr
                    && result.is_some_and(|r| {
                        self.raw_view_is_proven_init_offset0_cast(r, root, path, walk.ty)
                    })
                {
                    return Ok(shim_call(
                        ShimHelper::Box,
                        vec![self.read_place(&walk.place)],
                    ));
                }
                let slot = match walk.place {
                    JsPlace::Var(Expr::Member(base, name)) => {
                        ptr::owned_field_slot(*base, jsast::string(name))
                    }
                    JsPlace::Var(Expr::Index(base, key)) => ptr::owned_field_slot(*base, *key),
                    place => self.slot_of(place, walk.ty)?,
                };
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            PlaceMeta::Field(f) => {
                let slot =
                    self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)?;
                return Ok(if track_addr && f.needs_addr_meta() {
                    attach_field_addr_meta(slot, &f)
                } else {
                    slot
                });
            }
            _ => {}
        }
        self.slot_of_view(walk.place, walk.ty, result, root, mutable, track_addr)
    }

    /// Like [`Self::slot_of`], additionally boxing a direct SSA `Root::Value` (e.g. a 1-field
    /// transparent closure or struct rebuilt by `abi_flat` after `box_cells`) into a 1-element
    /// slot `{ $b: [value], $o: 0 }` when aliasing/writeback/address soundness is proven.
    /// `Root::Cell` always fails closed via [`Self::slot_of`].
    fn slot_of_view(
        &self,
        place: JsPlace,
        ty: TypeId,
        result: Option<ValueId>,
        root: &Root,
        mutable: bool,
        track_addr: bool,
    ) -> Res<Expr> {
        if let JsPlace::Var(value) = place {
            if !matches!(value, Expr::Index(..) | Expr::Member(..)) && !self.table.is_indirect(ty) {
                if let Root::Value(root_v) = *root {
                    if self.can_box_direct_value_view(root_v, result, ty, mutable, track_addr) {
                        return Ok(ptr::slot(jsast::array(vec![value]), jsast::num(0)));
                    }
                }
            }
            return self.slot_of(JsPlace::Var(value), ty);
        }
        self.slot_of(place, ty)
    }

    fn can_box_direct_value_view(
        &self,
        root_v: ValueId,
        result: Option<ValueId>,
        walk_ty: TypeId,
        mutable: bool,
        track_addr: bool,
    ) -> bool {
        // Rule 1: `root_v` is defined in the same block as `res` and has no other uses anywhere
        // (aside from no-op drops), so no alias can observe writes, identity, or interior mutability.
        if let Some(res) = result {
            let root_block = value_def_block(self.func, self.def_loc(root_v), root_v);
            let res_block = self.def_loc(res).map(|(b, _)| RBlockId(b));
            if root_block.is_some()
                && root_block == res_block
                && value_sole_view_use(self.func, root_v, res)
            {
                return true;
            }
        }
        if mutable || track_addr {
            return false;
        }
        // Rule 2: shared, address-unobserved borrow of a provably-`Freeze` direct value.
        if self
            .func
            .ty(root_v)
            .is_some_and(|rt| ty_is_provably_freeze(self.table, rt))
            && ty_is_provably_freeze(self.table, walk_ty)
        {
            return true;
        }
        // Rule 3: shared, address-unobserved view whose transitive uses are strictly local reads.
        result.is_some_and(|res| self.view_uses_are_local_readonly(res))
    }

    fn view_uses_are_local_readonly(&self, res: ValueId) -> bool {
        let mut queue = vec![res];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &self.func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {}
                        OpKind::Field { base, .. } | OpKind::Discriminant(base) if *base == cur => {
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == cur
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == cur && path.is_empty() => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    /// True iff every transitive leaf use of `result` in the current function is an `atomic_*`
    /// intrinsic on the pointed-to scalar (so a 1-byte `AtomicU8`/`AtomicI8` field slot
    /// `{ $b: obj, $o: "field" }` works directly via `read_byte`/`write_byte` without `_field_view`).
    fn raw_view_only_atomic_uses(&self, result: ValueId) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(res_ty) = func.ty(result) else {
            return false;
        };
        let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(res_ty)) else {
            return false;
        };
        if table.crosses_transparent_union(seed_pt_raw) {
            return false;
        }
        let seed_pt = table.peeled(seed_pt_raw);
        let mut queue = vec![result];
        let mut seen = BTreeSet::new();
        let mut saw_atomic = false;

        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for block in &func.blocks {
                let mut used_in_term = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        used_in_term = true;
                    }
                });
                if used_in_term {
                    return false;
                }
                for op in block.all_ops() {
                    let mut used = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            used = true;
                        }
                    });
                    if !used {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            let peeled_to = table.peeled(*to);
                            if !matches!(
                                value::kind(table, peeled_to),
                                Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                            ) {
                                return false;
                            }
                            let Some(to_pt) = value::pointee_of(table, peeled_to) else {
                                return false;
                            };
                            if table.crosses_transparent_union(to_pt)
                                || table.peeled(to_pt) != seed_pt
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            ty,
                            variant: 0,
                            active_field: None,
                            fields,
                        } if matches!(
                            table.get(*ty).map(|d| &d.kind),
                            Some(
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                        ) && fields
                            .iter()
                            .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
                            .count()
                            == 1 =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                                queue.push(r);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::RawView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(mut cur_ty) = func
                                .ty(cur)
                                .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                            else {
                                return false;
                            };
                            for step in &path[1..] {
                                let Proj::Field { field, ty } = *step else {
                                    return false;
                                };
                                let Some(desc) = table.field(cur_ty, None, field) else {
                                    return false;
                                };
                                if !matches!(desc.key, FieldKey::Transparent) {
                                    return false;
                                }
                                cur_ty = ty;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur)
                                && !args[1..].contains(&cur)
                                && self
                                    .interns
                                    .str(*name)
                                    .is_some_and(|n| n.starts_with("atomic_")) =>
                        {
                            saw_atomic = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    }
                }
            }
        }
        saw_atomic
    }

    /// The slot naming a place: the place walk, run backwards (`place.rs::slot_of`).
    fn slot_of(&self, place: JsPlace, ty: TypeId) -> Res<Expr> {
        match place {
            JsPlace::Var(Expr::Index(base, key)) if reborrowed(&base, &key).is_some() => {
                Ok(reborrowed(&base, &key)
                    .cloned()
                    .unwrap_or_else(jsast::undefined))
            }
            JsPlace::Var(Expr::Index(base, key)) => Ok(ptr::slot(*base, *key)),
            JsPlace::Var(Expr::Member(base, name)) => Ok(ptr::slot(*base, jsast::string(name))),
            JsPlace::Slot { pointer, .. } | JsPlace::Array { pointer, .. } => Ok(pointer),
            JsPlace::FlatSub {
                buf, off, width, ..
            } => {
                let (pre, buf_tail) = super::ptr::peel_seq(buf);
                Ok(super::ptr::sequenced_vec(
                    pre,
                    ptr::window_slot(buf_tail, off, width),
                ))
            }
            JsPlace::ByteAt { buf, off, .. } => Ok(ptr::slot(buf, off)),
            JsPlace::SoaElem {
                buf, off, sub_path, ..
            } => {
                if sub_path.is_empty() {
                    Ok(ptr::slot(buf, off))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "escaping slot pointer to SoA nested sub-aggregate",
                    ))
                }
            }
            JsPlace::SoaBool { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to SoA bool field",
            )),
            JsPlace::FlatI64Elem { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to FlatI64Array element",
            )),
            JsPlace::SplitI64Field { .. } => Err(decline(
                OpClass::Place,
                "escaping slot pointer to split i64 struct field",
            )),
            JsPlace::Utf16CodeUnit { str_expr, idx_expr } => Ok(ptr::slot(
                jsast::array(vec![jsast::method_call(
                    str_expr,
                    "charCodeAt",
                    vec![idx_expr],
                )]),
                jsast::num(0),
            )),
            // No storage, so no slot either: the pointer is the address the run shares.
            JsPlace::Unit(address) => Ok(address),
            JsPlace::Deref(value) if self.table.is_zst(ty) => Ok(value),
            JsPlace::Deref(value) | JsPlace::Var(value) => {
                if self.table.is_indirect(ty) {
                    Ok(self.ref_to_raw(ty, value))
                } else {
                    Err(decline(
                        OpClass::Place,
                        "the address of a direct value that is not in a cell (the place has no container to be the buf of)",
                    ))
                }
            }
        }
    }

    /// Whether `base_off` for an SoA slice indexing step is provably always `0`, allowing
    /// `0 + index` to fold directly to `index`.
    fn is_zero_slice_off(&self, root: &Root, step: usize, base_off: &Expr) -> bool {
        if super::ast_util::is_zero_num(base_off) {
            return true;
        }
        if step != 1 {
            return false;
        }
        let Root::Value(slice_v) = root else {
            return false;
        };
        if !self.plan.physical_slices.contains(slice_v) {
            return false;
        }
        let Some(def) = self.def_of(*slice_v) else {
            return false;
        };
        let is_vec_as_slice = matches!(
            &def.kind,
            mires_jir_ssa::repr::OpKind::Call {
                semantic: mires_object::jir::semantic::CallSemantic::Standard(
                    mires_object::jir::semantic::StandardOperation::VecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice,
                ),
                ..
            }
        );
        if !is_vec_as_slice {
            return false;
        }
        let Some(slice_name) = self.plan.names.get(slice_v) else {
            return false;
        };
        // Ensure no other SSA value was coalesced onto `slice_name` and no edge copy overwrites it.
        if self
            .plan
            .names
            .iter()
            .any(|(v, n)| v != slice_v && n == slice_name)
        {
            return false;
        }
        for copies in self.plan.copies.values() {
            for copy in copies {
                if let crate::lower::plan::CopyOperand::Value(dst) = copy.dst {
                    if dst == *slice_v || self.plan.names.get(&dst).is_some_and(|n| n == slice_name)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The metadata half of a fat pointer (`place.rs::ptr_metadata`).
    pub fn ptr_metadata(&self, pointer_ty: TypeId, value: Expr) -> Res<Expr> {
        let table = self.table;
        let Some(pointee) = value::pointee_of(table, pointer_ty) else {
            return Err(decline(OpClass::Rvalue, "PtrMetadata of a non-pointer"));
        };
        match value::kind(table, pointee) {
            Some(TypeKind::Slice(_)) => {
                if self.is_utf16_str_slice_ty(pointee) {
                    Ok(jsast::member(value, "length"))
                } else {
                    Ok(self.slice_len(value))
                }
            }
            Some(TypeKind::Dynamic { .. }) => Ok(jsast::member(value, META)),
            Some(TypeKind::Str) => Ok(if self.is_fat_str_ptr(pointer_ty) {
                self.slice_len(value)
            } else {
                self.str_len(value)
            }),
            _ if table.get(pointee).is_some_and(|d| d.layout.is_sized()) => Ok(jsast::undefined()),
            _ if table.unsized_tail(pointee).is_some() => Ok(jsast::member(value, META)),
            _ => Err(decline(
                OpClass::Rvalue,
                "PtrMetadata of a pointee whose metadata has no JavaScript form",
            )),
        }
    }

    /// Wraps `buf` with an expression-level `PodFlat` dynamic shadow witness verifying non-null,
    /// optional exact length `buf.length === expected_len`, and slice/element bounds
    /// `0 <= off` and `off + width <= buf.length`.
    pub(super) fn pod_flat_guard_buf_expr(
        &mut self,
        buf: Expr,
        expected_len: Option<u64>,
        off: Expr,
        width: u64,
        detail: &str,
    ) -> super::ptr::SlotParts {
        let (mut seq, b_id) =
            if matches!(&buf, Expr::Ident(_)) && !super::ast_util::expr_has_side_effect(&off) {
                (Vec::new(), buf)
            } else {
                let tmp = self.alloc_temp();
                (
                    vec![jsast::assign(jsast::AssignTarget::ident(tmp.clone()), buf)],
                    jsast::id(tmp),
                )
            };
        let o_id = if matches!(&off, Expr::Ident(_) | Expr::Num(_)) {
            off
        } else {
            let tmp = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(tmp.clone()), off));
            jsast::id(tmp)
        };
        let mut cond = jsast::binary(BinOp::Ne, b_id.clone(), Expr::Null);
        let b_len = jsast::member(b_id.clone(), "length");
        if let Some(len) = expected_len {
            cond = jsast::binary(
                BinOp::And,
                cond,
                jsast::binary(BinOp::StrictEq, b_len.clone(), jsast::num(len as f64)),
            );
        }
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::binary(BinOp::Ge, o_id.clone(), jsast::num(0.0)),
        );
        let upper_ok = if width <= 1 {
            jsast::binary(BinOp::Lt, o_id.clone(), b_len)
        } else {
            let end = flat_offset_const(o_id.clone(), width);
            jsast::binary(BinOp::Le, end, b_len)
        };
        cond = jsast::binary(BinOp::And, cond, upper_ok);
        seq.push(dynamic_witness::js_shadow_abort_expr(
            WitnessPass::PodFlat,
            detail,
            cond,
        ));
        seq.push(b_id);
        super::ptr::SlotParts::new(jsast::seq(seq), o_id)
    }

    /// Wraps a dynamic index projection into a `FlatSub` with a `PodFlat` dynamic shadow witness
    /// verifying `0 <= idx < width` and `0 <= off + idx < buf.length`.
    fn pod_flat_guard_index_expr(
        &mut self,
        buf: Expr,
        off: Expr,
        index: Expr,
        width: u64,
        detail: &str,
    ) -> super::ptr::SlotParts {
        let mut seq = Vec::with_capacity(5);
        let b_id = if matches!(&buf, Expr::Ident(_))
            && !super::ast_util::expr_has_side_effect(&off)
            && !super::ast_util::expr_has_side_effect(&index)
        {
            buf
        } else {
            let tmp = self.alloc_temp();
            seq.push(jsast::assign(jsast::AssignTarget::ident(tmp.clone()), buf));
            jsast::id(tmp)
        };
        let i_id = if matches!(&index, Expr::Ident(_) | Expr::Num(_)) {
            index
        } else {
            let tmp = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(tmp.clone()),
                index,
            ));
            jsast::id(tmp)
        };
        let total_off = flat_offset_expr(off, i_id.clone());
        let o_id = if matches!(&total_off, Expr::Ident(_) | Expr::Num(_)) {
            total_off
        } else {
            let tmp = self.alloc_temp();
            seq.push(jsast::assign(
                jsast::AssignTarget::ident(tmp.clone()),
                total_off,
            ));
            jsast::id(tmp)
        };
        let b_len = jsast::member(b_id.clone(), "length");
        let cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ne, b_id.clone(), Expr::Null),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::Ge, i_id.clone(), jsast::num(0.0)),
                    jsast::binary(BinOp::Lt, i_id, jsast::num(width as f64)),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, o_id.clone(), jsast::num(0.0)),
                jsast::binary(BinOp::Lt, o_id.clone(), b_len),
            ),
        );
        seq.push(dynamic_witness::js_shadow_abort_expr(
            WitnessPass::PodFlat,
            detail,
            cond,
        ));
        seq.push(b_id);
        super::ptr::SlotParts::new(jsast::seq(seq), o_id)
    }

    pub(super) fn read_flat_sub(&mut self, buf: Expr, off: Expr, width: u64, ty: TypeId) -> Expr {
        let (mut pre, buf_tail) = super::ptr::peel_seq(buf);
        if self.byte_views.raw_byte_derefs() {
            let raw_read = shim_call(
                ShimHelper::ReadArray,
                vec![
                    ptr::window_slot(buf_tail, off, width),
                    jsast::num(width as f64),
                ],
            );
            let read_expr = if let Some(layout) = self.pod_flat_layout(ty) {
                self.coerce_pod_flat_typed_array(raw_read, layout.elem)
            } else {
                raw_read
            };
            return super::ptr::sequenced_vec(pre, read_expr);
        }
        let pod_elem = self.pod_flat_layout(ty).map(|l| l.elem);
        let b = if pod_elem.is_some() {
            let (buf_setup, b) = self.reread(buf_tail, &[]);
            if let Some(s) = buf_setup {
                pre.push(s);
            }
            b
        } else {
            buf_tail
        };
        let o = if matches!(off, Expr::Num(_) | Expr::Ident(_)) {
            off
        } else {
            let (off_setup, o) = self.reread(off, &[]);
            if let Some(s) = off_setup {
                pre.push(s);
            }
            o
        };
        let end = flat_offset_const(o.clone(), width);
        let slice_call = jsast::method_call(b.clone(), "slice", vec![o, end]);
        let expr = if let Some(elem) = pod_elem {
            let is_view = jsast::call(jsast::member(jsast::id("ArrayBuffer"), "isView"), vec![b]);
            let coerced = jsast::new(jsast::id(elem.ta_ctor()), vec![slice_call.clone()]);
            jsast::cond(is_view, slice_call, coerced)
        } else {
            slice_call
        };
        super::ptr::sequenced_vec(pre, expr)
    }

    pub(super) fn write_flat_sub_stmts(
        &mut self,
        buf: Expr,
        off: Expr,
        width: u64,
        value: Expr,
    ) -> Vec<Stmt> {
        let (pre, buf_tail) = super::ptr::peel_seq(buf);
        let mut stmts: Vec<Stmt> = pre.into_iter().map(jsast::expr_stmt).collect();
        if width == 0 {
            if !jsast::is_droppable(&buf_tail) {
                stmts.push(jsast::expr_stmt(buf_tail));
            }
            if !jsast::is_droppable(&off) {
                stmts.push(jsast::expr_stmt(off));
            }
            if !jsast::is_droppable(&value) {
                stmts.push(jsast::expr_stmt(value));
            }
            return stmts;
        }
        if self.byte_views.raw_byte_derefs() {
            stmts.push(jsast::expr_stmt(shim_call(
                ShimHelper::WriteArray,
                vec![ptr::window_slot(buf_tail, off, width), value],
            )));
            return stmts;
        }
        let b = if matches!(buf_tail, Expr::Ident(_))
            && !super::ast_util::expr_has_side_effect(&off)
            && !super::ast_util::expr_has_side_effect(&value)
        {
            buf_tail
        } else {
            let (bind, id) = self.temp(buf_tail);
            stmts.push(bind);
            id
        };
        let o = if matches!(off, Expr::Num(_) | Expr::Ident(_))
            && !super::ast_util::expr_has_side_effect(&value)
        {
            off
        } else {
            let (bind, id) = self.temp(off);
            stmts.push(bind);
            id
        };
        let v = if matches!(value, Expr::Ident(_)) {
            value
        } else {
            let (bind, id) = self.temp(value);
            stmts.push(bind);
            id
        };
        let is_view = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![b.clone()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            b.clone(),
            "set",
            vec![v.clone(), o.clone()],
        ))];
        let slow = vec![jsast::expr_stmt(shim_call(
            ShimHelper::WriteArray,
            vec![ptr::window_slot(b, o, width), v],
        ))];
        stmts.push(jsast::if_else(is_view, fast, slow));
        stmts
    }

    pub(super) fn coerce_pod_flat_typed_array(
        &mut self,
        expr: Expr,
        elem: crate::plan::pod_flat::PodFlatElem,
    ) -> Expr {
        let (setup, r) = self.reread(expr, &[]);
        let is_view = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![r.clone()],
        );
        let coerced = jsast::new(jsast::id(elem.ta_ctor()), vec![r.clone()]);
        super::ptr::sequenced(setup, jsast::cond(is_view, r, coerced))
    }
}

fn value_def_block(func: &Func, def_loc: Option<(u32, u32)>, v: ValueId) -> Option<RBlockId> {
    if let Some((b, _)) = def_loc {
        return Some(RBlockId(b));
    }
    func.blocks
        .iter_enumerated()
        .find(|(_, block)| block.params.contains(&v))
        .map(|(bi, _)| bi)
}

fn value_sole_view_use(func: &Func, root_v: ValueId, view_res: ValueId) -> bool {
    let mut view_uses = 0usize;
    for block in &func.blocks {
        let mut used_in_term = false;
        block.term.for_each_use(|u| {
            if u == root_v {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
        for op in block.all_ops() {
            let mut used = false;
            op.kind.for_each_use(|u| {
                if u == root_v {
                    used = true;
                }
            });
            if !used {
                continue;
            }
            if op.result == Some(view_res) {
                let is_direct_view = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } => {
                        *r == root_v
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == root_v))
                    }
                    _ => false,
                };
                if !is_direct_view {
                    return false;
                }
                view_uses += 1;
            } else if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == root_v && path.is_empty()
            ) {
                continue;
            } else {
                return false;
            }
        }
    }
    view_uses == 1
}

fn ty_is_provably_freeze(table: &TypeTable, ty: TypeId) -> bool {
    let mut stack = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match value::kind(table, cur) {
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::FnDef { .. },
            ) => {}
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
            Some(TypeKind::Array { element, .. }) => stack.push(*element),
            Some(TypeKind::Closure { upvars, .. }) => stack.extend(upvars.iter().copied()),
            Some(TypeKind::Pattern(base)) => stack.push(*base),
            _ => return false,
        }
    }
    true
}

fn field_key_expr(interns: &mires_object::jir::interns::Interns, key: FieldKey) -> Expr {
    match key {
        FieldKey::Name(id) => jsast::string(interns.str(id).unwrap_or("").to_owned()),
        FieldKey::Index(i) => jsast::num(f64::from(i)),
        FieldKey::Transparent => jsast::string(String::new()),
    }
}

fn attach_field_addr_meta(slot: Expr, f: &FieldPlaceMeta) -> Expr {
    match slot {
        Expr::Object(mut entries)
            if entries.iter().any(|(k, _)| k == BUF) && entries.iter().any(|(k, _)| k == OFF) =>
        {
            entries.push((
                ptr::PtrProp::ByteOff.as_str().to_owned(),
                jsast::num(f.field_offset as f64),
            ));
            if f.parent_size > 16 {
                entries.push((
                    ptr::PtrProp::PrefixStride.as_str().to_owned(),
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
    table.is_indirect(ty) && is_slot_pointee(table, ty) && table.unsized_tail(ty).is_none()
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
mod tests {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor,
    };

    use super::*;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::ProgramPlans;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

    const T_U8: TypeId = TypeId(101);
    const T_ARR64: TypeId = TypeId(102);
    const T_PF64: TypeId = TypeId(103);
    const T_RAW_PF64: TypeId = TypeId(104);

    fn pod_flat_window_fixture() -> (Interns, PodFlatPlan, Func) {
        let mut interns = Interns::new();
        let sym_pf = interns.intern_str("Block64");
        let sym_bytes = interns.intern_str("bytes");

        let mk_basic = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            let pointer_form =
                matches!(kind, TypeKind::RawPointer { .. }).then_some(PointerForm::Slot);
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(
                    size,
                    std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap(),
                ),
                js: JsFacts {
                    int,
                    is_indirect,
                    needs_clone: is_indirect,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form,
                    byte_element: matches!(
                        int,
                        Some(IntFacts {
                            width: IntWidth::W8,
                            ..
                        })
                    ),
                    fields: Vec::new(),
                },
            }
        };

        interns.intern_type(mk_basic(
            T_U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.intern_type(mk_basic(
            T_ARR64,
            TypeKind::Array {
                element: T_U8,
                length: 64,
            },
            64,
            true,
        ));
        let pf_fields = vec![FieldDescriptor {
            key: FieldKey::Name(sym_bytes),
            ty: T_ARR64,
            offset: 0,
        }];
        let mut pf_desc = mk_basic(
            T_PF64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 103,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: sym_pf,
                    fields: pf_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            64,
            true,
        );
        pf_desc.js.fields = pf_fields;
        interns.intern_type(pf_desc);
        interns.intern_type(mk_basic(
            T_RAW_PF64,
            TypeKind::RawPointer {
                pointee: T_PF64,
                mutable: true,
            },
            4,
            false,
        ));

        let mut layouts = BTreeMap::new();
        layouts.insert(
            T_PF64,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 64,
                depth: 2,
                fields: vec![PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 64,
                    ty: T_ARR64,
                }],
                nested_pod_flat: Vec::new(),
            },
        );
        let pod_flat = PodFlatPlan::from_layouts(layouts);

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 777,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_RAW_PF64, T_PF64],
                result: T_PF64,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(T_RAW_PF64), vdef(T_PF64), vdef(T_PF64)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(0))),
                    Op::effect(
                        OriginId(0),
                        OpKind::StoreThrough {
                            ptr: ValueId(0),
                            v: ValueId(1),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        (interns, pod_flat, func)
    }

    #[test]
    fn pod_flat_window_deref_and_store_through_inline_guarded_slice_and_set() {
        let (interns, pod_flat, func) = pod_flat_window_fixture();

        let opts_on = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::Opts::default()
        };
        let opts_off = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_place_rw"), None);

        let lower_ops =
            |opts: &crate::opts::Opts, byte_views: ByteViewPlan| -> (String, String, String) {
                let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, opts);
                let mut cx = JsCx::with_plans(
                    &func,
                    &plan,
                    &interns.types,
                    &interns,
                    opts,
                    &summary,
                    ProgramPlans {
                        byte_views,
                        pod_flat: Some(&pod_flat),
                        ..ProgramPlans::default()
                    },
                );
                let deref_js: String = cx
                    .op_stmts(&func.blocks[RBlockId(0)].plain_ops[0])
                    .expect("deref")
                    .iter()
                    .map(jsast::stmt_to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                let store_js: String = cx
                    .op_stmts(&func.blocks[RBlockId(0)].plain_ops[1])
                    .expect("store")
                    .iter()
                    .map(jsast::stmt_to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                let p_name = plan.names[&ValueId(0)].clone();
                (p_name, deref_js, store_js)
            };

        // 1. Optimized + proxy-free: guarded `.slice()` read + `.set()` write fast paths.
        let (p, deref_fast, store_fast) = lower_ops(&opts_on, ByteViewPlan::DirectInline);
        assert!(
            deref_fast.contains(&format!(
                "ArrayBuffer.isView({p}.$b) && {p}.$b.constructor === Uint8Array"
            )) && deref_fast.contains(&format!("{p}.$b.slice({p}.$o, {p}.$o + 64)"))
                && deref_fast.contains(&format!("new Uint8Array(__rt.read_array({p}, 64))")),
            "PodFlat JsPlace::Array Deref must emit guarded TA slice fast path:\n{deref_fast}"
        );
        assert!(
            store_fast.contains(&format!(
                "ArrayBuffer.isView({p}.$b) && {p}.$b.constructor === Uint8Array"
            )) && store_fast.contains(&format!("{p}.$b.set("))
                && store_fast.contains("__rt.write_array("),
            "PodFlat JsPlace::Array StoreThrough must emit guarded TA set fast path:\n{store_fast}"
        );

        // 2. Non-trivial pointer expression is materialized once on `read_place`.
        let plan_on = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts_on);
        let mut cx = JsCx::with_plans(
            &func,
            &plan_on,
            &interns.types,
            &interns,
            &opts_on,
            &summary,
            ProgramPlans {
                byte_views: ByteViewPlan::DirectInline,
                pod_flat: Some(&pod_flat),
                ..ProgramPlans::default()
            },
        );
        let call_ptr = jsast::call(jsast::id("get_ptr"), vec![]);
        let expr = cx.read_place(&JsPlace::Array {
            pointer: call_ptr,
            element: T_U8,
            length: 64,
            pod_flat: Some(PodFlatElem::U8),
        });
        let expr_js = jsast::expr_to_string(&expr);
        assert_eq!(
            expr_js.matches("get_ptr()").count(),
            1,
            "non-trivial pointer must be evaluated exactly once:\n{expr_js}"
        );
        assert!(expr_js.contains(".$b.slice("), "{expr_js}");

        // 3. Fail-closed under `RawByteDerefs` and unoptimized builds.
        for (opts, bv) in [
            (&opts_on, ByteViewPlan::RawByteDerefs),
            (&opts_off, ByteViewPlan::DirectInline),
        ] {
            let (_, deref_slow, store_slow) = lower_ops(opts, bv);
            assert!(
                !deref_slow.contains(".$b.slice(") && deref_slow.contains("__rt.read_array("),
                "must fall back to bare read_array:\n{deref_slow}"
            );
            assert!(
                !store_slow.contains(".$b.set(") && store_slow.contains("__rt.write_array("),
                "must fall back to bare write_array:\n{store_slow}"
            );
        }
    }

    fn addr_observing_test_interns() -> Interns {
        let mut interns = Interns::new();
        let sym_s = interns.intern_str("Big");
        let sym_a = interns.intern_str("a");
        let sym_b = interns.intern_str("b");
        let sym_c = interns.intern_str("c");
        let sym_d = interns.intern_str("d");

        const T_U32: TypeId = TypeId(201);
        const T_U64: TypeId = TypeId(202);
        const T_USIZE: TypeId = TypeId(203);
        const T_BIG: TypeId = TypeId(204);
        const T_REF_BIG: TypeId = TypeId(205);
        const T_REF_U32: TypeId = TypeId(206);
        const T_ARR_BIG: TypeId = TypeId(207);
        const T_REF_ARR: TypeId = TypeId(208);

        let mk =
            |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
                let int = match &kind {
                    TypeKind::Integer { signed, width } => Some(IntFacts {
                        signed: *signed,
                        width: *width,
                    }),
                    _ => None,
                };
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(
                        size,
                        std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                    ),
                    js: JsFacts {
                        int,
                        is_indirect,
                        needs_clone: is_indirect,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: pf,
                        byte_element: false,
                        fields: Vec::new(),
                    },
                }
            };

        interns.intern_type(mk(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk(
            T_U64,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
            None,
        ));
        interns.intern_type(mk(
            T_USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(sym_a),
                ty: T_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(sym_b),
                ty: T_U32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(sym_c),
                ty: T_U64,
                offset: 8,
            },
            FieldDescriptor {
                key: FieldKey::Name(sym_d),
                ty: T_U32,
                offset: 16,
            },
        ];
        let mut big_desc = mk(
            T_BIG,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 204,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: sym_s,
                    fields: fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            24,
            true,
            None,
        );
        big_desc.js.fields = fields;
        interns.intern_type(big_desc);
        interns.intern_type(mk(
            T_REF_BIG,
            TypeKind::Reference {
                pointee: T_BIG,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.intern_type(mk(
            T_REF_U32,
            TypeKind::Reference {
                pointee: T_U32,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_ARR_BIG,
            TypeKind::Array {
                element: T_BIG,
                length: 3,
            },
            72,
            true,
            None,
        ));
        interns.intern_type(mk(
            T_REF_ARR,
            TypeKind::Reference {
                pointee: T_ARR_BIG,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns
    }

    #[test]
    fn addr_observing_field_and_array_views_attach_offsets_and_track_while_local_deref_stays_plain()
    {
        use mires_object::jir::semantic::CastKind;

        const T_U32: TypeId = TypeId(201);
        const T_USIZE: TypeId = TypeId(203);
        const T_REF_BIG: TypeId = TypeId(205);
        const T_REF_U32: TypeId = TypeId(206);
        const T_REF_ARR: TypeId = TypeId(208);

        let interns = addr_observing_test_interns();

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let path_d = vec![
            Proj::Deref,
            Proj::Field {
                field: 3,
                ty: T_U32,
            },
        ];
        let path_b = vec![
            Proj::Deref,
            Proj::Field {
                field: 1,
                ty: T_U32,
            },
        ];
        let path_elem1 = vec![
            Proj::Deref,
            Proj::ConstantIndex {
                offset: 1,
                min_length: 3,
                from_end: false,
            },
        ];

        // v1 = &(*s).d -> PtrToInt (addr observed: must attach `$bo: 16, $ps: 24`)
        // v3 = &(*s).b -> Deref only (local deref: must stay plain without `$bo`)
        // v5 = &(*arr)[1] -> PtrToInt (addr observed: must emit `__rt._track_elem(..., 1, 24)`)
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 778,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_REF_BIG, T_REF_ARR],
                result: T_USIZE,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(T_REF_BIG),
                vdef(T_REF_ARR),
                vdef(T_REF_U32),
                vdef(T_USIZE),
                vdef(T_REF_U32),
                vdef(T_U32),
                vdef(T_REF_BIG),
                vdef(T_USIZE),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_d.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(2),
                            from: T_REF_U32,
                            to: T_USIZE,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_b.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(ValueId(5), OriginId(0), OpKind::Deref(ValueId(4))),
                    Op::value(
                        ValueId(6),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(1)),
                            path: path_elem1.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(7),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(6),
                            from: T_REF_BIG,
                            to: T_USIZE,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };

        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("addr_meta_test"), None);
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans::default(),
        );

        let d_js = jsast::expr_to_string(
            &cx.borrow_view(&Root::Value(ValueId(0)), &path_d, false)
                .expect("borrow d"),
        );
        assert!(
            d_js.contains("$bo: 16") && d_js.contains("$ps: 24"),
            "addr-observing field borrow must carry $bo and $ps: {d_js}"
        );

        let b_js = jsast::expr_to_string(
            &cx.borrow_view(&Root::Value(ValueId(0)), &path_b, false)
                .expect("borrow b"),
        );
        assert!(
            !b_js.contains("$bo") && !b_js.contains("$ps"),
            "local-deref-only field borrow must stay plain: {b_js}"
        );

        let elem_js = jsast::expr_to_string(
            &cx.borrow_view(&Root::Value(ValueId(1)), &path_elem1, false)
                .expect("borrow elem 1"),
        );
        assert!(
            elem_js.contains("__rt._track_elem(") && elem_js.contains(", 1, 24)"),
            "addr-observing indirect array borrow must emit _track_elem: {elem_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds JIR struct/borrow fixture for AddrFreeRefParams lowering"
    )]
    fn borrow_view_for_respects_addr_free_ref_params_and_tracks_may_ret_ptr_to_int() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{RBlock, RCallee, RTerm, ValueDef};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, CastKind, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::default();
        let s_inner = interns.intern_str("Inner");
        let s_outer = interns.intern_str("Outer");
        let s_a = interns.intern_str("a");
        let s_pad = interns.intern_str("pad");
        let s_inner_f = interns.intern_str("inner");
        let s_no_ret = interns.intern_str("safe_no_ret");
        let s_may_ret = interns.intern_str("safe_may_ret");
        let s_unknown = interns.intern_str("unknown_callee");

        const T_UNIT: TypeId = TypeId(1);
        const T_U32: TypeId = TypeId(2);
        const T_USIZE: TypeId = TypeId(3);
        const T_INNER: TypeId = TypeId(4);
        const T_OUTER: TypeId = TypeId(5);
        const T_REF_INNER: TypeId = TypeId(6);
        const T_REF_OUTER: TypeId = TypeId(7);

        let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, ptr_form| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect: indirect,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: ptr_form,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        interns
            .types
            .insert(desc(T_UNIT, TypeKind::Tuple(Vec::new()), 0, 1, false, None));
        interns.types.insert(desc(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            false,
            None,
        ));
        interns.types.insert(desc(
            T_USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            false,
            None,
        ));
        let inner_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_a),
            ty: T_U32,
            offset: 0,
        }];
        let mut inner_desc = desc(
            T_INNER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 801,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: inner_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            8,
            4,
            true,
            None,
        );
        inner_desc.js.fields = inner_fields;
        interns.types.insert(inner_desc);
        let outer_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_pad),
                ty: T_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_inner_f),
                ty: T_INNER,
                offset: 8,
            },
        ];
        let mut outer_desc = desc(
            T_OUTER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 802,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: outer_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            16,
            4,
            true,
            None,
        );
        outer_desc.js.fields = outer_fields;
        interns.types.insert(outer_desc);
        interns.types.insert(desc(
            T_REF_INNER,
            TypeKind::Reference {
                pointee: T_INNER,
                mutable: false,
            },
            4,
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            T_REF_OUTER,
            TypeKind::Reference {
                pointee: T_OUTER,
                mutable: false,
            },
            4,
            4,
            false,
            Some(PointerForm::Slot),
        ));

        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: mires_jir_ssa::repr::Carrier::Baseline,
        };
        let path_inner = vec![
            Proj::Deref,
            Proj::Field {
                field: 1,
                ty: T_INNER,
            },
        ];
        let direct = |h, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: h,
                },
                instantiation: 0,
            },
            link_name,
        };

        // v1 = &(*outer).inner -> safe_no_ret(v1)                       => elide _track_field
        // v2 = &(*outer).inner -> safe_may_ret(v2) -> v3 -> Deref(v3)   => elide _track_field
        // v5 = &(*outer).inner -> safe_may_ret(v5) -> v6 -> PtrToInt    => MUST emit _track_field
        // v8 = &(*outer).inner -> unknown_callee(v8)                    => MUST emit _track_field
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 800,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_REF_OUTER],
                result: T_USIZE,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(T_REF_OUTER), // v0
                vdef(T_REF_INNER), // v1
                vdef(T_REF_INNER), // v2
                vdef(T_REF_INNER), // v3
                vdef(T_INNER),     // v4
                vdef(T_REF_INNER), // v5
                vdef(T_REF_INNER), // v6
                vdef(T_USIZE),     // v7
                vdef(T_REF_INNER), // v8
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_inner.clone(),
                            mutable: false,
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(810, s_no_ret),
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_inner.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(811, s_may_ret),
                            args: vec![ValueId(2)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_inner.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(6),
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(811, s_may_ret),
                            args: vec![ValueId(5)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(
                        ValueId(7),
                        OriginId(0),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(6),
                            from: T_REF_INNER,
                            to: T_USIZE,
                        },
                    ),
                    Op::value(
                        ValueId(8),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: path_inner.clone(),
                            mutable: false,
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(812, s_unknown),
                            args: vec![ValueId(8)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        };

        let mut heap = crate::analysis::heap::HeapPlan::default();
        heap.addr_free_ref_params
            .no_addr_no_ret
            .insert(JsName::from("safe_no_ret"), 1);
        heap.addr_free_ref_params
            .no_addr_may_ret
            .insert(JsName::from("safe_may_ret"), 1);

        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("addr_free_borrow_test"), None);
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                heap: Some(&heap),
                ..ProgramPlans::default()
            },
        );

        let render = |cx: &mut super::super::JsCx<'_>, v| {
            jsast::expr_to_string(
                &cx.borrow_view_for(Some(v), &Root::Value(ValueId(0)), &path_inner, false)
                    .expect("borrow_view_for"),
            )
        };

        let js_no_ret = render(&mut cx, ValueId(1));
        assert!(
            !js_no_ret.contains("__rt._track_field("),
            "NoAddrNoRet callee must elide _track_field: {js_no_ret}"
        );
        let js_may_ret_ok = render(&mut cx, ValueId(2));
        assert!(
            !js_may_ret_ok.contains("__rt._track_field("),
            "NoAddrMayRet callee with local-deref-only return must elide _track_field: {js_may_ret_ok}"
        );
        let js_may_ret_obs = render(&mut cx, ValueId(5));
        assert!(
            js_may_ret_obs.contains("__rt._track_field("),
            "NoAddrMayRet callee whose return feeds PtrToInt must keep _track_field: {js_may_ret_obs}"
        );
        let js_unknown = render(&mut cx, ValueId(8));
        assert!(
            js_unknown.contains("__rt._track_field("),
            "unverified callee must fail closed and emit _track_field: {js_unknown}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture exercises sole-use, shared Freeze, and aliased mutable direct-value views"
    )]
    fn direct_root_value_view_boxes_sole_use_and_freeze_and_fails_closed_on_aliased_mut() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::CallSemantic;
        use mires_object::jir::types::TransparentField;

        const T_U32: TypeId = TypeId(0);
        const T_REF_U32: TypeId = TypeId(1);
        const T_CLOSURE: TypeId = TypeId(2);
        const T_REF_CLOSURE: TypeId = TypeId(3);
        const T_MUT_CLOSURE: TypeId = TypeId(4);
        const T_UNIT: TypeId = TypeId(5);
        const T_CELL_WRAPPER: TypeId = TypeId(6);
        const T_MUT_CELL_WRAPPER: TypeId = TypeId(7);

        let mut interns = Interns::default();
        let s_cell = interns.intern_str("OpaqueCellWrapper");
        let s_callee = interns.intern_str("consume_ref");
        let direct = |h, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: h,
                },
                instantiation: 0,
            },
            link_name,
        };
        let mk =
            |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
                let int = match &kind {
                    TypeKind::Integer { signed, width } => Some(IntFacts {
                        signed: *signed,
                        width: *width,
                    }),
                    _ => None,
                };
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(
                        size,
                        std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                    ),
                    js: JsFacts {
                        int,
                        is_indirect,
                        needs_clone: is_indirect,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: pf,
                        byte_element: false,
                        fields: Vec::new(),
                    },
                }
            };

        interns.intern_type(mk(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk(
            T_REF_U32,
            TypeKind::Reference {
                mutable: false,
                pointee: T_U32,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        let mut closure_d = mk(
            T_CLOSURE,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                upvars: vec![T_REF_U32],
                fn_pointer_shim: None,
            },
            4,
            false,
            None,
        );
        closure_d.js.transparent = Some(TransparentField {
            field: 0,
            ty: T_REF_U32,
        });
        closure_d.js.peeled = T_REF_U32;
        closure_d.js.fields = vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: T_REF_U32,
            offset: 0,
        }];
        interns.intern_type(closure_d);
        interns.intern_type(mk(
            T_REF_CLOSURE,
            TypeKind::Reference {
                mutable: false,
                pointee: T_CLOSURE,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_MUT_CLOSURE,
            TypeKind::Reference {
                mutable: true,
                pointee: T_CLOSURE,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(T_UNIT, TypeKind::Tuple(vec![]), 0, false, None));
        let mut cell_d = mk(
            T_CELL_WRAPPER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 6,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: T_U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            false,
            None,
        );
        cell_d.js.transparent = Some(TransparentField {
            field: 0,
            ty: T_U32,
        });
        cell_d.js.peeled = T_U32;
        cell_d.js.fields = vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: T_U32,
            offset: 0,
        }];
        interns.intern_type(cell_d);
        interns.intern_type(mk(
            T_MUT_CELL_WRAPPER,
            TypeKind::Reference {
                mutable: true,
                pointee: T_CELL_WRAPPER,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));

        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_REF_U32, T_U32],
                result: T_UNIT,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(T_REF_U32),          // v0: param &u32
                vdef(T_CLOSURE),          // v1: sole-use 1-upvar closure aggregate
                vdef(T_MUT_CLOSURE),      // v2: &mut v1 (sole-use -> boxes cleanly!)
                vdef(T_CLOSURE),          // v3: multi-use Freeze closure aggregate
                vdef(T_REF_CLOSURE),      // v4: &v3 (Freeze shared -> boxes cleanly!)
                vdef(T_REF_CLOSURE),      // v5: second &v3
                vdef(T_U32),              // v6: param u32
                vdef(T_CELL_WRAPPER),     // v7: multi-use ADT wrapper
                vdef(T_MUT_CELL_WRAPPER), // v8: &mut v7 (aliased mut -> MUST decline!)
                vdef(T_U32),              // v9: later read of v7.inner (aliased!)
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(6)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: T_CLOSURE,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(1)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(902, s_callee),
                            args: vec![ValueId(2)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: T_CLOSURE,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(0)],
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(902, s_callee),
                            args: vec![ValueId(4), ValueId(5)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(
                        ValueId(7),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: T_CELL_WRAPPER,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(6)],
                        },
                    ),
                    Op::value(
                        ValueId(8),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(7)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Call {
                            callee: direct(902, s_callee),
                            args: vec![ValueId(8)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    Op::value(
                        ValueId(9),
                        OriginId(0),
                        OpKind::Field {
                            base: ValueId(7),
                            variant: None,
                            field: 0,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        let opts = crate::opts::Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("direct_view_test"), None);
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans::default(),
        );

        let sole_mut = jsast::expr_to_string(
            &cx.borrow_view_for(Some(ValueId(2)), &Root::Value(ValueId(1)), &[], true)
                .expect("sole-use &mut closure aggregate must box cleanly"),
        );
        assert!(
            sole_mut.contains("$b: [") && sole_mut.contains("$o: 0"),
            "expected boxed 1-element slot for sole-use closure: {sole_mut}"
        );

        let freeze_ref = jsast::expr_to_string(
            &cx.borrow_view_for(Some(ValueId(4)), &Root::Value(ValueId(3)), &[], false)
                .expect("multi-use shared Freeze closure must box cleanly"),
        );
        assert!(
            freeze_ref.contains("$b: [") && freeze_ref.contains("$o: 0"),
            "expected boxed 1-element slot for shared Freeze closure: {freeze_ref}"
        );

        let aliased_mut = cx.borrow_view_for(Some(ValueId(8)), &Root::Value(ValueId(7)), &[], true);
        assert!(
            aliased_mut.is_err(),
            "aliased &mut on direct value with downstream read must fail closed, got: {:?}",
            aliased_mut.map(|e| jsast::expr_to_string(&e))
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixture sets up MutexLike struct, atomic_cxchgweak, and atomic_load under RawByteDerefs"
    )]
    fn atomic_u8_field_raw_view_elides_field_ptr_under_raw_byte_derefs() {
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::ConstTree;

        const T_U32: TypeId = TypeId(0);
        const T_U8: TypeId = TypeId(1);
        const T_MUTEX: TypeId = TypeId(2);
        const T_RAW_MUTEX: TypeId = TypeId(3);
        const T_RAW_U8: TypeId = TypeId(4);
        const T_BOOL: TypeId = TypeId(5);
        const T_PAIR: TypeId = TypeId(6);

        let mut interns = Interns::default();
        let s_mutex = interns.intern_str("MutexLike");
        let s_data = interns.intern_str("data");
        let s_state = interns.intern_str("state");
        let s_cxchg = interns.intern_str("atomic_cxchgweak_acquire_relaxed");
        let s_load = interns.intern_str("atomic_load_relaxed");

        let mk =
            |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
                let int = match &kind {
                    TypeKind::Integer { signed, width } => Some(IntFacts {
                        signed: *signed,
                        width: *width,
                    }),
                    _ => None,
                };
                let byte_element = size == 1
                    && matches!(
                        kind,
                        TypeKind::Integer {
                            width: IntWidth::W8,
                            ..
                        }
                    );
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(
                        size,
                        std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                    ),
                    js: JsFacts {
                        int,
                        is_indirect,
                        needs_clone: is_indirect,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: pf,
                        byte_element,
                        fields: Vec::new(),
                    },
                }
            };

        interns.intern_type(mk(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.intern_type(mk(
            T_U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
            None,
        ));
        let mutex_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_data),
                ty: T_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_state),
                ty: T_U8,
                offset: 4,
            },
        ];
        let mut mutex_d = mk(
            T_MUTEX,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_mutex,
                    fields: mutex_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            None,
        );
        mutex_d.js.fields = mutex_fields;
        interns.intern_type(mutex_d);
        interns.intern_type(mk(
            T_RAW_MUTEX,
            TypeKind::RawPointer {
                mutable: true,
                pointee: T_MUTEX,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_RAW_U8,
            TypeKind::RawPointer {
                mutable: true,
                pointee: T_U8,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(T_BOOL, TypeKind::Bool, 1, false, None));
        interns.intern_type(mk(
            T_PAIR,
            TypeKind::Tuple(vec![T_U8, T_BOOL]),
            2,
            true,
            None,
        ));

        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let path_state = vec![Proj::Deref, Proj::Field { field: 1, ty: T_U8 }];
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 910,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_RAW_MUTEX],
                result: T_U8,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                vdef(T_RAW_MUTEX), // v0: *mut MutexLike
                vdef(T_RAW_U8),    // v1: &raw mut (*v0).state (atomic only!)
                vdef(T_U8),        // v2: 0u8
                vdef(T_U8),        // v3: 1u8
                vdef(T_PAIR),      // v4: atomic_cxchgweak(v1, 0, 1)
                vdef(T_RAW_U8),    // v5: &raw mut (*v0).state (atomic load only!)
                vdef(T_U8),        // v6: atomic_load(v5)
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: path_state.clone(),
                            mutable: true,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    Op::value(
                        ValueId(3),
                        OriginId(0),
                        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                    ),
                    Op::value(
                        ValueId(4),
                        OriginId(0),
                        OpKind::Intrinsic {
                            name: s_cxchg,
                            types: vec![T_U8],
                            args: vec![ValueId(1), ValueId(2), ValueId(3)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        OriginId(0),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: path_state.clone(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(6),
                        OriginId(0),
                        OpKind::Intrinsic {
                            name: s_load,
                            types: vec![T_U8],
                            args: vec![ValueId(5)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            }]),
        };

        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = ItemSummary::synthetic_available(JsName::from("atomic_u8_field_test"), None);
        let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
        let mut cx = super::super::JsCx::with_plans(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                byte_views: ByteViewPlan::RawByteDerefs,
                ..ProgramPlans::default()
            },
        );

        let js_cxchg = jsast::expr_to_string(
            &cx.raw_view_for(
                Some(ValueId(1)),
                &Root::Value(ValueId(0)),
                &path_state,
                true,
            )
            .expect("raw_view_for atomic cxchg"),
        );
        assert!(
            !js_cxchg.contains("__rt.field_ptr(") && js_cxchg.contains("$o: \"state\""),
            "atomic-only u8 field raw view must elide field_ptr under RawByteDerefs: {js_cxchg}"
        );

        let js_load = jsast::expr_to_string(
            &cx.raw_view_for(
                Some(ValueId(5)),
                &Root::Value(ValueId(0)),
                &path_state,
                false,
            )
            .expect("raw_view_for atomic load"),
        );
        assert!(
            !js_load.contains("__rt.field_ptr(") && js_load.contains("$o: \"state\""),
            "atomic-only u8 field load raw view must elide field_ptr: {js_load}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds JIR fixtures covering WrappedInAgg drop, parent_slot elision, and tail_place_dynamic"
    )]
    fn wrapped_in_agg_drop_parent_slot_track_field_and_tail_place_dynamic() {
        use std::collections::{BTreeMap, BTreeSet};

        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::addr_free::{
            AddrFreeRefParams as RawAddrFreeRefParams, DEEP_PARAM0_SLOT,
        };
        use crate::analysis::heap::{AddrFreeRefParams, HeapPlan};
        use crate::item::JsName;
        use crate::jir::summary::ItemSummary;
        use crate::lower::js::ProgramPlans;
        use mires_jir_ssa::repr::{
            Carrier, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, DefinitionId, DirectItemRef, DropGlue, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::jir::Interns;

        const T_U32: TypeId = TypeId(0);
        const T_INNER: TypeId = TypeId(1);
        const T_OUTER: TypeId = TypeId(2);
        const T_RAW_OUTER: TypeId = TypeId(3);
        const T_REF_INNER: TypeId = TypeId(4);
        const T_GUARD: TypeId = TypeId(5);
        const T_UNIT: TypeId = TypeId(6);

        let inner_def = DefinitionId {
            crate_id: 7,
            local_hash: 101,
        };
        let outer_def = DefinitionId {
            crate_id: 7,
            local_hash: 102,
        };
        let guard_def = DefinitionId {
            crate_id: 7,
            local_hash: 103,
        };

        let mut interns = Interns::default();
        let s_inner = interns.intern_str("Inner");
        let s_outer = interns.intern_str("Outer");
        let s_guard = interns.intern_str("Guard");
        let s_x = interns.intern_str("x");
        let s_head = interns.intern_str("head");
        let s_field_inner = interns.intern_str("inner");
        let s_ref = interns.intern_str("r");
        let s_data = interns.intern_str("data");
        let s_safe_drop = interns.intern_str("guard$safe_drop");
        let s_evil_drop = interns.intern_str("guard$evil_drop");

        let mk =
            |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
                let int = match &kind {
                    TypeKind::Integer { signed, width } => Some(IntFacts {
                        signed: *signed,
                        width: *width,
                    }),
                    _ => None,
                };
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(
                        size,
                        std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                    ),
                    js: JsFacts {
                        int,
                        is_indirect,
                        needs_clone: is_indirect,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: pf,
                        byte_element: false,
                        fields: Vec::new(),
                    },
                }
            };

        interns.intern_type(mk(
            T_U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        let inner_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_x),
            ty: T_U32,
            offset: 0,
        }];
        let mut inner_d = mk(
            T_INNER,
            TypeKind::Adt {
                def: inner_def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: inner_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            None,
        );
        inner_d.js.fields = inner_fields;
        interns.intern_type(inner_d);

        let outer_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_head),
                ty: T_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_field_inner),
                ty: T_INNER,
                offset: 4,
            },
        ];
        let mut outer_d = mk(
            T_OUTER,
            TypeKind::Adt {
                def: outer_def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: outer_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            8,
            true,
            None,
        );
        outer_d.js.fields = outer_fields;
        interns.intern_type(outer_d);

        interns.intern_type(mk(
            T_RAW_OUTER,
            TypeKind::RawPointer {
                pointee: T_OUTER,
                mutable: true,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.intern_type(mk(
            T_REF_INNER,
            TypeKind::Reference {
                pointee: T_INNER,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        let guard_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_ref),
            ty: T_REF_INNER,
            offset: 0,
        }];
        let mut guard_d = mk(
            T_GUARD,
            TypeKind::Adt {
                def: guard_def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_guard,
                    fields: guard_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            4,
            true,
            None,
        );
        guard_d.js.fields = guard_fields;
        interns.intern_type(guard_d);
        interns.intern_type(mk(T_UNIT, TypeKind::Tuple(Vec::new()), 0, false, None));

        // 1. WrappedInAgg Drop(Direct): `let r = &(*p).inner; let g = Guard { r }; drop(g);`
        let build_guard_drop_fn = |drop_sym| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 200,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![T_RAW_OUTER],
                result: T_UNIT,
                abi: AbiSignature::default(),
            },
            values: IndexVec::from(vec![
                ValueDef {
                    ty: T_RAW_OUTER,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_REF_INNER,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: T_GUARD,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        OriginId(0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: T_INNER,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        OriginId(0),
                        OpKind::Aggregate {
                            ty: T_GUARD,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                    Op::effect(
                        OriginId(0),
                        OpKind::Drop {
                            root: Root::Value(ValueId(2)),
                            path: Vec::new(),
                            glue: DropGlue::Direct(DirectItemRef {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 7,
                                        local_hash: 201,
                                    },
                                    instantiation: 0,
                                },
                                link_name: drop_sym,
                            }),
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        let mut no_addr_no_ret = BTreeMap::new();
        // `safe_drop` is proven address-free for BOTH param 0 and deep param 0 (slot 63).
        no_addr_no_ret.insert(
            JsName::from("guard$safe_drop"),
            (1u64 << 0) | (1u64 << DEEP_PARAM0_SLOT),
        );
        // `evil_drop` is ONLY address-free for direct param 0, NOT deep param 0!
        no_addr_no_ret.insert(JsName::from("guard$evil_drop"), 1u64 << 0);
        let addr_free = AddrFreeRefParams::from(RawAddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret: BTreeMap::new(),
        });

        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let summary = ItemSummary::synthetic_available(JsName::from("place_track_test"), None);
        let path_inner = vec![
            Proj::Deref,
            Proj::Field {
                field: 1,
                ty: T_INNER,
            },
        ];

        // Case 1a: `Inner` IS boxed, `safe_drop` is in `DEEP_PARAM0_SLOT` ->
        // `view_may_observe_addr == false` -> elides `_track_field`.
        let heap_inner_boxed = HeapPlan {
            any_boxed: true,
            all_adts_boxed: false,
            all_non_adt_boxed: false,
            boxed_defs: BTreeSet::from([inner_def]),
            addr_free_ref_params: addr_free.clone(),
            ..HeapPlan::default()
        };
        let func_safe = build_guard_drop_fn(s_safe_drop);
        let plan_safe = crate::lower::fuse::plan(&func_safe, None, &interns.types, &interns, &opts);
        let mut cx_safe = super::super::JsCx::with_plans(
            &func_safe,
            &plan_safe,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                heap: Some(&heap_inner_boxed),
                byte_views: ByteViewPlan::RawByteDerefs,
                ..ProgramPlans::default()
            },
        );
        let js_safe = jsast::expr_to_string(
            &cx_safe
                .borrow_view_for(
                    Some(ValueId(1)),
                    &Root::Value(ValueId(0)),
                    &path_inner,
                    false,
                )
                .expect("safe guard borrow"),
        );
        assert!(
            !js_safe.contains("__rt._track_field("),
            "WrappedInAgg Drop(Direct) with DEEP_PARAM0_SLOT must elide _track_field: {js_safe}"
        );

        // Case 1b: `Inner` IS boxed, `evil_drop` lacks `DEEP_PARAM0_SLOT` ->
        // MUST fail closed and keep `_track_field(..., parent_slot)`!
        let func_evil = build_guard_drop_fn(s_evil_drop);
        let plan_evil = crate::lower::fuse::plan(&func_evil, None, &interns.types, &interns, &opts);
        let mut cx_evil = super::super::JsCx::with_plans(
            &func_evil,
            &plan_evil,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                heap: Some(&heap_inner_boxed),
                byte_views: ByteViewPlan::RawByteDerefs,
                ..ProgramPlans::default()
            },
        );
        let js_evil = jsast::expr_to_string(
            &cx_evil
                .borrow_view_for(
                    Some(ValueId(1)),
                    &Root::Value(ValueId(0)),
                    &path_inner,
                    false,
                )
                .expect("evil guard borrow"),
        );
        assert!(
            js_evil.contains("__rt._track_field("),
            "WrappedInAgg Drop(Direct) without DEEP_PARAM0_SLOT must fail closed and keep _track_field: {js_evil}"
        );

        // Case 2: `parent_slot.is_some()` (`&(*p).inner`) with `!ty_needs_field_box_tracking(Inner)`
        // (even when `Outer` IS boxed and `evil_drop` makes `track_addr = true`!) ->
        // must NOT emit `_track_field`.
        let heap_only_outer_boxed = HeapPlan {
            any_boxed: true,
            all_adts_boxed: false,
            all_non_adt_boxed: false,
            boxed_defs: BTreeSet::from([outer_def]),
            addr_free_ref_params: addr_free,
            ..HeapPlan::default()
        };
        let mut cx_untracked_inner = super::super::JsCx::with_plans(
            &func_evil,
            &plan_evil,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                heap: Some(&heap_only_outer_boxed),
                byte_views: ByteViewPlan::RawByteDerefs,
                ..ProgramPlans::default()
            },
        );
        let js_untracked = jsast::expr_to_string(
            &cx_untracked_inner
                .borrow_view_for(
                    Some(ValueId(1)),
                    &Root::Value(ValueId(0)),
                    &path_inner,
                    false,
                )
                .expect("untracked inner borrow"),
        );
        assert!(
            !js_untracked.contains("__rt._track_field("),
            "parent_slot.is_some() with !ty_needs_field_box_tracking(Inner) must elide _track_field: {js_untracked}"
        );

        // Case 3: `tail_place_dynamic` gating (`!track_addr`, `!any_boxed`, and `any_boxed`).
        let (p_no_track, _, _) = cx_evil.tail_place_dynamic(
            jsast::id("rec"),
            FieldKey::Name(s_data),
            16,
            jsast::id("meta"),
            Some(jsast::id("rp")),
            false,
        );
        let js_no_track = jsast::expr_to_string(&cx_evil.read_place(&p_no_track));
        assert!(
            !js_no_track.contains("_boxes") && !js_no_track.contains("_track_field") && !js_no_track.contains("$bo"),
            "tail_place_dynamic with track_addr=false must elide _boxes, _track_field, and $bo: {js_no_track}"
        );

        let heap_no_boxes = HeapPlan {
            any_boxed: false,
            all_adts_boxed: false,
            all_non_adt_boxed: false,
            ..HeapPlan::default()
        };
        let mut cx_no_boxes = super::super::JsCx::with_plans(
            &func_evil,
            &plan_evil,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                heap: Some(&heap_no_boxes),
                ..ProgramPlans::default()
            },
        );
        let (p_no_boxes, _, _) = cx_no_boxes.tail_place_dynamic(
            jsast::id("rec"),
            FieldKey::Name(s_data),
            16,
            jsast::id("meta"),
            Some(jsast::id("rp")),
            true,
        );
        let js_no_boxes = jsast::expr_to_string(&cx_no_boxes.read_place(&p_no_boxes));
        assert!(
            !js_no_boxes.contains("_boxes") && !js_no_boxes.contains("_track_field"),
            "tail_place_dynamic with any_boxed=false must elide _boxes and _track_field: {js_no_boxes}"
        );

        let (p_tracked, _, _) = cx_evil.tail_place_dynamic(
            jsast::id("rec"),
            FieldKey::Name(s_data),
            16,
            jsast::id("meta"),
            Some(jsast::id("rp")),
            true,
        );
        let js_tracked = jsast::expr_to_string(&cx_evil.read_place(&p_tracked));
        assert!(
            js_tracked.contains("__rt._track_field(")
                && js_tracked.contains("_boxes.has(")
                && !js_tracked.contains("$f: 1"),
            "tail_place_dynamic with track_addr && any_boxed must route !$d through _track_field without fresh fslot allocs: {js_tracked}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test constructs JIR fixtures for positive and fail-closed atomic single-field unboxing"
    )]
    fn raw_view_atomic_single_field_unboxing_positive_and_fail_closed() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, NestedClone};
        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CastKind, DefinitionId, FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::jir::OriginId;
        use mires_object::opts::{Opts, Profile};
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_align = interns.intern_str("Align4");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_atomic = interns.intern_str("AtomicUsize");
        let s_arc = interns.intern_str("ArcInner");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_v = interns.intern_str("v");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_xsub = interns.intern_str("atomic_xsub_release");
        let s_store = interns.intern_str("atomic_store_release");

        let t_usize = TypeId(1);
        let t_unit = TypeId(2);
        let t_align4 = TypeId(3);
        let t_uc_align4 = TypeId(4);
        let t_atomic = TypeId(5);
        let t_arc = TypeId(6);
        let t_ref_atomic = TypeId(7);
        let t_ptr_arc = TypeId(8);
        let t_ptr_uc = TypeId(9);
        let t_ptr_align4 = TypeId(10);
        let t_ptr_usize = TypeId(11);
        let t_mu_atomic = TypeId(12);
        let t_ptr_mu_atomic = TypeId(13);

        let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
        let plain_js = |peeled: TypeId, is_indirect: bool| JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..plain_js(t_usize, false)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(t_unit, false),
        });

        let align_fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_usize,
            offset: 0,
        }];
        interns.intern_type(TypeDescriptor {
            id: t_align4,
            name: Some(s_align),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![t_usize],
                kind: AdtKind::Struct {
                    name: s_align,
                    fields: align_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                fields: align_fields,
                ..plain_js(t_align4, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_uc_align4,
            name: Some(s_uc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![t_align4],
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_align4,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_align4,
                }),
                ..plain_js(t_align4, true)
            },
        });

        let atomic_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_v),
            ty: t_uc_align4,
            offset: 0,
        }];
        interns.intern_type(TypeDescriptor {
            id: t_atomic,
            name: Some(s_atomic),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_atomic,
                    fields: atomic_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                fields: atomic_fields,
                ..plain_js(t_atomic, true)
            },
        });

        let arc_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: t_atomic,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: t_atomic,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_arc,
            name: Some(s_arc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_arc,
                    fields: arc_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(8, 4),
            js: JsFacts {
                fields: arc_fields,
                ..plain_js(t_arc, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_mu_atomic,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: vec![t_atomic],
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_atomic,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                crosses_transparent_union: true,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_atomic,
                }),
                ..plain_js(t_atomic, true)
            },
        });

        for (id, kind, pf) in [
            (
                t_ref_atomic,
                TypeKind::Reference {
                    pointee: t_atomic,
                    mutable: false,
                },
                PointerForm::Thin,
            ),
            (
                t_ptr_arc,
                TypeKind::RawPointer {
                    pointee: t_arc,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                t_ptr_uc,
                TypeKind::RawPointer {
                    pointee: t_uc_align4,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                t_ptr_align4,
                TypeKind::RawPointer {
                    pointee: t_align4,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                t_ptr_usize,
                TypeKind::RawPointer {
                    pointee: t_usize,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                t_ptr_mu_atomic,
                TypeKind::RawPointer {
                    pointee: t_mu_atomic,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: sized(4, 4),
                js: JsFacts {
                    pointer_form: Some(pf),
                    ..plain_js(id, false)
                },
            });
        }

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let heap = HeapPlan {
            any_boxed: true,
            all_adts_boxed: true,
            ..HeapPlan::default()
        };

        let lower_atomic = |name: &str,
                            arg_ty: TypeId,
                            path: Vec<Proj>,
                            intr_name: mires_object::jir::interns::StrId,
                            is_store: bool,
                            extra_use: bool| {
            let mut values = vec![
                vdef(arg_ty),       // 0: ptr/ref
                vdef(t_usize),      // 1: val
                vdef(t_ptr_uc),     // 2: RawView
                vdef(t_ptr_align4), // 3: Cast(UnsafeCell -> Align4)
                vdef(t_ptr_usize),  // 4: Cast(Align4 -> usize)
            ];
            let mut ops = vec![
                mk_op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path,
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_ptr_uc,
                        to: t_ptr_align4,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: t_ptr_align4,
                        to: t_ptr_usize,
                    },
                ),
            ];
            if extra_use {
                values.push(vdef(t_ptr_align4)); // 5: duplicate cast making RawView multi-use
                ops.push(mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_ptr_uc,
                        to: t_ptr_align4,
                    },
                ));
            }
            let ret_val = if is_store {
                ops.push(mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: intr_name,
                        types: vec![t_usize],
                        fallback: None,
                        args: vec![ValueId(4), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                ));
                None
            } else {
                let r_idx = values.len() as u32;
                values.push(vdef(t_usize));
                ops.push(mk_op(
                    Some(r_idx),
                    OpKind::Intrinsic {
                        name: intr_name,
                        types: vec![t_usize],
                        fallback: None,
                        args: vec![ValueId(4), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                ));
                Some(ValueId(r_idx))
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![arg_ty, t_usize],
                    result: if is_store { t_unit } else { t_usize },
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(values),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: ops,
                    term: RTerm::Return(ret_val),
                }]),
            };
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: Some(&heap),
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(&func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // Positive 1: `&AtomicUsize` -> `(*self).v` -> `atomic_store_release` (safe Reference root!)
        let js_ref_store = lower_atomic(
            "atomic_ref_store",
            t_ref_atomic,
            vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t_uc_align4,
                },
            ],
            s_store,
            true,
            false,
        );
        assert!(
            !js_ref_store.contains("_track_field")
                && !js_ref_store.contains("pod_elem_view")
                && !js_ref_store.contains("$bo")
                && !js_ref_store.contains("$pr")
                && !js_ref_store.contains("typeof")
                && !js_ref_store.contains("__rt.box(")
                && js_ref_store.contains("[0]"),
            "&AtomicUsize store must lower directly to .v[0] without tracking, checks, or proxies:\n{js_ref_store}"
        );

        // Positive 2: `*mut ArcInner` -> `(*ptr).weak.v` -> `atomic_xsub_release` (RMW on raw ptr!)
        let js_arc_sub = lower_atomic(
            "weak_drop_sub",
            t_ptr_arc,
            vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: t_atomic,
                },
                Proj::Field {
                    field: 0,
                    ty: t_uc_align4,
                },
            ],
            s_xsub,
            false,
            false,
        );
        assert!(
            !js_arc_sub.contains("_track_field")
                && !js_arc_sub.contains("pod_elem_view")
                && !js_arc_sub.contains("$bo")
                && !js_arc_sub.contains("$pr")
                && !js_arc_sub.contains("typeof")
                && !js_arc_sub.contains("__rt.box(")
                && js_arc_sub.contains("[0]"),
            "(*arc_inner).weak.v RMW atomic_xsub must lower directly to .weak.v[0]:\n{js_arc_sub}"
        );

        // Negative 1: `*mut ArcInner` -> `(*ptr).weak.v` -> pure `atomic_store_release` on raw ptr
        // MUST fail closed (could initialize an uninit allocation shell).
        let js_raw_store = lower_atomic(
            "raw_arc_store",
            t_ptr_arc,
            vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: t_atomic,
                },
                Proj::Field {
                    field: 0,
                    ty: t_uc_align4,
                },
            ],
            s_store,
            true,
            false,
        );
        assert!(
            js_raw_store.contains("typeof") && js_raw_store.contains("$f: 1"),
            "pure atomic_store through raw pointer MUST fail closed and retain is_obj + owned_field_slot fallback:\n{js_raw_store}"
        );

        // Negative 2: `*mut MaybeUninit<AtomicUsize>` path crosses transparent union -> MUST fail closed!
        let js_mu_sub = lower_atomic(
            "mu_sub",
            t_ptr_mu_atomic,
            vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t_uc_align4,
                },
            ],
            s_xsub,
            false,
            false,
        );
        assert!(
            js_mu_sub.contains("typeof"),
            "RawView crossing MaybeUninit transparent union MUST fail closed:\n{js_mu_sub}"
        );

        // Negative 3: multi-use `RawView` -> MUST fail closed (never emit runtime `__rt.box`)!
        let js_multi = lower_atomic(
            "multi_use_atomic",
            t_ref_atomic,
            vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t_uc_align4,
                },
            ],
            s_xsub,
            false,
            true,
        );
        assert!(
            !js_multi.contains("__rt.box("),
            "multi-use RawView MUST NOT emit runtime __rt.box:\n{js_multi}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds JIR fixtures covering Freeze/UnsafeCell/MaybeUninit/packed-Vec pod_init elision and Node execution"
    )]
    fn pod_init_elision_and_fail_closed_on_freeze_uninit_and_unsafe_cell() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::ptr::is_deeply_freeze_and_uninit_free;
        use crate::lower::js::{host, unsize};
        use crate::lower::{LowerInput, NestedClone};
        use mires_jir_ssa::repr::{
            Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use mires_object::jir::OriginId;
        use mires_object::opts::{Opts, Profile};
        use std::collections::BTreeSet;
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_uc = interns.intern_str("UnsafeCell");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_uc_pair = interns.intern_str("AtomicPair");
        let s_mu_pair = interns.intern_str("UninitPair");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_vec = interns.intern_str("Vec");
        let s_as_mut_slice = interns.intern_str("vec_as_mut_slice");
        let s_consume = interns.intern_str("consume_addr_free");

        let t_u32 = TypeId(1);
        let t_usize = TypeId(2);
        let t_pair = TypeId(3);
        let t_ptr_pair = TypeId(4);
        let t_ref_pair = TypeId(5);
        let t_ref_mut_pair = TypeId(6);
        let t_uc_u32 = TypeId(7);
        let t_uc_pair = TypeId(8);
        let t_ptr_uc_pair = TypeId(9);
        let t_ref_uc_pair = TypeId(10);
        let t_mu_u32 = TypeId(11);
        let t_mu_pair = TypeId(12);
        let t_ptr_mu_pair = TypeId(13);
        let t_ref_mu_pair = TypeId(14);
        let t_mu_whole_pair = TypeId(15);
        let t_ptr_mu_whole = TypeId(16);
        let t_vec_pair = TypeId(17);
        let t_ref_mut_vec = TypeId(18);
        let t_slice_pair = TypeId(19);
        let t_ref_mut_slice = TypeId(20);

        let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
        let plain_js = |peeled: TypeId, is_indirect: bool| JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        for (id, w) in [(t_u32, IntWidth::W32), (t_usize, IntWidth::W32)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: w,
                },
                layout: sized(4, 4),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: false,
                        width: w,
                    }),
                    ..plain_js(id, false)
                },
            });
        }

        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: t_u32,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_pair,
            name: None,
            kind: TypeKind::Tuple(vec![t_u32, t_u32]),
            layout: sized(8, 4),
            js: JsFacts {
                fields: pair_fields,
                ..plain_js(t_pair, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_uc_u32,
            name: Some(s_uc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![t_u32],
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_u32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_u32,
                }),
                ..plain_js(t_u32, false)
            },
        });

        let uc_pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_uc_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: t_u32,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_uc_pair,
            name: Some(s_uc_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_uc_pair,
                    fields: uc_pair_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(8, 4),
            js: JsFacts {
                fields: uc_pair_fields,
                ..plain_js(t_uc_pair, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_mu_u32,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![t_u32],
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_u32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                crosses_transparent_union: true,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_u32,
                }),
                ..plain_js(t_u32, false)
            },
        });

        let mu_pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_mu_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: t_mu_u32,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_mu_pair,
            name: Some(s_mu_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_mu_pair,
                    fields: mu_pair_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(8, 4),
            js: JsFacts {
                fields: mu_pair_fields,
                ..plain_js(t_mu_pair, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_mu_whole_pair,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                args: vec![t_pair],
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_pair,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(8, 4),
            js: JsFacts {
                crosses_transparent_union: true,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_pair,
                }),
                ..plain_js(t_pair, true)
            },
        });

        interns.intern_type(TypeDescriptor {
            id: t_vec_pair,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                args: vec![t_pair],
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(12, 4),
            js: plain_js(t_vec_pair, true),
        });

        interns.intern_type(TypeDescriptor {
            id: t_slice_pair,
            name: None,
            kind: TypeKind::Slice(t_pair),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: plain_js(t_slice_pair, true),
        });

        for (id, kind, sz, pf) in [
            (
                t_ptr_pair,
                TypeKind::RawPointer {
                    pointee: t_pair,
                    mutable: true,
                },
                4,
                PointerForm::Slot,
            ),
            (
                t_ref_pair,
                TypeKind::Reference {
                    pointee: t_pair,
                    mutable: false,
                },
                4,
                PointerForm::Thin,
            ),
            (
                t_ref_mut_pair,
                TypeKind::Reference {
                    pointee: t_pair,
                    mutable: true,
                },
                4,
                PointerForm::Thin,
            ),
            (
                t_ptr_uc_pair,
                TypeKind::RawPointer {
                    pointee: t_uc_pair,
                    mutable: true,
                },
                4,
                PointerForm::Slot,
            ),
            (
                t_ref_uc_pair,
                TypeKind::Reference {
                    pointee: t_uc_pair,
                    mutable: false,
                },
                4,
                PointerForm::Thin,
            ),
            (
                t_ptr_mu_pair,
                TypeKind::RawPointer {
                    pointee: t_mu_pair,
                    mutable: true,
                },
                4,
                PointerForm::Slot,
            ),
            (
                t_ref_mu_pair,
                TypeKind::Reference {
                    pointee: t_mu_pair,
                    mutable: false,
                },
                4,
                PointerForm::Thin,
            ),
            (
                t_ptr_mu_whole,
                TypeKind::RawPointer {
                    pointee: t_mu_whole_pair,
                    mutable: false,
                },
                4,
                PointerForm::Slot,
            ),
            (
                t_ref_mut_vec,
                TypeKind::Reference {
                    pointee: t_vec_pair,
                    mutable: true,
                },
                4,
                PointerForm::Thin,
            ),
            (
                t_ref_mut_slice,
                TypeKind::Reference {
                    pointee: t_slice_pair,
                    mutable: true,
                },
                8,
                PointerForm::FatSlice,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: sized(sz, 4),
                js: JsFacts {
                    pointer_form: Some(pf),
                    ..plain_js(id, false)
                },
            });
        }

        // Direct predicate checks for `is_deeply_freeze_and_uninit_free`.
        assert!(is_deeply_freeze_and_uninit_free(
            &interns.types,
            &interns,
            t_pair
        ));
        assert!(!is_deeply_freeze_and_uninit_free(
            &interns.types,
            &interns,
            t_uc_pair
        ));
        assert!(!is_deeply_freeze_and_uninit_free(
            &interns.types,
            &interns,
            t_mu_pair
        ));
        assert!(!is_deeply_freeze_and_uninit_free(
            &interns.types,
            &interns,
            t_mu_whole_pair
        ));

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let mut heap = HeapPlan {
            any_boxed: true,
            all_adts_boxed: true,
            all_non_adt_boxed: true,
            packed_arr_vec_types: BTreeSet::from([t_vec_pair]),
            ..HeapPlan::default()
        };
        heap.addr_free_ref_params
            .no_addr_no_ret
            .insert(JsName::from("consume_addr_free"), 1);

        let run_lower = |name: &str, func: &Func| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::BuildOnly,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::RawByteDerefs,
                heap: Some(&heap),
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let verified = func
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(func),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let lower_deref_borrow = |name: &str,
                                  ptr_ty: TypeId,
                                  elem_ty: TypeId,
                                  ref_ty: TypeId,
                                  mutable: bool,
                                  observe_addr: bool| {
            let mut values = vec![vdef(ptr_ty), vdef(ref_ty)];
            let mut ops = vec![mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref],
                    mutable,
                },
            )];
            let (ret_ty, ret_v) = if observe_addr {
                values.push(vdef(t_usize));
                ops.push(mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: ref_ty,
                        to: t_usize,
                    },
                ));
                (t_usize, ValueId(2))
            } else {
                // Pass `&T` / `&mut T` to an address-free callee so `borrow_view_for` runs with
                // `track_addr == false` (hitting `read_indirect_borrow_place` without being fused
                // away into a field `Read`).
                let _ = elem_ty;
                values.push(vdef(t_u32));
                ops.push(mk_op(
                    Some(2),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 8,
                                    local_hash: 90,
                                },
                                instantiation: 0,
                            },
                            link_name: s_consume,
                        },
                        args: vec![ValueId(1)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                ));
                (t_u32, ValueId(2))
            };
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 8,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![ptr_ty],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(values),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: ops,
                    term: RTerm::Return(Some(ret_v)),
                }]),
            };
            run_lower(name, &func)
        };

        // Positive 1: `&*raw_ptr` (`mutable: false`, `!track_addr`) on deeply-Freeze, uninit-free
        // `(u32, u32)` elides `PodInitRef` and `!== undefined` guard completely!
        let js_shared_pair =
            lower_deref_borrow("read_pair", t_ptr_pair, t_pair, t_ref_pair, false, false);
        assert!(
            !js_shared_pair.contains("pod_init_ref") && !js_shared_pair.contains("undefined"),
            "shared non-addr-tracked borrow of (u32, u32) must elide pod_init_ref and undefined check:\n{js_shared_pair}"
        );

        // Negative 1 (`bitvec` soundness): `&*raw_ptr` on `AtomicPair` (`UnsafeCell<u32>`) MUST keep `pod_init_ref`!
        let js_uc_pair = lower_deref_borrow(
            "read_uc_pair",
            t_ptr_uc_pair,
            t_uc_pair,
            t_ref_uc_pair,
            false,
            false,
        );
        assert!(
            js_uc_pair.contains("pod_init_ref"),
            "shared borrow of UnsafeCell-containing struct MUST keep pod_init_ref:\n{js_uc_pair}"
        );

        // Negative 2 (`MaybeUninit` field soundness): `&*raw_ptr` on `UninitPair` MUST keep `pod_init_ref`!
        let js_mu_pair = lower_deref_borrow(
            "read_mu_pair",
            t_ptr_mu_pair,
            t_mu_pair,
            t_ref_mu_pair,
            false,
            false,
        );
        assert!(
            js_mu_pair.contains("pod_init_ref"),
            "shared borrow of struct containing MaybeUninit fields MUST keep pod_init_ref:\n{js_mu_pair}"
        );

        // Negative 3 (`generic-array` soundness): `&mut *raw_ptr` (`mutable: true`) on unknown raw
        // pointer MUST keep `pod_init_ref`!
        let js_mut_pair =
            lower_deref_borrow("mut_pair", t_ptr_pair, t_pair, t_ref_mut_pair, true, false);
        assert!(
            js_mut_pair.contains("pod_init_ref"),
            "mutable borrow of unknown raw pointer MUST keep pod_init_ref:\n{js_mut_pair}"
        );

        // Positive 2: `track_addr == true` on unknown raw pointer in ReleaseSpeed guards `pod_init_slot`
        // with inline `=== undefined` check instead of calling unconditionally.
        let js_addr_pair =
            lower_deref_borrow("addr_pair", t_ptr_pair, t_pair, t_ref_pair, false, true);
        assert!(
            js_addr_pair.contains("pod_init_slot") && js_addr_pair.contains("undefined"),
            "addr-tracked borrow of unknown raw pointer must inline-guard pod_init_slot in ReleaseSpeed:\n{js_addr_pair}"
        );

        // Positive 3: mutable borrow of an element from a `packed_arr_vec_types` `Vec<(u32, u32)>`
        // (`NativeVecAsMutSlice`) elides `pod_init_ref` completely!
        let func_packed_mut = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 8,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_mut_vec, t_usize],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_mut_vec),   // 0: &mut Vec<(u32, u32)>
                vdef(t_usize),         // 1: idx
                vdef(t_ref_mut_slice), // 2: NativeVecAsMutSlice(v0)
                vdef(t_ref_mut_pair),  // 3: &mut (*v2)[v1]
                vdef(t_u32),           // 4: consume_addr_free(v3)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 99,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_as_mut_slice,
                            },
                            args: vec![ValueId(0)],
                            semantic: CallSemantic::Standard(
                                StandardOperation::NativeVecAsMutSlice,
                            ),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 8,
                                        local_hash: 90,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_consume,
                            },
                            args: vec![ValueId(3)],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        };
        let js_pm = run_lower("packed_mut_elem", &func_packed_mut);
        assert!(
            !js_pm.contains("pod_init_ref") && !js_pm.contains("pod_init_slot"),
            "mutable borrow from packed_arr_vec_types NativeVecAsMutSlice must elide pod_init_ref/slot:\n{js_pm}"
        );

        // Positive 4 & Soundness (in Node): `*const MaybeUninit<(u32, u32)> -> *const (u32, u32)`
        // cast in `cast.rs` emits inline fast-path guard skipping `pod_init_slot` on initialized
        // numeric slots & null `0`, while initializing `undefined` slots & string keys on polluted
        // prototypes!
        let func_mu_cast = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 8,
                    local_hash: 3,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ptr_mu_whole],
                result: t_ptr_pair,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_ptr_mu_whole), vdef(t_ptr_pair)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_mu_whole,
                        to: t_ptr_pair,
                    },
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };
        let js_mc = run_lower("mu_to_pair_ptr", &func_mu_cast);
        assert!(
            js_mc.contains("pod_init_slot") && js_mc.contains("undefined"),
            "MaybeUninit->T cast in ReleaseSpeed must inline-guard pod_init_slot:\n{js_mc}"
        );

        let script = format!(
            "{shim}\n\
             let initCalls = 0;\n\
             const origInit = __rt.pod_init_slot;\n\
             __rt.pod_init_slot = (...a) => {{ initCalls++; return origInit(...a); }};\n\
             {js_mc}\n\
             // 1. Initialized numeric slot skips pod_init_slot.\n\
             const initSlot = {{ $b: [{{ _0: 7, _1: 9 }}], $o: 0 }};\n\
             initCalls = 0;\n\
             const r1 = mu_to_pair_ptr(initSlot);\n\
             if (r1 !== initSlot || initCalls !== 0) throw new Error('initialized slot called pod_init_slot: ' + initCalls);\n\
             // 2. Null/dangling numeric pointer skips pod_init_slot.\n\
             if (mu_to_pair_ptr(0) !== 0 || initCalls !== 0) throw new Error('null ptr called pod_init_slot: ' + initCalls);\n\
             // 3. Uninitialized numeric slot calls pod_init_slot and materializes [0, 0].\n\
             const uninitSlot = {{ $b: [undefined], $o: 0 }};\n\
             const r3 = mu_to_pair_ptr(uninitSlot);\n\
             if (r3 !== uninitSlot || initCalls !== 1 || uninitSlot.$b[0][0] !== 0 || uninitSlot.$b[0][1] !== 0) throw new Error('uninit slot not materialized');\n\
             // 4. Polluted prototype string-keyed slot STILL calls pod_init_slot and sets own property!\n\
             Object.prototype.leakField = [99, 99];\n\
             try {{\n\
               const obj = {{}};\n\
               const strSlot = {{ $b: obj, $o: 'leakField' }};\n\
               initCalls = 0;\n\
               mu_to_pair_ptr(strSlot);\n\
               if (initCalls !== 1 || !Object.prototype.hasOwnProperty.call(obj, 'leakField') || obj.leakField[0] !== 0) {{\n\
                 throw new Error('polluted-proto string slot was not initialized');\n\
               }}\n\
             }} finally {{\n\
               delete Object.prototype.leakField;\n\
             }}\n\
             console.log('OK');\n",
            shim = mires_runtime::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout),
        );
    }
}
