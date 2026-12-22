//! The abstract heap and the place navigation both interpreters share.

use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::TypeId;
use mires_object::jir::types::{AdtKind, FieldIdx, TypeKind, TypeTable, VariantIdx};

use super::value::{HeapId, Location, Step, StorageCell, Value};
use super::Trap;

/// The `(type, optional downcast variant)` recorded for one path step when creating aggregate
/// storage on write.
pub type CreatedStep = (TypeId, Option<u32>);

/// Whether place navigation is for a read (requiring active enum variants on downcast) or a
/// write/borrow (allowing intermediate aggregate storage to be created on demand).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NavMode {
    Read,
    WriteOrBorrow,
}

/// One step along a [`WritePath`]: either an existing prefix step (whose aggregate storage must
/// already exist) or a newly navigated step zipped with its `(type, optional downcast variant)`
/// for on-demand storage materialization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WriteStep {
    pub step: Step,
    pub create: Option<CreatedStep>,
}

/// A heap root paired with zipped `(Step, Option<CreatedStep>)` entries so step-to-type length
/// mismatch is impossible by construction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WritePath {
    pub heap: HeapId,
    pub steps: Vec<WriteStep>,
}

impl WritePath {
    pub fn root(heap: HeapId) -> Self {
        Self {
            heap,
            steps: Vec::new(),
        }
    }

    /// Converts an existing [`Location`] into a [`WritePath`] whose steps require existing
    /// storage (no on-demand materialization).
    pub fn from_location(location: &Location) -> Self {
        Self {
            heap: location.heap,
            steps: location
                .path
                .iter()
                .copied()
                .map(|step| WriteStep { step, create: None })
                .collect(),
        }
    }

    pub fn child(&self, step: Step, create: Option<CreatedStep>) -> Self {
        let mut steps = self.steps.clone();
        steps.push(WriteStep { step, create });
        Self {
            heap: self.heap,
            steps,
        }
    }

    pub fn has_creatable_steps(&self) -> bool {
        self.steps.iter().any(|entry| entry.create.is_some())
    }

    pub fn to_location(&self) -> Location {
        Location {
            heap: self.heap,
            path: self.steps.iter().map(|entry| entry.step).collect(),
        }
    }
}

#[derive(Clone, Debug)]
struct HeapEntry {
    cell: StorageCell,
    written: bool,
}

/// The heap: every local, cell, SSA value slot, and constant lives in one object.
#[derive(Clone, Debug, Default)]
pub struct Heap {
    objects: IndexVec<HeapId, HeapEntry>,
}

impl Heap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc(&mut self, value: Value) -> HeapId {
        self.objects.push(HeapEntry {
            cell: StorageCell::from_value(value),
            written: false,
        })
    }

    /// Allocates a fresh uninitialized heap slot ([`StorageCell::Uninit`]).
    pub fn alloc_uninit(&mut self) -> HeapId {
        self.objects.push(HeapEntry {
            cell: StorageCell::Uninit,
            written: false,
        })
    }

    /// Resets a root heap object back to [`StorageCell::Uninit`] (used by `StorageLive`).
    pub fn clear_root(&mut self, object: HeapId) -> Result<(), Trap> {
        let entry = self
            .objects
            .get_mut(object)
            .ok_or(Trap::Ub("dangling pointer"))?;
        entry.cell = StorageCell::Uninit;
        entry.written = true;
        Ok(())
    }

    /// Whether mutable access or storage reconstruction has occurred since allocation.
    /// Writing the same value or restoring an earlier value does not erase this history.
    pub fn was_written(&self, object: HeapId) -> bool {
        self.objects.get(object).is_some_and(|entry| entry.written)
    }

    pub fn get(&self, location: &Location) -> Result<&Value, Trap> {
        let mut current = self
            .objects
            .get(location.heap)
            .ok_or(Trap::Ub("dangling pointer"))?
            .cell
            .as_init()
            .ok_or(Trap::Ub("read of uninitialized storage"))?;
        for step in &location.path {
            current = match (current, step) {
                (Value::Aggregate { fields, .. }, Step::Field(index)) => fields
                    .get(*index as usize)
                    .ok_or(Trap::Ub("field projection out of range"))?,
                (Value::Aggregate { fields, .. }, Step::Index(index)) => fields
                    .get(*index as usize)
                    .ok_or(Trap::Ub("index out of range"))?,
                (Value::Undef, _) => return Err(Trap::Ub("read of uninitialized storage")),
                _ => return Err(Trap::Ub("projection of a non-aggregate")),
            };
        }
        Ok(current)
    }

    /// Reads and clones the value at `location`.
    pub fn read(&self, location: &Location) -> Result<Value, Trap> {
        self.get(location).cloned()
    }

    /// The mutable slot at `location`, requiring all intermediate aggregate storage to exist.
    pub fn slot(&mut self, location: &Location) -> Result<HeapSlot<'_>, Trap> {
        let path = WritePath::from_location(location);
        self.slot_inner(&path, None)
    }

    /// The mutable slot at `path`, materializing uninitialized or wrong-variant aggregates for
    /// steps carrying creation metadata (`WriteStep::create == Some(..)`).
    pub fn slot_for_write(
        &mut self,
        path: &WritePath,
        table: &TypeTable,
    ) -> Result<HeapSlot<'_>, Trap> {
        self.slot_inner(path, Some(table))
    }

    fn slot_inner(
        &mut self,
        path: &WritePath,
        table: Option<&TypeTable>,
    ) -> Result<HeapSlot<'_>, Trap> {
        let entry = self
            .objects
            .get_mut(path.heap)
            .ok_or(Trap::Ub("dangling pointer"))?;
        let written = &mut entry.written;
        let Some((first, rest)) = path.steps.split_first() else {
            return Ok(HeapSlot {
                target: SlotTarget::Root(&mut entry.cell),
                written,
            });
        };
        if let (Some((ty, variant)), Some(table)) = (first.create, table) {
            let variant = variant.unwrap_or(0);
            let rebuild = match &entry.cell {
                StorageCell::Init(Value::Aggregate {
                    variant: active, ..
                }) => *active != variant && matches!(first.step, Step::Field(_)),
                _ => true,
            };
            if rebuild {
                entry.cell = StorageCell::Init(fresh_aggregate(ty, variant, table)?);
                *written = true;
            }
        }
        let first_val = entry
            .cell
            .as_init_mut()
            .ok_or(Trap::Ub("write into uninitialized storage"))?;
        let mut current = step_mut(first_val, first.step)?;
        for ws in rest {
            if let (Some((ty, variant)), Some(table)) = (ws.create, table) {
                let variant = variant.unwrap_or(0);
                let rebuild = match current {
                    Value::Aggregate {
                        variant: active, ..
                    } => *active != variant && matches!(ws.step, Step::Field(_)),
                    _ => true,
                };
                if rebuild {
                    *current = fresh_aggregate(ty, variant, table)?;
                    *written = true;
                }
            }
            current = step_mut(current, ws.step)?;
        }
        Ok(HeapSlot {
            target: SlotTarget::Nested(current),
            written,
        })
    }

    pub fn write(&mut self, location: &Location, value: Value) -> Result<(), Trap> {
        self.slot(location)?.set(value);
        Ok(())
    }
}

fn step_mut(current: &mut Value, step: Step) -> Result<&mut Value, Trap> {
    let index = match step {
        Step::Field(index) => index as usize,
        Step::Index(index) => index as usize,
    };
    match current {
        Value::Aggregate { fields, .. } => fields
            .get_mut(index)
            .ok_or(Trap::Ub("projection out of range")),
        Value::Undef => Err(Trap::Ub("write into uninitialized storage")),
        _ => Err(Trap::Ub("projection of a non-aggregate")),
    }
}

#[derive(Debug)]
enum SlotTarget<'a> {
    Root(&'a mut StorageCell),
    Nested(&'a mut Value),
}

/// A heap slot that records mutable access while allowing unmodified storage to be borrowed.
#[derive(Debug)]
pub struct HeapSlot<'a> {
    target: SlotTarget<'a>,
    written: &'a mut bool,
}

impl HeapSlot<'_> {
    /// Reads the currently stored value if initialized, without marking the heap object written.
    pub fn as_value(&self) -> Option<&Value> {
        match &self.target {
            SlotTarget::Root(cell) => cell.as_init(),
            SlotTarget::Nested(Value::Undef) => None,
            SlotTarget::Nested(value) => Some(value),
        }
    }

    /// Writes `value` into this slot, marking the owning heap object as written.
    pub fn set(&mut self, value: Value) {
        *self.written = true;
        match &mut self.target {
            SlotTarget::Root(cell) => **cell = StorageCell::from_value(value),
            SlotTarget::Nested(slot) => **slot = value,
        }
    }

    /// Sets the active variant of an aggregate in place, keeping fields already written and
    /// resizing to the variant's field count.
    pub fn set_discriminant(
        &mut self,
        variant: u32,
        ty: TypeId,
        table: &TypeTable,
    ) -> Result<(), Trap> {
        *self.written = true;
        let count = field_count(ty, variant, table).unwrap_or(0);
        match &mut self.target {
            SlotTarget::Root(cell) => match cell {
                StorageCell::Init(Value::Aggregate {
                    variant: active,
                    fields,
                    ..
                }) => {
                    *active = variant;
                    fields.resize(count, Value::Undef);
                }
                _ => {
                    **cell = StorageCell::Init(Value::Aggregate {
                        ty,
                        variant,
                        fields: vec![Value::Undef; count],
                    });
                }
            },
            SlotTarget::Nested(slot) => match slot {
                Value::Aggregate {
                    variant: active,
                    fields,
                    ..
                } => {
                    *active = variant;
                    fields.resize(count, Value::Undef);
                }
                _ => {
                    **slot = Value::Aggregate {
                        ty,
                        variant,
                        fields: vec![Value::Undef; count],
                    };
                }
            },
        }
        Ok(())
    }
}

/// An aggregate of `ty` (variant `variant`) with every field `Undef`.
pub fn fresh_aggregate(ty: TypeId, variant: u32, table: &TypeTable) -> Result<Value, Trap> {
    let count = field_count(ty, variant, table).ok_or(Trap::Unsupported(
        "creating storage for a type without a known field layout",
    ))?;
    Ok(Value::Aggregate {
        ty,
        variant,
        fields: vec![Value::Undef; count],
    })
}

/// How many fields (or elements) an aggregate of `ty` in `variant` has.
pub fn field_count(ty: TypeId, variant: u32, table: &TypeTable) -> Option<usize> {
    let descriptor = table.get(ty)?;
    match &descriptor.kind {
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } if variant == 0 => {
                Some(fields.len())
            }
            AdtKind::Enum { variants, .. } => Some(variants.get(VariantIdx(variant))?.fields.len()),
            _ => None,
        },
        TypeKind::Array { length, .. } => Some(*length as usize),
        TypeKind::Tuple(elements) => Some(elements.len()),
        TypeKind::Closure { upvars, .. } => Some(upvars.len()),
        _ => None,
    }
}

/// The type of field `field` of `ty` (downcast to `variant`), or the element type.
pub fn field_type(
    ty: TypeId,
    variant: Option<u32>,
    field: u32,
    table: &TypeTable,
) -> Option<TypeId> {
    let descriptor = table.get(ty)?;
    match &descriptor.kind {
        TypeKind::Array { element, .. } => Some(*element),
        TypeKind::Slice(element) => Some(*element),
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                Some(fields.get(FieldIdx(field))?.ty)
            }
            AdtKind::Enum { variants, .. } => Some(
                variants
                    .get(VariantIdx(variant.unwrap_or(0)))?
                    .fields
                    .get(FieldIdx(field))?
                    .ty,
            ),
            AdtKind::Opaque => None,
        },
        TypeKind::Tuple(elements) => elements.get(field as usize).copied(),
        TypeKind::Closure { upvars, .. } => upvars.get(field as usize).copied(),
        _ => None,
    }
}

/// The element type of an array or slice.
pub fn element_type(ty: TypeId, table: &TypeTable) -> Option<TypeId> {
    match &table.get(ty)?.kind {
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(*element),
        _ => None,
    }
}

/// The pointee of a reference, raw pointer, or a wrapper that peels to one (`Box`).
pub fn pointee_type(ty: TypeId, table: &TypeTable) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    match &table.get(peeled)?.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(*pointee)
        }
        _ => None,
    }
}

/// A place under evaluation: one location, a slice window over an array, or string data.
#[derive(Clone, Debug, PartialEq)]
pub enum PlaceRef {
    Loc(Location),
    Slice { buf: Location, off: u64, len: u64 },
    Str(String),
}

/// A place path step, evaluated (index operands already read).
#[derive(Clone, Copy, Debug)]
pub enum PathStep {
    Deref,
    Field {
        field: u32,
    },
    Index(u64),
    ConstantIndex {
        offset: u64,
        min_length: u64,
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

/// A navigated place ready for reading, borrowing, or writing.
#[derive(Clone, Debug, PartialEq)]
pub enum NavigatedPlace {
    Loc(WritePath),
    Slice { buf: Location, off: u64, len: u64 },
    Str(String),
}

impl NavigatedPlace {
    pub fn to_place_ref(&self) -> PlaceRef {
        match self {
            Self::Loc(path) => PlaceRef::Loc(path.to_location()),
            Self::Slice { buf, off, len } => PlaceRef::Slice {
                buf: buf.clone(),
                off: *off,
                len: *len,
            },
            Self::Str(s) => PlaceRef::Str(s.clone()),
        }
    }

    pub fn address_of(&self) -> Value {
        match self {
            Self::Loc(path) => Value::Ptr(path.to_location()),
            Self::Slice { buf, off, len } => Value::Slice {
                buf: buf.clone(),
                off: *off,
                len: *len,
            },
            Self::Str(s) => Value::Str(s.clone()),
        }
    }
}

/// The result of navigating a path: the place (with zipped write-creation metadata) and its type.
#[derive(Clone, Debug)]
pub struct Navigated {
    pub place: NavigatedPlace,
    pub ty: TypeId,
}

impl Heap {
    /// The length of the array or slice at `place`.
    fn len_of(&self, place: &NavigatedPlace, ty: TypeId, table: &TypeTable) -> Result<u64, Trap> {
        match place {
            NavigatedPlace::Slice { len, .. } => Ok(*len),
            NavigatedPlace::Str(s) => Ok(s.len() as u64),
            NavigatedPlace::Loc(path) => {
                // Fixed-size arrays carry their length statically in the type, so element-wise
                // writes and partial-move ZST drops (where MIR elides array initialization under
                // `-Oz`) can navigate `Index`/`ConstantIndex`/`Subslice` without reading storage.
                if let Some(TypeKind::Array { length, .. }) =
                    table.get(table.peeled(ty)).map(|d| &d.kind)
                {
                    return Ok(*length);
                }
                match self.get(&path.to_location())? {
                    Value::Aggregate { fields, .. } => Ok(fields.len() as u64),
                    _ => Err(Trap::Ub("length of a non-array place")),
                }
            }
        }
    }

    /// Follows the pointer stored at `place`.
    fn deref(&self, place: &NavigatedPlace) -> Result<NavigatedPlace, Trap> {
        let NavigatedPlace::Loc(path) = place else {
            return Err(Trap::Ub("deref of a slice or str place"));
        };
        let mut value = self.get(&path.to_location())?;
        // A `Box` or other transparent wrapper: peel single-field aggregates down to the pointer.
        loop {
            match value {
                Value::Aggregate { fields, .. } if fields.len() == 1 => value = &fields[0],
                _ => break,
            }
        }
        match value {
            Value::Ptr(target) => Ok(NavigatedPlace::Loc(WritePath::from_location(target))),
            Value::Slice { buf, off, len } => Ok(NavigatedPlace::Slice {
                buf: buf.clone(),
                off: *off,
                len: *len,
            }),
            Value::Str(s) => Ok(NavigatedPlace::Str(s.clone())),
            Value::Undef => Err(Trap::Ub("deref of uninitialized pointer")),
            _ => Err(Trap::Unsupported("deref of a non-pointer value")),
        }
    }

    /// Navigates `steps` from `start` (of type `ty`). [`NavMode::Read`] requires every downcast to
    /// name the active variant; [`NavMode::WriteOrBorrow`] lets the caller materialize storage on
    /// demand through the zipped [`WritePath`].
    pub fn navigate(
        &self,
        start: PlaceRef,
        ty: TypeId,
        steps: impl IntoIterator<Item = PathStep>,
        table: &TypeTable,
        mode: NavMode,
    ) -> Result<Navigated, Trap> {
        let mut place = match start {
            PlaceRef::Loc(loc) => NavigatedPlace::Loc(WritePath::from_location(&loc)),
            PlaceRef::Slice { buf, off, len } => NavigatedPlace::Slice { buf, off, len },
            PlaceRef::Str(s) => NavigatedPlace::Str(s),
        };
        let mut ty = ty;
        let mut variant: Option<u32> = None;
        for step in steps {
            match step {
                PathStep::Deref => {
                    let pointee = pointee_type(ty, table)
                        .ok_or(Trap::Unsupported("deref of a non-pointer type"))?;
                    place = self.deref(&place)?;
                    ty = pointee;
                    variant = None;
                }
                PathStep::Field { field } => {
                    let field_ty = field_type(ty, variant, field, table)
                        .ok_or(Trap::Unsupported("field of a type without fields"))?;
                    let NavigatedPlace::Loc(path) = &place else {
                        return Err(Trap::Ub("field of a slice place"));
                    };
                    place =
                        NavigatedPlace::Loc(path.child(Step::Field(field), Some((ty, variant))));
                    ty = field_ty;
                    variant = None;
                }
                PathStep::Downcast { variant: v } => {
                    if mode == NavMode::Read {
                        let NavigatedPlace::Loc(path) = &place else {
                            return Err(Trap::Ub("downcast of a slice place"));
                        };
                        match self.get(&path.to_location())? {
                            Value::Aggregate {
                                variant: active, ..
                            } if *active == v => {}
                            Value::Aggregate { .. } => {
                                return Err(Trap::Ub("downcast to an inactive variant"));
                            }
                            _ => return Err(Trap::Ub("downcast of a non-aggregate")),
                        }
                    }
                    variant = Some(v);
                }
                PathStep::Index(index) => {
                    let element = element_type(ty, table)
                        .ok_or(Trap::Unsupported("index of a non-array type"))?;
                    let len = self.len_of(&place, ty, table)?;
                    if index >= len {
                        return Err(Trap::Ub("index out of bounds"));
                    }
                    place = self.element(&place, index, (ty, None))?;
                    ty = element;
                    variant = None;
                }
                PathStep::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                } => {
                    let element = element_type(ty, table)
                        .ok_or(Trap::Unsupported("index of a non-array type"))?;
                    let len = self.len_of(&place, ty, table)?;
                    if len < min_length {
                        return Err(Trap::Ub("constant index below the minimum length"));
                    }
                    let index = if from_end { len - offset } else { offset };
                    place = self.element(&place, index, (ty, None))?;
                    ty = element;
                    variant = None;
                }
                PathStep::Subslice { from, to, from_end } => {
                    let len = self.len_of(&place, ty, table)?;
                    let end = if from_end { len - to } else { to };
                    if from > end || end > len {
                        return Err(Trap::Ub("subslice out of bounds"));
                    }
                    place = match place {
                        NavigatedPlace::Loc(path) => NavigatedPlace::Slice {
                            buf: path.to_location(),
                            off: from,
                            len: end - from,
                        },
                        NavigatedPlace::Slice { buf, off, .. } => NavigatedPlace::Slice {
                            buf,
                            off: off + from,
                            len: end - from,
                        },
                        NavigatedPlace::Str(s) => {
                            NavigatedPlace::Str(s[from as usize..end as usize].to_owned())
                        }
                    };
                    let sub_len = end - from;
                    let is_array = matches!(
                        table.get(table.peeled(ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    );
                    let element = element_type(ty, table)
                        .ok_or(Trap::Unsupported("subslice of a non-array type"))?;
                    ty = if is_array {
                        array_type_of(element, sub_len, table)
                            .unwrap_or_else(|| slice_type_of(element, ty, table))
                    } else {
                        slice_type_of(element, ty, table)
                    };
                    variant = None;
                }
            }
        }
        Ok(Navigated { place, ty })
    }

    fn element(
        &self,
        place: &NavigatedPlace,
        index: u64,
        created: CreatedStep,
    ) -> Result<NavigatedPlace, Trap> {
        match place {
            NavigatedPlace::Loc(path) => Ok(NavigatedPlace::Loc(
                path.child(Step::Index(index), Some(created)),
            )),
            NavigatedPlace::Slice { buf, off, .. } => Ok(NavigatedPlace::Loc(
                WritePath::from_location(buf).child(Step::Index(off + index), Some(created)),
            )),
            NavigatedPlace::Str(_) => Err(Trap::Unsupported("byte index into str data")),
        }
    }

    /// Reads a place as a value.
    pub fn read_place(&self, place: &PlaceRef) -> Result<Value, Trap> {
        match place {
            PlaceRef::Loc(location) => self.read(location),
            PlaceRef::Slice { .. } | PlaceRef::Str(_) => {
                Err(Trap::Ub("read of an unsized place by value"))
            }
        }
    }

    /// The pointer value that references `place`.
    pub fn address_of(place: &PlaceRef) -> Value {
        match place {
            PlaceRef::Loc(location) => Value::Ptr(location.clone()),
            PlaceRef::Slice { buf, off, len } => Value::Slice {
                buf: buf.clone(),
                off: *off,
                len: *len,
            },
            PlaceRef::Str(s) => Value::Str(s.clone()),
        }
    }

    /// The place a pointer value references.
    pub fn place_of(pointer: &Value) -> Result<PlaceRef, Trap> {
        match pointer {
            Value::Ptr(location) => Ok(PlaceRef::Loc(location.clone())),
            Value::Slice { buf, off, len } => Ok(PlaceRef::Slice {
                buf: buf.clone(),
                off: *off,
                len: *len,
            }),
            Value::Str(s) => Ok(PlaceRef::Str(s.clone())),
            _ => Err(Trap::Unsupported("place of a non-pointer value")),
        }
    }
}

/// The fixed-size array type `[element; length]` if present in `table` (the MIR type of a
/// `Subslice` projection over an array).
fn array_type_of(element: TypeId, length: u64, table: &TypeTable) -> Option<TypeId> {
    table
        .iter()
        .find(|descriptor| {
            matches!(
                descriptor.kind,
                TypeKind::Array {
                    element: e,
                    length: l,
                } if e == element && l == length
            )
        })
        .map(|descriptor| descriptor.id)
}

/// The slice type over `element` if the table has one, else the array type itself (the interpreter
/// only needs the element type reachable through it).
fn slice_type_of(element: TypeId, fallback: TypeId, table: &TypeTable) -> TypeId {
    table
        .iter()
        .find(|descriptor| matches!(descriptor.kind, TypeKind::Slice(e) if e == element))
        .map_or(fallback, |descriptor| descriptor.id)
}
