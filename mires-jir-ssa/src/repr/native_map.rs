//! Typed SSA representation of native JavaScript collections (`HashMap`, `HashSet`, `BTreeMap`,
//! `HostHashMap`), Tier-1 flat TypedArray layouts, and ES2018 [`TypedArrayKind`] metadata.

use mires_object::jir::semantic::TypeId;

use super::ValueId;

/// Canonical JavaScript TypedArray element kind for ES2018 numeric typed arrays.
///
/// Single source of truth for TypedArray constructor names (`Uint8Array`..`Float64Array`),
/// numeric runtime kind tags (`0..=7`), and short element suffixes (`"u8"`..`"f64"`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TypedArrayKind {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    F64 = 7,
}

impl TypedArrayKind {
    /// All 8 canonical ES2018 numeric TypedArray kinds in wire/tag order (`0..=7`).
    pub const ALL: [Self; 8] = [
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::F32,
        Self::F64,
    ];

    /// Converts the raw `0..=7` kind discriminant (e.g. from `analysis::heap::native_vec_ta_kind`).
    #[inline]
    #[must_use]
    pub const fn from_raw_kind(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::F64),
            _ => None,
        }
    }

    /// Decodes an ES2018 numeric TypedArray constructor name (e.g. `"Uint8Array"`).
    #[inline]
    #[must_use]
    pub fn from_ctor_name(name: &str) -> Option<Self> {
        match name {
            "Uint8Array" => Some(Self::U8),
            "Int8Array" => Some(Self::I8),
            "Uint16Array" => Some(Self::U16),
            "Int16Array" => Some(Self::I16),
            "Uint32Array" => Some(Self::U32),
            "Int32Array" => Some(Self::I32),
            "Float32Array" => Some(Self::F32),
            "Float64Array" => Some(Self::F64),
            _ => None,
        }
    }

    /// Numeric discriminant (`0..=7`) passed to polymorphic `runtime/shim.js` helpers
    /// (`nv_from_raw_ta`, `nv_try_reserve_ta`, `nv_shrink_ta`, `_nv_et`).
    #[inline]
    #[must_use]
    pub const fn raw_tag(self) -> u8 {
        self as u8
    }

    /// JavaScript TypedArray constructor name (e.g. `"Uint8Array"`).
    #[inline]
    #[must_use]
    pub const fn ctor_name(self) -> &'static str {
        match self {
            Self::U8 => "Uint8Array",
            Self::I8 => "Int8Array",
            Self::U16 => "Uint16Array",
            Self::I16 => "Int16Array",
            Self::U32 => "Uint32Array",
            Self::I32 => "Int32Array",
            Self::F32 => "Float32Array",
            Self::F64 => "Float64Array",
        }
    }

    /// Short element-type suffix (`"u8"`..`"f64"`).
    #[inline]
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

/// Backing TypedArray kind for keys of a Tier-1 flat open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Tier1KeyKind {
    /// `Uint32Array` (`u8`, `u16`, `u32`, `usize`, `char`, `bool`, packed integer tuple <= 32 bits).
    U32,
    /// `Int32Array` (`i8`, `i16`, `i32`, `isize`).
    I32,
    /// `Float64Array` (packed 2-tuple of integers with 33..=52 total bits, e.g. `(usize, u16)`).
    F64,
}

impl Tier1KeyKind {
    /// Numeric key-kind code passed to `runtime/shim.js`'s `t1_new`.
    #[inline]
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::U32 => 0,
            Self::I32 => 1,
            Self::F64 => 2,
        }
    }
}

/// Backing value storage for a Tier-1 flat open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Tier1ValKind {
    /// No value column (`HashSet` or ZST value `()`).
    None,
    /// Monomorphic numeric TypedArray column (`Uint32Array`, `Int32Array`, `Float64Array`, ...).
    Typed(TypedArrayKind),
    /// Plain JS `Array` column (for `bool`, `String`, structs, enums, `Vec`, etc.).
    JsArray,
}

impl Tier1ValKind {
    /// Numeric value-kind code passed to `runtime/shim.js`'s `t1_new` and `t1_put_*`.
    #[inline]
    #[must_use]
    pub const fn code(self) -> i8 {
        match self {
            Self::None => -1,
            Self::Typed(ta) => ta.raw_tag() as i8,
            Self::JsArray => 8,
        }
    }

    /// Whether the value column is a plain JavaScript `Array`.
    #[inline]
    #[must_use]
    pub const fn is_js_array(self) -> bool {
        matches!(self, Self::JsArray)
    }
}

/// Physical layout chosen for a Tier-1 flat TypedArray open-addressed hash table.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Tier1Layout {
    pub key: Tier1KeyKind,
    pub val: Tier1ValKind,
    /// True when Rust key type is `bool` (stored as 0/1 in `Uint32Array`).
    pub key_is_bool: bool,
}

/// Backing storage family of a committed native collection SSA operation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeMapKind {
    JsMap,
    JsSet,
    Tier1Map,
    Tier1Set,
}

impl NativeMapKind {
    #[inline]
    #[must_use]
    pub const fn is_tier1(self) -> bool {
        matches!(self, Self::Tier1Map | Self::Tier1Set)
    }

    #[inline]
    #[must_use]
    pub const fn is_set(self) -> bool {
        matches!(self, Self::JsSet | Self::Tier1Set)
    }
}

/// Exhaustive physical storage representation carried by [`NativeMapMeta`].
///
/// Separates Tier-2 JS `Map`/`Set` from Tier-1 flat TypedArray `Map`/`Set` at the type level so
/// impossible combinations (such as a `Set` with a value type, `JsMap` with Tier-1 codes, or
/// Tier-1 with `preserve_key`/`unboxed_values`/`is_btree_str`) are unrepresentable.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeMapStorage {
    JsMap {
        val_ty: TypeId,
        /// True when direct non-`undefined` values are stored unboxed in `JsMap` (no `[v]` wrapper).
        unboxed_values: bool,
        /// True when `JsMap` entries store `[v, orig_k]` to preserve owned key identity/capacity.
        preserve_key: bool,
        /// True when this is an ordered `BTreeMap` with `&str`/`String` keys (must stay in `Bytes`).
        is_btree_str: bool,
    },
    JsSet,
    Tier1Map {
        val_ty: TypeId,
        layout: Tier1Layout,
    },
    Tier1Set {
        key: Tier1KeyKind,
        key_is_bool: bool,
    },
}

impl NativeMapStorage {
    /// Coarse backing storage family of this collection.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> NativeMapKind {
        match self {
            Self::JsMap { .. } => NativeMapKind::JsMap,
            Self::JsSet => NativeMapKind::JsSet,
            Self::Tier1Map { .. } => NativeMapKind::Tier1Map,
            Self::Tier1Set { .. } => NativeMapKind::Tier1Set,
        }
    }

    /// Stored value type for map variants, or `None` for set variants.
    #[inline]
    #[must_use]
    pub const fn val_ty(&self) -> Option<TypeId> {
        match *self {
            Self::JsMap { val_ty, .. } | Self::Tier1Map { val_ty, .. } => Some(val_ty),
            Self::JsSet | Self::Tier1Set { .. } => None,
        }
    }

    /// Whether this collection is backed by a Tier-1 flat TypedArray hash table.
    #[inline]
    #[must_use]
    pub const fn is_tier1(&self) -> bool {
        matches!(self, Self::Tier1Map { .. } | Self::Tier1Set { .. })
    }

    /// Whether this collection is a set (`JsSet` or `Tier1Set`).
    #[inline]
    #[must_use]
    pub const fn is_set(&self) -> bool {
        matches!(self, Self::JsSet | Self::Tier1Set { .. })
    }

    /// Whether direct values are stored unboxed in a Tier-2 `JsMap` without `[v]` slot wrappers.
    #[inline]
    #[must_use]
    pub const fn unboxed_values(&self) -> bool {
        matches!(
            self,
            Self::JsMap {
                unboxed_values: true,
                ..
            }
        )
    }

    /// Whether Tier-2 `JsMap` entries store `[v, orig_k]` to preserve owned key identity/capacity.
    #[inline]
    #[must_use]
    pub const fn preserve_key(&self) -> bool {
        matches!(
            self,
            Self::JsMap {
                preserve_key: true,
                ..
            }
        )
    }

    /// Whether this is an ordered `BTreeMap` with `&str`/`String` keys (must stay in `Bytes`).
    #[inline]
    #[must_use]
    pub const fn is_btree_str(&self) -> bool {
        matches!(
            self,
            Self::JsMap {
                is_btree_str: true,
                ..
            }
        )
    }

    /// Tier-1 flat TypedArray layout (`Tier1Set` reports [`Tier1ValKind::None`]), or `None` for
    /// Tier-2 JS `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_layout(&self) -> Option<Tier1Layout> {
        match *self {
            Self::Tier1Map { layout, .. } => Some(layout),
            Self::Tier1Set { key, key_is_bool } => Some(Tier1Layout {
                key,
                val: Tier1ValKind::None,
                key_is_bool,
            }),
            Self::JsMap { .. } | Self::JsSet => None,
        }
    }

    /// Tier-1 key column kind and `key_is_bool` flag, or `None` for Tier-2 JS `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_key(&self) -> Option<(Tier1KeyKind, bool)> {
        match *self {
            Self::Tier1Map { layout, .. } => Some((layout.key, layout.key_is_bool)),
            Self::Tier1Set { key, key_is_bool } => Some((key, key_is_bool)),
            Self::JsMap { .. } | Self::JsSet => None,
        }
    }

    /// Tier-1 value column kind (`Tier1ValKind::None` for `Tier1Set`), or `None` for Tier-2 JS
    /// `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_val(&self) -> Option<Tier1ValKind> {
        match *self {
            Self::Tier1Map { layout, .. } => Some(layout.val),
            Self::Tier1Set { .. } => Some(Tier1ValKind::None),
            Self::JsMap { .. } | Self::JsSet => None,
        }
    }
}

/// Self-contained representation metadata carried on [`NativeMapOp`] (works across ThinLTO partitions).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NativeMapMeta {
    pub map_ty: TypeId,
    pub key_ty: TypeId,
    pub storage: NativeMapStorage,
    /// True when `WithCapacity` / `Reserve` must check 32-bit hash capacity overflow.
    pub checks_hash_capacity: bool,
}

impl NativeMapMeta {
    /// Coarse backing storage family of this collection.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> NativeMapKind {
        self.storage.kind()
    }

    /// Stored value type for map variants, or `None` for set variants.
    #[inline]
    #[must_use]
    pub const fn val_ty(&self) -> Option<TypeId> {
        self.storage.val_ty()
    }

    /// Whether this collection is backed by a Tier-1 flat TypedArray hash table.
    #[inline]
    #[must_use]
    pub const fn is_tier1(&self) -> bool {
        self.storage.is_tier1()
    }

    /// Whether this collection is a set (`JsSet` or `Tier1Set`).
    #[inline]
    #[must_use]
    pub const fn is_set(&self) -> bool {
        self.storage.is_set()
    }

    /// Whether direct values are stored unboxed in a Tier-2 `JsMap` without `[v]` slot wrappers.
    #[inline]
    #[must_use]
    pub const fn unboxed_values(&self) -> bool {
        self.storage.unboxed_values()
    }

    /// Whether Tier-2 `JsMap` entries store `[v, orig_k]` to preserve owned key identity/capacity.
    #[inline]
    #[must_use]
    pub const fn preserve_key(&self) -> bool {
        self.storage.preserve_key()
    }

    /// Whether this is an ordered `BTreeMap` with `&str`/`String` keys (must stay in `Bytes`).
    #[inline]
    #[must_use]
    pub const fn is_btree_str(&self) -> bool {
        self.storage.is_btree_str()
    }

    /// Tier-1 flat TypedArray layout (`Tier1Set` reports [`Tier1ValKind::None`]), or `None` for
    /// Tier-2 JS `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_layout(&self) -> Option<Tier1Layout> {
        self.storage.tier1_layout()
    }

    /// Tier-1 key column kind and `key_is_bool` flag, or `None` for Tier-2 JS `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_key(&self) -> Option<(Tier1KeyKind, bool)> {
        self.storage.tier1_key()
    }

    /// Tier-1 value column kind (`Tier1ValKind::None` for `Tier1Set`), or `None` for Tier-2 JS
    /// `Map`/`Set`.
    #[inline]
    #[must_use]
    pub const fn tier1_val(&self) -> Option<Tier1ValKind> {
        self.storage.tier1_val()
    }
}

/// Backing array / mask projection of a Tier-1 flat TypedArray hash table (`m.c`, `m.k`, `m.v`, `m.m`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Tier1ArrayField {
    Ctrl,
    Keys,
    Vals,
    Mask,
}

/// Key operands and logical key-encoding strategy for a [`NativeMapOp`].
///
/// Physical JS extraction (e.g. `NativeString` vs `BaselineString`, `HostUtf16` vs `Bytes` vs
/// `FatSlice`) is resolved in Phase C against the final `HeapPlan` and `StrWireRepr`.
///
/// # Compile-time invariants
///
/// [`Self::PackedPair`] always carries both `first` and `second` operands (omitting `second` is a
/// compile error):
///
/// ```compile_fail,E0063
/// use mires_jir_ssa::repr::{NativeMapKey, ValueId};
///
/// let _ = NativeMapKey::PackedPair {
///     first: ValueId(0),
///     a_bits: 16,
///     b_bits: 16,
///     a_bool: false,
///     b_bool: false,
/// };
/// ```
///
/// Non-owned scalar/slice keys cannot attach `preserve_orig` (only owned heap keys carry
/// `preserve_orig`):
///
/// ```compile_fail,E0559
/// use mires_jir_ssa::repr::{NativeMapKey, ValueId};
///
/// let _ = NativeMapKey::Direct {
///     val: ValueId(0),
///     is_bool: false,
///     preserve_orig: Some(ValueId(0)),
/// };
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeMapKey {
    /// Direct primitive scalar (`i8..i32`, `u8..u32`, `usize`, `isize`, `char`, `bool`).
    Direct { val: ValueId, is_bool: bool },
    /// Bijectively packed 2-tuple of scalar integers/`char`/`bool` (`<= 52` bits), passed as
    /// two already-extracted scalar SSA values `(first, second)`.
    PackedPair {
        first: ValueId,
        second: ValueId,
        a_bits: u8,
        b_bits: u8,
        a_bool: bool,
        b_bool: bool,
    },
    /// Borrowed `&str` value (resolved in Phase C against `StrWireRepr`).
    StrRef { val: ValueId },
    /// Owned `String` or `&String` value (resolved in Phase C against `native_string_enabled` /
    /// `native_vec_enabled` / `StrWireRepr`).
    OwnedString {
        val: ValueId,
        /// Original owned `String` stored into `[v, orig_k]` when [`NativeMapMeta::preserve_key`]
        /// is true.
        preserve_orig: Option<ValueId>,
    },
    /// Borrowed `&[u16]` slice value.
    U16SliceRef { val: ValueId },
    /// Owned `Vec<u16>` or `&Vec<u16>` value.
    OwnedU16Vec {
        val: ValueId,
        /// Original owned `Vec<u16>` stored into `[v, orig_k]` when [`NativeMapMeta::preserve_key`]
        /// is true.
        preserve_orig: Option<ValueId>,
    },
    /// Borrowed `&[u8]` slice value.
    U8SliceRef { val: ValueId },
    /// Owned `Vec<u8>` or `&Vec<u8>` value.
    OwnedU8Vec {
        val: ValueId,
        /// Original owned `Vec<u8>` stored into `[v, orig_k]` when [`NativeMapMeta::preserve_key`]
        /// is true.
        preserve_orig: Option<ValueId>,
    },
}

impl NativeMapKey {
    /// Original owned key operand preserved in `[v, orig_k]` when [`NativeMapMeta::preserve_key`]
    /// is true, or `None` when not preserved (and always `None` for non-owned key variants).
    #[inline]
    #[must_use]
    pub const fn preserve_orig(&self) -> Option<ValueId> {
        match *self {
            Self::OwnedString { preserve_orig, .. }
            | Self::OwnedU16Vec { preserve_orig, .. }
            | Self::OwnedU8Vec { preserve_orig, .. } => preserve_orig,
            Self::Direct { .. }
            | Self::PackedPair { .. }
            | Self::StrRef { .. }
            | Self::U16SliceRef { .. }
            | Self::U8SliceRef { .. } => None,
        }
    }

    /// Primary key operand (`val` for single-operand variants, `first` for [`Self::PackedPair`]).
    #[inline]
    #[must_use]
    pub const fn primary_val(&self) -> ValueId {
        match *self {
            Self::Direct { val, .. }
            | Self::StrRef { val }
            | Self::OwnedString { val, .. }
            | Self::U16SliceRef { val }
            | Self::OwnedU16Vec { val, .. }
            | Self::U8SliceRef { val }
            | Self::OwnedU8Vec { val, .. } => val,
            Self::PackedPair { first, .. } => first,
        }
    }

    /// Whether lowering this key reads heap or slice memory (`StrRef`, `OwnedString`,
    /// `U16SliceRef`, `OwnedU16Vec`, `U8SliceRef`, `OwnedU8Vec`), as opposed to pure scalar keys
    /// (`Direct`, `PackedPair`).
    #[inline]
    #[must_use]
    pub const fn reads_memory(&self) -> bool {
        !matches!(self, Self::Direct { .. } | Self::PackedPair { .. })
    }

    /// Invokes `f` with every [`ValueId`] operand read by this key, in operand order.
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match *self {
            Self::Direct { val, .. }
            | Self::StrRef { val }
            | Self::U16SliceRef { val }
            | Self::U8SliceRef { val } => f(val),
            Self::PackedPair { first, second, .. } => {
                f(first);
                f(second);
            }
            Self::OwnedString { val, preserve_orig }
            | Self::OwnedU16Vec { val, preserve_orig }
            | Self::OwnedU8Vec { val, preserve_orig } => {
                f(val);
                if let Some(orig) = preserve_orig {
                    f(orig);
                }
            }
        }
    }

    /// Mutably visits every [`ValueId`] operand read by this key, in operand order.
    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::Direct { val, .. }
            | Self::StrRef { val }
            | Self::U16SliceRef { val }
            | Self::U8SliceRef { val } => f(val),
            Self::PackedPair { first, second, .. } => {
                f(first);
                f(second);
            }
            Self::OwnedString { val, preserve_orig }
            | Self::OwnedU16Vec { val, preserve_orig }
            | Self::OwnedU8Vec { val, preserve_orig } => {
                f(val);
                if let Some(orig) = preserve_orig.as_mut() {
                    f(orig);
                }
            }
        }
    }
}

/// Concrete action performed by [`super::OpKind::NativeMap`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum NativeMapAction {
    /// Allocate an empty map/set.
    New,
    /// Allocate a map/set with initial capacity `cap`.
    WithCapacity { cap: ValueId },
    /// Element count (`usize`).
    Len { map: ValueId },
    /// Empty check (`bool`).
    IsEmpty { map: ValueId },
    /// Key membership check (`bool`).
    Has { map: ValueId, key: NativeMapKey },
    /// Lookup probe returning an opaque `Carrier::NativeMap` slot/entry token.
    Probe { map: ValueId, key: NativeMapKey },
    /// Hit test on a [`Self::Probe`] token (`bool`). Pure, reads no heap.
    SlotIsHit { slot: ValueId },
    /// Read stored value `V` from a proven-hit [`Self::Probe`] token.
    SlotReadVal { map: ValueId, slot: ValueId },
    /// Borrow `&V` or `&mut V` from a proven-hit [`Self::Probe`] token.
    SlotReadRef {
        map: ValueId,
        slot: ValueId,
        mutable: bool,
    },
    /// Overwrite stored value `V` in an existing hit slot without rehashing.
    SlotWriteVal {
        map: ValueId,
        slot: ValueId,
        val: ValueId,
    },
    /// Project a Tier-1 backing field (`m.c`, `m.k`, `m.v`, `m.m`), LICM-hoistable in read-only loops.
    Tier1Field {
        map: ValueId,
        field: Tier1ArrayField,
    },
    /// Insert/overwrite `(key, val)`; returns `Option<V>` when `op.result.is_some()`, or void fast path when `None`.
    Insert {
        map: ValueId,
        key: NativeMapKey,
        val: ValueId,
    },
    /// Set insert `key`; returns `bool` when `op.result.is_some()`, or void fast path when `None`.
    SetInsert { map: ValueId, key: NativeMapKey },
    /// Remove `key`; returns `Option<V>`/`bool` when `op.result.is_some()`, or void fast path when `None`.
    Remove { map: ValueId, key: NativeMapKey },
    /// Remove all entries (only emitted when element drops are trivially nonthrowing).
    Clear { map: ValueId },
    /// Reserve `additional` slots.
    Reserve { map: ValueId, additional: ValueId },
}

impl NativeMapAction {
    #[inline]
    pub const fn produces_value(&self) -> Option<bool> {
        match self {
            Self::New
            | Self::WithCapacity { .. }
            | Self::Len { .. }
            | Self::IsEmpty { .. }
            | Self::Has { .. }
            | Self::Probe { .. }
            | Self::SlotIsHit { .. }
            | Self::SlotReadVal { .. }
            | Self::SlotReadRef { .. }
            | Self::Tier1Field { .. } => Some(true),
            Self::SlotWriteVal { .. } | Self::Clear { .. } | Self::Reserve { .. } => Some(false),
            Self::Insert { .. } | Self::SetInsert { .. } | Self::Remove { .. } => None,
        }
    }

    #[inline]
    pub const fn is_pure_no_heap(&self) -> bool {
        matches!(self, Self::SlotIsHit { .. })
    }

    #[inline]
    pub const fn is_alloc(&self) -> bool {
        matches!(self, Self::New | Self::WithCapacity { .. })
    }

    #[inline]
    pub const fn is_read_only(&self) -> bool {
        matches!(
            self,
            Self::Len { .. }
                | Self::IsEmpty { .. }
                | Self::Has { .. }
                | Self::Probe { .. }
                | Self::SlotIsHit { .. }
                | Self::SlotReadVal { .. }
                | Self::SlotReadRef { .. }
                | Self::Tier1Field { .. }
        )
    }

    #[inline]
    pub const fn is_mutating(&self) -> bool {
        matches!(
            self,
            Self::SlotWriteVal { .. }
                | Self::Insert { .. }
                | Self::SetInsert { .. }
                | Self::Remove { .. }
                | Self::Clear { .. }
                | Self::Reserve { .. }
        )
    }

    #[inline]
    pub const fn may_rehash_or_remove(&self) -> bool {
        matches!(
            self,
            Self::Insert { .. }
                | Self::SetInsert { .. }
                | Self::Remove { .. }
                | Self::Clear { .. }
                | Self::Reserve { .. }
        )
    }

    #[inline]
    pub const fn map_operand(&self) -> Option<ValueId> {
        match *self {
            Self::New | Self::WithCapacity { .. } | Self::SlotIsHit { .. } => None,
            Self::Len { map }
            | Self::IsEmpty { map }
            | Self::Has { map, .. }
            | Self::Probe { map, .. }
            | Self::SlotReadVal { map, .. }
            | Self::SlotReadRef { map, .. }
            | Self::SlotWriteVal { map, .. }
            | Self::Tier1Field { map, .. }
            | Self::Insert { map, .. }
            | Self::SetInsert { map, .. }
            | Self::Remove { map, .. }
            | Self::Clear { map }
            | Self::Reserve { map, .. } => Some(map),
        }
    }

    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::New => {}
            Self::WithCapacity { cap } => f(*cap),
            Self::Len { map }
            | Self::IsEmpty { map }
            | Self::Tier1Field { map, .. }
            | Self::Clear { map } => f(*map),
            Self::SlotIsHit { slot } => f(*slot),
            Self::Has { map, key }
            | Self::Probe { map, key }
            | Self::SetInsert { map, key }
            | Self::Remove { map, key } => {
                f(*map);
                key.for_each_use(f);
            }
            Self::SlotReadVal { map, slot } | Self::SlotReadRef { map, slot, .. } => {
                f(*map);
                f(*slot);
            }
            Self::SlotWriteVal { map, slot, val } => {
                f(*map);
                f(*slot);
                f(*val);
            }
            Self::Insert { map, key, val } => {
                f(*map);
                key.for_each_use(&mut f);
                f(*val);
            }
            Self::Reserve { map, additional } => {
                f(*map);
                f(*additional);
            }
        }
    }

    #[inline]
    pub fn visit_values_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Self::New => {}
            Self::WithCapacity { cap } => f(cap),
            Self::Len { map }
            | Self::IsEmpty { map }
            | Self::Tier1Field { map, .. }
            | Self::Clear { map } => f(map),
            Self::SlotIsHit { slot } => f(slot),
            Self::Has { map, key }
            | Self::Probe { map, key }
            | Self::SetInsert { map, key }
            | Self::Remove { map, key } => {
                f(map);
                key.visit_values_mut(f);
            }
            Self::SlotReadVal { map, slot } | Self::SlotReadRef { map, slot, .. } => {
                f(map);
                f(slot);
            }
            Self::SlotWriteVal { map, slot, val } => {
                f(map);
                f(slot);
                f(val);
            }
            Self::Insert { map, key, val } => {
                f(map);
                key.visit_values_mut(&mut f);
                f(val);
            }
            Self::Reserve { map, additional } => {
                f(map);
                f(additional);
            }
        }
    }
}

/// Payload of [`super::OpKind::NativeMap`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct NativeMapOp {
    pub meta: NativeMapMeta,
    pub action: NativeMapAction,
}

impl NativeMapOp {
    #[inline]
    pub const fn may_abort(&self) -> bool {
        self.meta.checks_hash_capacity
            && matches!(
                self.action,
                NativeMapAction::WithCapacity { .. } | NativeMapAction::Reserve { .. }
            )
    }
}
