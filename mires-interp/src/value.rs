//! The abstract values both interpreters compute with.
//!
//! Values are Rust values, not JavaScript ones: an integer knows its width and signedness, an
//! aggregate its type and active variant, a pointer the heap location it names. Nothing here
//! says how a value is spelled in JavaScript; that is the carrier's business.

use std::fmt;

use mires_object::index_vec::Idx;
use mires_object::jir::interns::StrId;
use mires_object::jir::semantic::TypeId;
pub use mires_object::jir::types::{IntRange, IntWidth};

/// A heap object: an index into the interpreter's [`super::heap::Heap`].
///
/// Intentionally does not implement `Default` so dangling sentinel heap IDs are unrepresentable:
///
/// ```compile_fail
/// let _dangling: mires_interp::HeapId = Default::default();
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HeapId(pub u32);

impl Idx for HeapId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("HeapId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// One step down into an aggregate: a field of a struct, tuple, or enum payload, or an element of
/// an array.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Step {
    Field(u32),
    Index(u64),
}

/// A place: a heap object and the path of steps into it.
///
/// Intentionally does not implement `Default` so dangling locations are unrepresentable:
///
/// ```compile_fail
/// let _dangling: mires_interp::Location = Default::default();
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Location {
    pub heap: HeapId,
    pub path: Vec<Step>,
}

impl Location {
    pub fn root(heap: HeapId) -> Self {
        Self {
            heap,
            path: Vec::new(),
        }
    }

    pub fn child(&self, step: Step) -> Self {
        let mut path = self.path.clone();
        path.push(step);
        Self {
            heap: self.heap,
            path,
        }
    }
}

/// A typed IEEE-754 floating-point value (`f32` or `f64`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FloatVal {
    F32(f32),
    F64(f64),
}

impl FloatVal {
    /// Constructs a [`FloatVal`] from a `f64` rounded to `bits` (`32` or `64`).
    pub fn from_bits(value: f64, bits: u32) -> Option<Self> {
        match bits {
            32 => Some(Self::F32(value as f32)),
            64 => Some(Self::F64(value)),
            _ => None,
        }
    }

    /// Bit width (`32` or `64`).
    pub const fn bits(self) -> u32 {
        match self {
            Self::F32(_) => 32,
            Self::F64(_) => 64,
        }
    }

    /// Whether this floating-point value is `NaN`.
    pub fn is_nan(self) -> bool {
        match self {
            Self::F32(v) => v.is_nan(),
            Self::F64(v) => v.is_nan(),
        }
    }

    /// Widens the value to `f64`.
    pub fn as_f64(self) -> f64 {
        match self {
            Self::F32(v) => f64::from(v),
            Self::F64(v) => v,
        }
    }

    /// Converts this typed float into a [`Value`].
    pub const fn to_value(self) -> Value {
        Value::Float(self)
    }
}

impl std::ops::Neg for FloatVal {
    type Output = Self;

    fn neg(self) -> Self {
        match self {
            Self::F32(v) => Self::F32(-v),
            Self::F64(v) => Self::F64(-v),
        }
    }
}

/// Why an abstract value is opaque to the interpreter.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum OpaqueKind {
    /// A zero-sized function item (`TypeKind::FnDef`).
    FnItem,
    /// A pointer or slice argument whose pointee could not be read at snapshot time.
    UnreadablePointee,
    /// An implicit `#[track_caller]` location argument.
    CallerLocation,
    /// A canonicalized `f32::NAN` produced by [`super::Canon`].
    Nan32,
    /// A canonicalized `f64::NAN` produced by [`super::Canon`].
    Nan64,
}

impl OpaqueKind {
    /// Stable human-readable tag for this opaque value kind.
    pub const fn label(self) -> &'static str {
        match self {
            Self::FnItem => "function item value",
            Self::UnreadablePointee => "unreadable pointee",
            Self::CallerLocation => "caller location",
            Self::Nan32 => "NaN32",
            Self::Nan64 => "NaN64",
        }
    }
}

impl fmt::Display for OpaqueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One storage cell on the abstract heap: either uninitialized or holding an initialized
/// [`Value`].
#[derive(Clone, Debug, PartialEq)]
pub enum StorageCell {
    Uninit,
    Init(Value),
}

impl StorageCell {
    /// Wraps `value` in a [`StorageCell`], normalizing [`Value::Undef`] to [`Self::Uninit`].
    pub fn from_value(value: Value) -> Self {
        match value {
            Value::Undef => Self::Uninit,
            other => Self::Init(other),
        }
    }

    /// Converts this cell back into a [`Value`] (yielding [`Value::Undef`] when uninitialized).
    pub fn into_value(self) -> Value {
        match self {
            Self::Uninit => Value::Undef,
            Self::Init(value) => value,
        }
    }

    /// Borrows the initialized value, or returns `None` when uninitialized.
    pub fn as_init(&self) -> Option<&Value> {
        match self {
            Self::Uninit => None,
            Self::Init(value) => Some(value),
        }
    }

    /// Mutably borrows the initialized value, or returns `None` when uninitialized.
    pub fn as_init_mut(&mut self) -> Option<&mut Value> {
        match self {
            Self::Uninit => None,
            Self::Init(value) => Some(value),
        }
    }

    /// Whether this cell is currently uninitialized.
    pub fn is_uninit(&self) -> bool {
        matches!(self, Self::Uninit)
    }
}

/// An abstract value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Storage that was never written (a fresh local or cell).
    Undef,
    Unit,
    Bool(bool),
    /// An integer of the given width and signedness, held sign- or zero-extended in `value` so
    /// equal integers compare equal.
    Int {
        value: i128,
        width: IntWidth,
        signed: bool,
    },
    /// An IEEE-754 `f32` or `f64` value.
    Float(FloatVal),
    Char(char),
    /// A `&str`: the text itself (string data is immutable and has no identity worth keeping).
    Str(String),
    /// A struct, tuple, array, closure environment, or enum value. `variant` is `0` for a
    /// non-enum; `fields` are the fields of the active variant (or the elements of an array).
    Aggregate {
        ty: TypeId,
        variant: u32,
        fields: Vec<Value>,
    },
    /// A reference or raw pointer to one place.
    Ptr(Location),
    /// A slice reference or raw slice pointer: `len` elements of the array at `buf` starting at
    /// element `off`.
    Slice {
        buf: Location,
        off: u64,
        len: u64,
    },
    /// A `dyn Trait` fat pointer: data pointer location and vtable symbol (`{ $p, $m }`).
    Dyn {
        data: Location,
        vtable: StrId,
    },
    /// A function value by its link name (a function item, function pointer, or closure that
    /// erases to one).
    Fn(StrId),
    /// A value the interpreter cannot inspect, tagged with a typed [`OpaqueKind`].
    Opaque(OpaqueKind),
}

impl Value {
    /// An integer of type `(signed, width)` from raw bits, normalized (sign-extended when signed,
    /// zero-extended otherwise).
    pub fn from_int(bits_value: u128, width: IntWidth, signed: bool) -> Self {
        Self::Int {
            value: width.normalize(bits_value as i128, signed),
            width,
            signed,
        }
    }

    /// The `usize` of the interpreter's target: 32 bits (`wasm32-unknown-unknown`).
    pub fn usize(value: u64) -> Self {
        Self::from_int(u128::from(value), IntWidth::W32, false)
    }

    /// Constructs a floating-point [`Value`] from a typed [`FloatVal`].
    pub const fn from_float(value: FloatVal) -> Self {
        Self::Float(value)
    }

    /// Constructs an opaque [`Value`] with a typed [`OpaqueKind`].
    pub const fn opaque(kind: OpaqueKind) -> Self {
        Self::Opaque(kind)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i128> {
        match self {
            Self::Int { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Returns the validated [`IntWidth`] of an integer value.
    pub fn int_width(&self) -> Option<IntWidth> {
        match self {
            Self::Int { width, .. } => Some(*width),
            _ => None,
        }
    }

    /// Extracts a typed [`FloatVal`] when this value is an `f32` or `f64`.
    pub fn as_float(&self) -> Option<FloatVal> {
        match self {
            Self::Float(float) => Some(*float),
            _ => None,
        }
    }

    /// The raw unsigned bit pattern of an integer, `bool`, or `char`, as MIR's `SwitchInt`
    /// carries case values.
    pub fn as_switch_bits(&self) -> Option<u128> {
        match self {
            Self::Int { value, width, .. } => Some(width.truncate(*value as u128)),
            Self::Bool(b) => Some(u128::from(*b)),
            Self::Char(c) => Some(u128::from(u32::from(*c))),
            _ => None,
        }
    }

    pub fn is_aggregate(&self) -> bool {
        matches!(self, Self::Aggregate { .. })
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undef => f.write_str("undef"),
            Self::Unit => f.write_str("()"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int {
                value,
                width,
                signed,
            } => {
                let bits = width.bits();
                if !*signed && *width == IntWidth::W128 {
                    write!(f, "{}u{bits}", *value as u128)
                } else {
                    write!(f, "{value}{}{bits}", if *signed { "i" } else { "u" })
                }
            }
            Self::Float(FloatVal::F32(value)) => write!(f, "{value}f32"),
            Self::Float(FloatVal::F64(value)) => write!(f, "{value}f64"),
            Self::Char(c) => write!(f, "{c:?}"),
            Self::Str(s) => write!(f, "{s:?}"),
            Self::Aggregate {
                variant, fields, ..
            } => {
                write!(f, "#{variant}(")?;
                for (index, field) in fields.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{field}")?;
                }
                f.write_str(")")
            }
            Self::Ptr(location) => write!(f, "&{location:?}"),
            Self::Slice { buf, off, len } => write!(f, "&{buf:?}[{off}..{}]", off + len),
            Self::Dyn { data, vtable } => write!(f, "&dyn({data:?}, vt#{})", vtable.0),
            Self::Fn(name) => write!(f, "fn#{}", name.0),
            Self::Opaque(why) => write!(f, "opaque({why})"),
        }
    }
}
