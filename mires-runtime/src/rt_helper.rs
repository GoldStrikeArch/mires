//! Canonical single-source typed registry for `__rt.*` runtime helpers and ES6 `Math.*`
//! intrinsics.
//!
//! This module partitions runtime symbols into two disjoint typed namespaces:
//!
//! * [`ShimHelper`] — every canonical `globalThis.__rt.<name>` helper or table defined in
//!   `runtime/shim.js`, carrying its [`EffectMask`], representation-opacity bit, and JS call arity
//!   range (`None` for non-callable tables/constants). Verified 1:1 against `runtime/shim.js` by
//!   unit tests (existence, reverse coverage of all public helpers, and exact max formal-parameter
//!   arity).
//! * [`MathHelper`] — the 15 `__mires_math_*` strictly pure ES6 `Math.<method>` intrinsics.
//!
//! [`RtSymbol`] wraps the two namespaces algebraically.

use std::fmt;
use std::ops::{BitOr, RangeInclusive};

/// Compact bitmask of observable runtime effects for a canonical runtime symbol.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EffectMask(u8);

impl EffectMask {
    /// Zero observable side effects: depends solely on scalar/value arguments, neither reads nor
    /// writes heap state, never allocates, never throws, and never diverges.
    pub const PURE: Self = Self(0);
    /// May read heap or runtime-tracked metadata tables.
    pub const READS_HEAP: Self = Self(1 << 0);
    /// May mutate heap or runtime-tracked metadata tables.
    pub const WRITES_HEAP: Self = Self(1 << 1);
    /// May allocate a JavaScript object, array, TypedArray, string, or heap block.
    pub const ALLOCATES: Self = Self(1 << 2);
    /// May raise a catchable JavaScript exception (other than an uncatchable `AbortError`),
    /// or invoke an arbitrary host/caller-supplied/Proxy callback that may throw.
    pub const MAY_THROW: Self = Self(1 << 3);
    /// May abort execution via an uncatchable `AbortError` (`__rt.abort_error` / `__rt.js_abort`)
    /// or otherwise fail to return normally.
    pub const DIVERGES: Self = Self(1 << 4);

    /// Returns the union of two effect masks (usable in `const` contexts).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` iff `self` includes every bit set in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` iff the helper has zero observable side effects (`Self::PURE`).
    #[must_use]
    pub const fn is_pure(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` iff the helper may throw a catchable JavaScript exception.
    #[must_use]
    pub const fn may_throw(self) -> bool {
        (self.0 & Self::MAY_THROW.0) != 0
    }

    /// Returns `true` iff the helper may mutate heap or runtime-tracked state.
    #[must_use]
    pub const fn writes_heap(self) -> bool {
        (self.0 & Self::WRITES_HEAP.0) != 0
    }

    /// Returns `true` iff the helper may read heap or runtime-tracked state.
    #[must_use]
    pub const fn reads_heap(self) -> bool {
        (self.0 & Self::READS_HEAP.0) != 0
    }

    /// Returns `true` iff the helper may allocate.
    #[must_use]
    pub const fn allocates(self) -> bool {
        (self.0 & Self::ALLOCATES.0) != 0
    }

    /// Returns `true` iff the helper may abort or diverge.
    #[must_use]
    pub const fn diverges(self) -> bool {
        (self.0 & Self::DIVERGES.0) != 0
    }
}

impl BitOr for EffectMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

// Concise effect-mask presets shared by the `define_runtime_registry!` table below.
const PURE: EffectMask = EffectMask::PURE;
const READ: EffectMask = EffectMask::READS_HEAP;
const WRITE: EffectMask = EffectMask::WRITES_HEAP;
const ALLOC: EffectMask = EffectMask::ALLOCATES;
const THROW: EffectMask = EffectMask::MAY_THROW;
const DIVERGE: EffectMask = EffectMask::DIVERGES;

const READ_ALLOC: EffectMask = READ.union(ALLOC);
const READ_DIVERGE: EffectMask = READ.union(DIVERGE);
const READ_WRITE: EffectMask = READ.union(WRITE);
const READ_WRITE_ALLOC: EffectMask = READ.union(WRITE).union(ALLOC);
const READ_WRITE_DIVERGE: EffectMask = READ.union(WRITE).union(DIVERGE);
const READ_ALLOC_DIVERGE: EffectMask = READ.union(ALLOC).union(DIVERGE);
const READ_WRITE_ALLOC_DIVERGE: EffectMask = READ.union(WRITE).union(ALLOC).union(DIVERGE);
const WRITE_ALLOC: EffectMask = WRITE.union(ALLOC);
const WRITE_DIVERGE: EffectMask = WRITE.union(DIVERGE);
const WRITE_ALLOC_DIVERGE: EffectMask = WRITE.union(ALLOC).union(DIVERGE);

const READ_THROW: EffectMask = READ.union(THROW);
const WRITE_THROW: EffectMask = WRITE.union(THROW);
const ALLOC_THROW: EffectMask = ALLOC.union(THROW);
const ALLOC_THROW_DIVERGE: EffectMask = ALLOC.union(THROW).union(DIVERGE);
const READ_ALLOC_THROW: EffectMask = READ.union(ALLOC).union(THROW);
const READ_WRITE_THROW: EffectMask = READ.union(WRITE).union(THROW);
const WRITE_ALLOC_THROW: EffectMask = WRITE.union(ALLOC).union(THROW);
const READ_WRITE_ALLOC_THROW: EffectMask = READ.union(WRITE).union(ALLOC).union(THROW);

/// Helper macro for declaring callable `ShimHelper` arity ranges concisely.
macro_rules! arity {
    (none) => {
        None
    };
    ($n:literal) => {
        Some($n..=$n)
    };
    ($min:literal ..= $max:literal) => {
        Some($min..=$max)
    };
}

macro_rules! define_runtime_registry {
    (
        shim {
            $( $s_var:ident => ($s_name:literal, $s_eff:expr, $s_opq:expr, $s_arity:expr) ),* $(,)?
        }
        math {
            $( $m_var:ident => ($m_name:literal, $m_es:literal, $m_arity:expr) ),* $(,)?
        }
    ) => {
        /// Canonical identity of a `globalThis.__rt.<name>` helper or table defined in
        /// `runtime/shim.js`.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum ShimHelper {
            $( $s_var, )*
        }

        impl ShimHelper {
            /// Every canonical [`ShimHelper`] variant in declaration order.
            pub const ALL: &'static [Self] = &[$( Self::$s_var, )*];

            /// The JavaScript member name under `__rt.<name>`.
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    $( Self::$s_var => $s_name, )*
                }
            }

            /// Alias for [`Self::js_name`].
            #[must_use]
            pub const fn name(self) -> &'static str {
                self.js_name()
            }

            /// Decodes a `runtime/shim.js` member name into its canonical [`ShimHelper`] variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name {
                    $( $s_name => Self::$s_var, )*
                    _ => return None,
                })
            }

            /// Returns the canonical [`EffectMask`] describing this helper's observable effects.
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                match self {
                    $( Self::$s_var => $s_eff, )*
                }
            }

            /// Returns `true` iff this helper is representation-opaque for enum/newtype
            /// specialization (never inspects `.TAG` or struct field names and never exposes Rust
            /// values across the JS host boundary).
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                match self {
                    $( Self::$s_var => $s_opq, )*
                }
            }

            /// Inclusive `(min..=max)` JavaScript call arity range, or `None` for non-callable
            /// runtime tables/constants (`_boxes`, `_blocks`, `_bc_*`, `_pod_dv`, etc.).
            #[must_use]
            pub const fn arity(self) -> Option<RangeInclusive<u8>> {
                match self {
                    $( Self::$s_var => $s_arity, )*
                }
            }

            /// Returns `true` iff this shim member is callable as a JavaScript function.
            #[must_use]
            pub const fn is_callable(self) -> bool {
                self.arity().is_some()
            }
        }

        impl fmt::Display for ShimHelper {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.js_name())
            }
        }

        /// Strictly pure ES6 `Math.<method>` intrinsic (`__mires_math_*`).
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum MathHelper {
            $( $m_var, )*
        }

        impl MathHelper {
            /// All 15 canonical [`MathHelper`] variants in declaration order.
            pub const ALL: &'static [Self] = &[$( Self::$m_var, )*];

            /// The sysroot `extern "C"` symbol name (e.g. `"__mires_math_tan"`).
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    $( Self::$m_var => $m_name, )*
                }
            }

            /// Alias for [`Self::js_name`].
            #[must_use]
            pub const fn name(self) -> &'static str {
                self.js_name()
            }

            /// The corresponding ES6 `Math.<method>` property name (e.g. `"tan"`, `"atan2"`).
            #[must_use]
            pub const fn es_method(self) -> &'static str {
                match self {
                    $( Self::$m_var => $m_es, )*
                }
            }

            /// Decodes a `__mires_math_*` symbol name into its canonical [`MathHelper`] variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name {
                    $( $m_name => Self::$m_var, )*
                    _ => return None,
                })
            }

            /// All ES6 `Math.*` helpers are strictly [`EffectMask::PURE`].
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                EffectMask::PURE
            }

            /// All ES6 `Math.*` helpers take/return scalar floats and are representation-opaque.
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                true
            }

            /// Inclusive `(min..=max)` argument count for `Math.<method>`.
            #[must_use]
            pub const fn arity(self) -> RangeInclusive<u8> {
                match self {
                    $( Self::$m_var => $m_arity, )*
                }
            }
        }

        impl fmt::Display for MathHelper {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.js_name())
            }
        }

        /// Partitioned algebraic union of all canonical runtime symbols:
        /// [`ShimHelper`] (`runtime/shim.js`) and [`MathHelper`] (ES6 `Math.*` intrinsics).
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum RtSymbol {
            /// A canonical member defined in `runtime/shim.js`.
            Shim(ShimHelper),
            /// A strictly pure ES6 `Math.*` intrinsic (`__mires_math_*`).
            Math(MathHelper),
        }

        impl RtSymbol {
            /// Decodes any canonical runtime symbol name into its partitioned [`RtSymbol`].
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                if let Some(shim) = ShimHelper::from_name(name) {
                    return Some(Self::Shim(shim));
                }
                MathHelper::from_name(name).map(Self::Math)
            }

            /// The canonical symbol or `__rt.<name>` identifier.
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    Self::Shim(h) => h.js_name(),
                    Self::Math(m) => m.js_name(),
                }
            }

            /// Alias for [`Self::js_name`].
            #[must_use]
            pub const fn name(self) -> &'static str {
                self.js_name()
            }

            /// Returns the canonical [`EffectMask`] describing this symbol's observable effects.
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                match self {
                    Self::Shim(h) => h.effects(),
                    Self::Math(m) => m.effects(),
                }
            }

            /// Returns `true` iff this symbol is representation-opaque for enum/newtype
            /// specialization.
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                match self {
                    Self::Shim(h) => h.is_repr_opaque(),
                    Self::Math(m) => m.is_repr_opaque(),
                }
            }

            /// Returns `true` iff this symbol lives in `runtime/shim.js`.
            #[must_use]
            pub const fn is_shim_member(self) -> bool {
                matches!(self, Self::Shim(_))
            }

            /// Returns `true` iff this symbol represents a callable runtime operation.
            #[must_use]
            pub const fn is_callable(self) -> bool {
                match self {
                    Self::Shim(h) => h.is_callable(),
                    Self::Math(_) => true,
                }
            }

            /// Extracts the [`ShimHelper`] if this symbol is backed by `runtime/shim.js`.
            #[must_use]
            pub const fn as_shim(self) -> Option<ShimHelper> {
                match self {
                    Self::Shim(h) => Some(h),
                    Self::Math(_) => None,
                }
            }

            /// Extracts the [`MathHelper`] if this symbol is an ES6 `Math.*` intrinsic.
            #[must_use]
            pub const fn as_math(self) -> Option<MathHelper> {
                match self {
                    Self::Math(m) => Some(m),
                    Self::Shim(_) => None,
                }
            }

            /// Returns the call arity range when statically known (`Some` for callable
            /// [`ShimHelper`]s and [`MathHelper`]s; `None` for non-callable tables).
            #[must_use]
            pub const fn arity(self) -> Option<RangeInclusive<u8>> {
                match self {
                    Self::Shim(h) => h.arity(),
                    Self::Math(m) => Some(m.arity()),
                }
            }
        }

        impl From<ShimHelper> for RtSymbol {
            fn from(value: ShimHelper) -> Self {
                Self::Shim(value)
            }
        }

        impl From<MathHelper> for RtSymbol {
            fn from(value: MathHelper) -> Self {
                Self::Math(value)
            }
        }

        impl fmt::Display for RtSymbol {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.js_name())
            }
        }
    };
}

define_runtime_registry! {
    shim {
        // -----------------------------------------------------------------------------------------
        // Core allocator, uncatchable abort, and unwinding helpers
        // -----------------------------------------------------------------------------------------
        Alloc => ("alloc", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        AllocRawU8 => ("alloc_raw_u8", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        AllocRawU8Zeroed => ("alloc_raw_u8_zeroed", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        Dealloc => ("dealloc", READ_WRITE_DIVERGE, true, arity!(3)),
        Realloc => ("realloc", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        AllocZeroed => ("alloc_zeroed", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        AllocError => ("alloc_error", DIVERGE, true, arity!(2)),
        AbortError => ("abort_error", WRITE_ALLOC, true, arity!(1)),
        JsAbort => ("js_abort", WRITE_DIVERGE, true, arity!(1)),
        IsAbort => ("is_abort", READ, false, arity!(1)),
        IsPanic => ("is_panic", READ, false, arity!(1)),
        UnwindEnter => ("unwind_enter", READ_WRITE, false, arity!(1)),
        UnwindExit => ("unwind_exit", READ_WRITE, false, arity!(1)),
        JsUnwindDepth => ("js_unwind_depth", READ, false, arity!(0)),
        JsSetUnwindDepth => ("js_set_unwind_depth", WRITE, false, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Memory, byte-buffer, array-repeat, and slot-box helpers
        // -----------------------------------------------------------------------------------------
        Copy => ("copy", READ_WRITE_DIVERGE, true, arity!(3..=6)),
        CopyNonoverlapping => ("copy_nonoverlapping", READ_WRITE_DIVERGE, true, arity!(3..=6)),
        WriteBytes => ("write_bytes", WRITE_DIVERGE, true, arity!(3..=5)),
        CompareBytes => ("compare_bytes", READ_DIVERGE, true, arity!(3)),
        // -----------------------------------------------------------------------------------------
        // Float formatting, parsing, and exponent libm helpers
        // -----------------------------------------------------------------------------------------
        Scalbn => ("scalbn", PURE, false, arity!(2)),
        Scalbnf => ("scalbnf", PURE, false, arity!(2)),
        Ilogb => ("ilogb", PURE, false, arity!(1)),
        Ilogbf => ("ilogbf", PURE, false, arity!(1)),
        Strlen => ("strlen", READ_DIVERGE, true, arity!(1)),
        Overwrite => ("overwrite", READ_WRITE, true, arity!(2..=3)),
        Put => ("_put", WRITE, true, arity!(3..=4)),
        PutTracked => ("_put_tracked", WRITE_ALLOC, true, arity!(3)),
        TrackElem => ("_track_elem", READ_WRITE_ALLOC, true, arity!(3)),
        TrackField => ("_track_field", READ_WRITE_ALLOC, true, arity!(3..=5)),
        Box => ("box", READ_WRITE_ALLOC, true, arity!(1)),
        ArrRepeat => ("arr_repeat", ALLOC, true, arity!(2)),
        ArrRepeatFn => ("arr_repeat_fn", READ_ALLOC_THROW, false, arity!(2)),

        // -----------------------------------------------------------------------------------------
        // Pointer, slot, view, projection, scaling, POD, and address helpers
        // -----------------------------------------------------------------------------------------
        Prefix => ("prefix", READ_ALLOC_DIVERGE, true, arity!(3)),
        Unproject => ("unproject", READ_ALLOC_DIVERGE, true, arity!(2..=4)),
        NotePrefix => ("note_prefix", READ_WRITE_ALLOC, true, arity!(2)),
        PodUnprojectOr => ("pod_unproject_or", READ_ALLOC_DIVERGE, false, arity!(3)),
        FieldPtr => ("field_ptr", READ_ALLOC_DIVERGE, false, arity!(2..=4)),
        UnprojectField => ("unproject_field", READ_DIVERGE, false, arity!(2)),
        UnprojectFieldOr => ("unproject_field_or", READ_ALLOC_DIVERGE, false, arity!(3)),
        PodStrideView => ("pod_stride_view", READ_ALLOC_DIVERGE, false, arity!(7)),
        PodView => ("pod_view", READ_WRITE_ALLOC, false, arity!(2..=6)),
        PodWindowSlot => ("pod_window_slot", READ_ALLOC, false, arity!(1..=2)),
        PodEnumPayload => ("pod_enum_payload", READ_ALLOC, false, arity!(2)),
        PodFieldUnwrap => ("pod_field_unwrap", READ_ALLOC, false, arity!(2..=3)),
        PodFieldByte => ("pod_field_byte", READ_ALLOC, false, arity!(2)),
        PodInitRef => ("pod_init_ref", READ_WRITE_ALLOC, false, arity!(2)),
        PodInitSlot => ("pod_init_slot", READ_WRITE_ALLOC, false, arity!(2)),
        PodByteView => ("pod_byte_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnbyteView => ("pod_unbyte_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=4)),
        PodByteArrayView => ("pod_byte_array_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodByteArraySlice => ("pod_byte_array_slice", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodByteArrayRef => ("pod_byte_array_ref", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnbyteRef => ("pod_unbyte_ref", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=4)),
        PodElemView => ("pod_elem_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnelemView => ("pod_unelem_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        PodElemArrayView => ("pod_elem_array_view", READ_WRITE_ALLOC, false, arity!(3)),
        PodElemArraySlice => ("pod_elem_array_slice", READ_WRITE_ALLOC, false, arity!(3)),
        PodElemArrayRef => ("pod_elem_array_ref", READ_WRITE_ALLOC, false, arity!(3)),
        PodUnelemRef => ("pod_unelem_ref", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        UninitCast => ("uninit_cast", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=4)),
        UnionField => ("union_field", READ_WRITE_ALLOC_DIVERGE, false, arity!(2..=3)),
        Erase => ("erase", READ_ALLOC, true, arity!(2..=3)),
        EraseIndirect => ("erase_indirect", READ_WRITE_ALLOC_DIVERGE, true, arity!(1..=2)),
        EraseArray => ("erase_array", READ_WRITE_ALLOC_DIVERGE, true, arity!(2..=4)),
        Unref => ("unref", READ_WRITE_ALLOC, true, arity!(1)),
        Unscale => ("unscale", READ_WRITE_ALLOC_DIVERGE, true, arity!(3..=5)),
        UnscaleScalar => ("unscale_scalar", READ_WRITE_ALLOC_DIVERGE, true, arity!(4..=5)),
        UnscalePodScalar => ("unscale_pod_scalar", READ_WRITE_ALLOC_DIVERGE, true, arity!(5..=6)),
        UnscaleUninit => ("unscale_uninit", READ_WRITE_ALLOC_DIVERGE, true, arity!(3..=4)),
        Unscale1Ind => ("unscale_1_ind", READ_WRITE_ALLOC_DIVERGE, false, arity!(4..=5)),
        DynFromRaw => ("dyn_from_raw", READ_ALLOC_DIVERGE, false, arity!(2)),
        Scale => ("scale", READ_ALLOC_DIVERGE, true, arity!(2..=4)),
        ScaleScalar => ("scale_scalar", READ_ALLOC_DIVERGE, true, arity!(3..=4)),
        ByteSign => ("byte_sign", READ_ALLOC, true, arity!(1..=2)),
        ReadByte => ("read_byte", READ_DIVERGE, true, arity!(1..=2)),
        WriteByte => ("write_byte", READ_WRITE_DIVERGE, true, arity!(2)),
        ReadByteAt => ("read_byte_at", READ_DIVERGE, true, arity!(2..=3)),
        WriteByteAt => ("write_byte_at", READ_WRITE_DIVERGE, true, arity!(3)),
        Retype => ("retype", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        RetypeRc => ("retype_rc", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        Offset => ("offset", READ_ALLOC_DIVERGE, true, arity!(3)),
        OffsetFrom => ("offset_from", READ_DIVERGE, true, arity!(2..=3)),
        PtrEq => ("ptr_eq", READ, true, arity!(2)),
        SlicePtrEq => ("slice_ptr_eq", READ, true, arity!(2)),
        FatPtrEq => ("fat_ptr_eq", READ, true, arity!(2)),
        PtrCmp => ("ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        SlicePtrCmp => ("slice_ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        FatPtrCmp => ("fat_ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        Addr => ("addr", READ_WRITE, true, arity!(2..=3)),
        AddrDiff => ("addr_diff", READ_WRITE, true, arity!(2..=3)),
        PtrAlignMask => ("ptr_align_mask", READ_WRITE, true, arity!(3)),
        ResolveAddr => ("resolve_addr", READ, true, arity!(1..=2)),
        ResolveFnAddr => ("resolve_fn_addr", READ, true, arity!(1)),
        PtrIsNull => ("ptr_is_null", READ, true, arity!(1..=2)),
        SliceFromParts => ("slice_from_parts", READ_WRITE_ALLOC_DIVERGE, true, arity!(2..=3)),
        Sfp => ("sfp", READ_ALLOC_DIVERGE, true, arity!(2)),
        ChunkSlice => ("chunk_slice", READ_ALLOC_DIVERGE, true, arity!(2..=4)),
        Thin => ("thin", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        TailRaw => ("tail_raw", READ_ALLOC_DIVERGE, true, arity!(1)),
        TailRef => ("tail_ref", READ_ALLOC_DIVERGE, true, arity!(1)),
        TailSlice => ("tail_slice", READ_ALLOC_DIVERGE, true, arity!(3..=4)),
        TailSliceRaw => ("tail_slice_raw", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        ReadArray => ("read_array", READ_ALLOC_DIVERGE, true, arity!(2)),
        ArrayRef => ("array_ref", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        WriteArray => ("write_array", READ_WRITE_DIVERGE, true, arity!(2..=4)),
        Unwindow => ("unwindow", READ_ALLOC_DIVERGE, true, arity!(1..=2)),
        UnwindowSlice => ("unwindow_slice", READ_ALLOC_DIVERGE, true, arity!(2)),
        ByteSliceRef => ("byte_slice_ref", READ_WRITE_ALLOC_DIVERGE, true, arity!(1..=2)),

        // -----------------------------------------------------------------------------------------
        // String, byte-string, StringBuilder, sorting, formatting, and parsing helpers
        // -----------------------------------------------------------------------------------------
        DetachStrMemo => ("detach_str_memo", WRITE, true, arity!(1)),
        NstrWithCap => ("nstr_with_cap", ALLOC_THROW, true, arity!(1)),
        NstrGrow => ("nstr_grow", READ_WRITE, true, arity!(1)),
        NstrPush => ("nstr_push", READ_WRITE_ALLOC, true, arity!(2)),
        NstrReserve => ("nstr_reserve", READ_WRITE_THROW, true, arity!(2)),
        NstrIntoVec => ("nstr_into_vec", READ_ALLOC, true, arity!(1)),
        NstrIntoNvec => ("nstr_into_nvec", READ_ALLOC, true, arity!(1)),
        NstrAsciiLower => ("nstr_ascii_lower", READ_ALLOC, true, arity!(1)),
        NstrAsciiUpper => ("nstr_ascii_upper", READ_ALLOC, true, arity!(1)),
        NstrRepeat => ("nstr_repeat", ALLOC_THROW, true, arity!(2)),
        BstrCmpRange => ("bstr_cmp_range", READ, true, arity!(5)),
        BstrEqArr => ("bstr_eq_arr", READ, true, arity!(4)),
        BstrCmpPtr => ("bstr_cmp_ptr", READ_DIVERGE, true, arity!(4)),
        PtrCmpBstr => ("ptr_cmp_bstr", READ_DIVERGE, true, arity!(4)),
        BstrCopyTo => ("bstr_copy_to", READ_WRITE_DIVERGE, true, arity!(4)),
        BstrFindChar => ("bstr_find_char", READ, true, arity!(4)),
        BstrRfindChar => ("bstr_rfind_char", READ, true, arity!(4)),
        BstrFindStr => ("bstr_find_str", READ, true, arity!(4)),
        BstrRfindStr => ("bstr_rfind_str", READ, true, arity!(4)),
        BstrIn => ("bstr_in", ALLOC, true, arity!(1)),
        BstrOut => ("bstr_out", READ_ALLOC, true, arity!(1)),
        FstrOut => ("fstr_out", READ_ALLOC, true, arity!(1)),
        HstrIn => ("hstr_in", ALLOC, true, arity!(1)),
        HstrTrim => ("hstr_trim", READ_ALLOC, true, arity!(1)),
        HstrTrimStart => ("hstr_trim_start", READ_ALLOC, true, arity!(1)),
        HstrTrimEnd => ("hstr_trim_end", READ_ALLOC, true, arity!(1)),
        HstrCmp => ("hstr_cmp", READ, false, arity!(2)),
        Utf8ByteLen => ("utf8_byte_len", PURE, true, arity!(1)),
        Utf8CmpUtf16 => ("utf8_cmp_utf16", PURE, true, arity!(2)),
        HstrFromUtf16 => ("hstr_from_utf16", READ_ALLOC, true, arity!(3)),
        BstrFromUtf16 => ("bstr_from_utf16", READ_ALLOC, true, arity!(3)),
        HstrFromUtf16Lossy => ("hstr_from_utf16_lossy", READ_ALLOC, true, arity!(3)),
        BstrFromUtf16Lossy => ("bstr_from_utf16_lossy", READ_ALLOC, true, arity!(3)),
        StrEqIgnoreAsciiCase => ("str_eq_ignore_ascii_case", READ, false, arity!(2)),
        StrTrimAscii => ("str_trim_ascii", READ_ALLOC, true, arity!(1)),
        StrTrimAsciiStart => ("str_trim_ascii_start", READ_ALLOC, true, arity!(1)),
        StrTrimAsciiEnd => ("str_trim_ascii_end", READ_ALLOC, true, arity!(1)),
        HstrReplace => ("hstr_replace", READ_ALLOC, true, arity!(4)),
        HstrCharsNext => ("hstr_chars_next", READ_WRITE, true, arity!(1)),
        HstrCharsNextBack => ("hstr_chars_next_back", READ_WRITE, true, arity!(1)),
        HstrCharsCount => ("hstr_chars_count", READ_WRITE, true, arity!(1)),
        BstrSliceIndexOf => ("bstr_slice_index_of", READ, true, arity!(4)),
        BstrSliceContains => ("bstr_slice_contains", READ, true, arity!(4)),
        BstrSliceStartsWith => ("bstr_slice_starts_with", READ, true, arity!(6)),
        BstrSliceEndsWith => ("bstr_slice_ends_with", READ, true, arity!(6)),
        SliceIndexOfU8 => ("slice_index_of_u8", READ, true, arity!(4)),
        BstrPopNonAscii => ("bstr_pop_non_ascii", PURE, true, arity!(1)),
        HstrIsWellFormed => ("hstr_is_well_formed", PURE, true, arity!(1)),
        HstrToWellFormed => ("hstr_to_well_formed", ALLOC, true, arity!(1)),
        UstrReverse => ("ustr_reverse", ALLOC, true, arity!(3)),
        HstrToU16Vec => ("hstr_to_u16_vec", READ_ALLOC, true, arity!(4)),
        BstrToU16Vec => ("bstr_to_u16_vec", READ_ALLOC, true, arity!(4)),
        HstrExtendU16Vec => ("hstr_extend_u16_vec", READ_WRITE_ALLOC_DIVERGE, true, arity!(5)),
        BstrExtendU16Vec => ("bstr_extend_u16_vec", READ_WRITE_ALLOC_DIVERGE, true, arity!(5)),
        BstrChar => ("bstr_char", ALLOC, true, arity!(1)),
        BstrBytes => ("bstr_bytes", READ_ALLOC, true, arity!(1)),
        BstrBytesConst => ("bstr_bytes_const", READ_WRITE_ALLOC, true, arity!(1)),
        BstrBytesMut => ("bstr_bytes_mut", READ_WRITE_ALLOC, true, arity!(1)),
        BstrOf => ("bstr_of", READ_ALLOC, true, arity!(3)),
        U16Key => ("u16_key", READ_ALLOC, true, arity!(3)),
        T1New => ("t1_new", ALLOC_THROW, true, arity!(3)),
        T1FindU32 => ("t1_find_u32", READ, true, arity!(2)),
        T1FindI32 => ("t1_find_i32", READ, true, arity!(2)),
        T1FindF64 => ("t1_find_f64", READ, true, arity!(2)),
        T1PutU32 => ("t1_put_u32", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        T1PutI32 => ("t1_put_i32", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        T1PutF64 => ("t1_put_f64", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        T1DelU32 => ("t1_del_u32", READ_WRITE, true, arity!(2)),
        T1DelI32 => ("t1_del_i32", READ_WRITE, true, arity!(2)),
        T1DelF64 => ("t1_del_f64", READ_WRITE, true, arity!(2)),
        T1Clear => ("t1_clear", READ_WRITE, true, arity!(2)),
        T1Reserve => ("t1_reserve", READ_WRITE_ALLOC_THROW, true, arity!(4)),
        T1Clone => ("t1_clone", READ_WRITE_ALLOC_THROW, true, arity!(3..=4)),
        T1NextSlot => ("t1_next_slot", READ, true, arity!(2)),
        BtNew => ("bt_new", ALLOC, true, arity!(0..=1)),
        BtHas => ("bt_has", READ_THROW, true, arity!(3)),
        BtFind => ("bt_find", READ_WRITE_THROW, true, arity!(3)),
        BtGet => ("bt_get", READ_THROW, true, arity!(3)),
        BtSet => ("bt_set", READ_WRITE_ALLOC_THROW, true, arity!(4..=5)),
        BtDel => ("bt_del", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        BtFirst => ("bt_first", READ_WRITE, true, arity!(1)),
        BtLast => ("bt_last", READ_WRITE, true, arity!(1)),
        BtPopFirst => ("bt_pop_first", READ_WRITE_ALLOC, true, arity!(1)),
        BtPopLast => ("bt_pop_last", READ_WRITE_ALLOC, true, arity!(1)),
        BtIter => ("bt_iter", READ_ALLOC, true, arity!(1)),
        BtRange => ("bt_range", READ_ALLOC_THROW.union(DIVERGE), true, arity!(6)),
        BtNext => ("bt_next", READ_WRITE, true, arity!(1)),
        BtNextBack => ("bt_next_back", READ_WRITE, true, arity!(1)),
        BtIterClone => ("bt_iter_clone", READ_ALLOC, true, arity!(1)),
        BtIterEmpty => ("bt_iter_empty", ALLOC, true, arity!(0)),
        BtIterDrop => ("bt_iter_drop", READ_WRITE_THROW.union(DIVERGE), true, arity!(1..=3)),
        BtClone => ("bt_clone", READ_WRITE_ALLOC_THROW, true, arity!(1..=3)),
        BtClear => ("bt_clear", READ_WRITE_ALLOC_THROW.union(DIVERGE), true, arity!(1..=3)),
        BstrBoundary => ("bstr_boundary", READ, false, arity!(2)),
        BstrGet => ("bstr_get", READ_ALLOC, true, arity!(3)),
        BstrGetFrom => ("bstr_get_from", READ_ALLOC, true, arity!(2)),
        BstrGetTo => ("bstr_get_to", READ_ALLOC, true, arity!(2)),
        BstrSlice => ("bstr_slice", READ_ALLOC, true, arity!(2..=3)),
        BytesIsAscii => ("bytes_is_ascii", READ, true, arity!(1)),
        BstrTrim => ("bstr_trim", READ_ALLOC, true, arity!(1)),
        BstrTrimStart => ("bstr_trim_start", READ_ALLOC, true, arity!(1)),
        BstrTrimEnd => ("bstr_trim_end", READ_ALLOC, true, arity!(1)),
        BstrToLowercase => ("bstr_to_lowercase", READ_ALLOC, true, arity!(1)),
        BstrToUppercase => ("bstr_to_uppercase", READ_ALLOC, true, arity!(1)),
        HostStrToLowercase => ("host_str_to_lowercase", ALLOC, false, arity!(1)),
        HostStrToUppercase => ("host_str_to_uppercase", ALLOC, false, arity!(1)),
        F64DisplayStr => ("f64_display_str", ALLOC, true, arity!(1)),
        F32DisplayStr => ("f32_display_str", ALLOC, true, arity!(1)),
        NativeF64ToString => ("native_f64_to_string", ALLOC, true, arity!(1)),
        NativeF32ToString => ("native_f32_to_string", ALLOC, true, arity!(1)),
        FmtFloatFixed => ("fmt_float_fixed", ALLOC, true, arity!(2..=3)),
        FmtIntHex => ("fmt_int_hex", ALLOC, true, arity!(5..=6)),
        FmtIntDec => ("fmt_int_dec", ALLOC, true, arity!(3..=4)),
        MiresFmtFloatParts => ("mires_fmt_float_parts", READ_WRITE_ALLOC, true, arity!(7)),
        MiresFmtF64Parts => ("mires_fmt_f64_parts", READ_WRITE_ALLOC, true, arity!(6)),
        MiresFmtF32Parts => ("mires_fmt_f32_parts", READ_WRITE_ALLOC, true, arity!(6)),
        ParseF64 => ("parse_f64", READ, true, arity!(1)),
        ParseF32 => ("parse_f32", READ_WRITE, true, arity!(1)),
        SyncBoxes => ("sync_boxes", READ_WRITE_ALLOC, true, arity!(3)),
        SliceSortVal => ("slice_sort_val", READ_WRITE_ALLOC_THROW, true, arity!(5)),
        SliceSortInd => ("slice_sort_ind", READ_WRITE_ALLOC_THROW, true, arity!(5)),
        SliceSortStr => ("slice_sort_str", READ_WRITE_ALLOC, true, arity!(4)),

        // -----------------------------------------------------------------------------------------
        // Host Map iteration, Uint8Array export, time, random, and logging helpers
        // -----------------------------------------------------------------------------------------
        MapKeys => ("map_keys", READ_ALLOC, false, arity!(1)),
        MapValues => ("map_values", READ_ALLOC, false, arity!(1)),
        U8ArrayFromBytes => ("u8array_from_bytes", READ_ALLOC_DIVERGE, false, arity!(1)),
        JsNowMs => ("js_now_ms", READ, false, arity!(0)),
        JsEpochMs => ("js_epoch_ms", READ, false, arity!(0)),
        JsGetrandomBytes => ("js_getrandom_bytes", READ_WRITE_ALLOC, false, arity!(2)),
        JsRofsOp => ("js_rofs_op", READ_WRITE_ALLOC, false, arity!(2)),
        JsRofsTake => ("js_rofs_take", READ_WRITE_ALLOC, false, arity!(2)),
        JsLogI32 => ("js_log_i32", WRITE_THROW, false, arity!(1)),
        JsLogI64 => ("js_log_i64", WRITE_THROW, false, arity!(1)),
        JsLogF64 => ("js_log_f64", WRITE_THROW, false, arity!(1)),
        JsLogBool => ("js_log_bool", WRITE_THROW, false, arity!(1)),
        JsLogStr => ("js_log_str", WRITE_THROW, false, arity!(1)),
        JsEprintStr => ("js_eprint_str", WRITE_THROW, false, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Strictly pure numeric conversions and FMA helpers
        // -----------------------------------------------------------------------------------------
        F2i => ("f2i", PURE, true, arity!(3)),
        F2iBig => ("f2i_big", PURE, true, arity!(2..=3)),
        I2f32Big => ("i2f32_big", PURE, true, arity!(1)),
        Fmaf32 => ("fmaf32", PURE, true, arity!(3)),
        Fmaf64 => ("fmaf64", PURE, true, arity!(3)),

        // -----------------------------------------------------------------------------------------
        // Compact constant-table decoders (pure allocating, non-throwing)
        // -----------------------------------------------------------------------------------------
        HexU8 => ("hex_u8", ALLOC, true, arity!(1)),
        HexU8Tuples => ("hex_u8_tuples", ALLOC, true, arity!(2)),
        HexU64 => ("hex_u64", ALLOC, true, arity!(1)),
        Av46Pairs => ("av46_pairs", ALLOC, true, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Typed heap and NativeVec helpers (non-throwing)
        // -----------------------------------------------------------------------------------------
        TBoxNewTracked => ("t_box_new_tracked", WRITE_ALLOC, true, arity!(1)),
        TBoxNewBlk => ("t_box_new_blk", WRITE_ALLOC, true, arity!(2..=5)),
        TBoxNewBlkTracked => ("t_box_new_blk_tracked", WRITE_ALLOC, true, arity!(2..=4)),
        TAllocTaBlk => ("t_alloc_ta_blk", WRITE_ALLOC, true, arity!(2..=3)),
        TAllocArrBlk => ("t_alloc_arr_blk", WRITE_ALLOC, true, arity!(3..=6)),
        TAllocArr => ("t_alloc_arr", WRITE_ALLOC, true, arity!(2..=3)),
        TAllocZ => ("t_alloc_z", WRITE_ALLOC, true, arity!(2..=4)),
        TReallocTa => ("t_realloc_ta", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        TReallocTaChecked => ("t_realloc_ta_checked", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        TReallocArr => ("t_realloc_arr", READ_WRITE_ALLOC_DIVERGE, true, arity!(2)),
        TReallocArrChecked => ("t_realloc_arr_checked", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        TDeallocMaybe => ("t_dealloc_maybe", READ_WRITE_DIVERGE, true, arity!(1)),
        NvGrowU8 => ("nv_grow_u8", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowI8 => ("nv_grow_i8", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowU16 => ("nv_grow_u16", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowI16 => ("nv_grow_i16", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowU32 => ("nv_grow_u32", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowI32 => ("nv_grow_i32", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowF32 => ("nv_grow_f32", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvGrowF64 => ("nv_grow_f64", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvWithCapU8 => ("nv_with_cap_u8", ALLOC_THROW, true, arity!(2)),
        NvWithCapI8 => ("nv_with_cap_i8", ALLOC_THROW, true, arity!(2)),
        NvWithCapU16 => ("nv_with_cap_u16", ALLOC_THROW, true, arity!(2)),
        NvWithCapI16 => ("nv_with_cap_i16", ALLOC_THROW, true, arity!(2)),
        NvWithCapU32 => ("nv_with_cap_u32", ALLOC_THROW, true, arity!(2)),
        NvWithCapI32 => ("nv_with_cap_i32", ALLOC_THROW, true, arity!(2)),
        NvWithCapF32 => ("nv_with_cap_f32", ALLOC_THROW, true, arity!(2)),
        NvWithCapF64 => ("nv_with_cap_f64", ALLOC_THROW, true, arity!(2)),
        NvZeroedU8 => ("nv_zeroed_u8", ALLOC_THROW, true, arity!(2)),
        NvZeroedI8 => ("nv_zeroed_i8", ALLOC_THROW, true, arity!(2)),
        NvZeroedU16 => ("nv_zeroed_u16", ALLOC_THROW, true, arity!(2)),
        NvZeroedI16 => ("nv_zeroed_i16", ALLOC_THROW, true, arity!(2)),
        NvZeroedU32 => ("nv_zeroed_u32", ALLOC_THROW, true, arity!(2)),
        NvZeroedI32 => ("nv_zeroed_i32", ALLOC_THROW, true, arity!(2)),
        NvZeroedF32 => ("nv_zeroed_f32", ALLOC_THROW, true, arity!(2)),
        NvZeroedF64 => ("nv_zeroed_f64", ALLOC_THROW, true, arity!(2)),
        NvReserveU8 => ("nv_reserve_u8", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveI8 => ("nv_reserve_i8", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveU16 => ("nv_reserve_u16", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveI16 => ("nv_reserve_i16", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveU32 => ("nv_reserve_u32", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveI32 => ("nv_reserve_i32", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveF32 => ("nv_reserve_f32", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvReserveF64 => ("nv_reserve_f64", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvZeroedArrP => ("nv_zeroed_arr_p", ALLOC_THROW, true, arity!(3)),
        NvZeroedArrFnP => ("nv_zeroed_arr_fn_p", ALLOC_THROW, true, arity!(3)),
        NvZeroedArrFnTrackedP => ("nv_zeroed_arr_fn_tracked_p", WRITE_ALLOC_THROW, true, arity!(3)),
        NvWithCapArr => ("nv_with_cap_arr", ALLOC_THROW, true, arity!(3)),
        NvZeroedArr => ("nv_zeroed_arr", ALLOC_THROW, true, arity!(4)),
        NvZeroedArrFn => ("nv_zeroed_arr_fn", ALLOC_THROW, true, arity!(4)),
        NvZeroedArrFnTracked => ("nv_zeroed_arr_fn_tracked", WRITE_ALLOC_THROW, true, arity!(4)),
        NvBoxTrackArr => ("nv_box_track_arr", WRITE_ALLOC, true, arity!(1)),
        NvBoxTrackSlot => ("nv_box_track_slot", WRITE_ALLOC, true, arity!(3)),
        NvFromRawTa => ("nv_from_raw_ta", READ_ALLOC_DIVERGE, true, arity!(4)),
        NvFromRawArr => ("nv_from_raw_arr", READ_ALLOC_DIVERGE, true, arity!(4)),
        NvGrowOneArr => ("nv_grow_one_arr", READ_WRITE_ALLOC_THROW, true, arity!(3)),
        NvReserveArr => ("nv_reserve_arr", READ_WRITE_ALLOC_THROW, true, arity!(6)),
        NvTryReserveTa => ("nv_try_reserve_ta", READ_WRITE_ALLOC, true, arity!(7)),
        NvTryReserveArr => ("nv_try_reserve_arr", READ_WRITE_ALLOC, true, arity!(6)),
        NvShrinkTa => ("nv_shrink_ta", READ_WRITE_ALLOC, true, arity!(3)),
        NvShrinkArr => ("nv_shrink_arr", READ_WRITE_ALLOC, true, arity!(3)),

        // -----------------------------------------------------------------------------------------
        // Catchable-throwing, callback-invoking, Proxy-constructing, and host/HostBox helpers
        // -----------------------------------------------------------------------------------------
        CapOverflow => ("_cap_overflow", READ_WRITE_ALLOC_THROW.union(DIVERGE), false, arity!(0)),
        JsPanicError => ("js_panic_error", WRITE_ALLOC_THROW, false, arity!(1)),
        JsCatchUnwind => ("js_catch_unwind", READ_WRITE_THROW, false, arity!(2)),
        BstrUtf8Bytes => ("bstr_utf8_bytes", READ_ALLOC_THROW, false, arity!(1)),
        BstrStrIn => ("bstr_str_in", ALLOC_THROW, false, arity!(1)),
        FstrStrIn => ("fstr_str_in", ALLOC_THROW, false, arity!(1)),
        BstrRef => ("bstr_ref", READ_ALLOC_THROW, false, arity!(2)),
        BstrRefIn => ("bstr_ref_in", READ_ALLOC_THROW, false, arity!(2)),
        BstrSub => ("bstr_sub", READ_ALLOC_THROW, true, arity!(3..=5)),
        BstrSubFrom => ("bstr_sub_from", READ_ALLOC_THROW, true, arity!(2..=4)),
        BstrSubTo => ("bstr_sub_to", READ_ALLOC_THROW, true, arity!(2..=4)),
        U8ArrayLength => ("u8array_length", READ_THROW, false, arity!(1)),
        U8ArrayIntoBytes => ("u8array_into_bytes", READ_WRITE_THROW, false, arity!(2)),
        HostAdd => ("host_add", READ_WRITE_THROW, false, arity!(2)),
        HostSpawn => ("host_spawn", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        HostTry => ("host_try", READ_WRITE_ALLOC_THROW, false, arity!(1..=2)),
        HostFuturePromise => ("host_future_promise", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        HostIsError => ("host_is_error", READ_THROW, false, arity!(1)),
        HostBadRead => ("host_bad_read", ALLOC_THROW_DIVERGE, false, arity!(0..=2)),
        HostLocalWaker => ("host_local_waker", ALLOC_THROW, false, arity!(1)),
        HostTask => ("host_task", ALLOC_THROW, false, arity!(1)),
        Settled => ("settled", WRITE_ALLOC_THROW, false, arity!(2)),
        CbFn => ("cb_fn", WRITE_ALLOC_THROW, false, arity!(1..=2)),
        CbReplace => ("cb_replace", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        CbMut => ("cb_mut", ALLOC_THROW, false, arity!(1)),
        CbOnce => ("cb_once", ALLOC_THROW, false, arity!(1..=2)),
        CbDisposable => ("cb_disposable", ALLOC_THROW, false, arity!(1..=2)),
        CbScoped => ("cb_scoped", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        CbScopedMut => ("cb_scoped_mut", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        CbScopedOnce => ("cb_scoped_once", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        BoxNew => ("box_new", WRITE_ALLOC_THROW, true, arity!(1..=2)),
        BoxReplace => ("box_replace", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        BoxRef => ("box_ref", READ_WRITE_THROW, false, arity!(2)),
        BoxMut => ("box_mut", READ_WRITE_THROW, false, arity!(2)),
        BoxVal => ("box_val", READ_THROW, false, arity!(1)),
        BoxValNstr => ("box_val_nstr", READ_ALLOC_THROW, false, arity!(1)),
        BoxTake => ("box_take", READ_WRITE_ALLOC_THROW, false, arity!(1)),
        BoxDrop => ("box_drop", READ_WRITE_THROW, false, arity!(1)),
        BoxAlive => ("box_alive", READ_THROW, false, arity!(1)),
        NvToArr => ("nv_to_arr", READ_WRITE_ALLOC_THROW, false, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Pointer bitops, Rc<str> recovery, and World-2 fixed-length linear ArrayBuffer heap
        // -----------------------------------------------------------------------------------------
        PtrMask => ("ptr_mask", READ_WRITE_ALLOC, true, arity!(3)),
        PtrBitop => ("ptr_bitop", READ_WRITE_ALLOC, true, arity!(4)),
        RcStrFromRaw => ("rc_str_from_raw", READ_ALLOC_DIVERGE, true, arity!(1)),
        RcStrToRaw => ("rc_str_to_raw", READ_ALLOC_DIVERGE, true, arity!(1)),
        RcRawMap => ("rc_raw_map", ALLOC, true, arity!(0)),
        RcRawGet => ("rc_raw_get", READ_ALLOC, true, arity!(2)),
        RcDeadCell => ("rc_dead_cell", ALLOC, true, arity!(0)),
        RcBind => ("rc_bind", READ_WRITE_ALLOC, true, arity!(1)),
        RcDetachClone => ("rc_detach_clone", READ_WRITE_ALLOC, true, arity!(2..=4)),
        RcTryTake => ("rc_try_take", READ_WRITE_ALLOC, true, arity!(1..=2)),
        RcTombstone => ("rc_tombstone", READ_WRITE, true, arity!(1)),
        W2Alloc => ("w2_alloc", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        W2AllocZeroed => ("w2_alloc_zeroed", WRITE_ALLOC_DIVERGE, true, arity!(2)),
        W2Static => ("w2_static", READ_WRITE_ALLOC_DIVERGE, true, arity!(2)),
        W2Realloc => ("w2_realloc", READ_WRITE_ALLOC_DIVERGE, true, arity!(4)),
        W2Dealloc => ("w2_dealloc", READ_WRITE_DIVERGE, true, arity!(3)),
        W2CheckLive => ("w2_check_live", READ_DIVERGE, true, arity!(1)),
        W2LoadI8 => ("w2_load_i8", READ, true, arity!(1)),
        W2LoadU8 => ("w2_load_u8", READ, true, arity!(1)),
        W2LoadI16 => ("w2_load_i16", READ, true, arity!(1)),
        W2LoadU16 => ("w2_load_u16", READ, true, arity!(1)),
        W2LoadI32 => ("w2_load_i32", READ, true, arity!(1)),
        W2LoadU32 => ("w2_load_u32", READ, true, arity!(1)),
        W2LoadF32 => ("w2_load_f32", READ, true, arity!(1)),
        W2LoadF64 => ("w2_load_f64", READ, true, arity!(1)),
        W2LoadI64 => ("w2_load_i64", READ, true, arity!(1)),
        W2LoadU64 => ("w2_load_u64", READ, true, arity!(1)),
        W2StoreI8 => ("w2_store_i8", WRITE, true, arity!(2)),
        W2StoreI16 => ("w2_store_i16", WRITE, true, arity!(2)),
        W2StoreI32 => ("w2_store_i32", WRITE, true, arity!(2)),
        W2StoreF32 => ("w2_store_f32", WRITE, true, arity!(2)),
        W2StoreF64 => ("w2_store_f64", WRITE, true, arity!(2)),
        W2StoreI64 => ("w2_store_i64", WRITE, true, arity!(2)),
        W2Halloc => ("w2_halloc", WRITE_ALLOC, true, arity!(1)),
        W2Hget => ("w2_hget", READ, true, arity!(1)),
        W2Hset => ("w2_hset", WRITE, true, arity!(2)),
        W2Hdrop => ("w2_hdrop", WRITE, true, arity!(1)),
        W2Slice => ("w2_slice", READ_ALLOC, true, arity!(2..=3)),
        W2SpPush => ("w2_sp_push", READ_WRITE_DIVERGE, true, arity!(2)),
        W2SpPop => ("w2_sp_pop", WRITE, true, arity!(1)),
        W2SpMark => ("w2_sp_mark", READ, true, arity!(0)),
        W2SetAllRaw => ("w2_set_all_raw", WRITE, true, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Compiler- and emitter-referenced internal (`_*`) callable helpers in `runtime/shim.js`
        // -----------------------------------------------------------------------------------------
        AddrMint => ("_addr_mint", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=4)),
        AddrResolve => ("_addr_resolve", READ, false, arity!(3)),
        BlkGet => ("_blk_get", READ, true, arity!(1)),
        BstrIsAscii => ("_bstr_is_ascii", READ, true, arity!(1)),
        BstrIsAsciiRange => ("_bstr_is_ascii_range", READ, true, arity!(3)),
        Bytes => ("_bytes", READ_ALLOC_DIVERGE, false, arity!(1)),
        CopySlow => ("_copy_slow", READ_WRITE_ALLOC_DIVERGE, false, arity!(6)),
        Dangling => ("_dangling", READ_WRITE_ALLOC, true, arity!(1)),
        ElementView => ("_element_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(4..=5)),
        ExtractFieldBack => ("_extract_field_back", READ, false, arity!(1)),
        FieldView => ("_field_view", READ_WRITE_ALLOC, false, arity!(2..=5)),
        FlattenView => ("_flatten_view", READ_WRITE_ALLOC, false, arity!(2)),
        HeapBlock => ("_heap_block", READ_DIVERGE, true, arity!(1)),
        NvEa => ("_nv_ea", READ_WRITE_ALLOC, true, arity!(1)),
        NvEt => ("_nv_et", READ_WRITE_ALLOC, true, arity!(1)),
        OpaqueCopy => ("_opaque_copy", READ_WRITE_ALLOC, false, arity!(5)),
        PodElemViewInternal => ("_pod_elem_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=6)),
        Register => ("_register", WRITE_ALLOC, true, arity!(3..=8)),
        RetypeInternal => ("_retype", READ_WRITE_ALLOC_DIVERGE, false, arity!(5..=7)),
        ScalarView => ("_scalar_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        SplitInit => ("_split_init", READ_WRITE_ALLOC, false, arity!(6)),
        UnscaleRefuseView => ("_unscale_refuse_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(4..=8)),

        // -----------------------------------------------------------------------------------------
        // Compiler- and emitter-referenced internal (`_*`) non-callable tables/hooks in `runtime/shim.js`
        // -----------------------------------------------------------------------------------------
        Addrs => ("_addrs", READ, false, arity!(none)),
        AddrNext => ("_addrNext", READ, false, arity!(none)),
        AddrOnGrow => ("_addr_on_grow", READ_WRITE, false, arity!(none)),
        AddrOnTransfer => ("_addr_on_transfer", READ_WRITE, false, arity!(none)),
        BcF32 => ("_bc_f32", READ_WRITE, false, arity!(none)),
        BcF64 => ("_bc_f64", READ_WRITE, false, arity!(none)),
        BcI32 => ("_bc_i32", READ_WRITE, false, arity!(none)),
        BcU32 => ("_bc_u32", READ_WRITE, false, arity!(none)),
        Blocks => ("_blocks", READ, false, arity!(none)),
        Boxes => ("_boxes", READ, false, arity!(none)),
        BsubOf => ("_bsub_of", READ_WRITE, false, arity!(none)),
        BsubProp => ("_bsub_prop", READ_WRITE, false, arity!(none)),
        BtRes => ("_bt_r", READ_WRITE, true, arity!(none)),
        Bv => ("_bv", READ_WRITE, false, arity!(none)),
        BvEnable => ("_bv_enable", READ_WRITE_ALLOC, false, arity!(none)),
        ChunkViewOf => ("_chunk_view_of", READ_WRITE, false, arity!(none)),
        ElementViewOf => ("_element_view_of", READ_WRITE, false, arity!(none)),
        FieldViewOf => ("_field_view_of", READ_WRITE, false, arity!(none)),
        FlattenViewOf => ("_flatten_view_of", READ_WRITE, false, arity!(none)),
        FnAddrs => ("_fn_addrs", READ_WRITE, false, arity!(none)),
        FmOf => ("_fm_of", READ_WRITE, false, arity!(none)),
        FreshBlks => ("_fresh_blks", READ, false, arity!(none)),
        InstallDevtoolsFormatters => ("_install_devtools_formatters", WRITE_ALLOC, false, arity!(none)),
        LiveAddrs => ("_live_addrs", READ_WRITE, false, arity!(none)),
        NvAliasOf => ("_nv_alias_of", READ_WRITE, false, arity!(none)),
        Offset0Of => ("_offset0_of", READ_WRITE, false, arity!(none)),
        Op => ("_op", READ, false, arity!(none)),
        OpaqueBytes => ("_opaque_bytes", READ_WRITE, false, arity!(none)),
        PodByteViews => ("_pod_byte_views", READ_WRITE, false, arity!(none)),
        PodDv => ("_pod_dv", READ_WRITE, false, arity!(none)),
        PodElemViewOf => ("_pod_elem_view_of", READ, false, arity!(none)),
        PodUnbyteOf => ("_pod_unbyte_of", READ_WRITE, false, arity!(none)),
        PodUnelemOf => ("_pod_unelem_of", READ_WRITE, false, arity!(none)),
        PodViewOf => ("_pod_view_of", READ_WRITE, false, arity!(none)),
        RegionOf => ("_region_of", READ_WRITE, false, arity!(none)),
        Rg => ("_rg", READ, false, arity!(none)),
        ScalarViewOf => ("_scalar_view_of", READ_WRITE, false, arity!(none)),
        SignViewOf => ("_sign_view_of", READ_WRITE, false, arity!(none)),
        SplitOf => ("_split_of", READ_WRITE, false, arity!(none)),
        StrMemoTag => ("_str_memo_tag", READ, false, arity!(none)),
        UnbyteElemOf => ("_unbyte_elem_of", READ_WRITE, false, arity!(none)),
        UnelemElemOf => ("_unelem_elem_of", READ_WRITE, false, arity!(none)),
        UninitBlocks => ("_uninit_blocks", READ_WRITE, false, arity!(none)),
        UninitOwner => ("_uninit_owner", READ_WRITE, false, arity!(none)),
        UnscaleRefuseOf => ("_unscale_refuse_of", READ_WRITE, false, arity!(none)),
        UnwindPanic => ("_unwind_panic", READ, false, arity!(none)),
        W2Enable => ("_w2_enable", READ_WRITE_ALLOC, false, arity!(none)),
        W2State => ("_w2", READ_WRITE, false, arity!(none)),
        W2U8 => ("_w2_u8", READ_WRITE, false, arity!(none)),
        W2I8 => ("_w2_i8", READ_WRITE, false, arity!(none)),
        W2I16 => ("_w2_i16", READ_WRITE, false, arity!(none)),
        W2U16 => ("_w2_u16", READ_WRITE, false, arity!(none)),
        W2I32 => ("_w2_i32", READ_WRITE, false, arity!(none)),
        W2U32 => ("_w2_u32", READ_WRITE, false, arity!(none)),
        W2F32 => ("_w2_f32", READ_WRITE, false, arity!(none)),
        W2F64 => ("_w2_f64", READ_WRITE, false, arity!(none)),
        W2Dv => ("_w2_dv", READ_WRITE, false, arity!(none)),
        W2Live => ("_w2_live", READ, false, arity!(none)),
    }

    math {
        MathTan => ("__mires_math_tan", "tan", 1..=1),
        MathAtan => ("__mires_math_atan", "atan", 1..=1),
        MathAtan2 => ("__mires_math_atan2", "atan2", 2..=2),
        MathAsin => ("__mires_math_asin", "asin", 1..=1),
        MathAcos => ("__mires_math_acos", "acos", 1..=1),
        MathSinh => ("__mires_math_sinh", "sinh", 1..=1),
        MathCosh => ("__mires_math_cosh", "cosh", 1..=1),
        MathTanh => ("__mires_math_tanh", "tanh", 1..=1),
        MathAsinh => ("__mires_math_asinh", "asinh", 1..=1),
        MathAcosh => ("__mires_math_acosh", "acosh", 1..=1),
        MathAtanh => ("__mires_math_atanh", "atanh", 1..=1),
        MathCbrt => ("__mires_math_cbrt", "cbrt", 1..=1),
        MathExpm1 => ("__mires_math_expm1", "expm1", 1..=1),
        MathLog1p => ("__mires_math_log1p", "log1p", 1..=1),
        MathHypot => ("__mires_math_hypot", "hypot", 2..=2),
    }
}

impl ShimHelper {
    /// Returns `true` iff calling `__rt.<name>(...)` is guaranteed never to invoke arbitrary
    /// user Rust/JS callbacks or mutate compiler scratch globals (`$r1..$rN`, `$__mires_i64_*`)
    /// when returning normally.
    ///
    /// Exhaustively matches every [`ShimHelper`] variant (no wildcard) so adding a new runtime
    /// helper forces an explicit soundness classification. Fails closed (`false`) on all
    /// non-callable tables/hooks, diverging aborts (handled separately by `is_diverging_call`),
    /// callback/closure-invoking helpers, and host/boundary helpers.
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive match over all ShimHelper variants without a wildcard arm"
    )]
    #[must_use]
    pub const fn is_scratch_safe_leaf(self) -> bool {
        match self {
            // Core allocator & abort/unwind metadata helpers (zero callbacks).
            Self::Alloc
            | Self::AllocRawU8
            | Self::AllocRawU8Zeroed
            | Self::Dealloc
            | Self::Realloc
            | Self::AllocZeroed
            | Self::AbortError
            | Self::IsAbort
            | Self::IsPanic
            | Self::UnwindEnter
            | Self::UnwindExit
            | Self::JsUnwindDepth
            | Self::JsSetUnwindDepth
            // Memory, byte-buffer, float libm, slot-write, and array-repeat leaf helpers.
            // (`Copy`, `CopyNonoverlapping`, and `WriteBytes` only accept compiler-generated
            // pure JS clone/zero closures that never touch `$rK` or `$__mires_i64_*`.)
            | Self::Copy
            | Self::CopyNonoverlapping
            | Self::WriteBytes
            | Self::CompareBytes
            | Self::Scalbn
            | Self::Scalbnf
            | Self::Ilogb
            | Self::Ilogbf
            | Self::Strlen
            | Self::Overwrite
            | Self::Put
            | Self::PutTracked
            | Self::TrackElem
            | Self::TrackField
            | Self::Box
            | Self::ArrRepeat
            // Zero-callback pointer, slot, view, projection, POD, and address leaf helpers.
            | Self::Prefix
            | Self::Unproject
            | Self::NotePrefix
            | Self::FieldPtr
            | Self::UnprojectField
            | Self::PodWindowSlot
            | Self::PodEnumPayload
            | Self::PodFieldUnwrap
            | Self::PodFieldByte
            | Self::PodInitRef
            | Self::PodInitSlot
            | Self::PodByteView
            | Self::PodUnbyteView
            | Self::PodByteArrayView
            | Self::PodByteArraySlice
            | Self::PodByteArrayRef
            | Self::PodUnbyteRef
            | Self::PodElemView
            | Self::PodUnelemView
            | Self::PodElemArrayView
            | Self::PodElemArraySlice
            | Self::PodElemArrayRef
            | Self::PodUnelemRef
            | Self::UnionField
            | Self::Erase
            | Self::EraseIndirect
            | Self::EraseArray
            | Self::Unref
            | Self::UnscalePodScalar
            | Self::DynFromRaw
            | Self::ScaleScalar
            | Self::ByteSign
            | Self::ReadByte
            | Self::WriteByte
            | Self::ReadByteAt
            | Self::WriteByteAt
            | Self::Offset
            | Self::OffsetFrom
            | Self::PtrEq
            | Self::SlicePtrEq
            | Self::FatPtrEq
            | Self::PtrCmp
            | Self::SlicePtrCmp
            | Self::FatPtrCmp
            | Self::Addr
            | Self::AddrDiff
            | Self::PtrAlignMask
            | Self::ResolveAddr
            | Self::ResolveFnAddr
            | Self::PtrIsNull
            | Self::SliceFromParts
            | Self::Sfp
            | Self::ChunkSlice
            | Self::Thin
            | Self::TailRaw
            | Self::TailRef
            | Self::TailSlice
            | Self::TailSliceRaw
            | Self::ReadArray
            | Self::ArrayRef
            | Self::WriteArray
            | Self::Unwindow
            | Self::UnwindowSlice
            | Self::ByteSliceRef
            // Zero-callback string, formatting, parsing, Tier-1, and non-callback BTree helpers.
            | Self::DetachStrMemo
            | Self::NstrWithCap
            | Self::NstrGrow
            | Self::NstrPush
            | Self::NstrReserve
            | Self::NstrIntoVec
            | Self::NstrIntoNvec
            | Self::NstrAsciiLower
            | Self::NstrAsciiUpper
            | Self::NstrRepeat
            | Self::BstrCmpRange
            | Self::BstrEqArr
            | Self::BstrCmpPtr
            | Self::PtrCmpBstr
            | Self::BstrCopyTo
            | Self::BstrFindChar
            | Self::BstrRfindChar
            | Self::BstrFindStr
            | Self::BstrRfindStr
            | Self::BstrIn
            | Self::BstrOut
            | Self::FstrOut
            | Self::HstrIn
            | Self::HstrTrim
            | Self::HstrTrimStart
            | Self::HstrTrimEnd
            | Self::HstrCmp
            | Self::Utf8ByteLen
            | Self::Utf8CmpUtf16
            | Self::HstrFromUtf16
            | Self::BstrFromUtf16
            | Self::HstrFromUtf16Lossy
            | Self::BstrFromUtf16Lossy
            | Self::StrEqIgnoreAsciiCase
            | Self::StrTrimAscii
            | Self::StrTrimAsciiStart
            | Self::StrTrimAsciiEnd
            | Self::HstrReplace
            | Self::HstrCharsNext
            | Self::HstrCharsNextBack
            | Self::HstrCharsCount
            | Self::BstrSliceIndexOf
            | Self::BstrSliceContains
            | Self::BstrSliceStartsWith
            | Self::BstrSliceEndsWith
            | Self::SliceIndexOfU8
            | Self::BstrPopNonAscii
            | Self::HstrIsWellFormed
            | Self::HstrToWellFormed
            | Self::UstrReverse
            | Self::HstrToU16Vec
            | Self::BstrToU16Vec
            | Self::HstrExtendU16Vec
            | Self::BstrExtendU16Vec
            | Self::BstrChar
            | Self::BstrBytes
            | Self::BstrBytesConst
            | Self::BstrBytesMut
            | Self::BstrOf
            | Self::U16Key
            | Self::T1New
            | Self::T1FindU32
            | Self::T1FindI32
            | Self::T1FindF64
            | Self::T1PutU32
            | Self::T1PutI32
            | Self::T1PutF64
            | Self::T1DelU32
            | Self::T1DelI32
            | Self::T1DelF64
            | Self::T1Clear
            | Self::T1Reserve
            | Self::T1NextSlot
            | Self::BtNew
            | Self::BtFirst
            | Self::BtLast
            | Self::BtPopFirst
            | Self::BtPopLast
            | Self::BtIter
            | Self::BtNext
            | Self::BtNextBack
            | Self::BtIterClone
            | Self::BtIterEmpty
            | Self::BstrBoundary
            | Self::BstrGet
            | Self::BstrGetFrom
            | Self::BstrGetTo
            | Self::BstrSlice
            | Self::BytesIsAscii
            | Self::BstrTrim
            | Self::BstrTrimStart
            | Self::BstrTrimEnd
            | Self::BstrToLowercase
            | Self::BstrToUppercase
            | Self::HostStrToLowercase
            | Self::HostStrToUppercase
            | Self::F64DisplayStr
            | Self::F32DisplayStr
            | Self::NativeF64ToString
            | Self::NativeF32ToString
            | Self::FmtFloatFixed
            | Self::FmtIntHex
            | Self::FmtIntDec
            | Self::MiresFmtFloatParts
            | Self::MiresFmtF64Parts
            | Self::MiresFmtF32Parts
            | Self::ParseF64
            | Self::ParseF32
            | Self::SyncBoxes
            | Self::SliceSortStr
            // Strictly pure numeric conversions and FMA helpers.
            | Self::F2i
            | Self::F2iBig
            | Self::I2f32Big
            | Self::Fmaf32
            | Self::Fmaf64
            // Compact constant-table decoders.
            | Self::HexU8
            | Self::HexU8Tuples
            | Self::HexU64
            | Self::Av46Pairs
            // Zero-callback typed heap and NativeVec helpers.
            | Self::TBoxNewTracked
            | Self::TBoxNewBlk
            | Self::TBoxNewBlkTracked
            | Self::TAllocTaBlk
            | Self::TAllocArrBlk
            | Self::TReallocTa
            | Self::TReallocTaChecked
            | Self::TReallocArr
            | Self::TReallocArrChecked
            | Self::TDeallocMaybe
            | Self::NvGrowU8
            | Self::NvGrowI8
            | Self::NvGrowU16
            | Self::NvGrowI16
            | Self::NvGrowU32
            | Self::NvGrowI32
            | Self::NvGrowF32
            | Self::NvGrowF64
            | Self::NvWithCapU8
            | Self::NvWithCapI8
            | Self::NvWithCapU16
            | Self::NvWithCapI16
            | Self::NvWithCapU32
            | Self::NvWithCapI32
            | Self::NvWithCapF32
            | Self::NvWithCapF64
            | Self::NvZeroedU8
            | Self::NvZeroedI8
            | Self::NvZeroedU16
            | Self::NvZeroedI16
            | Self::NvZeroedU32
            | Self::NvZeroedI32
            | Self::NvZeroedF32
            | Self::NvZeroedF64
            | Self::NvReserveU8
            | Self::NvReserveI8
            | Self::NvReserveU16
            | Self::NvReserveI16
            | Self::NvReserveU32
            | Self::NvReserveI32
            | Self::NvReserveF32
            | Self::NvReserveF64
            | Self::NvZeroedArrP
            | Self::NvWithCapArr
            | Self::NvZeroedArr
            | Self::NvBoxTrackArr
            | Self::NvBoxTrackSlot
            | Self::NvFromRawTa
            | Self::NvFromRawArr
            | Self::NvGrowOneArr
            | Self::NvReserveArr
            | Self::NvTryReserveTa
            | Self::NvTryReserveArr
            | Self::NvShrinkTa
            | Self::NvShrinkArr
            // Pointer bitops, Rc<str> recovery, and World-2 fixed-length linear heap helpers.
            | Self::PtrMask
            | Self::PtrBitop
            | Self::RcStrFromRaw
            | Self::RcStrToRaw
            | Self::RcRawMap
            | Self::RcRawGet
            | Self::RcDeadCell
            | Self::RcBind
            | Self::RcDetachClone
            | Self::RcTryTake
            | Self::RcTombstone
            | Self::W2Alloc
            | Self::W2AllocZeroed
            | Self::W2Static
            | Self::W2Realloc
            | Self::W2Dealloc
            | Self::W2CheckLive
            | Self::W2LoadI8
            | Self::W2LoadU8
            | Self::W2LoadI16
            | Self::W2LoadU16
            | Self::W2LoadI32
            | Self::W2LoadU32
            | Self::W2LoadF32
            | Self::W2LoadF64
            | Self::W2LoadI64
            | Self::W2LoadU64
            | Self::W2StoreI8
            | Self::W2StoreI16
            | Self::W2StoreI32
            | Self::W2StoreF32
            | Self::W2StoreF64
            | Self::W2StoreI64
            | Self::W2Halloc
            | Self::W2Hget
            | Self::W2Hset
            | Self::W2Hdrop
            | Self::W2Slice
            | Self::W2SpPush
            | Self::W2SpPop
            | Self::W2SpMark
            | Self::W2SetAllRaw
            // Zero-callback internal (`_*`) callable runtime helpers.
            | Self::AddrMint
            | Self::AddrResolve
            | Self::BlkGet
            | Self::BstrIsAscii
            | Self::BstrIsAsciiRange
            | Self::Bytes
            | Self::Dangling
            | Self::ElementView
            | Self::ExtractFieldBack
            | Self::FieldView
            | Self::FlattenView
            | Self::HeapBlock
            | Self::NvEa
            | Self::NvEt
            | Self::PodElemViewInternal
            | Self::Register
            | Self::ScalarView
            | Self::UnscaleRefuseView => true,

            // Diverging aborts (handled separately by `verify_ast::is_diverging_call`).
            Self::AllocError
            | Self::JsAbort
            // Closure/callback-invoking helpers (fail closed).
            | Self::ArrRepeatFn
            | Self::PodUnprojectOr
            | Self::UnprojectFieldOr
            | Self::PodStrideView
            | Self::PodView
            | Self::UninitCast
            | Self::Scale
            | Self::Unscale
            | Self::UnscaleScalar
            | Self::UnscaleUninit
            | Self::Unscale1Ind
            | Self::Retype
            | Self::RetypeRc
            | Self::TAllocArr
            | Self::TAllocZ
            | Self::CopySlow
            | Self::OpaqueCopy
            | Self::RetypeInternal
            | Self::SplitInit
            | Self::T1Clone
            | Self::BtHas
            | Self::BtFind
            | Self::BtGet
            | Self::BtSet
            | Self::BtDel
            | Self::BtRange
            | Self::BtIterDrop
            | Self::BtClone
            | Self::BtClear
            | Self::SliceSortVal
            | Self::SliceSortInd
            | Self::NvZeroedArrFnP
            | Self::NvZeroedArrFnTrackedP
            | Self::NvZeroedArrFn
            | Self::NvZeroedArrFnTracked
            | Self::BstrSub
            | Self::BstrSubFrom
            | Self::BstrSubTo
            // Host, I/O, JS-boundary, catchable-throwing, callback-bridge, and HostBox helpers.
            | Self::MapKeys
            | Self::MapValues
            | Self::U8ArrayFromBytes
            | Self::JsNowMs
            | Self::JsEpochMs
            | Self::JsGetrandomBytes
            | Self::JsRofsOp
            | Self::JsRofsTake
            | Self::JsLogI32
            | Self::JsLogI64
            | Self::JsLogF64
            | Self::JsLogBool
            | Self::JsLogStr
            | Self::JsEprintStr
            | Self::CapOverflow
            | Self::JsPanicError
            | Self::JsCatchUnwind
            | Self::BstrUtf8Bytes
            | Self::BstrStrIn
            | Self::FstrStrIn
            | Self::BstrRef
            | Self::BstrRefIn
            | Self::U8ArrayLength
            | Self::U8ArrayIntoBytes
            | Self::HostAdd
            | Self::HostSpawn
            | Self::HostTry
            | Self::HostFuturePromise
            | Self::HostIsError
            | Self::HostBadRead
            | Self::HostLocalWaker
            | Self::HostTask
            | Self::Settled
            | Self::CbFn
            | Self::CbReplace
            | Self::CbMut
            | Self::CbOnce
            | Self::CbDisposable
            | Self::CbScoped
            | Self::CbScopedMut
            | Self::CbScopedOnce
            | Self::BoxNew
            | Self::BoxReplace
            | Self::BoxRef
            | Self::BoxMut
            | Self::BoxVal
            | Self::BoxValNstr
            | Self::BoxTake
            | Self::BoxDrop
            | Self::BoxAlive
            | Self::NvToArr
            // Non-callable tables and hooks.
            | Self::Addrs
            | Self::AddrNext
            | Self::AddrOnGrow
            | Self::AddrOnTransfer
            | Self::BcF32
            | Self::BcF64
            | Self::BcI32
            | Self::BcU32
            | Self::Blocks
            | Self::Boxes
            | Self::BsubOf
            | Self::BsubProp
            | Self::BtRes
            | Self::Bv
            | Self::BvEnable
            | Self::ChunkViewOf
            | Self::ElementViewOf
            | Self::FieldViewOf
            | Self::FlattenViewOf
            | Self::FnAddrs
            | Self::FmOf
            | Self::FreshBlks
            | Self::InstallDevtoolsFormatters
            | Self::LiveAddrs
            | Self::NvAliasOf
            | Self::Offset0Of
            | Self::Op
            | Self::OpaqueBytes
            | Self::PodByteViews
            | Self::PodDv
            | Self::PodElemViewOf
            | Self::PodUnbyteOf
            | Self::PodUnelemOf
            | Self::PodViewOf
            | Self::RegionOf
            | Self::Rg
            | Self::ScalarViewOf
            | Self::SignViewOf
            | Self::SplitOf
            | Self::StrMemoTag
            | Self::UnbyteElemOf
            | Self::UnelemElemOf
            | Self::UninitBlocks
            | Self::UninitOwner
            | Self::UnscaleRefuseOf
            | Self::UnwindPanic
            | Self::W2Enable
            | Self::W2State
            | Self::W2U8
            | Self::W2I8
            | Self::W2I16
            | Self::W2U16
            | Self::W2I32
            | Self::W2U32
            | Self::W2F32
            | Self::W2F64
            | Self::W2Dv
            | Self::W2Live => false,
        }
    }
}

/// Returns `true` iff `name` is a known callable sysroot runtime symbol that cannot raise a
/// catchable JavaScript exception (any panic/abort helper here throws an uncatchable `AbortError`,
/// which every `TryCatch` handler rethrows immediately without running `Drop`s).
///
/// Consulted ONLY for `Callee::Runtime { sysroot: true, .. }`.
#[must_use]
pub fn is_non_throwing_sysroot_member(name: &str) -> bool {
    RtSymbol::from_name(name).is_some_and(|sym| sym.is_callable() && !sym.effects().may_throw())
}

/// Returns `true` iff `name` is a known callable runtime symbol with [`EffectMask::PURE`] (zero
/// heap reads/writes, zero allocations, never throws, never diverges).
#[must_use]
pub fn is_pure_runtime_member(name: &str) -> bool {
    RtSymbol::from_name(name).is_some_and(|sym| sym.is_callable() && sym.effects().is_pure())
}

/// Returns `true` iff `name` is a known representation-opaque sysroot runtime symbol (never
/// inspects `.TAG` or struct field names and never exposes Rust values across the JS host
/// boundary).
#[must_use]
pub fn is_repr_opaque_sysroot_member(name: &str) -> bool {
    RtSymbol::from_name(name).is_some_and(RtSymbol::is_repr_opaque)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use mires_object::jslex::{self, TokenKind};

    use super::*;
    use crate::runtime_shim;

    /// All 15 ES6 `Math.<method>` sysroot runtime helpers from `lower::js::intrinsics`.
    const MATH_HELPERS: &[&str] = &[
        "__mires_math_tan",
        "__mires_math_atan",
        "__mires_math_atan2",
        "__mires_math_asin",
        "__mires_math_acos",
        "__mires_math_sinh",
        "__mires_math_cosh",
        "__mires_math_tanh",
        "__mires_math_asinh",
        "__mires_math_acosh",
        "__mires_math_atanh",
        "__mires_math_cbrt",
        "__mires_math_expm1",
        "__mires_math_log1p",
        "__mires_math_hypot",
    ];

    /// Parses the formal parameter count of a top-level `globalThis.__rt.<name> = <rhs>` statement
    /// in `runtime/shim.js`, returning `None` for non-callable tables/constants/objects.
    fn parse_shim_formal_arity(statement: &str) -> Option<u8> {
        let mut tokens: Vec<(TokenKind, &str)> = Vec::new();
        jslex::for_each_non_trivia_token(statement, |tok, text| {
            tokens.push((tok.kind, text));
        });
        // Skip leading `globalThis . __rt . <name> =`.
        let eq_idx = tokens
            .iter()
            .position(|&(kind, text)| kind == TokenKind::Punct && text == "=")?;
        let rhs = &tokens[eq_idx + 1..];
        parse_arrow_arity(rhs).or_else(|| parse_iife_returned_arrow_arity(rhs))
    }

    fn parse_arrow_arity(tokens: &[(TokenKind, &str)]) -> Option<u8> {
        let mut idx = 0;
        if tokens.get(idx) == Some(&(TokenKind::Ident, "async")) {
            idx += 1;
        }
        match *tokens.get(idx)? {
            (TokenKind::Ident, _) => {
                (tokens.get(idx + 1) == Some(&(TokenKind::Punct, "=>"))).then_some(1)
            }
            (TokenKind::Punct, "(") => {
                let close = find_matching_paren(tokens, idx)?;
                if tokens.get(close + 1) != Some(&(TokenKind::Punct, "=>")) {
                    return None;
                }
                let inner = &tokens[idx + 1..close];
                if inner.is_empty() {
                    return Some(0);
                }
                let mut depth = 0usize;
                let mut count: u8 = 1;
                for &(kind, text) in inner {
                    if kind == TokenKind::Punct {
                        match text {
                            "(" | "[" | "{" => depth += 1,
                            ")" | "]" | "}" => depth = depth.saturating_sub(1),
                            "," if depth == 0 => count += 1,
                            _ => {}
                        }
                    }
                }
                Some(count)
            }
            _ => None,
        }
    }

    /// Handles IIFE-initialized functions such as `resolve_addr = (() => { ... return (a, b) => ... })()`.
    fn parse_iife_returned_arrow_arity(tokens: &[(TokenKind, &str)]) -> Option<u8> {
        if tokens.first() != Some(&(TokenKind::Punct, "(")) {
            return None;
        }
        let outer_close = find_matching_paren(tokens, 0)?;
        if tokens.get(outer_close + 1) != Some(&(TokenKind::Punct, "(")) {
            return None;
        }
        let inner = &tokens[1..outer_close];
        // Expect `(...) => { ... }`.
        let mut idx = 0;
        if inner.get(idx) == Some(&(TokenKind::Punct, "(")) {
            idx = find_matching_paren(inner, idx)? + 1;
        } else if matches!(inner.get(idx), Some(&(TokenKind::Ident, _))) {
            idx += 1;
        } else {
            return None;
        }
        if inner.get(idx) != Some(&(TokenKind::Punct, "=>"))
            || inner.get(idx + 1) != Some(&(TokenKind::Punct, "{"))
        {
            return None;
        }
        let body = &inner[idx + 2..];
        let mut brace_depth = 0usize;
        let mut paren_depth = 0usize;
        for (i, &(kind, text)) in body.iter().enumerate() {
            if kind == TokenKind::Punct {
                match text {
                    "{" => brace_depth += 1,
                    "}" => {
                        if brace_depth == 0 {
                            break;
                        }
                        brace_depth -= 1;
                    }
                    "(" => paren_depth += 1,
                    ")" => paren_depth = paren_depth.saturating_sub(1),
                    _ => {}
                }
                continue;
            }
            if brace_depth == 0 && paren_depth == 0 && kind == TokenKind::Ident && text == "return"
            {
                return parse_arrow_arity(&body[i + 1..]);
            }
        }
        None
    }

    fn find_matching_paren(tokens: &[(TokenKind, &str)], open: usize) -> Option<usize> {
        let mut depth = 0usize;
        for (i, &(kind, text)) in tokens.iter().enumerate().skip(open) {
            if kind == TokenKind::Punct {
                if text == "(" {
                    depth += 1;
                } else if text == ")" {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn round_trip_injectivity_and_partition_disjointness() {
        let mut seen_symbols = BTreeSet::new();
        let mut seen_names = BTreeSet::new();

        for &helper in ShimHelper::ALL {
            let sym = RtSymbol::Shim(helper);
            assert!(
                seen_symbols.insert(sym),
                "duplicate variant in ShimHelper::ALL: {helper:?}"
            );
            let name = helper.js_name();
            assert!(!name.is_empty(), "empty js_name for {helper:?}");
            assert!(
                seen_names.insert(name),
                "duplicate js_name `{name}` for {helper:?}"
            );
            assert_eq!(helper.name(), name);
            assert_eq!(ShimHelper::from_name(name), Some(helper));
            assert_eq!(helper.to_string(), name);
            assert_eq!(RtSymbol::from_name(name), Some(sym));
            assert_eq!(sym.js_name(), name);
            assert_eq!(sym.to_string(), name);
            assert_eq!(helper.effects(), sym.effects());
            assert_eq!(helper.is_repr_opaque(), sym.is_repr_opaque());
            assert!(sym.is_shim_member());
            assert_eq!(helper.arity(), sym.arity());
        }

        for &math in MathHelper::ALL {
            let sym = RtSymbol::Math(math);
            assert!(
                seen_symbols.insert(sym),
                "duplicate variant in MathHelper::ALL: {math:?}"
            );
            let name = math.js_name();
            assert!(!name.is_empty(), "empty js_name for {math:?}");
            assert!(
                seen_names.insert(name),
                "duplicate js_name `{name}` for {math:?}"
            );
            assert_eq!(MathHelper::from_name(name), Some(math));
            assert_eq!(math.to_string(), name);
            assert_eq!(RtSymbol::from_name(name), Some(sym));
            assert_eq!(sym.js_name(), name);
            assert_eq!(sym.to_string(), name);
            assert_eq!(math.effects(), sym.effects());
            assert!(sym.is_repr_opaque());
            assert!(!sym.is_shim_member());
            assert_eq!(Some(math.arity()), sym.arity());
        }

        assert_eq!(
            seen_symbols.len(),
            ShimHelper::ALL.len() + MathHelper::ALL.len(),
            "RtSymbol must be the exact disjoint union of ShimHelper and MathHelper"
        );
        assert_eq!(ShimHelper::from_name(""), None);
        assert_eq!(ShimHelper::from_name("unknown_helper"), None);
        assert_eq!(RtSymbol::from_name(""), None);
        assert_eq!(RtSymbol::from_name("unknown_helper"), None);
    }

    #[test]
    fn shim_helper_lockstep_coverage_disjointness_and_arity_against_shim_js() {
        let shim = runtime_shim::shim();

        // 1) EVERY `ShimHelper` variant MUST exist in `runtime/shim.js`, and its declared
        //    callable status + max arity MUST match the actual formal parameter count parsed from
        //    `runtime/shim.js`.
        for &helper in ShimHelper::ALL {
            let name = helper.js_name();
            let stmt = shim.members.get(name).unwrap_or_else(|| {
                panic!("ShimHelper::{helper:?} (`{name}`) is missing from runtime/shim.js")
            });
            let parsed_arity = parse_shim_formal_arity(stmt);
            match helper.arity() {
                Some(range) => {
                    assert!(
                        range.start() <= range.end(),
                        "ShimHelper::{helper:?} (`{name}`) has inverted arity range {range:?}"
                    );
                    assert_eq!(
                        parsed_arity,
                        Some(*range.end()),
                        "ShimHelper::{helper:?} (`{name}`) max arity {} disagrees with runtime/shim.js formal parameter count {:?}",
                        range.end(),
                        parsed_arity,
                    );
                }
                None => {
                    assert_eq!(
                        parsed_arity, None,
                        "ShimHelper::{helper:?} (`{name}`) is marked non-callable, but runtime/shim.js defines a callable function with {parsed_arity:?} params"
                    );
                }
            }
        }

        // 2) NO `MathHelper` variant may accidentally collide with a `runtime/shim.js` member.
        for &math in MathHelper::ALL {
            let name = math.js_name();
            assert!(
                !shim.members.contains_key(name),
                "MathHelper::{math:?} (`{name}`) collides with a runtime/shim.js member"
            );
        }

        // 3) EVERY public (non-`_`-prefixed) member in `runtime/shim.js` MUST be registered in
        //    `ShimHelper` so adding a helper to `runtime/shim.js` without updating the registry
        //    immediately fails tests.
        let unregistered_public: Vec<&str> = shim
            .members
            .keys()
            .map(String::as_str)
            .filter(|name| !name.starts_with('_') && ShimHelper::from_name(name).is_none())
            .collect();
        assert!(
            unregistered_public.is_empty(),
            "public runtime/shim.js helpers missing from ShimHelper: {unregistered_public:?}"
        );
    }

    #[test]
    fn non_throwing_sysroot_members_match_callable_non_throwing_registry_and_reject_throwing() {
        for &helper in ShimHelper::ALL {
            let expected = helper.is_callable() && !helper.effects().may_throw();
            assert_eq!(
                is_non_throwing_sysroot_member(helper.js_name()),
                expected,
                "is_non_throwing_sysroot_member mismatch for `{}`",
                helper.js_name()
            );
        }
        for excluded in [
            "bstr_utf8_bytes",
            "bstr_str_in",
            "fstr_str_in",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_sub",
            "bstr_sub_from",
            "bstr_sub_to",
            "js_panic_error",
            "js_catch_unwind",
            "u8array_length",
            "u8array_into_bytes",
            "host_add",
            "host_spawn",
            "arr_repeat_fn",
            "slice_sort_val",
            "slice_sort_ind",
            "_boxes",
            "_blocks",
            "unknown_member",
        ] {
            assert!(
                !is_non_throwing_sysroot_member(excluded),
                "throwing/non-callable/unknown helper `{excluded}` must never be non-throwing"
            );
        }
    }

    #[test]
    fn repr_opaque_metadata_matches_boundary_and_primitive_invariants() {
        for opaque in [
            "alloc",
            "dealloc",
            "realloc",
            "write_bytes",
            "compare_bytes",
            "strlen",
            "t_alloc_arr",
            "t_alloc_z",
            "t_box_new_blk",
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
            "_put",
            "_put_tracked",
            "nstr_into_vec",
            "nstr_ascii_lower",
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "bstr_bytes_const",
            "bstr_of",
            "bstr_sub",
            "bstr_slice",
            "bstr_cmp_range",
            "bstr_cmp_ptr",
            "ptr_cmp_bstr",
            "bstr_eq_arr",
            "bstr_copy_to",
            "addr_diff",
            "ptr_align_mask",
            "sync_boxes",
            "slice_sort_val",
            "slice_sort_ind",
            "slice_sort_str",
            "nv_grow_u32",
            "__mires_math_tan",
        ] {
            assert!(
                is_repr_opaque_sysroot_member(opaque),
                "expected `{opaque}` to be repr_opaque"
            );
        }
        for boundary in [
            "host_try",
            "host_spawn",
            "host_future_promise",
            "host_str_to_lowercase",
            "host_str_to_uppercase",
            "bstr_boundary",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_str_in",
            "fstr_str_in",
            "bstr_utf8_bytes",
            "box_ref",
            "box_mut",
            "box_val",
            "box_val_nstr",
            "pod_view",
            "field_ptr",
            "unknown_member",
        ] {
            assert!(
                !is_repr_opaque_sysroot_member(boundary),
                "boundary/layout-sensitive helper `{boundary}` must NOT be repr_opaque"
            );
        }
    }

    #[test]
    fn all_fifteen_math_helpers_are_strictly_pure_and_non_throwing() {
        assert_eq!(MathHelper::ALL.len(), 15);
        for &name in MATH_HELPERS {
            let helper = MathHelper::from_name(name)
                .unwrap_or_else(|| panic!("missing MathHelper variant for `{name}`"));
            assert_eq!(RtSymbol::from_name(name), Some(RtSymbol::Math(helper)));
            let effects = helper.effects();
            assert_eq!(effects, EffectMask::PURE, "`{name}` must be PURE");
            assert!(effects.is_pure());
            assert!(!effects.may_throw());
            assert!(!effects.writes_heap());
            assert!(!effects.reads_heap());
            assert!(!effects.allocates());
            assert!(!effects.diverges());
            assert!(is_pure_runtime_member(name));
            assert!(is_non_throwing_sysroot_member(name));
            assert!(is_repr_opaque_sysroot_member(name));
            assert_eq!(
                name.strip_prefix("__mires_math_"),
                Some(helper.es_method()),
                "es_method mismatch for `{name}`"
            );
        }
    }

    #[test]
    fn effect_mask_bit_predicates_and_core_helper_classifications() {
        assert!(EffectMask::PURE.is_pure());
        assert!(!EffectMask::PURE.may_throw());
        assert!(!EffectMask::PURE.writes_heap());

        let combined = EffectMask::READS_HEAP | EffectMask::WRITES_HEAP | EffectMask::ALLOCATES;
        assert!(!combined.is_pure());
        assert!(combined.reads_heap());
        assert!(combined.writes_heap());
        assert!(combined.allocates());
        assert!(!combined.may_throw());
        assert!(!combined.diverges());
        assert!(combined.contains(EffectMask::READS_HEAP | EffectMask::WRITES_HEAP));
        assert!(!combined.contains(EffectMask::MAY_THROW));

        for helper in [
            ShimHelper::Alloc,
            ShimHelper::AllocZeroed,
            ShimHelper::Realloc,
            ShimHelper::Dealloc,
            ShimHelper::Put,
            ShimHelper::Overwrite,
            ShimHelper::Box,
            ShimHelper::Addr,
        ] {
            assert!(
                helper.effects().writes_heap(),
                "{helper:?} must mark WRITES_HEAP"
            );
            assert!(
                !helper.effects().may_throw(),
                "{helper:?} must not mark MAY_THROW"
            );
            assert!(!helper.effects().is_pure(), "{helper:?} must not be PURE");
            assert!(RtSymbol::Shim(helper).is_shim_member());
        }
        assert!(ShimHelper::AllocError.effects().diverges());
        assert!(ShimHelper::JsAbort.effects().diverges());
        assert!(!ShimHelper::JsAbort.effects().may_throw());
        assert!(ShimHelper::CapOverflow.effects().may_throw());
        assert!(ShimHelper::CapOverflow.effects().diverges());
        assert!(ShimHelper::JsPanicError.effects().may_throw());
        assert!(!ShimHelper::Sfp.effects().is_pure());
        assert!(!ShimHelper::Sfp.effects().may_throw());

        for pure in [
            "f2i",
            "f2i_big",
            "i2f32_big",
            "utf8_byte_len",
            "utf8_cmp_utf16",
        ] {
            assert!(is_pure_runtime_member(pure), "`{pure}` should be PURE");
        }

        for (helper, expected_arity) in [
            (ShimHelper::HexU8, 1..=1),
            (ShimHelper::HexU8Tuples, 2..=2),
            (ShimHelper::HexU64, 1..=1),
            (ShimHelper::Av46Pairs, 1..=1),
        ] {
            assert_eq!(helper.effects(), EffectMask::ALLOCATES);
            assert!(!helper.effects().may_throw());
            assert!(!helper.effects().writes_heap());
            assert!(!helper.effects().reads_heap());
            assert!(helper.is_repr_opaque());
            assert_eq!(helper.arity(), Some(expected_arity));
            assert!(is_non_throwing_sysroot_member(helper.js_name()));
        }
        assert_eq!(
            ShimHelper::BstrSlice.effects(),
            EffectMask::READS_HEAP | EffectMask::ALLOCATES
        );
        assert!(!ShimHelper::BstrSlice.effects().may_throw());
        assert!(!ShimHelper::BstrSlice.effects().writes_heap());
        assert!(ShimHelper::BstrSlice.is_repr_opaque());
        assert_eq!(ShimHelper::BstrSlice.arity(), Some(2..=3));
        assert!(is_non_throwing_sysroot_member("bstr_slice"));
    }

    type LexToken<'a> = (TokenKind, &'a str);
    type ParsedShimFn<'a> = (Vec<&'a str>, &'a [LexToken<'a>]);

    /// Parses `(formal_params, body_tokens)` for a top-level `globalThis.__rt.<name> = <rhs>`
    /// arrow or IIFE-returned arrow in `runtime/shim.js`.
    fn parse_shim_params_and_body<'a>(tokens: &'a [LexToken<'a>]) -> Option<ParsedShimFn<'a>> {
        let eq_idx = tokens
            .iter()
            .position(|&(kind, text)| kind == TokenKind::Punct && text == "=")?;
        let rhs = &tokens[eq_idx + 1..];
        parse_arrow_params_and_body(rhs).or_else(|| parse_iife_params_and_body(rhs))
    }

    fn parse_arrow_params_and_body<'a>(tokens: &'a [LexToken<'a>]) -> Option<ParsedShimFn<'a>> {
        let mut idx = 0;
        if tokens.get(idx) == Some(&(TokenKind::Ident, "async")) {
            idx += 1;
        }
        match *tokens.get(idx)? {
            (TokenKind::Ident, name) => {
                if tokens.get(idx + 1) == Some(&(TokenKind::Punct, "=>")) {
                    Some((vec![name], &tokens[idx + 2..]))
                } else {
                    None
                }
            }
            (TokenKind::Punct, "(") => {
                let close = find_matching_paren(tokens, idx)?;
                if tokens.get(close + 1) != Some(&(TokenKind::Punct, "=>")) {
                    return None;
                }
                let inner = &tokens[idx + 1..close];
                let mut params = Vec::new();
                let mut depth = 0usize;
                let mut expect_param = true;
                for &(kind, text) in inner {
                    if kind == TokenKind::Punct {
                        match text {
                            "(" | "[" | "{" => depth += 1,
                            ")" | "]" | "}" => depth = depth.saturating_sub(1),
                            "," if depth == 0 => expect_param = true,
                            "=" if depth == 0 => expect_param = false,
                            _ => {}
                        }
                        continue;
                    }
                    if depth == 0 && expect_param && kind == TokenKind::Ident {
                        params.push(text);
                        expect_param = false;
                    }
                }
                Some((params, &tokens[close + 2..]))
            }
            _ => None,
        }
    }

    fn parse_iife_params_and_body<'a>(tokens: &'a [LexToken<'a>]) -> Option<ParsedShimFn<'a>> {
        if tokens.first() != Some(&(TokenKind::Punct, "(")) {
            return None;
        }
        let outer_close = find_matching_paren(tokens, 0)?;
        if tokens.get(outer_close + 1) != Some(&(TokenKind::Punct, "(")) {
            return None;
        }
        let inner = &tokens[1..outer_close];
        let mut idx = 0;
        if inner.get(idx) == Some(&(TokenKind::Punct, "(")) {
            idx = find_matching_paren(inner, idx)? + 1;
        } else if matches!(inner.get(idx), Some(&(TokenKind::Ident, _))) {
            idx += 1;
        } else {
            return None;
        }
        if inner.get(idx) != Some(&(TokenKind::Punct, "=>"))
            || inner.get(idx + 1) != Some(&(TokenKind::Punct, "{"))
        {
            return None;
        }
        let body = &inner[idx + 2..];
        let mut brace_depth = 0usize;
        let mut paren_depth = 0usize;
        for (i, &(kind, text)) in body.iter().enumerate() {
            if kind == TokenKind::Punct {
                match text {
                    "{" => brace_depth += 1,
                    "}" => {
                        if brace_depth == 0 {
                            break;
                        }
                        brace_depth -= 1;
                    }
                    "(" => paren_depth += 1,
                    ")" => paren_depth = paren_depth.saturating_sub(1),
                    _ => {}
                }
                continue;
            }
            if brace_depth == 0 && paren_depth == 0 && kind == TokenKind::Ident && text == "return"
            {
                return parse_arrow_params_and_body(&body[i + 1..]);
            }
        }
        None
    }

    #[test]
    fn scratch_safe_leaf_lockstep_and_fail_closed_invariants() {
        let shim = runtime_shim::shim();
        // Compiler-generated clone/zero closure helpers audited to never invoke user Rust code or
        // mutate `$r1..$rN` / `$__mires_i64_*`.
        const ALLOWED_COMPILER_CLOSURE_HELPERS: &[ShimHelper] = &[
            ShimHelper::Copy,
            ShimHelper::CopyNonoverlapping,
            ShimHelper::WriteBytes,
        ];
        // Internal runtime helpers that dispatch user callbacks or re-enter Rust code.
        const FORBIDDEN_CALLBACK_DISPATCHERS: &[&str] = &[
            "_bt_cmp",
            "_bt_bs",
            "bt_iter_drop",
            "js_catch_unwind",
            "host_try",
            "host_spawn",
            "host_future_promise",
        ];

        for &helper in ShimHelper::ALL {
            if !helper.is_scratch_safe_leaf() {
                continue;
            }
            let name = helper.js_name();
            assert!(
                helper.is_callable(),
                "ShimHelper::{helper:?} (`{name}`) is scratch_safe_leaf but non-callable"
            );
            let stmt = shim.members.get(name).unwrap_or_else(|| {
                panic!("ShimHelper::{helper:?} (`{name}`) missing from runtime/shim.js")
            });
            let mut tokens: Vec<(TokenKind, &str)> = Vec::new();
            jslex::for_each_non_trivia_token(stmt, |tok, text| {
                tokens.push((tok.kind, text));
            });
            let (params, body) = parse_shim_params_and_body(&tokens).unwrap_or_else(|| {
                panic!(
                    "ShimHelper::{helper:?} (`{name}`) could not parse params/body from runtime/shim.js"
                )
            });
            let param_set: BTreeSet<&str> = params.into_iter().collect();
            let allow_param_call = ALLOWED_COMPILER_CLOSURE_HELPERS.contains(&helper);

            for i in 0..body.len() {
                let (kind, text) = body[i];
                if kind != TokenKind::Ident {
                    continue;
                }
                assert!(
                    !FORBIDDEN_CALLBACK_DISPATCHERS.contains(&text),
                    "ShimHelper::{helper:?} (`{name}`) is marked is_scratch_safe_leaf, \
                     but references callback dispatcher `{text}` in runtime/shim.js"
                );
                if allow_param_call || !param_set.contains(text) {
                    continue;
                }
                let prev_is_dot = i > 0 && body[i - 1] == (TokenKind::Punct, ".");
                if prev_is_dot {
                    continue;
                }
                let direct_call = body.get(i + 1) == Some(&(TokenKind::Punct, "("));
                let method_call = body.get(i + 1) == Some(&(TokenKind::Punct, "."))
                    && matches!(body.get(i + 2), Some(&(TokenKind::Ident, "call" | "apply")))
                    && body.get(i + 3) == Some(&(TokenKind::Punct, "("));
                assert!(
                    !direct_call && !method_call,
                    "ShimHelper::{helper:?} (`{name}`) is marked is_scratch_safe_leaf, \
                     but invokes formal parameter `{text}` in runtime/shim.js"
                );
            }
        }

        // Spot-check key leaf slot/pointer/linear-memory helpers that must be scratch-safe.
        for safe in [
            ShimHelper::Put,
            ShimHelper::PutTracked,
            ShimHelper::Overwrite,
            ShimHelper::TrackElem,
            ShimHelper::TrackField,
            ShimHelper::Prefix,
            ShimHelper::Unproject,
            ShimHelper::NotePrefix,
            ShimHelper::FieldPtr,
            ShimHelper::Offset,
            ShimHelper::PtrEq,
            ShimHelper::WriteArray,
            ShimHelper::W2LoadI32,
            ShimHelper::W2StoreI32,
            ShimHelper::Box,
            ShimHelper::Sfp,
            ShimHelper::T1New,
            ShimHelper::T1PutU32,
            ShimHelper::Alloc,
            ShimHelper::Copy,
            ShimHelper::CopyNonoverlapping,
            ShimHelper::WriteBytes,
            ShimHelper::SyncBoxes,
        ] {
            assert!(
                safe.is_scratch_safe_leaf(),
                "expected ShimHelper::{safe:?} (`{}`) to be scratch-safe leaf",
                safe.js_name()
            );
        }

        // Spot-check callback-invoking, diverging, host-boundary, and non-callable helpers that
        // MUST fail closed (`false`).
        for unsafe_helper in [
            ShimHelper::AllocError,
            ShimHelper::JsAbort,
            ShimHelper::ArrRepeatFn,
            ShimHelper::BtHas,
            ShimHelper::BtFind,
            ShimHelper::BtGet,
            ShimHelper::BtSet,
            ShimHelper::BtDel,
            ShimHelper::BtRange,
            ShimHelper::BtIterDrop,
            ShimHelper::BtClone,
            ShimHelper::BtClear,
            ShimHelper::SliceSortVal,
            ShimHelper::SliceSortInd,
            ShimHelper::T1Clone,
            ShimHelper::NvZeroedArrFn,
            ShimHelper::NvZeroedArrFnTracked,
            ShimHelper::JsCatchUnwind,
            ShimHelper::HostTry,
            ShimHelper::HostSpawn,
            ShimHelper::HostFuturePromise,
            ShimHelper::BoxMut,
            ShimHelper::BoxRef,
            ShimHelper::BoxDrop,
            ShimHelper::CbFn,
            ShimHelper::PodView,
            ShimHelper::BstrSub,
            ShimHelper::JsLogI32,
            ShimHelper::JsRofsOp,
            ShimHelper::Boxes,
            ShimHelper::Blocks,
            ShimHelper::BtRes,
        ] {
            assert!(
                !unsafe_helper.is_scratch_safe_leaf(),
                "ShimHelper::{unsafe_helper:?} (`{}`) MUST fail closed (not scratch-safe leaf)",
                unsafe_helper.js_name()
            );
        }
    }
}
