//! Canonical single-source typed registry for `__rt.*` runtime helpers, compiler-intercepted
//! sysroot operations, and ES6 `Math.*` intrinsics.
//!
//! This module partitions runtime symbols into three disjoint typed namespaces:
//!
//! * [`ShimHelper`] — every canonical `globalThis.__rt.<name>` helper or table defined in
//!   `runtime/shim.js`, carrying its [`EffectMask`], representation-opacity bit, and JS call arity
//!   range (`None` for non-callable tables/constants). Verified 1:1 against `runtime/shim.js` by
//!   unit tests (existence, reverse coverage of all public helpers, and exact max formal-parameter
//!   arity).
//! * [`SysrootOp`] — compiler-intercepted `extern "C"` / sysroot operation symbols that are
//!   lowered directly by the compiler and do **not** live in `runtime/shim.js` (also verified by
//!   unit tests to never collide with `runtime/shim.js`).
//! * [`MathHelper`] — the 15 `__mires_math_*` strictly pure ES6 `Math.<method>` intrinsics.
//!
//! [`RtSymbol`] wraps the three namespaces algebraically, and [`RtHelper`] provides the flat
//! backwards-compatible enum view delegating all metadata to [`RtSymbol`].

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
const ALLOC_DIVERGE: EffectMask = ALLOC.union(DIVERGE);

const READ_THROW: EffectMask = READ.union(THROW);
const WRITE_THROW: EffectMask = WRITE.union(THROW);
const ALLOC_THROW: EffectMask = ALLOC.union(THROW);
const READ_ALLOC_THROW: EffectMask = READ.union(ALLOC).union(THROW);
const READ_WRITE_THROW: EffectMask = READ.union(WRITE).union(THROW);
const WRITE_ALLOC_THROW: EffectMask = WRITE.union(ALLOC).union(THROW);
const READ_WRITE_ALLOC_THROW: EffectMask = READ.union(WRITE).union(ALLOC).union(THROW);
const THROW_DIVERGE: EffectMask = THROW.union(DIVERGE);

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
        sysroot {
            $( $y_var:ident => ($y_name:literal, $y_eff:expr, $y_opq:expr) ),* $(,)?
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

        /// Compiler-intercepted `extern "C"` / sysroot operation symbol that does **not** live in
        /// `runtime/shim.js`.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum SysrootOp {
            $( $y_var, )*
        }

        impl SysrootOp {
            /// Every canonical [`SysrootOp`] variant in declaration order.
            pub const ALL: &'static [Self] = &[$( Self::$y_var, )*];

            /// The canonical intercepted symbol name.
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    $( Self::$y_var => $y_name, )*
                }
            }

            /// Alias for [`Self::js_name`].
            #[must_use]
            pub const fn name(self) -> &'static str {
                self.js_name()
            }

            /// Decodes a compiler-intercepted sysroot symbol name into its [`SysrootOp`] variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name {
                    $( $y_name => Self::$y_var, )*
                    _ => return None,
                })
            }

            /// Returns the canonical [`EffectMask`] describing this operation's observable effects.
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                match self {
                    $( Self::$y_var => $y_eff, )*
                }
            }

            /// Returns `true` iff this sysroot operation is representation-opaque for enum/newtype
            /// specialization.
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                match self {
                    $( Self::$y_var => $y_opq, )*
                }
            }
        }

        impl fmt::Display for SysrootOp {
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
        /// [`ShimHelper`] (`runtime/shim.js`), [`SysrootOp`] (compiler-intercepted non-shim
        /// sysroot operations), and [`MathHelper`] (ES6 `Math.*` intrinsics).
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum RtSymbol {
            /// A canonical member defined in `runtime/shim.js`.
            Shim(ShimHelper),
            /// A compiler-intercepted sysroot operation not defined in `runtime/shim.js`.
            Sysroot(SysrootOp),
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
                if let Some(op) = SysrootOp::from_name(name) {
                    return Some(Self::Sysroot(op));
                }
                MathHelper::from_name(name).map(Self::Math)
            }

            /// The canonical symbol or `__rt.<name>` identifier.
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    Self::Shim(h) => h.js_name(),
                    Self::Sysroot(op) => op.js_name(),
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
                    Self::Sysroot(op) => op.effects(),
                    Self::Math(m) => m.effects(),
                }
            }

            /// Returns `true` iff this symbol is representation-opaque for enum/newtype
            /// specialization.
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                match self {
                    Self::Shim(h) => h.is_repr_opaque(),
                    Self::Sysroot(op) => op.is_repr_opaque(),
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
                    Self::Sysroot(_) | Self::Math(_) => true,
                }
            }

            /// Extracts the [`ShimHelper`] if this symbol is backed by `runtime/shim.js`.
            #[must_use]
            pub const fn as_shim(self) -> Option<ShimHelper> {
                match self {
                    Self::Shim(h) => Some(h),
                    Self::Sysroot(_) | Self::Math(_) => None,
                }
            }

            /// Extracts the [`SysrootOp`] if this symbol is a compiler-intercepted sysroot op.
            #[must_use]
            pub const fn as_sysroot(self) -> Option<SysrootOp> {
                match self {
                    Self::Sysroot(op) => Some(op),
                    Self::Shim(_) | Self::Math(_) => None,
                }
            }

            /// Extracts the [`MathHelper`] if this symbol is an ES6 `Math.*` intrinsic.
            #[must_use]
            pub const fn as_math(self) -> Option<MathHelper> {
                match self {
                    Self::Math(m) => Some(m),
                    Self::Shim(_) | Self::Sysroot(_) => None,
                }
            }

            /// Returns the call arity range when statically known (`Some` for callable
            /// [`ShimHelper`]s and [`MathHelper`]s; `None` for non-callable tables and
            /// compiler-intercepted [`SysrootOp`]s).
            #[must_use]
            pub const fn arity(self) -> Option<RangeInclusive<u8>> {
                match self {
                    Self::Shim(h) => h.arity(),
                    Self::Math(m) => Some(m.arity()),
                    Self::Sysroot(_) => None,
                }
            }
        }

        impl From<ShimHelper> for RtSymbol {
            fn from(value: ShimHelper) -> Self {
                Self::Shim(value)
            }
        }

        impl From<SysrootOp> for RtSymbol {
            fn from(value: SysrootOp) -> Self {
                Self::Sysroot(value)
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

        /// Flat backwards-compatible identity across all canonical [`ShimHelper`], [`SysrootOp`],
        /// and [`MathHelper`] symbols.
        ///
        /// New callers should prefer [`ShimHelper`], [`SysrootOp`], [`MathHelper`], or
        /// [`RtSymbol`] so `runtime/shim.js` membership is enforced at the type level.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum RtHelper {
            $( $s_var, )*
            $( $y_var, )*
            $( $m_var, )*
        }

        impl RtHelper {
            /// Every [`RtHelper`] variant in declaration order.
            pub const ALL: &'static [Self] = &[
                $( Self::$s_var, )*
                $( Self::$y_var, )*
                $( Self::$m_var, )*
            ];

            /// Projects this flat [`RtHelper`] into its partitioned [`RtSymbol`].
            #[must_use]
            pub const fn to_symbol(self) -> RtSymbol {
                match self {
                    $( Self::$s_var => RtSymbol::Shim(ShimHelper::$s_var), )*
                    $( Self::$y_var => RtSymbol::Sysroot(SysrootOp::$y_var), )*
                    $( Self::$m_var => RtSymbol::Math(MathHelper::$m_var), )*
                }
            }

            /// Lifts a partitioned [`RtSymbol`] into the flat [`RtHelper`] enum.
            #[must_use]
            pub const fn from_symbol(sym: RtSymbol) -> Self {
                match sym {
                    $( RtSymbol::Shim(ShimHelper::$s_var) => Self::$s_var, )*
                    $( RtSymbol::Sysroot(SysrootOp::$y_var) => Self::$y_var, )*
                    $( RtSymbol::Math(MathHelper::$m_var) => Self::$m_var, )*
                }
            }

            /// The JavaScript member name under `__rt.<name>` (or intercepted sysroot /
            /// `__mires_math_*` symbol name).
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                self.to_symbol().js_name()
            }

            /// Alias for [`Self::js_name`].
            #[must_use]
            pub const fn name(self) -> &'static str {
                self.js_name()
            }

            /// Decodes a runtime symbol name into its canonical [`RtHelper`] variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                RtSymbol::from_name(name).map(Self::from_symbol)
            }

            /// Returns the canonical [`EffectMask`] describing this helper's observable effects.
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                self.to_symbol().effects()
            }

            /// Returns `true` iff this symbol is representation-opaque for enum/newtype
            /// specialization.
            #[must_use]
            pub const fn is_repr_opaque(self) -> bool {
                self.to_symbol().is_repr_opaque()
            }

            /// Returns `true` iff this symbol is actually defined in `runtime/shim.js`.
            #[must_use]
            pub const fn is_shim_member(self) -> bool {
                self.to_symbol().is_shim_member()
            }

            /// Extracts the [`ShimHelper`] when this symbol is defined in `runtime/shim.js`.
            #[must_use]
            pub const fn as_shim(self) -> Option<ShimHelper> {
                self.to_symbol().as_shim()
            }

            /// Returns the known call arity range when statically defined.
            #[must_use]
            pub const fn arity(self) -> Option<RangeInclusive<u8>> {
                self.to_symbol().arity()
            }
        }

        impl From<RtSymbol> for RtHelper {
            fn from(value: RtSymbol) -> Self {
                Self::from_symbol(value)
            }
        }

        impl From<ShimHelper> for RtHelper {
            fn from(value: ShimHelper) -> Self {
                Self::from_symbol(RtSymbol::Shim(value))
            }
        }

        impl From<SysrootOp> for RtHelper {
            fn from(value: SysrootOp) -> Self {
                Self::from_symbol(RtSymbol::Sysroot(value))
            }
        }

        impl From<MathHelper> for RtHelper {
            fn from(value: MathHelper) -> Self {
                Self::from_symbol(RtSymbol::Math(value))
            }
        }

        impl From<RtHelper> for RtSymbol {
            fn from(value: RtHelper) -> Self {
                value.to_symbol()
            }
        }

        impl fmt::Display for RtHelper {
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
        Copy => ("copy", READ_WRITE_DIVERGE, true, arity!(3..=5)),
        CopyNonoverlapping => ("copy_nonoverlapping", READ_WRITE_DIVERGE, true, arity!(3..=5)),
        WriteBytes => ("write_bytes", WRITE_DIVERGE, true, arity!(3..=4)),
        CompareBytes => ("compare_bytes", READ_DIVERGE, true, arity!(3)),
        Overwrite => ("overwrite", READ_WRITE, true, arity!(2)),
        Put => ("_put", WRITE, true, arity!(3..=4)),
        PutTracked => ("_put_tracked", WRITE_ALLOC, true, arity!(3)),
        Box => ("box", READ_WRITE_ALLOC, true, arity!(1)),
        ArrRepeat => ("arr_repeat", ALLOC, true, arity!(2)),
        ArrRepeatFn => ("arr_repeat_fn", READ_ALLOC_THROW, false, arity!(2)),

        // -----------------------------------------------------------------------------------------
        // Pointer, slot, view, projection, scaling, POD, and address helpers
        // -----------------------------------------------------------------------------------------
        Prefix => ("prefix", READ_ALLOC_DIVERGE, true, arity!(3)),
        Unproject => ("unproject", READ_DIVERGE, true, arity!(2)),
        NotePrefix => ("note_prefix", READ_WRITE_ALLOC, true, arity!(2)),
        PodUnprojectOr => ("pod_unproject_or", READ_ALLOC_DIVERGE, false, arity!(3)),
        FieldPtr => ("field_ptr", READ_ALLOC_DIVERGE, false, arity!(2..=4)),
        UnprojectField => ("unproject_field", READ_DIVERGE, false, arity!(2)),
        UnprojectFieldOr => ("unproject_field_or", READ_ALLOC_DIVERGE, false, arity!(3)),
        PodStrideView => ("pod_stride_view", READ_ALLOC_DIVERGE, false, arity!(7)),
        PodView => ("pod_view", READ_WRITE_ALLOC, false, arity!(2..=3)),
        PodWindowSlot => ("pod_window_slot", READ_ALLOC, false, arity!(1..=2)),
        PodEnumPayload => ("pod_enum_payload", READ_ALLOC, false, arity!(2)),
        PodFieldUnwrap => ("pod_field_unwrap", READ_ALLOC, false, arity!(2..=3)),
        PodFieldByte => ("pod_field_byte", READ_ALLOC, false, arity!(2)),
        PodInitRef => ("pod_init_ref", READ_WRITE_ALLOC, false, arity!(2)),
        PodInitSlot => ("pod_init_slot", READ_WRITE_ALLOC, false, arity!(2)),
        PodByteView => ("pod_byte_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnbyteView => ("pod_unbyte_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        PodByteArrayView => ("pod_byte_array_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodByteArraySlice => ("pod_byte_array_slice", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodByteArrayRef => ("pod_byte_array_ref", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnbyteRef => ("pod_unbyte_ref", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        PodElemView => ("pod_elem_view", READ_WRITE_ALLOC, false, arity!(3..=4)),
        PodUnelemView => ("pod_unelem_view", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        PodElemArrayView => ("pod_elem_array_view", READ_WRITE_ALLOC, false, arity!(3)),
        PodElemArraySlice => ("pod_elem_array_slice", READ_WRITE_ALLOC, false, arity!(3)),
        PodElemArrayRef => ("pod_elem_array_ref", READ_WRITE_ALLOC, false, arity!(3)),
        PodUnelemRef => ("pod_unelem_ref", READ_WRITE_ALLOC_DIVERGE, false, arity!(3)),
        UninitCast => ("uninit_cast", READ_WRITE_ALLOC_DIVERGE, false, arity!(3..=4)),
        UnionField => ("union_field", READ_ALLOC_DIVERGE, false, arity!(2..=3)),
        Erase => ("erase", READ_ALLOC, true, arity!(2..=3)),
        EraseIndirect => ("erase_indirect", READ_WRITE_ALLOC_DIVERGE, true, arity!(1..=2)),
        EraseArray => ("erase_array", READ_WRITE_ALLOC_DIVERGE, true, arity!(2..=4)),
        Unref => ("unref", READ_WRITE_ALLOC, true, arity!(1)),
        Unscale => ("unscale", READ_WRITE_ALLOC_DIVERGE, true, arity!(3..=5)),
        UnscaleScalar => ("unscale_scalar", READ_WRITE_ALLOC_DIVERGE, true, arity!(4..=5)),
        UnscalePodScalar => ("unscale_pod_scalar", READ_WRITE_ALLOC_DIVERGE, true, arity!(5..=6)),
        UnscaleUninit => ("unscale_uninit", READ_WRITE_ALLOC_DIVERGE, true, arity!(3..=4)),
        Unscale1Ind => ("unscale_1_ind", READ_WRITE_ALLOC_DIVERGE, false, arity!(4)),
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
        OffsetFrom => ("offset_from", READ_DIVERGE, true, arity!(2)),
        PtrEq => ("ptr_eq", READ, true, arity!(2)),
        SlicePtrEq => ("slice_ptr_eq", READ, true, arity!(2)),
        FatPtrEq => ("fat_ptr_eq", READ, true, arity!(2)),
        PtrCmp => ("ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        SlicePtrCmp => ("slice_ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        FatPtrCmp => ("fat_ptr_cmp", READ_WRITE_DIVERGE, true, arity!(3)),
        Addr => ("addr", READ_WRITE, true, arity!(2)),
        AddrDiff => ("addr_diff", READ_WRITE, true, arity!(2..=3)),
        PtrAlignMask => ("ptr_align_mask", READ_WRITE, true, arity!(3)),
        ResolveAddr => ("resolve_addr", READ, true, arity!(1..=2)),
        PtrIsNull => ("ptr_is_null", READ, true, arity!(1..=2)),
        SliceFromParts => ("slice_from_parts", READ_WRITE_ALLOC_DIVERGE, true, arity!(2..=3)),
        Sfp => ("sfp", READ_ALLOC_DIVERGE, true, arity!(2)),
        ChunkSlice => ("chunk_slice", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        Thin => ("thin", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        TailRaw => ("tail_raw", READ_ALLOC_DIVERGE, true, arity!(1)),
        TailRef => ("tail_ref", READ_ALLOC_DIVERGE, true, arity!(1)),
        TailSlice => ("tail_slice", READ_ALLOC_DIVERGE, true, arity!(3)),
        TailSliceRaw => ("tail_slice_raw", READ_ALLOC_DIVERGE, true, arity!(2)),
        ReadArray => ("read_array", READ_ALLOC_DIVERGE, true, arity!(2)),
        ArrayRef => ("array_ref", READ_ALLOC_DIVERGE, true, arity!(2..=3)),
        WriteArray => ("write_array", READ_WRITE_DIVERGE, true, arity!(2..=4)),
        Unwindow => ("unwindow", READ_ALLOC_DIVERGE, true, arity!(1..=2)),
        UnwindowSlice => ("unwindow_slice", READ_ALLOC_DIVERGE, true, arity!(2)),
        ByteSliceRef => ("byte_slice_ref", READ_WRITE_ALLOC_DIVERGE, true, arity!(1..=2)),

        // -----------------------------------------------------------------------------------------
        // String, byte-string, StringBuilder, sorting, formatting, and parsing helpers
        // -----------------------------------------------------------------------------------------
        StrBytes => ("str_bytes", READ_ALLOC, true, arity!(1)),
        StrBytesMut => ("str_bytes_mut", READ_WRITE_ALLOC, true, arity!(1)),
        DetachStrMemo => ("detach_str_memo", WRITE, true, arity!(1)),
        BytesStr => ("bytes_str", READ_ALLOC, true, arity!(3)),
        StrLen => ("str_len", READ, true, arity!(1)),
        StrToLowercase => ("str_to_lowercase", READ_ALLOC, true, arity!(1)),
        StrToUppercase => ("str_to_uppercase", READ_ALLOC, true, arity!(1)),
        NstrWithCap => ("nstr_with_cap", ALLOC_DIVERGE, true, arity!(1)),
        NstrReserve => ("nstr_reserve", READ_WRITE_DIVERGE, true, arity!(2)),
        NstrIntoVec => ("nstr_into_vec", READ_ALLOC, true, arity!(1)),
        NstrIntoNvec => ("nstr_into_nvec", READ_ALLOC, true, arity!(1)),
        NstrAsciiLower => ("nstr_ascii_lower", READ_ALLOC, true, arity!(1)),
        NstrAsciiUpper => ("nstr_ascii_upper", READ_ALLOC, true, arity!(1)),
        NstrRepeat => ("nstr_repeat", ALLOC_DIVERGE, true, arity!(2)),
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
        BstrChar => ("bstr_char", ALLOC, true, arity!(1)),
        BstrBytes => ("bstr_bytes", READ_ALLOC, true, arity!(1)),
        BstrBytesConst => ("bstr_bytes_const", READ_WRITE_ALLOC, true, arity!(1)),
        BstrBytesMut => ("bstr_bytes_mut", READ_WRITE_ALLOC, true, arity!(1)),
        BstrOf => ("bstr_of", READ_ALLOC, true, arity!(3)),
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
        SbNew => ("sb_new", ALLOC, true, arity!(0)),
        SbPush => ("sb_push", READ_WRITE, true, arity!(2)),
        SbPushChar => ("sb_push_char", WRITE, true, arity!(2)),
        SbTake => ("sb_take", READ_WRITE_ALLOC, true, arity!(1)),
        HostStrToLowercase => ("host_str_to_lowercase", ALLOC, false, arity!(1)),
        HostStrToUppercase => ("host_str_to_uppercase", ALLOC, false, arity!(1)),
        NativeF64ToString => ("native_f64_to_string", ALLOC, true, arity!(1)),
        NativeF32ToString => ("native_f32_to_string", ALLOC, true, arity!(1)),
        FmtFloatFixed => ("fmt_float_fixed", ALLOC, true, arity!(2..=3)),
        FmtIntHex => ("fmt_int_hex", ALLOC, true, arity!(5..=6)),
        FmtIntDec => ("fmt_int_dec", ALLOC, true, arity!(3..=4)),
        RcgjsFmtFloatParts => ("rcgjs_fmt_float_parts", READ_WRITE_ALLOC, true, arity!(7)),
        ParseF64 => ("parse_f64", READ, true, arity!(1)),
        ParseF32 => ("parse_f32", READ_WRITE, true, arity!(1)),
        SliceSort => ("slice_sort", READ_WRITE_ALLOC_THROW, true, arity!(5..=6)),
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
        NvGrowU8 => ("nv_grow_u8", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowI8 => ("nv_grow_i8", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowU16 => ("nv_grow_u16", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowI16 => ("nv_grow_i16", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowU32 => ("nv_grow_u32", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowI32 => ("nv_grow_i32", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowF32 => ("nv_grow_f32", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvGrowF64 => ("nv_grow_f64", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvWithCapU8 => ("nv_with_cap_u8", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapI8 => ("nv_with_cap_i8", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapU16 => ("nv_with_cap_u16", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapI16 => ("nv_with_cap_i16", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapU32 => ("nv_with_cap_u32", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapI32 => ("nv_with_cap_i32", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapF32 => ("nv_with_cap_f32", ALLOC_DIVERGE, true, arity!(2)),
        NvWithCapF64 => ("nv_with_cap_f64", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedU8 => ("nv_zeroed_u8", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedI8 => ("nv_zeroed_i8", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedU16 => ("nv_zeroed_u16", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedI16 => ("nv_zeroed_i16", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedU32 => ("nv_zeroed_u32", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedI32 => ("nv_zeroed_i32", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedF32 => ("nv_zeroed_f32", ALLOC_DIVERGE, true, arity!(2)),
        NvZeroedF64 => ("nv_zeroed_f64", ALLOC_DIVERGE, true, arity!(2)),
        NvReserveU8 => ("nv_reserve_u8", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveI8 => ("nv_reserve_i8", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveU16 => ("nv_reserve_u16", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveI16 => ("nv_reserve_i16", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveU32 => ("nv_reserve_u32", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveI32 => ("nv_reserve_i32", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveF32 => ("nv_reserve_f32", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvReserveF64 => ("nv_reserve_f64", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvZeroedArrP => ("nv_zeroed_arr_p", ALLOC_DIVERGE, true, arity!(3)),
        NvZeroedArrFnP => ("nv_zeroed_arr_fn_p", ALLOC_DIVERGE, true, arity!(3)),
        NvZeroedArrFnTrackedP => ("nv_zeroed_arr_fn_tracked_p", WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvWithCapArr => ("nv_with_cap_arr", ALLOC_DIVERGE, true, arity!(3)),
        NvZeroedArr => ("nv_zeroed_arr", ALLOC_DIVERGE, true, arity!(4)),
        NvZeroedArrFn => ("nv_zeroed_arr_fn", ALLOC_DIVERGE, true, arity!(4)),
        NvZeroedArrFnTracked => ("nv_zeroed_arr_fn_tracked", WRITE_ALLOC_DIVERGE, true, arity!(4)),
        NvBoxTrackArr => ("nv_box_track_arr", WRITE_ALLOC, true, arity!(1)),
        NvBoxTrackSlot => ("nv_box_track_slot", WRITE_ALLOC, true, arity!(3)),
        NvFromRawTa => ("nv_from_raw_ta", READ_ALLOC_DIVERGE, true, arity!(4)),
        NvFromRawArr => ("nv_from_raw_arr", READ_ALLOC_DIVERGE, true, arity!(4)),
        NvGrowOneArr => ("nv_grow_one_arr", READ_WRITE_ALLOC_DIVERGE, true, arity!(3)),
        NvReserveArr => ("nv_reserve_arr", READ_WRITE_ALLOC_DIVERGE, true, arity!(6)),
        NvTryReserveTa => ("nv_try_reserve_ta", READ_WRITE_ALLOC, true, arity!(7)),
        NvTryReserveArr => ("nv_try_reserve_arr", READ_WRITE_ALLOC, true, arity!(6)),
        NvShrinkTa => ("nv_shrink_ta", READ_WRITE_ALLOC, true, arity!(3)),
        NvShrinkArr => ("nv_shrink_arr", READ_WRITE_ALLOC, true, arity!(3)),

        // -----------------------------------------------------------------------------------------
        // Catchable-throwing, callback-invoking, Proxy-constructing, and host/HostBox helpers
        // -----------------------------------------------------------------------------------------
        JsPanicError => ("js_panic_error", WRITE_ALLOC_THROW, false, arity!(1)),
        JsThrowError => ("js_throw_error", THROW_DIVERGE, false, arity!(1)),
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
        HostSpawn => ("host_spawn", READ_WRITE_ALLOC_THROW, false, arity!(5..=7)),
        HostTry => ("host_try", READ_WRITE_ALLOC_THROW, false, arity!(1..=2)),
        HostFuturePromise => ("host_future_promise", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        HostFutureReady => ("host_future_ready", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        HostFutureAsync => ("host_future_async", READ_WRITE_ALLOC_THROW, false, arity!(2..=3)),
        HostIsError => ("host_is_error", READ_THROW, false, arity!(1)),
        HostBase64Url => ("host_base64url", READ_ALLOC_THROW, false, arity!(1)),
        HostLocalWaker => ("host_local_waker", ALLOC_THROW, false, arity!(1)),
        HostTask => ("host_task", ALLOC_THROW, false, arity!(1)),
        Microtask => ("microtask", WRITE_ALLOC_THROW, false, arity!(1)),
        Settled => ("settled", WRITE_ALLOC_THROW, false, arity!(2)),
        CbMut => ("cb_mut", ALLOC_THROW, false, arity!(1)),
        CbOnce => ("cb_once", ALLOC_THROW, false, arity!(1..=2)),
        CbDisposable => ("cb_disposable", ALLOC_THROW, false, arity!(1..=2)),
        CbScoped => ("cb_scoped", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        CbScopedMut => ("cb_scoped_mut", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        CbScopedOnce => ("cb_scoped_once", READ_WRITE_ALLOC_THROW, false, arity!(2)),
        ClsReg => ("cls_reg", WRITE_ALLOC_THROW, false, arity!(3)),
        ClsUnreg => ("cls_unreg", WRITE_THROW, false, arity!(1)),
        BoxNew => ("box_new", WRITE_ALLOC_THROW, true, arity!(1..=2)),
        BoxRef => ("box_ref", READ_WRITE_THROW, false, arity!(2)),
        BoxMut => ("box_mut", READ_WRITE_THROW, false, arity!(2)),
        BoxVal => ("box_val", READ_THROW, false, arity!(1)),
        BoxValNstr => ("box_val_nstr", READ_ALLOC_THROW, false, arity!(1)),
        BoxTake => ("box_take", READ_WRITE_ALLOC_THROW, false, arity!(1)),
        BoxDrop => ("box_drop", READ_WRITE_THROW, false, arity!(1)),
        BoxAlive => ("box_alive", READ_THROW, false, arity!(1)),
        NvToArr => ("nv_to_arr", READ_WRITE_ALLOC_THROW, false, arity!(1)),

        // -----------------------------------------------------------------------------------------
        // Compiler-referenced internal (`_*`) callable helpers in `runtime/shim.js`
        // -----------------------------------------------------------------------------------------
        BlkGet => ("_blk_get", READ, true, arity!(1)),
        BstrIsAscii => ("_bstr_is_ascii", READ, true, arity!(1)),
        BstrIsAsciiRange => ("_bstr_is_ascii_range", READ, true, arity!(3)),
        Dangling => ("_dangling", READ_WRITE_ALLOC, true, arity!(1)),
        HeapBlock => ("_heap_block", READ_DIVERGE, true, arity!(1)),
        NvEa => ("_nv_ea", READ_WRITE_ALLOC, true, arity!(1)),
        NvEt => ("_nv_et", READ_WRITE_ALLOC, true, arity!(1)),
        Register => ("_register", WRITE_ALLOC, true, arity!(3..=7)),

        // -----------------------------------------------------------------------------------------
        // Compiler-referenced internal (`_*`) non-callable tables/scratch buffers in `runtime/shim.js`
        // -----------------------------------------------------------------------------------------
        Addrs => ("_addrs", READ, false, arity!(none)),
        BcF32 => ("_bc_f32", READ_WRITE, false, arity!(none)),
        BcF64 => ("_bc_f64", READ_WRITE, false, arity!(none)),
        BcI32 => ("_bc_i32", READ_WRITE, false, arity!(none)),
        BcU32 => ("_bc_u32", READ_WRITE, false, arity!(none)),
        Blocks => ("_blocks", READ, false, arity!(none)),
        Boxes => ("_boxes", READ, false, arity!(none)),
        BvEnable => ("_bv_enable", READ_WRITE_ALLOC, false, arity!(none)),
        PodDv => ("_pod_dv", READ_WRITE, false, arity!(none)),
        PodElemViewOf => ("_pod_elem_view_of", READ, false, arity!(none)),
    }

    sysroot {
        // Core compiler-intercepted panic/abort/memory/string `extern "C"` symbols
        Panic => ("panic", DIVERGE, true),
        Abort => ("abort", DIVERGE, true),
        Unreachable => ("unreachable", DIVERGE, true),
        Memcpy => ("memcpy", READ_WRITE_DIVERGE, true),
        Memmove => ("memmove", READ_WRITE_DIVERGE, true),
        Memset => ("memset", WRITE_DIVERGE, true),
        Memcmp => ("memcmp", READ_DIVERGE, true),
        Bcmp => ("bcmp", READ_DIVERGE, true),
        Strlen => ("strlen", READ_DIVERGE, true),
        PutPlain => ("_put_plain", WRITE, true),
        BstrCmp => ("bstr_cmp", READ, true),
        Clone => ("clone", READ_ALLOC, false),
        Fmod => ("fmod", PURE, true),
        Fmodf => ("fmodf", PURE, true),

        // Compiler-intercepted host Map operations (handled separately via `rcgjs.map.*` markers)
        MapNew => ("map_new", ALLOC, false),
        MapLen => ("map_len", READ, false),
        MapClear => ("map_clear", WRITE, false),
        MapHas => ("map_has", READ, false),
        MapSet => ("map_set", WRITE, false),
        MapGet => ("map_get", READ, false),
        MapDel => ("map_del", WRITE, false),

        // Compiler-intercepted typed heap & NativeVec symbols
        NativeVecNew => ("native_vec_new", ALLOC, true),
        TypedVecPush => ("typed_vec_push", WRITE_ALLOC, true),
        NativeVecSetCapacity => ("native_vec_set_capacity", WRITE_ALLOC, true),
        NativeVecSetLen => ("native_vec_set_len", WRITE, true),
        NvResizeZeroTa => ("nv_resize_zero_ta", READ_WRITE_ALLOC_DIVERGE, true),
        RcAllocSlice => ("rc_alloc_slice", WRITE_ALLOC_DIVERGE, true),
        ArcAllocSlice => ("arc_alloc_slice", WRITE_ALLOC_DIVERGE, true),
        TypedAlloc => ("typed_alloc", WRITE_ALLOC_DIVERGE, true),
        TypedAllocArr => ("typed_alloc_arr", WRITE_ALLOC_DIVERGE, true),
        TypedRealloc => ("typed_realloc", READ_WRITE_ALLOC_DIVERGE, true),
        TypedDealloc => ("typed_dealloc", READ_WRITE_DIVERGE, true),
        TypedDeallocRaw => ("typed_dealloc_raw", READ_WRITE_DIVERGE, true),
        NvPushArr => ("nv_push_arr", READ_WRITE_ALLOC_DIVERGE, true),
        NvPushTa => ("nv_push_ta", READ_WRITE_ALLOC_DIVERGE, true),
        NvPopArr => ("nv_pop_arr", READ_WRITE, true),
        NvPopTa => ("nv_pop_ta", READ_WRITE, true),
        NvWithCapTa => ("nv_with_cap_ta", ALLOC_DIVERGE, true),
        NvZeroedTa => ("nv_zeroed_ta", ALLOC_DIVERGE, true),
        NvReserveTa => ("nv_reserve_ta", READ_WRITE_ALLOC_DIVERGE, true),
        NvGrowOneTa => ("nv_grow_one_ta", READ_WRITE_ALLOC_DIVERGE, true),
        NvIdx => ("nv_idx", READ, true),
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

    use rcgjs_object::jslex::{self, TokenKind};

    use super::*;
    use crate::runtime_shim;

    /// Legacy non-throwing sysroot shim member list (195 members) that must remain a strict subset
    /// of [`is_non_throwing_sysroot_member`].
    const LEGACY_NON_THROWING_SYSROOT_MEMBERS: &[&str] = &[
        "alloc",
        "dealloc",
        "realloc",
        "alloc_zeroed",
        "alloc_error",
        "panic",
        "abort",
        "abort_error",
        "js_abort",
        "unreachable",
        "memcpy",
        "memmove",
        "memset",
        "memcmp",
        "bcmp",
        "strlen",
        "copy",
        "copy_nonoverlapping",
        "write_bytes",
        "compare_bytes",
        "overwrite",
        "_put",
        "box",
        "prefix",
        "unproject",
        "pod_unproject_or",
        "field_ptr",
        "unproject_field",
        "unproject_field_or",
        "pod_stride_view",
        "union_field",
        "erase",
        "unref",
        "unscale",
        "unscale_scalar",
        "unscale_pod_scalar",
        "unscale_uninit",
        "unscale_1_ind",
        "dyn_from_raw",
        "scale",
        "scale_scalar",
        "byte_sign",
        "read_byte",
        "write_byte",
        "read_byte_at",
        "write_byte_at",
        "retype",
        "retype_rc",
        "offset",
        "offset_from",
        "ptr_eq",
        "slice_ptr_eq",
        "fat_ptr_eq",
        "ptr_cmp",
        "slice_ptr_cmp",
        "fat_ptr_cmp",
        "addr",
        "slice_from_parts",
        "sfp",
        "nstr_into_vec",
        "nstr_ascii_lower",
        "nstr_ascii_upper",
        "bstr_cmp",
        "bstr_find_char",
        "bstr_rfind_char",
        "bstr_find_str",
        "bstr_rfind_str",
        "chunk_slice",
        "thin",
        "tail_raw",
        "tail_ref",
        "tail_slice",
        "tail_slice_raw",
        "read_array",
        "array_ref",
        "write_array",
        "unwindow",
        "unwindow_slice",
        "byte_slice_ref",
        "str_bytes",
        "str_bytes_mut",
        "detach_str_memo",
        "bytes_str",
        "str_len",
        "bstr_in",
        "bstr_out",
        "fstr_out",
        "bstr_char",
        "bstr_bytes",
        "bstr_bytes_mut",
        "bstr_of",
        "bstr_boundary",
        "bstr_get",
        "bstr_get_from",
        "bstr_get_to",
        "bytes_is_ascii",
        "bstr_trim",
        "bstr_trim_start",
        "bstr_trim_end",
        "sb_new",
        "sb_push",
        "sb_push_char",
        "sb_take",
        "map_new",
        "map_len",
        "map_clear",
        "map_has",
        "map_set",
        "map_get",
        "map_del",
        "map_keys",
        "map_values",
        "f2i",
        "f2i_big",
        "i2f32_big",
        "fmod",
        "fmodf",
        "fmaf32",
        "fmaf64",
        "clone",
        "u8array_from_bytes",
        "native_f64_to_string",
        "native_f32_to_string",
        "fmt_float_fixed",
        "fmt_int_hex",
        "fmt_int_dec",
        "rcgjs_fmt_float_parts",
        "parse_f64",
        "parse_f32",
        "native_vec_new",
        "typed_vec_push",
        "native_vec_set_capacity",
        "native_vec_set_len",
        "ptr_is_null",
        "host_str_to_lowercase",
        "host_str_to_uppercase",
        "_put_plain",
        "_put_tracked",
        "t_box_new_tracked",
        "t_alloc_arr",
        "t_alloc_z",
        "t_realloc_ta",
        "t_realloc_ta_checked",
        "t_realloc_arr",
        "t_realloc_arr_checked",
        "t_dealloc_maybe",
        "nv_grow_u8",
        "nv_grow_i8",
        "nv_grow_u16",
        "nv_grow_i16",
        "nv_grow_u32",
        "nv_grow_i32",
        "nv_grow_f32",
        "nv_grow_f64",
        "nv_with_cap_u8",
        "nv_with_cap_i8",
        "nv_with_cap_u16",
        "nv_with_cap_i16",
        "nv_with_cap_u32",
        "nv_with_cap_i32",
        "nv_with_cap_f32",
        "nv_with_cap_f64",
        "nv_zeroed_u8",
        "nv_zeroed_i8",
        "nv_zeroed_u16",
        "nv_zeroed_i16",
        "nv_zeroed_u32",
        "nv_zeroed_i32",
        "nv_zeroed_f32",
        "nv_zeroed_f64",
        "nv_reserve_u8",
        "nv_reserve_i8",
        "nv_reserve_u16",
        "nv_reserve_i16",
        "nv_reserve_u32",
        "nv_reserve_i32",
        "nv_reserve_f32",
        "nv_reserve_f64",
        "nv_zeroed_arr_p",
        "nv_zeroed_arr_fn_p",
        "nv_zeroed_arr_fn_tracked_p",
        "nv_resize_zero_ta",
        "nv_with_cap_arr",
        "nv_zeroed_arr",
        "nv_box_track_arr",
        "nv_box_track_slot",
        "nv_from_raw_ta",
        "nv_from_raw_arr",
        "nv_grow_one_arr",
        "nv_reserve_arr",
        "nv_try_reserve_ta",
        "nv_try_reserve_arr",
        "nv_shrink_ta",
        "nv_shrink_arr",
        "nstr_into_nvec",
    ];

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
        let mut seen_variants = BTreeSet::new();
        let mut seen_names = BTreeSet::new();

        for &helper in RtHelper::ALL {
            assert!(
                seen_variants.insert(helper),
                "duplicate variant in RtHelper::ALL: {helper:?}"
            );
            let name = helper.js_name();
            assert!(!name.is_empty(), "empty js_name for {helper:?}");
            assert!(
                seen_names.insert(name),
                "duplicate js_name `{name}` for {helper:?}"
            );
            assert_eq!(helper.name(), name);
            assert_eq!(RtHelper::from_name(name), Some(helper));
            assert_eq!(helper.to_string(), name);

            let sym = helper.to_symbol();
            assert_eq!(RtHelper::from_symbol(sym), helper);
            assert_eq!(RtSymbol::from_name(name), Some(sym));
            assert_eq!(sym.js_name(), name);
            assert_eq!(sym.to_string(), name);
            assert_eq!(helper.effects(), sym.effects());
            assert_eq!(helper.is_repr_opaque(), sym.is_repr_opaque());
            assert_eq!(helper.is_shim_member(), sym.is_shim_member());
            assert_eq!(helper.arity(), sym.arity());
        }

        assert_eq!(
            RtHelper::ALL.len(),
            ShimHelper::ALL.len() + SysrootOp::ALL.len() + MathHelper::ALL.len(),
            "RtHelper::ALL must be the exact disjoint union of ShimHelper, SysrootOp, and MathHelper"
        );
        assert_eq!(RtHelper::from_name(""), None);
        assert_eq!(RtHelper::from_name("unknown_helper"), None);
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

        // 2) NO `SysrootOp` or `MathHelper` variant may accidentally collide with a
        //    `runtime/shim.js` member.
        for &op in SysrootOp::ALL {
            let name = op.js_name();
            assert!(
                !shim.members.contains_key(name),
                "SysrootOp::{op:?} (`{name}`) collides with a real runtime/shim.js member; move it to ShimHelper"
            );
        }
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
    fn non_throwing_sysroot_members_preserve_legacy_allowlist_and_reject_throwing() {
        let legacy: BTreeSet<&str> = LEGACY_NON_THROWING_SYSROOT_MEMBERS
            .iter()
            .chain(MATH_HELPERS.iter())
            .copied()
            .collect();
        assert_eq!(LEGACY_NON_THROWING_SYSROOT_MEMBERS.len(), 195);
        assert_eq!(MATH_HELPERS.len(), 15);
        assert_eq!(legacy.len(), 210);

        for &name in &legacy {
            assert!(
                is_non_throwing_sysroot_member(name),
                "expected legacy non-throwing member `{name}` to remain non-throwing"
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
            "js_throw_error",
            "js_catch_unwind",
            "u8array_length",
            "u8array_into_bytes",
            "host_add",
            "host_spawn",
            "host_future_ready",
            "arr_repeat_fn",
            "slice_sort",
            "slice_sort_val",
            "slice_sort_ind",
            "cls_reg",
            "cls_unreg",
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
            "t_alloc_arr",
            "t_alloc_z",
            "t_box_new_blk",
            "t_box_new_blk_tracked",
            "t_alloc_ta_blk",
            "t_alloc_arr_blk",
            "_put",
            "_put_plain",
            "_put_tracked",
            "rc_alloc_slice",
            "arc_alloc_slice",
            "typed_alloc_arr",
            "nstr_into_vec",
            "nstr_ascii_lower",
            "bstr_in",
            "bstr_out",
            "bstr_bytes",
            "bstr_bytes_const",
            "bstr_of",
            "bstr_sub",
            "bstr_slice",
            "bstr_cmp",
            "bstr_cmp_range",
            "bstr_cmp_ptr",
            "ptr_cmp_bstr",
            "bstr_eq_arr",
            "bstr_copy_to",
            "addr_diff",
            "ptr_align_mask",
            "slice_sort",
            "slice_sort_val",
            "slice_sort_ind",
            "slice_sort_str",
            "nv_grow_u32",
            "nv_resize_zero_ta",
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
            "host_future_ready",
            "host_str_to_lowercase",
            "host_str_to_uppercase",
            "bstr_boundary",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_str_in",
            "fstr_str_in",
            "bstr_utf8_bytes",
            "map_new",
            "map_get",
            "map_set",
            "map_keys",
            "map_values",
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
            assert_eq!(RtHelper::from_name(name), Some(RtHelper::from(helper)));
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
            RtHelper::Alloc,
            RtHelper::AllocZeroed,
            RtHelper::Realloc,
            RtHelper::Dealloc,
            RtHelper::Put,
            RtHelper::Overwrite,
            RtHelper::Box,
            RtHelper::Addr,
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
            assert!(helper.is_shim_member(), "{helper:?} must be a shim member");
        }
        assert!(RtHelper::AllocError.effects().diverges());
        assert!(RtHelper::JsAbort.effects().diverges());
        assert!(!RtHelper::JsAbort.effects().may_throw());
        assert!(RtHelper::JsPanicError.effects().may_throw());
        assert!(!RtHelper::Sfp.effects().is_pure());
        assert!(!RtHelper::Sfp.effects().may_throw());

        for pure in [
            "f2i",
            "f2i_big",
            "i2f32_big",
            "fmod",
            "fmodf",
            "fmaf32",
            "fmaf64",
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
}
