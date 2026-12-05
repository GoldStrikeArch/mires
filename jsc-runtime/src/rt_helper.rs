//! Canonical typed vocabulary for `__rt.*` runtime helper names and effect metadata.
//!
//! This module is the single source of truth for runtime helper identities, purity, heap-effect
//! flags, and throw/abort classifications across `jsc-link` (including `opt::prune_invoke`,
//! `lower::fuse`, `lower::js::host`, and downstream effect/drop passes).

use std::fmt;
use std::ops::BitOr;

/// Compact bitmask of observable runtime effects for a canonical [`RtHelper`].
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
    #[allow(
        dead_code,
        reason = "canonical EffectMask query API for downstream passes and unit tests"
    )]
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
    #[allow(
        dead_code,
        reason = "canonical EffectMask query API for downstream effect and drop passes"
    )]
    #[must_use]
    pub const fn writes_heap(self) -> bool {
        (self.0 & Self::WRITES_HEAP.0) != 0
    }

    /// Returns `true` iff the helper may read heap or runtime-tracked state.
    #[allow(
        dead_code,
        reason = "canonical EffectMask query API for downstream effect passes"
    )]
    #[must_use]
    pub const fn reads_heap(self) -> bool {
        (self.0 & Self::READS_HEAP.0) != 0
    }

    /// Returns `true` iff the helper may allocate.
    #[allow(
        dead_code,
        reason = "canonical EffectMask query API for downstream effect passes"
    )]
    #[must_use]
    pub const fn allocates(self) -> bool {
        (self.0 & Self::ALLOCATES.0) != 0
    }

    /// Returns `true` iff the helper may abort or diverge.
    #[allow(
        dead_code,
        reason = "canonical EffectMask query API for downstream effect passes"
    )]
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

// Concise effect-mask presets shared by the `define_rt_helpers!` table below.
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
const ALLOC_THROW: EffectMask = ALLOC.union(THROW);
const READ_ALLOC_THROW: EffectMask = READ.union(ALLOC).union(THROW);
const READ_WRITE_THROW: EffectMask = READ.union(WRITE).union(THROW);
const WRITE_ALLOC_THROW: EffectMask = WRITE.union(ALLOC).union(THROW);
const READ_WRITE_ALLOC_THROW: EffectMask = READ.union(WRITE).union(ALLOC).union(THROW);
const THROW_DIVERGE: EffectMask = THROW.union(DIVERGE);

macro_rules! define_rt_helpers {
    ($( $variant:ident => ($name:literal, $effects:expr) ),* $(,)?) => {
        /// Canonical identity of a `__rt.*` runtime helper or compiler-lowered sysroot math
        /// runtime symbol.
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum RtHelper {
            $( $variant, )*
        }

        impl RtHelper {
            /// Every [`RtHelper`] variant in declaration order.
            #[allow(
                dead_code,
                reason = "canonical exhaustive table for audits and unit tests"
            )]
            pub const ALL: &'static [Self] = &[$( Self::$variant, )*];

            /// The JavaScript member name under `__rt.<name>` (or sysroot `extern "C"` name for
            /// `__mires_math_*`).
            #[must_use]
            pub const fn js_name(self) -> &'static str {
                match self {
                    $( Self::$variant => $name, )*
                }
            }

            /// Decodes a runtime helper name into its canonical [`RtHelper`] variant.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name {
                    $( $name => Self::$variant, )*
                    _ => return None,
                })
            }

            /// Returns the canonical [`EffectMask`] describing this helper's observable effects.
            #[must_use]
            pub const fn effects(self) -> EffectMask {
                match self {
                    $( Self::$variant => $effects, )*
                }
            }
        }
    };
}

define_rt_helpers! {
    // -----------------------------------------------------------------------------------------
    // Core allocator, panic-abort, and uncatchable abort helpers (never raise catchable throws)
    // -----------------------------------------------------------------------------------------
    Alloc => ("alloc", WRITE_ALLOC_DIVERGE),
    Dealloc => ("dealloc", READ_WRITE_DIVERGE),
    Realloc => ("realloc", READ_WRITE_ALLOC_DIVERGE),
    AllocZeroed => ("alloc_zeroed", WRITE_ALLOC_DIVERGE),
    AllocError => ("alloc_error", DIVERGE),
    Panic => ("panic", DIVERGE),
    Abort => ("abort", DIVERGE),
    AbortError => ("abort_error", WRITE_ALLOC),
    JsAbort => ("js_abort", WRITE_DIVERGE),
    Unreachable => ("unreachable", DIVERGE),

    // -----------------------------------------------------------------------------------------
    // Memory, byte-buffer, and slot-box helpers
    // -----------------------------------------------------------------------------------------
    Memcpy => ("memcpy", READ_WRITE_DIVERGE),
    Memmove => ("memmove", READ_WRITE_DIVERGE),
    Memset => ("memset", WRITE_DIVERGE),
    Memcmp => ("memcmp", READ_DIVERGE),
    Bcmp => ("bcmp", READ_DIVERGE),
    Strlen => ("strlen", READ_DIVERGE),
    Copy => ("copy", READ_WRITE_DIVERGE),
    CopyNonoverlapping => ("copy_nonoverlapping", READ_WRITE_DIVERGE),
    WriteBytes => ("write_bytes", WRITE_DIVERGE),
    CompareBytes => ("compare_bytes", READ_DIVERGE),
    Overwrite => ("overwrite", READ_WRITE),
    Put => ("_put", WRITE),
    PutPlain => ("_put_plain", WRITE),
    PutTracked => ("_put_tracked", WRITE_ALLOC),
    Box => ("box", READ_WRITE_ALLOC),

    // -----------------------------------------------------------------------------------------
    // Pointer, slot, view, projection, scaling, and address helpers
    // -----------------------------------------------------------------------------------------
    Prefix => ("prefix", READ_ALLOC_DIVERGE),
    Unproject => ("unproject", READ_DIVERGE),
    PodUnprojectOr => ("pod_unproject_or", READ_ALLOC_DIVERGE),
    FieldPtr => ("field_ptr", READ_ALLOC_DIVERGE),
    UnprojectField => ("unproject_field", READ_DIVERGE),
    UnprojectFieldOr => ("unproject_field_or", READ_ALLOC_DIVERGE),
    PodStrideView => ("pod_stride_view", READ_ALLOC_DIVERGE),
    UnionField => ("union_field", READ_ALLOC_DIVERGE),
    Erase => ("erase", READ_ALLOC),
    Unref => ("unref", READ_WRITE_ALLOC),
    Unscale => ("unscale", READ_WRITE_ALLOC_DIVERGE),
    UnscaleScalar => ("unscale_scalar", READ_WRITE_ALLOC_DIVERGE),
    UnscalePodScalar => ("unscale_pod_scalar", READ_WRITE_ALLOC_DIVERGE),
    UnscaleUninit => ("unscale_uninit", READ_WRITE_ALLOC_DIVERGE),
    Unscale1Ind => ("unscale_1_ind", READ_WRITE_ALLOC_DIVERGE),
    DynFromRaw => ("dyn_from_raw", READ_ALLOC_DIVERGE),
    Scale => ("scale", READ_ALLOC_DIVERGE),
    ScaleScalar => ("scale_scalar", READ_ALLOC_DIVERGE),
    ByteSign => ("byte_sign", READ_ALLOC),
    ReadByte => ("read_byte", READ_DIVERGE),
    WriteByte => ("write_byte", READ_WRITE_DIVERGE),
    ReadByteAt => ("read_byte_at", READ_DIVERGE),
    WriteByteAt => ("write_byte_at", READ_WRITE_DIVERGE),
    Retype => ("retype", READ_WRITE_ALLOC_DIVERGE),
    RetypeRc => ("retype_rc", READ_WRITE_ALLOC_DIVERGE),
    Offset => ("offset", READ_ALLOC_DIVERGE),
    OffsetFrom => ("offset_from", READ_DIVERGE),
    PtrEq => ("ptr_eq", READ),
    SlicePtrEq => ("slice_ptr_eq", READ),
    FatPtrEq => ("fat_ptr_eq", READ),
    PtrCmp => ("ptr_cmp", READ_WRITE_DIVERGE),
    SlicePtrCmp => ("slice_ptr_cmp", READ_WRITE_DIVERGE),
    FatPtrCmp => ("fat_ptr_cmp", READ_WRITE_DIVERGE),
    Addr => ("addr", READ_WRITE),
    PtrIsNull => ("ptr_is_null", READ),
    SliceFromParts => ("slice_from_parts", READ_WRITE_ALLOC_DIVERGE),
    Sfp => ("sfp", READ_ALLOC_DIVERGE),
    ChunkSlice => ("chunk_slice", READ_ALLOC_DIVERGE),
    Thin => ("thin", READ_ALLOC_DIVERGE),
    TailRaw => ("tail_raw", READ_ALLOC_DIVERGE),
    TailRef => ("tail_ref", READ_ALLOC_DIVERGE),
    TailSlice => ("tail_slice", READ_ALLOC_DIVERGE),
    TailSliceRaw => ("tail_slice_raw", READ_ALLOC_DIVERGE),
    ReadArray => ("read_array", READ_ALLOC_DIVERGE),
    ArrayRef => ("array_ref", READ_ALLOC_DIVERGE),
    WriteArray => ("write_array", READ_WRITE_DIVERGE),
    Unwindow => ("unwindow", READ_ALLOC_DIVERGE),
    UnwindowSlice => ("unwindow_slice", READ_ALLOC_DIVERGE),
    ByteSliceRef => ("byte_slice_ref", READ_WRITE_ALLOC_DIVERGE),

    // -----------------------------------------------------------------------------------------
    // String, byte-string, StringBuilder, formatting, and parsing helpers (non-throwing)
    // -----------------------------------------------------------------------------------------
    StrBytes => ("str_bytes", READ_ALLOC),
    StrBytesMut => ("str_bytes_mut", READ_WRITE_ALLOC),
    DetachStrMemo => ("detach_str_memo", WRITE),
    BytesStr => ("bytes_str", READ_ALLOC),
    StrLen => ("str_len", READ),
    NstrIntoVec => ("nstr_into_vec", READ_ALLOC),
    NstrIntoNvec => ("nstr_into_nvec", READ_ALLOC),
    NstrAsciiLower => ("nstr_ascii_lower", READ_ALLOC),
    NstrAsciiUpper => ("nstr_ascii_upper", READ_ALLOC),
    BstrCmp => ("bstr_cmp", READ),
    BstrFindChar => ("bstr_find_char", READ),
    BstrRfindChar => ("bstr_rfind_char", READ),
    BstrFindStr => ("bstr_find_str", READ),
    BstrRfindStr => ("bstr_rfind_str", READ),
    BstrIn => ("bstr_in", ALLOC),
    BstrOut => ("bstr_out", READ_ALLOC),
    FstrOut => ("fstr_out", READ_ALLOC),
    BstrChar => ("bstr_char", ALLOC),
    BstrBytes => ("bstr_bytes", READ_ALLOC),
    BstrBytesMut => ("bstr_bytes_mut", READ_WRITE_ALLOC),
    BstrOf => ("bstr_of", READ_ALLOC),
    BstrBoundary => ("bstr_boundary", READ),
    BstrGet => ("bstr_get", READ_ALLOC),
    BstrGetFrom => ("bstr_get_from", READ_ALLOC),
    BstrGetTo => ("bstr_get_to", READ_ALLOC),
    BytesIsAscii => ("bytes_is_ascii", READ),
    BstrTrim => ("bstr_trim", READ_ALLOC),
    BstrTrimStart => ("bstr_trim_start", READ_ALLOC),
    BstrTrimEnd => ("bstr_trim_end", READ_ALLOC),
    SbNew => ("sb_new", ALLOC),
    SbPush => ("sb_push", READ_WRITE),
    SbPushChar => ("sb_push_char", WRITE),
    SbTake => ("sb_take", READ_WRITE_ALLOC),
    HostStrToLowercase => ("host_str_to_lowercase", ALLOC),
    HostStrToUppercase => ("host_str_to_uppercase", ALLOC),
    NativeF64ToString => ("native_f64_to_string", ALLOC),
    NativeF32ToString => ("native_f32_to_string", ALLOC),
    FmtFloatFixed => ("fmt_float_fixed", ALLOC),
    FmtIntHex => ("fmt_int_hex", ALLOC),
    FmtIntDec => ("fmt_int_dec", ALLOC),
    RcgjsFmtFloatParts => ("rcgjs_fmt_float_parts", READ_WRITE_ALLOC),
    ParseF64 => ("parse_f64", READ),
    ParseF32 => ("parse_f32", READ_WRITE),

    // -----------------------------------------------------------------------------------------
    // Host Map, clone, and Uint8Array export helpers (non-throwing)
    // -----------------------------------------------------------------------------------------
    MapNew => ("map_new", ALLOC),
    MapLen => ("map_len", READ),
    MapClear => ("map_clear", WRITE),
    MapHas => ("map_has", READ),
    MapSet => ("map_set", WRITE),
    MapGet => ("map_get", READ),
    MapDel => ("map_del", WRITE),
    MapKeys => ("map_keys", READ_ALLOC),
    MapValues => ("map_values", READ_ALLOC),
    Clone => ("clone", READ_ALLOC),
    U8ArrayFromBytes => ("u8array_from_bytes", READ_ALLOC_DIVERGE),

    // -----------------------------------------------------------------------------------------
    // Strictly pure numeric conversions and all 15 ES6 Math (`__mires_math_*`) helpers
    // -----------------------------------------------------------------------------------------
    F2i => ("f2i", PURE),
    F2iBig => ("f2i_big", PURE),
    I2f32Big => ("i2f32_big", PURE),
    Fmod => ("fmod", PURE),
    Fmodf => ("fmodf", PURE),
    Fmaf32 => ("fmaf32", PURE),
    Fmaf64 => ("fmaf64", PURE),
    MathTan => ("__mires_math_tan", PURE),
    MathAtan => ("__mires_math_atan", PURE),
    MathAtan2 => ("__mires_math_atan2", PURE),
    MathAsin => ("__mires_math_asin", PURE),
    MathAcos => ("__mires_math_acos", PURE),
    MathSinh => ("__mires_math_sinh", PURE),
    MathCosh => ("__mires_math_cosh", PURE),
    MathTanh => ("__mires_math_tanh", PURE),
    MathAsinh => ("__mires_math_asinh", PURE),
    MathAcosh => ("__mires_math_acosh", PURE),
    MathAtanh => ("__mires_math_atanh", PURE),
    MathCbrt => ("__mires_math_cbrt", PURE),
    MathExpm1 => ("__mires_math_expm1", PURE),
    MathLog1p => ("__mires_math_log1p", PURE),
    MathHypot => ("__mires_math_hypot", PURE),

    // -----------------------------------------------------------------------------------------
    // Typed heap and NativeVec helpers (non-throwing)
    // -----------------------------------------------------------------------------------------
    NativeVecNew => ("native_vec_new", ALLOC),
    TypedVecPush => ("typed_vec_push", WRITE_ALLOC),
    NativeVecSetCapacity => ("native_vec_set_capacity", WRITE_ALLOC),
    NativeVecSetLen => ("native_vec_set_len", WRITE),
    TBoxNewTracked => ("t_box_new_tracked", WRITE_ALLOC),
    TAllocArr => ("t_alloc_arr", WRITE_ALLOC),
    TAllocZ => ("t_alloc_z", WRITE_ALLOC),
    TReallocTa => ("t_realloc_ta", READ_WRITE_ALLOC_DIVERGE),
    TReallocTaChecked => ("t_realloc_ta_checked", READ_WRITE_ALLOC_DIVERGE),
    TReallocArr => ("t_realloc_arr", READ_WRITE_ALLOC_DIVERGE),
    TReallocArrChecked => ("t_realloc_arr_checked", READ_WRITE_ALLOC_DIVERGE),
    TDeallocMaybe => ("t_dealloc_maybe", READ_WRITE_DIVERGE),
    NvGrowU8 => ("nv_grow_u8", READ_WRITE_ALLOC_DIVERGE),
    NvGrowI8 => ("nv_grow_i8", READ_WRITE_ALLOC_DIVERGE),
    NvGrowU16 => ("nv_grow_u16", READ_WRITE_ALLOC_DIVERGE),
    NvGrowI16 => ("nv_grow_i16", READ_WRITE_ALLOC_DIVERGE),
    NvGrowU32 => ("nv_grow_u32", READ_WRITE_ALLOC_DIVERGE),
    NvGrowI32 => ("nv_grow_i32", READ_WRITE_ALLOC_DIVERGE),
    NvGrowF32 => ("nv_grow_f32", READ_WRITE_ALLOC_DIVERGE),
    NvGrowF64 => ("nv_grow_f64", READ_WRITE_ALLOC_DIVERGE),
    NvWithCapU8 => ("nv_with_cap_u8", ALLOC_DIVERGE),
    NvWithCapI8 => ("nv_with_cap_i8", ALLOC_DIVERGE),
    NvWithCapU16 => ("nv_with_cap_u16", ALLOC_DIVERGE),
    NvWithCapI16 => ("nv_with_cap_i16", ALLOC_DIVERGE),
    NvWithCapU32 => ("nv_with_cap_u32", ALLOC_DIVERGE),
    NvWithCapI32 => ("nv_with_cap_i32", ALLOC_DIVERGE),
    NvWithCapF32 => ("nv_with_cap_f32", ALLOC_DIVERGE),
    NvWithCapF64 => ("nv_with_cap_f64", ALLOC_DIVERGE),
    NvZeroedU8 => ("nv_zeroed_u8", ALLOC_DIVERGE),
    NvZeroedI8 => ("nv_zeroed_i8", ALLOC_DIVERGE),
    NvZeroedU16 => ("nv_zeroed_u16", ALLOC_DIVERGE),
    NvZeroedI16 => ("nv_zeroed_i16", ALLOC_DIVERGE),
    NvZeroedU32 => ("nv_zeroed_u32", ALLOC_DIVERGE),
    NvZeroedI32 => ("nv_zeroed_i32", ALLOC_DIVERGE),
    NvZeroedF32 => ("nv_zeroed_f32", ALLOC_DIVERGE),
    NvZeroedF64 => ("nv_zeroed_f64", ALLOC_DIVERGE),
    NvReserveU8 => ("nv_reserve_u8", READ_WRITE_ALLOC_DIVERGE),
    NvReserveI8 => ("nv_reserve_i8", READ_WRITE_ALLOC_DIVERGE),
    NvReserveU16 => ("nv_reserve_u16", READ_WRITE_ALLOC_DIVERGE),
    NvReserveI16 => ("nv_reserve_i16", READ_WRITE_ALLOC_DIVERGE),
    NvReserveU32 => ("nv_reserve_u32", READ_WRITE_ALLOC_DIVERGE),
    NvReserveI32 => ("nv_reserve_i32", READ_WRITE_ALLOC_DIVERGE),
    NvReserveF32 => ("nv_reserve_f32", READ_WRITE_ALLOC_DIVERGE),
    NvReserveF64 => ("nv_reserve_f64", READ_WRITE_ALLOC_DIVERGE),
    NvZeroedArrP => ("nv_zeroed_arr_p", ALLOC_DIVERGE),
    NvZeroedArrFnP => ("nv_zeroed_arr_fn_p", ALLOC_DIVERGE),
    NvZeroedArrFnTrackedP => ("nv_zeroed_arr_fn_tracked_p", WRITE_ALLOC_DIVERGE),
    NvResizeZeroTa => ("nv_resize_zero_ta", READ_WRITE_ALLOC_DIVERGE),
    NvWithCapArr => ("nv_with_cap_arr", ALLOC_DIVERGE),
    NvZeroedArr => ("nv_zeroed_arr", ALLOC_DIVERGE),
    NvBoxTrackArr => ("nv_box_track_arr", WRITE_ALLOC),
    NvBoxTrackSlot => ("nv_box_track_slot", WRITE_ALLOC),
    NvFromRawTa => ("nv_from_raw_ta", READ_ALLOC_DIVERGE),
    NvFromRawArr => ("nv_from_raw_arr", READ_ALLOC_DIVERGE),
    NvGrowOneArr => ("nv_grow_one_arr", READ_WRITE_ALLOC_DIVERGE),
    NvReserveArr => ("nv_reserve_arr", READ_WRITE_ALLOC_DIVERGE),
    NvTryReserveTa => ("nv_try_reserve_ta", READ_WRITE_ALLOC),
    NvTryReserveArr => ("nv_try_reserve_arr", READ_WRITE_ALLOC),
    NvShrinkTa => ("nv_shrink_ta", READ_WRITE_ALLOC),
    NvShrinkArr => ("nv_shrink_arr", READ_WRITE_ALLOC),

    // -----------------------------------------------------------------------------------------
    // Catchable-throwing, callback-invoking, Proxy-constructing, and host/HostBox helpers
    // -----------------------------------------------------------------------------------------
    JsPanicError => ("js_panic_error", WRITE_ALLOC_THROW),
    JsThrowError => ("js_throw_error", THROW_DIVERGE),
    JsCatchUnwind => ("js_catch_unwind", READ_WRITE_THROW),
    BstrUtf8Bytes => ("bstr_utf8_bytes", READ_ALLOC_THROW),
    BstrStrIn => ("bstr_str_in", ALLOC_THROW),
    FstrStrIn => ("fstr_str_in", ALLOC_THROW),
    BstrRef => ("bstr_ref", READ_ALLOC_THROW),
    BstrRefIn => ("bstr_ref_in", READ_ALLOC_THROW),
    BstrSub => ("bstr_sub", READ_ALLOC_THROW),
    BstrSubFrom => ("bstr_sub_from", READ_ALLOC_THROW),
    BstrSubTo => ("bstr_sub_to", READ_ALLOC_THROW),
    U8ArrayLength => ("u8array_length", READ_THROW),
    U8ArrayIntoBytes => ("u8array_into_bytes", READ_WRITE_THROW),
    HostAdd => ("host_add", READ_WRITE_THROW),
    HostSpawn => ("host_spawn", READ_WRITE_ALLOC_THROW),
    HostTry => ("host_try", READ_WRITE_ALLOC_THROW),
    HostFuturePromise => ("host_future_promise", READ_WRITE_ALLOC_THROW),
    HostFutureAsync => ("host_future_async", READ_WRITE_ALLOC_THROW),
    HostIsError => ("host_is_error", READ_THROW),
    HostBase64Url => ("host_base64url", READ_ALLOC_THROW),
    HostLocalWaker => ("host_local_waker", ALLOC_THROW),
    HostTask => ("host_task", ALLOC_THROW),
    Microtask => ("microtask", WRITE_ALLOC_THROW),
    Settled => ("settled", WRITE_ALLOC_THROW),
    CbMut => ("cb_mut", ALLOC_THROW),
    CbOnce => ("cb_once", ALLOC_THROW),
    CbDisposable => ("cb_disposable", ALLOC_THROW),
    CbScoped => ("cb_scoped", READ_WRITE_ALLOC_THROW),
    CbScopedMut => ("cb_scoped_mut", READ_WRITE_ALLOC_THROW),
    CbScopedOnce => ("cb_scoped_once", READ_WRITE_ALLOC_THROW),
    BoxNew => ("box_new", WRITE_ALLOC_THROW),
    BoxRef => ("box_ref", READ_WRITE_THROW),
    BoxMut => ("box_mut", READ_WRITE_THROW),
    BoxVal => ("box_val", READ_THROW),
    BoxValNstr => ("box_val_nstr", READ_ALLOC_THROW),
    BoxTake => ("box_take", READ_WRITE_ALLOC_THROW),
    BoxDrop => ("box_drop", READ_WRITE_THROW),
    BoxAlive => ("box_alive", READ_THROW),
    NvToArr => ("nv_to_arr", READ_WRITE_ALLOC_THROW),
}

impl fmt::Display for RtHelper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.js_name())
    }
}

/// Returns `true` iff `name` is a known sysroot runtime helper that cannot raise a catchable
/// JavaScript exception (any panic/abort helper here throws an uncatchable `AbortError`, which
/// every `TryCatch` handler rethrows immediately without running `Drop`s).
///
/// Consulted ONLY for `Callee::Runtime { sysroot: true, .. }`.
#[must_use]
pub fn is_non_throwing_sysroot_member(name: &str) -> bool {
    RtHelper::from_name(name).is_some_and(|helper| !helper.effects().may_throw())
}

/// Returns `true` iff `name` is a known runtime helper with [`EffectMask::PURE`] (zero heap
/// reads/writes, zero allocations, never throws, never diverges).
#[must_use]
pub fn is_pure_runtime_member(name: &str) -> bool {
    RtHelper::from_name(name).is_some_and(|helper| helper.effects().is_pure())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// Exact non-throwing sysroot shim member list (195 members).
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

    #[test]
    fn round_trip_and_injectivity_for_every_rt_helper() {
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
            assert_eq!(
                RtHelper::from_name(name),
                Some(helper),
                "round-trip failed for `{name}`"
            );
            assert_eq!(helper.to_string(), name);
        }

        assert_eq!(RtHelper::from_name(""), None);
        assert_eq!(RtHelper::from_name("unknown_helper"), None);
    }

    #[test]
    fn non_throwing_sysroot_members_match_legacy_allowlist_plus_math() {
        let expected: BTreeSet<&str> = LEGACY_NON_THROWING_SYSROOT_MEMBERS
            .iter()
            .chain(MATH_HELPERS.iter())
            .copied()
            .collect();
        assert_eq!(LEGACY_NON_THROWING_SYSROOT_MEMBERS.len(), 195);
        assert_eq!(MATH_HELPERS.len(), 15);
        assert_eq!(expected.len(), 210);

        let actual: BTreeSet<&str> = RtHelper::ALL
            .iter()
            .copied()
            .filter(|h| !h.effects().may_throw())
            .map(RtHelper::js_name)
            .collect();

        assert_eq!(
            actual, expected,
            "non-throwing RtHelper set must exactly equal legacy allowlist + 15 ES6 math helpers"
        );

        for &name in &expected {
            assert!(
                is_non_throwing_sysroot_member(name),
                "expected `{name}` to be non-throwing"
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
            "unknown_member",
        ] {
            assert!(
                !is_non_throwing_sysroot_member(excluded),
                "throwing/unknown helper `{excluded}` must never be non-throwing"
            );
        }
    }

    #[test]
    fn all_fifteen_math_helpers_are_strictly_pure_and_non_throwing() {
        for &name in MATH_HELPERS {
            let helper = RtHelper::from_name(name)
                .unwrap_or_else(|| panic!("missing RtHelper variant for `{name}`"));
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

        // Core allocating/mutating/aborting helpers are non-throwing (uncatchable abort) and non-pure.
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
        }
        assert!(RtHelper::AllocError.effects().diverges());
        assert!(RtHelper::JsAbort.effects().diverges());
        assert!(!RtHelper::JsAbort.effects().may_throw());
        assert!(RtHelper::JsPanicError.effects().may_throw());
        assert!(!RtHelper::Sfp.effects().is_pure());
        assert!(!RtHelper::Sfp.effects().may_throw());

        // Scalar numeric helpers are pure.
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
    }
}
