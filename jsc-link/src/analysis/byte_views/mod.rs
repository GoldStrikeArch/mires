//! Whole-program wide-byte-view reachability analysis (`MIRES-008` lazy-proxy recovery).
//!
//! Computes two conservative whole-program facts over reachable functions:
//!
//! 1. [`ByteViewPlan::raw_byte_derefs`]: whether a program can ever reach a byte dereference or
//!    byte memory op through a pre-retype plain `raw` allocation array (`block.typed !== undefined`,
//!    `raw.length === 0`) or an escaping non-scalar scaled pointer (`p.sc !== undefined`).
//!    When `false`, the JIR lowerer keeps every 1-byte dereference inline (`p.buf[p.off]`) and
//!    omits `__rt._bv_enable`.
//! 2. [`ByteViewPlan::elide_scale_scalar`]: when `raw_byte_derefs` is `false` and every wider
//!    scalar -> `u8`/`i8` cast (`scale_scalar`) in reachable functions only flows into stdlib
//!    container plumbing (`Vec`/`RawVec`/`Box`/`IntoIter`/`dealloc`/`realloc`/`unscale_scalar`)
//!    or same-type whole-element integer/char equality checks (`compare_bytes(a, b, n) == 0` /
//!    `!= 0`), the JIR lowerer can emit Proxy-free `__rt.scale(p, size)` instead of
//!    `__rt.scale_scalar(p, size, kind)`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use mires_jir_ssa::repr::{CellId, Func, RBlockId, ValueId};
use rcgjs_object::jir::decline::Decline;

use crate::item::{JsName, LinkItem};
use crate::plan::native_types::NativeBody;

mod classify;
mod effects;
mod flow;
mod origins;
mod reach;
#[cfg(test)]
mod tests;

use classify::analyze_func;
pub(crate) use classify::find_local_scalar_byte_copies;
pub(crate) use reach::{
    build_vtable_ref_map, collect_reachable_items, collect_std_crate_ids,
    collect_unsize_vtables_with, intrinsic_never_uses_fallback, reachable_blocks,
};

/// Exhaustive algebraic whole-program lowering policy for lazy byte views (`MIRES-008`).
///
/// Makes the illegal `(raw_byte_derefs: true, elide_scale_scalar: true)` combination
/// unrepresentable by construction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ByteViewPlan {
    /// Neither raw byte dereferences nor escaping scalar byte views: 1-byte derefs stay inline
    /// and non-escaping `scale_scalar` casts lower to Proxy-free `__rt.scale`.
    ProxyFreeElideScalar,
    /// No raw byte dereferences, but scalar byte views are present: 1-byte derefs stay inline
    /// while `scale_scalar` casts retain typed byte-view proxies.
    #[default]
    DirectInline,
    /// Raw byte dereferences or non-scalar byte views exist: emit
    /// `__rt.read_byte*`/`__rt.write_byte*` and retain `__rt._bv_enable`.
    RawByteDerefs,
}

/// Alias kept for callers that spell [`ByteViewPlan`] as `ByteViewMode`.
pub type ByteViewMode = ByteViewPlan;

impl ByteViewPlan {
    /// Neither raw byte dereferences nor escaping scalar byte views.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ergonomic constructor for ByteViewPlan::ProxyFreeElideScalar used by tests and external callers"
        )
    )]
    pub const fn proxy_free_elide_scalar() -> Self {
        Self::ProxyFreeElideScalar
    }

    /// Direct inline 1-byte derefs with typed scalar byte-view proxies retained.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ergonomic constructor for ByteViewPlan::DirectInline used by tests and external callers"
        )
    )]
    pub const fn direct_inline() -> Self {
        Self::DirectInline
    }

    /// Full raw byte dereference helpers and `__rt._bv_enable` retained.
    #[expect(
        dead_code,
        reason = "ergonomic constructor for ByteViewPlan::RawByteDerefs"
    )]
    pub const fn raw_byte_derefs_plan() -> Self {
        Self::RawByteDerefs
    }

    /// Returns `true` when 1-byte dereferences must route through `__rt.read_byte*`/`write_byte*`
    /// and `__rt._bv_enable` must be retained.
    pub const fn raw_byte_derefs(self) -> bool {
        matches!(self, Self::RawByteDerefs)
    }

    /// Returns `true` when non-escaping `scale_scalar` casts can be replaced with Proxy-free
    /// `__rt.scale` (implies `!self.raw_byte_derefs()`).
    pub const fn elide_scale_scalar(self) -> bool {
        matches!(self, Self::ProxyFreeElideScalar)
    }

    /// Alias for [`Self::elide_scale_scalar`].
    #[expect(
        dead_code,
        reason = "ergonomic alias matching ByteViewPlan's proxy-elision terminology"
    )]
    pub const fn elide_scalar_proxies(self) -> bool {
        self.elide_scale_scalar()
    }

    /// Returns `true` when neither raw byte dereferences nor scalar byte-view proxies are needed.
    pub const fn proxy_free(self) -> bool {
        matches!(self, Self::ProxyFreeElideScalar)
    }

    /// Builds a [`ByteViewPlan`] from a [`ByteViewMode`] (identity).
    #[expect(
        dead_code,
        reason = "identity compatibility helper for ByteViewMode callers"
    )]
    pub const fn from_mode(mode: ByteViewMode) -> Self {
        mode
    }

    /// Projects this plan onto its exhaustive algebraic [`ByteViewMode`] (identity).
    pub const fn mode(self) -> ByteViewMode {
        self
    }
}

/// Direction of a local-scalar byte reinterpretation via `copy_nonoverlapping` (e.g.
/// `encoding_rs`'s `u16::from_le_bytes` / `u32::to_le_bytes` and `zmij`'s prefix `u64` store).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LocalScalarByteCopyKind {
    /// `copy_nonoverlapping(src_bytes, &mut local_scalar as *mut u8, width)`
    LoadFromBytes,
    /// `copy_nonoverlapping(&local_scalar as *const u8, dst_bytes, copy_count)` (`1 <= copy_count <= width`)
    StoreToBytes,
}

/// Verified non-escaping local-scalar `from_le_bytes` / `to_le_bytes` `copy_nonoverlapping` site.
///
/// Lowered inline by `ptr.rs` + `intrinsics.rs` to direct little-endian bitwise loads/stores
/// without `__rt.scale_scalar` or `__rt.copy_nonoverlapping`, and excluded from
/// `scalar_byte_views`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LocalScalarByteCopy {
    pub(crate) cast_val: ValueId,
    pub(crate) cell: CellId,
    pub(crate) copy_block: RBlockId,
    pub(crate) kind: LocalScalarByteCopyKind,
    pub(crate) bits: u32,
    pub(crate) signed: bool,
    pub(crate) width: u64,
    pub(crate) copy_count: u64,
}

/// Bit/byte width of a wide scalar integer (`16 | 32 | 64 | 128`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WideIntWidth {
    W16,
    W32,
    W64,
    W128,
}

impl WideIntWidth {
    pub(super) const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            16 => Some(Self::W16),
            32 => Some(Self::W32),
            64 => Some(Self::W64),
            128 => Some(Self::W128),
            _ => None,
        }
    }

    pub(super) const fn bits(self) -> u32 {
        match self {
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 => 64,
            Self::W128 => 128,
        }
    }

    pub(super) const fn byte_size(self) -> u64 {
        (self.bits() / 8) as u64
    }
}

/// Scalar element identity for a non-float `scale_scalar` cast.
///
/// Makes contradictory `(is_char: true, bits: 16, signed: true)` states and redundant
/// `(bits, size)` drift unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ScalarOrigin {
    Char,
    Int { width: WideIntWidth, signed: bool },
}

impl ScalarOrigin {
    pub(super) const fn byte_size(self) -> u64 {
        match self {
            Self::Char => 4,
            Self::Int { width, .. } => width.byte_size(),
        }
    }
}

/// Byte-view hazards discovered in one function (or accumulated across the program).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct ByteViewHazard {
    pub(super) raw_byte_derefs: bool,
    pub(super) scalar_byte_views: bool,
}

impl ByteViewHazard {
    pub(super) fn merge(&mut self, other: Self) {
        self.raw_byte_derefs |= other.raw_byte_derefs;
        self.scalar_byte_views |= other.scalar_byte_views;
    }

    pub(super) fn record_cast(&mut self, kind: CastHazardKind) {
        match kind {
            CastHazardKind::RawByteDeref => self.raw_byte_derefs = true,
            CastHazardKind::ScalarByteView => self.scalar_byte_views = true,
        }
    }

    pub(super) fn into_plan(self) -> ByteViewPlan {
        if self.raw_byte_derefs {
            ByteViewPlan::RawByteDerefs
        } else if self.scalar_byte_views {
            ByteViewPlan::DirectInline
        } else {
            ByteViewPlan::ProxyFreeElideScalar
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CastHazardKind {
    RawByteDeref,
    ScalarByteView,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CastHazard {
    pub(super) kind: CastHazardKind,
    pub(super) reason: &'static str,
}

/// Classification of a wide scalar type that lowers to `scale_scalar`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ScalarView {
    IntOrChar(ScalarOrigin),
    Float,
}

impl ScalarView {
    pub(super) fn int_or_char(self) -> Option<ScalarOrigin> {
        match self {
            Self::IntOrChar(origin) => Some(origin),
            Self::Float => None,
        }
    }
}

pub(super) fn bv_debug_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RCGJS_BV_DEBUG").is_some())
}

/// Computes the conservative whole-program [`ByteViewPlan`] over items reachable from program roots.
pub fn analyze_reachable<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> ByteViewPlan {
    let std_crate_ids = collect_std_crate_ids(table);
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);
    let debug = bv_debug_enabled();
    let mut hazards = ByteViewHazard::default();

    for name in &reachable_items {
        if native_bodies.contains_key(name) {
            continue;
        }
        if table
            .get(name)
            .is_some_and(|item| crate::analysis::reach::is_host_delegated_body(item, true))
        {
            continue;
        }
        let Some(entry) = funcs.get(name) else {
            continue;
        };
        let Ok(func) = entry else {
            if debug {
                eprintln!("[bv] declined func: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(item) = table.get(name) else {
            if debug {
                eprintln!("[bv] missing item: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(interns) = item.jir.interns() else {
            if debug {
                eprintln!("[bv] missing interns: {}", name.as_str());
                hazards.raw_byte_derefs = true;
                hazards.scalar_byte_views = true;
                continue;
            }
            return ByteViewPlan::RawByteDerefs;
        };
        let fn_hazards = analyze_func(item, func.borrow(), interns, table, &std_crate_ids, debug);
        hazards.merge(fn_hazards);
        if hazards.raw_byte_derefs && !debug {
            return ByteViewPlan::RawByteDerefs;
        }
    }

    hazards.into_plan()
}
