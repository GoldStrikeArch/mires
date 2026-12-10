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

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use mires_jir_ssa::repr::{CellId, Func, RBlockId, ValueId};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::DefinitionId;
use rcgjs_object::jir::types::{TypeId, TypeTable};

use crate::item::{JsName, LinkItem};
use crate::plan::native_types::NativeBody;
use crate::plan::pod_flat::PodFlatPlan;

mod classify;
mod effects;
mod flow;
mod origins;
mod reach;
#[cfg(test)]
mod tests;

use classify::analyze_func_with_pod_flat;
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
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ergonomic constructor for ByteViewPlan::RawByteDerefs used by tests"
        )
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
pub(crate) struct ByteViewHazard {
    pub(crate) raw_byte_derefs: bool,
    pub(crate) scalar_byte_views: bool,
}

impl ByteViewHazard {
    pub(crate) fn merge(&mut self, other: Self) {
        self.raw_byte_derefs |= other.raw_byte_derefs;
        self.scalar_byte_views |= other.scalar_byte_views;
    }

    pub(super) fn record_cast(&mut self, kind: CastHazardKind) {
        match kind {
            CastHazardKind::RawByteDeref => self.raw_byte_derefs = true,
            CastHazardKind::ScalarByteView => self.scalar_byte_views = true,
        }
    }

    pub(crate) fn into_plan(self) -> ByteViewPlan {
        if self.raw_byte_derefs {
            ByteViewPlan::RawByteDerefs
        } else if self.scalar_byte_views {
            ByteViewPlan::DirectInline
        } else {
            ByteViewPlan::ProxyFreeElideScalar
        }
    }
}

/// Computes the [`ByteViewHazard`] flags for a single function during per-partition scanning
/// without requiring sibling partitions' bodies to be decoded.
pub(crate) fn analyze_func_for_partition(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> ByteViewHazard {
    analyze_func_with_pod_flat(item, func, interns, items, std_crate_ids, pod_flat, false)
}

/// Collects every `(concrete, principal)` vtable query key reachable from a
/// `CastKind::PointerCoercion` unsizing `src_ty -> dst_ty` using only `ty_table`.
pub(crate) fn collect_unsize_vtable_keys(
    ty_table: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    out: &mut BTreeSet<(TypeId, Option<DefinitionId>)>,
) {
    let mut ignored = BTreeSet::new();
    collect_unsize_vtables_with(
        ty_table,
        src_ty,
        dst_ty,
        &mut |concrete, principal| {
            out.insert((concrete, principal));
            None
        },
        &mut ignored,
        0,
    );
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

/// Computes the conservative whole-program [`ByteViewPlan`] over items reachable from program
/// roots, treating selected [`PodFlatPlan`] structs/tuples as flat byte arrays.
pub fn analyze_reachable<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    pod_flat: Option<&PodFlatPlan>,
) -> ByteViewPlan {
    let std_crate_ids = collect_std_crate_ids(table);
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);
    if bv_debug_enabled() {
        return analyze_reachable_debug(
            table,
            funcs,
            native_bodies,
            &reachable_items,
            &std_crate_ids,
            pod_flat,
        );
    }

    let mut work: Vec<(&LinkItem, &Func, &rcgjs_object::jir::interns::Interns)> = Vec::new();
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
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(item) = table.get(name) else {
            return ByteViewPlan::RawByteDerefs;
        };
        let Some(interns) = item.jir.interns() else {
            return ByteViewPlan::RawByteDerefs;
        };
        work.push((item, func.borrow(), interns));
    }

    let mut hazards = ByteViewHazard::default();
    if work.len() > 32 && crate::par::num_threads() > 1 {
        let raw_found = AtomicBool::new(false);
        let n_chunks = (crate::par::num_threads() * 8).clamp(1, work.len());
        let chunk_size = work.len().div_ceil(n_chunks);
        let chunks: Vec<std::ops::Range<usize>> = (0..work.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(work.len()))
            .collect();
        let work_ref = &work;
        let partials = crate::par::map(&chunks, |range| {
            let mut local = ByteViewHazard::default();
            for &(item, func, interns) in &work_ref[range.clone()] {
                if raw_found.load(Ordering::Relaxed) {
                    break;
                }
                let fn_hazards = analyze_func_with_pod_flat(
                    item,
                    func,
                    interns,
                    table,
                    &std_crate_ids,
                    pod_flat,
                    false,
                );
                local.merge(fn_hazards);
                if local.raw_byte_derefs {
                    raw_found.store(true, Ordering::Relaxed);
                    break;
                }
            }
            local
        });
        for partial in partials {
            hazards.merge(partial);
            if hazards.raw_byte_derefs {
                return ByteViewPlan::RawByteDerefs;
            }
        }
    } else {
        for &(item, func, interns) in &work {
            let fn_hazards = analyze_func_with_pod_flat(
                item,
                func,
                interns,
                table,
                &std_crate_ids,
                pod_flat,
                false,
            );
            hazards.merge(fn_hazards);
            if hazards.raw_byte_derefs {
                return ByteViewPlan::RawByteDerefs;
            }
        }
    }

    hazards.into_plan()
}

fn analyze_reachable_debug<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    reachable_items: &BTreeSet<JsName>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> ByteViewPlan {
    let mut hazards = ByteViewHazard::default();
    for name in reachable_items {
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
            eprintln!("[bv] declined func: {}", name.as_str());
            hazards.raw_byte_derefs = true;
            hazards.scalar_byte_views = true;
            continue;
        };
        let Some(item) = table.get(name) else {
            eprintln!("[bv] missing item: {}", name.as_str());
            hazards.raw_byte_derefs = true;
            hazards.scalar_byte_views = true;
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            eprintln!("[bv] missing interns: {}", name.as_str());
            hazards.raw_byte_derefs = true;
            hazards.scalar_byte_views = true;
            continue;
        };
        let fn_hazards = analyze_func_with_pod_flat(
            item,
            func.borrow(),
            interns,
            table,
            std_crate_ids,
            pod_flat,
            true,
        );
        hazards.merge(fn_hazards);
    }
    hazards.into_plan()
}
