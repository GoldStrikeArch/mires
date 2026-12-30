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

#![deny(clippy::wildcard_enum_match_arm)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{CellId, Func, RBlockId, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::{TypeId, TypeTable};

use crate::item::{JsName, LinkItem};
use crate::plan::native_types::NativeBody;
use crate::plan::pod_flat::PodFlatPlan;

mod classify;
mod effects;
mod flow;
mod origins;
mod raw_alloc;
mod reach;
#[cfg(test)]
mod tests;

use classify::analyze_func_with_raw_alloc;
pub(crate) use classify::find_local_scalar_byte_copies;
pub(crate) use raw_alloc::{
    solve_catch_unwind_trampolines, solve_raw_alloc_initialized, CallSiteHandling,
    RawAllocCallSite, RawAllocCarrier, RawAllocFnSummary,
};
pub(crate) use reach::{
    build_vtable_ref_map, collect_reachable_items, collect_std_crate_ids,
    collect_unsize_vtables_with, intrinsic_never_uses_fallback, reachable_blocks,
};

/// 3-state algebraic projection of [`ByteViewPlan`] for representation planners
/// (`smi_u32_fields`, `split_i64_fields`, `fast_direct_bytes`) that care about raw-byte deref
/// and split-block semantics regardless of whether `__rt._bv_enable` is emitted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ByteViewMode {
    /// Neither raw byte dereferences nor escaping scalar byte views.
    ProxyFreeElideScalar,
    /// No raw byte dereferences, but scalar byte views are present.
    #[default]
    DirectInline,
    /// Raw byte dereference / split-block helpers are active.
    RawByteDerefs,
}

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
    /// Only escaping fresh raw `alloc` sites exist, and every one is statically proven to execute
    /// a guaranteed `block.fresh = false` byte-init barrier before any wide retype or escape (with
    /// zero wide/scalar/sign/erased byte views): 1-byte derefs keep
    /// `__rt.read_byte*`/`write_byte*`/`byte_slice_ref` split-block guards while `__rt._bv_enable`
    /// is omitted.
    RawByteInitialized,
    /// Raw byte dereferences or non-scalar byte views exist: emit
    /// `__rt.read_byte*`/`__rt.write_byte*` and retain `__rt._bv_enable`.
    RawByteDerefs,
}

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

    /// Split-block / `write_byte` raw-alloc guards retained with `__rt._bv_enable` omitted.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ergonomic constructor for ByteViewPlan::RawByteInitialized used by tests"
        )
    )]
    pub const fn raw_byte_initialized() -> Self {
        Self::RawByteInitialized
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
    /// and `__rt.byte_slice_ref` split-block guards must remain active.
    pub const fn raw_byte_derefs(self) -> bool {
        matches!(self, Self::RawByteInitialized | Self::RawByteDerefs)
    }

    /// Returns `true` when the runtime must emit `__rt._bv_enable` for wide/in-place-retyped
    /// byte-view Proxies (`false` for [`Self::RawByteInitialized`]).
    pub const fn needs_bv_enable(self) -> bool {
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

    /// Builds a [`ByteViewPlan`] from a [`ByteViewMode`] (fail-closed for `RawByteDerefs`).
    #[expect(dead_code, reason = "compatibility helper for ByteViewMode callers")]
    pub const fn from_mode(mode: ByteViewMode) -> Self {
        match mode {
            ByteViewMode::ProxyFreeElideScalar => Self::ProxyFreeElideScalar,
            ByteViewMode::DirectInline => Self::DirectInline,
            ByteViewMode::RawByteDerefs => Self::RawByteDerefs,
        }
    }

    /// Projects this plan onto its 3-state [`ByteViewMode`].
    pub const fn mode(self) -> ByteViewMode {
        match self {
            Self::ProxyFreeElideScalar => ByteViewMode::ProxyFreeElideScalar,
            Self::DirectInline => ByteViewMode::DirectInline,
            Self::RawByteInitialized | Self::RawByteDerefs => ByteViewMode::RawByteDerefs,
        }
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
    bits: u8,
}

impl ByteViewHazard {
    pub(crate) const RAW_BYTE_DEREFS: u8 = 1 << 0;
    pub(crate) const SCALAR_BYTE_VIEWS: u8 = 1 << 1;
    pub(crate) const RAW_ALLOC_CANDIDATE: u8 = 1 << 2;
    pub(crate) const HAS_CATCH_UNWIND_CHECKS: u8 = 1 << 3;
    pub(crate) const BYTE_UNSCALE_CAST: u8 = 1 << 4;

    #[inline]
    pub(crate) const fn new() -> Self {
        Self { bits: 0 }
    }

    #[inline]
    pub(crate) const fn with_if(mut self, mask: u8, cond: bool) -> Self {
        if cond {
            self.bits |= mask;
        }
        self
    }

    #[inline]
    pub(crate) const fn has(self, mask: u8) -> bool {
        (self.bits & mask) != 0
    }

    #[inline]
    pub(crate) fn set(&mut self, mask: u8) {
        self.bits |= mask;
    }

    #[inline]
    pub(crate) const fn raw_byte_derefs(self) -> bool {
        self.has(Self::RAW_BYTE_DEREFS)
    }

    #[inline]
    pub(crate) const fn scalar_byte_views(self) -> bool {
        self.has(Self::SCALAR_BYTE_VIEWS)
    }

    #[inline]
    pub(crate) const fn raw_alloc_candidate(self) -> bool {
        self.has(Self::RAW_ALLOC_CANDIDATE)
    }

    #[inline]
    pub(crate) const fn has_catch_unwind_checks(self) -> bool {
        self.has(Self::HAS_CATCH_UNWIND_CHECKS)
    }

    #[inline]
    pub(crate) const fn byte_unscale_cast(self) -> bool {
        self.has(Self::BYTE_UNSCALE_CAST)
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.bits |= other.bits;
    }

    pub(super) fn record_cast(&mut self, kind: CastHazardKind) {
        match kind {
            CastHazardKind::RawByteDeref => self.set(Self::RAW_BYTE_DEREFS),
            CastHazardKind::ScalarByteView => self.set(Self::SCALAR_BYTE_VIEWS),
            CastHazardKind::ByteUnscaleCast => self.set(Self::BYTE_UNSCALE_CAST),
        }
    }

    pub(crate) fn into_plan(self) -> ByteViewPlan {
        if self.raw_byte_derefs() || self.raw_alloc_candidate() {
            ByteViewPlan::RawByteDerefs
        } else if self.scalar_byte_views() || self.byte_unscale_cast() {
            ByteViewPlan::DirectInline
        } else {
            ByteViewPlan::ProxyFreeElideScalar
        }
    }
}

/// Computes the [`ByteViewHazard`] flags and partition-local [`RawAllocFnSummary`] for a single
/// function during per-partition scanning without requiring sibling partitions' bodies.
pub(crate) fn analyze_func_for_partition_with_raw_alloc(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> (ByteViewHazard, RawAllocFnSummary) {
    analyze_func_with_raw_alloc(item, func, interns, items, std_crate_ids, pod_flat, false)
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
    ByteUnscaleCast,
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
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::BvDebug))
}

fn collect_roots_and_non_jir_targets<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    reachable_items: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut blocked: BTreeSet<JsName> =
        crate::analysis::reach::root_seeds(table, extra_roots, false)
            .into_iter()
            .collect();
    for name in reachable_items {
        if let Some(body) = native_bodies.get(name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some((key, _)) = table.get_key_value(ident.as_str()) {
                    blocked.insert(key.clone());
                }
            }
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if !funcs.contains_key(name) || crate::analysis::reach::is_host_delegated_body(item, true) {
            for r in &item.refs {
                blocked.insert(r.clone());
            }
        }
    }
    blocked
}

fn finalize_byte_view_plan(
    hazards: ByteViewHazard,
    summaries: &[(&JsName, RawAllocFnSummary)],
    roots_and_addr_taken: &BTreeSet<JsName>,
    debug: bool,
) -> ByteViewPlan {
    if hazards.raw_byte_derefs() {
        return ByteViewPlan::RawByteDerefs;
    }
    if hazards.has_catch_unwind_checks()
        && !solve_catch_unwind_trampolines(summaries.iter().map(|(n, s)| (*n, s)))
    {
        if debug {
            eprintln!("[bv] catch_unwind trampoline unscale proof: FAILED_CLOSED -> RawByteDerefs");
        }
        return ByteViewPlan::RawByteDerefs;
    }
    if hazards.raw_alloc_candidate() {
        if hazards.scalar_byte_views() {
            if debug {
                eprintln!(
                    "[bv] raw_alloc_candidate combined with scalar_byte_views -> RawByteDerefs"
                );
            }
            return ByteViewPlan::RawByteDerefs;
        }
        if solve_raw_alloc_initialized(summaries.iter().map(|(n, s)| (*n, s)), roots_and_addr_taken)
        {
            if debug {
                eprintln!("[bv] raw_alloc_initialized: PROVEN (omitting _bv_enable)");
            }
            return ByteViewPlan::RawByteInitialized;
        }
        if debug {
            eprintln!("[bv] raw_alloc_initialized: FAILED_CLOSED -> RawByteDerefs");
        }
        return ByteViewPlan::RawByteDerefs;
    }
    hazards.into_plan()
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
    analyze_reachable_cached(
        table,
        funcs,
        native_bodies,
        extra_roots,
        pod_flat,
        None,
        None,
    )
}

/// Like [`analyze_reachable`], reusing per-function `(ByteViewHazard, RawAllocFnSummary)` scans
/// from `ram_cache` on warm incremental builds.
pub(crate) fn analyze_reachable_cached<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    pod_flat: Option<&PodFlatPlan>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> ByteViewPlan {
    let std_crate_ids = collect_std_crate_ids(table);
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);
    if bv_debug_enabled() {
        return analyze_reachable_debug(
            table,
            funcs,
            native_bodies,
            extra_roots,
            &reachable_items,
            &std_crate_ids,
            pod_flat,
        );
    }

    let mut work: Vec<(
        &JsName,
        &LinkItem,
        &Func,
        &mires_object::jir::interns::Interns,
    )> = Vec::new();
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
        work.push((name, item, func.borrow(), interns));
    }

    let mut hazards = ByteViewHazard::default();
    let mut summaries: Vec<(&JsName, RawAllocFnSummary)> = Vec::new();
    if let (Some(cache), Some(d)) = (ram_cache, digests) {
        use crate::link::thin_lto::stage2::post_o_cache::{combine_hash, hash_pod_flat_plan};
        use mires_object::jir::hash::{Hash128, Hasher128};

        let env_hash = {
            let mut h = Hasher128::new();
            h.write(b"mires.byte_views.fn_env.v1\0");
            h.write(&(std_crate_ids.len() as u64).to_le_bytes());
            for &cid in &std_crate_ids {
                h.write(&cid.to_le_bytes());
            }
            match pod_flat {
                Some(pf) => {
                    h.write(&[1]);
                    hash_pod_flat_plan(&mut h, pf);
                }
                None => h.write(&[0]),
            }
            h.write(&(table.len() as u64).to_le_bytes());
            for (name, item) in table {
                h.write(&(name.as_str().len() as u64).to_le_bytes());
                h.write(name.as_str().as_bytes());
                h.write(&(item.crate_name.len() as u64).to_le_bytes());
                h.write(item.crate_name.as_bytes());
                h.write(&(item.debug_path.len() as u64).to_le_bytes());
                h.write(item.debug_path.as_bytes());
                let body_cid = item
                    .jir
                    .body_item_id()
                    .or_else(|| item.jir.summary().and_then(|s| s.key.item))
                    .map(|id| id.definition.crate_id);
                match body_cid {
                    Some(cid) => {
                        h.write(&[1]);
                        h.write(&cid.to_le_bytes());
                    }
                    None => h.write(&[0]),
                }
            }
            h.finish()
        };
        use crate::link::thin_lto::stage2::post_o_cache::CachedDelta;
        use std::sync::Arc;

        let keys: Vec<Option<Hash128>> = work
            .iter()
            .map(|&(name, _, _, _)| {
                d.exact_of(name)
                    .map(|fh| combine_hash(b"mires.byte_views.fn.v1\0", fh, env_hash))
            })
            .collect();
        let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
        let cached_hits = cache.get_byte_views_fn_batch(&probe_keys);
        let mut hit_iter = cached_hits.into_iter();
        let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
        for (idx, key_opt) in keys.into_iter().enumerate() {
            let hit = key_opt.and_then(|_| hit_iter.next().flatten());
            match hit {
                Some(CachedDelta::Empty) => {}
                Some(CachedDelta::NonEmpty(arc)) => {
                    hazards.merge(arc.0);
                    if hazards.raw_byte_derefs() {
                        return ByteViewPlan::RawByteDerefs;
                    }
                    if !arc.1.is_empty() {
                        summaries.push((work[idx].0, arc.1.clone()));
                    }
                }
                None => {
                    misses.push((idx, key_opt));
                }
            }
        }
        if !misses.is_empty() {
            let scan_one = |&(idx, key_opt): &(usize, Option<Hash128>)| {
                let (_, item, func, interns) = work[idx];
                let res = analyze_func_with_raw_alloc(
                    item,
                    func,
                    interns,
                    table,
                    &std_crate_ids,
                    pod_flat,
                    false,
                );
                (idx, key_opt, res)
            };
            let scanned: Vec<(usize, Option<Hash128>, (ByteViewHazard, RawAllocFnSummary))> =
                if misses.len() > 16 && crate::par::num_threads() > 1 {
                    crate::par::map(&misses, scan_one)
                } else {
                    misses.iter().map(scan_one).collect()
                };
            let mut to_insert: Vec<(Hash128, CachedDelta<(ByteViewHazard, RawAllocFnSummary)>)> =
                Vec::with_capacity(scanned.len());
            let mut raw_found = false;
            for (idx, key_opt, (fn_hazards, fn_summary)) in scanned {
                let is_empty = fn_hazards.bits == 0 && fn_summary.is_empty();
                if is_empty {
                    if let Some(k) = key_opt {
                        to_insert.push((k, CachedDelta::Empty));
                    }
                    continue;
                }
                hazards.merge(fn_hazards);
                if hazards.raw_byte_derefs() {
                    raw_found = true;
                }
                if let Some(k) = key_opt {
                    if !raw_found && !fn_summary.is_empty() {
                        summaries.push((work[idx].0, fn_summary.clone()));
                    }
                    to_insert.push((k, CachedDelta::NonEmpty(Arc::new((fn_hazards, fn_summary)))));
                } else if !raw_found && !fn_summary.is_empty() {
                    summaries.push((work[idx].0, fn_summary));
                }
            }
            if !to_insert.is_empty() {
                cache.insert_byte_views_fn_batch(to_insert);
            }
            if raw_found {
                return ByteViewPlan::RawByteDerefs;
            }
        }
    } else if work.len() > 32 && crate::par::num_threads() > 1 {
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
            let mut local_summaries: Vec<(&JsName, RawAllocFnSummary)> = Vec::new();
            for &(name, item, func, interns) in &work_ref[range.clone()] {
                if raw_found.load(Ordering::Relaxed) {
                    break;
                }
                let (fn_hazards, fn_summary) = analyze_func_with_raw_alloc(
                    item,
                    func,
                    interns,
                    table,
                    &std_crate_ids,
                    pod_flat,
                    false,
                );
                local.merge(fn_hazards);
                if local.raw_byte_derefs() {
                    raw_found.store(true, Ordering::Relaxed);
                    break;
                }
                if !fn_summary.is_empty() {
                    local_summaries.push((name, fn_summary));
                }
            }
            (local, local_summaries)
        });
        for (partial, partial_summaries) in partials {
            hazards.merge(partial);
            if hazards.raw_byte_derefs() {
                return ByteViewPlan::RawByteDerefs;
            }
            summaries.extend(partial_summaries);
        }
    } else {
        for &(name, item, func, interns) in &work {
            let (fn_hazards, fn_summary) = analyze_func_with_raw_alloc(
                item,
                func,
                interns,
                table,
                &std_crate_ids,
                pod_flat,
                false,
            );
            hazards.merge(fn_hazards);
            if hazards.raw_byte_derefs() {
                return ByteViewPlan::RawByteDerefs;
            }
            if !fn_summary.is_empty() {
                summaries.push((name, fn_summary));
            }
        }
    }

    if !hazards.raw_alloc_candidate() && !hazards.has_catch_unwind_checks() {
        return hazards.into_plan();
    }
    let blocked = collect_roots_and_non_jir_targets(
        table,
        funcs,
        native_bodies,
        extra_roots,
        &reachable_items,
    );
    finalize_byte_view_plan(hazards, &summaries, &blocked, false)
}

fn analyze_reachable_debug<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    reachable_items: &BTreeSet<JsName>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> ByteViewPlan {
    let mut hazards = ByteViewHazard::default();
    let mut summaries: Vec<(&JsName, RawAllocFnSummary)> = Vec::new();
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
            hazards.set(ByteViewHazard::RAW_BYTE_DEREFS | ByteViewHazard::SCALAR_BYTE_VIEWS);
            continue;
        };
        let Some(item) = table.get(name) else {
            eprintln!("[bv] missing item: {}", name.as_str());
            hazards.set(ByteViewHazard::RAW_BYTE_DEREFS | ByteViewHazard::SCALAR_BYTE_VIEWS);
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            eprintln!("[bv] missing interns: {}", name.as_str());
            hazards.set(ByteViewHazard::RAW_BYTE_DEREFS | ByteViewHazard::SCALAR_BYTE_VIEWS);
            continue;
        };
        let (fn_hazards, fn_summary) = analyze_func_with_raw_alloc(
            item,
            func.borrow(),
            interns,
            table,
            std_crate_ids,
            pod_flat,
            true,
        );
        hazards.merge(fn_hazards);
        if !fn_summary.is_empty() {
            summaries.push((name, fn_summary));
        }
    }
    let blocked = collect_roots_and_non_jir_targets(
        table,
        funcs,
        native_bodies,
        extra_roots,
        reachable_items,
    );
    finalize_byte_view_plan(hazards, &summaries, &blocked, true)
}
