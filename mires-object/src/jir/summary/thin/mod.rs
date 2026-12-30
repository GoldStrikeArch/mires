//! Compact single-pass whole-program summary extracted once per JIR-S body during codegen.
//!
//! Stored eagerly in object section S2 inside [`super::SummaryPayload::Available`] so Stage 1
//! link-time analyses can inspect call edges, loop sites, vtable facts, escape boundaries, and
//! conservative hazard flags without decompressing or decoding S3 bodies.

mod cfg;
mod hashes;
mod scan;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use crate::ident::JsName;
use crate::jir::hash::Hash128;
use crate::jir::interns::Interns;
use crate::jir::origin::OriginTable;
use crate::jir::semantic::{
    Body, DefinitionId, FnBody, InlineHint, StaticBody, TraitRefKey, TypeId, VtableBody,
    VtableMethod,
};
use crate::jir::types::RepresentationCandidate;

use self::cfg::analyze_cfg;
pub use self::hashes::compute_origin_full_hash;
use self::hashes::{compute_origin_locals_hash, compute_types_hash, TypeDescHashCache};
use self::scan::{
    const_tree_is_zero_container, scan_const_tree, ty_contains_candidate_by_value, ThinScan,
};

/// Wire schema version of [`ThinSummary`].
pub const THIN_SUMMARY_FORMAT: u16 = 10;

/// Conservative bitset of whole-program facts for one JIR-S item.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ThinFlags(u32);

impl ThinFlags {
    pub const EMPTY: Self = Self(0);
    pub const HAS_CLEANUP: Self = Self(1 << 0);
    pub const MAY_THROW: Self = Self(1 << 1);
    pub const USES_JS_PANIC_ERROR: Self = Self(1 << 2);
    pub const HAS_GLOBAL_ALLOC: Self = Self(1 << 3);
    pub const HAS_NON_RC_ALLOC: Self = Self(1 << 4);
    pub const HAS_BOX_OR_UNSIZE: Self = Self(1 << 5);
    pub const HAS_RAW_BYTE_DEREF: Self = Self(1 << 6);
    pub const HAS_STR_PROV_SINK: Self = Self(1 << 7);
    pub const TOUCHES_STRING_INTERNALS: Self = Self(1 << 8);
    pub const TOUCHES_VEC_INTERNALS: Self = Self(1 << 9);
    pub const HAS_HOST_OR_ZOMBIE: Self = Self(1 << 10);
    pub const HAS_INDIRECT_OR_VIRTUAL_CALL: Self = Self(1 << 11);
    pub const HAS_INT_TO_PTR: Self = Self(1 << 12);
    pub const HAS_TYPE_ID: Self = Self(1 << 13);
    pub const IS_PURE_LEAF: Self = Self(1 << 14);
    pub const IS_DIVERGING: Self = Self(1 << 15);
    pub const IS_PANIC_HOOK_INSTALL: Self = Self(1 << 16);
    pub const IS_PANIC_HAS_CUSTOM_HOOK: Self = Self(1 << 17);
    /// Function contains an inline `HostPayload::Block` or unrecognized host marker (may forge
    /// arbitrary JS objects / vtables; conservatively marks CHA globally incomplete).
    pub const HAS_HOST_BLOCK: Self = Self(1 << 18);
    /// Item lowering may read `OriginTable` spans even when source maps are disabled (zombies,
    /// `core::slice::align_to` casts, untracked `caller_location` intrinsics or asserts).
    pub const MAY_READ_ORIGIN_SPANS: Self = Self(1 << 19);

    pub const fn empty() -> Self {
        Self::EMPTY
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Aggregated direct call-graph edge from a function to one resolved callee.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ThinCallEdge {
    pub callee: JsName,
    pub in_loop: bool,
    pub const_arg_mask: u16,
    pub call_count: u16,
}

/// Eager vtable metadata for closed-world CHA and virtual-dispatch screening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThinVtableFact {
    pub concrete: TypeId,
    pub trait_ref: Option<TraitRefKey>,
    pub methods: Vec<Option<JsName>>,
}

impl ThinVtableFact {
    /// Returns the principal trait's [`DefinitionId`], if any.
    #[must_use]
    pub const fn trait_def(&self) -> Option<DefinitionId> {
        match self.trait_ref {
            Some(key) => Some(key.def),
            None => None,
        }
    }
}

/// Function-only thin summary payload stored in [`ThinSummaryKind::Function`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThinFnSummary {
    pub inline_hint: InlineHint,
    pub block_count: u16,
    pub op_count: u16,
    pub param_count: u8,
    pub call_edges: Vec<ThinCallEdge>,
    pub dyn_disqualified_traits: Vec<DefinitionId>,
    pub enum_escape_types: Vec<TypeId>,
    pub drop_glue_ty: Option<TypeId>,
}

/// Item-kind-specific payload of a [`ThinSummary`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ThinSummaryKind {
    Function(ThinFnSummary),
    Static,
    Vtable(ThinVtableFact),
}

/// Compact, canonical, single-pass summary of one JIR-S [`Body`].
///
/// The wire `format` field is private so producers construct summaries stamped with
/// [`THIN_SUMMARY_FORMAT`] via [`ThinSummary::new`] or [`ThinSummary::of`], and readers
/// automatically reject stale formats through [`super::ItemSummary::thin`]:
///
/// ```compile_fail,E0616
/// use mires_object::jir::summary::{ThinFlags, ThinSummary, ThinSummaryKind};
///
/// let mut summary = ThinSummary::new(ThinFlags::EMPTY, 0, ThinSummaryKind::Static);
/// summary.format = 999;
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThinSummary {
    format: u16,
    pub flags: ThinFlags,
    pub est_bytes: u32,
    /// Canonical hash of the transitive closure of `TypeDescriptor`, `ExportSchema`, and
    /// `SigDescriptor` referenced by this item (zero CGU-local indices).
    pub types_hash: Hash128,
    /// Canonical hash of `OriginTable::locals` (resolved `StrId` strings, zero CGU indices;
    /// zero when no `OriginTable` was supplied).
    pub origin_locals_hash: Hash128,
    /// Canonical hash of the full `OriginTable` (resolved `StrId` strings + `SourceFact`
    /// file/line/col, zero S4 byte offsets; zero when no `OriginTable` was supplied).
    pub origin_full_hash: Hash128,
    pub kind: ThinSummaryKind,
}

impl ThinSummary {
    /// Creates a new [`ThinSummary`] stamped with the current [`THIN_SUMMARY_FORMAT`].
    #[must_use]
    pub const fn new(flags: ThinFlags, est_bytes: u32, kind: ThinSummaryKind) -> Self {
        Self {
            format: THIN_SUMMARY_FORMAT,
            flags,
            est_bytes,
            types_hash: Hash128 { lo: 0, hi: 0 },
            origin_locals_hash: Hash128 { lo: 0, hi: 0 },
            origin_full_hash: Hash128 { lo: 0, hi: 0 },
            kind,
        }
    }

    /// Attaches canonical per-item type-closure and origin digests.
    #[must_use]
    pub const fn with_hashes(
        mut self,
        types_hash: Hash128,
        origin_locals_hash: Hash128,
        origin_full_hash: Hash128,
    ) -> Self {
        self.types_hash = types_hash;
        self.origin_locals_hash = origin_locals_hash;
        self.origin_full_hash = origin_full_hash;
        self
    }

    /// Whether canonical per-item type/origin hashes have been populated (as opposed to a
    /// synthetic placeholder created via [`ThinSummary::new`]).
    #[inline]
    #[must_use]
    pub const fn has_canonical_hashes(&self) -> bool {
        self.types_hash.lo != 0 || self.types_hash.hi != 0
    }

    /// Wire format version recorded in this summary.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> u16 {
        self.format
    }

    /// Whether this summary's format version matches [`THIN_SUMMARY_FORMAT`].
    #[inline]
    #[must_use]
    pub const fn is_current_format(&self) -> bool {
        self.format == THIN_SUMMARY_FORMAT
    }

    /// Whether two summaries agree on all whole-program semantic facts independent of per-object
    /// `Interns`/`OriginTable` encodings and per-copy zombie-derived `MAY_READ_ORIGIN_SPANS`.
    ///
    /// Used when deduplicating identical generic instantiations emitted by multiple crates: the
    /// surviving winner keeps its own backing `Interns`/`OriginTable` (and therefore its own
    /// `types_hash`, `origin_locals_hash`, `origin_full_hash`) while conservatively unioning
    /// `MAY_READ_ORIGIN_SPANS` across duplicates.
    #[must_use]
    pub fn semantically_matches(&self, other: &Self) -> bool {
        self.format == other.format
            && self.flags.without(ThinFlags::MAY_READ_ORIGIN_SPANS)
                == other.flags.without(ThinFlags::MAY_READ_ORIGIN_SPANS)
            && self.est_bytes == other.est_bytes
            && self.kind == other.kind
    }

    /// Overrides the format version tag (intended for stale-format rejection tests).
    #[must_use]
    pub const fn with_format(mut self, format: u16) -> Self {
        self.format = format;
        self
    }

    /// Computes the canonical digest of the full [`OriginTable`] (resolved `StrId` strings +
    /// `SourceFact` file/line/col, zero CGU indices or S4 byte offsets). Matches
    /// [`ThinSummary::origin_full_hash`] bit-for-bit.
    pub fn compute_origin_full_hash(origins: Option<&OriginTable>, interns: &Interns) -> Hash128 {
        compute_origin_full_hash(origins, interns)
    }

    /// Computes the canonical [`ThinSummary`] of `body` in a single iterative pass (with empty
    /// origin digests).
    pub fn of(body: &Body, interns: &Interns) -> Self {
        Self::of_with_origins(body, None, interns)
    }

    /// Computes the canonical [`ThinSummary`] of `body` together with optional [`OriginTable`]
    /// digests.
    pub fn of_with_origins(body: &Body, origins: Option<&OriginTable>, interns: &Interns) -> Self {
        let mut cache = TypeDescHashCache::new();
        Self::of_with_origins_cached(body, origins, interns, false, &mut cache)
    }

    /// Computes the canonical [`ThinSummary`] of `body` and optional `origins`, reusing a
    /// CGU-wide per-`TypeId` shallow descriptor hash cache across items in [`crate::object::Writer`].
    pub(crate) fn of_with_origins_cached(
        body: &Body,
        origins: Option<&OriginTable>,
        interns: &Interns,
        has_meta_zombies: bool,
        type_cache: &mut TypeDescHashCache,
    ) -> Self {
        let mut summary = match body {
            Body::Function(func) => summarize_function(func, interns),
            Body::Vtable(vtable) => summarize_vtable(vtable, interns),
            Body::Static(static_body) => summarize_static(static_body, interns),
        };
        if has_meta_zombies {
            summary.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
        }
        summary.types_hash = compute_types_hash(body, interns, type_cache);
        summary.origin_locals_hash = compute_origin_locals_hash(origins, interns);
        summary.origin_full_hash = compute_origin_full_hash(origins, interns);
        summary
    }

    /// Borrows the [`ThinFnSummary`] when this summary describes a function.
    #[inline]
    #[must_use]
    pub const fn as_fn(&self) -> Option<&ThinFnSummary> {
        match &self.kind {
            ThinSummaryKind::Function(func) => Some(func),
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => None,
        }
    }

    /// Mutably borrows the [`ThinFnSummary`] when this summary describes a function.
    #[inline]
    pub fn as_fn_mut(&mut self) -> Option<&mut ThinFnSummary> {
        match &mut self.kind {
            ThinSummaryKind::Function(func) => Some(func),
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => None,
        }
    }

    /// Borrows the [`ThinVtableFact`] when this summary describes a vtable.
    #[inline]
    #[must_use]
    pub const fn as_vtable(&self) -> Option<&ThinVtableFact> {
        match &self.kind {
            ThinSummaryKind::Vtable(fact) => Some(fact),
            ThinSummaryKind::Function(_) | ThinSummaryKind::Static => None,
        }
    }

    /// Whether this summary describes a `static` item.
    #[inline]
    #[must_use]
    pub const fn is_static(&self) -> bool {
        matches!(self.kind, ThinSummaryKind::Static)
    }

    /// Returns the dropped [`TypeId`] if this summary describes a `DropGlue` function.
    #[inline]
    #[must_use]
    pub const fn drop_glue_ty(&self) -> Option<TypeId> {
        match &self.kind {
            ThinSummaryKind::Function(func) => func.drop_glue_ty,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => None,
        }
    }

    /// Direct call edges of a function summary, or an empty slice for statics and vtables.
    #[inline]
    #[must_use]
    pub fn call_edges(&self) -> &[ThinCallEdge] {
        match &self.kind {
            ThinSummaryKind::Function(func) => &func.call_edges,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => &[],
        }
    }

    /// Trait principals disqualified from closed-world CHA, or an empty slice for non-functions.
    #[inline]
    #[must_use]
    pub fn dyn_disqualified_traits(&self) -> &[DefinitionId] {
        match &self.kind {
            ThinSummaryKind::Function(func) => &func.dyn_disqualified_traits,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => &[],
        }
    }

    /// Escaped enum types observed on boundaries/casts, or an empty slice for non-functions.
    #[inline]
    #[must_use]
    pub fn enum_escape_types(&self) -> &[TypeId] {
        match &self.kind {
            ThinSummaryKind::Function(func) => &func.enum_escape_types,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => &[],
        }
    }

    /// Function `#[inline(...)]` hint (`InlineHint::None` for statics and vtables).
    #[inline]
    #[must_use]
    pub const fn inline_hint(&self) -> InlineHint {
        match &self.kind {
            ThinSummaryKind::Function(func) => func.inline_hint,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => InlineHint::None,
        }
    }

    /// Reachable basic-block count (`0` for statics and vtables).
    #[inline]
    #[must_use]
    pub const fn block_count(&self) -> u16 {
        match &self.kind {
            ThinSummaryKind::Function(func) => func.block_count,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => 0,
        }
    }

    /// Reachable operation count (`0` for statics and vtables).
    #[inline]
    #[must_use]
    pub const fn op_count(&self) -> u16 {
        match &self.kind {
            ThinSummaryKind::Function(func) => func.op_count,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => 0,
        }
    }

    /// JavaScript parameter count (`0` for statics and vtables).
    #[inline]
    #[must_use]
    pub const fn param_count(&self) -> u8 {
        match &self.kind {
            ThinSummaryKind::Function(func) => func.param_count,
            ThinSummaryKind::Static | ThinSummaryKind::Vtable(_) => 0,
        }
    }
}

fn summarize_vtable(vtable: &VtableBody, interns: &Interns) -> ThinSummary {
    let methods = vtable
        .methods
        .iter()
        .map(|method| match method {
            VtableMethod::Method(target) => interns
                .str(target.link_name)
                .map(|s| JsName::new(s.to_owned())),
            VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => None,
        })
        .collect();
    let est_bytes = (16usize.saturating_add(vtable.methods.len().saturating_mul(8)))
        .min(u32::MAX as usize) as u32;
    ThinSummary::new(
        ThinFlags::HAS_BOX_OR_UNSIZE,
        est_bytes,
        ThinSummaryKind::Vtable(ThinVtableFact {
            concrete: vtable.concrete,
            trait_ref: vtable.trait_ref,
            methods,
        }),
    )
}

fn summarize_static(static_body: &StaticBody, interns: &Interns) -> ThinSummary {
    let mut flags = ThinFlags::empty();
    scan_const_tree(&static_body.init, &mut flags, true);
    let types = &interns.types;
    if !const_tree_is_zero_container(&static_body.init) {
        if ty_contains_candidate_by_value(types, static_body.ty, RepresentationCandidate::String) {
            flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
        }
        if ty_contains_candidate_by_value(types, static_body.ty, RepresentationCandidate::Vec) {
            flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
        }
    }
    ThinSummary::new(flags, 0, ThinSummaryKind::Static)
}

fn summarize_function(func: &FnBody, interns: &Interns) -> ThinSummary {
    let cfg = analyze_cfg(func);
    let mut scan = ThinScan::new(func, interns, &cfg.reachable);
    scan.scan_function_header();

    for &block_id in &cfg.reachable {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        let block_in_loop = cfg
            .in_loop
            .get(block_id.0 as usize)
            .copied()
            .unwrap_or(false);
        scan.scan_block(block_in_loop, block);
    }

    scan.finish(cfg.reachable.len())
}
