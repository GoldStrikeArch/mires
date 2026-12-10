//! Imports a callee's metadata without changing the provider or caller on failure.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use rcgjs_object::index_vec::Idx;
use rcgjs_object::jir::interns::FullInternsCheckpoint;

use crate::jir::interns::{BytesId, Interns, SigId, StrId};
use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId};
use crate::jir::repr::{
    Func, OpKind, OpMut, PreAbi, Proj, RCallee, RTerm, ThrowingOpMut, VerifiedFunc,
};
use crate::jir::semantic::{
    ConstTree, DirectItemRef, DropGlue, GlobalReference, HostPayload, StaticStep,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{
    AdtKind, ExportFieldDefault, ExportFieldPolicy, ExportSchema, FieldDescriptor, FieldKey,
    SigAbi, SigDescriptor, SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind, TypeTable,
    VariantDescriptor,
};
use rcgjs_object::object::Header;

use super::super::observed_carriers;
use super::scratch::{CheckedOutUniverse, UniverseScratchPool};
use super::InlineDecline;

type Res<T> = Result<T, InlineDecline>;

/// Opaque identity of one object's `Interns` universe (pointer-backed).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct UniverseKey(usize);

impl UniverseKey {
    pub(crate) fn of_meta(meta: &Metadata<'_>) -> Self {
        Self(std::ptr::from_ref(meta.universe) as usize)
    }

    pub(super) fn of_interns(interns: &Interns) -> Self {
        Self(std::ptr::from_ref(interns) as usize)
    }

    pub(crate) const fn as_raw(self) -> usize {
        self.0
    }
}

/// Snapshot of a `TypeTable`'s descriptor count used to invalidate reachability/remap caches
/// whenever cross-universe interning appends new descriptors.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct TypeTableLen(usize);

impl TypeTableLen {
    pub(super) fn of(interns: &Interns) -> Self {
        Self(interns.types.len())
    }

    const fn is_under_budget(self) -> bool {
        self.0 <= 4096
    }
}

#[derive(Clone)]
pub(crate) struct Metadata<'a> {
    pub universe: &'a Interns,
    pub interns: Cow<'a, Interns>,
    pub origins: Option<Cow<'a, OriginTable>>,
    pub header: Option<&'a Header>,
    pub summary: Option<Cow<'a, ItemSummary>>,
}

impl Metadata<'_> {
    pub fn compatible(&self, provider: &Self) -> bool {
        headers_compatible(
            self.header,
            self.universe,
            provider.header,
            provider.universe,
        )
    }
}

fn headers_compatible(
    caller_header: Option<&Header>,
    caller_universe: &Interns,
    provider_header: Option<&Header>,
    provider_universe: &Interns,
) -> bool {
    match (caller_header, provider_header) {
        (Some(a), Some(b)) => {
            a.jir_schema == b.jir_schema
                && a.rustc_version_hash == b.rustc_version_hash
                && a.data_layout == b.data_layout
                && a.emit_args == b.emit_args
        }
        (None, None) => std::ptr::eq(caller_universe, provider_universe),
        _ => false,
    }
}

/// Copy-on-write reference to an [`OriginTable`] whose owned form is `Arc`-shared so
/// snapshots, overlays, and trial states clone in O(1) and multi-site batches mutate in place
/// once uniquely owned.
#[derive(Clone, Debug)]
pub(super) enum OriginRef<'m> {
    Borrowed(&'m OriginTable),
    Shared(Arc<OriginTable>),
}

impl<'m> OriginRef<'m> {
    pub(super) fn from_cow_ref(cow: &Cow<'m, OriginTable>) -> Self {
        match cow {
            Cow::Borrowed(r) => Self::Borrowed(r),
            Cow::Owned(o) => Self::Shared(Arc::new(o.clone())),
        }
    }

    pub(super) fn make_mut(&mut self) -> &mut OriginTable {
        match self {
            Self::Borrowed(r) => {
                *self = Self::Shared(Arc::new((*r).clone()));
                match self {
                    Self::Shared(arc) => Arc::make_mut(arc),
                    Self::Borrowed(_) => unreachable!(),
                }
            }
            Self::Shared(arc) => Arc::make_mut(arc),
        }
    }

    pub(super) fn into_cow(self) -> Cow<'m, OriginTable> {
        match self {
            Self::Borrowed(r) => Cow::Borrowed(r),
            Self::Shared(arc) => Cow::Owned(Arc::unwrap_or_clone(arc)),
        }
    }
}

impl Deref for OriginRef<'_> {
    type Target = OriginTable;

    #[inline]
    fn deref(&self) -> &OriginTable {
        match self {
            Self::Borrowed(r) => r,
            Self::Shared(arc) => arc,
        }
    }
}

impl PartialEq for OriginRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for OriginRef<'_> {}

/// Internal inliner working metadata using O(1)-clonable [`OriginRef`] so DAG snapshots,
/// overlays, and multi-site trial states never deep-clone [`OriginTable`].
#[derive(Clone)]
pub(super) struct WorkMeta<'m> {
    pub(super) universe: &'m Interns,
    pub(super) interns: Cow<'m, Interns>,
    pub(super) origins: Option<OriginRef<'m>>,
    pub(super) header: Option<&'m Header>,
    pub(super) summary: Option<Cow<'m, ItemSummary>>,
}

impl<'m> WorkMeta<'m> {
    pub(super) fn from_metadata(meta: &Metadata<'m>) -> Self {
        Self {
            universe: meta.universe,
            interns: meta.interns.clone(),
            origins: meta.origins.as_ref().map(OriginRef::from_cow_ref),
            header: meta.header,
            summary: meta.summary.clone(),
        }
    }

    pub(super) fn into_metadata(self) -> Metadata<'m> {
        Metadata {
            universe: self.universe,
            interns: self.interns,
            origins: self.origins.map(OriginRef::into_cow),
            header: self.header,
            summary: self.summary,
        }
    }

    #[inline]
    pub(super) fn as_ref(&self) -> MetaRef<'_> {
        MetaRef {
            universe: self.universe,
            interns: self.interns.as_ref(),
            interns_is_borrowed: matches!(self.interns, Cow::Borrowed(_)),
            origins: self.origins.as_deref(),
            header: self.header,
            summary: self.summary.as_deref(),
        }
    }

    #[inline]
    pub(super) fn as_measure_view<'a>(&'a self, active_interns: &'a Interns) -> Metadata<'a> {
        Metadata {
            universe: self.universe,
            interns: Cow::Borrowed(active_interns),
            origins: self.origins.as_deref().map(Cow::Borrowed),
            header: self.header,
            summary: self.summary.as_deref().map(Cow::Borrowed),
        }
    }

    #[inline]
    pub(super) fn compatible(&self, provider: MetaRef<'_>) -> bool {
        headers_compatible(
            self.header,
            self.universe,
            provider.header,
            provider.universe,
        )
    }

    #[inline]
    pub(super) fn universe_key(&self) -> UniverseKey {
        UniverseKey::of_interns(self.universe)
    }
}

/// Zero-copy borrowed metadata handle unifying external [`Metadata`] and internal [`WorkMeta`].
#[derive(Clone, Copy)]
pub(super) struct MetaRef<'a> {
    pub(super) universe: &'a Interns,
    pub(super) interns: &'a Interns,
    pub(super) interns_is_borrowed: bool,
    pub(super) origins: Option<&'a OriginTable>,
    pub(super) header: Option<&'a Header>,
    pub(super) summary: Option<&'a ItemSummary>,
}

impl<'a> MetaRef<'a> {
    #[inline]
    pub(super) fn from_metadata(meta: &'a Metadata<'_>) -> Self {
        Self {
            universe: meta.universe,
            interns: meta.interns.as_ref(),
            interns_is_borrowed: matches!(meta.interns, Cow::Borrowed(_)),
            origins: meta.origins.as_deref(),
            header: meta.header,
            summary: meta.summary.as_deref(),
        }
    }

    #[inline]
    pub(super) fn compatible(self, provider: MetaRef<'_>) -> bool {
        headers_compatible(
            self.header,
            self.universe,
            provider.header,
            provider.universe,
        )
    }

    #[inline]
    pub(super) fn universe_key(self) -> UniverseKey {
        UniverseKey::of_interns(self.universe)
    }

    /// Resolves this item's wave-start base [`Interns`] through `universe_overrides` in
    /// O(log |universes|) without cloning the global metadata map.
    #[inline]
    pub(super) fn resolve_interns<'b>(
        self,
        universe_overrides: &BTreeMap<UniverseKey, &'b Interns>,
    ) -> &'b Interns
    where
        'a: 'b,
    {
        if self.interns_is_borrowed && !universe_overrides.is_empty() {
            if let Some(&active) = universe_overrides.get(&self.universe_key()) {
                return active;
            }
        }
        self.interns
    }
}

/// Compact, lifetime-free record of entries appended beyond a base [`Interns`] table by
/// cross-universe imports for one caller (typically ~1–4 KB instead of a full ~5–15 MB clone).
#[derive(Clone, Debug)]
pub(super) struct InternsDelta {
    pub(super) base_strings: usize,
    pub(super) extra_strings: Vec<String>,
    pub(super) base_bytes: usize,
    pub(super) extra_bytes: Vec<Vec<u8>>,
    pub(super) base_sigs: usize,
    pub(super) extra_sigs: Vec<SigDescriptor>,
    pub(super) base_source_facts: usize,
    pub(super) extra_source_facts: Vec<SourceFact>,
    pub(super) base_types: usize,
    pub(super) extra_types: Vec<TypeDescriptor>,
    extra_types_index: Option<BTreeMap<TypeId, usize>>,
    pub(super) extra_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    pub(super) extra_sentinel_none: Option<String>,
    pub(super) extra_export_schemas: Vec<(TypeId, ExportSchema)>,
}

impl InternsDelta {
    pub(super) fn extract_delta(
        interns: &Interns,
        mark: FullInternsCheckpoint,
        added_export_schemas: &[TypeId],
    ) -> Self {
        let base_strings = mark.strings();
        let extra_strings: Vec<String> = interns.strings.iter_from(base_strings).cloned().collect();
        let base_bytes = mark.bytes();
        let extra_bytes: Vec<Vec<u8>> = interns.bytes.iter_from(base_bytes).cloned().collect();
        let base_sigs = mark.sigs();
        let extra_sigs: Vec<SigDescriptor> = interns.sigs.iter_from(base_sigs).cloned().collect();
        let base_source_facts = mark.source_facts();
        let extra_source_facts: Vec<SourceFact> = interns
            .source_facts
            .iter_from(base_source_facts)
            .cloned()
            .collect();
        let base_types = mark.types();
        let extra_types: Vec<TypeDescriptor> =
            interns.types.iter_from(base_types).cloned().collect();
        let extra_types_index = (extra_types.len() > 16).then(|| {
            extra_types
                .iter()
                .enumerate()
                .map(|(i, desc)| (desc.id, i))
                .collect()
        });
        let mut extra_specialized_enum_reprs = Vec::new();
        for desc in &extra_types {
            if let Some(spec) = interns.types.specialized_enum_repr(desc.id) {
                extra_specialized_enum_reprs.push((desc.id, spec));
            }
        }
        let extra_sentinel_none = if mark.sentinel_was_none() {
            interns.types.sentinel_none().map(str::to_owned)
        } else {
            None
        };
        let mut extra_export_schemas = Vec::new();
        for &id in added_export_schemas {
            if let Some(schema) = interns.export_schema(id) {
                extra_export_schemas.push((id, schema.clone()));
            }
        }
        Self {
            base_strings,
            extra_strings,
            base_bytes,
            extra_bytes,
            base_sigs,
            extra_sigs,
            base_source_facts,
            extra_source_facts,
            base_types,
            extra_types,
            extra_types_index,
            extra_specialized_enum_reprs,
            extra_sentinel_none,
            extra_export_schemas,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.extra_strings.is_empty()
            && self.extra_bytes.is_empty()
            && self.extra_sigs.is_empty()
            && self.extra_source_facts.is_empty()
            && self.extra_types.is_empty()
            && self.extra_specialized_enum_reprs.is_empty()
            && self.extra_sentinel_none.is_none()
            && self.extra_export_schemas.is_empty()
    }

    pub(super) fn ty(&self, id: TypeId) -> Option<&TypeDescriptor> {
        if let Some(index) = &self.extra_types_index {
            index.get(&id).map(|&pos| &self.extra_types[pos])
        } else {
            self.extra_types.iter().find(|desc| desc.id == id)
        }
    }

    pub(super) fn specialized_enum_repr(&self, id: TypeId) -> Option<SpecializedEnumRepr> {
        self.extra_specialized_enum_reprs
            .iter()
            .find_map(|&(ty_id, spec)| (ty_id == id).then_some(spec))
    }

    pub(super) fn export_schema(&self, id: TypeId) -> Option<&ExportSchema> {
        self.extra_export_schemas
            .iter()
            .find_map(|(ty_id, schema)| (*ty_id == id).then_some(schema))
    }

    /// Whether any added export schema targets a `TypeId` that already existed in the base table.
    fn has_base_export_schema(&self) -> bool {
        self.extra_export_schemas
            .iter()
            .any(|(id, _)| self.ty(*id).is_none())
    }
}

/// Read-only borrowed view over either a full [`Interns`] or a base [`Interns`] plus compact
/// [`InternsDelta`], letting DAG overlays inspect modified callees with zero `Interns` cloning.
#[derive(Clone, Copy)]
pub(super) enum InternsView<'a> {
    Full(&'a Interns),
    Delta {
        base: &'a Interns,
        delta: &'a InternsDelta,
    },
}

impl<'a> From<&'a Interns> for InternsView<'a> {
    fn from(interns: &'a Interns) -> Self {
        Self::Full(interns)
    }
}

impl<'a> InternsView<'a> {
    #[inline]
    pub(super) fn base_interns(self) -> &'a Interns {
        match self {
            Self::Full(interns) | Self::Delta { base: interns, .. } => interns,
        }
    }

    #[inline]
    pub(super) fn base_types(self) -> &'a TypeTable {
        &self.base_interns().types
    }

    #[inline]
    pub(super) fn str(self, id: StrId) -> Option<&'a str> {
        match self {
            Self::Full(interns) => interns.str(id),
            Self::Delta { base, delta } => {
                if id.index() < delta.base_strings {
                    base.str(id)
                } else {
                    delta
                        .extra_strings
                        .get(id.index() - delta.base_strings)
                        .map(String::as_str)
                }
            }
        }
    }

    #[inline]
    pub(super) fn bytes(self, id: BytesId) -> Option<&'a [u8]> {
        match self {
            Self::Full(interns) => interns.bytes(id),
            Self::Delta { base, delta } => {
                if id.index() < delta.base_bytes {
                    base.bytes(id)
                } else {
                    delta
                        .extra_bytes
                        .get(id.index() - delta.base_bytes)
                        .map(Vec::as_slice)
                }
            }
        }
    }

    #[inline]
    pub(super) fn sig(self, id: SigId) -> Option<&'a SigDescriptor> {
        match self {
            Self::Full(interns) => interns.sig(id),
            Self::Delta { base, delta } => {
                if id.index() < delta.base_sigs {
                    base.sig(id)
                } else {
                    delta.extra_sigs.get(id.index() - delta.base_sigs)
                }
            }
        }
    }

    #[inline]
    pub(super) fn source_fact(self, id: SourceFactId) -> Option<&'a SourceFact> {
        match self {
            Self::Full(interns) => interns.source_fact(id),
            Self::Delta { base, delta } => {
                if id.index() < delta.base_source_facts {
                    base.source_fact(id)
                } else {
                    delta
                        .extra_source_facts
                        .get(id.index() - delta.base_source_facts)
                }
            }
        }
    }

    #[inline]
    pub(super) fn ty(self, id: TypeId) -> Option<&'a TypeDescriptor> {
        match self {
            Self::Full(interns) => interns.ty(id),
            Self::Delta { base, delta } => delta.ty(id).or_else(|| base.ty(id)),
        }
    }

    pub(super) fn location_type_ids(self) -> Vec<TypeId> {
        use rcgjs_object::jir::types::{AdtKind, TypeKind};
        let is_location = |desc: &TypeDescriptor| -> bool {
            matches!(
                &desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { name, fields },
                    ..
                } if fields.len() >= 3 && self.str(*name) == Some("Location")
            )
        };
        let mut out = Vec::new();
        match self {
            Self::Full(interns) => {
                for desc in interns.types.iter() {
                    if is_location(desc) {
                        out.push(desc.id);
                    }
                }
            }
            Self::Delta { base, delta } => {
                for desc in base.types.iter() {
                    if is_location(desc) {
                        out.push(desc.id);
                    }
                }
                for desc in &delta.extra_types {
                    if is_location(desc) {
                        out.push(desc.id);
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub(super) fn specialized_enum_repr(self, id: TypeId) -> Option<SpecializedEnumRepr> {
        match self {
            Self::Full(interns) => interns.types.specialized_enum_repr(id),
            Self::Delta { base, delta } => delta
                .specialized_enum_repr(id)
                .or_else(|| base.types.specialized_enum_repr(id)),
        }
    }

    #[inline]
    pub(super) fn sentinel_none(self) -> Option<&'a str> {
        match self {
            Self::Full(interns) => interns.types.sentinel_none(),
            Self::Delta { base, delta } => delta
                .extra_sentinel_none
                .as_deref()
                .or_else(|| base.types.sentinel_none()),
        }
    }

    #[inline]
    pub(super) fn export_schema(self, id: TypeId) -> Option<&'a ExportSchema> {
        match self {
            Self::Full(interns) => interns.export_schema(id),
            Self::Delta { base, delta } => {
                delta.export_schema(id).or_else(|| base.export_schema(id))
            }
        }
    }
}

/// A cross-universe callee body and origin table whose `Interns` references have already been
/// remapped into a caller universe.
#[cfg(test)]
pub(crate) struct PreImportedCallee {
    pub func: Func,
    pub origins: Option<OriginTable>,
}

/// Reusable per-worker traversal buffers for [`SameUnivGraph::Dense`].
#[derive(Default)]
pub(super) struct DenseScratch {
    seen_stamp: Vec<u32>,
    stamp: u32,
    pending: Vec<u32>,
}

impl DenseScratch {
    fn reset(&mut self, len: usize) -> u32 {
        if self.seen_stamp.len() < len {
            self.seen_stamp.resize(len, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen_stamp.fill(0);
            self.stamp = 1;
        }
        self.pending.clear();
        self.stamp
    }
}

/// Immutable per-universe type reachability / validity graph shared across workers via `Arc`.
///
/// Keyed by immutable `(UniverseKey, TypeTableLen)` so cross-universe growth automatically
/// invalidates stale entries without risking glibc tcache ABA on transient copies.
pub(super) enum SameUnivGraph {
    UnderBudget {
        present: HashSet<TypeId>,
        bad: HashSet<TypeId>,
    },
    Dense {
        id_to_idx: HashMap<TypeId, u32>,
        adj: Vec<Vec<u32>>,
        is_bad: Vec<bool>,
    },
}

impl SameUnivGraph {
    pub(super) fn build(interns: &Interns) -> Self {
        let view = InternsView::Full(interns);
        let n = interns.types.len();
        let mut id_to_idx: HashMap<TypeId, u32> = HashMap::with_capacity(n);
        for (i, desc) in interns.types.iter().enumerate() {
            id_to_idx.insert(desc.id, i as u32);
        }
        if n <= 4096 {
            let mut direct_bad = vec![false; n];
            let mut any_bad = false;
            for (i, desc) in interns.types.iter().enumerate() {
                let mut missing = false;
                if for_each_type_child(view, desc, |child| {
                    if !id_to_idx.contains_key(&child) {
                        missing = true;
                    }
                })
                .is_err()
                    || missing
                {
                    direct_bad[i] = true;
                    any_bad = true;
                }
            }
            let mut bad = HashSet::new();
            if any_bad {
                let mut rev: Vec<Vec<u32>> = vec![Vec::new(); n];
                for (i, desc) in interns.types.iter().enumerate() {
                    let _ = for_each_type_child(view, desc, |child| {
                        if let Some(&c_idx) = id_to_idx.get(&child) {
                            rev[c_idx as usize].push(i as u32);
                        }
                    });
                }
                let mut work: Vec<u32> = direct_bad
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| b.then_some(i as u32))
                    .collect();
                while let Some(u) = work.pop() {
                    for &parent in &rev[u as usize] {
                        if !direct_bad[parent as usize] {
                            direct_bad[parent as usize] = true;
                            work.push(parent);
                        }
                    }
                }
                for (desc, &b) in interns.types.iter().zip(&direct_bad) {
                    if b {
                        bad.insert(desc.id);
                    }
                }
            }
            let present: HashSet<TypeId> = id_to_idx.into_keys().collect();
            return Self::UnderBudget { present, bad };
        }

        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut is_bad: Vec<bool> = vec![false; n];
        for (i, desc) in interns.types.iter().enumerate() {
            let mut edges = Vec::new();
            let mut missing = false;
            let res = for_each_type_child(view, desc, |child| {
                if let Some(&c_idx) = id_to_idx.get(&child) {
                    edges.push(c_idx);
                } else {
                    missing = true;
                }
            });
            if res.is_err() || missing {
                is_bad[i] = true;
            }
            adj[i] = edges;
        }
        Self::Dense {
            id_to_idx,
            adj,
            is_bad,
        }
    }

    pub(super) fn validate(
        &self,
        interns: &Interns,
        body: &Func,
        scratch: &mut DenseScratch,
    ) -> Res<()> {
        match self {
            Self::UnderBudget { present, bad } => {
                let mut need_slow = false;
                visit_body_types(body, |id| {
                    if !present.contains(&id) || bad.contains(&id) {
                        need_slow = true;
                    }
                })?;
                if need_slow {
                    validate_same_universe(interns, body)
                } else {
                    Ok(())
                }
            }
            Self::Dense {
                id_to_idx,
                adj,
                is_bad,
            } => {
                let cur = scratch.reset(adj.len());
                let mut visited = 0usize;
                let mut need_slow = false;
                visit_body_types(body, |id| {
                    if need_slow {
                        return;
                    }
                    let Some(&idx) = id_to_idx.get(&id) else {
                        need_slow = true;
                        return;
                    };
                    if scratch.seen_stamp[idx as usize] != cur {
                        scratch.seen_stamp[idx as usize] = cur;
                        visited += 1;
                        scratch.pending.push(idx);
                    }
                })?;
                if need_slow {
                    return validate_same_universe(interns, body);
                }
                while let Some(u) = scratch.pending.pop() {
                    if visited > 4096 {
                        return Err(InlineDecline::TypeBudget);
                    }
                    if is_bad[u as usize] {
                        return validate_same_universe(interns, body);
                    }
                    for &v in &adj[u as usize] {
                        if scratch.seen_stamp[v as usize] != cur {
                            scratch.seen_stamp[v as usize] = cur;
                            visited += 1;
                            scratch.pending.push(v);
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

struct CachedSameUnivGraph {
    types_len: TypeTableLen,
    sigs_len: usize,
    graph: Arc<SameUnivGraph>,
}

/// Thread-safe cache of read-only [`SameUnivGraph`]s shared across all workers of one DAG or
/// multi-wave execution, keyed by immutable original [`UniverseKey`] plus `(TypeTableLen, sigs_len)`
/// so untouched universes stay cached across waves while grown universes rebuild with zero ABA risk.
#[derive(Default)]
pub(super) struct SameUnivGraphCache {
    graphs: Mutex<BTreeMap<UniverseKey, CachedSameUnivGraph>>,
}

impl SameUnivGraphCache {
    pub(super) fn get_or_build(
        &self,
        uk: Option<UniverseKey>,
        interns: &Interns,
    ) -> Arc<SameUnivGraph> {
        let cur_types = TypeTableLen::of(interns);
        let cur_sigs = interns.sigs.len();
        let Some(uk) = uk else {
            return Arc::new(SameUnivGraph::build(interns));
        };
        {
            let guard = self.graphs.lock().expect("same-univ graph cache poisoned");
            if let Some(entry) = guard.get(&uk) {
                if entry.types_len == cur_types && entry.sigs_len == cur_sigs {
                    return Arc::clone(&entry.graph);
                }
            }
        }
        let built = Arc::new(SameUnivGraph::build(interns));
        let mut guard = self.graphs.lock().expect("same-univ graph cache poisoned");
        match guard.entry(uk) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                let entry = occ.get();
                if entry.types_len == cur_types && entry.sigs_len == cur_sigs {
                    Arc::clone(&entry.graph)
                } else {
                    occ.insert(CachedSameUnivGraph {
                        types_len: cur_types,
                        sigs_len: cur_sigs,
                        graph: Arc::clone(&built),
                    });
                    built
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(CachedSameUnivGraph {
                    types_len: cur_types,
                    sigs_len: cur_sigs,
                    graph: Arc::clone(&built),
                });
                built
            }
        }
    }

    /// Evicts any cached graph for `uk` whose recorded `(types_len, sigs_len)` no longer matches
    /// the committed universe snapshot, immediately freeing stale graph memory at wave boundaries
    /// while keeping string-only updates cached.
    pub(super) fn evict_if_stale(&self, uk: UniverseKey, cur_types: TypeTableLen, cur_sigs: usize) {
        let mut guard = self.graphs.lock().expect("same-univ graph cache poisoned");
        let stale = guard
            .get(&uk)
            .is_some_and(|entry| entry.types_len != cur_types || entry.sigs_len != cur_sigs);
        if stale {
            guard.remove(&uk);
        }
    }
}

/// Per-caller import backend used by parallel DAG and wave workers.
///
/// Checks out a scratch copy of `caller_base` from [`UniverseScratchPool`] lazily only on the
/// first cross-universe or non-empty-delta import, uses O(delta) same-base fast paths when a
/// caller reads a modified same-universe callee via [`InternsView::Delta`], and keys caches only
/// on immutable original [`UniverseKey`]s.
pub(super) struct ScratchBackend<'a, 'w, 'p> {
    pub(super) scratch_pool: &'a UniverseScratchPool,
    pub(super) graph_cache: &'a SameUnivGraphCache,
    pub(super) dense_scratch: &'p mut DenseScratch,
    pub(super) caller_base_key: Option<UniverseKey>,
    pub(super) caller_base: &'w Interns,
    pub(super) universe_overrides: &'a BTreeMap<UniverseKey, &'w Interns>,
    pub(super) checked_out: &'p mut Option<CheckedOutUniverse<'a>>,
    pub(super) cross_verified: &'p mut BTreeMap<(UniverseKey, TypeTableLen), HashSet<TypeId>>,
}

impl ScratchBackend<'_, '_, '_> {
    pub(super) fn caller_interns(&self) -> &Interns {
        if let Some(co) = self.checked_out.as_ref() {
            co.interns()
        } else {
            self.caller_base
        }
    }

    pub(super) fn import_in_place(
        &mut self,
        caller: &mut WorkMeta<'_>,
        provider: MetaRef<'_>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
        call: OriginId,
    ) -> Res<(Func, bool)> {
        let _scope = crate::profile::scope("inline.import");
        if !caller.compatible(provider) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let source_base = provider.resolve_interns(self.universe_overrides);
        let effective_delta = provider_delta.filter(|d| !d.is_empty());
        let same_base = std::ptr::eq(self.caller_base, source_base);

        // True same-universe fast path: provider has no delta beyond `caller_base` (which is a
        // prefix of any checked-out scratch table), so zero remapping or checkout is needed.
        if same_base && effective_delta.is_none() {
            let graph = self
                .graph_cache
                .get_or_build(self.caller_base_key, self.caller_base);
            graph.validate(self.caller_base, body, self.dense_scratch)?;
            let mut body = body.clone();
            append_origins_same_universe(&mut caller.origins, provider.origins, &mut body, call)?;
            return Ok((body, false));
        }

        let co = self.checked_out.get_or_insert_with(|| {
            self.scratch_pool
                .checkout(self.caller_base_key, self.caller_base)
        });
        let target = co.interns_mut();
        let mark = target.checkpoint();

        if same_base {
            let delta = effective_delta.expect("checked Some above");
            let source = InternsView::Delta {
                base: source_base,
                delta,
            };
            let source_sentinel = source.sentinel_none().map(str::to_owned);
            let base_graph = self
                .graph_cache
                .get_or_build(self.caller_base_key, self.caller_base);
            let same_base_types = (!delta.has_base_export_schema()).then(|| {
                let under_budget = matches!(&*base_graph, SameUnivGraph::UnderBudget { .. })
                    && self.caller_base.types.len() + delta.extra_types.len() <= 4096;
                let base_cur_stamp = match &*base_graph {
                    SameUnivGraph::Dense { adj, .. } => self.dense_scratch.reset(adj.len()),
                    SameUnivGraph::UnderBudget { .. } => 0,
                };
                SameBaseTypeSkip {
                    delta,
                    base_graph: &base_graph,
                    dense_scratch: self.dense_scratch,
                    base_cur_stamp,
                    base_visited: 0,
                    under_budget,
                }
            });
            let result = run_remap_import_in_place(
                source,
                target,
                &mut caller.origins,
                provider.origins,
                body,
                call,
                RemapOptions {
                    already_verified: None,
                    skip_verified: false,
                    same_base_delta: Some(delta),
                    same_base_types,
                },
            );
            return match result {
                Ok(out) => {
                    commit_remap_outputs(
                        co,
                        source_sentinel.as_deref(),
                        out.new_types,
                        out.new_specialized_enum_reprs,
                        out.new_export_schemas,
                    );
                    caller.interns = Cow::Borrowed(caller.universe);
                    Ok((out.body, true))
                }
                Err(err) => {
                    co.interns_mut().rollback(mark);
                    Err(err)
                }
            };
        }

        let source = match effective_delta {
            Some(delta) => InternsView::Delta {
                base: source_base,
                delta,
            },
            None => InternsView::Full(source_base),
        };
        let source_sentinel = source.sentinel_none().map(str::to_owned);
        let cache_key = effective_delta.is_none().then(|| {
            let source_uk = if provider.interns_is_borrowed {
                provider.universe_key()
            } else {
                UniverseKey::of_interns(source_base)
            };
            (source_uk, TypeTableLen::of(source_base))
        });
        let already_verified = cache_key.and_then(|k| self.cross_verified.get(&k));
        let skip_verified = cache_key.is_some_and(|(_, len)| len.is_under_budget());
        let result = run_remap_import_in_place(
            source,
            target,
            &mut caller.origins,
            provider.origins,
            body,
            call,
            RemapOptions {
                already_verified,
                skip_verified,
                same_base_delta: None,
                same_base_types: None,
            },
        );
        match result {
            Ok(out) => {
                commit_remap_outputs(
                    co,
                    source_sentinel.as_deref(),
                    out.new_types,
                    out.new_specialized_enum_reprs,
                    out.new_export_schemas,
                );
                if let Some(k) = cache_key {
                    self.cross_verified
                        .entry(k)
                        .or_default()
                        .extend(out.verified_ids);
                }
                caller.interns = Cow::Borrowed(caller.universe);
                Ok((out.body, true))
            }
            Err(err) => {
                co.interns_mut().rollback(mark);
                Err(err)
            }
        }
    }
}

fn commit_remap_outputs(
    co: &mut CheckedOutUniverse<'_>,
    source_sentinel: Option<&str>,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
) {
    let target = co.interns_mut();
    for ty in new_types {
        target.intern_type(ty);
    }
    for (id, spec) in new_specialized_enum_reprs {
        if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
            if let Some(sentinel) = source_sentinel {
                if target.types.sentinel_none().is_none() {
                    target.types.set_sentinel_none(Some(sentinel.to_owned()));
                }
            }
        }
        target.types.set_specialized_enum_repr(id, spec);
    }
    for (id, schema) in new_export_schemas {
        if !schema.is_empty() && co.interns().export_schema(id).is_none() {
            co.interns_mut().intern_export_schema(id, schema);
            co.record_added_export_schema(id);
        }
    }
}

/// Per-universe pool of indexed mutable `Interns` tables shared across callers of one inliner run.
///
/// Same-universe imports skip cloning and remapping `Interns` completely; cross-universe imports
/// clone and index each caller universe at most once per inliner run instead of once per site.
pub(crate) struct InternsPool {
    universes: BTreeMap<UniverseKey, Interns>,
    same_univ_cache: BTreeMap<UniverseKey, CachedSameUnivGraph>,
    dense_scratch: DenseScratch,
    cross_univ_verified: BTreeMap<(UniverseKey, UniverseKey, TypeTableLen), HashSet<TypeId>>,
}

impl InternsPool {
    pub(crate) fn new() -> Self {
        Self {
            universes: BTreeMap::new(),
            same_univ_cache: BTreeMap::new(),
            dense_scratch: DenseScratch::default(),
            cross_univ_verified: BTreeMap::new(),
        }
    }

    fn interns_from<'a>(
        universes: &'a BTreeMap<UniverseKey, Interns>,
        meta: &'a Metadata<'_>,
    ) -> &'a Interns {
        if matches!(meta.interns, Cow::Borrowed(_)) {
            if let Some(indexed) = universes.get(&Self::universe_key(meta)) {
                return indexed;
            }
        }
        meta.interns.as_ref()
    }

    fn interns_from_ref<'a>(
        universes: &'a BTreeMap<UniverseKey, Interns>,
        meta: MetaRef<'a>,
    ) -> &'a Interns {
        if meta.interns_is_borrowed {
            if let Some(indexed) = universes.get(&meta.universe_key()) {
                return indexed;
            }
        }
        meta.interns
    }

    pub(crate) fn universe_key(meta: &Metadata<'_>) -> UniverseKey {
        UniverseKey::of_meta(meta)
    }

    /// Returns the canonical pooled [`Interns`] for `uk` if promoted.
    pub(super) fn universe_interns(&self, uk: UniverseKey) -> Option<&Interns> {
        self.universes.get(&uk)
    }

    /// Returns the active `Interns` for `meta` (its pooled mutable universe if promoted, else its
    /// own borrowed/owned table).
    pub(crate) fn interns_of<'a>(&'a self, meta: &'a Metadata<'_>) -> &'a Interns {
        Self::interns_from(&self.universes, meta)
    }

    pub(super) fn interns_of_ref<'a>(&'a self, meta: MetaRef<'a>) -> &'a Interns {
        Self::interns_from_ref(&self.universes, meta)
    }

    pub(super) fn interns_of_work<'a>(&'a self, meta: &'a WorkMeta<'_>) -> &'a Interns {
        Self::interns_from_ref(&self.universes, meta.as_ref())
    }

    fn get_or_build_same_univ_graph(
        cache: &mut BTreeMap<UniverseKey, CachedSameUnivGraph>,
        uk: Option<UniverseKey>,
        interns: &Interns,
    ) -> Arc<SameUnivGraph> {
        let cur_types = TypeTableLen::of(interns);
        let cur_sigs = interns.sigs.len();
        let Some(uk) = uk else {
            return Arc::new(SameUnivGraph::build(interns));
        };
        if let Some(entry) = cache.get(&uk) {
            if entry.types_len == cur_types && entry.sigs_len == cur_sigs {
                return Arc::clone(&entry.graph);
            }
        }
        let built = Arc::new(SameUnivGraph::build(interns));
        cache.insert(
            uk,
            CachedSameUnivGraph {
                types_len: cur_types,
                sigs_len: cur_sigs,
                graph: Arc::clone(&built),
            },
        );
        built
    }

    /// Removes and returns a finalized committed universe table, evicting any cache entries
    /// keyed on the removed universe or its pooled `Interns` address so subsequent callers in the
    /// same universe start cleanly without stale verification entries or ABA address reuse.
    pub(crate) fn finalize_universe(&mut self, uk: UniverseKey) -> Option<Interns> {
        let entry_key = self.universes.get(&uk).map(UniverseKey::of_interns);
        let removed = self.universes.remove(&uk);
        if removed.is_some() {
            self.cross_univ_verified
                .retain(|&(target_uk, source_uk, _), _| {
                    target_uk != uk
                        && source_uk != uk
                        && entry_key.is_none_or(|ek| target_uk != ek && source_uk != ek)
                });
            self.same_univ_cache.remove(&uk);
            if let Some(ek) = entry_key {
                self.same_univ_cache.remove(&ek);
            }
        }
        removed
    }

    /// Applies a worker's compact [`InternsDelta`] into `base_meta`'s canonical pooled universe in
    /// O(|delta|) time, rewriting `func` and `origins` only when appended indices shifted relative
    /// to `delta.base_*`.
    ///
    /// Rolls back `self.universes` atomically on any conflict or remap failure.
    pub(super) fn apply_delta(
        &mut self,
        base_meta: &Metadata<'_>,
        delta: &InternsDelta,
        func: &mut VerifiedFunc<PreAbi>,
        origins: &mut Option<OriginRef<'_>>,
    ) -> Res<()> {
        let _scope = crate::profile::scope("inline.import");
        if delta.is_empty() {
            return Ok(());
        }
        if !matches!(base_meta.interns, Cow::Borrowed(_)) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let caller_uk = Self::universe_key(base_meta);
        let inserted_fresh = !self.universes.contains_key(&caller_uk);
        let target = self
            .universes
            .entry(caller_uk)
            .or_insert_with(|| base_meta.interns.as_ref().clone());
        debug_assert!(target.strings.len() >= delta.base_strings);
        debug_assert!(target.bytes.len() >= delta.base_bytes);
        debug_assert!(target.sigs.len() >= delta.base_sigs);
        debug_assert!(target.source_facts.len() >= delta.base_source_facts);
        debug_assert!(target.types.len() >= delta.base_types);

        let mark = target.checkpoint_full();
        let mut added_export_schemas: Vec<TypeId> = Vec::new();
        let res = apply_delta_to_target(target, delta, func, origins, &mut added_export_schemas);
        if let Err(err) = res {
            if inserted_fresh {
                self.universes.remove(&caller_uk);
            } else {
                target.rollback_full(mark, &added_export_schemas);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Pre-validates a same-universe callee or pre-remaps a cross-universe callee's body,
    /// reachable types, and origin table string/source-fact fields into `caller`'s universe once.
    #[cfg(test)]
    pub(crate) fn pre_import_callee(
        &mut self,
        caller: &Metadata<'_>,
        provider: &Metadata<'_>,
        body: &Func,
    ) -> Res<Option<PreImportedCallee>> {
        let _scope = crate::profile::scope("inline.import");
        if !caller.compatible(provider) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let caller_uk = Self::universe_key(caller);
        let caller_interns = Self::interns_from(&self.universes, caller);
        let provider_interns = Self::interns_from(&self.universes, provider);
        if std::ptr::eq(caller_interns, provider_interns) {
            let key = matches!(caller.interns, Cow::Borrowed(_)).then_some(caller_uk);
            let graph =
                Self::get_or_build_same_univ_graph(&mut self.same_univ_cache, key, caller_interns);
            graph.validate(caller_interns, body, &mut self.dense_scratch)?;
            return Ok(None);
        }

        let mut target = if let Some(existing) = self.universes.remove(&caller_uk) {
            existing
        } else {
            caller.interns.as_ref().clone()
        };
        let mark = target.checkpoint();
        let source_interns = Self::interns_from(&self.universes, provider);
        let source_uk = if matches!(provider.interns, Cow::Borrowed(_)) {
            Self::universe_key(provider)
        } else {
            UniverseKey::of_interns(source_interns)
        };
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = (caller_uk, source_uk, source_len);
        let skip_verified = source_len.is_under_budget();
        let source_sentinel = source_interns.types.sentinel_none().map(str::to_owned);
        let result = {
            let source = InternsView::Full(Self::interns_from(&self.universes, provider));
            let already_verified = self.cross_univ_verified.get(&cross_key);
            let mut remap = Remap::new(
                source,
                &mut target,
                RemapOptions {
                    already_verified,
                    skip_verified,
                    same_base_delta: None,
                    same_base_types: None,
                },
            );
            let mut body = body.clone();
            remap_func(&mut remap, &mut body).and_then(|()| {
                remap.types()?;
                let origins = pre_remap_origins(provider.origins.as_deref(), &mut remap)?;
                let new_types = std::mem::take(&mut remap.new_types);
                let new_specialized_enum_reprs =
                    std::mem::take(&mut remap.new_specialized_enum_reprs);
                let new_export_schemas = std::mem::take(&mut remap.new_export_schemas);
                let verified_ids = std::mem::take(&mut remap.seen);
                Ok((
                    body,
                    origins,
                    new_types,
                    new_specialized_enum_reprs,
                    new_export_schemas,
                    verified_ids,
                ))
            })
        };
        match result {
            Ok((
                func,
                origins,
                new_types,
                new_specialized_enum_reprs,
                new_export_schemas,
                verified_ids,
            )) => {
                commit_pool_remap_outputs(
                    &mut target,
                    source_sentinel.as_deref(),
                    new_types,
                    new_specialized_enum_reprs,
                    new_export_schemas,
                );
                self.universes.insert(caller_uk, target);
                self.cross_univ_verified
                    .entry(cross_key)
                    .or_default()
                    .extend(verified_ids);
                Ok(Some(PreImportedCallee { func, origins }))
            }
            Err(err) => {
                target.rollback(mark);
                self.universes.insert(caller_uk, target);
                Err(err)
            }
        }
    }

    /// Imports `body` (and `provider.origins`) from `provider` into `caller`'s universe,
    /// appending live callee origins in place on `caller.origins` and rolling back atomically on
    /// error.
    pub(super) fn import_into_in_place(
        &mut self,
        caller: &mut WorkMeta<'_>,
        provider: MetaRef<'_>,
        body: &Func,
        call: OriginId,
    ) -> Res<(Func, bool)> {
        let _scope = crate::profile::scope("inline.import");
        if !caller.compatible(provider) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let caller_uk = caller.universe_key();
        let caller_is_borrowed = matches!(caller.interns, Cow::Borrowed(_));
        let caller_interns = Self::interns_from_ref(&self.universes, caller.as_ref());
        let provider_interns = Self::interns_from_ref(&self.universes, provider);
        if std::ptr::eq(caller_interns, provider_interns) {
            let key = caller_is_borrowed.then_some(caller_uk);
            let graph =
                Self::get_or_build_same_univ_graph(&mut self.same_univ_cache, key, caller_interns);
            graph.validate(caller_interns, body, &mut self.dense_scratch)?;
            let mut body = body.clone();
            append_origins_same_universe(&mut caller.origins, provider.origins, &mut body, call)?;
            return Ok((body, false));
        }

        // Cross-universe import: ensure caller universe has one indexed copy in the pool.
        let mut target = if let Some(existing) = self.universes.remove(&caller_uk) {
            existing
        } else {
            caller.interns.as_ref().clone()
        };
        let mark = target.checkpoint();
        let source_interns = Self::interns_from_ref(&self.universes, provider);
        let source_uk = if provider.interns_is_borrowed {
            provider.universe_key()
        } else {
            UniverseKey::of_interns(source_interns)
        };
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = (caller_uk, source_uk, source_len);
        let skip_verified = source_len.is_under_budget();
        let source_sentinel = source_interns.types.sentinel_none().map(str::to_owned);
        let result = {
            let source = InternsView::Full(Self::interns_from_ref(&self.universes, provider));
            let already_verified = self.cross_univ_verified.get(&cross_key);
            run_remap_import_in_place(
                source,
                &mut target,
                &mut caller.origins,
                provider.origins,
                body,
                call,
                RemapOptions {
                    already_verified,
                    skip_verified,
                    same_base_delta: None,
                    same_base_types: None,
                },
            )
        };
        match result {
            Ok(out) => {
                commit_pool_remap_outputs(
                    &mut target,
                    source_sentinel.as_deref(),
                    out.new_types,
                    out.new_specialized_enum_reprs,
                    out.new_export_schemas,
                );
                self.universes.insert(caller_uk, target);
                self.cross_univ_verified
                    .entry(cross_key)
                    .or_default()
                    .extend(out.verified_ids);
                caller.interns = Cow::Borrowed(caller.universe);
                Ok((out.body, true))
            }
            Err(err) => {
                target.rollback(mark);
                self.universes.insert(caller_uk, target);
                Err(err)
            }
        }
    }
}

fn commit_pool_remap_outputs(
    target: &mut Interns,
    source_sentinel: Option<&str>,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
) {
    for ty in new_types {
        target.intern_type(ty);
    }
    for (id, spec) in new_specialized_enum_reprs {
        if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
            if let Some(sentinel) = source_sentinel {
                if target.types.sentinel_none().is_none() {
                    target.types.set_sentinel_none(Some(sentinel.to_owned()));
                }
            }
        }
        target.types.set_specialized_enum_repr(id, spec);
    }
    for (id, schema) in new_export_schemas {
        target.intern_export_schema(id, schema);
    }
}

fn apply_delta_to_target(
    target: &mut Interns,
    delta: &InternsDelta,
    func: &mut VerifiedFunc<PreAbi>,
    origins: &mut Option<OriginRef<'_>>,
    added_export_schemas: &mut Vec<TypeId>,
) -> Res<()> {
    let mut str_map = Vec::with_capacity(delta.extra_strings.len());
    let mut str_identity = true;
    for (i, s) in delta.extra_strings.iter().enumerate() {
        let mapped = target.intern_str(s);
        if mapped.index() != delta.base_strings + i {
            str_identity = false;
        }
        str_map.push(mapped);
    }

    let mut bytes_map = Vec::with_capacity(delta.extra_bytes.len());
    let mut bytes_identity = true;
    for (i, b) in delta.extra_bytes.iter().enumerate() {
        let mapped = target.intern_bytes(b);
        if mapped.index() != delta.base_bytes + i {
            bytes_identity = false;
        }
        bytes_map.push(mapped);
    }

    let mut fact_map = Vec::with_capacity(delta.extra_source_facts.len());
    let mut fact_identity = true;
    for (i, fact) in delta.extra_source_facts.iter().enumerate() {
        let mut remapped = fact.clone();
        remapped.file = map_delta_str(remapped.file, delta.base_strings, &str_map)?;
        let mapped = target.intern_source_fact(remapped);
        if mapped.index() != delta.base_source_facts + i {
            fact_identity = false;
        }
        fact_map.push(mapped);
    }

    let mut sig_map = Vec::with_capacity(delta.extra_sigs.len());
    for sig in &delta.extra_sigs {
        let mut remapped = sig.clone();
        if let SigAbi::Other(name) = &mut remapped.abi {
            *name = map_delta_str(*name, delta.base_strings, &str_map)?;
        }
        sig_map.push(target.intern_sig(remapped));
    }

    let mut mapper = DeltaIdMapper {
        base_strings: delta.base_strings,
        str_map: &str_map,
        base_bytes: delta.base_bytes,
        bytes_map: &bytes_map,
        base_facts: delta.base_source_facts,
        fact_map: &fact_map,
        base_sigs: delta.base_sigs,
        sig_map: &sig_map,
    };

    let mut new_types = Vec::new();
    let mut new_specs = Vec::new();
    for desc in &delta.extra_types {
        let mut ty = desc.clone();
        remap_type_descriptor(&mut mapper, &mut ty)?;
        let source_spec = delta.specialized_enum_repr(ty.id);
        if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
            match (
                delta.extra_sentinel_none.as_deref(),
                target.types.sentinel_none(),
            ) {
                (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                _ => {}
            }
        }
        if let Some(existing) = target.ty(ty.id) {
            ty.name = existing.name;
            if &ty != existing || source_spec != target.types.specialized_enum_repr(ty.id) {
                return Err(InlineDecline::TypeConflict);
            }
        } else {
            new_types.push(ty);
            if let Some(spec) = source_spec {
                new_specs.push((desc.id, spec));
            }
        }
    }

    let mut new_schemas = Vec::new();
    for (id, schema) in &delta.extra_export_schemas {
        if !schema.is_empty() && target.export_schema(*id).is_none() {
            let remapped = remap_export_schema(&mut mapper, schema)?;
            new_schemas.push((*id, remapped));
        }
    }

    for ty in new_types {
        target.intern_type(ty);
    }
    for (id, spec) in new_specs {
        if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
            if let Some(sentinel) = delta.extra_sentinel_none.as_deref() {
                if target.types.sentinel_none().is_none() {
                    target.types.set_sentinel_none(Some(sentinel.to_owned()));
                }
            }
        }
        target.types.set_specialized_enum_repr(id, spec);
    }
    for (id, schema) in new_schemas {
        target.intern_export_schema(id, schema);
        added_export_schemas.push(id);
    }

    if !(str_identity && bytes_identity && fact_identity) {
        let mut body = func.as_func().clone();
        remap_func(&mut mapper, &mut body)?;
        let carriers = observed_carriers(&body);
        let verified = body
            .into_verified_carriers::<PreAbi>(&target.types, carriers)
            .map_err(|_| InlineDecline::SpliceInvalid)?;
        if !(str_identity && fact_identity) {
            if let Some(orig_ref) = origins.as_mut() {
                let next = orig_ref.make_mut();
                for origin in &mut next.origins {
                    remap_origin_fields(&mut mapper, origin)?;
                }
            }
        }
        *func = verified;
    }

    Ok(())
}

fn map_delta_str(id: StrId, base: usize, map: &[StrId]) -> Res<StrId> {
    let idx = id.index();
    if idx < base {
        Ok(id)
    } else {
        map.get(idx - base)
            .copied()
            .ok_or(InlineDecline::StringInvalid)
    }
}

/// Scans `body` for disallowed ops (`Zombie`, `SpillRead`/`SpillWrite`) and emits every
/// direct [`TypeId`] referenced by `body`.
fn visit_body_types(body: &Func, mut push: impl FnMut(TypeId)) -> Res<()> {
    for &ty in &body.sig.arguments {
        push(ty);
    }
    push(body.sig.result);
    for value in &body.values {
        push(value.ty);
    }
    for cell in &body.cells {
        push(cell.ty);
    }
    for block in &body.blocks {
        if let RTerm::Switch { scrut_ty, .. } = block.term {
            push(scrut_ty);
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(value) => {
                    collect_const_types(value, &mut push);
                }
                OpKind::Aggregate { ty, .. }
                | OpKind::Binary { ty, .. }
                | OpKind::Unary { ty, .. } => push(*ty),
                OpKind::Cast { from, to, .. } => {
                    push(*from);
                    push(*to);
                }
                OpKind::BorrowView { path, .. }
                | OpKind::RawView { path, .. }
                | OpKind::Drop { path, .. } => {
                    for step in path {
                        if let Proj::Field { ty, .. } = step {
                            push(*ty);
                        }
                    }
                }
                OpKind::Call { callee, .. } => match callee {
                    RCallee::Indirect { signature, .. } => push(*signature),
                    RCallee::Virtual { receiver, .. } => push(*receiver),
                    _ => {}
                },
                OpKind::Intrinsic { types, .. } => {
                    for &ty in types {
                        push(ty);
                    }
                }
                OpKind::Zombie(_) => return Err(InlineDecline::Zombie),
                OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                    return Err(InlineDecline::CarrierBoundary);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Emits every direct child [`TypeId`] referenced by `ty`, checking for `TypeKind::Opaque` and
/// invalid `SigId` references.
fn for_each_type_child(
    interns: InternsView<'_>,
    ty: &TypeDescriptor,
    mut push: impl FnMut(TypeId),
) -> Res<()> {
    match &ty.kind {
        TypeKind::Tuple(fields) | TypeKind::CoroutineClosure { upvars: fields, .. } => {
            for &f in fields {
                push(f);
            }
        }
        TypeKind::Array { element, .. }
        | TypeKind::Slice(element)
        | TypeKind::Pattern(element)
        | TypeKind::Reference {
            pointee: element, ..
        }
        | TypeKind::RawPointer {
            pointee: element, ..
        } => push(*element),
        TypeKind::Adt { args, kind, .. } => {
            for &a in args {
                push(a);
            }
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            }
        }
        TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig } => {
            let s = interns.sig(*sig).ok_or(InlineDecline::SignatureInvalid)?;
            for &input in &s.inputs {
                push(input);
            }
            push(s.output);
        }
        TypeKind::Closure { upvars, .. } => {
            for &u in upvars {
                push(u);
            }
        }
        TypeKind::Coroutine(coro) => {
            for &u in &coro.upvars {
                push(u);
            }
            for saved in &coro.saved_locals {
                push(saved.ty);
            }
        }
        TypeKind::Opaque => return Err(InlineDecline::TypeOpaque),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
    push(ty.js.peeled);
    for field in [ty.js.transparent, ty.js.unsized_tail]
        .into_iter()
        .flatten()
    {
        push(field.ty);
    }
    for field in &ty.js.fields {
        push(field.ty);
    }
    Ok(())
}

/// Validates a same-universe callee body without cloning or re-interning any table entry.
fn validate_same_universe(interns: &Interns, body: &Func) -> Res<()> {
    let view = InternsView::Full(interns);
    let mut pending: Vec<TypeId> = Vec::new();
    let mut seen: HashSet<TypeId> = HashSet::new();
    visit_body_types(body, |id| {
        if seen.insert(id) {
            pending.push(id);
        }
    })?;
    while let Some(id) = pending.pop() {
        if seen.len() > 4096 {
            return Err(InlineDecline::TypeBudget);
        }
        let ty = interns.ty(id).ok_or(InlineDecline::TypeUnavailable)?;
        for_each_type_child(view, ty, |child| {
            if seen.insert(child) {
                pending.push(child);
            }
        })?;
    }
    Ok(())
}

fn collect_const_types(value: &ConstTree, need: &mut impl FnMut(TypeId)) {
    match value {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields) => {
            for field in fields {
                collect_const_types(field, need);
            }
        }
        ConstTree::Reference(inner) => collect_const_types(inner, need),
        ConstTree::Dyn { data, concrete, .. } => {
            collect_const_types(data, need);
            need(*concrete);
        }
        ConstTree::Global {
            target: GlobalReference::Type(ty),
            ..
        } => need(*ty),
        _ => {}
    }
}

/// Collects the exact set of callee [`OriginId`]s referenced by `body` (values, cells, and all
/// plain/invoke ops) plus their transitive `inline_stack` parents in `callee.origins`.
fn collect_live_callee_origins(callee: &OriginTable, body: &Func) -> (Vec<bool>, usize) {
    let callee_len = callee.origins.len();
    let mut live = vec![false; callee_len];
    if callee_len == 0 {
        return (live, 0);
    }
    let mut worklist: Vec<u32> = Vec::new();
    let mut live_count = 0usize;
    let mark =
        |id: OriginId, live: &mut [bool], live_count: &mut usize, worklist: &mut Vec<u32>| {
            let idx = id.0 as usize;
            if idx < callee_len && !live[idx] {
                live[idx] = true;
                *live_count += 1;
                worklist.push(id.0);
            }
        };
    for def in &body.values {
        mark(def.origin, &mut live, &mut live_count, &mut worklist);
    }
    for cell in &body.cells {
        mark(cell.origin, &mut live, &mut live_count, &mut worklist);
    }
    for op in body.blocks.iter().flat_map(|block| block.all_ops()) {
        mark(op.origin, &mut live, &mut live_count, &mut worklist);
    }
    while let Some(idx) = worklist.pop() {
        for &parent in &callee.origins[OriginId(idx)].inline_stack {
            mark(parent, &mut live, &mut live_count, &mut worklist);
        }
    }
    (live, live_count)
}

#[inline]
fn map_compacted_origin(
    id: OriginId,
    id_map: &[Option<OriginId>],
    caller_orig_len: usize,
    call: OriginId,
) -> Res<OriginId> {
    if let Some(Some(mapped)) = id_map.get(id.0 as usize) {
        Ok(*mapped)
    } else if (call.0 as usize) < caller_orig_len {
        Ok(call)
    } else if caller_orig_len > 0 {
        Ok(OriginId(0))
    } else if id.0 == u32::MAX {
        Ok(id)
    } else {
        Err(InlineDecline::OriginInvalid)
    }
}

fn remap_body_origin_ids(
    body: &mut Func,
    id_map: &[Option<OriginId>],
    caller_orig_len: usize,
    call: OriginId,
) -> Res<()> {
    for def in &mut body.values {
        def.origin = map_compacted_origin(def.origin, id_map, caller_orig_len, call)?;
    }
    for cell in &mut body.cells {
        cell.origin = map_compacted_origin(cell.origin, id_map, caller_orig_len, call)?;
    }
    for mut op in body.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        *op.origin_mut() = map_compacted_origin(op.origin(), id_map, caller_orig_len, call)?;
    }
    Ok(())
}

fn set_body_origin_id(body: &mut Func, call: OriginId) {
    for def in &mut body.values {
        def.origin = call;
    }
    for cell in &mut body.cells {
        cell.origin = call;
    }
    for mut op in body.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        *op.origin_mut() = call;
    }
}

/// Appends only the live callee [`Origin`]s referenced by `body` (and their transitive
/// `inline_stack` parents) onto `caller` in deterministic ascending `OriginId` order, mutating
/// `caller` in place once uniquely owned and truncating back atomically on error.
fn append_origins_with(
    caller: &mut Option<OriginRef<'_>>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    call: OriginId,
    mut remap_fields: impl FnMut(&mut Origin) -> Res<()>,
) -> Res<()> {
    match (caller.as_mut(), callee) {
        (Some(caller_ref), Some(callee)) => {
            let caller_orig_len = caller_ref.origins.len();
            let (live, live_count) = collect_live_callee_origins(callee, body);
            if caller_orig_len.saturating_add(live_count) > 65536 {
                return Err(InlineDecline::OriginBudget);
            }
            if live_count == 0 {
                return remap_body_origin_ids(body, &[], caller_orig_len, call);
            }
            let mut id_map: Vec<Option<OriginId>> = vec![None; callee.origins.len()];
            let mut next_id = caller_orig_len as u32;
            for (idx, &is_live) in live.iter().enumerate() {
                if is_live {
                    id_map[idx] = Some(OriginId(next_id));
                    next_id += 1;
                }
            }
            let merged = caller_ref.make_mut();
            merged.origins.reserve(live_count);
            let res: Res<()> = (|| {
                for (idx, &is_live) in live.iter().enumerate() {
                    if !is_live {
                        continue;
                    }
                    let mut origin: Origin = callee.origins[OriginId(idx as u32)].clone();
                    remap_fields(&mut origin)?;
                    origin.inline_stack = origin
                        .inline_stack
                        .into_iter()
                        .map(|id| map_compacted_origin(id, &id_map, caller_orig_len, call))
                        .collect::<Res<_>>()?;
                    if (call.0 as usize) < caller_orig_len {
                        origin.inline_stack.push(call);
                    }
                    merged.origins.push(origin);
                }
                remap_body_origin_ids(body, &id_map, caller_orig_len, call)
            })();
            if res.is_err() {
                merged.origins.truncate(caller_orig_len);
            }
            res
        }
        (None, None) => {
            set_body_origin_id(body, call);
            Ok(())
        }
        _ => Err(InlineDecline::OriginUnavailable),
    }
}

fn append_origins_same_universe(
    caller: &mut Option<OriginRef<'_>>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    call: OriginId,
) -> Res<()> {
    append_origins_with(caller, callee, body, call, |_| Ok(()))
}

#[cfg(test)]
fn pre_remap_origins(
    callee: Option<&OriginTable>,
    remap: &mut Remap<'_>,
) -> Res<Option<OriginTable>> {
    let Some(callee) = callee else {
        return Ok(None);
    };
    let mut origins = rcgjs_object::index_vec::IndexVec::with_capacity(callee.origins.len());
    for origin in &callee.origins {
        let mut origin: Origin = origin.clone();
        remap_origin_fields(remap, &mut origin)?;
        origins.push(origin);
    }
    Ok(Some(OriginTable {
        origins,
        statements: Vec::new(),
        terminators: rcgjs_object::index_vec::IndexVec::new(),
        locals: rcgjs_object::index_vec::IndexVec::new(),
        item_path: callee.item_path,
        root: callee.root,
    }))
}

fn append_origins_cross_universe(
    caller: &mut Option<OriginRef<'_>>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    call: OriginId,
    remap: &mut Remap<'_>,
) -> Res<()> {
    append_origins_with(caller, callee, body, call, |origin| {
        remap_origin_fields(remap, origin)
    })
}

/// Shared ID-remapping interface implemented by both full cross-universe [`Remap`] and O(delta)
/// `dag_commit` [`DeltaIdMapper`] so IR/type/schema/origin walkers have one single source of truth.
trait IdRemapper {
    const REJECT_DISALLOWED_OPS: bool;

    fn map_str(&mut self, id: StrId) -> Res<StrId>;
    fn map_bytes(&mut self, id: BytesId) -> Res<BytesId>;
    fn map_fact(&mut self, id: SourceFactId) -> Res<SourceFactId>;
    fn map_sig(&mut self, id: SigId) -> Res<SigId>;
    fn need_type(&mut self, id: TypeId);
    fn need_location_type(&mut self) {}
    fn need_location_if_caller_location_intrinsic(&mut self, _orig_name: StrId) {}
}

struct DeltaIdMapper<'a> {
    base_strings: usize,
    str_map: &'a [StrId],
    base_bytes: usize,
    bytes_map: &'a [BytesId],
    base_facts: usize,
    fact_map: &'a [SourceFactId],
    base_sigs: usize,
    sig_map: &'a [SigId],
}

impl IdRemapper for DeltaIdMapper<'_> {
    const REJECT_DISALLOWED_OPS: bool = false;

    fn map_str(&mut self, id: StrId) -> Res<StrId> {
        map_delta_str(id, self.base_strings, self.str_map)
    }

    fn map_bytes(&mut self, id: BytesId) -> Res<BytesId> {
        let idx = id.index();
        if idx < self.base_bytes {
            Ok(id)
        } else {
            self.bytes_map
                .get(idx - self.base_bytes)
                .copied()
                .ok_or(InlineDecline::HostBoundary)
        }
    }

    fn map_fact(&mut self, id: SourceFactId) -> Res<SourceFactId> {
        let idx = id.index();
        if idx < self.base_facts {
            Ok(id)
        } else {
            self.fact_map
                .get(idx - self.base_facts)
                .copied()
                .ok_or(InlineDecline::SourceInvalid)
        }
    }

    fn map_sig(&mut self, id: SigId) -> Res<SigId> {
        let idx = id.index();
        if idx < self.base_sigs {
            Ok(id)
        } else {
            self.sig_map
                .get(idx - self.base_sigs)
                .copied()
                .ok_or(InlineDecline::SignatureInvalid)
        }
    }

    fn need_type(&mut self, _id: TypeId) {}
}

struct SameBaseTypeSkip<'a> {
    delta: &'a InternsDelta,
    base_graph: &'a SameUnivGraph,
    dense_scratch: &'a mut DenseScratch,
    base_cur_stamp: u32,
    base_visited: usize,
    under_budget: bool,
}

struct RemapOptions<'a> {
    already_verified: Option<&'a HashSet<TypeId>>,
    skip_verified: bool,
    same_base_delta: Option<&'a InternsDelta>,
    same_base_types: Option<SameBaseTypeSkip<'a>>,
}

struct RemapImportOutput {
    body: Func,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
    verified_ids: HashSet<TypeId>,
}

fn run_remap_import_in_place<'a>(
    source: InternsView<'a>,
    target: &'a mut Interns,
    caller_origins: &mut Option<OriginRef<'_>>,
    provider_origins: Option<&OriginTable>,
    body: &Func,
    call: OriginId,
    opts: RemapOptions<'a>,
) -> Res<RemapImportOutput> {
    let mut remap = Remap::new(source, target, opts);
    let mut body = body.clone();
    remap_func(&mut remap, &mut body)?;
    remap.types()?;
    append_origins_cross_universe(
        caller_origins,
        provider_origins,
        &mut body,
        call,
        &mut remap,
    )?;
    Ok(RemapImportOutput {
        body,
        new_types: std::mem::take(&mut remap.new_types),
        new_specialized_enum_reprs: std::mem::take(&mut remap.new_specialized_enum_reprs),
        new_export_schemas: std::mem::take(&mut remap.new_export_schemas),
        verified_ids: std::mem::take(&mut remap.seen),
    })
}

struct Remap<'a> {
    source: InternsView<'a>,
    target: &'a mut Interns,
    pending: Vec<TypeId>,
    seen: HashSet<TypeId>,
    already_verified: Option<&'a HashSet<TypeId>>,
    skip_verified: bool,
    same_base_delta: Option<&'a InternsDelta>,
    same_base_types: Option<SameBaseTypeSkip<'a>>,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
    copied_location: bool,
}

impl<'a> Remap<'a> {
    fn new(source: InternsView<'a>, target: &'a mut Interns, opts: RemapOptions<'a>) -> Self {
        Self {
            source,
            target,
            pending: Vec::new(),
            seen: HashSet::new(),
            already_verified: opts.already_verified,
            skip_verified: opts.skip_verified,
            same_base_delta: opts.same_base_delta,
            same_base_types: opts.same_base_types,
            new_types: Vec::new(),
            new_specialized_enum_reprs: Vec::new(),
            new_export_schemas: Vec::new(),
            copied_location: false,
        }
    }

    fn types(&mut self) -> Res<()> {
        while let Some(id) = self.pending.pop() {
            let total_seen = self.seen.len()
                + self
                    .same_base_types
                    .as_ref()
                    .map_or(0, |fast| fast.base_visited);
            if total_seen > 4096 {
                return Err(InlineDecline::TypeBudget);
            }
            if !self.skip_verified && self.already_verified.is_some_and(|set| set.contains(&id)) {
                if let Some(ty) = self.source.ty(id) {
                    let pending = &mut self.pending;
                    let seen = &mut self.seen;
                    for_each_type_child(self.source, ty, |child| {
                        if seen.insert(child) {
                            pending.push(child);
                        }
                    })?;
                    continue;
                }
            }
            let mut ty = self
                .source
                .ty(id)
                .ok_or(InlineDecline::TypeUnavailable)?
                .clone();
            remap_type_descriptor(self, &mut ty)?;
            let source_spec = self.source.specialized_enum_repr(id);
            if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
                match (
                    self.source.sentinel_none(),
                    self.target.types.sentinel_none(),
                ) {
                    (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                    _ => {}
                }
            }
            if let Some(existing) = self.target.ty(id) {
                // Diagnostic type names may be absent in one producer. Every semantic and
                // representation field must agree under the same stable TypeId.
                ty.name = existing.name;
                if &ty != existing || source_spec != self.target.types.specialized_enum_repr(id) {
                    return Err(InlineDecline::TypeConflict);
                }
            } else {
                self.new_types.push(ty);
                if let Some(spec) = source_spec {
                    self.new_specialized_enum_reprs.push((id, spec));
                }
            }
            if let Some(schema) = self.source.export_schema(id) {
                let remapped = remap_export_schema(self, schema)?;
                if self.target.export_schema(id).is_none() {
                    self.new_export_schemas.push((id, remapped));
                }
            }
        }
        if let Some(fast) = self.same_base_types.as_mut() {
            if let SameUnivGraph::Dense { adj, is_bad, .. } = fast.base_graph {
                let cur = fast.base_cur_stamp;
                while let Some(u) = fast.dense_scratch.pending.pop() {
                    if self.seen.len() + fast.base_visited > 4096 {
                        return Err(InlineDecline::TypeBudget);
                    }
                    if is_bad[u as usize] {
                        let base = self.source.base_interns();
                        let desc = base
                            .types
                            .get_at(u as usize)
                            .expect("invariant: Dense SameUnivGraph index within TypeTable");
                        for_each_type_child(InternsView::Full(base), desc, |_| {})?;
                        return Err(InlineDecline::TypeUnavailable);
                    }
                    for &v in &adj[u as usize] {
                        if fast.dense_scratch.seen_stamp[v as usize] != cur {
                            fast.dense_scratch.seen_stamp[v as usize] = cur;
                            fast.base_visited += 1;
                            fast.dense_scratch.pending.push(v);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl IdRemapper for Remap<'_> {
    const REJECT_DISALLOWED_OPS: bool = true;

    fn map_str(&mut self, id: StrId) -> Res<StrId> {
        if let Some(delta) = self.same_base_delta {
            if id.index() < delta.base_strings {
                return Ok(id);
            }
        }
        let value = self.source.str(id).ok_or(InlineDecline::StringInvalid)?;
        Ok(self.target.intern_str(value))
    }

    fn map_bytes(&mut self, id: BytesId) -> Res<BytesId> {
        if let Some(delta) = self.same_base_delta {
            if id.index() < delta.base_bytes {
                return Ok(id);
            }
        }
        let value = self.source.bytes(id).ok_or(InlineDecline::HostBoundary)?;
        Ok(self.target.intern_bytes(value))
    }

    fn map_fact(&mut self, id: SourceFactId) -> Res<SourceFactId> {
        if let Some(delta) = self.same_base_delta {
            if id.index() < delta.base_source_facts {
                return Ok(id);
            }
        }
        let mut fact = self
            .source
            .source_fact(id)
            .ok_or(InlineDecline::SourceInvalid)?
            .clone();
        fact.file = self.map_str(fact.file)?;
        Ok(self.target.intern_source_fact(fact))
    }

    fn need_location_type(&mut self) {
        if self.copied_location {
            return;
        }
        self.copied_location = true;
        for id in self.source.location_type_ids() {
            if self.target.ty(id).is_none() {
                self.need_type(id);
            }
        }
    }

    fn need_location_if_caller_location_intrinsic(&mut self, orig_name: StrId) {
        if self.source.str(orig_name) == Some("caller_location") {
            self.need_location_type();
        }
    }

    fn map_sig(&mut self, id: SigId) -> Res<SigId> {
        if let Some(delta) = self.same_base_delta {
            if id.index() < delta.base_sigs {
                let sig = self.source.sig(id).ok_or(InlineDecline::SignatureInvalid)?;
                for &ty in &sig.inputs {
                    self.need_type(ty);
                }
                self.need_type(sig.output);
                return Ok(id);
            }
        }
        let mut sig = self
            .source
            .sig(id)
            .ok_or(InlineDecline::SignatureInvalid)?
            .clone();
        for ty in &sig.inputs {
            self.need_type(*ty);
        }
        self.need_type(sig.output);
        if let SigAbi::Other(name) = &mut sig.abi {
            *name = self.map_str(*name)?;
        }
        Ok(self.target.intern_sig(sig))
    }

    fn need_type(&mut self, id: TypeId) {
        if let Some(fast) = self.same_base_types.as_mut() {
            if fast.delta.ty(id).is_none() {
                match fast.base_graph {
                    SameUnivGraph::UnderBudget { present, bad } if fast.under_budget => {
                        if present.contains(&id) && !bad.contains(&id) {
                            return;
                        }
                    }
                    SameUnivGraph::Dense { id_to_idx, .. } => {
                        if let Some(&idx) = id_to_idx.get(&id) {
                            if fast.dense_scratch.seen_stamp[idx as usize] != fast.base_cur_stamp {
                                fast.dense_scratch.seen_stamp[idx as usize] = fast.base_cur_stamp;
                                fast.base_visited += 1;
                                fast.dense_scratch.pending.push(idx);
                            }
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        if self.skip_verified && self.already_verified.is_some_and(|set| set.contains(&id)) {
            return;
        }
        if self.seen.insert(id) {
            self.pending.push(id);
        }
    }
}

fn remap_origin_fields<M: IdRemapper>(m: &mut M, origin: &mut Origin) -> Res<()> {
    origin.source = origin.source.map(|id| m.map_fact(id)).transpose()?;
    origin.local_name = origin.local_name.map(|id| m.map_str(id)).transpose()?;
    if let OriginKind::Generated(name) = &mut origin.kind {
        *name = m.map_str(*name)?;
    }
    Ok(())
}

fn remap_direct<M: IdRemapper>(m: &mut M, item: &mut DirectItemRef) -> Res<()> {
    item.link_name = m.map_str(item.link_name)?;
    Ok(())
}

fn remap_global<M: IdRemapper>(m: &mut M, value: &mut GlobalReference) -> Res<()> {
    match value {
        GlobalReference::Function(item) => item.link_name = m.map_str(item.link_name)?,
        GlobalReference::Static(target) => target.link_name = m.map_str(target.link_name)?,
        GlobalReference::Type(ty) => m.need_type(*ty),
    }
    Ok(())
}

fn remap_constant<M: IdRemapper>(m: &mut M, value: &mut ConstTree) -> Res<()> {
    match value {
        ConstTree::Str(id) => *id = m.map_str(*id)?,
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for field in fields {
                remap_constant(m, field)?;
            }
        }
        ConstTree::Reference(inner) => remap_constant(m, inner)?,
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            remap_constant(m, data)?;
            m.need_type(*concrete);
            *vtable = m.map_str(*vtable)?;
        }
        ConstTree::Global { target, .. } => remap_global(m, target)?,
        ConstTree::StaticField { target, path } => {
            target.link_name = m.map_str(target.link_name)?;
            for step in path {
                if let StaticStep::Field(name) = step {
                    *name = m.map_str(*name)?;
                }
            }
        }
        ConstTree::StaticSlice { target, path, .. } => {
            target.link_name = m.map_str(target.link_name)?;
            for step in path {
                if let StaticStep::Field(name) = step {
                    *name = m.map_str(*name)?;
                }
            }
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
    }
    Ok(())
}

fn remap_callee<M: IdRemapper>(m: &mut M, callee: &mut RCallee) -> Res<()> {
    match callee {
        RCallee::Direct { link_name, .. } => *link_name = m.map_str(*link_name)?,
        RCallee::Foreign { symbol, .. } => *symbol = m.map_str(*symbol)?,
        RCallee::Indirect { signature, .. } => m.need_type(*signature),
        RCallee::Virtual { receiver, .. } => m.need_type(*receiver),
        RCallee::Runtime { member, .. } => *member = m.map_str(*member)?,
        RCallee::Nop => {}
    }
    Ok(())
}

fn remap_path<M: IdRemapper>(m: &mut M, path: &[Proj]) {
    for step in path {
        if let Proj::Field { ty, .. } = step {
            m.need_type(*ty);
        }
    }
}

fn remap_host<M: IdRemapper>(m: &mut M, payload: &mut HostPayload) -> Res<()> {
    match payload {
        HostPayload::Extern(id) | HostPayload::Block(id) => {
            *id = m.map_bytes(*id)?;
        }
        HostPayload::Marker {
            section, helpers, ..
        } => {
            *section = m.map_str(*section)?;
            for (name, direct) in helpers {
                *name = m.map_str(*name)?;
                remap_direct(m, direct)?;
            }
        }
        HostPayload::Map { marker } => {
            *marker = m.map_str(*marker)?;
        }
    }
    Ok(())
}

fn remap_throwing<M: IdRemapper>(m: &mut M, throwing: ThrowingOpMut<'_>) -> Res<()> {
    match throwing {
        ThrowingOpMut::Drop { path, glue, .. } => {
            remap_path(m, path);
            if let DropGlue::Direct(target) = glue {
                target.link_name = m.map_str(target.link_name)?;
            }
        }
        ThrowingOpMut::Call {
            callee,
            track_caller,
            semantic,
            ..
        } => {
            if let Some(payload) = semantic.host_payload_mut() {
                remap_host(m, payload)?;
            }
            remap_callee(m, callee)?;
            if matches!(
                track_caller,
                crate::jir::origin::CallerLocation::Site(_)
                    | crate::jir::origin::CallerLocation::Forward
            ) {
                m.need_location_type();
            }
            *track_caller = track_caller.try_map_site(|id| m.map_fact(id))?;
        }
        ThrowingOpMut::Intrinsic {
            name,
            types,
            fallback,
            track_caller,
            ..
        } => {
            m.need_location_if_caller_location_intrinsic(*name);
            *name = m.map_str(*name)?;
            for ty in types {
                m.need_type(*ty);
            }
            if let Some(item) = fallback {
                remap_direct(m, item)?;
            }
            if matches!(
                track_caller,
                crate::jir::origin::CallerLocation::Site(_)
                    | crate::jir::origin::CallerLocation::Forward
            ) {
                m.need_location_type();
            }
            *track_caller = track_caller.try_map_site(|id| m.map_fact(id))?;
        }
        ThrowingOpMut::Assert { track_caller, .. } => {
            m.need_location_type();
            *track_caller = track_caller.try_map_site(|id| m.map_fact(id))?;
        }
        ThrowingOpMut::Host { payload, .. } => remap_host(m, payload)?,
    }
    Ok(())
}

fn remap_func<M: IdRemapper>(m: &mut M, body: &mut Func) -> Res<()> {
    for ty in &body.sig.arguments {
        m.need_type(*ty);
    }
    m.need_type(body.sig.result);
    for value in &body.values {
        m.need_type(value.ty);
    }
    for cell in &body.cells {
        m.need_type(cell.ty);
    }
    for block in &mut body.blocks {
        if let RTerm::Switch { scrut_ty, .. } = block.term {
            m.need_type(scrut_ty);
        }
        for op in block.all_ops_mut() {
            match op {
                OpMut::Invoke(invoke) => remap_throwing(m, invoke.as_throwing_mut())?,
                OpMut::Plain(op) => {
                    if let Some(throwing) = op.kind.as_throwing_mut() {
                        remap_throwing(m, throwing)?;
                    } else {
                        match &mut op.kind {
                            OpKind::Const(value) => remap_constant(m, value)?,
                            OpKind::Aggregate { ty, .. }
                            | OpKind::Binary { ty, .. }
                            | OpKind::Unary { ty, .. } => m.need_type(*ty),
                            OpKind::Cast { from, to, .. } => {
                                m.need_type(*from);
                                m.need_type(*to);
                            }
                            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                                remap_path(m, path)
                            }
                            OpKind::Zombie(_) if M::REJECT_DISALLOWED_OPS => {
                                return Err(InlineDecline::Zombie);
                            }
                            OpKind::SpillRead(_) | OpKind::SpillWrite { .. }
                                if M::REJECT_DISALLOWED_OPS =>
                            {
                                return Err(InlineDecline::CarrierBoundary);
                            }
                            OpKind::Zombie(_)
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Repeat { .. }
                            | OpKind::Field { .. }
                            | OpKind::SetField { .. }
                            | OpKind::Discriminant(_)
                            | OpKind::SetDiscriminant { .. }
                            | OpKind::CellAlloc(_)
                            | OpKind::CellLoad(_)
                            | OpKind::CellStore { .. }
                            | OpKind::SliceView { .. }
                            | OpKind::Deref(_)
                            | OpKind::StoreThrough { .. } => {}
                            OpKind::Call { .. }
                            | OpKind::Intrinsic { .. }
                            | OpKind::Host { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. } => {
                                unreachable!("handled via as_throwing_mut")
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn remap_fields<M: IdRemapper>(m: &mut M, fields: &mut [FieldDescriptor]) -> Res<()> {
    for field in fields {
        m.need_type(field.ty);
        if let FieldKey::Name(name) = &mut field.key {
            *name = m.map_str(*name)?;
        }
    }
    Ok(())
}

fn remap_variants<M: IdRemapper>(m: &mut M, variants: &mut [VariantDescriptor]) -> Res<()> {
    for variant in variants {
        variant.name = m.map_str(variant.name)?;
        remap_fields(m, &mut variant.fields)?;
    }
    Ok(())
}

fn remap_type_descriptor<M: IdRemapper>(m: &mut M, ty: &mut TypeDescriptor) -> Res<()> {
    ty.name = ty.name.map(|id| m.map_str(id)).transpose()?;
    match &mut ty.kind {
        TypeKind::Tuple(fields) | TypeKind::CoroutineClosure { upvars: fields, .. } => {
            for ty in fields {
                m.need_type(*ty);
            }
        }
        TypeKind::Array { element, .. }
        | TypeKind::Slice(element)
        | TypeKind::Pattern(element)
        | TypeKind::Reference {
            pointee: element, ..
        }
        | TypeKind::RawPointer {
            pointee: element, ..
        } => m.need_type(*element),
        TypeKind::Adt { args, kind, .. } => {
            for ty in args {
                m.need_type(*ty);
            }
            match kind {
                AdtKind::Struct { name, fields } | AdtKind::Union { name, fields } => {
                    *name = m.map_str(*name)?;
                    remap_fields(m, fields)?;
                }
                AdtKind::Enum {
                    variants, tag_key, ..
                } => {
                    remap_variants(m, variants)?;
                    *tag_key = tag_key.map(|id| m.map_str(id)).transpose()?;
                }
                AdtKind::Opaque => {}
            }
        }
        TypeKind::FnDef { sig, instance, .. } => {
            *sig = m.map_sig(*sig)?;
            if let Some(item) = instance {
                remap_direct(m, item)?;
            }
        }
        TypeKind::FnPtr { sig } => *sig = m.map_sig(*sig)?,
        TypeKind::Closure {
            upvars,
            fn_pointer_shim,
            ..
        } => {
            for ty in upvars {
                m.need_type(*ty);
            }
            if let Some(item) = fn_pointer_shim {
                remap_direct(m, item)?;
            }
        }
        TypeKind::Coroutine(coro) => {
            for ty in &coro.upvars {
                m.need_type(*ty);
            }
            for saved in &mut coro.saved_locals {
                saved.key = m.map_str(saved.key)?;
                m.need_type(saved.ty);
            }
        }
        TypeKind::Opaque => return Err(InlineDecline::TypeOpaque),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
    m.need_type(ty.js.peeled);
    for field in [ty.js.transparent, ty.js.unsized_tail]
        .into_iter()
        .flatten()
    {
        m.need_type(field.ty);
    }
    remap_fields(m, &mut ty.js.fields)?;
    Ok(())
}

fn remap_export_schema<M: IdRemapper>(m: &mut M, schema: &ExportSchema) -> Res<ExportSchema> {
    let variant_names = schema
        .variant_names
        .iter()
        .map(|&(v_idx, name)| Ok((v_idx, m.map_str(name)?)))
        .collect::<Res<Vec<_>>>()?;
    let fields = schema
        .fields
        .iter()
        .map(|&(v_idx, f_idx, policy)| {
            let remapped = match policy {
                ExportFieldPolicy::Omit { default_fn } => ExportFieldPolicy::Omit {
                    default_fn: default_fn
                        .map(|mut d| {
                            remap_direct(m, &mut d)?;
                            Ok(d)
                        })
                        .transpose()?,
                },
                ExportFieldPolicy::Wire {
                    rename,
                    default,
                    skip_if_none,
                } => ExportFieldPolicy::Wire {
                    rename: rename.map(|s| m.map_str(s)).transpose()?,
                    default: match default {
                        ExportFieldDefault::Required => ExportFieldDefault::Required,
                        ExportFieldDefault::Default(default_fn) => ExportFieldDefault::Default(
                            default_fn
                                .map(|mut d| {
                                    remap_direct(m, &mut d)?;
                                    Ok(d)
                                })
                                .transpose()?,
                        ),
                    },
                    skip_if_none,
                },
            };
            Ok((v_idx, f_idx, remapped))
        })
        .collect::<Res<Vec<_>>>()?;
    Ok(ExportSchema {
        variant_names,
        fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{AdtMeta, EnumTagLayout, IntWidth, JsFacts, LayoutFacts};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::object::Header;

    fn compatible_header() -> Header {
        Header {
            jir_schema: rcgjs_object::jir::JIR_SCHEMA,
            rustc_version_hash: 1,
            data_layout: String::new(),
            emit_args: String::new(),
            crate_name: "test".to_owned(),
            codec: crate::jir::codec::Codec::Deflate,
            hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
        }
    }

    fn mk_u32(interns: &mut Interns, id: u128) -> TypeId {
        let ty = TypeId(id);
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        ty
    }

    fn mk_enum_with_schema(
        interns: &mut Interns,
        id: u128,
        field_ty: TypeId,
    ) -> (TypeId, DirectItemRef) {
        let ty = TypeId(id);
        let v_name = interns.intern_str("ResizeView");
        let f_name = interns.intern_str("view_width");
        let js_v = interns.intern_str("resize-view");
        let js_f = interns.intern_str("viewWidth");
        let def_link = interns.intern_str("core__default__u32__default$h1234");
        let default_fn = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 42,
                },
                instantiation: 7,
            },
            link_name: def_link,
        };
        let fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_name),
            ty: field_ty,
            offset: 0,
        }];
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![VariantDescriptor {
                        name: v_name,
                        fields,
                        logical_discr: 0,
                    }],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_export_schema(
            ty,
            ExportSchema {
                variant_names: vec![(0, js_v)],
                fields: vec![(
                    0,
                    0,
                    ExportFieldPolicy::Wire {
                        rename: Some(js_f),
                        default: ExportFieldDefault::Default(Some(default_fn)),
                        skip_if_none: false,
                    },
                )],
            },
        );
        (ty, default_fn)
    }

    fn empty_body(arg_tys: Vec<TypeId>, result_ty: TypeId) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: arg_tys,
                result: result_ty,
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::new(),
        }
    }

    #[test]
    fn cross_universe_import_remaps_export_schemas_and_rolls_back_on_error() {
        let mut caller_interns = Interns::new();
        // Pre-seed caller strings so every remapped StrId gets a strictly different index.
        let _pad0 = caller_interns.intern_str("caller_pad_0");
        let _pad1 = caller_interns.intern_str("caller_pad_1");
        let _pad2 = caller_interns.intern_str("caller_pad_2");
        let _caller_u32 = mk_u32(&mut caller_interns, 1);

        let mut provider_interns = Interns::new();
        let prov_u32 = mk_u32(&mut provider_interns, 1);
        let (ev_ty, orig_default_fn) = mk_enum_with_schema(&mut provider_interns, 2, prov_u32);
        let opaque_ty = TypeId(3);
        provider_interns.intern_type(TypeDescriptor {
            id: opaque_ty,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: opaque_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let header = compatible_header();
        let caller_meta = Metadata {
            universe: &caller_interns,
            interns: Cow::Borrowed(&caller_interns),
            origins: None,
            header: Some(&header),
            summary: None,
        };
        let provider_meta = Metadata {
            universe: &provider_interns,
            interns: Cow::Borrowed(&provider_interns),
            origins: None,
            header: Some(&header),
            summary: None,
        };

        let mut pool = InternsPool::new();
        let caller_uk = InternsPool::universe_key(&caller_meta);

        // First attempt fails with TypeOpaque after remapping `ev_ty`: must roll back strings
        // AND leave `export_schemas` empty!
        let failing_body = empty_body(vec![ev_ty, opaque_ty], prov_u32);
        let mut caller_work = WorkMeta::from_metadata(&caller_meta);
        let err = pool
            .import_into_in_place(
                &mut caller_work,
                MetaRef::from_metadata(&provider_meta),
                &failing_body,
                OriginId(0),
            )
            .expect_err("opaque type must decline");
        assert_eq!(err, InlineDecline::TypeOpaque);
        {
            let active = pool.interns_of(&caller_meta);
            assert!(active.export_schema(ev_ty).is_none());
            assert_eq!(active.strings.len(), caller_interns.strings.len());
        }

        // Second attempt succeeds via `pre_import_callee` and commits the remapped schema.
        let ok_body = empty_body(vec![ev_ty], prov_u32);
        let pre = pool
            .pre_import_callee(&caller_meta, &provider_meta, &ok_body)
            .expect("valid body pre-imports")
            .expect("cross-universe returns PreImportedCallee");
        assert_eq!(pre.func.sig.arguments, vec![ev_ty]);
        assert!(pre.origins.is_none());

        let finalized = pool
            .finalize_universe(caller_uk)
            .expect("caller universe promoted");
        finalized
            .verify_export_schemas()
            .expect("remapped export_schemas verifies");
        let remapped = finalized
            .export_schema(ev_ty)
            .expect("ev_ty schema present after import");
        let v_id = remapped.variant_name(0).expect("variant 0 renamed");
        assert_eq!(finalized.str(v_id), Some("resize-view"));
        let field = remapped.field(0, 0).expect("field (0, 0) schema");
        assert_eq!(finalized.str(field.rename().unwrap()), Some("viewWidth"));
        assert!(field.is_default());
        assert!(!field.is_omit());
        assert!(!field.skip_if_none());
        let d = field.default_fn().expect("default_fn remapped");
        assert_eq!(d.item, orig_default_fn.item);
        assert_ne!(d.link_name, orig_default_fn.link_name);
        assert_eq!(
            finalized.str(d.link_name),
            Some("core__default__u32__default$h1234")
        );
    }

    #[test]
    fn interns_delta_view_and_apply_delta_handle_shifted_indices_and_same_base_fast_path() {
        let mut base = Interns::new();
        let base_s = base.intern_str("base_sym");
        let base_b = base.intern_bytes(b"base_blob");
        let base_u32 = mk_u32(&mut base, 1);
        let base_sig = base.intern_sig(SigDescriptor {
            inputs: vec![base_u32],
            output: base_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let base_fact = base.intern_source_fact(SourceFact {
            file: base_s,
            line: 1,
            col: 1,
        });

        let mut provider = Interns::new();
        let prov_u32 = mk_u32(&mut provider, 1);
        let (ev_ty, _) = mk_enum_with_schema(&mut provider, 2, prov_u32);
        let prov_intr = provider.intern_str("black_box");
        let prov_blob = provider.intern_bytes(b"host_bytes");
        provider.types.set_specialized_enum_repr(
            ev_ty,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 0,
                some_field: 0,
            },
        );
        provider.types.set_sentinel_none(Some("$sn".to_owned()));

        let header = compatible_header();
        let base_meta = Metadata {
            universe: &base,
            interns: Cow::Borrowed(&base),
            origins: None,
            header: Some(&header),
            summary: None,
        };
        let prov_meta = Metadata {
            universe: &provider,
            interns: Cow::Borrowed(&provider),
            origins: None,
            header: Some(&header),
            summary: None,
        };

        // Callee body in `provider` using `ev_ty`, `prov_intr`, and `prov_blob`.
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ev_ty],
                result: prov_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = fb.param(ev_ty, OriginId(0));
        let h = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Block(prov_blob),
                args: Vec::new(),
            },
            prov_u32,
            OriginId(0),
        );
        let out = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: prov_intr,
                types: vec![prov_u32],
                fallback: None,
                args: vec![h],
                track_caller: crate::jir::origin::CallerLocation::None,
            },
            prov_u32,
            OriginId(0),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let prov_body = fb.finish();

        // Worker 1 imports `prov_body` into `base` via `ScratchBackend`, extracting a compact delta.
        let scratch_pool = UniverseScratchPool::new(2);
        let graph_cache = SameUnivGraphCache::default();
        let empty_overrides = BTreeMap::new();
        let mut dense_scratch = DenseScratch::default();
        let mut checked_out = None;
        let mut cross_verified = BTreeMap::new();
        let (worker1_func, delta1) = {
            let mut backend = ScratchBackend {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratch: &mut dense_scratch,
                caller_base_key: Some(UniverseKey::of_interns(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&prov_meta),
                    None,
                    &prov_body,
                    OriginId(0),
                )
                .expect("cross-universe scratch import succeeds");
            assert!(cross);
            let co = backend.checked_out.as_ref().expect("checked out");
            let delta = co.extract_delta();
            assert!(!delta.is_empty());
            let verified = f
                .into_verified::<PreAbi>(&co.interns().types)
                .expect("worker1 func verifies");
            (verified, delta)
        };
        drop(checked_out);

        // Verify `InternsView::Delta` resolves both base entries and delta entries accurately.
        let view = InternsView::Delta {
            base: &base,
            delta: &delta1,
        };
        assert_eq!(view.str(base_s), Some("base_sym"));
        assert_eq!(view.bytes(base_b), Some(b"base_blob".as_slice()));
        assert_eq!(view.sig(base_sig), base.sig(base_sig));
        assert_eq!(view.source_fact(base_fact), base.source_fact(base_fact));
        assert!(view.ty(ev_ty).is_some());
        assert_eq!(view.sentinel_none(), Some("$sn"));
        assert!(view.specialized_enum_repr(ev_ty).is_some());
        assert!(view.export_schema(ev_ty).is_some());

        // Worker 2 in the SAME base universe imports `worker1_func` via `InternsView::Delta`
        // (exercising the O(delta) same-base fast path).
        let mut checked_out2 = None;
        let mut cross_verified2 = BTreeMap::new();
        let (mut worker2_func, delta2) = {
            let mut backend = ScratchBackend {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratch: &mut dense_scratch,
                caller_base_key: Some(UniverseKey::of_interns(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out2,
                cross_verified: &mut cross_verified2,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&base_meta),
                    Some(&delta1),
                    worker1_func.as_func(),
                    OriginId(0),
                )
                .expect("same-base delta import succeeds");
            assert!(cross);
            let co = backend.checked_out.as_ref().expect("checked out");
            let delta = co.extract_delta();
            let verified = f
                .into_verified::<PreAbi>(&co.interns().types)
                .expect("worker2 func verifies");
            (verified, delta)
        };
        drop(checked_out2);

        // Commit into canonical `InternsPool` AFTER shifting string/bytes indices with an unrelated
        // entry so `apply_delta` exercises non-identity index remapping.
        let mut pool = InternsPool::new();
        let mut pad_interns = base.clone();
        pad_interns.intern_str("unrelated_commit_1");
        pad_interns.intern_str("unrelated_commit_2");
        pad_interns.intern_bytes(b"unrelated_blob");
        pool.universes
            .insert(UniverseKey::of_meta(&base_meta), pad_interns);

        let mut origins = None;
        pool.apply_delta(&base_meta, &delta2, &mut worker2_func, &mut origins)
            .expect("apply_delta succeeds with shifted indices");
        let committed = pool.interns_of(&base_meta);
        committed
            .verify_export_schemas()
            .expect("export schemas valid after apply_delta");
        committed
            .types
            .verify()
            .expect("types valid after apply_delta");
        worker2_func
            .verify(&committed.types)
            .expect("remapped func verifies against committed pool");
        assert_eq!(committed.types.sentinel_none(), Some("$sn"));
        assert!(committed.types.specialized_enum_repr(ev_ty).is_some());
        let mut saw_host = false;
        let mut saw_intr = false;
        for op in worker2_func.blocks[crate::jir::repr::RBlockId(0)].all_ops() {
            match &op.kind {
                OpKind::Host {
                    payload: HostPayload::Block(bid),
                    ..
                } => {
                    assert_eq!(committed.bytes(*bid), Some(b"host_bytes".as_slice()));
                    saw_host = true;
                }
                OpKind::Intrinsic { name, .. } => {
                    assert_eq!(committed.str(*name), Some("black_box"));
                    saw_intr = true;
                }
                _ => {}
            }
        }
        assert!(saw_host && saw_intr);
    }

    #[test]
    fn apply_delta_remaps_shifted_origins_and_rolls_back_on_type_conflict() {
        let mut base = Interns::new();
        let base_file = base.intern_str("base.rs");
        let _base_u32 = mk_u32(&mut base, 1);
        let base_fact = base.intern_source_fact(SourceFact {
            file: base_file,
            line: 1,
            col: 1,
        });

        let mut provider = Interns::new();
        let prov_file = provider.intern_str("prov.rs");
        let prov_local = provider.intern_str("prov_var");
        let prov_gen = provider.intern_str("prov_gen");
        let prov_u32 = mk_u32(&mut provider, 1);
        let prov_fact = provider.intern_source_fact(SourceFact {
            file: prov_file,
            line: 42,
            col: 7,
        });
        let prov_extra_ty = TypeId(77);
        provider.intern_type(TypeDescriptor {
            id: prov_extra_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: prov_extra_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let base_origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: Some(base_fact),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: base_file,
            root: Some(base_fact),
        };
        let prov_origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Generated(prov_gen),
                source: Some(prov_fact),
                local_name: Some(prov_local),
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: prov_file,
            root: Some(prov_fact),
        };

        let header = compatible_header();
        let base_meta = Metadata {
            universe: &base,
            interns: Cow::Borrowed(&base),
            origins: Some(Cow::Borrowed(&base_origins)),
            header: Some(&header),
            summary: None,
        };
        let prov_meta = Metadata {
            universe: &provider,
            interns: Cow::Borrowed(&provider),
            origins: Some(Cow::Borrowed(&prov_origins)),
            header: Some(&header),
            summary: None,
        };

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![prov_extra_ty],
                result: prov_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = fb.param(prov_extra_ty, OriginId(0));
        let c = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
            prov_u32,
            OriginId(0),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        let prov_body = fb.finish();

        // Import via `ScratchBackend` to produce a verified body, merged origins, and delta.
        let scratch_pool = UniverseScratchPool::new(1);
        let graph_cache = SameUnivGraphCache::default();
        let empty_overrides = BTreeMap::new();
        let mut dense_scratch = DenseScratch::default();
        let mut checked_out = None;
        let mut cross_verified = BTreeMap::new();
        let (mut verified, mut imported_origins, delta) = {
            let mut backend = ScratchBackend {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratch: &mut dense_scratch,
                caller_base_key: Some(UniverseKey::of_interns(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&prov_meta),
                    None,
                    &prov_body,
                    OriginId(0),
                )
                .expect("import ok");
            assert!(cross);
            let co = backend.checked_out.as_ref().expect("checked out");
            let delta = co.extract_delta();
            let verified = f.into_verified::<PreAbi>(&co.interns().types).expect("ok");
            (verified, caller_work.origins, delta)
        };
        drop(checked_out);

        // Shift strings and source facts in canonical pool before applying delta.
        let mut pool = InternsPool::new();
        let mut padded = base.clone();
        let pad_s = padded.intern_str("pad_file.rs");
        padded.intern_source_fact(SourceFact {
            file: pad_s,
            line: 99,
            col: 1,
        });
        pool.universes
            .insert(UniverseKey::of_meta(&base_meta), padded);

        // Also test TypeConflict rollback: pre-populate a conflicting descriptor for `prov_extra_ty`.
        let mut conflict_pool = InternsPool::new();
        let mut conflict_interns = base.clone();
        conflict_interns.intern_type(TypeDescriptor {
            id: prov_extra_ty,
            name: None,
            kind: TypeKind::Char, // conflicts with TypeKind::Bool
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: prov_extra_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let snapshot_before = conflict_interns.clone();
        conflict_pool
            .universes
            .insert(UniverseKey::of_meta(&base_meta), conflict_interns);
        let mut conflict_func = verified.clone();
        let mut conflict_origins = imported_origins.clone();
        let err = conflict_pool
            .apply_delta(
                &base_meta,
                &delta,
                &mut conflict_func,
                &mut conflict_origins,
            )
            .expect_err("type conflict must fail");
        assert_eq!(err, InlineDecline::TypeConflict);
        assert_eq!(
            conflict_pool.interns_of(&base_meta),
            &snapshot_before,
            "failed apply_delta must roll back pool bit-for-bit"
        );

        // Now apply cleanly to `pool` and verify shifted origin strings/facts resolve accurately.
        pool.apply_delta(&base_meta, &delta, &mut verified, &mut imported_origins)
            .expect("apply_delta succeeds");
        let committed = pool.interns_of(&base_meta);
        verified.verify(&committed.types).expect("func verifies");
        let table = imported_origins.as_deref().expect("origins present");
        let inlined_origin = table.origin(OriginId(1)).expect("inlined origin present");
        assert_eq!(
            inlined_origin.local_name.and_then(|s| committed.str(s)),
            Some("prov_var")
        );
        match inlined_origin.kind {
            OriginKind::Generated(s) => assert_eq!(committed.str(s), Some("prov_gen")),
            other => panic!("expected Generated origin, got {other:?}"),
        }
        let fact = committed
            .source_fact(inlined_origin.source.expect("source fact present"))
            .expect("fact exists");
        assert_eq!(committed.str(fact.file), Some("prov.rs"));
        assert_eq!(fact.line, 42);
        assert_eq!(fact.col, 7);
    }

    #[test]
    fn dense_same_base_type_skip_handles_over_4096_base_types() {
        let mut base = Interns::new();
        for i in 1..=4100u128 {
            base.intern_type(TypeDescriptor {
                id: TypeId(i),
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: TypeId(i),
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
        }
        let header = compatible_header();
        let base_meta = Metadata {
            universe: &base,
            interns: Cow::Borrowed(&base),
            origins: None,
            header: Some(&header),
            summary: None,
        };

        // Construct a delta adding 1 string and 1 extra type referencing a base type.
        let mut scratch = base.clone();
        let mark = scratch.checkpoint_full();
        let extra_intr = scratch.intern_str("dense_intr");
        let extra_ty = TypeId(99_999);
        scratch.intern_type(TypeDescriptor {
            id: extra_ty,
            name: None,
            kind: TypeKind::Array {
                element: TypeId(1),
                length: 2,
            },
            layout: LayoutFacts::sized(2, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: extra_ty,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let delta = InternsDelta::extract_delta(&scratch, mark, &[]);

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![extra_ty],
                result: TypeId(2),
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(extra_ty, OriginId(0));
        let out = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: extra_intr,
                types: vec![TypeId(3)],
                fallback: None,
                args: vec![p],
                track_caller: crate::jir::origin::CallerLocation::None,
            },
            TypeId(2),
            OriginId(0),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let body = fb.finish();

        let scratch_pool = UniverseScratchPool::new(1);
        let graph_cache = SameUnivGraphCache::default();
        let empty_overrides = BTreeMap::new();
        let mut dense_scratch = DenseScratch::default();
        let mut checked_out = None;
        let mut cross_verified = BTreeMap::new();
        {
            let mut backend = ScratchBackend {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratch: &mut dense_scratch,
                caller_base_key: Some(UniverseKey::of_interns(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (imported, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&base_meta),
                    Some(&delta),
                    &body,
                    OriginId(0),
                )
                .expect("dense same-base delta import succeeds");
            assert!(cross);
            let co = backend.checked_out.as_ref().expect("checked out");
            assert!(co.interns().ty(extra_ty).is_some());
            assert_eq!(co.interns().str(extra_intr), Some("dense_intr"));
            imported
                .verify(&co.interns().types)
                .expect("imported body verifies");
        }
        drop(checked_out);
    }

    #[test]
    fn live_origin_compaction_prunes_dead_origins_and_preserves_inline_stack_and_caller_locals() {
        let mut caller_interns = Interns::new();
        let caller_file = caller_interns.intern_str("caller.rs");
        let caller_local_name = caller_interns.intern_str("caller_x");
        let caller_u32 = mk_u32(&mut caller_interns, 1);
        let caller_fact = caller_interns.intern_source_fact(SourceFact {
            file: caller_file,
            line: 10,
            col: 2,
        });

        let mut prov_interns = Interns::new();
        let prov_file = prov_interns.intern_str("prov.rs");
        let dead_str = prov_interns.intern_str("dead_origin_never_imported");
        let live_parent_str = prov_interns.intern_str("live_parent");
        let live_leaf_str = prov_interns.intern_str("live_leaf");
        let live_cell_str = prov_interns.intern_str("live_cell");
        let prov_u32 = mk_u32(&mut prov_interns, 1);
        let dead_fact = prov_interns.intern_source_fact(SourceFact {
            file: prov_file,
            line: 999,
            col: 0,
        });
        let parent_fact = prov_interns.intern_source_fact(SourceFact {
            file: prov_file,
            line: 20,
            col: 4,
        });
        let leaf_fact = prov_interns.intern_source_fact(SourceFact {
            file: prov_file,
            line: 30,
            col: 6,
        });
        let cell_fact = prov_interns.intern_source_fact(SourceFact {
            file: prov_file,
            line: 40,
            col: 8,
        });

        // Caller origin table with locals, root, item_path that MUST remain completely intact.
        let caller_origins = OriginTable {
            origins: IndexVec::from(vec![
                Origin {
                    kind: OriginKind::Local,
                    source: Some(caller_fact),
                    local_name: Some(caller_local_name),
                    inline_stack: Vec::new(),
                },
                Origin {
                    kind: OriginKind::Statement,
                    source: Some(caller_fact),
                    local_name: None,
                    inline_stack: Vec::new(),
                },
            ]),
            statements: vec![OriginId(1)],
            terminators: IndexVec::from(vec![OriginId(1)]),
            locals: IndexVec::from(vec![OriginId(0)]),
            item_path: caller_file,
            root: Some(caller_fact),
        };

        // Callee origin table with 6 entries where ONLY indices 1 (parent), 3 (cell), 5 (leaf ->
        // inline_stack [1]) are live; indices 0, 2, 4 are dead DCE leftovers.
        let make_dead = || Origin {
            kind: OriginKind::Generated(dead_str),
            source: Some(dead_fact),
            local_name: Some(dead_str),
            inline_stack: Vec::new(),
        };
        let prov_origins = OriginTable {
            origins: IndexVec::from(vec![
                make_dead(), // 0: dead
                Origin {
                    kind: OriginKind::Statement,
                    source: Some(parent_fact),
                    local_name: Some(live_parent_str),
                    inline_stack: Vec::new(),
                }, // 1: live transitive inline_stack parent
                make_dead(), // 2: dead
                Origin {
                    kind: OriginKind::Local,
                    source: Some(cell_fact),
                    local_name: Some(live_cell_str),
                    inline_stack: Vec::new(),
                }, // 3: live cell origin
                make_dead(), // 4: dead
                Origin {
                    kind: OriginKind::Statement,
                    source: Some(leaf_fact),
                    local_name: Some(live_leaf_str),
                    inline_stack: vec![OriginId(1)],
                }, // 5: live op/value origin referencing parent 1
            ]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: prov_file,
            root: Some(parent_fact),
        };

        // Build a callee body referencing ONLY origins 3 (cell) and 5 (param + op).
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 33,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![prov_u32],
                result: prov_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(prov_u32, OriginId(5));
        let _cell = fb.cell(prov_u32, false, OriginId(3));
        let out = fb.op(FuncBuilder::ENTRY, OpKind::Copy(p), prov_u32, OriginId(5));
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let callee_body = fb.finish();

        // 1. Same-universe live-origin compaction (append_origins_same_universe).
        let mut same_body = callee_body.clone();
        let mut same_origins = Some(OriginRef::Borrowed(&caller_origins));
        append_origins_same_universe(
            &mut same_origins,
            Some(&prov_origins),
            &mut same_body,
            OriginId(1),
        )
        .expect("same-universe compaction succeeds");
        let merged_same = same_origins.as_deref().expect("origins present");
        // Caller had 2 origins + exactly 3 live callee origins (old 1, 3, 5 -> new 2, 3, 4).
        assert_eq!(merged_same.origins.len(), 5);
        // Caller locals/statements/terminators/item_path/root preserved identically.
        assert_eq!(merged_same.locals, caller_origins.locals);
        assert_eq!(merged_same.statements, caller_origins.statements);
        assert_eq!(merged_same.terminators, caller_origins.terminators);
        assert_eq!(merged_same.item_path, caller_origins.item_path);
        assert_eq!(merged_same.root, caller_origins.root);
        assert_eq!(
            merged_same.origins[OriginId(0)],
            caller_origins.origins[OriginId(0)]
        );
        assert_eq!(
            merged_same.origins[OriginId(1)],
            caller_origins.origins[OriginId(1)]
        );
        // Deterministic ascending remap: old 1 -> 2, old 3 -> 3, old 5 -> 4.
        assert_eq!(
            same_body.cells[crate::jir::repr::CellId(0)].origin,
            OriginId(3)
        );
        assert_eq!(
            same_body.values[crate::jir::repr::ValueId(0)].origin,
            OriginId(4)
        );
        assert_eq!(
            same_body.blocks[crate::jir::repr::RBlockId(0)].plain_ops[0].origin,
            OriginId(4)
        );
        // Transitive inline_stack on new 4 points to new 2 (remapped old 1), followed by call OriginId(1).
        assert_eq!(
            merged_same.origins[OriginId(4)].inline_stack,
            vec![OriginId(2), OriginId(1)]
        );
        assert_eq!(
            merged_same.origins[OriginId(2)].inline_stack,
            vec![OriginId(1)]
        );
        assert_eq!(
            merged_same.origins[OriginId(3)].inline_stack,
            vec![OriginId(1)]
        );

        // 2. Cross-universe live-origin compaction: dead origin strings must NOT pollute caller interns!
        let header = compatible_header();
        let caller_meta = Metadata {
            universe: &caller_interns,
            interns: Cow::Borrowed(&caller_interns),
            origins: Some(Cow::Borrowed(&caller_origins)),
            header: Some(&header),
            summary: None,
        };
        let prov_meta = Metadata {
            universe: &prov_interns,
            interns: Cow::Borrowed(&prov_interns),
            origins: Some(Cow::Borrowed(&prov_origins)),
            header: Some(&header),
            summary: None,
        };
        let mut pool = InternsPool::new();
        let mut work = WorkMeta::from_metadata(&caller_meta);
        let (cross_body, cross) = pool
            .import_into_in_place(
                &mut work,
                MetaRef::from_metadata(&prov_meta),
                &callee_body,
                OriginId(1),
            )
            .expect("cross-universe compaction succeeds");
        assert!(cross);
        let active = pool.interns_of_work(&work);
        assert!(
            active.str_id("dead_origin_never_imported").is_none(),
            "dead callee origins must not intern dead strings into caller universe"
        );
        assert!(active.str_id("live_parent").is_some());
        assert!(active.str_id("live_leaf").is_some());
        assert!(active.str_id("live_cell").is_some());
        let merged_cross = work.origins.as_deref().expect("origins present");
        assert_eq!(merged_cross.origins.len(), 5);
        assert_eq!(
            merged_cross.origins[OriginId(4)].inline_stack,
            vec![OriginId(2), OriginId(1)]
        );
        let op_origin = cross_body.blocks[crate::jir::repr::RBlockId(0)].plain_ops[0].origin;
        assert_eq!(op_origin, OriginId(4));
        assert_eq!(
            merged_cross.origins[op_origin]
                .local_name
                .and_then(|s| active.str(s)),
            Some("live_leaf")
        );
        let _ = caller_u32;
    }

    #[test]
    fn in_place_origin_append_clones_once_per_batch_and_truncates_on_error() {
        let mut interns = Interns::new();
        let file = interns.intern_str("batch.rs");
        let u32_ty = mk_u32(&mut interns, 1);
        let fact = interns.intern_source_fact(SourceFact {
            file,
            line: 1,
            col: 0,
        });
        let base_origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: Some(fact),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: file,
            root: Some(fact),
        };
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![u32_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(u32_ty, OriginId(0));
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        let body = fb.finish();

        // Simulate a committed snapshot + trial clone for a 16-site batch.
        let committed = Some(OriginRef::Shared(Arc::new(base_origins.clone())));
        let mut trial = committed.clone();
        // First site detaches `trial` from `committed` (1 clone), leaving `committed` untouched.
        let mut b0 = body.clone();
        append_origins_same_universe(&mut trial, Some(&base_origins), &mut b0, OriginId(0))
            .expect("site 0 ok");
        let ptr_after_first = trial.as_deref().map(std::ptr::from_ref).unwrap();
        assert_eq!(committed.as_deref().unwrap().origins.len(), 1);
        // Sites 1..16 mutate the uniquely owned `Arc<OriginTable>` in place (same outer pointer).
        for _ in 1..16 {
            let mut bi = body.clone();
            append_origins_same_universe(&mut trial, Some(&base_origins), &mut bi, OriginId(0))
                .expect("site ok");
            assert_eq!(
                trial.as_deref().map(std::ptr::from_ref).unwrap(),
                ptr_after_first,
                "subsequent sites in a batch must mutate OriginTable in place without cloning Arc"
            );
        }
        assert_eq!(trial.as_deref().unwrap().origins.len(), 17);

        // Atomic rollback on error: `remap_fields` failing truncates `merged.origins` back.
        let len_before_err = trial.as_deref().unwrap().origins.len();
        let mut b_err = body;
        let err = append_origins_with(
            &mut trial,
            Some(&base_origins),
            &mut b_err,
            OriginId(0),
            |_| Err(InlineDecline::StringInvalid),
        )
        .expect_err("must fail");
        assert_eq!(err, InlineDecline::StringInvalid);
        assert_eq!(trial.as_deref().unwrap().origins.len(), len_before_err);
    }
}
