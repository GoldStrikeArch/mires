//! Imports a callee's metadata without changing the provider or caller on failure.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use mires_object::index_vec::Idx;
use mires_object::jir::interns::{FullInternsCheckpoint, InternsCheckpoint};

use crate::jir::interns::{BytesId, Interns, SigId, StrId};
use crate::jir::origin::{
    CallerLocation, Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId,
};
use crate::jir::repr::{
    Func, OpKind, OpMut, PreAbi, Proj, RAssertMessage, RCallee, RTerm, ThrowingOpMut, VerifiedFunc,
};
use crate::jir::semantic::{
    ConstTree, DirectItemRef, DropGlue, GlobalReference, HostPayload, StaticStep,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{
    AdtKind, CoroutineDesc, ExportFieldDefault, ExportFieldPolicy, ExportSchema, FieldDescriptor,
    FieldKey, JsFacts, JsShape, SigAbi, SigDescriptor, SpecializedEnumRepr, TypeDescriptor, TypeId,
    TypeKind, TypeTable, VariantDescriptor,
};
use crate::ptr_key::InternsKey;
use mires_object::object::Header;

use super::scratch::{CheckedOutUniverse, UniverseScratchPool};
use super::InlineDecline;

type Res<T> = Result<T, InlineDecline>;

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
    pub(super) fn universe_key(&self) -> InternsKey<'m> {
        InternsKey::of(self.universe)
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
    pub(super) fn universe_key(self) -> InternsKey<'a> {
        InternsKey::of(self.universe)
    }

    /// Resolves this item's wave-start base [`Interns`] through `universe_overrides` in
    /// O(log |universes|) without cloning the global metadata map.
    #[inline]
    pub(super) fn resolve_interns<'b>(
        self,
        universe_overrides: &BTreeMap<InternsKey<'b>, &'b Interns>,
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
    pub(super) extra_err_box_ctor: Option<String>,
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
        let extra_err_box_ctor = if mark.err_box_was_none() {
            interns.types.err_box_ctor().map(str::to_owned)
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
            extra_err_box_ctor,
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
            && self.extra_err_box_ctor.is_none()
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
        use mires_object::jir::types::{AdtKind, TypeKind};
        let is_location = |desc: &TypeDescriptor| -> bool {
            matches!(
                &desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { name, fields, .. },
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
    pub(super) fn err_box_ctor(self) -> Option<&'a str> {
        match self {
            Self::Full(interns) => interns.types.err_box_ctor(),
            Self::Delta { base, delta } => delta
                .extra_err_box_ctor
                .as_deref()
                .or_else(|| base.types.err_box_ctor()),
        }
    }

    fn enum_synth_owned(self) -> EnumSynthOwned {
        EnumSynthOwned {
            sentinel_none: self.sentinel_none().map(str::to_owned),
            err_box_ctor: self.err_box_ctor().map(str::to_owned),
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

/// Explicit origin marker inside a pre-imported [`TemplateFunc`], replacing raw `OriginId`
/// sentinel values (`u32::MAX - 1` / `u32::MAX`) so sentinel collisions are structurally
/// impossible.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TemplateOrigin {
    /// Index into the template's compacted live callee origin table.
    Live(u32),
    /// Callee carried `OriginId(u32::MAX)` (invalid/missing origin): falls back to the call-site
    /// origin when the caller has origins, or remains `OriginId(u32::MAX)` when empty.
    Invalid,
    /// Callee carried a non-`u32::MAX` out-of-range origin: falls back to the call-site origin
    /// when the caller has origins, or declines with [`InlineDecline::OriginInvalid`] when empty.
    OutOfBounds,
}

/// Compacted callee [`Origin`] whose `inline_stack` entries are typed [`TemplateOrigin`]s.
#[derive(Clone, Debug)]
pub(super) struct TemplateOriginEntry {
    source: Option<SourceFactId>,
    inline_stack: Vec<TemplateOrigin>,
    local_name: Option<StrId>,
    kind: OriginKind,
}

/// Typed per-item origin table carried by a [`TemplateFunc`] so uninstantiated templates never
/// overload [`OriginId`] with magic sentinel constants.
#[derive(Clone, Debug)]
pub(super) enum TemplateOrigins {
    /// Neither caller nor callee carries an `OriginTable`; instantiation stamps the call-site
    /// [`OriginId`] everywhere.
    SiteOnly,
    /// Both caller and callee carry `OriginTable`s; instantiation appends `entries` onto the
    /// caller's `OriginTable` and resolves each value, cell, and op origin from its typed slot.
    Table {
        entries: Vec<TemplateOriginEntry>,
        value_origins: Vec<TemplateOrigin>,
        cell_origins: Vec<TemplateOrigin>,
        op_origins: Vec<TemplateOrigin>,
    },
}

/// Pre-imported callee [`Func`] paired with its typed [`TemplateOrigins`].
///
/// Keeping `body` private prevents uninstantiated template bodies from being spliced before
/// [`Self::instantiate`] resolves every [`TemplateOrigin`] against a concrete call site.
pub(super) struct TemplateFunc {
    body: Func,
    origins: TemplateOrigins,
}

impl TemplateFunc {
    fn new(body: Func, origins: TemplateOrigins) -> Self {
        Self { body, origins }
    }

    /// Collects non-optional `Assert` messages and marks `CallerLocation::None` calls as
    /// `NotTracked` inside a non-`#[track_caller]` template without altering value/cell/op counts.
    fn finalize_non_track_caller(
        &mut self,
        is_optional_assert: impl Fn(&OpKind) -> bool,
        assert_msgs: &mut Vec<RAssertMessage>,
    ) {
        for block in &mut self.body.blocks {
            for mut op in block.all_ops_mut() {
                if let OpKind::Assert { msg, .. } = &op.as_op().kind {
                    if !is_optional_assert(&op.as_op().kind) {
                        assert_msgs.push(msg.clone());
                    }
                }
                if let Some(ThrowingOpMut::Call {
                    track_caller: tc @ CallerLocation::None,
                    ..
                }) = op.as_throwing_mut()
                {
                    *tc = CallerLocation::NotTracked;
                }
            }
        }
    }

    /// Materializes a fresh callee [`Func`] for `call`, appending any live callee origins onto
    /// `caller_origins` atomically and resolving every [`TemplateOrigin`].
    fn instantiate(&self, caller_origins: &mut Option<OriginRef<'_>>, call: OriginId) -> Res<Func> {
        let mut body = self.body.clone();
        match (caller_origins.as_mut(), &self.origins) {
            (
                Some(caller_ref),
                TemplateOrigins::Table {
                    entries,
                    value_origins,
                    cell_origins,
                    op_origins,
                },
            ) => {
                let caller_orig_len = caller_ref.origins.len();
                let live_count = entries.len();
                if caller_orig_len.saturating_add(live_count) > 65536 {
                    return Err(InlineDecline::OriginBudget);
                }
                if live_count == 0 {
                    apply_template_body_origins(
                        &mut body,
                        value_origins,
                        cell_origins,
                        op_origins,
                        caller_orig_len,
                        call,
                    )?;
                } else {
                    let merged = caller_ref.make_mut();
                    merged.origins.reserve(live_count);
                    let res: Res<()> = (|| {
                        for entry in entries {
                            let mut inline_stack = Vec::with_capacity(entry.inline_stack.len() + 1);
                            for &slot in &entry.inline_stack {
                                inline_stack.push(resolve_template_origin(
                                    slot,
                                    caller_orig_len,
                                    call,
                                )?);
                            }
                            if (call.0 as usize) < caller_orig_len {
                                inline_stack.push(call);
                            }
                            merged.origins.push(Origin {
                                source: entry.source,
                                inline_stack,
                                local_name: entry.local_name,
                                kind: entry.kind,
                            });
                        }
                        apply_template_body_origins(
                            &mut body,
                            value_origins,
                            cell_origins,
                            op_origins,
                            caller_orig_len,
                            call,
                        )
                    })();
                    if res.is_err() {
                        merged.origins.truncate(caller_orig_len);
                    }
                    res?;
                }
            }
            (None, TemplateOrigins::SiteOnly) => {
                set_body_origin_id(&mut body, call);
            }
            _ => return Err(InlineDecline::OriginUnavailable),
        }
        Ok(body)
    }
}

/// Pre-imported, origin-compacted callee body cached across multiple call sites of the same
/// caller so repeated splices (and speed-mode bisection retries) instantiate in
/// `O(|body| + |live_origins|)` without repeating `Interns` remapping or type verification.
pub(super) struct PreparedCalleeTemplate {
    template: TemplateFunc,
    pub(super) assert_msgs: Vec<RAssertMessage>,
    pub(super) cross_universe: bool,
}

impl PreparedCalleeTemplate {
    pub(super) fn finalize_non_track_caller(
        &mut self,
        is_optional_assert: impl Fn(&OpKind) -> bool,
    ) {
        self.template
            .finalize_non_track_caller(is_optional_assert, &mut self.assert_msgs);
    }

    pub(super) fn instantiate(
        &self,
        caller: &mut WorkMeta<'_>,
        call: OriginId,
    ) -> Res<(Func, bool)> {
        let body = self.template.instantiate(&mut caller.origins, call)?;
        if self.cross_universe {
            caller.interns = Cow::Borrowed(caller.universe);
        }
        Ok((body, self.cross_universe))
    }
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
/// Keyed by immutable `(InternsKey, TypeTableLen)` so cross-universe growth automatically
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
/// multi-wave execution, keyed by immutable original [`InternsKey`] plus `(TypeTableLen, sigs_len)`
/// so untouched universes stay cached across waves while grown universes rebuild with zero ABA risk.
#[derive(Default)]
pub(super) struct SameUnivGraphCache<'m> {
    graphs: Mutex<BTreeMap<InternsKey<'m>, CachedSameUnivGraph>>,
}

impl<'m> SameUnivGraphCache<'m> {
    pub(super) fn get_or_build(
        &self,
        uk: Option<InternsKey<'m>>,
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
    pub(super) fn evict_if_stale(
        &self,
        uk: InternsKey<'m>,
        cur_types: TypeTableLen,
        cur_sigs: usize,
    ) {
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
/// first actual miss (missing string/bytes/fact/sig/type/schema), uses O(delta) same-base fast
/// paths when a caller reads a modified same-universe callee via [`InternsView::Delta`], and keys
/// caches only on immutable original [`InternsKey`]s.
pub(super) struct ScratchBackend<'a, 'w, 'p, 'm> {
    pub(super) scratch_pool: &'a UniverseScratchPool<'m>,
    pub(super) graph_cache: &'a SameUnivGraphCache<'m>,
    pub(super) dense_scratch: &'p mut DenseScratch,
    pub(super) caller_base_key: Option<InternsKey<'m>>,
    pub(super) caller_base: &'w Interns,
    pub(super) universe_overrides: &'a BTreeMap<InternsKey<'m>, &'w Interns>,
    pub(super) checked_out: &'p mut Option<CheckedOutUniverse<'a, 'm>>,
    pub(super) cross_verified: &'p mut BTreeMap<(InternsKey<'m>, TypeTableLen), HashSet<TypeId>>,
    /// Optional worker-persistent verified-type cache for the current immutable `caller_base`:
    /// populated only when verified types and their complete transitive closures reside in
    /// `caller_base` with zero added types, specialized enum reprs, or export schemas.
    pub(super) base_cross_verified:
        Option<&'p mut BTreeMap<(InternsKey<'m>, TypeTableLen), HashSet<TypeId>>>,
    pub(super) caller_base_graph: Option<Arc<SameUnivGraph>>,
    pub(super) last_source_graph: Option<(InternsKey<'m>, TypeTableLen, Arc<SameUnivGraph>)>,
}

impl<'m> ScratchBackend<'_, '_, '_, 'm> {
    pub(super) fn caller_interns(&self) -> &Interns {
        if let Some(co) = self.checked_out.as_ref() {
            co.interns()
        } else {
            self.caller_base
        }
    }

    pub(super) fn import_in_place(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
        call: OriginId,
    ) -> Res<(Func, bool)> {
        let mut caller_origins = std::mem::take(&mut caller.origins);
        let res = self.import_with_origin_mode(
            caller,
            provider,
            provider_uk,
            provider_delta,
            body,
            OriginImportMode::Direct {
                caller_origins: &mut caller_origins,
                call,
            },
        );
        caller.origins = caller_origins;
        res
    }

    pub(super) fn import_template(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
    ) -> Res<PreparedCalleeTemplate> {
        let caller_orig_len = caller.origins.as_ref().map(|o| o.origins.len());
        let mut template_origins = TemplateOrigins::SiteOnly;
        let (body, cross_universe) = self.import_with_origin_mode(
            caller,
            provider,
            provider_uk,
            provider_delta,
            body,
            OriginImportMode::Template {
                caller_orig_len,
                out_origins: &mut template_origins,
            },
        )?;
        Ok(PreparedCalleeTemplate {
            template: TemplateFunc::new(body, template_origins),
            assert_msgs: Vec::new(),
            cross_universe,
        })
    }

    fn import_with_origin_mode(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
        origin_mode: OriginImportMode<'_, '_>,
    ) -> Res<(Func, bool)> {
        let _scope = crate::profile::scope("inline.import");
        if !caller.compatible(provider) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let source_base = provider.resolve_interns(self.universe_overrides);
        let effective_delta = provider_delta.filter(|d| !d.is_empty());
        let same_base = std::ptr::eq(self.caller_base, source_base);

        if same_base {
            let Some(delta) = effective_delta else {
                // True same-universe fast path: provider has no delta beyond `caller_base` (which
                // is a prefix of any checked-out scratch table), so zero remapping or checkout is
                // needed.
                let graph = self.caller_base_graph.get_or_insert_with(|| {
                    self.graph_cache
                        .get_or_build(self.caller_base_key, self.caller_base)
                });
                graph.validate(self.caller_base, body, self.dense_scratch)?;
                let mut body = body.clone();
                apply_origin_import_mode(origin_mode, provider.origins, &mut body, |_| Ok(()))?;
                return Ok((body, false));
            };
            let had_checked_out_before = self.checked_out.is_some();
            let source = InternsView::Delta {
                base: source_base,
                delta,
            };
            let source_synth = source.enum_synth_owned();
            let base_graph = self.caller_base_graph.get_or_insert_with(|| {
                self.graph_cache
                    .get_or_build(self.caller_base_key, self.caller_base)
            });
            let same_base_types = (!delta.has_base_export_schema()).then(|| {
                let under_budget = matches!(&**base_graph, SameUnivGraph::UnderBudget { .. })
                    && self.caller_base.types.len() + delta.extra_types.len() <= 4096;
                let base_cur_stamp = match &**base_graph {
                    SameUnivGraph::Dense { adj, .. } => self.dense_scratch.reset(adj.len()),
                    SameUnivGraph::UnderBudget { .. } => 0,
                };
                SameBaseTypeSkip {
                    delta,
                    base_graph,
                    dense_scratch: self.dense_scratch,
                    base_cur_stamp,
                    base_visited: 0,
                    under_budget,
                }
            });
            let mut mark: Option<InternsCheckpoint> = None;
            let result = run_remap_import_in_place(
                source,
                RemapTarget::LazyScratch {
                    scratch_pool: self.scratch_pool,
                    caller_base_key: self.caller_base_key,
                    caller_base: self.caller_base,
                    checked_out: self.checked_out,
                    mark: &mut mark,
                },
                origin_mode,
                provider.origins,
                body,
                RemapOptions {
                    already_verified: None,
                    base_already_verified: None,
                    skip_verified: false,
                    same_base_delta: Some(delta),
                    same_base_types,
                    verified_dense: None,
                },
            );
            return match result {
                Ok(out) => {
                    let has_type_outputs = !out.new_types.is_empty()
                        || !out.new_specialized_enum_reprs.is_empty()
                        || !out.new_export_schemas.is_empty();
                    if has_type_outputs {
                        let co = self.checked_out.get_or_insert_with(|| {
                            self.scratch_pool
                                .checkout(self.caller_base_key, self.caller_base)
                        });
                        commit_remap_outputs(
                            co,
                            &source_synth,
                            out.new_types,
                            out.new_specialized_enum_reprs,
                            out.new_export_schemas,
                        );
                    }
                    let used_scratch = self.checked_out.is_some();
                    if used_scratch {
                        caller.interns = Cow::Borrowed(caller.universe);
                    }
                    Ok((out.body, used_scratch))
                }
                Err(err) => {
                    if let Some(m) = mark {
                        if let Some(co) = self.checked_out.as_mut() {
                            co.interns_mut().rollback(m);
                        }
                    }
                    if !had_checked_out_before {
                        *self.checked_out = None;
                    }
                    Err(err)
                }
            };
        }

        let had_checked_out_before = self.checked_out.is_some();
        let caller_types_unmodified = self.caller_base_key.is_some()
            && self.checked_out.as_ref().is_none_or(|co| {
                co.interns().types.len() == self.caller_base.types.len()
                    && co.interns().export_schemas.len() == self.caller_base.export_schemas.len()
            });
        let source = match effective_delta {
            Some(delta) => InternsView::Delta {
                base: source_base,
                delta,
            },
            None => InternsView::Full(source_base),
        };
        let source_synth = source.enum_synth_owned();
        let cache_key = (effective_delta.is_none() && provider.interns_is_borrowed)
            .then_some(provider_uk)
            .flatten()
            .map(|source_uk| (source_uk, TypeTableLen::of(source_base)));
        let already_verified = cache_key.and_then(|k| self.cross_verified.get(&k));
        let base_already_verified = cache_key.and_then(|k| {
            self.base_cross_verified
                .as_deref()
                .and_then(|map| map.get(&k))
        });
        let skip_verified = cache_key.is_some_and(|(_, len)| len.is_under_budget());
        let has_any_verified = already_verified.is_some_and(|s| !s.is_empty())
            || base_already_verified.is_some_and(|s| !s.is_empty());
        let verified_dense = cache_key
            .filter(|_| !skip_verified && has_any_verified)
            .and_then(|(source_uk, source_len)| {
                let hit = self
                    .last_source_graph
                    .as_ref()
                    .is_some_and(|(uk, len, _)| *uk == source_uk && *len == source_len);
                if !hit {
                    let built = self.graph_cache.get_or_build(Some(source_uk), source_base);
                    self.last_source_graph = Some((source_uk, source_len, built));
                }
                self.last_source_graph
                    .as_ref()
                    .and_then(|(_, _, g)| match &**g {
                        SameUnivGraph::Dense { adj, .. } => {
                            let cur_stamp = self.dense_scratch.reset(adj.len());
                            Some(VerifiedDenseSkip {
                                source_graph: g,
                                dense_scratch: self.dense_scratch,
                                cur_stamp,
                                visited: 0,
                            })
                        }
                        SameUnivGraph::UnderBudget { .. } => None,
                    })
            });
        let mut mark: Option<InternsCheckpoint> = None;
        let result = run_remap_import_in_place(
            source,
            RemapTarget::LazyScratch {
                scratch_pool: self.scratch_pool,
                caller_base_key: self.caller_base_key,
                caller_base: self.caller_base,
                checked_out: self.checked_out,
                mark: &mut mark,
            },
            origin_mode,
            provider.origins,
            body,
            RemapOptions {
                already_verified,
                base_already_verified,
                skip_verified,
                same_base_delta: None,
                same_base_types: None,
                verified_dense,
            },
        );
        match result {
            Ok(out) => {
                let has_type_outputs = !out.new_types.is_empty()
                    || !out.new_specialized_enum_reprs.is_empty()
                    || !out.new_export_schemas.is_empty();
                if has_type_outputs {
                    let co = self.checked_out.get_or_insert_with(|| {
                        self.scratch_pool
                            .checkout(self.caller_base_key, self.caller_base)
                    });
                    commit_remap_outputs(
                        co,
                        &source_synth,
                        out.new_types,
                        out.new_specialized_enum_reprs,
                        out.new_export_schemas,
                    );
                }
                if let Some(k) = cache_key {
                    if !out.verified_ids.is_empty() {
                        if caller_types_unmodified && !has_type_outputs {
                            if let Some(base_cv) = self.base_cross_verified.as_deref_mut() {
                                base_cv.entry(k).or_default().extend(out.verified_ids);
                            } else {
                                self.cross_verified
                                    .entry(k)
                                    .or_default()
                                    .extend(out.verified_ids);
                            }
                        } else {
                            self.cross_verified
                                .entry(k)
                                .or_default()
                                .extend(out.verified_ids);
                        }
                    }
                }
                let used_scratch = self.checked_out.is_some();
                if used_scratch {
                    caller.interns = Cow::Borrowed(caller.universe);
                }
                Ok((out.body, used_scratch))
            }
            Err(err) => {
                if let Some(m) = mark {
                    if let Some(co) = self.checked_out.as_mut() {
                        co.interns_mut().rollback(m);
                    }
                }
                if !had_checked_out_before {
                    *self.checked_out = None;
                }
                Err(err)
            }
        }
    }
}

struct EnumSynthOwned {
    sentinel_none: Option<String>,
    err_box_ctor: Option<String>,
}

impl EnumSynthOwned {
    fn from_interns(interns: &Interns) -> Self {
        Self {
            sentinel_none: interns.types.sentinel_none().map(str::to_owned),
            err_box_ctor: interns.types.err_box_ctor().map(str::to_owned),
        }
    }

    fn apply_for_spec(&self, target: &mut Interns, spec: SpecializedEnumRepr) {
        if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
            if let Some(sentinel) = self.sentinel_none.as_deref() {
                if target.types.sentinel_none().is_none() {
                    target.types.set_sentinel_none(Some(sentinel.to_owned()));
                }
            }
        }
        if matches!(spec, SpecializedEnumRepr::ErrBox { .. }) {
            if let Some(ctor) = self.err_box_ctor.as_deref() {
                if target.types.err_box_ctor().is_none() {
                    target.types.set_err_box_ctor(Some(ctor.to_owned()));
                }
            }
        }
    }
}

fn commit_remap_outputs(
    co: &mut CheckedOutUniverse<'_, '_>,
    source_synth: &EnumSynthOwned,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
) {
    let target = co.interns_mut();
    for ty in new_types {
        target.intern_type(ty);
    }
    for (id, spec) in new_specialized_enum_reprs {
        source_synth.apply_for_spec(target, spec);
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
pub(crate) struct InternsPool<'m> {
    universes: BTreeMap<InternsKey<'m>, Interns>,
    same_univ_cache: BTreeMap<InternsKey<'m>, CachedSameUnivGraph>,
    dense_scratch: DenseScratch,
    cross_univ_verified: BTreeMap<(InternsKey<'m>, InternsKey<'m>, TypeTableLen), HashSet<TypeId>>,
}

impl<'m> InternsPool<'m> {
    pub(crate) fn new() -> Self {
        Self {
            universes: BTreeMap::new(),
            same_univ_cache: BTreeMap::new(),
            dense_scratch: DenseScratch::default(),
            cross_univ_verified: BTreeMap::new(),
        }
    }

    fn interns_from<'a>(
        universes: &'a BTreeMap<InternsKey<'m>, Interns>,
        meta: &'a Metadata<'_>,
    ) -> &'a Interns
    where
        'm: 'a,
    {
        if matches!(meta.interns, Cow::Borrowed(_)) {
            if let Some(indexed) = universes.get(&InternsKey::of(meta.universe)) {
                return indexed;
            }
        }
        meta.interns.as_ref()
    }

    fn interns_from_ref<'a>(
        universes: &'a BTreeMap<InternsKey<'m>, Interns>,
        meta: MetaRef<'a>,
    ) -> &'a Interns
    where
        'm: 'a,
    {
        if meta.interns_is_borrowed {
            if let Some(indexed) = universes.get(&meta.universe_key()) {
                return indexed;
            }
        }
        meta.interns
    }

    pub(crate) fn universe_key(meta: &Metadata<'m>) -> InternsKey<'m> {
        InternsKey::of(meta.universe)
    }

    /// Returns the canonical pooled [`Interns`] for `uk` if promoted.
    pub(super) fn universe_interns(&self, uk: InternsKey<'m>) -> Option<&Interns> {
        self.universes.get(&uk)
    }

    /// Whether `uk` already has a promoted mutable universe in this pool.
    pub(super) fn has_universe(&self, uk: InternsKey<'m>) -> bool {
        self.universes.contains_key(&uk)
    }

    /// Returns a mutable reference to `uk`'s pooled [`Interns`], cloning `base` on first promotion.
    pub(super) fn get_or_clone_universe_mut(
        &mut self,
        uk: InternsKey<'m>,
        base: &Interns,
    ) -> &mut Interns {
        self.universes.entry(uk).or_insert_with(|| base.clone())
    }

    /// Rolls back `uk`'s pooled [`Interns`] to `mark` (used when a speculative probe declines).
    pub(super) fn rollback_universe(
        &mut self,
        uk: InternsKey<'m>,
        mark: mires_object::jir::interns::FullInternsCheckpoint,
    ) {
        if let Some(u) = self.universes.get_mut(&uk) {
            u.rollback_full(mark, &[]);
        }
    }

    /// Removes a freshly promoted universe entry when its first speculative probe declines.
    pub(super) fn remove_universe_on_rollback(&mut self, uk: InternsKey<'m>) {
        self.universes.remove(&uk);
    }

    /// Returns the active `Interns` for `meta` (its pooled mutable universe if promoted, else its
    /// own borrowed/owned table).
    pub(crate) fn interns_of<'a>(&'a self, meta: &'a Metadata<'_>) -> &'a Interns
    where
        'm: 'a,
    {
        Self::interns_from(&self.universes, meta)
    }

    pub(super) fn interns_of_ref<'a>(&'a self, meta: MetaRef<'a>) -> &'a Interns
    where
        'm: 'a,
    {
        Self::interns_from_ref(&self.universes, meta)
    }

    pub(super) fn interns_of_work<'a>(&'a self, meta: &'a WorkMeta<'_>) -> &'a Interns
    where
        'm: 'a,
    {
        Self::interns_from_ref(&self.universes, meta.as_ref())
    }

    fn get_or_build_same_univ_graph(
        cache: &mut BTreeMap<InternsKey<'m>, CachedSameUnivGraph>,
        uk: Option<InternsKey<'m>>,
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
    /// keyed on `uk` so subsequent callers in the same universe start cleanly without stale
    /// verification entries. Lifetime-branded [`InternsKey<'m>`] guarantees owned pooled tables
    /// never enter cache keys.
    pub(crate) fn finalize_universe(&mut self, uk: InternsKey<'m>) -> Option<Interns> {
        let removed = self.universes.remove(&uk);
        if removed.is_some() {
            self.cross_univ_verified
                .retain(|&(target_uk, source_uk, _), _| target_uk != uk && source_uk != uk);
            self.same_univ_cache.remove(&uk);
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
        base_meta: &Metadata<'m>,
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
        caller: &Metadata<'m>,
        provider: &Metadata<'m>,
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
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = matches!(provider.interns, Cow::Borrowed(_))
            .then(|| (caller_uk, Self::universe_key(provider), source_len));
        let skip_verified = source_len.is_under_budget();
        let source_synth = EnumSynthOwned::from_interns(source_interns);
        let result = {
            let source = InternsView::Full(Self::interns_from(&self.universes, provider));
            let already_verified = cross_key.and_then(|k| self.cross_univ_verified.get(&k));
            let mut remap = Remap::new(
                source,
                RemapTarget::Mut(&mut target),
                RemapOptions {
                    already_verified,
                    base_already_verified: None,
                    skip_verified,
                    same_base_delta: None,
                    same_base_types: None,
                    verified_dense: None,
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
                    &source_synth,
                    new_types,
                    new_specialized_enum_reprs,
                    new_export_schemas,
                );
                self.universes.insert(caller_uk, target);
                if let Some(cross_key) = cross_key {
                    self.cross_univ_verified
                        .entry(cross_key)
                        .or_default()
                        .extend(verified_ids);
                }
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
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        body: &Func,
        call: OriginId,
    ) -> Res<(Func, bool)> {
        let mut caller_origins = std::mem::take(&mut caller.origins);
        let res = self.import_with_origin_mode(
            caller,
            provider,
            provider_uk,
            body,
            OriginImportMode::Direct {
                caller_origins: &mut caller_origins,
                call,
            },
        );
        caller.origins = caller_origins;
        res
    }

    pub(super) fn import_template(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        body: &Func,
    ) -> Res<PreparedCalleeTemplate> {
        let caller_orig_len = caller.origins.as_ref().map(|o| o.origins.len());
        let mut template_origins = TemplateOrigins::SiteOnly;
        let (body, cross_universe) = self.import_with_origin_mode(
            caller,
            provider,
            provider_uk,
            body,
            OriginImportMode::Template {
                caller_orig_len,
                out_origins: &mut template_origins,
            },
        )?;
        Ok(PreparedCalleeTemplate {
            template: TemplateFunc::new(body, template_origins),
            assert_msgs: Vec::new(),
            cross_universe,
        })
    }

    fn import_with_origin_mode(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        body: &Func,
        origin_mode: OriginImportMode<'_, '_>,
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
            apply_origin_import_mode(origin_mode, provider.origins, &mut body, |_| Ok(()))?;
            return Ok((body, false));
        }

        // Cross-universe import: reuse existing pooled table or read `caller.interns` read-only
        // until an entry actually misses, avoiding full `Interns::clone()` on empty-delta imports.
        let existing_target = self.universes.remove(&caller_uk);
        let mark = existing_target.as_ref().map(Interns::checkpoint);
        let mut owned_target = existing_target;
        let source_interns = Self::interns_from_ref(&self.universes, provider);
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = provider
            .interns_is_borrowed
            .then_some(provider_uk)
            .flatten()
            .map(|source_uk| (caller_uk, source_uk, source_len));
        let skip_verified = source_len.is_under_budget();
        let source_synth = EnumSynthOwned::from_interns(source_interns);
        let result = {
            let source_interns = Self::interns_from_ref(&self.universes, provider);
            let source = InternsView::Full(source_interns);
            let already_verified = cross_key.and_then(|k| self.cross_univ_verified.get(&k));
            let source_graph = cross_key
                .filter(|_| !skip_verified && already_verified.is_some_and(|set| !set.is_empty()))
                .map(|(_, source_uk, _)| {
                    Self::get_or_build_same_univ_graph(
                        &mut self.same_univ_cache,
                        Some(source_uk),
                        source_interns,
                    )
                });
            let verified_dense = source_graph.as_deref().and_then(|g| match g {
                SameUnivGraph::Dense { adj, .. } => {
                    let cur_stamp = self.dense_scratch.reset(adj.len());
                    Some(VerifiedDenseSkip {
                        source_graph: g,
                        dense_scratch: &mut self.dense_scratch,
                        cur_stamp,
                        visited: 0,
                    })
                }
                SameUnivGraph::UnderBudget { .. } => None,
            });
            let target_mode = if let Some(target) = owned_target.as_mut() {
                RemapTarget::Mut(target)
            } else {
                RemapTarget::LazyPool {
                    base: caller.interns.as_ref(),
                    owned: &mut owned_target,
                }
            };
            run_remap_import_in_place(
                source,
                target_mode,
                origin_mode,
                provider.origins,
                body,
                RemapOptions {
                    already_verified,
                    base_already_verified: None,
                    skip_verified,
                    same_base_delta: None,
                    same_base_types: None,
                    verified_dense,
                },
            )
        };
        match result {
            Ok(out) => {
                let has_type_outputs = !out.new_types.is_empty()
                    || !out.new_specialized_enum_reprs.is_empty()
                    || !out.new_export_schemas.is_empty();
                if has_type_outputs {
                    let target =
                        owned_target.get_or_insert_with(|| caller.interns.as_ref().clone());
                    commit_pool_remap_outputs(
                        target,
                        &source_synth,
                        out.new_types,
                        out.new_specialized_enum_reprs,
                        out.new_export_schemas,
                    );
                }
                let promoted = if let Some(target) = owned_target {
                    self.universes.insert(caller_uk, target);
                    true
                } else {
                    false
                };
                if let Some(cross_key) = cross_key {
                    if !out.verified_ids.is_empty() {
                        self.cross_univ_verified
                            .entry(cross_key)
                            .or_default()
                            .extend(out.verified_ids);
                    }
                }
                if promoted {
                    caller.interns = Cow::Borrowed(caller.universe);
                }
                Ok((out.body, promoted))
            }
            Err(err) => {
                if let (Some(mut target), Some(mark)) = (owned_target, mark) {
                    target.rollback(mark);
                    self.universes.insert(caller_uk, target);
                }
                Err(err)
            }
        }
    }
}

fn commit_pool_remap_outputs(
    target: &mut Interns,
    source_synth: &EnumSynthOwned,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
) {
    for ty in new_types {
        target.intern_type(ty);
    }
    for (id, spec) in new_specialized_enum_reprs {
        source_synth.apply_for_spec(target, spec);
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
        let source_spec = delta.specialized_enum_repr(desc.id);
        if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
            match (
                delta.extra_sentinel_none.as_deref(),
                target.types.sentinel_none(),
            ) {
                (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                _ => {}
            }
        }
        if matches!(source_spec, Some(SpecializedEnumRepr::ErrBox { .. })) {
            match (
                delta.extra_err_box_ctor.as_deref(),
                target.types.err_box_ctor(),
            ) {
                (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                _ => {}
            }
        }
        if let Some(existing) = target.ty(desc.id) {
            if !type_desc_needs_delta_remap(desc, &mapper)? {
                let TypeDescriptor {
                    id,
                    name: _,
                    kind,
                    layout,
                    js,
                } = desc;
                if *id != existing.id
                    || *kind != existing.kind
                    || *layout != existing.layout
                    || *js != existing.js
                    || source_spec != target.types.specialized_enum_repr(desc.id)
                {
                    return Err(InlineDecline::TypeConflict);
                }
            } else {
                let mut ty = desc.clone();
                remap_type_descriptor(&mut mapper, &mut ty)?;
                ty.name = existing.name;
                if &ty != existing || source_spec != target.types.specialized_enum_repr(ty.id) {
                    return Err(InlineDecline::TypeConflict);
                }
            }
        } else {
            let mut ty = desc.clone();
            remap_type_descriptor(&mut mapper, &mut ty)?;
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
    let delta_synth = EnumSynthOwned {
        sentinel_none: delta.extra_sentinel_none.clone(),
        err_box_ctor: delta.extra_err_box_ctor.clone(),
    };
    for (id, spec) in new_specs {
        delta_synth.apply_for_spec(target, spec);
        target.types.set_specialized_enum_repr(id, spec);
    }
    for (id, schema) in new_schemas {
        target.intern_export_schema(id, schema);
        added_export_schemas.push(id);
    }

    if !(str_identity && bytes_identity && fact_identity) {
        let remapped_func = if func_needs_delta_remap(func.as_func(), &mapper)? {
            let mut body = func.as_func().clone();
            remap_func(&mut mapper, &mut body)?;
            Some(
                body.into_verified_carriers_with_interns::<PreAbi>(target, func.carrier_policy())
                    .map_err(|_| InlineDecline::SpliceInvalid)?,
            )
        } else {
            None
        };
        if !(str_identity && fact_identity) {
            if let Some(orig_ref) = origins.as_mut() {
                if origins_need_delta_remap(orig_ref, &mapper)? {
                    let next = orig_ref.make_mut();
                    for origin in &mut next.origins {
                        remap_origin_fields(&mut mapper, origin)?;
                    }
                }
            }
        }
        if let Some(verified) = remapped_func {
            *func = verified;
        }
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
                OpKind::NativeMap(op) => {
                    push(op.meta.map_ty);
                    push(op.meta.key_ty);
                    if let Some(v) = op.meta.val_ty() {
                        push(v);
                    }
                }
                OpKind::NativeRc(op) => {
                    op.for_each_type(&mut push);
                }
                OpKind::NativeVec(op) => {
                    op.for_each_type(&mut push);
                }
                OpKind::SoaVec(op) => {
                    op.for_each_type(&mut push);
                }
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
    for field in [ty.js.transparent, ty.js.unsized_tail()]
        .into_iter()
        .flatten()
    {
        push(field.ty);
    }
    for field in ty.js.positional_fields() {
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

/// Collects the sorted unique callee [`OriginId`]s referenced by `body` (values, cells, and all
/// plain/invoke ops) plus their transitive `inline_stack` parents in `callee.origins`, in
/// O(|body| + |live_origins|) time and space instead of O(|provider_object_origins|).
fn collect_live_callee_origins(callee: &OriginTable, body: &Func) -> Vec<u32> {
    let callee_len = callee.origins.len();
    if callee_len == 0 {
        return Vec::new();
    }
    let mut live_ids: Vec<u32> = Vec::new();
    let mut last: u32 = u32::MAX;
    let mut push = |id: OriginId| {
        if id.0 != last && (id.0 as usize) < callee_len {
            last = id.0;
            live_ids.push(id.0);
        }
    };
    for def in &body.values {
        push(def.origin);
    }
    for cell in &body.cells {
        push(cell.origin);
    }
    for op in body.blocks.iter().flat_map(|block| block.all_ops()) {
        push(op.origin);
    }
    if live_ids.is_empty() {
        return live_ids;
    }
    live_ids.sort_unstable();
    live_ids.dedup();
    let mut extra: Vec<u32> = Vec::new();
    for &idx in &live_ids {
        for &parent in &callee.origins[OriginId(idx)].inline_stack {
            if (parent.0 as usize) < callee_len && live_ids.binary_search(&parent.0).is_err() {
                extra.push(parent.0);
            }
        }
    }
    while !extra.is_empty() {
        extra.sort_unstable();
        extra.dedup();
        let frontier = std::mem::take(&mut extra);
        live_ids.extend_from_slice(&frontier);
        live_ids.sort_unstable();
        for &idx in &frontier {
            for &parent in &callee.origins[OriginId(idx)].inline_stack {
                if (parent.0 as usize) < callee_len && live_ids.binary_search(&parent.0).is_err() {
                    extra.push(parent.0);
                }
            }
        }
    }
    live_ids
}

#[inline]
fn map_compacted_origin(
    id: OriginId,
    live_ids: &[u32],
    caller_orig_len: usize,
    call: OriginId,
) -> Res<OriginId> {
    if let Ok(pos) = live_ids.binary_search(&id.0) {
        Ok(OriginId(caller_orig_len as u32 + pos as u32))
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
    live_ids: &[u32],
    caller_orig_len: usize,
    call: OriginId,
) -> Res<()> {
    for def in &mut body.values {
        def.origin = map_compacted_origin(def.origin, live_ids, caller_orig_len, call)?;
    }
    for cell in &mut body.cells {
        cell.origin = map_compacted_origin(cell.origin, live_ids, caller_orig_len, call)?;
    }
    for mut op in body.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        *op.origin_mut() = map_compacted_origin(op.origin(), live_ids, caller_orig_len, call)?;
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

#[inline]
fn classify_template_origin(id: OriginId, live_ids: &[u32]) -> TemplateOrigin {
    if let Ok(pos) = live_ids.binary_search(&id.0) {
        TemplateOrigin::Live(pos as u32)
    } else if id.0 == u32::MAX {
        TemplateOrigin::Invalid
    } else {
        TemplateOrigin::OutOfBounds
    }
}

#[inline]
fn resolve_template_origin(
    origin: TemplateOrigin,
    caller_orig_len: usize,
    call: OriginId,
) -> Res<OriginId> {
    match origin {
        TemplateOrigin::Live(pos) => Ok(OriginId(caller_orig_len as u32 + pos)),
        TemplateOrigin::Invalid => {
            if (call.0 as usize) < caller_orig_len {
                Ok(call)
            } else if caller_orig_len > 0 {
                Ok(OriginId(0))
            } else {
                Ok(OriginId(u32::MAX))
            }
        }
        TemplateOrigin::OutOfBounds => {
            if (call.0 as usize) < caller_orig_len {
                Ok(call)
            } else if caller_orig_len > 0 {
                Ok(OriginId(0))
            } else {
                Err(InlineDecline::OriginInvalid)
            }
        }
    }
}

fn apply_template_body_origins(
    body: &mut Func,
    value_origins: &[TemplateOrigin],
    cell_origins: &[TemplateOrigin],
    op_origins: &[TemplateOrigin],
    caller_orig_len: usize,
    call: OriginId,
) -> Res<()> {
    debug_assert_eq!(body.values.len(), value_origins.len());
    debug_assert_eq!(body.cells.len(), cell_origins.len());
    for (def, &slot) in body.values.iter_mut().zip(value_origins) {
        def.origin = resolve_template_origin(slot, caller_orig_len, call)?;
    }
    for (cell, &slot) in body.cells.iter_mut().zip(cell_origins) {
        cell.origin = resolve_template_origin(slot, caller_orig_len, call)?;
    }
    let mut op_iter = op_origins.iter();
    for mut op in body.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        let Some(&slot) = op_iter.next() else {
            return Err(InlineDecline::OriginInvalid);
        };
        *op.origin_mut() = resolve_template_origin(slot, caller_orig_len, call)?;
    }
    debug_assert!(op_iter.next().is_none());
    Ok(())
}

enum OriginImportMode<'c, 'o> {
    Direct {
        caller_origins: &'c mut Option<OriginRef<'o>>,
        call: OriginId,
    },
    Template {
        caller_orig_len: Option<usize>,
        out_origins: &'c mut TemplateOrigins,
    },
}

fn apply_origin_import_mode(
    mode: OriginImportMode<'_, '_>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    mut remap_fields: impl FnMut(&mut Origin) -> Res<()>,
) -> Res<()> {
    match mode {
        OriginImportMode::Direct {
            caller_origins,
            call,
        } => append_origins_with(caller_origins, callee, body, call, remap_fields),
        OriginImportMode::Template {
            caller_orig_len,
            out_origins,
        } => match (caller_orig_len, callee) {
            (Some(caller_len), Some(callee)) => {
                let live_ids = collect_live_callee_origins(callee, body);
                let live_count = live_ids.len();
                if caller_len.saturating_add(live_count) > 65536 {
                    return Err(InlineDecline::OriginBudget);
                }
                let mut entries = Vec::with_capacity(live_count);
                for &idx in &live_ids {
                    let mut origin: Origin = callee.origins[OriginId(idx)].clone();
                    remap_fields(&mut origin)?;
                    let inline_stack = origin
                        .inline_stack
                        .into_iter()
                        .map(|parent| classify_template_origin(parent, &live_ids))
                        .collect();
                    entries.push(TemplateOriginEntry {
                        source: origin.source,
                        inline_stack,
                        local_name: origin.local_name,
                        kind: origin.kind,
                    });
                }
                let value_origins: Vec<TemplateOrigin> = body
                    .values
                    .iter()
                    .map(|def| classify_template_origin(def.origin, &live_ids))
                    .collect();
                let cell_origins: Vec<TemplateOrigin> = body
                    .cells
                    .iter()
                    .map(|cell| classify_template_origin(cell.origin, &live_ids))
                    .collect();
                let op_origins: Vec<TemplateOrigin> = body
                    .blocks
                    .iter()
                    .flat_map(|block| block.all_ops())
                    .map(|op| classify_template_origin(op.origin, &live_ids))
                    .collect();
                if caller_len == 0 && live_count == 0 {
                    // Preserve fail-fast `OriginInvalid` rollback semantics when an empty caller
                    // origin table encounters an out-of-range callee origin.
                    let has_oob = value_origins
                        .iter()
                        .chain(cell_origins.iter())
                        .chain(op_origins.iter())
                        .any(|slot| matches!(slot, TemplateOrigin::OutOfBounds));
                    if has_oob {
                        return Err(InlineDecline::OriginInvalid);
                    }
                }
                *out_origins = TemplateOrigins::Table {
                    entries,
                    value_origins,
                    cell_origins,
                    op_origins,
                };
                Ok(())
            }
            (None, None) => {
                *out_origins = TemplateOrigins::SiteOnly;
                Ok(())
            }
            _ => Err(InlineDecline::OriginUnavailable),
        },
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
            let live_ids = collect_live_callee_origins(callee, body);
            let live_count = live_ids.len();
            if caller_orig_len.saturating_add(live_count) > 65536 {
                return Err(InlineDecline::OriginBudget);
            }
            if live_count == 0 {
                return remap_body_origin_ids(body, &[], caller_orig_len, call);
            }
            let merged = caller_ref.make_mut();
            merged.origins.reserve(live_count);
            let res: Res<()> = (|| {
                for &idx in &live_ids {
                    let mut origin: Origin = callee.origins[OriginId(idx)].clone();
                    remap_fields(&mut origin)?;
                    origin.inline_stack = origin
                        .inline_stack
                        .into_iter()
                        .map(|id| map_compacted_origin(id, &live_ids, caller_orig_len, call))
                        .collect::<Res<_>>()?;
                    if (call.0 as usize) < caller_orig_len {
                        origin.inline_stack.push(call);
                    }
                    merged.origins.push(origin);
                }
                remap_body_origin_ids(body, &live_ids, caller_orig_len, call)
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

#[cfg(test)]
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
    remap: &mut Remap<'_, '_, '_, '_, '_>,
) -> Res<Option<OriginTable>> {
    let Some(callee) = callee else {
        return Ok(None);
    };
    let mut origins = mires_object::index_vec::IndexVec::with_capacity(callee.origins.len());
    for origin in &callee.origins {
        let mut origin: Origin = origin.clone();
        remap_origin_fields(remap, &mut origin)?;
        origins.push(origin);
    }
    Ok(Some(OriginTable {
        origins,
        statements: Vec::new(),
        terminators: mires_object::index_vec::IndexVec::new(),
        locals: mires_object::index_vec::IndexVec::new(),
        item_path: callee.item_path,
        root: callee.root,
    }))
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

impl DeltaIdMapper<'_> {
    #[inline]
    fn str_changes(&self, id: StrId) -> Res<bool> {
        Ok(map_delta_str(id, self.base_strings, self.str_map)? != id)
    }

    #[inline]
    fn bytes_changes(&self, id: BytesId) -> Res<bool> {
        let idx = id.index();
        if idx < self.base_bytes {
            Ok(false)
        } else {
            let mapped = self
                .bytes_map
                .get(idx - self.base_bytes)
                .copied()
                .ok_or(InlineDecline::HostBoundary)?;
            Ok(mapped != id)
        }
    }

    #[inline]
    fn fact_changes(&self, id: SourceFactId) -> Res<bool> {
        let idx = id.index();
        if idx < self.base_facts {
            Ok(false)
        } else {
            let mapped = self
                .fact_map
                .get(idx - self.base_facts)
                .copied()
                .ok_or(InlineDecline::SourceInvalid)?;
            Ok(mapped != id)
        }
    }

    #[inline]
    fn sig_changes(&self, id: SigId) -> Res<bool> {
        let idx = id.index();
        if idx < self.base_sigs {
            Ok(false)
        } else {
            let mapped = self
                .sig_map
                .get(idx - self.base_sigs)
                .copied()
                .ok_or(InlineDecline::SignatureInvalid)?;
            Ok(mapped != id)
        }
    }
}

fn fields_need_delta_remap(fields: &[FieldDescriptor], m: &DeltaIdMapper<'_>) -> Res<bool> {
    for field in fields {
        if let FieldKey::Name(name) = field.key {
            if m.str_changes(name)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn type_desc_needs_delta_remap(desc: &TypeDescriptor, m: &DeltaIdMapper<'_>) -> Res<bool> {
    if let Some(name) = desc.name {
        // Validate bounds only; `existing.name` overwrites `ty.name` on existing descriptors.
        let _ = m.str_changes(name)?;
    }
    match &desc.kind {
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { name, fields, .. } | AdtKind::Union { name, fields, .. } => {
                if m.str_changes(*name)? || fields_need_delta_remap(fields.as_slice(), m)? {
                    return Ok(true);
                }
            }
            AdtKind::Enum {
                variants, tag_key, ..
            } => {
                for variant in variants {
                    if m.str_changes(variant.name)?
                        || fields_need_delta_remap(variant.fields.as_slice(), m)?
                    {
                        return Ok(true);
                    }
                }
                if let Some(key) = *tag_key {
                    if m.str_changes(key)? {
                        return Ok(true);
                    }
                }
            }
            AdtKind::Opaque => {}
        },
        TypeKind::FnDef { sig, instance, .. } => {
            if m.sig_changes(*sig)? {
                return Ok(true);
            }
            if let Some(item) = instance {
                if m.str_changes(item.link_name)? {
                    return Ok(true);
                }
            }
        }
        TypeKind::FnPtr { sig } => {
            if m.sig_changes(*sig)? {
                return Ok(true);
            }
        }
        TypeKind::Closure {
            fn_pointer_shim, ..
        } => {
            if let Some(item) = fn_pointer_shim {
                if m.str_changes(item.link_name)? {
                    return Ok(true);
                }
            }
        }
        TypeKind::Coroutine(coro) => {
            for saved in &coro.saved_locals {
                if m.str_changes(saved.key)? {
                    return Ok(true);
                }
            }
        }
        TypeKind::Opaque => return Err(InlineDecline::TypeOpaque),
        TypeKind::Tuple(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Pattern(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => {}
    }
    fields_need_delta_remap(desc.js.positional_fields(), m)
}

fn const_needs_delta_remap(value: &ConstTree, m: &DeltaIdMapper<'_>) -> Res<bool> {
    match value {
        ConstTree::Str(id) => m.str_changes(*id),
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for field in fields {
                if const_needs_delta_remap(field, m)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        ConstTree::Reference(inner) => const_needs_delta_remap(inner, m),
        ConstTree::Dyn { data, vtable, .. } => {
            Ok(const_needs_delta_remap(data, m)? || m.str_changes(*vtable)?)
        }
        ConstTree::Global { target, .. } => match target {
            GlobalReference::Function(item) => m.str_changes(item.link_name),
            GlobalReference::Static(target) => m.str_changes(target.link_name),
            GlobalReference::Type(_) => Ok(false),
        },
        ConstTree::StaticField { target, path } => {
            if m.str_changes(target.link_name)? {
                return Ok(true);
            }
            for step in path {
                if let StaticStep::Field(name) = step {
                    if m.str_changes(*name)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        ConstTree::StaticSlice { target, path, .. } => {
            if m.str_changes(target.link_name)? {
                return Ok(true);
            }
            for step in path {
                if let StaticStep::Field(name) = step {
                    if m.str_changes(*name)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => Ok(false),
    }
}

fn host_payload_needs_delta_remap(payload: &HostPayload, m: &DeltaIdMapper<'_>) -> Res<bool> {
    match payload {
        HostPayload::Extern(id) | HostPayload::Block(id) => m.bytes_changes(*id),
        HostPayload::Marker {
            section, helpers, ..
        } => {
            if m.str_changes(*section)? {
                return Ok(true);
            }
            for (name, direct) in helpers {
                if m.str_changes(*name)? || m.str_changes(direct.link_name)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        HostPayload::Map { marker } => m.str_changes(*marker),
    }
}

fn callee_needs_delta_remap(callee: &RCallee, m: &DeltaIdMapper<'_>) -> Res<bool> {
    match callee {
        RCallee::Direct { link_name, .. } => m.str_changes(*link_name),
        RCallee::Foreign { symbol, .. } => m.str_changes(*symbol),
        RCallee::Runtime { member, .. } => m.str_changes(*member),
        RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => Ok(false),
    }
}

fn func_needs_delta_remap(body: &Func, m: &DeltaIdMapper<'_>) -> Res<bool> {
    use crate::jir::origin::CallerLocation;
    for block in &body.blocks {
        for op in block.all_ops() {
            let needs = match &op.kind {
                OpKind::Const(value) => const_needs_delta_remap(value, m)?,
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::Direct(target) => m.str_changes(target.link_name)?,
                    DropGlue::None | DropGlue::Dynamic => false,
                },
                OpKind::Call {
                    callee,
                    track_caller,
                    semantic,
                    ..
                } => {
                    semantic
                        .host_payload()
                        .map_or(Ok(false), |p| host_payload_needs_delta_remap(p, m))?
                        || callee_needs_delta_remap(callee, m)?
                        || match *track_caller {
                            CallerLocation::Site(id) => m.fact_changes(id)?,
                            CallerLocation::None
                            | CallerLocation::NotTracked
                            | CallerLocation::Forward => false,
                        }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    track_caller,
                    ..
                } => {
                    m.str_changes(*name)?
                        || fallback
                            .as_ref()
                            .map_or(Ok(false), |item| m.str_changes(item.link_name))?
                        || match *track_caller {
                            CallerLocation::Site(id) => m.fact_changes(id)?,
                            CallerLocation::None
                            | CallerLocation::NotTracked
                            | CallerLocation::Forward => false,
                        }
                }
                OpKind::Assert { track_caller, .. } => match *track_caller {
                    CallerLocation::Site(id) => m.fact_changes(id)?,
                    CallerLocation::None | CallerLocation::NotTracked | CallerLocation::Forward => {
                        false
                    }
                },
                OpKind::Host { payload, .. } => host_payload_needs_delta_remap(payload, m)?,
                OpKind::VtableEq { vtable, .. } => m.str_changes(*vtable)?,
                OpKind::Aggregate { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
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
                | OpKind::StoreThrough { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => false,
            };
            if needs {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn origins_need_delta_remap(origins: &OriginTable, m: &DeltaIdMapper<'_>) -> Res<bool> {
    for origin in &origins.origins {
        if let Some(id) = origin.source {
            if m.fact_changes(id)? {
                return Ok(true);
            }
        }
        if let Some(id) = origin.local_name {
            if m.str_changes(id)? {
                return Ok(true);
            }
        }
        if let OriginKind::Generated(name) = origin.kind {
            if m.str_changes(name)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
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

/// Dense reachability counter for cross-universe types already verified in `already_verified`
/// (which is closed under transitive children), avoiding per-type `TypeTable` lookups and
/// `HashSet` churn on large (`> 4096`-type) provider universes.
struct VerifiedDenseSkip<'a> {
    source_graph: &'a SameUnivGraph,
    dense_scratch: &'a mut DenseScratch,
    cur_stamp: u32,
    visited: usize,
}

enum RemapTarget<'a, 'w, 'p, 'm> {
    Mut(&'p mut Interns),
    LazyPool {
        base: &'w Interns,
        owned: &'p mut Option<Interns>,
    },
    LazyScratch {
        scratch_pool: &'a UniverseScratchPool<'m>,
        caller_base_key: Option<InternsKey<'m>>,
        caller_base: &'w Interns,
        checked_out: &'p mut Option<CheckedOutUniverse<'a, 'm>>,
        mark: &'p mut Option<InternsCheckpoint>,
    },
}

impl RemapTarget<'_, '_, '_, '_> {
    #[inline]
    fn as_ref(&self) -> &Interns {
        match self {
            Self::Mut(t) => t,
            Self::LazyPool { base, owned } => owned.as_ref().unwrap_or(base),
            Self::LazyScratch {
                caller_base,
                checked_out,
                ..
            } => checked_out
                .as_ref()
                .map_or(caller_base, CheckedOutUniverse::interns),
        }
    }

    #[inline]
    fn interns_mut(&mut self) -> &mut Interns {
        match self {
            Self::Mut(t) => t,
            Self::LazyPool { base, owned } => owned.get_or_insert_with(|| (*base).clone()),
            Self::LazyScratch {
                scratch_pool,
                caller_base_key,
                caller_base,
                checked_out,
                mark,
            } => {
                let co = checked_out
                    .get_or_insert_with(|| scratch_pool.checkout(*caller_base_key, caller_base));
                if mark.is_none() {
                    **mark = Some(co.interns().checkpoint());
                }
                co.interns_mut()
            }
        }
    }

    #[inline]
    fn intern_str(&mut self, value: &str) -> StrId {
        match self {
            Self::Mut(t) => t.intern_str(value),
            Self::LazyPool { base, owned } if owned.is_none() => {
                if let Some(id) = base.strings.find(value) {
                    return id;
                }
                owned
                    .get_or_insert_with(|| (*base).clone())
                    .intern_str(value)
            }
            Self::LazyScratch {
                caller_base,
                checked_out,
                ..
            } if checked_out.is_none() => {
                if let Some(id) = caller_base.strings.find(value) {
                    return id;
                }
                self.interns_mut().intern_str(value)
            }
            _ => self.interns_mut().intern_str(value),
        }
    }

    #[inline]
    fn intern_bytes(&mut self, value: &[u8]) -> BytesId {
        match self {
            Self::Mut(t) => t.intern_bytes(value),
            Self::LazyPool { base, owned } if owned.is_none() => {
                if let Some(id) = base.bytes.find(value) {
                    return id;
                }
                owned
                    .get_or_insert_with(|| (*base).clone())
                    .intern_bytes(value)
            }
            Self::LazyScratch {
                caller_base,
                checked_out,
                ..
            } if checked_out.is_none() => {
                if let Some(id) = caller_base.bytes.find(value) {
                    return id;
                }
                self.interns_mut().intern_bytes(value)
            }
            _ => self.interns_mut().intern_bytes(value),
        }
    }

    #[inline]
    fn intern_source_fact(&mut self, fact: SourceFact) -> SourceFactId {
        match self {
            Self::Mut(t) => t.intern_source_fact(fact),
            Self::LazyPool { base, owned } if owned.is_none() => {
                if let Some(id) = base.source_facts.find(&fact) {
                    return id;
                }
                owned
                    .get_or_insert_with(|| (*base).clone())
                    .intern_source_fact(fact)
            }
            Self::LazyScratch {
                caller_base,
                checked_out,
                ..
            } if checked_out.is_none() => {
                if let Some(id) = caller_base.source_facts.find(&fact) {
                    return id;
                }
                self.interns_mut().intern_source_fact(fact)
            }
            _ => self.interns_mut().intern_source_fact(fact),
        }
    }

    #[inline]
    fn intern_sig(&mut self, sig: SigDescriptor) -> SigId {
        match self {
            Self::Mut(t) => t.intern_sig(sig),
            Self::LazyPool { base, owned } if owned.is_none() => {
                if let Some(id) = base.sigs.descriptors.find(&sig) {
                    return id;
                }
                owned.get_or_insert_with(|| (*base).clone()).intern_sig(sig)
            }
            Self::LazyScratch {
                caller_base,
                checked_out,
                ..
            } if checked_out.is_none() => {
                if let Some(id) = caller_base.sigs.descriptors.find(&sig) {
                    return id;
                }
                self.interns_mut().intern_sig(sig)
            }
            _ => self.interns_mut().intern_sig(sig),
        }
    }
}

struct RemapOptions<'t> {
    already_verified: Option<&'t HashSet<TypeId>>,
    base_already_verified: Option<&'t HashSet<TypeId>>,
    skip_verified: bool,
    same_base_delta: Option<&'t InternsDelta>,
    same_base_types: Option<SameBaseTypeSkip<'t>>,
    verified_dense: Option<VerifiedDenseSkip<'t>>,
}

struct RemapImportOutput {
    body: Func,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
    verified_ids: HashSet<TypeId>,
}

fn run_remap_import_in_place<'t, 'a, 'w, 'p, 'm>(
    source: InternsView<'t>,
    target: RemapTarget<'a, 'w, 'p, 'm>,
    origin_mode: OriginImportMode<'_, '_>,
    provider_origins: Option<&OriginTable>,
    body: &Func,
    opts: RemapOptions<'t>,
) -> Res<RemapImportOutput> {
    let mut remap = Remap::new(source, target, opts);
    let mut body = body.clone();
    remap_func(&mut remap, &mut body)?;
    remap.types()?;
    apply_origin_import_mode(origin_mode, provider_origins, &mut body, |origin| {
        remap_origin_fields(&mut remap, origin)
    })?;
    Ok(RemapImportOutput {
        body,
        new_types: std::mem::take(&mut remap.new_types),
        new_specialized_enum_reprs: std::mem::take(&mut remap.new_specialized_enum_reprs),
        new_export_schemas: std::mem::take(&mut remap.new_export_schemas),
        verified_ids: std::mem::take(&mut remap.seen),
    })
}

struct Remap<'t, 'a, 'w, 'p, 'm> {
    source: InternsView<'t>,
    target: RemapTarget<'a, 'w, 'p, 'm>,
    pending: Vec<TypeId>,
    seen: HashSet<TypeId>,
    already_verified: Option<&'t HashSet<TypeId>>,
    base_already_verified: Option<&'t HashSet<TypeId>>,
    skip_verified: bool,
    same_base_delta: Option<&'t InternsDelta>,
    same_base_types: Option<SameBaseTypeSkip<'t>>,
    verified_dense: Option<VerifiedDenseSkip<'t>>,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
    copied_location: bool,
    last_str: Option<(StrId, StrId)>,
    last_fact: Option<(SourceFactId, SourceFactId)>,
}

impl<'t, 'a, 'w, 'p, 'm> Remap<'t, 'a, 'w, 'p, 'm> {
    fn new(
        source: InternsView<'t>,
        target: RemapTarget<'a, 'w, 'p, 'm>,
        opts: RemapOptions<'t>,
    ) -> Self {
        Self {
            source,
            target,
            pending: Vec::new(),
            seen: HashSet::new(),
            already_verified: opts.already_verified,
            base_already_verified: opts.base_already_verified,
            skip_verified: opts.skip_verified,
            same_base_delta: opts.same_base_delta,
            same_base_types: opts.same_base_types,
            verified_dense: opts.verified_dense,
            new_types: Vec::new(),
            new_specialized_enum_reprs: Vec::new(),
            new_export_schemas: Vec::new(),
            copied_location: false,
            last_str: None,
            last_fact: None,
        }
    }

    #[inline]
    fn is_already_verified(&self, id: TypeId) -> bool {
        self.already_verified.is_some_and(|set| set.contains(&id))
            || self
                .base_already_verified
                .is_some_and(|set| set.contains(&id))
    }

    fn types(&mut self) -> Res<()> {
        while let Some(id) = self.pending.pop() {
            let total_seen = self.seen.len()
                + self
                    .same_base_types
                    .as_ref()
                    .map_or(0, |fast| fast.base_visited)
                + self.verified_dense.as_ref().map_or(0, |vd| vd.visited);
            if total_seen > 4096 {
                return Err(InlineDecline::TypeBudget);
            }
            if !self.skip_verified && self.is_already_verified(id) {
                if let Some(ty) = self.source.ty(id) {
                    let source = self.source;
                    for_each_type_child(source, ty, |child| self.need_type(child))?;
                    continue;
                }
            }
            let source = self.source;
            let source_ty = source.ty(id).ok_or(InlineDecline::TypeUnavailable)?;
            let source_spec = source.specialized_enum_repr(id);
            let target_ref = self.target.as_ref();
            let sentinel_ok =
                (!matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. }))
                    || !matches!(
                        (source.sentinel_none(), target_ref.types.sentinel_none()),
                        (Some(a), Some(b)) if a != b
                    ))
                    && (!matches!(source_spec, Some(SpecializedEnumRepr::ErrBox { .. }))
                        || !matches!(
                            (source.err_box_ctor(), target_ref.types.err_box_ctor()),
                            (Some(a), Some(b)) if a != b
                        ));
            if sentinel_ok
                && target_ref.ty(id).is_some_and(|existing| {
                    source_spec == target_ref.types.specialized_enum_repr(id)
                        && type_descriptor_matches_existing(source, target_ref, source_ty, existing)
                })
            {
                for_each_type_child(source, source_ty, |child| self.need_type(child))?;
                if let Some(schema) = source.export_schema(id) {
                    if self.target.as_ref().export_schema(id).is_some() {
                        validate_export_schema_strs(source, schema)?;
                    } else {
                        let remapped = remap_export_schema(self, schema)?;
                        self.new_export_schemas.push((id, remapped));
                    }
                }
                continue;
            }

            let mut ty = source_ty.clone();
            remap_type_descriptor(self, &mut ty)?;
            if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
                match (
                    self.source.sentinel_none(),
                    self.target.as_ref().types.sentinel_none(),
                ) {
                    (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                    _ => {}
                }
            }
            if matches!(source_spec, Some(SpecializedEnumRepr::ErrBox { .. })) {
                match (
                    self.source.err_box_ctor(),
                    self.target.as_ref().types.err_box_ctor(),
                ) {
                    (Some(a), Some(b)) if a != b => return Err(InlineDecline::TypeConflict),
                    _ => {}
                }
            }
            if let Some(existing) = self.target.as_ref().ty(id) {
                // Diagnostic type names may be absent in one producer. Every semantic and
                // representation field must agree under the same stable TypeId.
                ty.name = existing.name;
                if &ty != existing
                    || source_spec != self.target.as_ref().types.specialized_enum_repr(id)
                {
                    return Err(InlineDecline::TypeConflict);
                }
            } else {
                self.new_types.push(ty);
                if let Some(spec) = source_spec {
                    self.new_specialized_enum_reprs.push((id, spec));
                }
            }
            if let Some(schema) = self.source.export_schema(id) {
                if self.target.as_ref().export_schema(id).is_some() {
                    validate_export_schema_strs(self.source, schema)?;
                } else {
                    let remapped = remap_export_schema(self, schema)?;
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
        if let Some(vd) = self.verified_dense.as_mut() {
            if let SameUnivGraph::Dense { adj, is_bad, .. } = vd.source_graph {
                let cur = vd.cur_stamp;
                while let Some(u) = vd.dense_scratch.pending.pop() {
                    if self.seen.len() + vd.visited > 4096 {
                        return Err(InlineDecline::TypeBudget);
                    }
                    if is_bad[u as usize] {
                        let base = self.source.base_interns();
                        let desc = base
                            .types
                            .get_at(u as usize)
                            .expect("invariant: dense source graph index in bounds");
                        for_each_type_child(InternsView::Full(base), desc, |_| {})?;
                        return Err(InlineDecline::TypeUnavailable);
                    }
                    for &v in &adj[u as usize] {
                        if vd.dense_scratch.seen_stamp[v as usize] != cur {
                            vd.dense_scratch.seen_stamp[v as usize] = cur;
                            vd.visited += 1;
                            vd.dense_scratch.pending.push(v);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl IdRemapper for Remap<'_, '_, '_, '_, '_> {
    const REJECT_DISALLOWED_OPS: bool = true;

    fn map_str(&mut self, id: StrId) -> Res<StrId> {
        if let Some(delta) = self.same_base_delta {
            if id.index() < delta.base_strings {
                return Ok(id);
            }
        }
        if let Some((prev_in, prev_out)) = self.last_str {
            if prev_in == id {
                return Ok(prev_out);
            }
        }
        let value = self.source.str(id).ok_or(InlineDecline::StringInvalid)?;
        let mapped = self.target.intern_str(value);
        self.last_str = Some((id, mapped));
        Ok(mapped)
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
        if let Some((prev_in, prev_out)) = self.last_fact {
            if prev_in == id {
                return Ok(prev_out);
            }
        }
        let mut fact = self
            .source
            .source_fact(id)
            .ok_or(InlineDecline::SourceInvalid)?
            .clone();
        fact.file = self.map_str(fact.file)?;
        let mapped = self.target.intern_source_fact(fact);
        self.last_fact = Some((id, mapped));
        Ok(mapped)
    }

    fn need_location_type(&mut self) {
        if self.copied_location {
            return;
        }
        self.copied_location = true;
        for id in self.source.location_type_ids() {
            if self.target.as_ref().ty(id).is_none() {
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
        if self.is_already_verified(id) {
            if self.skip_verified {
                return;
            }
            if let Some(vd) = self.verified_dense.as_mut() {
                if let SameUnivGraph::Dense { id_to_idx, .. } = vd.source_graph {
                    if let Some(&idx) = id_to_idx.get(&id) {
                        if vd.dense_scratch.seen_stamp[idx as usize] != vd.cur_stamp {
                            vd.dense_scratch.seen_stamp[idx as usize] = vd.cur_stamp;
                            vd.visited += 1;
                            vd.dense_scratch.pending.push(idx);
                        }
                        return;
                    }
                }
            }
        }
        if self.seen.insert(id) {
            self.pending.push(id);
        }
    }
}

#[inline]
fn strs_match(source: InternsView<'_>, target: &Interns, a: StrId, b: StrId) -> bool {
    matches!((source.str(a), target.str(b)), (Some(sa), Some(sb)) if sa == sb)
}

#[inline]
fn opt_strs_match(
    source: InternsView<'_>,
    target: &Interns,
    a: Option<StrId>,
    b: Option<StrId>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(sa), Some(sb)) => strs_match(source, target, sa, sb),
        _ => false,
    }
}

#[inline]
fn direct_items_match(
    source: InternsView<'_>,
    target: &Interns,
    a: &DirectItemRef,
    b: &DirectItemRef,
) -> bool {
    a.item == b.item && strs_match(source, target, a.link_name, b.link_name)
}

#[inline]
fn opt_direct_items_match(
    source: InternsView<'_>,
    target: &Interns,
    a: Option<&DirectItemRef>,
    b: Option<&DirectItemRef>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(da), Some(db)) => direct_items_match(source, target, da, db),
        _ => false,
    }
}

fn fields_match(
    source: InternsView<'_>,
    target: &Interns,
    a: &[FieldDescriptor],
    b: &[FieldDescriptor],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(fa, fb)| {
            let FieldDescriptor { key, ty, offset } = fa;
            *ty == fb.ty
                && *offset == fb.offset
                && match (*key, fb.key) {
                    (FieldKey::Name(na), FieldKey::Name(nb)) => strs_match(source, target, na, nb),
                    (FieldKey::Index(ia), FieldKey::Index(ib)) => ia == ib,
                    (FieldKey::Transparent, FieldKey::Transparent) => true,
                    _ => false,
                }
        })
}

fn variants_match(
    source: InternsView<'_>,
    target: &Interns,
    a: &[VariantDescriptor],
    b: &[VariantDescriptor],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(va, vb)| {
            let VariantDescriptor {
                name,
                fields,
                logical_discr,
            } = va;
            *logical_discr == vb.logical_discr
                && strs_match(source, target, *name, vb.name)
                && fields_match(source, target, fields.as_slice(), vb.fields.as_slice())
        })
}

fn sigs_match(source: InternsView<'_>, target: &Interns, a: SigId, b: SigId) -> bool {
    let (Some(sa), Some(sb)) = (source.sig(a), target.sig(b)) else {
        return false;
    };
    let SigDescriptor {
        inputs,
        output,
        abi,
        track_caller,
        unwind,
    } = sa;
    inputs == &sb.inputs
        && *output == sb.output
        && *track_caller == sb.track_caller
        && *unwind == sb.unwind
        && match (*abi, sb.abi) {
            (SigAbi::Rust, SigAbi::Rust) | (SigAbi::C, SigAbi::C) => true,
            (SigAbi::RustCall { spread_arity: x }, SigAbi::RustCall { spread_arity: y }) => x == y,
            (SigAbi::Other(x), SigAbi::Other(y)) => strs_match(source, target, x, y),
            _ => false,
        }
}

fn coroutines_match(
    source: InternsView<'_>,
    target: &Interns,
    a: &CoroutineDesc,
    b: &CoroutineDesc,
) -> bool {
    let CoroutineDesc {
        def,
        upvars,
        saved_locals,
        states,
    } = a;
    *def == b.def
        && upvars == &b.upvars
        && states == &b.states
        && saved_locals.len() == b.saved_locals.len()
        && saved_locals
            .iter()
            .zip(b.saved_locals.iter())
            .all(|(sa, sb)| sa.ty == sb.ty && strs_match(source, target, sa.key, sb.key))
}

fn adt_kinds_match(source: InternsView<'_>, target: &Interns, a: &AdtKind, b: &AdtKind) -> bool {
    match (a, b) {
        (
            AdtKind::Struct {
                name: na,
                fields: fa,
                meta: ma,
            },
            AdtKind::Struct {
                name: nb,
                fields: fb,
                meta: mb,
            },
        ) => {
            ma == mb
                && strs_match(source, target, *na, *nb)
                && fields_match(source, target, fa.as_slice(), fb.as_slice())
        }
        (
            AdtKind::Union {
                name: na,
                fields: fa,
                opaque: oa,
            },
            AdtKind::Union {
                name: nb,
                fields: fb,
                opaque: ob,
            },
        ) => {
            oa == ob
                && strs_match(source, target, *na, *nb)
                && fields_match(source, target, fa.as_slice(), fb.as_slice())
        }
        (
            AdtKind::Enum {
                variants: va,
                tag_layout: ta,
                result_ok_variant: ra,
                tag_key: ka,
                meta: ma,
            },
            AdtKind::Enum {
                variants: vb,
                tag_layout: tb,
                result_ok_variant: rb,
                tag_key: kb,
                meta: mb,
            },
        ) => {
            ta == tb
                && ra == rb
                && ma == mb
                && opt_strs_match(source, target, *ka, *kb)
                && variants_match(source, target, va.as_slice(), vb.as_slice())
        }
        (AdtKind::Opaque, AdtKind::Opaque) => true,
        _ => false,
    }
}

fn type_kinds_match(source: InternsView<'_>, target: &Interns, a: &TypeKind, b: &TypeKind) -> bool {
    match (a, b) {
        (TypeKind::Bool, TypeKind::Bool)
        | (TypeKind::Char, TypeKind::Char)
        | (TypeKind::Str, TypeKind::Str)
        | (TypeKind::Never, TypeKind::Never) => true,
        (
            TypeKind::Integer {
                signed: s1,
                width: w1,
            },
            TypeKind::Integer {
                signed: s2,
                width: w2,
            },
        ) => s1 == s2 && w1 == w2,
        (TypeKind::Float(f1), TypeKind::Float(f2)) => f1 == f2,
        (TypeKind::Tuple(t1), TypeKind::Tuple(t2)) => t1 == t2,
        (
            TypeKind::Array {
                element: e1,
                length: l1,
            },
            TypeKind::Array {
                element: e2,
                length: l2,
            },
        ) => e1 == e2 && l1 == l2,
        (TypeKind::Slice(e1), TypeKind::Slice(e2))
        | (TypeKind::Pattern(e1), TypeKind::Pattern(e2)) => e1 == e2,
        (
            TypeKind::Reference {
                pointee: p1,
                mutable: m1,
            },
            TypeKind::Reference {
                pointee: p2,
                mutable: m2,
            },
        )
        | (
            TypeKind::RawPointer {
                pointee: p1,
                mutable: m1,
            },
            TypeKind::RawPointer {
                pointee: p2,
                mutable: m2,
            },
        ) => p1 == p2 && m1 == m2,
        (
            TypeKind::Adt {
                def: d1,
                args: a1,
                abi: abi1,
                boundary: b1,
                kind: k1,
            },
            TypeKind::Adt {
                def: d2,
                args: a2,
                abi: abi2,
                boundary: b2,
                kind: k2,
            },
        ) => {
            d1 == d2
                && a1 == a2
                && abi1 == abi2
                && b1 == b2
                && adt_kinds_match(source, target, k1, k2)
        }
        (TypeKind::Opaque, _) => false,
        (
            TypeKind::FnDef {
                def: d1,
                sig: s1,
                instance: i1,
            },
            TypeKind::FnDef {
                def: d2,
                sig: s2,
                instance: i2,
            },
        ) => {
            d1 == d2
                && sigs_match(source, target, *s1, *s2)
                && opt_direct_items_match(source, target, i1.as_ref(), i2.as_ref())
        }
        (TypeKind::FnPtr { sig: s1 }, TypeKind::FnPtr { sig: s2 }) => {
            sigs_match(source, target, *s1, *s2)
        }
        (
            TypeKind::Dynamic {
                principal: p1,
                auto: a1,
            },
            TypeKind::Dynamic {
                principal: p2,
                auto: a2,
            },
        ) => p1 == p2 && a1 == a2,
        (
            TypeKind::Closure {
                def: d1,
                upvars: u1,
                fn_pointer_shim: f1,
            },
            TypeKind::Closure {
                def: d2,
                upvars: u2,
                fn_pointer_shim: f2,
            },
        ) => {
            d1 == d2 && u1 == u2 && opt_direct_items_match(source, target, f1.as_ref(), f2.as_ref())
        }
        (TypeKind::Coroutine(c1), TypeKind::Coroutine(c2)) => {
            coroutines_match(source, target, c1, c2)
        }
        (
            TypeKind::CoroutineClosure {
                def: d1,
                upvars: u1,
            },
            TypeKind::CoroutineClosure {
                def: d2,
                upvars: u2,
            },
        ) => d1 == d2 && u1 == u2,
        (TypeKind::Foreign(d1), TypeKind::Foreign(d2)) => d1 == d2,
        _ => false,
    }
}

fn js_shapes_match(source: InternsView<'_>, target: &Interns, a: &JsShape, b: &JsShape) -> bool {
    match (a, b) {
        (JsShape::Plain, JsShape::Plain) => true,
        (JsShape::Int(ia), JsShape::Int(ib)) => ia == ib,
        (JsShape::Pointer(pa), JsShape::Pointer(pb)) => pa == pb,
        (JsShape::Enum(ea), JsShape::Enum(eb)) => ea == eb,
        (JsShape::UnsizedTail(ta), JsShape::UnsizedTail(tb)) => ta == tb,
        (JsShape::PositionalFields(fa), JsShape::PositionalFields(fb))
        | (JsShape::Coroutine { upvar_fields: fa }, JsShape::Coroutine { upvar_fields: fb }) => {
            fields_match(source, target, fa.as_slice(), fb.as_slice())
        }
        _ => false,
    }
}

fn js_facts_match(source: InternsView<'_>, target: &Interns, a: &JsFacts, b: &JsFacts) -> bool {
    let JsFacts {
        is_indirect,
        needs_clone,
        crosses_transparent_union,
        transparent,
        peeled,
        byte_element,
        shape,
        is_freeze,
    } = a;
    *is_indirect == b.is_indirect
        && *needs_clone == b.needs_clone
        && *crosses_transparent_union == b.crosses_transparent_union
        && *transparent == b.transparent
        && *peeled == b.peeled
        && *byte_element == b.byte_element
        && *is_freeze == b.is_freeze
        && js_shapes_match(source, target, shape, &b.shape)
}

/// Zero-allocation read-only structural equivalence check between `source_ty` (in `source`) and
/// `existing` (already present in `target`), ignoring diagnostic `name` (validating that any
/// present `source_ty.name` resolves to a valid string). Any mismatch or invalid reference returns
/// `false` so the caller falls back to the clone+remap path with exact decline diagnostics.
fn type_descriptor_matches_existing(
    source: InternsView<'_>,
    target: &Interns,
    source_ty: &TypeDescriptor,
    existing: &TypeDescriptor,
) -> bool {
    let TypeDescriptor {
        id,
        name,
        kind,
        layout,
        js,
    } = source_ty;
    *id == existing.id
        && *layout == existing.layout
        && name.is_none_or(|s| source.str(s).is_some())
        && js_facts_match(source, target, js, &existing.js)
        && type_kinds_match(source, target, kind, &existing.kind)
}

fn validate_export_schema_strs(source: InternsView<'_>, schema: &ExportSchema) -> Res<()> {
    for &(_, name) in schema.variant_names() {
        if source.str(name).is_none() {
            return Err(InlineDecline::StringInvalid);
        }
    }
    for &(_, _, policy) in schema.fields() {
        match policy {
            ExportFieldPolicy::Omit { default_fn } => {
                if let Some(d) = default_fn {
                    if source.str(d.link_name).is_none() {
                        return Err(InlineDecline::StringInvalid);
                    }
                }
            }
            ExportFieldPolicy::Wire {
                rename, default, ..
            } => {
                if let Some(s) = rename {
                    if source.str(s).is_none() {
                        return Err(InlineDecline::StringInvalid);
                    }
                }
                if let ExportFieldDefault::Default(Some(d)) = default {
                    if source.str(d.link_name).is_none() {
                        return Err(InlineDecline::StringInvalid);
                    }
                }
            }
        }
    }
    Ok(())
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
        ThrowingOpMut::NativeVec(op) => {
            op.for_each_type(|ty| m.need_type(ty));
        }
        ThrowingOpMut::SoaVec(op) => {
            op.for_each_type(|ty| m.need_type(ty));
        }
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
                            OpKind::VtableEq { vtable, .. } => {
                                *vtable = m.map_str(*vtable)?;
                            }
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
                            OpKind::NativeMap(op) => {
                                m.need_type(op.meta.map_ty);
                                m.need_type(op.meta.key_ty);
                                if let Some(v) = op.meta.val_ty() {
                                    m.need_type(v);
                                }
                            }
                            OpKind::NativeRc(op) => {
                                op.for_each_type(|ty| m.need_type(ty));
                            }
                            OpKind::NativeVec(op) => {
                                op.for_each_type(|ty| m.need_type(ty));
                            }
                            OpKind::SoaVec(op) => {
                                op.for_each_type(|ty| m.need_type(ty));
                            }
                            OpKind::SpillRead(_) | OpKind::SpillWrite { .. }
                                if M::REJECT_DISALLOWED_OPS =>
                            {
                                return Err(InlineDecline::CarrierBoundary);
                            }
                            OpKind::SpillRead(_)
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
        remap_fields(m, variant.fields.as_mut_slice())?;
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
                AdtKind::Struct { name, fields, .. } | AdtKind::Union { name, fields, .. } => {
                    *name = m.map_str(*name)?;
                    remap_fields(m, fields.as_mut_slice())?;
                }
                AdtKind::Enum {
                    variants, tag_key, ..
                } => {
                    remap_variants(m, variants.as_mut_slice())?;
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
    for field in [ty.js.transparent, ty.js.unsized_tail()]
        .into_iter()
        .flatten()
    {
        m.need_type(field.ty);
    }
    if let Some(fields) = ty.js.positional_fields_mut() {
        remap_fields(m, fields.as_mut_slice())?;
    }
    Ok(())
}

fn remap_export_schema<M: IdRemapper>(m: &mut M, schema: &ExportSchema) -> Res<ExportSchema> {
    let variant_names = schema
        .variant_names()
        .iter()
        .map(|&(v_idx, name)| Ok((v_idx, m.map_str(name)?)))
        .collect::<Res<Vec<_>>>()?;
    let fields = schema
        .fields()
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
    ExportSchema::try_new(variant_names, fields).map_err(|_| InlineDecline::TypeConflict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        EnumMeta, EnumTagLayout, FieldIdx, IntWidth, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, VariantIdx,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::object::Header;

    fn compatible_header() -> Header {
        Header {
            jir_schema: mires_object::jir::JIR_SCHEMA,
            rustc_version_hash: 1,
            data_layout: String::new(),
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
            js: JsFacts::plain(ty),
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
        let fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(f_name),
            ty: field_ty,
            offset: 0,
        }]);
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: v_name,
                        fields,
                        logical_discr: 0,
                    }]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(ty)
            },
        });
        interns.intern_export_schema(
            ty,
            ExportSchema::try_new(
                vec![(VariantIdx(0), js_v)],
                vec![(
                    VariantIdx(0),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(js_f),
                        default: ExportFieldDefault::Default(Some(default_fn)),
                        skip_if_none: false,
                    },
                )],
            )
            .expect("valid test export schema"),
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
            js: JsFacts::plain(opaque_ty),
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
                Some(InternsKey::of(provider_meta.universe)),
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
        let v_id = remapped
            .variant_name(VariantIdx(0))
            .expect("variant 0 renamed");
        assert_eq!(finalized.str(v_id), Some("resize-view"));
        let field = remapped
            .field(VariantIdx(0), FieldIdx(0))
            .expect("field (0, 0) schema");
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
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(0),
                some_field: FieldIdx(0),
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
                caller_base_key: Some(InternsKey::of(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
                base_cross_verified: None,
                caller_base_graph: None,
                last_source_graph: None,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&prov_meta),
                    Some(InternsKey::of(prov_meta.universe)),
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
                caller_base_key: Some(InternsKey::of(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out2,
                cross_verified: &mut cross_verified2,
                base_cross_verified: None,
                caller_base_graph: None,
                last_source_graph: None,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&base_meta),
                    Some(InternsKey::of(base_meta.universe)),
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
            .insert(InternsKey::of(base_meta.universe), pad_interns);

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
            js: JsFacts::plain(prov_extra_ty),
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
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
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
                caller_base_key: Some(InternsKey::of(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
                base_cross_verified: None,
                caller_base_graph: None,
                last_source_graph: None,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (f, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&prov_meta),
                    Some(InternsKey::of(prov_meta.universe)),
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
            .insert(InternsKey::of(base_meta.universe), padded);

        // Also test TypeConflict rollback: pre-populate a conflicting descriptor for `prov_extra_ty`.
        let mut conflict_pool = InternsPool::new();
        let mut conflict_interns = base.clone();
        conflict_interns.intern_type(TypeDescriptor {
            id: prov_extra_ty,
            name: None,
            kind: TypeKind::Char, // conflicts with TypeKind::Bool
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(prov_extra_ty),
        });
        let snapshot_before = conflict_interns.clone();
        conflict_pool
            .universes
            .insert(InternsKey::of(base_meta.universe), conflict_interns);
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
                js: JsFacts::plain(TypeId(i)),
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
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(extra_ty)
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
                caller_base_key: Some(InternsKey::of(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
                base_cross_verified: None,
                caller_base_graph: None,
                last_source_graph: None,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (imported, cross) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&base_meta),
                    Some(InternsKey::of(base_meta.universe)),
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
                Some(InternsKey::of(prov_meta.universe)),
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

    #[test]
    fn lazy_scratch_checkout_skips_clone_on_matching_cross_universe_and_populates_base_verified() {
        let mut base = Interns::new();
        let _pad = base.intern_str("base_only_padding");
        let base_u32 = mk_u32(&mut base, 10);
        let (base_enum, _) = mk_enum_with_schema(&mut base, 20, base_u32);
        let _base_intr = base.intern_str("shared_intr");
        let base_file = base.intern_str("shared.rs");
        let _base_fact = base.intern_source_fact(SourceFact {
            file: base_file,
            line: 7,
            col: 3,
        });

        // Distinct provider universe containing the exact same semantic type/schema/string/fact
        // under shifted StrId / SourceFactId indices.
        let mut prov = Interns::new();
        let prov_u32 = mk_u32(&mut prov, 10);
        let (prov_enum, _) = mk_enum_with_schema(&mut prov, 20, prov_u32);
        let prov_intr = prov.intern_str("shared_intr");
        let prov_file = prov.intern_str("shared.rs");
        let prov_fact = prov.intern_source_fact(SourceFact {
            file: prov_file,
            line: 7,
            col: 3,
        });

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![prov_enum],
                result: prov_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = fb.param(prov_enum, OriginId(0));
        let out = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: prov_intr,
                types: vec![prov_u32],
                fallback: None,
                args: vec![p],
                track_caller: crate::jir::origin::CallerLocation::Site(prov_fact),
            },
            prov_u32,
            OriginId(0),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let prov_body = fb.finish();

        let header = compatible_header();
        let base_meta = Metadata {
            universe: &base,
            interns: Cow::Borrowed(&base),
            origins: None,
            header: Some(&header),
            summary: None,
        };
        let prov_meta = Metadata {
            universe: &prov,
            interns: Cow::Borrowed(&prov),
            origins: None,
            header: Some(&header),
            summary: None,
        };

        // Pre-build a conflicting provider descriptor for `TypeId(10)` so it outlives the shared
        // caches below and can verify that read-only match falls back and rejects `TypeConflict`.
        let mut conflict_prov = Interns::new();
        let conflict_ty = TypeId(10);
        conflict_prov.intern_type(TypeDescriptor {
            id: conflict_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(conflict_ty),
        });
        let mut fb2 = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![conflict_ty],
                result: conflict_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p2 = fb2.param(conflict_ty, OriginId(0));
        fb2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p2)));
        let conflict_body = fb2.finish();
        let conflict_meta = Metadata {
            universe: &conflict_prov,
            interns: Cow::Borrowed(&conflict_prov),
            origins: None,
            header: Some(&header),
            summary: None,
        };

        let scratch_pool = UniverseScratchPool::new(1);
        let graph_cache = SameUnivGraphCache::default();
        let empty_overrides = BTreeMap::new();
        let mut dense_scratch = DenseScratch::default();
        let mut checked_out = None;
        let mut cross_verified = BTreeMap::new();
        let mut base_cross_verified = BTreeMap::new();
        {
            let mut backend = ScratchBackend {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratch: &mut dense_scratch,
                caller_base_key: Some(InternsKey::of(&base)),
                caller_base: &base,
                universe_overrides: &empty_overrides,
                checked_out: &mut checked_out,
                cross_verified: &mut cross_verified,
                base_cross_verified: Some(&mut base_cross_verified),
                caller_base_graph: None,
                last_source_graph: None,
            };
            let mut caller_work = WorkMeta::from_metadata(&base_meta);
            let (imported, used_scratch) = backend
                .import_in_place(
                    &mut caller_work,
                    MetaRef::from_metadata(&prov_meta),
                    Some(InternsKey::of(prov_meta.universe)),
                    None,
                    &prov_body,
                    OriginId(0),
                )
                .expect("matching cross-universe import succeeds");
            assert!(
                !used_scratch && backend.checked_out.is_none(),
                "matching cross-universe import must not check out or clone scratch Interns"
            );
            imported
                .verify(&base.types)
                .expect("imported body verifies directly against immutable caller_base");
            let key = (InternsKey::of(&prov), TypeTableLen::of(&prov));
            let verified = base_cross_verified
                .get(&key)
                .expect("base_cross_verified populated");
            assert!(verified.contains(&base_enum) && verified.contains(&base_u32));
        }

        let mut backend = ScratchBackend {
            scratch_pool: &scratch_pool,
            graph_cache: &graph_cache,
            dense_scratch: &mut dense_scratch,
            caller_base_key: Some(InternsKey::of(&base)),
            caller_base: &base,
            universe_overrides: &empty_overrides,
            checked_out: &mut checked_out,
            cross_verified: &mut cross_verified,
            base_cross_verified: Some(&mut base_cross_verified),
            caller_base_graph: None,
            last_source_graph: None,
        };
        let mut caller_work = WorkMeta::from_metadata(&base_meta);
        let err = backend
            .import_in_place(
                &mut caller_work,
                MetaRef::from_metadata(&conflict_meta),
                Some(InternsKey::of(conflict_meta.universe)),
                None,
                &conflict_body,
                OriginId(0),
            )
            .expect_err("type conflict must be rejected");
        assert_eq!(err, InlineDecline::TypeConflict);
        assert!(backend.checked_out.is_none());
    }

    #[test]
    fn prepared_callee_template_matches_direct_import_across_sites() {
        let mut caller_interns = Interns::new();
        let caller_file = caller_interns.intern_str("caller.rs");
        let _caller_u32 = mk_u32(&mut caller_interns, 1);
        let caller_fact = caller_interns.intern_source_fact(SourceFact {
            file: caller_file,
            line: 10,
            col: 1,
        });
        let mut caller_origs = IndexVec::new();
        caller_origs.push(Origin {
            source: Some(caller_fact),
            inline_stack: Vec::new(),
            local_name: None,
            kind: OriginKind::Statement,
        });
        caller_origs.push(Origin {
            source: Some(caller_fact),
            inline_stack: Vec::new(),
            local_name: None,
            kind: OriginKind::Statement,
        });
        let caller_origin_table = OriginTable {
            origins: caller_origs,
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: caller_file,
            root: Some(caller_fact),
        };

        let mut prov_interns = Interns::new();
        let prov_file = prov_interns.intern_str("prov.rs");
        let prov_local = prov_interns.intern_str("x");
        let prov_u32 = mk_u32(&mut prov_interns, 1);
        let prov_fact = prov_interns.intern_source_fact(SourceFact {
            file: prov_file,
            line: 55,
            col: 4,
        });
        let mut prov_origs = IndexVec::new();
        prov_origs.push(Origin {
            source: Some(prov_fact),
            inline_stack: Vec::new(),
            local_name: None,
            kind: OriginKind::Statement,
        });
        prov_origs.push(Origin {
            source: Some(prov_fact),
            inline_stack: vec![OriginId(0)],
            local_name: Some(prov_local),
            kind: OriginKind::Statement,
        });
        let prov_origin_table = OriginTable {
            origins: prov_origs,
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: prov_file,
            root: Some(prov_fact),
        };

        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 77,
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
        let p = fb.param(prov_u32, OriginId(1));
        let c = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Copy(p),
            prov_u32,
            OriginId(u32::MAX),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        let prov_body = fb.finish();

        let header = compatible_header();
        let caller_meta = Metadata {
            universe: &caller_interns,
            interns: Cow::Borrowed(&caller_interns),
            origins: Some(Cow::Borrowed(&caller_origin_table)),
            header: Some(&header),
            summary: None,
        };
        let prov_meta = Metadata {
            universe: &prov_interns,
            interns: Cow::Borrowed(&prov_interns),
            origins: Some(Cow::Borrowed(&prov_origin_table)),
            header: Some(&header),
            summary: None,
        };

        // Direct two-site import via `InternsPool`.
        let mut direct_pool = InternsPool::new();
        let mut direct_work = WorkMeta::from_metadata(&caller_meta);
        let (d0, dc0) = direct_pool
            .import_into_in_place(
                &mut direct_work,
                MetaRef::from_metadata(&prov_meta),
                Some(InternsKey::of(prov_meta.universe)),
                &prov_body,
                OriginId(0),
            )
            .expect("direct site 0");
        let (d1, dc1) = direct_pool
            .import_into_in_place(
                &mut direct_work,
                MetaRef::from_metadata(&prov_meta),
                Some(InternsKey::of(prov_meta.universe)),
                &prov_body,
                OriginId(1),
            )
            .expect("direct site 1");

        // Template import once + instantiate at both sites via `InternsPool`.
        let mut tpl_pool = InternsPool::new();
        let mut tpl_work = WorkMeta::from_metadata(&caller_meta);
        let tpl = tpl_pool
            .import_template(
                &mut tpl_work,
                MetaRef::from_metadata(&prov_meta),
                Some(InternsKey::of(prov_meta.universe)),
                &prov_body,
            )
            .expect("template import");
        let (t0, tc0) = tpl
            .instantiate(&mut tpl_work, OriginId(0))
            .expect("tpl site 0");
        let (t1, tc1) = tpl
            .instantiate(&mut tpl_work, OriginId(1))
            .expect("tpl site 1");

        assert_eq!((t0, tc0), (d0, dc0));
        assert_eq!((t1, tc1), (d1, dc1));
        assert_eq!(tpl_work.origins.as_deref(), direct_work.origins.as_deref());
        assert_eq!(
            tpl_pool.interns_of(&caller_meta),
            direct_pool.interns_of(&caller_meta)
        );
    }

    #[test]
    fn template_func_distinguishes_invalid_and_oob_origins_without_sentinel_collision() {
        let mut interns = Interns::new();
        let file = interns.intern_str("tpl_origins.rs");
        let u32_ty = mk_u32(&mut interns, 1);
        let fact = interns.intern_source_fact(SourceFact {
            file,
            line: 10,
            col: 1,
        });
        let empty_origins = OriginTable {
            origins: IndexVec::new(),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: file,
            root: Some(fact),
        };
        let mut non_empty_origs = IndexVec::new();
        non_empty_origs.push(Origin {
            source: Some(fact),
            inline_stack: Vec::new(),
            local_name: None,
            kind: OriginKind::Statement,
        });
        let non_empty_origins = OriginTable {
            origins: non_empty_origs,
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: file,
            root: Some(fact),
        };

        // Callee contains both `OriginId(u32::MAX - 1)` (previously the OOB sentinel!) and
        // `OriginId(u32::MAX)` (Invalid).
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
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
        let p = fb.param(u32_ty, OriginId(u32::MAX));
        let c = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Copy(p),
            u32_ty,
            OriginId(u32::MAX - 1),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        let callee_body = fb.finish();

        let header = compatible_header();
        let empty_meta = Metadata {
            universe: &interns,
            interns: Cow::Borrowed(&interns),
            origins: Some(Cow::Borrowed(&empty_origins)),
            header: Some(&header),
            summary: None,
        };
        let non_empty_meta = Metadata {
            universe: &interns,
            interns: Cow::Borrowed(&interns),
            origins: Some(Cow::Borrowed(&non_empty_origins)),
            header: Some(&header),
            summary: None,
        };

        // Empty caller origin table rejects OOB `OriginId(u32::MAX - 1)` fail-fast during import.
        let mut pool = InternsPool::new();
        let mut empty_work = WorkMeta::from_metadata(&empty_meta);
        assert_eq!(
            pool.import_template(
                &mut empty_work,
                MetaRef::from_metadata(&empty_meta),
                Some(InternsKey::of(empty_meta.universe)),
                &callee_body,
            )
            .err(),
            Some(InlineDecline::OriginInvalid)
        );

        // Non-empty caller origin table maps both `Invalid` and `OutOfBounds` to the call-site
        // origin without sentinel corruption.
        let mut non_empty_work = WorkMeta::from_metadata(&non_empty_meta);
        let tpl = pool
            .import_template(
                &mut non_empty_work,
                MetaRef::from_metadata(&empty_meta),
                Some(InternsKey::of(empty_meta.universe)),
                &callee_body,
            )
            .expect("template import into non-empty caller succeeds");
        let (inst, cross) = tpl
            .instantiate(&mut non_empty_work, OriginId(0))
            .expect("instantiate ok");
        assert!(!cross);
        assert_eq!(inst.values[p].origin, OriginId(0));
        assert_eq!(
            inst.blocks[FuncBuilder::ENTRY].plain_ops[0].origin,
            OriginId(0)
        );
    }
}
