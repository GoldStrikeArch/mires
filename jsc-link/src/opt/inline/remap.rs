//! Imports a callee's metadata without changing the provider or caller on failure.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::jir::interns::{BytesId, Interns, SigId, StrId};
use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFactId};
use crate::jir::repr::{Func, OpKind, OpMut, Proj, RCallee, RTerm, ThrowingOpMut};
use crate::jir::semantic::{
    ConstTree, DirectItemRef, DropGlue, GlobalReference, HostPayload, StaticStep,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{
    AdtKind, ExportFieldDefault, ExportFieldPolicy, ExportSchema, FieldDescriptor, FieldKey,
    SigAbi, SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
};
use rcgjs_object::object::Header;

use super::InlineDecline;

type Res<T> = Result<T, InlineDecline>;

/// Opaque identity of one object's `Interns` universe (pointer-backed).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct UniverseKey(usize);

impl UniverseKey {
    pub(crate) fn of_meta(meta: &Metadata<'_>) -> Self {
        Self(std::ptr::from_ref(meta.universe) as usize)
    }

    fn of_interns(interns: &Interns) -> Self {
        Self(std::ptr::from_ref(interns) as usize)
    }

    pub(crate) const fn as_raw(self) -> usize {
        self.0
    }
}

/// Snapshot of a `TypeTable`'s descriptor count used to invalidate reachability/remap caches
/// whenever cross-universe interning appends new descriptors.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct TypeTableLen(usize);

impl TypeTableLen {
    fn of(interns: &Interns) -> Self {
        Self(interns.types.descriptors().len())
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
        match (self.header, provider.header) {
            (Some(a), Some(b)) => {
                a.jir_schema == b.jir_schema
                    && a.rustc_version_hash == b.rustc_version_hash
                    && a.data_layout == b.data_layout
                    && a.emit_args == b.emit_args
            }
            (None, None) => std::ptr::eq(self.universe, provider.universe),
            _ => false,
        }
    }
}

/// A cross-universe callee body and origin table whose `Interns` references have already been
/// remapped into a caller universe so parallel workers can splice sites with `&InternsPool`.
pub(crate) struct PreImportedCallee {
    pub func: Func,
    pub origins: Option<OriginTable>,
}

/// Pre-indexed per-universe type reachability / validity cache for [`validate_same_universe`].
///
/// Keyed by `(interns_ptr, descriptor_count)` so any cross-universe growth automatically
/// invalidates stale entries. For universes with `<= 4096` types (where `TypeBudget` is
/// impossible for valid types), same-universe validation reduces from a full O(|TypeGraph|)
/// traversal per callee to an O(|body|) direct-type check; for larger universes, it traverses a
/// dense `u32` adjacency list with a reusable stamp array instead of allocating a `BTreeSet`.
enum SameUnivIndex {
    UnderBudget {
        present: HashSet<TypeId>,
        bad: HashSet<TypeId>,
    },
    Dense {
        id_to_idx: HashMap<TypeId, u32>,
        adj: Vec<Vec<u32>>,
        is_bad: Vec<bool>,
        seen_stamp: Vec<u32>,
        stamp: u32,
        pending: Vec<u32>,
    },
}

impl SameUnivIndex {
    fn build(interns: &Interns) -> Self {
        let descs = interns.types.descriptors();
        let n = descs.len();
        let mut id_to_idx: HashMap<TypeId, u32> = HashMap::with_capacity(n);
        for (i, desc) in descs.iter().enumerate() {
            id_to_idx.insert(desc.id, i as u32);
        }
        if n <= 4096 {
            let mut direct_bad = vec![false; n];
            let mut any_bad = false;
            for (i, desc) in descs.iter().enumerate() {
                let mut missing = false;
                if for_each_type_child(interns, desc, |child| {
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
                for (i, desc) in descs.iter().enumerate() {
                    let _ = for_each_type_child(interns, desc, |child| {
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
                for (i, &b) in direct_bad.iter().enumerate() {
                    if b {
                        bad.insert(descs[i].id);
                    }
                }
            }
            let present: HashSet<TypeId> = id_to_idx.into_keys().collect();
            return Self::UnderBudget { present, bad };
        }

        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut is_bad: Vec<bool> = vec![false; n];
        for (i, desc) in descs.iter().enumerate() {
            let mut edges = Vec::new();
            let mut missing = false;
            let res = for_each_type_child(interns, desc, |child| {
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
            seen_stamp: vec![0; n],
            stamp: 0,
            pending: Vec::new(),
        }
    }

    fn validate(&mut self, interns: &Interns, body: &Func) -> Res<()> {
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
                seen_stamp,
                stamp,
                pending,
            } => {
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    seen_stamp.fill(0);
                    *stamp = 1;
                }
                let cur = *stamp;
                pending.clear();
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
                    if seen_stamp[idx as usize] != cur {
                        seen_stamp[idx as usize] = cur;
                        visited += 1;
                        pending.push(idx);
                    }
                })?;
                if need_slow {
                    return validate_same_universe(interns, body);
                }
                while let Some(u) = pending.pop() {
                    if visited > 4096 {
                        return Err(InlineDecline::TypeBudget);
                    }
                    if is_bad[u as usize] {
                        return validate_same_universe(interns, body);
                    }
                    for &v in &adj[u as usize] {
                        if seen_stamp[v as usize] != cur {
                            seen_stamp[v as usize] = cur;
                            visited += 1;
                            pending.push(v);
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// Per-universe pool of indexed mutable `Interns` tables shared across callers of one inliner run.
///
/// Same-universe imports skip cloning and remapping `Interns` completely; cross-universe imports
/// clone and index each caller universe at most once per inliner run instead of once per site.
pub(crate) struct InternsPool {
    universes: BTreeMap<UniverseKey, Interns>,
    same_univ_cache: BTreeMap<(UniverseKey, TypeTableLen), SameUnivIndex>,
    cross_univ_verified: BTreeMap<(UniverseKey, UniverseKey, TypeTableLen), HashSet<TypeId>>,
}

impl InternsPool {
    pub(crate) fn new() -> Self {
        Self {
            universes: BTreeMap::new(),
            same_univ_cache: BTreeMap::new(),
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

    pub(crate) fn universe_key(meta: &Metadata<'_>) -> UniverseKey {
        UniverseKey::of_meta(meta)
    }

    /// Returns the active `Interns` for `meta` (its pooled mutable universe if promoted, else its
    /// own borrowed/owned table).
    pub(crate) fn interns_of<'a>(&'a self, meta: &'a Metadata<'_>) -> &'a Interns {
        Self::interns_from(&self.universes, meta)
    }

    /// Removes and returns a finalized committed universe table (its indices are kept synced).
    pub(crate) fn finalize_universe(&mut self, uk: UniverseKey) -> Option<Interns> {
        self.universes.remove(&uk)
    }

    /// Pre-validates a same-universe callee or pre-remaps a cross-universe callee's body,
    /// reachable types, and origin table string/source-fact fields into `caller`'s universe once.
    ///
    /// Returns `Ok(None)` when `caller` and `provider` share the same interns table (validated),
    /// or `Ok(Some(PreImportedCallee))` when cross-universe remapping succeeded.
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
        let caller_interns = Self::interns_from(&self.universes, caller);
        let provider_interns = Self::interns_from(&self.universes, provider);
        if std::ptr::eq(caller_interns, provider_interns) {
            let key = (
                UniverseKey::of_interns(caller_interns),
                TypeTableLen::of(caller_interns),
            );
            let idx = self
                .same_univ_cache
                .entry(key)
                .or_insert_with(|| SameUnivIndex::build(caller_interns));
            idx.validate(caller_interns, body)?;
            return Ok(None);
        }

        let caller_uk = Self::universe_key(caller);
        let mut target = if let Some(existing) = self.universes.remove(&caller_uk) {
            existing
        } else {
            caller.interns.as_ref().clone()
        };
        let mark = target.checkpoint();
        let source_interns = Self::interns_from(&self.universes, provider);
        let source_uk = UniverseKey::of_interns(source_interns);
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = (caller_uk, source_uk, source_len);
        let skip_verified = source_len.is_under_budget();
        let source_sentinel = source_interns.types.sentinel_none().map(str::to_owned);
        let result = {
            let source = Self::interns_from(&self.universes, provider);
            let already_verified = self.cross_univ_verified.get(&cross_key);
            let mut remap = Remap {
                source,
                target: &mut target,
                pending: Vec::new(),
                seen: HashSet::new(),
                already_verified,
                skip_verified,
                new_types: Vec::new(),
                new_specialized_enum_reprs: Vec::new(),
                new_export_schemas: Vec::new(),
            };
            let mut body = body.clone();
            remap.func(&mut body).and_then(|()| {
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
                for ty in new_types {
                    target.intern_type(ty);
                }
                for (id, spec) in new_specialized_enum_reprs {
                    if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
                        if let Some(sentinel) = source_sentinel.as_deref() {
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

    /// Read-only import using a [`Self::pre_import_callee`] result, safe to call concurrently from
    /// parallel wavefront workers holding `&InternsPool`.
    pub(crate) fn import_with_preimported<'m>(
        &self,
        caller: &Metadata<'m>,
        provider: &Metadata<'m>,
        body: &Func,
        call: OriginId,
        preimported: Option<&Result<Option<PreImportedCallee>, InlineDecline>>,
    ) -> Res<(Func, Metadata<'m>, bool)> {
        let _scope = crate::profile::scope("inline.import");
        match preimported {
            Some(Err(err)) => Err(*err),
            Some(Ok(Some(pre))) => {
                if !caller.compatible(provider) {
                    return Err(InlineDecline::ObjectIncompatible);
                }
                let mut body = pre.func.clone();
                let origins = remap_origins_same_universe(
                    caller.origins.as_deref(),
                    pre.origins.as_ref(),
                    &mut body,
                    call,
                )?;
                let imported = Metadata {
                    universe: caller.universe,
                    interns: Cow::Borrowed(caller.universe),
                    origins,
                    header: caller.header,
                    summary: caller.summary.clone(),
                };
                Ok((body, imported, true))
            }
            Some(Ok(None)) => {
                if !caller.compatible(provider) {
                    return Err(InlineDecline::ObjectIncompatible);
                }
                let mut body = body.clone();
                let origins = remap_origins_same_universe(
                    caller.origins.as_deref(),
                    provider.origins.as_deref(),
                    &mut body,
                    call,
                )?;
                Ok((body, same_universe_metadata(caller, origins), false))
            }
            None => {
                if !caller.compatible(provider) {
                    return Err(InlineDecline::ObjectIncompatible);
                }
                let interns = self.interns_of(caller);
                if !std::ptr::eq(interns, self.interns_of(provider)) {
                    return Err(InlineDecline::MetadataUnavailable);
                }
                validate_same_universe(interns, body)?;
                let mut body = body.clone();
                let origins = remap_origins_same_universe(
                    caller.origins.as_deref(),
                    provider.origins.as_deref(),
                    &mut body,
                    call,
                )?;
                Ok((body, same_universe_metadata(caller, origins), false))
            }
        }
    }

    /// Imports `body` (and `provider.origins`) from `provider` into `caller`'s universe.
    ///
    /// Returns `(remapped_body, imported_meta, cross_universe)`. `imported_meta.interns` stays
    /// `Cow::Borrowed` when backed by `self`, avoiding per-site `Interns` clones.
    pub(crate) fn import_into<'m>(
        &mut self,
        caller: &Metadata<'m>,
        provider: &Metadata<'m>,
        body: &Func,
        call: OriginId,
    ) -> Res<(Func, Metadata<'m>, bool)> {
        let _scope = crate::profile::scope("inline.import");
        if !caller.compatible(provider) {
            return Err(InlineDecline::ObjectIncompatible);
        }
        let caller_uk = Self::universe_key(caller);
        let caller_interns = Self::interns_from(&self.universes, caller);
        let provider_interns = Self::interns_from(&self.universes, provider);
        if std::ptr::eq(caller_interns, provider_interns) {
            let key = (
                UniverseKey::of_interns(caller_interns),
                TypeTableLen::of(caller_interns),
            );
            let idx = self
                .same_univ_cache
                .entry(key)
                .or_insert_with(|| SameUnivIndex::build(caller_interns));
            idx.validate(caller_interns, body)?;
            let mut body = body.clone();
            let origins = remap_origins_same_universe(
                caller.origins.as_deref(),
                provider.origins.as_deref(),
                &mut body,
                call,
            )?;
            return Ok((body, same_universe_metadata(caller, origins), false));
        }

        // Cross-universe import: ensure caller universe has one indexed copy in the pool.
        let mut target = if let Some(existing) = self.universes.remove(&caller_uk) {
            existing
        } else {
            caller.interns.as_ref().clone()
        };
        let mark = target.checkpoint();
        let source_interns = Self::interns_from(&self.universes, provider);
        let source_uk = UniverseKey::of_interns(source_interns);
        let source_len = TypeTableLen::of(source_interns);
        let cross_key = (caller_uk, source_uk, source_len);
        let skip_verified = source_len.is_under_budget();
        let source_sentinel = source_interns.types.sentinel_none().map(str::to_owned);
        let result = {
            let source = Self::interns_from(&self.universes, provider);
            let already_verified = self.cross_univ_verified.get(&cross_key);
            let mut remap = Remap {
                source,
                target: &mut target,
                pending: Vec::new(),
                seen: HashSet::new(),
                already_verified,
                skip_verified,
                new_types: Vec::new(),
                new_specialized_enum_reprs: Vec::new(),
                new_export_schemas: Vec::new(),
            };
            let mut body = body.clone();
            remap.func(&mut body).and_then(|()| {
                remap.types()?;
                let origins = remap_origins_cross_universe(
                    caller.origins.as_deref(),
                    provider.origins.as_deref(),
                    &mut body,
                    call,
                    &mut remap,
                )?;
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
                body,
                origins,
                new_types,
                new_specialized_enum_reprs,
                new_export_schemas,
                verified_ids,
            )) => {
                for ty in new_types {
                    target.intern_type(ty);
                }
                for (id, spec) in new_specialized_enum_reprs {
                    if matches!(spec, SpecializedEnumRepr::SentinelNiche { .. }) {
                        if let Some(sentinel) = source_sentinel.as_deref() {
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
                self.universes.insert(caller_uk, target);
                self.cross_univ_verified
                    .entry(cross_key)
                    .or_default()
                    .extend(verified_ids);
                let imported = Metadata {
                    universe: caller.universe,
                    interns: Cow::Borrowed(caller.universe),
                    origins,
                    header: caller.header,
                    summary: caller.summary.clone(),
                };
                Ok((body, imported, true))
            }
            Err(err) => {
                target.rollback(mark);
                self.universes.insert(caller_uk, target);
                Err(err)
            }
        }
    }
}

fn same_universe_metadata<'m>(
    caller: &Metadata<'m>,
    origins: Option<Cow<'m, OriginTable>>,
) -> Metadata<'m> {
    Metadata {
        universe: caller.universe,
        interns: if matches!(caller.interns, Cow::Owned(_)) {
            caller.interns.clone()
        } else {
            Cow::Borrowed(caller.universe)
        },
        origins,
        header: caller.header,
        summary: caller.summary.clone(),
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
    interns: &Interns,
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
        for_each_type_child(interns, ty, |child| {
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

fn remap_body_origin_ids(
    body: &mut Func,
    callee_len: usize,
    offset: u32,
    caller_orig_len: usize,
    call: OriginId,
) -> Res<()> {
    let map = |id: OriginId| -> Res<OriginId> {
        if (id.0 as usize) < callee_len {
            Ok(OriginId(offset + id.0))
        } else if (call.0 as usize) < caller_orig_len {
            Ok(call)
        } else if caller_orig_len > 0 {
            Ok(OriginId(0))
        } else if id.0 == u32::MAX {
            Ok(id)
        } else {
            Err(InlineDecline::OriginInvalid)
        }
    };
    for def in &mut body.values {
        def.origin = map(def.origin)?;
    }
    for cell in &mut body.cells {
        cell.origin = map(cell.origin)?;
    }
    for mut op in body.blocks.iter_mut().flat_map(|block| block.all_ops_mut()) {
        *op.origin_mut() = map(op.origin())?;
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

fn remap_origins_same_universe<'m>(
    caller: Option<&OriginTable>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    call: OriginId,
) -> Res<Option<Cow<'m, OriginTable>>> {
    match (caller, callee) {
        (Some(caller), Some(callee)) => {
            let offset = caller.origins.len() as u32;
            if caller.origins.len().saturating_add(callee.origins.len()) > 65536 {
                return Err(InlineDecline::OriginBudget);
            }
            let caller_orig_len = caller.origins.len();
            let mut merged = caller.clone();
            let map = |id: OriginId| -> Res<OriginId> {
                if (id.0 as usize) < callee.origins.len() {
                    Ok(OriginId(offset + id.0))
                } else if (call.0 as usize) < caller_orig_len {
                    Ok(call)
                } else if caller_orig_len > 0 {
                    Ok(OriginId(0))
                } else if id.0 == u32::MAX {
                    Ok(id)
                } else {
                    Err(InlineDecline::OriginInvalid)
                }
            };
            merged.origins.reserve(callee.origins.len());
            for origin in &callee.origins {
                let mut origin: Origin = origin.clone();
                origin.inline_stack = origin
                    .inline_stack
                    .into_iter()
                    .map(map)
                    .collect::<Res<_>>()?;
                if (call.0 as usize) < offset as usize {
                    origin.inline_stack.push(call);
                }
                merged.origins.push(origin);
            }
            remap_body_origin_ids(body, callee.origins.len(), offset, caller_orig_len, call)?;
            Ok(Some(Cow::Owned(merged)))
        }
        (None, None) => {
            set_body_origin_id(body, call);
            Ok(None)
        }
        _ => Err(InlineDecline::OriginUnavailable),
    }
}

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
        origin.source = origin.source.map(|id| remap.fact(id)).transpose()?;
        origin.local_name = origin.local_name.map(|id| remap.string(id)).transpose()?;
        if let OriginKind::Generated(name) = &mut origin.kind {
            *name = remap.string(*name)?;
        }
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

fn remap_origins_cross_universe<'m>(
    caller: Option<&OriginTable>,
    callee: Option<&OriginTable>,
    body: &mut Func,
    call: OriginId,
    remap: &mut Remap<'_>,
) -> Res<Option<Cow<'m, OriginTable>>> {
    match (caller, callee) {
        (Some(caller), Some(callee)) => {
            let offset = caller.origins.len() as u32;
            if caller.origins.len().saturating_add(callee.origins.len()) > 65536 {
                return Err(InlineDecline::OriginBudget);
            }
            let caller_orig_len = caller.origins.len();
            let mut merged = caller.clone();
            let map = |id: OriginId| -> Res<OriginId> {
                if (id.0 as usize) < callee.origins.len() {
                    Ok(OriginId(offset + id.0))
                } else if (call.0 as usize) < caller_orig_len {
                    Ok(call)
                } else if caller_orig_len > 0 {
                    Ok(OriginId(0))
                } else if id.0 == u32::MAX {
                    Ok(id)
                } else {
                    Err(InlineDecline::OriginInvalid)
                }
            };
            merged.origins.reserve(callee.origins.len());
            for origin in &callee.origins {
                let mut origin: Origin = origin.clone();
                origin.source = origin.source.map(|id| remap.fact(id)).transpose()?;
                origin.local_name = origin.local_name.map(|id| remap.string(id)).transpose()?;
                if let OriginKind::Generated(name) = &mut origin.kind {
                    *name = remap.string(*name)?;
                }
                origin.inline_stack = origin
                    .inline_stack
                    .into_iter()
                    .map(map)
                    .collect::<Res<_>>()?;
                if (call.0 as usize) < offset as usize {
                    origin.inline_stack.push(call);
                }
                merged.origins.push(origin);
            }
            remap_body_origin_ids(body, callee.origins.len(), offset, caller_orig_len, call)?;
            Ok(Some(Cow::Owned(merged)))
        }
        (None, None) => {
            set_body_origin_id(body, call);
            Ok(None)
        }
        _ => Err(InlineDecline::OriginUnavailable),
    }
}

struct Remap<'a> {
    source: &'a Interns,
    target: &'a mut Interns,
    pending: Vec<TypeId>,
    seen: HashSet<TypeId>,
    already_verified: Option<&'a HashSet<TypeId>>,
    skip_verified: bool,
    new_types: Vec<TypeDescriptor>,
    new_specialized_enum_reprs: Vec<(TypeId, SpecializedEnumRepr)>,
    new_export_schemas: Vec<(TypeId, ExportSchema)>,
}

impl Remap<'_> {
    fn string(&mut self, id: StrId) -> Res<StrId> {
        let value = self.source.str(id).ok_or(InlineDecline::StringInvalid)?;
        Ok(self.target.intern_str(value))
    }

    fn fact(&mut self, id: SourceFactId) -> Res<SourceFactId> {
        let mut fact = self
            .source
            .source_fact(id)
            .ok_or(InlineDecline::SourceInvalid)?
            .clone();
        fact.file = self.string(fact.file)?;
        Ok(self.target.intern_source_fact(fact))
    }

    fn need(&mut self, id: TypeId) {
        if self.skip_verified && self.already_verified.is_some_and(|set| set.contains(&id)) {
            return;
        }
        if self.seen.insert(id) {
            self.pending.push(id);
        }
    }

    fn direct(&mut self, item: &mut DirectItemRef) -> Res<()> {
        item.link_name = self.string(item.link_name)?;
        Ok(())
    }

    fn global(&mut self, value: &mut GlobalReference) -> Res<()> {
        match value {
            GlobalReference::Function(item) => item.link_name = self.string(item.link_name)?,
            GlobalReference::Static(target) => target.link_name = self.string(target.link_name)?,
            GlobalReference::Type(ty) => self.need(*ty),
        }
        Ok(())
    }

    fn constant(&mut self, value: &mut ConstTree) -> Res<()> {
        match value {
            ConstTree::Str(id) => *id = self.string(*id)?,
            ConstTree::Aggregate(fields)
            | ConstTree::Variant { fields, .. }
            | ConstTree::Slice(fields)
            | ConstTree::ConstSlot {
                elements: fields, ..
            } => {
                for field in fields {
                    self.constant(field)?;
                }
            }
            ConstTree::Reference(inner) => self.constant(inner)?,
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                self.constant(data)?;
                self.need(*concrete);
                *vtable = self.string(*vtable)?;
            }
            ConstTree::Global { target, .. } => self.global(target)?,
            ConstTree::StaticField { target, path } => {
                target.link_name = self.string(target.link_name)?;
                for step in path {
                    if let StaticStep::Field(name) = step {
                        *name = self.string(*name)?;
                    }
                }
            }
            ConstTree::StaticSlice { target, path, .. } => {
                target.link_name = self.string(target.link_name)?;
                for step in path {
                    if let StaticStep::Field(name) = step {
                        *name = self.string(*name)?;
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

    fn callee(&mut self, callee: &mut RCallee) -> Res<()> {
        match callee {
            RCallee::Direct { link_name, .. } => *link_name = self.string(*link_name)?,
            RCallee::Foreign { symbol, .. } => *symbol = self.string(*symbol)?,
            RCallee::Indirect { signature, .. } => self.need(*signature),
            RCallee::Virtual { receiver, .. } => self.need(*receiver),
            RCallee::Runtime { member, .. } => *member = self.string(*member)?,
            RCallee::Nop => {}
        }
        Ok(())
    }

    fn path(&mut self, path: &[Proj]) {
        for step in path {
            if let Proj::Field { ty, .. } = step {
                self.need(*ty);
            }
        }
    }

    fn func(&mut self, body: &mut Func) -> Res<()> {
        for ty in &body.sig.arguments {
            self.need(*ty);
        }
        self.need(body.sig.result);
        for value in &body.values {
            self.need(value.ty);
        }
        for cell in &body.cells {
            self.need(cell.ty);
        }
        for block in &mut body.blocks {
            if let RTerm::Switch { scrut_ty, .. } = block.term {
                self.need(scrut_ty);
            }
            for op in block.all_ops_mut() {
                match op {
                    OpMut::Invoke(invoke) => self.remap_throwing(invoke.as_throwing_mut())?,
                    OpMut::Plain(op) => {
                        if let Some(throwing) = op.kind.as_throwing_mut() {
                            self.remap_throwing(throwing)?;
                        } else {
                            match &mut op.kind {
                                OpKind::Const(value) => self.constant(value)?,
                                OpKind::Aggregate { ty, .. }
                                | OpKind::Binary { ty, .. }
                                | OpKind::Unary { ty, .. } => self.need(*ty),
                                OpKind::Cast { from, to, .. } => {
                                    self.need(*from);
                                    self.need(*to);
                                }
                                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                                    self.path(path)
                                }
                                OpKind::Zombie(_) => return Err(InlineDecline::Zombie),
                                OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                                    return Err(InlineDecline::CarrierBoundary);
                                }
                                OpKind::Copy(_)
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

    fn remap_throwing(&mut self, throwing: ThrowingOpMut<'_>) -> Res<()> {
        match throwing {
            ThrowingOpMut::Drop { path, glue, .. } => {
                self.path(path);
                if let DropGlue::Direct(target) = glue {
                    target.link_name = self.string(target.link_name)?;
                }
            }
            ThrowingOpMut::Call {
                callee,
                track_caller,
                semantic,
                ..
            } => {
                if let Some(payload) = semantic.host_payload_mut() {
                    self.host(payload)?;
                }
                self.callee(callee)?;
                *track_caller = track_caller.try_map_site(|id| self.fact(id))?;
            }
            ThrowingOpMut::Intrinsic {
                name,
                types,
                fallback,
                track_caller,
                ..
            } => {
                *name = self.string(*name)?;
                for ty in types {
                    self.need(*ty);
                }
                if let Some(item) = fallback {
                    self.direct(item)?;
                }
                *track_caller = track_caller.try_map_site(|id| self.fact(id))?;
            }
            ThrowingOpMut::Assert { track_caller, .. } => {
                *track_caller = track_caller.try_map_site(|id| self.fact(id))?;
            }
            ThrowingOpMut::Host { payload, .. } => self.host(payload)?,
        }
        Ok(())
    }

    fn bytes(&mut self, id: BytesId) -> Res<BytesId> {
        let value = self.source.bytes(id).ok_or(InlineDecline::HostBoundary)?;
        Ok(self.target.intern_bytes(value))
    }

    fn host(&mut self, payload: &mut HostPayload) -> Res<()> {
        match payload {
            HostPayload::Extern(id) | HostPayload::Block(id) => {
                *id = self.bytes(*id)?;
            }
            HostPayload::Marker {
                section, helpers, ..
            } => {
                *section = self.string(*section)?;
                for (name, direct) in helpers {
                    *name = self.string(*name)?;
                    self.direct(direct)?;
                }
            }
            HostPayload::Map { marker } => {
                *marker = self.string(*marker)?;
            }
        }
        Ok(())
    }

    fn sig(&mut self, id: SigId) -> Res<SigId> {
        let mut sig = self
            .source
            .sig(id)
            .ok_or(InlineDecline::SignatureInvalid)?
            .clone();
        for ty in &sig.inputs {
            self.need(*ty);
        }
        self.need(sig.output);
        if let SigAbi::Other(name) = &mut sig.abi {
            *name = self.string(*name)?;
        }
        Ok(self.target.intern_sig(sig))
    }

    fn fields(&mut self, fields: &mut [FieldDescriptor]) -> Res<()> {
        for field in fields {
            self.need(field.ty);
            if let FieldKey::Name(name) = &mut field.key {
                *name = self.string(*name)?;
            }
        }
        Ok(())
    }

    fn variants(&mut self, variants: &mut [VariantDescriptor]) -> Res<()> {
        for variant in variants {
            variant.name = self.string(variant.name)?;
            self.fields(&mut variant.fields)?;
        }
        Ok(())
    }

    fn export_schema(&mut self, schema: &ExportSchema) -> Res<ExportSchema> {
        let variant_names = schema
            .variant_names
            .iter()
            .map(|&(v_idx, name)| Ok((v_idx, self.string(name)?)))
            .collect::<Res<Vec<_>>>()?;
        let fields = schema
            .fields
            .iter()
            .map(|&(v_idx, f_idx, policy)| {
                let remapped = match policy {
                    ExportFieldPolicy::Omit { default_fn } => ExportFieldPolicy::Omit {
                        default_fn: default_fn
                            .map(|mut d| {
                                self.direct(&mut d)?;
                                Ok(d)
                            })
                            .transpose()?,
                    },
                    ExportFieldPolicy::Wire {
                        rename,
                        default,
                        skip_if_none,
                    } => ExportFieldPolicy::Wire {
                        rename: rename.map(|s| self.string(s)).transpose()?,
                        default: match default {
                            ExportFieldDefault::Required => ExportFieldDefault::Required,
                            ExportFieldDefault::Default(default_fn) => ExportFieldDefault::Default(
                                default_fn
                                    .map(|mut d| {
                                        self.direct(&mut d)?;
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

    fn types(&mut self) -> Res<()> {
        while let Some(id) = self.pending.pop() {
            if self.seen.len() > 4096 {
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
            ty.name = ty.name.map(|id| self.string(id)).transpose()?;
            match &mut ty.kind {
                TypeKind::Tuple(fields) | TypeKind::CoroutineClosure { upvars: fields, .. } => {
                    for ty in fields {
                        self.need(*ty);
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
                } => self.need(*element),
                TypeKind::Adt { args, kind, .. } => {
                    for ty in args {
                        self.need(*ty);
                    }
                    match kind {
                        AdtKind::Struct { name, fields } | AdtKind::Union { name, fields } => {
                            *name = self.string(*name)?;
                            self.fields(fields)?;
                        }
                        AdtKind::Enum {
                            variants, tag_key, ..
                        } => {
                            self.variants(variants)?;
                            *tag_key = tag_key.map(|id| self.string(id)).transpose()?;
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::FnDef { sig, instance, .. } => {
                    *sig = self.sig(*sig)?;
                    if let Some(item) = instance {
                        self.direct(item)?;
                    }
                }
                TypeKind::FnPtr { sig } => *sig = self.sig(*sig)?,
                TypeKind::Closure {
                    upvars,
                    fn_pointer_shim,
                    ..
                } => {
                    for ty in upvars {
                        self.need(*ty);
                    }
                    if let Some(item) = fn_pointer_shim {
                        self.direct(item)?;
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for ty in &coro.upvars {
                        self.need(*ty);
                    }
                    for saved in &mut coro.saved_locals {
                        saved.key = self.string(saved.key)?;
                        self.need(saved.ty);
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
            self.need(ty.js.peeled);
            for field in [ty.js.transparent, ty.js.unsized_tail]
                .into_iter()
                .flatten()
            {
                self.need(field.ty);
            }
            self.fields(&mut ty.js.fields)?;
            let source_spec = self.source.types.specialized_enum_repr(id);
            if matches!(source_spec, Some(SpecializedEnumRepr::SentinelNiche { .. })) {
                match (
                    self.source.types.sentinel_none(),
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
                let remapped = self.export_schema(schema)?;
                if self.target.export_schema(id).is_none() {
                    self.new_export_schemas.push((id, remapped));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let err = pool
            .import_into(&caller_meta, &provider_meta, &failing_body, OriginId(0))
            .err()
            .expect("opaque type must decline");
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
            .expect("valid body pre-imports");
        assert!(pre.is_some());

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
}
