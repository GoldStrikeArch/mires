//! Source-origin recording, inline-stack tracking, and debug local-name extraction.

use std::sync::Arc;

use rustc_data_structures::fx::FxHashMap;
use rustc_index::IndexVec;
use rustc_middle::mir;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{Instance, TyCtxt};
use rustc_span::Span;

use mires_object::index_vec::IndexVec as ObjIndexVec;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::{
    Origin, OriginId, OriginKind, OriginTable, SourceFact, SourceFactId,
};
use mires_object::jir::semantic::{BlockId, LocalId};

use crate::jir::types::TypeCx;

/// Collects deduplicated [`Origin`] entries and positional tables for one item.
pub(super) struct OriginRecorder {
    origins: ObjIndexVec<OriginId, Origin>,
    origin_index: FxHashMap<Origin, OriginId>,
    /// Fast per-function lookup keyed by `(kind, span, local_name, scope)`, avoiding repeated
    /// `walk_chain_collapsed`, `source_fact`, and `inline_stack` `Vec` clones on matching entries.
    recorded: FxHashMap<(OriginKind, Span, Option<StrId>, mir::SourceScope), OriginId>,
    statement_origins: Vec<OriginId>,
    terminator_origins: ObjIndexVec<BlockId, OriginId>,
    local_origins: ObjIndexVec<LocalId, OriginId>,
    scope_stacks: IndexVec<mir::SourceScope, Option<Vec<OriginId>>>,
    item_path: StrId,
    root: Option<SourceFactId>,
}

impl OriginRecorder {
    pub(super) fn new(item_path: StrId, root: Option<SourceFactId>) -> Self {
        Self {
            origins: ObjIndexVec::new(),
            origin_index: FxHashMap::default(),
            recorded: FxHashMap::default(),
            statement_origins: Vec::new(),
            terminator_origins: ObjIndexVec::new(),
            local_origins: ObjIndexVec::new(),
            scope_stacks: IndexVec::new(),
            item_path,
            root,
        }
    }

    pub(super) fn push_local(&mut self, id: OriginId) {
        self.local_origins.push(id);
    }

    pub(super) fn push_statement(&mut self, id: OriginId) {
        self.statement_origins.push(id);
    }

    pub(super) fn push_terminator(&mut self, id: OriginId) {
        self.terminator_origins.push(id);
    }

    pub(super) fn extend_terminators(&mut self, ids: impl IntoIterator<Item = OriginId>) {
        self.terminator_origins.extend(ids);
    }

    /// The origin of one element: its kind, its span's fact, and the inline stack of its scope.
    pub(super) fn record<'tcx>(
        &mut self,
        types: &mut TypeCx<'_, 'tcx>,
        mir: &mir::Body<'tcx>,
        kind: OriginKind,
        info: mir::SourceInfo,
        local_name: Option<StrId>,
    ) -> OriginId {
        let key = (kind, info.span, local_name, info.scope);
        if let Some(&id) = self.recorded.get(&key) {
            return id;
        }
        let source = source_fact(types, info.span, Some(mir.span));
        let inline_stack = self.scope_stack(types, mir, info.scope);
        let id = self.intern_origin(Origin {
            kind,
            source,
            local_name,
            inline_stack,
        });
        self.recorded.insert(key, id);
        id
    }

    fn intern_origin(&mut self, origin: Origin) -> OriginId {
        if let Some(&id) = self.origin_index.get(&origin) {
            return id;
        }
        let id = self.origins.push(origin.clone());
        self.origin_index.insert(origin, id);
        id
    }

    /// The chain of inlined call sites that placed `scope`'s elements here, innermost first.
    fn scope_stack<'tcx>(
        &mut self,
        types: &mut TypeCx<'_, 'tcx>,
        mir: &mir::Body<'tcx>,
        scope: mir::SourceScope,
    ) -> Vec<OriginId> {
        if let Some(Some(stack)) = self.scope_stacks.get(scope) {
            return stack.clone();
        }
        if self.scope_stacks.len() < mir.source_scopes.len() {
            self.scope_stacks.resize(mir.source_scopes.len(), None);
        }
        let tcx = types.tcx;
        let mut stack = Vec::new();
        let mut current = scope;
        for _ in 0..mir.source_scopes.len() {
            let data = &mir.source_scopes[current];
            let next = match data.inlined {
                Some((instance, span)) => {
                    let what = types.str(&with_no_trimmed_paths!(format!(
                        "inlined {}",
                        tcx.def_path_str(instance.def_id())
                    )));
                    let source = source_fact(types, span, Some(mir.span));
                    let origin = self.intern_origin(Origin {
                        kind: OriginKind::Generated(what),
                        source,
                        local_name: None,
                        inline_stack: Vec::new(),
                    });
                    stack.push(origin);
                    data.inlined_parent_scope
                }
                None => data.parent_scope,
            };
            match next {
                Some(next) => current = next,
                None => break,
            }
        }
        self.scope_stacks[scope] = Some(stack.clone());
        stack
    }

    pub(super) fn finish(self) -> OriginTable {
        OriginTable {
            origins: self.origins,
            statements: self.statement_origins,
            terminators: self.terminator_origins,
            locals: self.local_origins,
            item_path: self.item_path,
            root: self.root,
        }
    }
}

pub(super) fn source_fact<'tcx>(
    types: &mut TypeCx<'_, 'tcx>,
    span: Span,
    mir_span: Option<Span>,
) -> Option<SourceFactId> {
    // Match rustc's debug locations: collapse only opted-in macro expansions,
    // and stop at the containing function rather than its generating macro.
    let span = mir_span.map_or(span, |mir_span| {
        rustc_span::hygiene::walk_chain_collapsed(span, mir_span)
    });
    if span.is_dummy() {
        return None;
    }
    let lo = span.lo();
    if let Some(&cached) = types.caches.source_facts.get(&lo) {
        return cached;
    }
    let position = types.tcx.sess.source_map().lookup_char_pos(lo);
    let file_start = position.file.start_pos;
    let file_id = if let Some(&cached) = types.caches.source_file_str_ids.get(&file_start) {
        cached
    } else {
        let remapped: Option<Arc<str>> = if let Some(shared) = types.shared_caches {
            let hit = shared
                .source_file_names
                .read()
                .expect("CrateCaches source_file_names RwLock poisoned")
                .get(&file_start)
                .cloned();
            if let Some(hit) = hit {
                hit
            } else {
                let raw = position
                    .file
                    .name
                    .prefer_remapped_unconditionally()
                    .to_string();
                let value = (!raw.is_empty()).then(|| Arc::<str>::from(raw));
                shared
                    .source_file_names
                    .write()
                    .expect("CrateCaches source_file_names RwLock poisoned")
                    .insert(file_start, value.clone());
                value
            }
        } else {
            let raw = position
                .file
                .name
                .prefer_remapped_unconditionally()
                .to_string();
            (!raw.is_empty()).then(|| Arc::<str>::from(raw))
        };
        let str_id = remapped.as_deref().map(|path| types.str(path));
        types.caches.source_file_str_ids.insert(file_start, str_id);
        str_id
    };
    let fact_id = file_id.map(|file| {
        types.interns_mut().intern_source_fact(SourceFact {
            file,
            line: position.line as u32,
            col: position.col.0 as u32,
        })
    });
    types.caches.source_facts.insert(lo, fact_id);
    fact_id
}

/// The user's name for each local (`names.rs`'s rule: the first `var_debug_info` entry naming the
/// whole local, never the return place, never `_`), or `None` for a compiler temporary.
pub(super) fn local_names(mir: &mir::Body<'_>) -> Vec<Option<String>> {
    let mut names: Vec<Option<String>> = vec![None; mir.local_decls.len()];
    for info in &mir.var_debug_info {
        let mir::VarDebugInfoContents::Place(place) = info.value else {
            continue;
        };
        if !place.projection.is_empty() {
            continue;
        }
        let index = place.local.as_usize();
        if place.local == mir::RETURN_PLACE || index >= names.len() {
            continue;
        }
        if names[index].is_none() {
            let raw = info.name.as_str();
            if !raw.is_empty() && raw != "_" {
                names[index] = Some(raw.to_owned());
            }
        }
    }
    names
}

/// Resolves the `#[track_caller]` location for `source_info` inside `mir`.
pub(super) fn resolve_caller_location_span<'tcx>(
    tcx: TyCtxt<'tcx>,
    mir: &mir::Body<'tcx>,
    outer_instance: Instance<'tcx>,
    source_info: mir::SourceInfo,
) -> Option<Span> {
    let mut span = source_info.span;
    let mut scope = source_info.scope;
    for _ in 0..mir.source_scopes.len() {
        let data = &mir.source_scopes[scope];
        if let Some((inlined_instance, call_span)) = data.inlined {
            if !inlined_instance.def.requires_caller_location(tcx) {
                return Some(span);
            }
            span = call_span;
            match data.inlined_parent_scope {
                Some(parent) => scope = parent,
                None => break,
            }
        } else {
            match data.parent_scope {
                Some(parent) => scope = parent,
                None => break,
            }
        }
    }
    if outer_instance.def.requires_caller_location(tcx) {
        None
    } else {
        Some(span)
    }
}
