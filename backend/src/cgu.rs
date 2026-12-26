//! Per codegen unit state shared by every item encoded into it.
//!
//! A `CguCx` owns the [`Namer`], the crate-scope JIR-S [`Interns`], the per-ADT boundary
//! classification cache, the primary item list, and the sink for items that are *discovered*
//! during encoding rather than listed by the codegen unit — a vtable interned the first time some
//! `ty as dyn Trait` coercion needs it, or a `#[js_extern]` module import.
//!
//! [`CguCx::finish`] consumes the context by value, draining discovered extras and on-demand
//! `Default::default` instances to a fixed point and moving `items` and `interns` directly into
//! the finished [`JsModule`] without leaving a hollowed-out context behind.

use std::collections::BTreeSet;
use std::sync::{Arc, RwLock};

use mires_object::jir::codec::Codec;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::SourceFactId;
use mires_object::jir::semantic::DirectItemRef;
use mires_object::jir::types::{BoundaryKind, TypeId};
use mires_object::jir::Interns;

use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{Instance, Ty, TyCtxt};
use rustc_span::BytePos;

use crate::driver::JsModule;
use crate::item::{JsItem, JsName, ObjectIdentity};
use crate::jir::types::TypeCx;
use crate::naming::{LoadedExportSchema, Namer};

/// Thread-safe per-crate caches shared across codegen units during non-incremental builds.
///
/// Stores only pure `TyCtxt`-session-invariant metadata keyed by `DefId` or `SourceFile::start_pos`
/// (`BytePos`) that never mutates per-CGU `Interns` directly, keeping `-Zthreads=N` codegen 100%
/// deterministic. Bypassed automatically when `tcx.dep_graph.is_fully_enabled()` so incremental
/// compilation records every CGU's own `DepGraph` query edges faithfully.
#[derive(Default)]
pub(crate) struct CrateCaches {
    pub(crate) boundary_kinds: RwLock<FxHashMap<DefId, BoundaryKind>>,
    pub(crate) export_schemas: RwLock<FxHashMap<DefId, Option<Arc<LoadedExportSchema>>>>,
    pub(crate) stems: RwLock<FxHashMap<DefId, Arc<str>>>,
    pub(crate) source_file_names: RwLock<FxHashMap<BytePos, Option<Arc<str>>>>,
}

/// Two-level (`CguCx` L1 + optional `CrateCaches` L2) boundary-kind cache.
pub(crate) struct BoundaryCache<'a> {
    local: &'a mut FxHashMap<DefId, BoundaryKind>,
    shared: Option<&'a RwLock<FxHashMap<DefId, BoundaryKind>>>,
}

impl<'a> BoundaryCache<'a> {
    pub(crate) fn new(
        local: &'a mut FxHashMap<DefId, BoundaryKind>,
        shared: Option<&'a RwLock<FxHashMap<DefId, BoundaryKind>>>,
    ) -> Self {
        Self { local, shared }
    }

    pub(crate) fn get_or_compute(
        &mut self,
        def_id: DefId,
        compute: impl FnOnce() -> BoundaryKind,
    ) -> BoundaryKind {
        if let Some(&kind) = self.local.get(&def_id) {
            return kind;
        }
        if let Some(shared) = self.shared {
            if let Some(&kind) = shared
                .read()
                .expect("CrateCaches boundary_kinds RwLock poisoned")
                .get(&def_id)
            {
                self.local.insert(def_id, kind);
                return kind;
            }
            let kind = compute();
            shared
                .write()
                .expect("CrateCaches boundary_kinds RwLock poisoned")
                .insert(def_id, kind);
            self.local.insert(def_id, kind);
            return kind;
        }
        let kind = compute();
        self.local.insert(def_id, kind);
        kind
    }
}

/// Per-CGU memoization tables borrowed by [`TypeCx`] during item encoding.
#[derive(Default)]
pub(crate) struct CguEncodeCaches<'tcx> {
    /// Per-ADT cache of [`BoundaryKind`] classifications.
    pub(crate) boundary_kinds: FxHashMap<DefId, BoundaryKind>,
    /// Per-monomorphic-type cache of `tcx.type_id_hash(ty)`.
    pub(crate) ty_ids: FxHashMap<Ty<'tcx>, TypeId>,
    /// Per-instance cache of `(ItemId, StrId)` direct item references in this CGU's `Interns`.
    pub(crate) direct_items: FxHashMap<Instance<'tcx>, DirectItemRef>,
    /// Per-`SourceFile::start_pos` cache of interned file path `StrId`s in this CGU's `Interns`.
    pub(crate) source_file_str_ids: FxHashMap<BytePos, Option<StrId>>,
    /// Per-collapsed-`Span::lo()` cache of interned `SourceFactId`s in this CGU's `Interns`.
    pub(crate) source_facts: FxHashMap<BytePos, Option<SourceFactId>>,
}

pub(crate) struct CguCx<'tcx> {
    pub(crate) tcx: TyCtxt<'tcx>,
    pub(crate) namer: Namer<'tcx>,
    /// Primary and finalized items accumulated for this codegen unit.
    items: Vec<JsItem>,
    /// Items discovered while encoding, drained into `items` during [`Self::finish`].
    extra: Vec<JsItem>,
    /// Monomorphic `Default::default` instances referenced by `Interns::export_schemas` and
    /// codegenned on demand if not already emitted in this unit.
    pending_defaults: Vec<Instance<'tcx>>,
    /// The names already emitted into this unit, so an interned item is built exactly once.
    emitted: BTreeSet<JsName>,
    /// The crate-scope JIR-S tables (strings, bytes, signatures, source facts, the type table)
    /// every body of this unit refers into. See [`CguCx::interns`].
    interns: Interns,
    /// Per-CGU encoding caches (boundary kinds, `TypeId`s, direct items, source locations).
    encode_caches: CguEncodeCaches<'tcx>,
    /// Optional cross-CGU shared caches (enabled only when incremental `dep_graph` is off).
    shared_caches: Option<Arc<CrateCaches>>,
}

impl<'tcx> CguCx<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>, shared_caches: Option<Arc<CrateCaches>>) -> CguCx<'tcx> {
        CguCx {
            tcx,
            namer: Namer::new(tcx, shared_caches.clone()),
            items: Vec::new(),
            extra: Vec::new(),
            pending_defaults: Vec::new(),
            emitted: BTreeSet::new(),
            interns: Interns::new(),
            encode_caches: CguEncodeCaches::default(),
            shared_caches,
        }
    }

    /// The JIR-S interns of this unit, accumulated across every item encoded into it.
    ///
    /// Ids are per unit: two units intern the same string under different ids, and the object
    /// writer stores the unit's tables beside its bodies so the linker can re-intern. Within one
    /// unit the ids are deterministic, because items are encoded in
    /// `items_in_deterministic_order`.
    pub(crate) fn interns(&self) -> &Interns {
        &self.interns
    }

    /// Opens a transactional [`TypeCx`] borrowing this unit's namer, interns, and encoding caches
    /// with compile-time exclusive borrows instead of runtime `RefCell` guards.
    pub(crate) fn type_cx(&mut self) -> TypeCx<'_, 'tcx> {
        TypeCx::new(
            self.tcx,
            &self.namer,
            &mut self.interns,
            &mut self.encode_caches,
            self.shared_caches.as_deref(),
        )
    }

    /// Records that `name` has an item in this unit. Returns `false` if it already had one.
    pub(crate) fn claim(&mut self, name: &JsName) -> bool {
        self.emitted.insert(name.clone())
    }

    /// Appends `item` to the unit if its name has not already been claimed.
    pub(crate) fn push_claimed(&mut self, item: JsItem) {
        if self.claim(&item.name) {
            self.items.push(item);
        }
    }

    /// Appends an unconditionally emitted synthetic item (such as `global_asm!`) to the unit.
    pub(crate) fn push_item(&mut self, item: JsItem) {
        self.items.push(item);
    }

    /// Appends an already-claimed discovered item (such as an interned vtable) to `extra`.
    pub(crate) fn push_extra(&mut self, item: JsItem) {
        self.extra.push(item);
    }

    /// Builds the item named `name` if this unit does not have it yet.
    ///
    /// The name is the interning key: two coercions to the same `dyn Trait` from the same type
    /// name the same vtable, so the second one costs nothing.
    pub(crate) fn intern(&mut self, name: JsName, build: impl FnOnce() -> JsItem) {
        if self.claim(&name) {
            let item = build();
            debug_assert_eq!(
                item.name, name,
                "`intern` built an item under a different name"
            );
            self.extra.push(item);
        }
    }

    /// Queues monomorphic `Default::default` instances discovered while encoding export schemas.
    pub(crate) fn queue_pending_defaults(
        &mut self,
        defaults: impl IntoIterator<Item = Instance<'tcx>>,
    ) {
        self.pending_defaults.extend(defaults);
    }

    /// Drains on-demand `Default::default` instances and interned extras (vtables, `#[js_extern]`
    /// imports) to a fixed point, then consumes `self` to assemble the finished [`JsModule`].
    ///
    /// Consuming `self` by value moves `items` and `interns` out cleanly and makes post-finish
    /// use of a hollowed-out `CguCx` a compile error.
    pub(crate) fn finish(
        mut self,
        crate_name: &str,
        identity: ObjectIdentity,
        codec: Codec,
        mut codegen_default: impl FnMut(&mut Self, Instance<'tcx>) -> JsItem,
    ) -> JsModule {
        loop {
            let pending_defaults = std::mem::take(&mut self.pending_defaults);
            let extra = std::mem::take(&mut self.extra);
            if pending_defaults.is_empty() && extra.is_empty() {
                break;
            }
            self.items.extend(extra);
            for inst in pending_defaults {
                if !self.tcx.is_mir_available(inst.def_id()) {
                    continue;
                }
                let name = self.namer.fn_name(inst);
                if !self.claim(&name) {
                    continue;
                }
                let item = codegen_default(&mut self, inst);
                self.items.push(item);
            }
        }
        JsModule {
            crate_name: crate_name.to_owned(),
            items: self.items,
            identity,
            codec,
            interns: self.interns,
        }
    }
}
