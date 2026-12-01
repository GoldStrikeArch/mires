//! Per codegen unit state shared by every item encoded into it.
//!
//! A `CguCx` owns the [`Namer`], the crate-scope JIR-S [`Interns`], the per-ADT boundary
//! classification cache, and the sink for items that are *discovered* during encoding rather than
//! listed by the codegen unit — a vtable interned the first time some `ty as dyn Trait` coercion
//! needs it, or a `#[js_extern]` module import. Those items are collected here and appended to the
//! unit's item list once every mono item has been walked.

use std::cell::{Ref, RefCell, RefMut};
use std::collections::BTreeSet;

use rcgjs_object::jir::types::BoundaryKind;
use rcgjs_object::jir::Interns;

use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{Instance, TyCtxt};

use crate::item::{JsItem, JsName};
use crate::naming::Namer;
use crate::opts::Opts;

pub(crate) struct CguCx<'tcx> {
    pub(crate) tcx: TyCtxt<'tcx>,
    pub(crate) namer: Namer<'tcx>,
    /// Items discovered while encoding, appended to the unit after the mono item walk.
    extra: RefCell<Vec<JsItem>>,
    /// Monomorphic `Default::default` instances referenced by `Interns::export_schemas` and
    /// codegenned on demand if not already emitted in this unit.
    pending_defaults: RefCell<Vec<Instance<'tcx>>>,
    /// The names already emitted into this unit, so an interned item is built exactly once.
    emitted: RefCell<BTreeSet<JsName>>,
    /// The crate-scope JIR-S tables (strings, bytes, signatures, source facts, the type table)
    /// every body of this unit refers into. See [`CguCx::interns`].
    interns: RefCell<Interns>,
    /// Per-ADT cache of [`BoundaryKind`] classifications, avoiding repeated inherent-impl walks
    /// and `__MIRES_TS_TYPE` `const_eval_poly` queries across monomorphizations in one unit.
    boundary_kinds: RefCell<FxHashMap<DefId, BoundaryKind>>,
}

impl<'tcx> CguCx<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>, opts: &'static Opts) -> CguCx<'tcx> {
        CguCx {
            tcx,
            namer: Namer::new(tcx, opts.names),
            extra: RefCell::new(Vec::new()),
            pending_defaults: RefCell::new(Vec::new()),
            emitted: RefCell::new(BTreeSet::new()),
            interns: RefCell::new(Interns::new()),
            boundary_kinds: RefCell::new(FxHashMap::default()),
        }
    }

    /// The JIR-S interns of this unit, accumulated across every item encoded into it.
    ///
    /// Ids are per unit: two units intern the same string under different ids, and the object
    /// writer stores the unit's tables beside its bodies so the linker can re-intern. Within one
    /// unit the ids are deterministic, because items are encoded in
    /// `items_in_deterministic_order`. The encoder takes the `RefCell` mutably while it encodes
    /// one item; nothing else may hold this borrow across an encode.
    pub(crate) fn interns(&self) -> Ref<'_, Interns> {
        self.interns.borrow()
    }

    /// Mutable access for the encoder. Never held across a call back into lowering.
    pub(crate) fn interns_mut(&self) -> RefMut<'_, Interns> {
        self.interns.borrow_mut()
    }

    /// Mutable access to the per-ADT [`BoundaryKind`] cache.
    pub(crate) fn boundary_kinds_mut(&self) -> RefMut<'_, FxHashMap<DefId, BoundaryKind>> {
        self.boundary_kinds.borrow_mut()
    }

    /// Takes the unit's interns, leaving empty tables behind.
    pub(crate) fn take_interns(&self) -> Interns {
        std::mem::take(&mut self.interns.borrow_mut())
    }

    /// Records that `name` has an item in this unit. Returns `false` if it already had one.
    pub(crate) fn claim(&self, name: &JsName) -> bool {
        self.emitted.borrow_mut().insert(name.clone())
    }

    /// Builds the item named `name` if this unit does not have it yet.
    ///
    /// The name is the interning key: two coercions to the same `dyn Trait` from the same type
    /// name the same vtable, so the second one costs nothing.
    pub(crate) fn intern(&self, name: JsName, build: impl FnOnce() -> JsItem) {
        if self.claim(&name) {
            let item = build();
            debug_assert_eq!(
                item.name, name,
                "`intern` built an item under a different name"
            );
            self.extra.borrow_mut().push(item);
        }
    }

    /// Takes the discovered items.
    pub(crate) fn take_extra(&self) -> Vec<JsItem> {
        std::mem::take(&mut self.extra.borrow_mut())
    }

    /// Queues monomorphic `Default::default` instances discovered while encoding export schemas.
    pub(crate) fn queue_pending_defaults(
        &self,
        defaults: impl IntoIterator<Item = Instance<'tcx>>,
    ) {
        self.pending_defaults.borrow_mut().extend(defaults);
    }

    /// Takes queued `Default::default` instances for on-demand codegen.
    pub(crate) fn take_pending_defaults(&self) -> Vec<Instance<'tcx>> {
        std::mem::take(&mut self.pending_defaults.borrow_mut())
    }
}
