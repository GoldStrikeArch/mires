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

use rcgjs_object::jir::types::BoundaryKind;
use rcgjs_object::jir::Interns;

use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{Instance, TyCtxt};

use crate::driver::JsModule;
use crate::item::{JsItem, JsName, ObjectIdentity};
use crate::jir::types::TypeCx;
use crate::naming::Namer;
use crate::opts::Opts;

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
    /// Per-ADT cache of [`BoundaryKind`] classifications, avoiding repeated inherent-impl walks
    /// and `__MIRES_TS_TYPE` `const_eval_poly` queries across monomorphizations in one unit.
    boundary_kinds: FxHashMap<DefId, BoundaryKind>,
}

impl<'tcx> CguCx<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>, opts: &'static Opts) -> CguCx<'tcx> {
        CguCx {
            tcx,
            namer: Namer::new(tcx, opts.emit.names),
            items: Vec::new(),
            extra: Vec::new(),
            pending_defaults: Vec::new(),
            emitted: BTreeSet::new(),
            interns: Interns::new(),
            boundary_kinds: FxHashMap::default(),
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

    /// Opens a transactional [`TypeCx`] borrowing this unit's namer, interns, and boundary cache
    /// with compile-time exclusive borrows instead of runtime `RefCell` guards.
    pub(crate) fn type_cx(&mut self) -> TypeCx<'_, 'tcx> {
        TypeCx::new(
            self.tcx,
            &self.namer,
            &mut self.interns,
            &mut self.boundary_kinds,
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
        cgu_name: &str,
        crate_name: &str,
        identity: ObjectIdentity,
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
            cgu_name: cgu_name.to_owned(),
            crate_name: crate_name.to_owned(),
            items: self.items,
            identity,
            interns: self.interns,
        }
    }
}
