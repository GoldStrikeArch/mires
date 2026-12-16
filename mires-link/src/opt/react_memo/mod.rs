//! Whole-program React SSA memoization passes (Stage 2, before `plan_abi_phase_b2`):
//!
//! 1. **Zero-copy memo `HostBox` clone elision:** identifies memo cache slots (`c(N)`,
//!    `MemoCache::new_detached`, and private `KeyedCache` inner slot arrays — both inlined and
//!    behind internal `eval_slot`/`decode_cached` helpers) storing deeply-`Freeze`,
//!    no-observable-drop `HostBox<T>` values via pure structural clones, proves interprocedurally
//!    that the slot is exclusive and both miss/hit values are strictly read-only, and rewrites
//!    `BoxNew(clone(val))` -> `RawToJs(val)`, `get_cloned`/`BoxVal`/`BoxRef(clone)` ->
//!    `RawFromJs(raw)`, and `PartialEq` `BoxRef(prev, eq)` -> direct `eq(&RawFromJs(prev))`.
//! 2. **Custom-hook memoization:** discovers unconditional React hook-calling functions bottom-up
//!    on the `Callgraph` SCCs (starting from `module = "react"` `use*` hooks) that do not yet
//!    allocate a `react/compiler-runtime::c(N)` cache, identifies render-memoizable pure calls
//!    (including `HostBox::with_ref` / `mires.host.boxref` closures whose O(1) dep key is the
//!    `HostBox` handle plus captured deps), and wraps them in a `c(N)` cache check/store.
//! 3. **Verified event-only `Callback` stabilization:** identifies `c(N)` cache slots storing a
//!    callable `HostBox` (`Callback::new`), runs a fail-closed interprocedural escape audit
//!    proving the handle never reaches any React hook (`useEffect`, `useMemo`, etc.) or
//!    synchronous render invocation (flowing only into JSX props / JS event-handler callbacks),
//!    and rewrites `BoxNew(val)` to 2-arg `BoxNew(val, $[slot])` (`__rt.box_replace`), preserving
//!    exact JS `===` identity across re-renders while safely running drop glue on the prior closure.

mod analysis;
mod callbacks;
mod common;
mod custom_hooks;
mod eq_synth;
mod island;
mod keyed;
mod purity;
mod read_only;
mod scopes;
#[cfg(test)]
mod tests;
mod unbox_scalar;
mod zero_copy;

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{PreAbi, VerifiedFunc};
use crate::lower::js::host::ItemIndex;

pub(super) const MAX_INTERPROC_CALLBACK_STATES: usize = 1024;
pub(super) const MAX_CUSTOM_HOOK_DEPS: usize = 8;
pub(super) const MAX_RO_AUDIT_STATES: usize = 512;

/// Runs whole-program zero-copy memo `HostBox` clone elision (5.4), custom-hook memoization (5.2),
/// and verified event-only `Callback` stabilization (5.3) over `live` functions. Returns the set
/// of modified function names.
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let mut touched = zero_copy::elide_memo_host_box_clones(table, funcs, live, items, heap);
    let facts = analysis::analyze_program(table, funcs, live, items);
    touched.extend(custom_hooks::memoize_custom_hooks_with_facts(
        table, funcs, live, items, heap, &facts,
    ));
    touched.extend(scopes::memoize_c0_components_keeping_empty(
        table, funcs, live, items, heap, &facts,
    ));
    touched.extend(callbacks::stabilize_event_only_callbacks(
        table, funcs, live, items,
    ));
    touched.extend(keyed::memoize_keyed_lists(
        table, funcs, live, items, heap, &facts,
    ));
    touched.extend(scopes::strip_unused_c0_anchors(table, funcs, &facts));
    touched.extend(island::run(table, funcs, live, items, &facts));
    touched.extend(unbox_scalar::run(table, funcs, live, items));
    touched
}

/// Runs zero-copy memo `HostBox` clone elision before post-repr `o_group` so shrunk memo helpers
/// can be inlined and dead clones/drop-glues swept during `lane.O.post_repr`.
pub(crate) fn run_pre_post_repr_zero_copy(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    zero_copy::elide_memo_host_box_clones(table, funcs, live, items, heap)
}
