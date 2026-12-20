//! Shared whole-program and intra-function reactive SSA analysis for `mires-react`.
//!
//! Computes once per `react_memo::run` invocation over `PreAbi` JIR-R:
//! - React component `c(0)` placeholder anchors vs already-memoized `c(N>0)` functions
//! - Bottom-up `Callgraph::sccs` discovery of React hook callers, unconditional custom hooks,
//!   render-pure / arg-mut-pure / nontrivial helpers, JSX-producing functions, and stable hook
//!   return fields (`useState` setter, `useReducer` dispatch, `useRef`, `useId`, custom hooks)
//! - Field-precise read summaries for `HostIntrinsic::BoxRef` closures (`State<Struct>::with` /
//!   `Context<Struct>::with`)
//! - Type-level structural equality classification (`EqClass`) over `TypeTable` + `HeapPlan`
//! - Per-function reactivity (`stable_values`, raw JS export prop reads, dominators, loop nesting)

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph::{self, Callgraph};
use crate::analysis::heap::{
    global_vec_elem_ty, is_global_vec_ty, is_unsafe_cell_descriptor, ty_effectively_needs_drop,
    HeapPlan,
};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{BodySemantic, CallSemantic, ConstTree, StandardOperation, TypeId};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::callbacks::static_str_of;
use super::common::{
    blocks_in_loops, build_defs_and_uses, calls_hook_unconditionally, can_reach_return,
    const_u32_val, decode_extern_desc, is_any_ref_or_ptr, is_cacheable_result_ty,
    is_deeply_freeze_for_memo_elision, is_fieldless_comparable_enum, is_host_handle_like,
    is_jsx_element_creation_call, single_non_zst_field, DefsAndUses, SmallFieldPath,
};
use super::purity::{check_local_render_pure, LocalPurityInfo};

const MAX_EQ_DEPTH: u8 = 8;

/// Unconditional `react/compiler-runtime::c(0)` placeholder anchor emitted by `#[component]`
/// under SSA memoization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct C0Anchor {
    pub(super) block: RBlockId,
    pub(super) op_idx: usize,
    pub(super) result: Option<ValueId>,
}

/// Decomposed React 19 direct element literal (`{ $$typeof, type, key, ref, props }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReactElementObjLit {
    pub(super) tag_or_comp: ValueId,
    pub(super) key: ValueId,
    pub(super) props: ValueId,
}

/// Type-level structural equality strategy for dependency comparison and value-equality retention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EqClass {
    /// Zero-sized type (always equal).
    Zst,
    /// Rust integers (`u8..u128`, `i8..i128`, `usize`, `isize`), `bool`, `char`, or fieldless
    /// comparable enums — compared via `BinaryOp::Eq`.
    ScalarEq,
    /// IEEE-754 `f32`/`f64` — compared via `Object.is` (handles `NaN` and `-0`/`+0` soundly).
    FloatEq,
    /// Opaque JS handle (`JsValue`, `HostHandle`, `HostBox`, `Callback`, `State`, `Element`, etc.)
    /// — compared via `HostIntrinsic::StrictEq` (`===`).
    HandleStrictEq,
    /// `alloc::string::String` under `heap.native_string_enabled` — compared via `.s === .s`.
    NativeString,
    /// `alloc::vec::Vec<T>` under `heap.native_vec_enabled` whose element type `T` is recursively
    /// comparable and deeply-`Freeze` with no raw-layout drop.
    NativeVec(TypeId),
    /// Deeply-`Freeze`, no-raw-layout-drop struct, tuple, fixed array, or enum whose fields /
    /// variant payloads are all recursively comparable (`!= Opaque`).
    Structural,
    /// Unsupported for structural equality (`UnsafeCell`, refs, raw pointers, fn pointers, raw
    /// drop glue, unsized, or nesting depth exceeded).
    Opaque,
}

impl EqClass {
    pub(super) const fn is_comparable(self) -> bool {
        !matches!(self, Self::Opaque)
    }
}

/// Render-invariance summary of a React hook or hook-calling wrapper function's return value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum HookReturnSummary {
    /// Return value may change on any render.
    #[default]
    Reactive,
    /// Entire return value is guaranteed render-invariant (`useRef`, `useId`).
    AlwaysStable,
    /// Product return (e.g. `(State<T>, StateSetter<T>)` or `(Vec<Item>, StateSetter<u32>)`)
    /// where every field index in the set is guaranteed render-invariant across renders.
    StableFields(BTreeSet<u32>),
}

/// Field-projection summary for the `&T` input (`param[1]`) of a `HostIntrinsic::BoxRef` closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BoxRefReadSummary {
    /// Closure only reads this non-empty set of struct field paths from `*param[1]`, never letting
    /// `&T` escape whole.
    Fields(BTreeSet<SmallFieldPath>),
    /// Closure reads/passes `&T` as a whole (or uses unsupported projections).
    Whole,
}

/// Whole-program React SSA facts computed once over `live` functions.
pub(super) struct ProgramReactFacts {
    pub(super) graph: Callgraph,
    pub(super) c0_anchors: BTreeMap<JsName, C0Anchor>,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "retained in shared ProgramReactFacts and asserted in analysis unit tests"
        )
    )]
    pub(super) has_nonzero_cache: BTreeSet<JsName>,
    pub(super) calls_react_hook: BTreeSet<JsName>,
    pub(super) unconditional_custom_hooks: BTreeSet<JsName>,
    pub(super) hook_returns: BTreeMap<JsName, HookReturnSummary>,
    pub(super) render_pure: BTreeSet<JsName>,
    pub(super) arg_mut_pure: BTreeSet<JsName>,
    pub(super) nontrivial_fn: BTreeSet<JsName>,
    pub(super) produces_jsx: BTreeSet<JsName>,
    pub(super) reads_capacity: BTreeSet<JsName>,
    pub(super) boxref_field_reads: BTreeMap<JsName, BoxRefReadSummary>,
}

/// Intra-function reactivity and structural metadata for a component or custom hook.
pub(super) struct FunctionReactAnalysis {
    pub(super) du: DefsAndUses,
    pub(super) doms: Dominators,
    pub(super) in_loop: Vec<bool>,
    pub(super) stable_values: IndexVec<ValueId, bool>,
    pub(super) raw_prop_reads: BTreeMap<ValueId, (ValueId, StrId)>,
    pub(super) jsx_ops: BTreeSet<(RBlockId, usize)>,
}

/// Recognizes a React 19 direct element object literal `{ $$typeof, type, key, ref, props }`.
pub(super) fn match_react_element_objlit(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<ReactElementObjLit> {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::ObjLit) {
        return None;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 10 {
        return None;
    }
    let mut has_typeof = false;
    let mut has_ref = false;
    let mut tag_or_comp = None;
    let mut key = None;
    let mut props = None;
    for pair in args.as_chunks::<2>().0 {
        let k = static_str_of(func, interns, defs, pair[0])?;
        match k.as_str() {
            "$$typeof" => has_typeof = true,
            "type" => tag_or_comp = Some(pair[1]),
            "key" => key = Some(pair[1]),
            "ref" => has_ref = true,
            "props" => props = Some(pair[1]),
            _ => return None,
        }
    }
    if has_typeof && has_ref {
        Some(ReactElementObjLit {
            tag_or_comp: tag_or_comp?,
            key: key?,
            props: props?,
        })
    } else {
        None
    }
}

fn ty_needs_effective_drop(types: &TypeTable, heap: &HeapPlan, ty: TypeId) -> bool {
    ty_effectively_needs_drop(
        types,
        ty,
        heap.native_string_enabled,
        heap.native_vec_enabled && !heap.non_rc_raw_alloc_reachable,
    )
}

/// Classifies `ty` into its structural-equality strategy under `heap`.
pub(super) fn classify_eq_class(
    interns: &Interns,
    heap: &HeapPlan,
    ty: TypeId,
    depth: u8,
) -> EqClass {
    let types = &interns.types;
    let Some(desc) = types.get(ty) else {
        return EqClass::Opaque;
    };
    if desc.layout.is_zst() {
        return EqClass::Zst;
    }
    if is_unsafe_cell_descriptor(desc, interns) {
        return EqClass::Opaque;
    }
    if is_host_handle_like(types, ty) {
        return EqClass::HandleStrictEq;
    }
    if depth == 0 {
        return EqClass::Opaque;
    }
    if let Some(tf) = desc.js.transparent {
        return classify_eq_class(interns, heap, tf.ty, depth - 1);
    }
    if !desc.layout.is_sized() || desc.js.pointer_form.is_some() {
        return EqClass::Opaque;
    }
    match &desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } => EqClass::ScalarEq,
        TypeKind::Float(_) => EqClass::FloatEq,
        TypeKind::Never => EqClass::Zst,
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. } => EqClass::Opaque,
        TypeKind::Tuple(elems) => {
            if !is_deeply_freeze_for_memo_elision(types, ty, depth)
                || ty_needs_effective_drop(types, heap, ty)
            {
                return EqClass::Opaque;
            }
            if elems
                .iter()
                .all(|&e| classify_eq_class(interns, heap, e, depth - 1).is_comparable())
            {
                EqClass::Structural
            } else {
                EqClass::Opaque
            }
        }
        TypeKind::Array { element, .. } => {
            if !is_deeply_freeze_for_memo_elision(types, ty, depth)
                || ty_needs_effective_drop(types, heap, ty)
            {
                return EqClass::Opaque;
            }
            if classify_eq_class(interns, heap, *element, depth - 1).is_comparable() {
                EqClass::Structural
            } else {
                EqClass::Opaque
            }
        }
        TypeKind::Adt { kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return if heap.native_string_enabled {
                    EqClass::NativeString
                } else {
                    EqClass::Opaque
                };
            }
            if desc.candidate() == RepresentationCandidate::Vec {
                if !heap.native_vec_enabled || !is_global_vec_ty(types, ty) {
                    return EqClass::Opaque;
                }
                let Some(elem_ty) = global_vec_elem_ty(types, ty) else {
                    return EqClass::Opaque;
                };
                if (!types.is_zst(elem_ty)
                    && !is_deeply_freeze_for_memo_elision(types, elem_ty, depth - 1))
                    || ty_needs_effective_drop(types, heap, elem_ty)
                {
                    return EqClass::Opaque;
                }
                return if classify_eq_class(interns, heap, elem_ty, depth - 1).is_comparable() {
                    EqClass::NativeVec(elem_ty)
                } else {
                    EqClass::Opaque
                };
            }
            if is_fieldless_comparable_enum(types, ty) {
                return EqClass::ScalarEq;
            }
            if !is_deeply_freeze_for_memo_elision(types, ty, depth)
                || ty_needs_effective_drop(types, heap, ty)
            {
                return EqClass::Opaque;
            }
            match kind {
                AdtKind::Struct { fields, .. } => {
                    if fields
                        .iter()
                        .all(|f| classify_eq_class(interns, heap, f.ty, depth - 1).is_comparable())
                    {
                        EqClass::Structural
                    } else {
                        EqClass::Opaque
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.iter().all(|v| {
                        v.fields.iter().all(|f| {
                            classify_eq_class(interns, heap, f.ty, depth - 1).is_comparable()
                        })
                    }) {
                        EqClass::Structural
                    } else {
                        EqClass::Opaque
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => EqClass::Opaque,
            }
        }
        TypeKind::Slice(_)
        | TypeKind::Str
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. } => EqClass::Opaque,
    }
}

/// Finds an unconditional `c(0)` placeholder anchor dominating all returning blocks of `func`
/// (and reports whether any non-zero `c(N)` cache exists in `func`).
pub(super) fn inspect_memo_cache_anchors(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    in_loop: &[bool],
) -> (Option<C0Anchor>, bool) {
    let reach_ret = can_reach_return(func);
    let ret_blocks: Vec<RBlockId> = func
        .blocks
        .iter_enumerated()
        .filter_map(|(bi, b)| {
            (reach_ret[bi.0 as usize] && matches!(b.term, RTerm::Return(_))).then_some(bi)
        })
        .collect();

    let mut c0_anchor: Option<C0Anchor> = None;
    let mut has_nonzero = false;

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            let Some(size_arg) = is_memo_cache_alloc(op, interns) else {
                continue;
            };
            let size_const = const_u32_val(func, &interns.types, &du.defs, size_arg);
            if size_const == Some(0) {
                let dominates_all_rets = !in_loop[bi.0 as usize]
                    && !ret_blocks.is_empty()
                    && ret_blocks.iter().all(|&rb| doms.dominates(bi, rb));
                let result_unused = op
                    .result
                    .is_none_or(|r| !value_has_live_slot_or_escape(func, interns, du, r));
                if dominates_all_rets && result_unused && c0_anchor.is_none() {
                    c0_anchor = Some(C0Anchor {
                        block: bi,
                        op_idx: oi,
                        result: op.result,
                    });
                } else {
                    has_nonzero = true;
                }
            } else {
                has_nonzero = true;
            }
        }
        if let Some(inv) = block.invoke_op() {
            if is_memo_cache_alloc(inv, interns).is_some() {
                has_nonzero = true;
            }
        }
    }

    if has_nonzero {
        (None, true)
    } else {
        (c0_anchor, false)
    }
}

fn value_has_live_slot_or_escape(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::from([root]);
    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            return true;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].plain_ops.get(oi) else {
                return true;
            };
            match &op.kind {
                OpKind::Drop { .. } => {}
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return true;
                    };
                    let ok = interns
                        .types
                        .transparent_field(func.values[r].ty)
                        .and_then(|tf| fields.get(tf.field as usize))
                        .is_some_and(|&f| f == v);
                    if !ok {
                        return true;
                    }
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let ok = interns
                        .types
                        .transparent_field(func.values[v].ty)
                        .is_some_and(|tf| tf.field == *field);
                    if !ok {
                        return true;
                    }
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                _ => return true,
            }
        }
    }
    false
}

/// Classifies a direct `module = "react"` hook call's return stability.
pub(super) fn direct_react_hook_return_summary(
    op: &Op,
    interns: &Interns,
) -> Option<HookReturnSummary> {
    let desc = decode_extern_desc(op, interns)?;
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return None;
    };
    if spec.as_str() != "react" {
        return None;
    }
    match desc.name.as_str() {
        "useState" | "useReducer" | "useTransition" => {
            Some(HookReturnSummary::StableFields(BTreeSet::from([1])))
        }
        "useRef" | "useId" => Some(HookReturnSummary::AlwaysStable),
        name if super::common::is_react_hook_name(name) => Some(HookReturnSummary::Reactive),
        _ => None,
    }
}

/// Computes whole-program React SSA facts over `live` functions.
#[expect(
    clippy::too_many_lines,
    reason = "single whole-program SCC sweep for hooks, purity, JSX, capacity reads, and BoxRef field paths"
)]
pub(super) fn analyze_program(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> ProgramReactFacts {
    let interns_map: BTreeMap<JsName, &Interns> = live
        .iter()
        .filter_map(|name| {
            let interns = table.get(name)?.jir.interns()?;
            Some((name.clone(), interns))
        })
        .collect();
    let graph = callgraph::build(funcs, &interns_map);

    // 1. Discover `c(0)` anchors, `c(N>0)` caches, direct React hook callers, direct JSX creators,
    //    and direct capacity observers.
    let mut c0_anchors: BTreeMap<JsName, C0Anchor> = BTreeMap::new();
    let mut has_nonzero_cache: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_hook: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_jsx: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_reads_cap: BTreeSet<JsName> = BTreeSet::new();

    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let du = build_defs_and_uses(func);
        let doms = Dominators::of(func);
        let in_loop = blocks_in_loops(func);
        let (c0, nonzero) = inspect_memo_cache_anchors(func, interns, &du, &doms, &in_loop);
        if let Some(anchor) = c0 {
            c0_anchors.insert(name.clone(), anchor);
        }
        if nonzero {
            has_nonzero_cache.insert(name.clone());
        }
        let mut calls_h = false;
        let mut makes_jsx = false;
        let mut reads_cap = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if !calls_h && super::common::is_direct_react_hook_call(op, interns) {
                    calls_h = true;
                }
                if !makes_jsx
                    && (is_jsx_element_creation_call(op, interns)
                        || match_react_element_objlit(op, func, interns, &du.defs).is_some())
                {
                    makes_jsx = true;
                }
                if !reads_cap && op_directly_reads_capacity(op, func, interns) {
                    reads_cap = true;
                }
            }
        }
        if calls_h {
            direct_hook.insert(name.clone());
        }
        if makes_jsx {
            direct_jsx.insert(name.clone());
        }
        if reads_cap {
            direct_reads_cap.insert(name.clone());
        }
    }

    // 2. Propagate `calls_react_hook`, `produces_jsx`, and `reads_capacity` bottom-up on SCCs.
    //    `calls_react_hook` only follows *synchronous* call edges (direct `CallSemantic::Ordinary`
    //    calls and `HostIntrinsic::BoxRef` closures on reachable blocks), never deferred
    //    `HostIntrinsic::Once`/`Init`/`Callback` function references (e.g. `ToggleRow::__mires_component`).
    let mut sync_callees: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut extra_callees: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let doms = Dominators::of(func);
        let mut sync_c = Vec::new();
        let mut extra = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef) {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&clos) = args.get(1) {
                            if let Some(cfn) = super::common::resolve_closure_fn_name(
                                func.values[clos].ty,
                                interns,
                                items,
                            ) {
                                sync_c.push(cfn.clone());
                                extra.push(cfn);
                            }
                        }
                    }
                    continue;
                }
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(cname) = interns.str(*link_name) {
                        sync_c.push(JsName::new(cname.to_owned()));
                    }
                }
            }
        }
        if !sync_c.is_empty() {
            sync_callees.insert(name.clone(), sync_c);
        }
        if !extra.is_empty() {
            extra_callees.insert(name.clone(), extra);
        }
    }

    let mut calls_react_hook = direct_hook;
    let mut produces_jsx = direct_jsx;
    let mut reads_capacity = direct_reads_cap;
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            let mut scc_hook = scc.iter().any(|m| calls_react_hook.contains(m));
            let mut scc_jsx = scc.iter().any(|m| produces_jsx.contains(m));
            let mut scc_cap = scc.iter().any(|m| reads_capacity.contains(m));
            for m in scc {
                for c in sync_callees.get(m).into_iter().flatten() {
                    if calls_react_hook.contains(c) {
                        scc_hook = true;
                    }
                }
                let direct = graph.callees.get(m).into_iter().flatten();
                let implicit = extra_callees.get(m).into_iter().flatten();
                for c in direct.chain(implicit) {
                    if produces_jsx.contains(c) {
                        scc_jsx = true;
                    }
                    if reads_capacity.contains(c) {
                        scc_cap = true;
                    }
                }
            }
            for m in scc {
                if scc_hook
                    && !graph.recursive(m)
                    && scc.len() == 1
                    && calls_react_hook.insert(m.clone())
                {
                    progress = true;
                }
                if scc_jsx && produces_jsx.insert(m.clone()) {
                    progress = true;
                }
                if scc_cap && reads_capacity.insert(m.clone()) {
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    // 2b. Propagate `must_call_react_hook` bottom-up on non-recursive singleton SCCs.
    //     Unlike `calls_react_hook` (may-call), a function enters `must_call_react_hook` only when
    //     every normal-return path executes a direct React hook or a callee already in
    //     `must_call_react_hook`. Callers of conditionally-hooked wrappers (such as
    //     `mires_react::hooks::use_state` while `SSR_ACTIVE` is live) must fail closed rather than
    //     receiving an unguarded entry `react/compiler-runtime::c(N)` that crashes outside render.
    let mut must_call_react_hook: BTreeSet<JsName> = BTreeSet::new();
    for scc in &graph.sccs {
        if scc.len() != 1 {
            continue;
        }
        let name = &scc[0];
        if graph.recursive(name) || !calls_react_hook.contains(name) {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if calls_hook_unconditionally(func, interns, &must_call_react_hook) {
            must_call_react_hook.insert(name.clone());
        }
    }

    let unconditional_custom_hooks: BTreeSet<JsName> = live
        .iter()
        .filter(|name| {
            must_call_react_hook.contains(*name)
                && !c0_anchors.contains_key(*name)
                && !has_nonzero_cache.contains(*name)
                && !graph.recursive(name)
                && table.get(*name).is_some_and(|it| it.kind == ItemKind::Fn)
        })
        .cloned()
        .collect();

    // 3. Classify render-pure / arg-mut-pure / nontrivial helpers bottom-up across SCCs.
    let mut local_pure: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    for name in live {
        if calls_react_hook.contains(name)
            || c0_anchors.contains_key(name)
            || has_nonzero_cache.contains(name)
        {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        // Compiler-synthesized JS<->Rust value marshaling helpers (`mires.export.fromjs.v1` /
        // `mires.export.tojs.v1`) carry a dummy `abort` MIR body that is replaced during JS
        // lowering; they are pure value conversions over their input without external side effects.
        let body_semantic = table
            .get(name)
            .and_then(|it| it.jir.body())
            .and_then(|b| b.semantic());
        if matches!(body_semantic, Some(BodySemantic::JsMarshalFromJs)) {
            let nontrivial = !is_cacheable_result_ty(&interns.types, func.sig.result);
            local_pure.insert(
                name.clone(),
                LocalPurityInfo {
                    callees: Vec::new(),
                    nontrivial,
                    takes_mut_input: false,
                },
            );
            continue;
        }
        if matches!(body_semantic, Some(BodySemantic::JsMarshalToJs)) {
            let input_freeze = func.sig.arguments.first().is_some_and(|&arg_ty| {
                let pointee = match interns.types.get(arg_ty).map(|d| &d.kind) {
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }) => *pointee,
                    _ => arg_ty,
                };
                is_deeply_freeze_for_memo_elision(&interns.types, pointee, MAX_EQ_DEPTH)
            });
            if input_freeze {
                local_pure.insert(
                    name.clone(),
                    LocalPurityInfo {
                        callees: Vec::new(),
                        nontrivial: true,
                        takes_mut_input: false,
                    },
                );
                continue;
            }
        }
        if let Some(info) = check_local_render_pure(func, interns, items, funcs) {
            local_pure.insert(name.clone(), info);
        }
    }

    let mut arg_mut_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut render_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut nontrivial_fn: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| arg_mut_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_pure.contains_key(m)) {
                continue;
            }
            let all_callees_ok = scc.iter().all(|m| {
                local_pure[m]
                    .callees
                    .iter()
                    .all(|c| scc_set.contains(c) || arg_mut_pure.contains(c))
            });
            if all_callees_ok {
                let any_nontrivial = scc.len() > 1
                    || scc.iter().any(|m| {
                        let info = &local_pure[m];
                        info.nontrivial || info.callees.iter().any(|c| nontrivial_fn.contains(c))
                    });
                for m in scc {
                    if arg_mut_pure.insert(m.clone()) {
                        progress = true;
                    }
                    if !local_pure[m].takes_mut_input {
                        render_pure.insert(m.clone());
                    }
                    if any_nontrivial {
                        nontrivial_fn.insert(m.clone());
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // 4. Compute bottom-up `HookReturnSummary` for all non-recursive hook-calling wrappers.
    let mut hook_returns: BTreeMap<JsName, HookReturnSummary> = BTreeMap::new();
    for scc in &graph.sccs {
        if scc.len() != 1 {
            continue;
        }
        let name = &scc[0];
        if graph.recursive(name) || !calls_react_hook.contains(name) {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let summary = compute_hook_return_summary(func, interns, &hook_returns, &render_pure);
        if summary != HookReturnSummary::Reactive {
            hook_returns.insert(name.clone(), summary);
        }
    }

    // 5. Compute field-precise read summaries for 2-arg `arg_mut_pure` `BoxRef` closures.
    let mut boxref_candidates: BTreeSet<JsName> = BTreeSet::new();
    for extras in extra_callees.values() {
        for cfn in extras {
            if arg_mut_pure.contains(cfn) {
                boxref_candidates.insert(cfn.clone());
            }
        }
    }
    let mut boxref_field_reads: BTreeMap<JsName, BoxRefReadSummary> = BTreeMap::new();
    for name in boxref_candidates {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(&name), interns_map.get(&name)) else {
            continue;
        };
        let summary = compute_boxref_read_summary_interproc(
            func,
            interns,
            funcs,
            &interns_map,
            &arg_mut_pure,
        );
        boxref_field_reads.insert(name, summary);
    }

    ProgramReactFacts {
        graph,
        c0_anchors,
        has_nonzero_cache,
        calls_react_hook,
        unconditional_custom_hooks,
        hook_returns,
        render_pure,
        arg_mut_pure,
        nontrivial_fn,
        produces_jsx,
        reads_capacity,
        boxref_field_reads,
    }
}

fn op_directly_reads_capacity(op: &Op, func: &Func, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecCapacity),
            ..
        } => true,
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            let base_ty = interns.types.peeled(func.values[*base].ty);
            if let Some(desc) = interns.types.get(base_ty) {
                if desc.candidate() == RepresentationCandidate::String && *field == 1 {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Computes the intersection of stable field indices across all incoming arguments to a hook
/// return merge block parameter (e.g., SSR vs CSR branches of `use_state`/`use_reducer`).
fn intersect_param_stable_fields(
    args: &[ValueId],
    stable: &IndexVec<ValueId, bool>,
    stable_fields_of: &BTreeMap<ValueId, BTreeSet<u32>>,
) -> Option<BTreeSet<u32>> {
    let mut common: Option<BTreeSet<u32>> = None;
    for &arg in args {
        if stable[arg] {
            continue;
        }
        let sf = stable_fields_of.get(&arg)?;
        common = Some(match common {
            None => sf.clone(),
            Some(prev) => prev.intersection(sf).copied().collect(),
        });
    }
    common.filter(|sf| !sf.is_empty())
}

/// Computes `HookReturnSummary` for a hook-calling wrapper function by tracking render-invariant
/// SSA values forward across blocks, cells, and field projections.
#[expect(
    clippy::too_many_lines,
    reason = "forward fixpoint over JIR-R ops, cells, and block params for hook return stability"
)]
fn compute_hook_return_summary(
    func: &Func,
    interns: &Interns,
    callee_returns: &BTreeMap<JsName, HookReturnSummary>,
    render_pure: &BTreeSet<JsName>,
) -> HookReturnSummary {
    let du = build_defs_and_uses(func);
    let types = &interns.types;
    let n_vals = func.values.len();
    let n_cells = func.cells.len();

    let mut stable: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut stable_fields_of: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();
    let mut cell_stores: IndexVec<CellId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut val_mutated_in_place: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } => cell_stores[*cell].push(*v),
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    val_mutated_in_place[*base] = true;
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                } if *mutable
                    || !is_deeply_freeze_for_memo_elision(
                        types,
                        func.cells[*cell].ty,
                        MAX_EQ_DEPTH,
                    ) =>
                {
                    cell_mutated_in_place[*cell] = true;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    mutable,
                    ..
                } if *mutable
                    || !is_deeply_freeze_for_memo_elision(
                        types,
                        func.values[*v].ty,
                        MAX_EQ_DEPTH,
                    ) =>
                {
                    val_mutated_in_place[*v] = true;
                }
                _ => {}
            }
        }
    }

    // Track incoming arguments to block parameters (other than entry block params).
    let mut param_in: IndexVec<ValueId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_vals);
    for block in &func.blocks {
        block.term.for_each_target(|t| {
            let target_params = &func.blocks[t.block].params;
            for (&arg, &param) in t.args.iter().zip(target_params.iter()) {
                param_in[param].push(arg);
            }
        });
    }

    let mut cell_stable: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !stable[p] && !val_mutated_in_place[p] && !param_in[p].is_empty() {
                        let first = param_in[p][0];
                        if stable[first] && param_in[p].iter().all(|&a| a == first) {
                            stable[p] = true;
                            changed = true;
                        } else if let Some(sf) =
                            intersect_param_stable_fields(&param_in[p], &stable, &stable_fields_of)
                        {
                            if stable_fields_of.get(&p) != Some(&sf) {
                                stable_fields_of.insert(p, sf);
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if stable[res] || val_mutated_in_place[res] {
                    continue;
                }
                let next_stable = match &op.kind {
                    OpKind::Const(_) => true,
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                        if let Some(sf) = stable_fields_of.get(s).cloned() {
                            if stable_fields_of.get(&res) != Some(&sf) {
                                stable_fields_of.insert(res, sf);
                                changed = true;
                            }
                        }
                        stable[*s]
                    }
                    OpKind::Unary { v, .. } => stable[*v],
                    OpKind::Binary { l, r, .. } => stable[*l] && stable[*r],
                    OpKind::CellLoad(c) => cell_stable[*c],
                    OpKind::Aggregate {
                        variant: 0, fields, ..
                    } => {
                        let mut sf = BTreeSet::new();
                        let mut all_stable = true;
                        for (i, &f) in fields.iter().enumerate() {
                            if stable[f] || types.is_zst(func.values[f].ty) {
                                sf.insert(i as u32);
                            } else {
                                all_stable = false;
                            }
                        }
                        if !all_stable && !sf.is_empty() && stable_fields_of.get(&res) != Some(&sf)
                        {
                            stable_fields_of.insert(res, sf);
                            changed = true;
                        }
                        all_stable
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        stable[*base]
                            || stable_fields_of
                                .get(base)
                                .is_some_and(|sf| sf.contains(field))
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            match intr {
                                HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                                | HostIntrinsic::Init
                                | HostIntrinsic::Once => true,
                                HostIntrinsic::SlotGet if args.len() == 2 => {
                                    let base = args[0];
                                    if stable[base] {
                                        true
                                    } else if let Some(idx) =
                                        const_u32_val(func, types, &du.defs, args[1])
                                    {
                                        u32::try_from(idx).ok().is_some_and(|u| {
                                            stable_fields_of
                                                .get(&base)
                                                .is_some_and(|sf| sf.contains(&u))
                                        })
                                    } else {
                                        false
                                    }
                                }
                                HostIntrinsic::ArrLit => {
                                    let mut sf = BTreeSet::new();
                                    let mut all_stable = true;
                                    for (i, &a) in args.iter().enumerate() {
                                        if stable[a] || types.is_zst(func.values[a].ty) {
                                            sf.insert(i as u32);
                                        } else {
                                            all_stable = false;
                                        }
                                    }
                                    if !all_stable
                                        && !sf.is_empty()
                                        && stable_fields_of.get(&res) != Some(&sf)
                                    {
                                        stable_fields_of.insert(res, sf);
                                        changed = true;
                                    }
                                    all_stable
                                }
                                HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                                | HostIntrinsic::ObjLit
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::Add => args.iter().all(|&a| stable[a]),
                                _ => false,
                            }
                        } else if let Some(summary) = direct_react_hook_return_summary(op, interns)
                        {
                            match summary {
                                HookReturnSummary::AlwaysStable => true,
                                HookReturnSummary::StableFields(sf) => {
                                    if stable_fields_of.get(&res) != Some(&sf) {
                                        stable_fields_of.insert(res, sf);
                                        changed = true;
                                    }
                                    false
                                }
                                HookReturnSummary::Reactive => false,
                            }
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(cname) = interns.str(*link_name) {
                                let jn = JsName::new(cname.to_owned());
                                if let Some(summary) = callee_returns.get(&jn) {
                                    match summary {
                                        HookReturnSummary::AlwaysStable => true,
                                        HookReturnSummary::StableFields(sf) => {
                                            if stable_fields_of.get(&res) != Some(sf) {
                                                stable_fields_of.insert(res, sf.clone());
                                                changed = true;
                                            }
                                            false
                                        }
                                        HookReturnSummary::Reactive => false,
                                    }
                                } else {
                                    matches!(semantic, CallSemantic::Ordinary)
                                        && render_pure.contains(&jn)
                                        && args.iter().all(|&a| stable[a])
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if next_stable {
                    stable[res] = true;
                    changed = true;
                }
            }
        }
        for (ci, stores) in cell_stores.iter_enumerated() {
            if !cell_stable[ci]
                && !cell_mutated_in_place[ci]
                && !stores.is_empty()
                && stores.iter().all(|&v| stable[v])
            {
                cell_stable[ci] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let reach_ret = can_reach_return(func);
    let mut ret_vals = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        if let RTerm::Return(Some(rv)) = block.term {
            ret_vals.push(rv);
        }
    }
    if ret_vals.is_empty() {
        return HookReturnSummary::Reactive;
    }
    if ret_vals.iter().all(|&rv| stable[rv]) {
        return HookReturnSummary::AlwaysStable;
    }

    let mut common_fields: Option<BTreeSet<u32>> = None;
    for rv in ret_vals {
        let mut rv_fields: Option<BTreeSet<u32>> = stable_fields_of.get(&rv).cloned();
        if rv_fields.is_none() {
            if let Some((bi, oi)) = du.defs[rv] {
                if let OpKind::Aggregate {
                    variant: 0, fields, ..
                } = &func.blocks[bi].plain_ops[oi].kind
                {
                    let sf: BTreeSet<u32> = fields
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &f)| {
                            (stable[f] && !types.is_zst(func.values[f].ty)).then_some(i as u32)
                        })
                        .collect();
                    if !sf.is_empty() {
                        rv_fields = Some(sf);
                    }
                }
            }
        }
        let Some(sf) = rv_fields else {
            return HookReturnSummary::Reactive;
        };
        common_fields = Some(match common_fields {
            None => sf,
            Some(prev) => prev.intersection(&sf).copied().collect(),
        });
    }
    match common_fields {
        Some(sf) if !sf.is_empty() => HookReturnSummary::StableFields(sf),
        _ => HookReturnSummary::Reactive,
    }
}

/// Analyzes the `&T` parameter (`params[1]`) of a 2-arg `HostIntrinsic::BoxRef` closure to
/// determine whether it only projects a finite set of struct fields from `*param[1]` (recursing
/// interprocedurally through pure single-arg forwarding callees such as `HostBox::with_ref`
/// user-closure calls).
pub(super) fn compute_boxref_read_summary_interproc(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    arg_mut_pure: &BTreeSet<JsName>,
) -> BoxRefReadSummary {
    let mut visited = BTreeSet::new();
    compute_param_field_reads(
        func,
        interns,
        funcs,
        interns_map,
        arg_mut_pure,
        1,
        4,
        &mut visited,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "tracks struct field projections of a `&T` parameter through local ops and pure callees"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "interprocedural field-read audit threads program maps, param index, recursion depth, and cycle guard"
)]
fn compute_param_field_reads(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    arg_mut_pure: &BTreeSet<JsName>,
    param_idx: usize,
    depth: u8,
    visited: &mut BTreeSet<(JsName, usize)>,
) -> BoxRefReadSummary {
    let params = func.params();
    let Some(&val_ref) = params.get(param_idx) else {
        return BoxRefReadSummary::Whole;
    };
    let types = &interns.types;
    let raw_param_ty = types.peeled(func.values[val_ref].ty);
    // Closures in `FnOnce::call_once` / `Fn::call` sometimes pack `(&T,)` as a 1-tuple.
    let (is_one_tuple, ref_ty) = match types.get(raw_param_ty).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => (true, types.peeled(elems[0])),
        _ => (false, raw_param_ty),
    };
    let pointee_ty = match types.get(ref_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return BoxRefReadSummary::Whole,
    };
    let is_multi_field_struct = matches!(
        types.get(types.peeled(pointee_ty)).map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) if fields.iter().filter(|f| !types.is_zst(f.ty)).count() >= 2
    );
    if !is_multi_field_struct {
        return BoxRefReadSummary::Whole;
    }

    let du = build_defs_and_uses(func);
    let reach_ret = can_reach_return(func);

    // Precompute single-store cells so `CellStore`/`CellLoad` of `&T` tracks cleanly.
    let mut cell_stores: IndexVec<CellId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.cells.len());
    let mut cell_loads: IndexVec<CellId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.cells.len());
    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } => cell_stores[*cell].push(*v),
                OpKind::CellLoad(cell) => {
                    if let Some(r) = op.result {
                        cell_loads[*cell].push(r);
                    }
                }
                _ => {}
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TrackedRef {
        /// `(&T,)` 1-tuple wrapper around `&T` — ONLY `Field(0)` unwraps it to `Path([])`.
        OneTuple,
        /// Value at `SmallFieldPath` relative to `*val_ref`.
        Path(SmallFieldPath),
    }

    let mut tracked: BTreeMap<ValueId, TrackedRef> = BTreeMap::new();
    let mut queue: Vec<ValueId> = vec![val_ref];
    tracked.insert(
        val_ref,
        if is_one_tuple {
            TrackedRef::OneTuple
        } else {
            TrackedRef::Path(SmallFieldPath::empty())
        },
    );
    let mut read_paths: BTreeSet<SmallFieldPath> = BTreeSet::new();

    while let Some(v) = queue.pop() {
        let cur_ref = tracked[&v];
        if du.term_uses[v] {
            let mut non_edge_term_use = false;
            for (bi, block) in func.blocks.iter_enumerated() {
                if !reach_ret[bi.0 as usize] {
                    continue;
                }
                match &block.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => {
                        non_edge_term_use = true;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == v => {
                        non_edge_term_use = true;
                    }
                    _ => {}
                }
                block.term.for_each_target(|t| {
                    if !reach_ret[t.block.0 as usize] {
                        return;
                    }
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if let Some(&prev) = tracked.get(&param) {
                                    if prev != cur_ref {
                                        non_edge_term_use = true;
                                    }
                                } else {
                                    tracked.insert(param, cur_ref);
                                    queue.push(param);
                                }
                            } else {
                                non_edge_term_use = true;
                            }
                        }
                    }
                });
            }
            if non_edge_term_use {
                match cur_ref {
                    TrackedRef::OneTuple => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) if p.is_empty() => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) => {
                        read_paths.insert(p);
                    }
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            if !reach_ret[bi.0 as usize] {
                continue;
            }
            let Some(op) = func.blocks[bi].op(oi) else {
                match cur_ref {
                    TrackedRef::OneTuple => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) if p.is_empty() => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) => {
                        read_paths.insert(p);
                    }
                }
                continue;
            };
            match &op.kind {
                OpKind::Drop { .. } => {}
                OpKind::CellStore { cell, v: sv } if *sv == v => {
                    if cell_stores[*cell].len() != 1 {
                        match cur_ref {
                            TrackedRef::OneTuple => return BoxRefReadSummary::Whole,
                            TrackedRef::Path(p) if p.is_empty() => return BoxRefReadSummary::Whole,
                            TrackedRef::Path(p) => {
                                read_paths.insert(p);
                            }
                        }
                        continue;
                    }
                    for &loaded in &cell_loads[*cell] {
                        if let Some(&prev) = tracked.get(&loaded) {
                            if prev != cur_ref {
                                return BoxRefReadSummary::Whole;
                            }
                        } else {
                            tracked.insert(loaded, cur_ref);
                            queue.push(loaded);
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let Some(r) = op.result else {
                        return BoxRefReadSummary::Whole;
                    };
                    if let Some(&prev) = tracked.get(&r) {
                        if prev != cur_ref {
                            return BoxRefReadSummary::Whole;
                        }
                    } else {
                        tracked.insert(r, cur_ref);
                        queue.push(r);
                    }
                }
                OpKind::Deref(s) if *s == v => {
                    let Some(r) = op.result else {
                        return BoxRefReadSummary::Whole;
                    };
                    match cur_ref {
                        TrackedRef::OneTuple => return BoxRefReadSummary::Whole,
                        TrackedRef::Path(cur_path) if cur_path.is_empty() => {
                            if let Some(&prev) = tracked.get(&r) {
                                if prev != cur_ref {
                                    return BoxRefReadSummary::Whole;
                                }
                            } else {
                                tracked.insert(r, cur_ref);
                                queue.push(r);
                            }
                        }
                        TrackedRef::Path(cur_path) => {
                            read_paths.insert(cur_path);
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    if cur_ref == TrackedRef::OneTuple {
                        if *field != 0 {
                            return BoxRefReadSummary::Whole;
                        }
                        let Some(r) = op.result else {
                            return BoxRefReadSummary::Whole;
                        };
                        let unwrapped = TrackedRef::Path(SmallFieldPath::empty());
                        if let Some(&prev) = tracked.get(&r) {
                            if prev != unwrapped {
                                return BoxRefReadSummary::Whole;
                            }
                        } else {
                            tracked.insert(r, unwrapped);
                            queue.push(r);
                        }
                        continue;
                    }
                    let TrackedRef::Path(cur_path) = cur_ref else {
                        return BoxRefReadSummary::Whole;
                    };
                    let Some(next) = cur_path.push(*field) else {
                        if cur_path.is_empty() {
                            return BoxRefReadSummary::Whole;
                        }
                        read_paths.insert(cur_path);
                        continue;
                    };
                    if let Some(r) = op.result {
                        let r_ty = types.peeled(func.values[r].ty);
                        let can_refine = matches!(
                            types.get(r_ty).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Struct { fields, .. },
                                ..
                            }) if fields.iter().filter(|f| !types.is_zst(f.ty)).count() >= 2
                        ) && !is_global_vec_ty(types, r_ty)
                            && types
                                .get(r_ty)
                                .is_none_or(|d| d.candidate() != RepresentationCandidate::String);
                        if can_refine {
                            let next_ref = TrackedRef::Path(next);
                            if let Some(&prev) = tracked.get(&r) {
                                if prev != next_ref {
                                    read_paths.insert(next);
                                }
                            } else {
                                tracked.insert(r, next_ref);
                                queue.push(r);
                            }
                        } else {
                            read_paths.insert(next);
                        }
                    } else {
                        read_paths.insert(next);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path: projs,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    path: projs,
                    ..
                } if *base == v => {
                    let TrackedRef::Path(cur_path) = cur_ref else {
                        return BoxRefReadSummary::Whole;
                    };
                    let mut next = cur_path;
                    let mut saw_field = !cur_path.is_empty();
                    let mut ok = true;
                    for proj in projs {
                        match proj {
                            Proj::Deref if !saw_field => {}
                            Proj::Field { field: f, .. } => {
                                let Some(pushed) = next.push(*f) else {
                                    ok = false;
                                    break;
                                };
                                next = pushed;
                                saw_field = true;
                            }
                            _ => {
                                if !saw_field {
                                    return BoxRefReadSummary::Whole;
                                }
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !saw_field {
                        if let Some(r) = op.result {
                            let next_ref = TrackedRef::Path(next);
                            if let Some(&prev) = tracked.get(&r) {
                                if prev != next_ref {
                                    return BoxRefReadSummary::Whole;
                                }
                            } else {
                                tracked.insert(r, next_ref);
                                queue.push(r);
                            }
                        }
                    } else if ok {
                        read_paths.insert(next);
                    } else {
                        read_paths.insert(cur_path);
                    }
                }
                OpKind::Aggregate { fields, .. }
                    if cur_ref == TrackedRef::Path(SmallFieldPath::empty())
                        && fields.len() == 1
                        && fields[0] == v =>
                {
                    if let Some(r) = op.result {
                        if matches!(
                            types.get(types.peeled(func.values[r].ty)).map(|d| &d.kind),
                            Some(TypeKind::Tuple(elems)) if elems.len() == 1
                        ) {
                            if let Some(&prev) = tracked.get(&r) {
                                if prev != TrackedRef::OneTuple {
                                    return BoxRefReadSummary::Whole;
                                }
                            } else {
                                tracked.insert(r, TrackedRef::OneTuple);
                                queue.push(r);
                            }
                            continue;
                        }
                    }
                    return BoxRefReadSummary::Whole;
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } if matches!(
                    cur_ref,
                    TrackedRef::OneTuple | TrackedRef::Path(SmallFieldPath { len: 0, .. })
                ) && depth > 0 =>
                {
                    let Some(cname_str) = interns.str(*link_name) else {
                        return BoxRefReadSummary::Whole;
                    };
                    let cname = JsName::new(cname_str.to_owned());
                    if !arg_mut_pure.contains(&cname) {
                        return BoxRefReadSummary::Whole;
                    }
                    let (Some(Ok(cfunc)), Some(&cinterns)) =
                        (funcs.get(&cname), interns_map.get(&cname))
                    else {
                        return BoxRefReadSummary::Whole;
                    };
                    for (ai, &a) in args.iter().enumerate() {
                        if a != v {
                            continue;
                        }
                        if !visited.insert((cname.clone(), ai)) {
                            return BoxRefReadSummary::Whole;
                        }
                        let sub = compute_param_field_reads(
                            cfunc,
                            cinterns,
                            funcs,
                            interns_map,
                            arg_mut_pure,
                            ai,
                            depth - 1,
                            visited,
                        );
                        visited.remove(&(cname.clone(), ai));
                        match sub {
                            BoxRefReadSummary::Whole => return BoxRefReadSummary::Whole,
                            BoxRefReadSummary::Fields(sub_paths) => {
                                read_paths.extend(sub_paths);
                            }
                        }
                    }
                }
                _ => match cur_ref {
                    TrackedRef::OneTuple => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) if p.is_empty() => return BoxRefReadSummary::Whole,
                    TrackedRef::Path(p) => {
                        read_paths.insert(p);
                    }
                },
            }
        }
    }

    if read_paths.is_empty() {
        BoxRefReadSummary::Whole
    } else {
        BoxRefReadSummary::Fields(read_paths)
    }
}

/// Resolves the `TypeId` reached by walking `path` from a struct `base_ty`.
pub(super) fn field_path_ty(
    types: &TypeTable,
    mut ty: TypeId,
    path: &SmallFieldPath,
) -> Option<TypeId> {
    for &field_idx in &path.fields[..usize::from(path.len)] {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                ty = fields.get(field_idx as usize)?.ty;
            }
            TypeKind::Tuple(elems) => {
                ty = *elems.get(field_idx as usize)?;
            }
            _ => return None,
        }
    }
    Some(ty)
}

impl FunctionReactAnalysis {
    /// Runs intra-function reactive analysis on a single component or custom hook `func`.
    #[expect(
        clippy::too_many_lines,
        reason = "intra-function stability, raw-prop read, and JSX op classification over JIR-R"
    )]
    pub(super) fn analyze(
        func: &Func,
        interns: &Interns,
        items: &ItemIndex,
        facts: &ProgramReactFacts,
    ) -> Self {
        let du = build_defs_and_uses(func);
        let doms = Dominators::of(func);
        let in_loop = blocks_in_loops(func);
        let types = &interns.types;
        let n_vals = func.values.len();
        let n_cells = func.cells.len();

        let mut raw_prop_reads: BTreeMap<ValueId, (ValueId, StrId)> = BTreeMap::new();
        let mut jsx_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

        // Detect exported wrapper raw prop reads: `PropGet(param_or_peel, const_str)` in entry.
        let mut param_aliases: BTreeSet<ValueId> = func.params().iter().copied().collect();
        for _ in 0..4 {
            let mut added = false;
            for block in &func.blocks {
                for op in &block.plain_ops {
                    let Some(res) = op.result else { continue };
                    if param_aliases.contains(&res) {
                        continue;
                    }
                    let is_alias = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => param_aliases.contains(s),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            param_aliases.contains(base)
                                && single_non_zst_field(types, func.values[*base].ty)
                                    .is_some_and(|(f, _)| f == *field)
                        }
                        OpKind::Call { args, .. }
                            if matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                            ) =>
                        {
                            args.first().is_some_and(|a| param_aliases.contains(a))
                        }
                        _ => false,
                    };
                    if is_alias && param_aliases.insert(res) {
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }

        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet) {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if args.len() == 2 && param_aliases.contains(&args[0]) {
                                if let Some(key_sid) = static_str_id_of(func, &du.defs, args[1]) {
                                    raw_prop_reads.insert(res, (args[0], key_sid));
                                }
                            }
                        }
                    }
                }
                if op_produces_jsx(op, func, interns, &du.defs, items, facts) {
                    jsx_ops.insert((bi, oi));
                }
            }
            if let Some(inv) = block.invoke_op() {
                let inv_oi = block.plain_ops.len();
                if let Some(res) = inv.result {
                    if call_host_intrinsic(inv, interns) == Some(HostIntrinsic::PropGet) {
                        if let OpKind::Call { args, .. } = &inv.kind {
                            if args.len() == 2 && param_aliases.contains(&args[0]) {
                                if let Some(key_sid) = static_str_id_of(func, &du.defs, args[1]) {
                                    raw_prop_reads.insert(res, (args[0], key_sid));
                                }
                            }
                        }
                    }
                }
                if op_produces_jsx(inv, func, interns, &du.defs, items, facts) {
                    jsx_ops.insert((bi, inv_oi));
                }
            }
        }

        // Propagate render-invariant (`stable_values`) forward through ops, cells, and block params.
        let mut stable_values: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        let mut stable_fields_of: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();
        let mut cell_stores: IndexVec<CellId, Vec<ValueId>> =
            IndexVec::from_elem(Vec::new(), n_cells);
        let mut param_in: IndexVec<ValueId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_vals);
        let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
        let mut val_mutated_in_place: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => cell_stores[*cell].push(*v),
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        val_mutated_in_place[*base] = true;
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        mutable,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        mutable,
                        ..
                    } if *mutable
                        || !is_deeply_freeze_for_memo_elision(
                            types,
                            func.cells[*cell].ty,
                            MAX_EQ_DEPTH,
                        ) =>
                    {
                        cell_mutated_in_place[*cell] = true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        mutable,
                        ..
                    } if *mutable
                        || !is_deeply_freeze_for_memo_elision(
                            types,
                            func.values[*v].ty,
                            MAX_EQ_DEPTH,
                        ) =>
                    {
                        val_mutated_in_place[*v] = true;
                    }
                    _ => {}
                }
            }
            block.term.for_each_target(|t| {
                let target_params = &func.blocks[t.block].params;
                for (&arg, &param) in t.args.iter().zip(target_params.iter()) {
                    param_in[param].push(arg);
                }
            });
        }
        let mut cell_stable: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);

        for _ in 0..8 {
            let mut changed = false;
            for (bi, block) in func.blocks.iter_enumerated() {
                if bi != RBlockId(0) {
                    for &p in &block.params {
                        if !stable_values[p] && !val_mutated_in_place[p] && !param_in[p].is_empty()
                        {
                            let first = param_in[p][0];
                            if stable_values[first] && param_in[p].iter().all(|&a| a == first) {
                                stable_values[p] = true;
                                changed = true;
                            }
                        }
                    }
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if stable_values[res] || val_mutated_in_place[res] {
                        continue;
                    }
                    let next_stable = match &op.kind {
                        OpKind::Const(_) => true,
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                            if let Some(sf) = stable_fields_of.get(s).cloned() {
                                if stable_fields_of.get(&res) != Some(&sf) {
                                    stable_fields_of.insert(res, sf);
                                    changed = true;
                                }
                            }
                            stable_values[*s]
                        }
                        OpKind::Unary { v, .. }
                        | OpKind::Repeat { v, .. }
                        | OpKind::Discriminant(v) => stable_values[*v],
                        OpKind::Binary { l, r, .. } => stable_values[*l] && stable_values[*r],
                        OpKind::SliceView { ptr, len } => {
                            stable_values[*ptr] && stable_values[*len]
                        }
                        OpKind::CellLoad(c) => cell_stable[*c],
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } => cell_stable[*c],
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            ..
                        } => stable_values[*v],
                        OpKind::Aggregate {
                            variant: 0, fields, ..
                        } => {
                            let mut sf = BTreeSet::new();
                            let mut all_stable = true;
                            for (i, &f) in fields.iter().enumerate() {
                                if stable_values[f] || types.is_zst(func.values[f].ty) {
                                    sf.insert(i as u32);
                                } else {
                                    all_stable = false;
                                }
                            }
                            if !all_stable
                                && !sf.is_empty()
                                && stable_fields_of.get(&res) != Some(&sf)
                            {
                                stable_fields_of.insert(res, sf);
                                changed = true;
                            }
                            all_stable
                        }
                        OpKind::Aggregate { fields, .. } => fields
                            .iter()
                            .all(|&f| stable_values[f] || types.is_zst(func.values[f].ty)),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            stable_values[*base]
                                || stable_fields_of
                                    .get(base)
                                    .is_some_and(|sf| sf.contains(field))
                        }
                        OpKind::Field { base, .. } | OpKind::Deref(base) => stable_values[*base],
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if let Some(intr) = call_host_intrinsic(op, interns) {
                                match intr {
                                    HostIntrinsic::Undefined
                                    | HostIntrinsic::Null
                                    | HostIntrinsic::Init
                                    | HostIntrinsic::Once => true,
                                    HostIntrinsic::SlotGet if args.len() == 2 => {
                                        let base = args[0];
                                        if stable_values[base] {
                                            true
                                        } else if let Some(idx) =
                                            const_u32_val(func, types, &du.defs, args[1])
                                        {
                                            u32::try_from(idx).ok().is_some_and(|u| {
                                                stable_fields_of
                                                    .get(&base)
                                                    .is_some_and(|sf| sf.contains(&u))
                                            })
                                        } else {
                                            false
                                        }
                                    }
                                    HostIntrinsic::ArrLit => {
                                        let mut sf = BTreeSet::new();
                                        let mut all_stable = true;
                                        for (i, &a) in args.iter().enumerate() {
                                            if stable_values[a] || types.is_zst(func.values[a].ty) {
                                                sf.insert(i as u32);
                                            } else {
                                                all_stable = false;
                                            }
                                        }
                                        if !all_stable
                                            && !sf.is_empty()
                                            && stable_fields_of.get(&res) != Some(&sf)
                                        {
                                            stable_fields_of.insert(res, sf);
                                            changed = true;
                                        }
                                        all_stable
                                    }
                                    HostIntrinsic::Erase
                                    | HostIntrinsic::Read
                                    | HostIntrinsic::RawToJs
                                    | HostIntrinsic::RawFromJs
                                    | HostIntrinsic::ObjLit
                                    | HostIntrinsic::StrictEq
                                    | HostIntrinsic::Add
                                    | HostIntrinsic::VecArr
                                    | HostIntrinsic::BoxNew
                                    | HostIntrinsic::Callback0
                                    | HostIntrinsic::Callback1
                                    | HostIntrinsic::Callback2
                                    | HostIntrinsic::Callback3
                                    | HostIntrinsic::Callback4 => {
                                        args.iter().all(|&a| stable_values[a])
                                    }
                                    _ => false,
                                }
                            } else if let Some(summary) =
                                direct_react_hook_return_summary(op, interns)
                            {
                                match summary {
                                    HookReturnSummary::AlwaysStable => true,
                                    HookReturnSummary::StableFields(sf) => {
                                        if stable_fields_of.get(&res) != Some(&sf) {
                                            stable_fields_of.insert(res, sf);
                                            changed = true;
                                        }
                                        false
                                    }
                                    HookReturnSummary::Reactive => false,
                                }
                            } else if is_jsx_element_creation_call(op, interns) {
                                args.iter().all(|&a| stable_values[a])
                            } else if matches!(semantic, CallSemantic::GlobalAllocator) {
                                args.iter().all(|&a| stable_values[a])
                            } else if matches!(semantic, CallSemantic::Standard(_)) {
                                !args.iter().any(|&a| {
                                    super::common::is_mut_ref_or_mut_ptr(types, func.values[a].ty)
                                }) && args.iter().all(|&a| stable_values[a])
                            } else if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    let jn = JsName::new(cname.to_owned());
                                    if let Some(summary) = facts.hook_returns.get(&jn) {
                                        match summary {
                                            HookReturnSummary::AlwaysStable => true,
                                            HookReturnSummary::StableFields(sf) => {
                                                if stable_fields_of.get(&res) != Some(sf) {
                                                    stable_fields_of.insert(res, sf.clone());
                                                    changed = true;
                                                }
                                                false
                                            }
                                            HookReturnSummary::Reactive => false,
                                        }
                                    } else {
                                        matches!(semantic, CallSemantic::Ordinary)
                                            && facts.render_pure.contains(&jn)
                                            && args.iter().all(|&a| stable_values[a])
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if next_stable {
                        stable_values[res] = true;
                        changed = true;
                    }
                }
            }
            for (ci, stores) in cell_stores.iter_enumerated() {
                if !cell_stable[ci]
                    && !cell_mutated_in_place[ci]
                    && !stores.is_empty()
                    && stores.iter().all(|&v| stable_values[v])
                {
                    cell_stable[ci] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            du,
            doms,
            in_loop,
            stable_values,
            raw_prop_reads,
            jsx_ops,
        }
    }
}

fn static_str_id_of(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<StrId> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        match &func.blocks[bi].plain_ops[oi].kind {
            OpKind::Const(ConstTree::Str(sid)) => return Some(*sid),
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            _ => return None,
        }
    }
    None
}

/// JSX roots can bypass the ordinary call purity check. A helper can reach JSX through
/// a callback (e.g. `useMemo`) while still needing to run its hooks on every render.
pub(super) fn op_produces_jsx(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> bool {
    if is_jsx_element_creation_call(op, interns)
        || match_react_element_objlit(op, func, interns, defs).is_some()
    {
        return true;
    }
    let OpKind::Call { callee, args, .. } = &op.kind else {
        return false;
    };
    let jsx_without_hooks =
        |name: &JsName| facts.produces_jsx.contains(name) && !facts.calls_react_hook.contains(name);
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef) {
        if let Some(&clos) = args.get(1) {
            if let Some(cfn) =
                super::common::resolve_closure_fn_name(func.values[clos].ty, interns, items)
            {
                return jsx_without_hooks(&cfn);
            }
        }
        return false;
    }
    if let RCallee::Direct { link_name, .. } = callee {
        if let Some(cname) = interns.str(*link_name) {
            return jsx_without_hooks(&JsName::new(cname.to_owned()));
        }
    }
    false
}

/// Convenience wrapper for `classify_eq_class` at default max depth.
pub(super) fn eq_class_of(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> EqClass {
    classify_eq_class(interns, heap, ty, MAX_EQ_DEPTH)
}

/// Returns `true` if `ty` can be stored directly in a `c(K)` cache slot without `HostBox` via
/// `RawToJs`/`RawFromJs` (deeply-`Freeze`, effectively no-op drop under GC `HeapPlan`, not a
/// ref/ptr or top-level host handle).
pub(super) fn is_raw_js_slot_storable(types: &TypeTable, heap: &HeapPlan, ty: TypeId) -> bool {
    !is_any_ref_or_ptr(types, ty)
        && !is_host_handle_like(types, ty)
        && is_deeply_freeze_for_memo_elision(types, ty, MAX_EQ_DEPTH)
        && !ty_needs_effective_drop(types, heap, ty)
}
