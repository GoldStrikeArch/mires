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
    is_global_vec_ty, is_unsafe_cell_descriptor, ty_effectively_needs_drop_for_heap, HeapPlan,
};
use crate::analysis::intrinsic::IntrinsicTable;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, ConstTree, DropGlue, HostPayload, StandardOperation, TypeId,
};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::ptr_key::InternsKey;

use super::callbacks::static_str_of;
use super::common::{
    blocks_in_loops, build_defs_and_uses, calls_hook_unconditionally, can_reach_return,
    collect_host_mutations, const_u32_val, decode_extern_desc, is_any_ref_or_ptr,
    is_cacheable_result_ty, is_deeply_freeze_for_memo_elision, is_deeply_freeze_with_rcfree,
    is_fieldless_comparable_enum, is_host_handle_like, is_jsx_element_creation_call,
    is_thin_str_ref, single_non_zst_field, DefsAndUses, SmallFieldPath,
};
use super::mutable_box::{
    analyze_mutable_boxes_program, BoxReadCheckCtx, MutableBoxAnalysis, MutableBoxProgramFacts,
};
use super::purity::{
    check_local_host_args_readonly, check_local_render_pure_with_host_and_intrinsics,
    check_returns_fresh_host_obj, HostPurityFacts, LocalPurityInfo, ParamHostMask,
};

const MAX_EQ_DEPTH: u8 = 16;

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

/// Summary of a pure direct helper function whose body constructs and returns a React element
/// (`{ $$typeof, type, key, ref, props }` `ObjLit`, `react/jsx-runtime::{jsx,jsxs,jsxDEV}`,
/// `react::createElement`, or another `ElementCtorHelper`) from its parameters with no hooks or
/// side effects (e.g., uninlined `direct_element_with_ref`, `direct_element`, `jsx_tag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ElementCtorHelper {
    pub(super) type_param: usize,
    pub(super) props_param: Option<usize>,
    pub(super) key_param: Option<usize>,
    pub(super) ref_param: Option<usize>,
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
    /// Committed `rcfree` `Rc<T>` / `Arc<T>` whose payload `T` is deeply-`Freeze` and needs no
    /// effective drop — compared in O(1) via JS strict reference identity (`RawToJs(a) === RawToJs(b)`).
    RcFreeStrictEq,
    /// Shared immutable `&str` when `!heap.fat_str()` (represented as a bare JS string primitive in
    /// both `StrWireRepr::Bytes` and `StrWireRepr::HostUtf16`) — compared in O(1) via JS strict
    /// string equality (`RawToJs(a) === RawToJs(b)`).
    StrStrictEq,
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
#[derive(Clone, Debug)]
pub(crate) struct ProgramReactFacts {
    pub(super) graph: Callgraph,
    pub(super) c0_anchors: BTreeMap<JsName, C0Anchor>,
    pub(super) no_memo_fns: BTreeSet<JsName>,
    pub(super) no_memo_marker_wrappers: BTreeSet<JsName>,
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
    pub(super) host_args_readonly: BTreeSet<JsName>,
    pub(super) nontrivial_fn: BTreeSet<JsName>,
    pub(super) produces_jsx: BTreeSet<JsName>,
    pub(super) trivial_once_wrappers: BTreeSet<JsName>,
    pub(super) element_ctors: BTreeMap<JsName, ElementCtorHelper>,
    pub(super) returns_fresh_host_obj: BTreeSet<JsName>,
    pub(super) reads_capacity: BTreeSet<JsName>,
    pub(super) boxref_field_reads: BTreeMap<JsName, BoxRefReadSummary>,
    pub(super) committed_rcfree: BTreeSet<TypeId>,
    pub(super) mutable_box: MutableBoxProgramFacts,
}

impl ProgramReactFacts {
    pub(crate) fn approx_bytes(&self) -> usize {
        32 * 1024 + self.graph.callees.len().saturating_mul(256)
    }
}

/// Intra-function reactivity and structural metadata for a component or custom hook.
pub(super) struct FunctionReactAnalysis {
    pub(super) du: DefsAndUses,
    pub(super) doms: Dominators,
    pub(super) in_loop: Vec<bool>,
    pub(super) stable_values: IndexVec<ValueId, bool>,
    pub(super) mutable_box: MutableBoxAnalysis,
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

/// Returns `true` iff `op` is a direct call to a pure React-element constructor helper in
/// `element_ctors` (e.g., `direct_element_with_ref` when not inlined before `react_memo`).
pub(super) fn is_react_element_ctor_call(
    op: &Op,
    interns: &Interns,
    element_ctors: &BTreeMap<JsName, ElementCtorHelper>,
) -> bool {
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return false;
    };
    interns
        .str(*link_name)
        .is_some_and(|cname| element_ctors.contains_key(cname))
}

fn peel_ctor_value(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    let types = &interns.types;
    for _ in 0..16 {
        let Some((bi, oi)) = defs[v] else {
            break;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
            OpKind::Aggregate { fields, .. } => {
                if let Some((fi, _)) = single_non_zst_field(types, func.values[v].ty) {
                    if let Some(&fv) = fields.get(fi as usize) {
                        v = fv;
                        continue;
                    }
                }
                break;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                == Some(*field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if args.len() == 1
                    && matches!(
                        call_host_intrinsic(op, interns),
                        Some(
                            HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::OpaqueToJs
                                | HostIntrinsic::OpaqueFromJs
                                | HostIntrinsic::RawToJs
                                | HostIntrinsic::RawFromJs
                        )
                    ) =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

fn react_element_objlit_ref(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<ValueId> {
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 10 {
        return None;
    }
    for pair in args.as_chunks::<2>().0 {
        if static_str_of(func, interns, defs, pair[0]).as_deref() == Some("ref") {
            return Some(pair[1]);
        }
    }
    None
}

fn try_summarize_element_ctor_helper(
    func: &Func,
    interns: &Interns,
    ctors: &BTreeMap<JsName, ElementCtorHelper>,
) -> Option<ElementCtorHelper> {
    let params = &func.blocks[RBlockId(0)].params;
    if params.is_empty() {
        return None;
    }
    let doms = Dominators::of(func);
    let mut ret_vals = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        match blk.term {
            RTerm::Return(Some(v)) => ret_vals.push(v),
            RTerm::Return(None) => return None,
            _ => {}
        }
    }
    let [ret_v] = ret_vals.as_slice() else {
        return None;
    };
    let du = build_defs_and_uses(func);
    let peeled_ret = peel_ctor_value(func, interns, &du.defs, *ret_v);
    let (rbi, roi) = du.defs[peeled_ret]?;
    let ret_op = func.blocks[rbi].op(roi)?;

    let mut elem_ops = 0usize;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.all_ops().enumerate() {
            if super::common::is_direct_react_hook_call(op, interns)
                || is_memo_cache_alloc(op, interns).is_some()
            {
                return None;
            }
            if is_jsx_element_creation_call(op, interns)
                || match_react_element_objlit(op, func, interns, &du.defs).is_some()
                || is_react_element_ctor_call(op, interns, ctors)
            {
                elem_ops += 1;
                if (bi, oi) != (rbi, roi) {
                    return None;
                }
            }
        }
    }
    if elem_ops != 1 {
        return None;
    }

    let param_idx_of = |v: ValueId| -> Option<usize> {
        let p = peel_ctor_value(func, interns, &du.defs, v);
        params.iter().position(|&ep| ep == p)
    };

    if let Some(rel) = match_react_element_objlit(ret_op, func, interns, &du.defs) {
        let type_param = param_idx_of(rel.tag_or_comp)?;
        let props_param = param_idx_of(rel.props);
        let key_param = param_idx_of(rel.key);
        let ref_param =
            react_element_objlit_ref(ret_op, func, interns, &du.defs).and_then(param_idx_of);
        return Some(ElementCtorHelper {
            type_param,
            props_param,
            key_param,
            ref_param,
        });
    }
    if is_jsx_element_creation_call(ret_op, interns) {
        let OpKind::Call { args, .. } = &ret_op.kind else {
            return None;
        };
        let type_param = param_idx_of(*args.first()?)?;
        let props_param = args.get(1).and_then(|&a1| param_idx_of(a1));
        let key_param = args.get(2).and_then(|&a2| param_idx_of(a2));
        return Some(ElementCtorHelper {
            type_param,
            props_param,
            key_param,
            ref_param: None,
        });
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &ret_op.kind
    {
        let inner = interns.str(*link_name).and_then(|s| ctors.get(s))?;
        let type_param = param_idx_of(*args.get(inner.type_param)?)?;
        let props_param = inner
            .props_param
            .and_then(|ip| args.get(ip))
            .and_then(|&ap| param_idx_of(ap));
        let key_param = inner
            .key_param
            .and_then(|ik| args.get(ik))
            .and_then(|&ak| param_idx_of(ak));
        let ref_param = inner
            .ref_param
            .and_then(|ir| args.get(ir))
            .and_then(|&ar| param_idx_of(ar));
        return Some(ElementCtorHelper {
            type_param,
            props_param,
            key_param,
            ref_param,
        });
    }
    None
}

struct ElementCtorQuery<'a> {
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &'a BTreeMap<JsName, &'a Interns>,
    live: &'a BTreeSet<JsName>,
    graph: &'a Callgraph,
    render_pure: &'a BTreeSet<JsName>,
    calls_react_hook: &'a BTreeSet<JsName>,
    c0_anchors: &'a BTreeMap<JsName, C0Anchor>,
    has_nonzero_cache: &'a BTreeSet<JsName>,
}

fn discover_element_ctor_helpers(q: &ElementCtorQuery<'_>) -> BTreeMap<JsName, ElementCtorHelper> {
    let mut ctors: BTreeMap<JsName, ElementCtorHelper> = BTreeMap::new();
    let mut prev_added: BTreeSet<JsName> = BTreeSet::new();
    for round in 0..4 {
        let mut newly_added: BTreeSet<JsName> = BTreeSet::new();
        for name in q.live {
            if ctors.contains_key(name)
                || q.graph.recursive(name)
                || !q.render_pure.contains(name)
                || q.calls_react_hook.contains(name)
                || q.c0_anchors.contains_key(name)
                || q.has_nonzero_cache.contains(name)
            {
                continue;
            }
            let (Some(Ok(func)), Some(&interns)) = (q.funcs.get(name), q.interns_map.get(name))
            else {
                continue;
            };
            let may_match = if round == 0 {
                func.blocks.iter().any(|blk| {
                    blk.all_ops().any(|op| {
                        call_host_intrinsic(op, interns) == Some(HostIntrinsic::ObjLit)
                            || matches!(
                                &op.kind,
                                OpKind::Call { semantic, .. }
                                    if matches!(semantic.host_payload(), Some(HostPayload::Extern(_)))
                            )
                    })
                })
            } else {
                func.blocks.iter().any(|blk| {
                    blk.all_ops().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                callee: RCallee::Direct { link_name, .. },
                                semantic: CallSemantic::Ordinary,
                                ..
                            } if interns.str(*link_name).is_some_and(|s| prev_added.contains(s))
                        )
                    })
                })
            };
            if !may_match {
                continue;
            }
            if let Some(summary) = try_summarize_element_ctor_helper(func, interns, &ctors) {
                ctors.insert(name.clone(), summary);
                newly_added.insert(name.clone());
            }
        }
        if newly_added.is_empty() {
            break;
        }
        prev_added = newly_added;
    }
    ctors
}

fn collect_boxref_field_read_summaries(
    extra_callees: &BTreeMap<JsName, Vec<JsName>>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    arg_mut_pure: &BTreeSet<JsName>,
) -> BTreeMap<JsName, BoxRefReadSummary> {
    let mut boxref_candidates: BTreeSet<JsName> = BTreeSet::new();
    for extras in extra_callees.values() {
        for cfn in extras {
            if arg_mut_pure.contains(cfn) {
                boxref_candidates.insert(cfn.clone());
            }
        }
    }
    let candidates: Vec<JsName> = boxref_candidates.into_iter().collect();
    let compute_one = |name: &JsName| {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            return None;
        };
        let summary =
            compute_boxref_read_summary_interproc(func, interns, funcs, interns_map, arg_mut_pure);
        Some((name.clone(), summary))
    };
    if candidates.len() >= 8 && crate::par::num_threads() > 1 {
        crate::par::map(&candidates, compute_one)
            .into_iter()
            .flatten()
            .collect()
    } else {
        candidates.iter().filter_map(compute_one).collect()
    }
}

pub(super) fn ty_needs_effective_drop(
    types: &TypeTable,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
) -> bool {
    let no_vec_heap;
    let eff_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    ty_effectively_needs_drop_for_heap(types, ty, eff_heap, committed_rcfree)
}

/// Classifies `ty` into its structural-equality strategy under `heap`.
pub(super) fn classify_eq_class(
    interns: &Interns,
    heap: &HeapPlan,
    ty: TypeId,
    depth: u8,
) -> EqClass {
    let empty = BTreeSet::new();
    classify_eq_class_with_rcfree(interns, heap, &empty, ty, depth)
}

/// Classifies `ty` into its structural-equality strategy under `heap` and committed `rcfree` types.
pub(super) fn classify_eq_class_with_rcfree(
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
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
    // Check committed `rcfree` `Rc<T>` / `Arc<T>` BEFORE peeling `desc.js.transparent`, because
    // single-field newtype erasure peels `Rc<T>` down to its inner `NonNull<RcInner<T>>` raw pointer.
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) && (committed_rcfree.contains(&ty) || committed_rcfree.contains(&types.peeled(ty)))
    {
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if let Some(&payload_ty) = args.first() {
                let payload_freeze = types.is_zst(payload_ty)
                    || match types.get(payload_ty).map(|d| &d.kind) {
                        Some(TypeKind::Str) => true,
                        Some(TypeKind::Slice(elem)) => {
                            types.is_zst(*elem)
                                || is_deeply_freeze_with_rcfree(
                                    interns,
                                    heap,
                                    *elem,
                                    committed_rcfree,
                                    depth - 1,
                                )
                        }
                        _ => is_deeply_freeze_with_rcfree(
                            interns,
                            heap,
                            payload_ty,
                            committed_rcfree,
                            depth - 1,
                        ),
                    };
                let payload_no_drop =
                    !ty_needs_effective_drop(types, heap, committed_rcfree, payload_ty);
                if payload_freeze && payload_no_drop {
                    let payload_peeled = types.peeled(payload_ty);
                    if matches!(
                        types.get(payload_peeled).map(|d| &d.kind),
                        Some(TypeKind::Float(_))
                    ) {
                        return EqClass::FloatEq;
                    }
                    return EqClass::RcFreeStrictEq;
                }
            }
        }
        return EqClass::Opaque;
    }
    if let Some(tf) = desc.js.transparent {
        return classify_eq_class_with_rcfree(interns, heap, committed_rcfree, tf.ty, depth - 1);
    }
    if is_thin_str_ref(types, heap, ty) {
        return EqClass::StrStrictEq;
    }
    if !desc.layout.is_sized() || desc.js.pointer_form().is_some() {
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
            if !is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, depth)
                || ty_needs_effective_drop(types, heap, committed_rcfree, ty)
            {
                return EqClass::Opaque;
            }
            if elems.iter().all(|&e| {
                classify_eq_class_with_rcfree(interns, heap, committed_rcfree, e, depth - 1)
                    .is_comparable()
            }) {
                EqClass::Structural
            } else {
                EqClass::Opaque
            }
        }
        TypeKind::Array { element, .. } => {
            if !is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, depth)
                || ty_needs_effective_drop(types, heap, committed_rcfree, ty)
            {
                return EqClass::Opaque;
            }
            if classify_eq_class_with_rcfree(interns, heap, committed_rcfree, *element, depth - 1)
                .is_comparable()
            {
                EqClass::Structural
            } else {
                EqClass::Opaque
            }
        }
        TypeKind::Adt { kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return if heap.native_string_enabled() {
                    EqClass::NativeString
                } else {
                    EqClass::Opaque
                };
            }
            if desc.candidate() == RepresentationCandidate::Vec {
                let crate::plan::vec_repr::VecTier::Native { elem_ty, .. } =
                    heap.vec_tier(types, None, ty)
                else {
                    return EqClass::Opaque;
                };
                if (!types.is_zst(elem_ty)
                    && !is_deeply_freeze_with_rcfree(
                        interns,
                        heap,
                        elem_ty,
                        committed_rcfree,
                        depth - 1,
                    ))
                    || ty_needs_effective_drop(types, heap, committed_rcfree, elem_ty)
                {
                    return EqClass::Opaque;
                }
                return if classify_eq_class_with_rcfree(
                    interns,
                    heap,
                    committed_rcfree,
                    elem_ty,
                    depth - 1,
                )
                .is_comparable()
                {
                    EqClass::NativeVec(elem_ty)
                } else {
                    EqClass::Opaque
                };
            }
            if is_fieldless_comparable_enum(types, ty) {
                return EqClass::ScalarEq;
            }
            if !is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, depth)
                || ty_needs_effective_drop(types, heap, committed_rcfree, ty)
            {
                return EqClass::Opaque;
            }
            match kind {
                AdtKind::Struct { fields, .. } => {
                    if fields.iter().all(|f| {
                        classify_eq_class_with_rcfree(
                            interns,
                            heap,
                            committed_rcfree,
                            f.ty,
                            depth - 1,
                        )
                        .is_comparable()
                    }) {
                        EqClass::Structural
                    } else {
                        EqClass::Opaque
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.iter().all(|v| {
                        v.fields.iter().all(|f| {
                            classify_eq_class_with_rcfree(
                                interns,
                                heap,
                                committed_rcfree,
                                f.ty,
                                depth - 1,
                            )
                            .is_comparable()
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
                        .and_then(|tf| fields.get(tf.field.as_usize()))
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
                        .is_some_and(|tf| tf.field.0 == *field);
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

struct DirectProgramFacts {
    c0_anchors: BTreeMap<JsName, C0Anchor>,
    no_memo_fns: BTreeSet<JsName>,
    no_memo_marker_wrappers: BTreeSet<JsName>,
    has_nonzero_cache: BTreeSet<JsName>,
    direct_hook: BTreeSet<JsName>,
    direct_jsx: BTreeSet<JsName>,
    direct_reads_cap: BTreeSet<JsName>,
    direct_throw_host: BTreeSet<JsName>,
}

struct RenderPuritySets {
    arg_mut_pure: BTreeSet<JsName>,
    render_pure: BTreeSet<JsName>,
    nontrivial_fn: BTreeSet<JsName>,
}

fn collect_direct_program_facts(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
) -> DirectProgramFacts {
    let mut c0_anchors: BTreeMap<JsName, C0Anchor> = BTreeMap::new();
    let mut no_memo_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut no_memo_marker_wrappers: BTreeSet<JsName> = BTreeSet::new();
    let mut has_nonzero_cache: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_hook: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_jsx: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_reads_cap: BTreeSet<JsName> = BTreeSet::new();
    let mut direct_throw_host: BTreeSet<JsName> = BTreeSet::new();

    let live_fns: Vec<(&JsName, &Func, &Interns)> = live
        .iter()
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                return None;
            };
            Some((name, func.as_func(), interns))
        })
        .collect();

    for &(name, func, interns) in &live_fns {
        if super::common::is_pure_no_memo_marker_fn(func, interns) {
            no_memo_marker_wrappers.insert(name.clone());
        }
    }

    #[derive(Clone, Copy, Default)]
    struct DirectFactFlags(u8);

    impl DirectFactFlags {
        const IS_NO_MEMO: u8 = 1 << 0;
        const NONZERO: u8 = 1 << 1;
        const CALLS_HOOK: u8 = 1 << 2;
        const MAKES_JSX: u8 = 1 << 3;
        const READS_CAP: u8 = 1 << 4;
        const THROWS_HOST: u8 = 1 << 5;

        #[inline]
        const fn has(self, bit: u8) -> bool {
            (self.0 & bit) != 0
        }

        #[inline]
        fn set(&mut self, bit: u8) {
            self.0 |= bit;
        }
    }

    struct PerFuncDirectFacts {
        c0: Option<C0Anchor>,
        flags: DirectFactFlags,
    }

    let scanned = crate::par::map(&live_fns, |&(name, func, interns)| {
        let mut flags = DirectFactFlags::default();
        let mut has_objlit_10 = false;
        let mut has_memo_cache_alloc = false;

        for block in &func.blocks {
            for op in block.all_ops() {
                if !flags.has(DirectFactFlags::IS_NO_MEMO)
                    && (super::common::is_no_memo_marker_op(func, op, interns)
                        || super::common::is_no_memo_marker_wrapper_call(
                            func,
                            op,
                            interns,
                            &no_memo_marker_wrappers,
                        ))
                {
                    flags.set(DirectFactFlags::IS_NO_MEMO);
                }
                if !flags.has(DirectFactFlags::CALLS_HOOK)
                    && super::common::is_direct_react_hook_call(op, interns)
                {
                    flags.set(DirectFactFlags::CALLS_HOOK);
                }
                if !flags.has(DirectFactFlags::MAKES_JSX)
                    && is_jsx_element_creation_call(op, interns)
                {
                    flags.set(DirectFactFlags::MAKES_JSX);
                }
                if !has_objlit_10
                    && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 10)
                    && call_host_intrinsic(op, interns) == Some(HostIntrinsic::ObjLit)
                {
                    has_objlit_10 = true;
                }
                if !has_memo_cache_alloc && is_memo_cache_alloc(op, interns).is_some() {
                    has_memo_cache_alloc = true;
                }
                if !flags.has(DirectFactFlags::READS_CAP)
                    && op_directly_reads_capacity(op, func, interns)
                {
                    flags.set(DirectFactFlags::READS_CAP);
                }
                if !flags.has(DirectFactFlags::THROWS_HOST)
                    && call_host_intrinsic(op, interns) == Some(HostIntrinsic::Throw)
                {
                    flags.set(DirectFactFlags::THROWS_HOST);
                }
            }
        }

        let needs_objlit_check = !flags.has(DirectFactFlags::MAKES_JSX) && has_objlit_10;
        let du = (needs_objlit_check || has_memo_cache_alloc).then(|| build_defs_and_uses(func));
        if needs_objlit_check {
            let du_ref = du.as_ref().expect("built when needs_objlit_check");
            'objlit: for block in &func.blocks {
                for op in block.all_ops() {
                    if match_react_element_objlit(op, func, interns, &du_ref.defs).is_some() {
                        flags.set(DirectFactFlags::MAKES_JSX);
                        break 'objlit;
                    }
                }
            }
        }
        let c0 = if has_memo_cache_alloc {
            let du_ref = du.as_ref().expect("built when has_memo_cache_alloc");
            let doms = Dominators::of(func);
            let in_loop = blocks_in_loops(func);
            let (c0, nonzero) = inspect_memo_cache_anchors(func, interns, du_ref, &doms, &in_loop);
            if nonzero {
                flags.set(DirectFactFlags::NONZERO);
            }
            c0
        } else {
            None
        };

        (name, PerFuncDirectFacts { c0, flags })
    });

    for (name, facts) in scanned {
        if facts.flags.has(DirectFactFlags::IS_NO_MEMO) {
            no_memo_fns.insert(name.clone());
        } else if let Some(anchor) = facts.c0 {
            c0_anchors.insert(name.clone(), anchor);
        }
        if facts.flags.has(DirectFactFlags::NONZERO) {
            has_nonzero_cache.insert(name.clone());
        }
        if facts.flags.has(DirectFactFlags::CALLS_HOOK) {
            direct_hook.insert(name.clone());
        }
        if facts.flags.has(DirectFactFlags::MAKES_JSX) {
            direct_jsx.insert(name.clone());
        }
        if facts.flags.has(DirectFactFlags::READS_CAP) {
            direct_reads_cap.insert(name.clone());
        }
        if facts.flags.has(DirectFactFlags::THROWS_HOST) {
            direct_throw_host.insert(name.clone());
        }
    }

    DirectProgramFacts {
        c0_anchors,
        no_memo_fns,
        no_memo_marker_wrappers,
        has_nonzero_cache,
        direct_hook,
        direct_jsx,
        direct_reads_cap,
        direct_throw_host,
    }
}

/// Collects synchronous call edges (direct `CallSemantic::Ordinary` calls and reachable
/// `HostIntrinsic::BoxRef` closures) and implicit `BoxRef` closure targets for SCC propagation.
fn collect_sync_and_boxref_callees(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeMap<JsName, Vec<JsName>>, BTreeMap<JsName, Vec<JsName>>) {
    let live_fns: Vec<(&JsName, &Func, &Interns)> = live
        .iter()
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                return None;
            };
            Some((name, func.as_func(), interns))
        })
        .collect();
    let scanned = crate::par::map(&live_fns, |&(name, func, interns)| {
        let has_call = func
            .blocks
            .iter()
            .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Call { .. })));
        if !has_call {
            return (name, Vec::new(), Vec::new());
        }
        let doms = (func.blocks.len() > 1).then(|| Dominators::of(func));
        let mut sync_c = Vec::new();
        let mut extra = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            if let Some(d) = doms.as_ref() {
                if !d.is_reachable(bi) {
                    continue;
                }
            }
            for op in block.all_ops() {
                let sync_intr = call_host_intrinsic(op, interns);
                if matches!(
                    sync_intr,
                    Some(
                        HostIntrinsic::BoxRef
                            | HostIntrinsic::Try
                            | HostIntrinsic::CallbackScoped
                            | HostIntrinsic::CallbackScopedMut
                            | HostIntrinsic::CallbackScopedOnce
                    )
                ) {
                    if let OpKind::Call { args, .. } = &op.kind {
                        let is_scoped = matches!(
                            sync_intr,
                            Some(
                                HostIntrinsic::CallbackScoped
                                    | HostIntrinsic::CallbackScopedMut
                                    | HostIntrinsic::CallbackScopedOnce
                            )
                        );
                        if is_scoped {
                            for &clos in args.iter().take(2) {
                                if let Some(cfn) = super::common::resolve_closure_fn_name(
                                    func.values[clos].ty,
                                    interns,
                                    items,
                                ) {
                                    sync_c.push(cfn.clone());
                                    extra.push(cfn);
                                }
                            }
                        } else {
                            let clos_idx = usize::from(sync_intr == Some(HostIntrinsic::BoxRef));
                            if let Some(&clos) = args.get(clos_idx) {
                                if let Some(cfn) = super::common::resolve_closure_fn_name(
                                    func.values[clos].ty,
                                    interns,
                                    items,
                                ) {
                                    sync_c.push(cfn.clone());
                                    if sync_intr == Some(HostIntrinsic::BoxRef) {
                                        extra.push(cfn);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    ..
                } = &op.kind
                {
                    if let Some(cname) = interns.str(*link_name) {
                        sync_c.push(JsName::new(cname.to_owned()));
                    }
                }
            }
        }
        (name, sync_c, extra)
    });
    let mut sync_callees: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut extra_callees: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    for (name, sync_c, extra) in scanned {
        if !sync_c.is_empty() {
            sync_callees.insert(name.clone(), sync_c);
        }
        if !extra.is_empty() {
            extra_callees.insert(name.clone(), extra);
        }
    }
    (sync_callees, extra_callees)
}

fn propagate_scc_reachability(
    graph: &Callgraph,
    sync_callees: &BTreeMap<JsName, Vec<JsName>>,
    extra_callees: &BTreeMap<JsName, Vec<JsName>>,
    calls_react_hook: &mut BTreeSet<JsName>,
    produces_jsx: &mut BTreeSet<JsName>,
    reads_capacity: &mut BTreeSet<JsName>,
    may_throw_host: &mut BTreeSet<JsName>,
) {
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            let mut scc_hook = scc.iter().any(|m| calls_react_hook.contains(m));
            let mut scc_jsx = scc.iter().any(|m| produces_jsx.contains(m));
            let mut scc_cap = scc.iter().any(|m| reads_capacity.contains(m));
            let mut scc_throw = scc.iter().any(|m| may_throw_host.contains(m));
            for m in scc {
                for c in sync_callees.get(m).into_iter().flatten() {
                    if calls_react_hook.contains(c) {
                        scc_hook = true;
                    }
                    if may_throw_host.contains(c) {
                        scc_throw = true;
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
                for c in extra_callees.get(m).into_iter().flatten() {
                    if may_throw_host.contains(c) {
                        scc_throw = true;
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
                if scc_throw && may_throw_host.insert(m.clone()) {
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }
}

fn compute_must_call_react_hook(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    calls_react_hook: &BTreeSet<JsName>,
    may_throw_host: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    // Propagate bottom-up on non-recursive singleton SCCs (iterating to fixpoint so implicit
    // `CallbackScoped*` scope closures not represented in direct-call `graph.sccs` propagate to
    // their callers): a function enters `must_call_react_hook` only when every normal-return path
    // AND every pre-hook JS throw/bailout path executes a direct React hook or a callee already in
    // `must_call_react_hook`. Callers of conditionally-hooked wrappers (such as `use_state` or
    // `use_id` while `SSR_ACTIVE` is live) fail closed rather than hoisting `c(N)` ahead of the
    // SSR check and crashing outside React render.
    let mut must_call_react_hook: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.len() != 1 {
                continue;
            }
            let name = &scc[0];
            if graph.recursive(name)
                || !calls_react_hook.contains(name)
                || must_call_react_hook.contains(name)
            {
                continue;
            }
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                continue;
            };
            if calls_hook_unconditionally(
                func,
                interns,
                items,
                &must_call_react_hook,
                may_throw_host,
            ) && must_call_react_hook.insert(name.clone())
            {
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    must_call_react_hook
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-function render-purity classifier threads shared intrinsic tables and host facts"
)]
fn classify_one_local_render_purity(
    name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    intrinsic_tables: &BTreeMap<InternsKey<'_>, IntrinsicTable>,
    items: &ItemIndex,
    excluded: (
        &BTreeSet<JsName>,
        &BTreeMap<JsName, C0Anchor>,
        &BTreeSet<JsName>,
    ),
    host_facts: HostPurityFacts<'_>,
) -> Option<LocalPurityInfo> {
    let (calls_react_hook, c0_anchors, has_nonzero_cache) = excluded;
    if calls_react_hook.contains(name)
        || c0_anchors.contains_key(name)
        || has_nonzero_cache.contains(name)
    {
        return None;
    }
    let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
        return None;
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
        return Some(LocalPurityInfo {
            callees: Vec::new(),
            nontrivial,
            takes_mut_input: false,
            mutated_host_params: ParamHostMask::default(),
        });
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
            return Some(LocalPurityInfo {
                callees: Vec::new(),
                nontrivial: true,
                takes_mut_input: false,
                mutated_host_params: ParamHostMask::default(),
            });
        }
    }
    let intr_table = intrinsic_tables.get(&InternsKey::of(interns));
    check_local_render_pure_with_host_and_intrinsics(
        func, interns, intr_table, items, funcs, host_facts,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal batch render-purity classifier threads shared intrinsic tables and host facts"
)]
fn classify_local_render_purity(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    intrinsic_tables: &BTreeMap<InternsKey<'_>, IntrinsicTable>,
    targets: &[&JsName],
    items: &ItemIndex,
    excluded: (
        &BTreeSet<JsName>,
        &BTreeMap<JsName, C0Anchor>,
        &BTreeSet<JsName>,
    ),
    host_facts: HostPurityFacts<'_>,
) -> Vec<(JsName, Option<LocalPurityInfo>)> {
    crate::par::map(targets, |&name| {
        (
            name.clone(),
            classify_one_local_render_purity(
                name,
                table,
                funcs,
                interns_map,
                intrinsic_tables,
                items,
                excluded,
                host_facts,
            ),
        )
    })
}

fn propagate_render_purity(
    graph: &Callgraph,
    local_pure: &BTreeMap<JsName, LocalPurityInfo>,
) -> RenderPuritySets {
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
            if !scc.iter().all(|m| {
                local_pure
                    .get(m)
                    .is_some_and(|info| info.mutated_host_params.is_empty())
            }) {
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
    RenderPuritySets {
        arg_mut_pure,
        render_pure,
        nontrivial_fn,
    }
}

fn compute_react_host_env_digest(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    returns_fresh_host_obj: &BTreeSet<JsName>,
    host_param_mutators: &BTreeMap<JsName, ParamHostMask>,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
) -> mires_object::jir::hash::Hash128 {
    use crate::link::thin_lto::stage2::post_o_cache::hash_item_index;
    use mires_object::jir::hash::Hasher128;

    let mut h = Hasher128::new();
    h.write(b"mires.react.host_env.v1\0");
    hash_item_index(&mut h, items);
    match heap {
        Some(hp) => {
            h.write(&[1]);
            h.write(&hp.content_digest().to_bytes());
        }
        None => h.write(&[0]),
    }
    h.write(&(committed_rcfree.len() as u64).to_le_bytes());
    for &ty in committed_rcfree {
        h.write(&ty.0.to_le_bytes());
    }
    h.write(&(returns_fresh_host_obj.len() as u64).to_le_bytes());
    for name in returns_fresh_host_obj {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
    }
    h.write(&(host_param_mutators.len() as u64).to_le_bytes());
    for (name, mask) in host_param_mutators {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
        h.write(&mask.val.to_le_bytes());
        h.write(&mask.deref1.to_le_bytes());
    }
    h.write(&(funcs.len() as u64).to_le_bytes());
    for (name, res) in funcs {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
        let is_empty_ret = res.as_ref().is_ok_and(|f| {
            f.blocks.len() == 1
                && f.blocks[RBlockId(0)].op_count() == 0
                && matches!(f.blocks[RBlockId(0)].term, RTerm::Return(None))
        });
        h.write(&[u8::from(res.is_ok()), u8::from(is_empty_ret)]);
    }
    h.write(&(table.len() as u64).to_le_bytes());
    for (name, item) in table {
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
        h.write(&(item.crate_name.len() as u64).to_le_bytes());
        h.write(item.crate_name.as_bytes());
        h.write(&(item.debug_path.len() as u64).to_le_bytes());
        h.write(item.debug_path.as_bytes());
    }
    h.finish()
}

/// Solves the 3-round render-purity / `host_param_mutators` fixpoint using reverse-callgraph
/// dirty tracking so rounds 2–3 only re-classify callers of newly added `host_param_mutators`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal fixpoint driver threading immutable whole-program analysis tables and optional daemon cache"
)]
fn solve_render_purity_fixpoint(
    graph: &Callgraph,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    intrinsic_tables: &BTreeMap<InternsKey<'_>, IntrinsicTable>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    excluded: (
        &BTreeSet<JsName>,
        &BTreeMap<JsName, C0Anchor>,
        &BTreeSet<JsName>,
    ),
    returns_fresh_host_obj: &BTreeSet<JsName>,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    dirty_fns: &BTreeSet<JsName>,
) -> (RenderPuritySets, BTreeMap<JsName, ParamHostMask>) {
    let mut reverse_callers: BTreeMap<&JsName, Vec<&JsName>> = BTreeMap::new();
    for (caller, callees) in &graph.callees {
        for callee in callees {
            reverse_callers.entry(callee).or_default().push(caller);
        }
    }
    let mut host_param_mutators: BTreeMap<JsName, ParamHostMask> = BTreeMap::new();
    let mut local_pure: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    let mut purity_sets = RenderPuritySets {
        arg_mut_pure: BTreeSet::new(),
        render_pure: BTreeSet::new(),
        nontrivial_fn: BTreeSet::new(),
    };
    let mut dirty_targets: Option<BTreeSet<JsName>> = None;
    for round in 0..3 {
        let host_facts = HostPurityFacts {
            returns_fresh_host_obj: Some(returns_fresh_host_obj),
            host_param_mutators: (!host_param_mutators.is_empty()).then_some(&host_param_mutators),
            heap,
            committed_rcfree: (!committed_rcfree.is_empty()).then_some(committed_rcfree),
            table: Some(table),
        };
        let targets: Vec<&JsName> = match &dirty_targets {
            None => live.iter().collect(),
            Some(dirty) => dirty.iter().collect(),
        };
        if !targets.is_empty() {
            if round == 0 {
                if let (Some(cache), Some(d)) = (ram_cache, digests) {
                    use crate::link::thin_lto::stage2::post_o_cache::{
                        combine_hash, CachedReactPurityFnScan,
                    };
                    use mires_object::jir::hash::Hash128;

                    let (calls_react_hook, c0_anchors, has_nonzero_cache) = excluded;
                    let env_hash = compute_react_host_env_digest(
                        table,
                        funcs,
                        items,
                        returns_fresh_host_obj,
                        &host_param_mutators,
                        heap,
                        committed_rcfree,
                    );
                    let eligible: Vec<&JsName> = targets
                        .iter()
                        .copied()
                        .filter(|name| {
                            !calls_react_hook.contains(*name)
                                && !c0_anchors.contains_key(*name)
                                && !has_nonzero_cache.contains(*name)
                                && funcs.get(*name).is_some_and(Result::is_ok)
                                && interns_map.contains_key(*name)
                        })
                        .collect();
                    let keys: Vec<Option<Hash128>> = eligible
                        .iter()
                        .map(|&name| {
                            (!dirty_fns.contains(name))
                                .then(|| d.exact_of(name))
                                .flatten()
                                .map(|fh| {
                                    combine_hash(b"mires.react.analysis_rp.fn.v1\0", fh, env_hash)
                                })
                        })
                        .collect();
                    let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
                    let cached_hits = cache.get_react_purity_fn_batch(&probe_keys);
                    let mut hit_iter = cached_hits.into_iter();
                    let mut misses: Vec<(&JsName, Option<Hash128>)> = Vec::new();
                    for (&name, key_opt) in eligible.iter().zip(keys) {
                        let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                        if let Some(entry) = hit {
                            if let Some(info) = entry.render {
                                local_pure.insert(name.clone(), info);
                            }
                        } else {
                            misses.push((name, key_opt));
                        }
                    }
                    if !misses.is_empty() {
                        let miss_names: Vec<&JsName> = misses.iter().map(|&(n, _)| n).collect();
                        let updated = classify_local_render_purity(
                            table,
                            funcs,
                            interns_map,
                            intrinsic_tables,
                            &miss_names,
                            items,
                            excluded,
                            host_facts,
                        );
                        let mut to_insert: Vec<(Hash128, CachedReactPurityFnScan)> = Vec::new();
                        for ((_, key_opt), (name, info_opt)) in misses.into_iter().zip(updated) {
                            if let Some(k) = key_opt {
                                to_insert.push((
                                    k,
                                    CachedReactPurityFnScan {
                                        render: info_opt.clone(),
                                        clone_callees: None,
                                    },
                                ));
                            }
                            if let Some(info) = info_opt {
                                local_pure.insert(name, info);
                            }
                        }
                        if !to_insert.is_empty() {
                            cache.insert_react_purity_fn_batch(to_insert);
                        }
                    }
                } else {
                    let updated = classify_local_render_purity(
                        table,
                        funcs,
                        interns_map,
                        intrinsic_tables,
                        &targets,
                        items,
                        excluded,
                        host_facts,
                    );
                    for (name, info_opt) in updated {
                        if let Some(info) = info_opt {
                            local_pure.insert(name, info);
                        } else {
                            local_pure.remove(&name);
                        }
                    }
                }
            } else {
                let updated = classify_local_render_purity(
                    table,
                    funcs,
                    interns_map,
                    intrinsic_tables,
                    &targets,
                    items,
                    excluded,
                    host_facts,
                );
                for (name, info_opt) in updated {
                    if let Some(info) = info_opt {
                        local_pure.insert(name, info);
                    } else {
                        local_pure.remove(&name);
                    }
                }
            }
        }
        purity_sets = propagate_render_purity(graph, &local_pure);
        let mut newly_changed: Vec<JsName> = Vec::new();
        for (name, info) in &local_pure {
            if !info.mutated_host_params.is_empty()
                && info
                    .callees
                    .iter()
                    .all(|c| purity_sets.arg_mut_pure.contains(c))
                && host_param_mutators.get(name) != Some(&info.mutated_host_params)
            {
                host_param_mutators.insert(name.clone(), info.mutated_host_params);
                newly_changed.push(name.clone());
            }
        }
        if newly_changed.is_empty() {
            break;
        }
        let mut next_dirty: BTreeSet<JsName> = BTreeSet::new();
        for callee in &newly_changed {
            if let Some(callers) = reverse_callers.get(callee) {
                for &caller in callers {
                    if live.contains(caller) {
                        next_dirty.insert(caller.clone());
                    }
                }
            }
        }
        dirty_targets = Some(next_dirty);
    }
    (purity_sets, host_param_mutators)
}

/// Computes whole-program React SSA facts over `live` functions.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper without heap/rcfree retained for unit tests"
    )
)]
pub(super) fn analyze_program(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> ProgramReactFacts {
    let empty = BTreeSet::new();
    analyze_program_with_rcfree(table, funcs, live, items, None, &empty)
}

/// Computes whole-program React SSA facts over `live` functions, consulting `heap` and committed
/// `rcfree` types so effectively no-op drops (including `NativeBody`-replaced `rcfree` drop glues)
/// do not falsely disqualify pure helpers.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper without prebuilt callgraph retained for unit tests"
    )
)]
pub(super) fn analyze_program_with_rcfree(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
) -> ProgramReactFacts {
    analyze_program_with_rcfree_and_graph(table, funcs, live, items, heap, committed_rcfree, None)
}

/// Like [`analyze_program_with_rcfree`], reusing a prebuilt [`Callgraph`] when supplied.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper without daemon RAM cache retained for unit tests"
    )
)]
pub(super) fn analyze_program_with_rcfree_and_graph(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
    shared_graph: Option<Callgraph>,
) -> ProgramReactFacts {
    let empty_dirty = BTreeSet::new();
    analyze_program_with_rcfree_graph_and_cache(
        table,
        funcs,
        live,
        items,
        heap,
        committed_rcfree,
        shared_graph,
        None,
        None,
        &empty_dirty,
    )
}

/// Like [`analyze_program_with_rcfree_and_graph`], reusing per-function purity and host-RO scan
/// caches from `ram_cache` for functions not modified by earlier `react_memo` sub-passes.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "whole-program React analyzer threads tables, callgraph, rcfree set, optional daemon cache, and dirty set"
)]
pub(super) fn analyze_program_with_rcfree_graph_and_cache(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    heap: Option<&HeapPlan>,
    committed_rcfree: &BTreeSet<TypeId>,
    shared_graph: Option<Callgraph>,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    dirty_fns: &BTreeSet<JsName>,
) -> ProgramReactFacts {
    let interns_map: BTreeMap<JsName, &Interns> = live
        .iter()
        .filter_map(|name| {
            let interns = table.get(name)?.jir.interns()?;
            Some((name.clone(), interns))
        })
        .collect();
    let mut intrinsic_tables: BTreeMap<InternsKey<'_>, IntrinsicTable> = BTreeMap::new();
    for &interns in interns_map.values() {
        intrinsic_tables
            .entry(InternsKey::of(interns))
            .or_insert_with(|| IntrinsicTable::from_interns(interns));
    }
    let graph = shared_graph.unwrap_or_else(|| callgraph::build(funcs, &interns_map));

    // 1. Discover `c(0)` anchors, `c(N>0)` caches, direct React hook callers, direct JSX creators,
    //    and direct capacity observers.
    let DirectProgramFacts {
        c0_anchors,
        no_memo_fns,
        no_memo_marker_wrappers,
        has_nonzero_cache,
        direct_hook,
        direct_jsx,
        direct_reads_cap,
        direct_throw_host,
    } = collect_direct_program_facts(funcs, &interns_map, live);

    // 2. Propagate `calls_react_hook`, `produces_jsx`, `reads_capacity`, and `may_throw_host`
    //    bottom-up on SCCs.
    //    `calls_react_hook` only follows *synchronous* call edges (direct `CallSemantic::Ordinary`
    //    calls and `HostIntrinsic::BoxRef` closures on reachable blocks), never deferred
    //    `HostIntrinsic::Once`/`Init`/`Callback` function references (e.g. `ToggleRow::__mires_component`).
    let (sync_callees, extra_callees) =
        collect_sync_and_boxref_callees(funcs, &interns_map, live, items);
    let mut calls_react_hook = direct_hook;
    let mut produces_jsx = direct_jsx;
    let mut reads_capacity = direct_reads_cap;
    let mut may_throw_host = direct_throw_host;
    propagate_scc_reachability(
        &graph,
        &sync_callees,
        &extra_callees,
        &mut calls_react_hook,
        &mut produces_jsx,
        &mut reads_capacity,
        &mut may_throw_host,
    );

    // 2b. Propagate `must_call_react_hook` bottom-up on non-recursive singleton SCCs.
    let must_call_react_hook = compute_must_call_react_hook(
        &graph,
        funcs,
        &interns_map,
        items,
        &calls_react_hook,
        &may_throw_host,
    );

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

    // 2c. Propagate `returns_fresh_host_obj` bottom-up on non-recursive, hook-free, uncached
    //     singleton SCCs so callers setting `.key` on a freshly returned `Element` (e.g.
    //     `Row(...)` or `Group(...)`) recognize the returned handle as frame-local.
    let mut returns_fresh_host_obj: BTreeSet<JsName> = BTreeSet::new();
    for scc in &graph.sccs {
        if scc.len() != 1 {
            continue;
        }
        let name = &scc[0];
        if graph.recursive(name)
            || calls_react_hook.contains(name)
            || c0_anchors.contains_key(name)
            || has_nonzero_cache.contains(name)
        {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if check_returns_fresh_host_obj(func, interns, &returns_fresh_host_obj) {
            returns_fresh_host_obj.insert(name.clone());
        }
    }

    // 3. Classify render-pure / arg-mut-pure / nontrivial helpers bottom-up across SCCs.
    //    Helpers that mutate only a host-object parameter (e.g. `props_set_children_slice(&props,
    //    &children)`) stay excluded from `arg_mut_pure` / `render_pure` / `host_args_readonly` so
    //    their call sites always record host mutations, while callers passing strictly frame-local
    //    host objects/borrows can still qualify as pure via `host_param_mutators`.
    let (purity_sets, host_param_mutators) = solve_render_purity_fixpoint(
        &graph,
        table,
        funcs,
        &interns_map,
        &intrinsic_tables,
        live,
        items,
        (&calls_react_hook, &c0_anchors, &has_nonzero_cache),
        &returns_fresh_host_obj,
        heap,
        committed_rcfree,
        ram_cache,
        digests,
        dirty_fns,
    );
    let RenderPuritySets {
        arg_mut_pure,
        render_pure,
        nontrivial_fn,
    } = purity_sets;

    // 3b. Classify functions that never mutate any JS host-handle argument in place (strict
    //     superset of `arg_mut_pure` that also permits React hooks/components so calling pure
    //     child components or custom hooks does not falsely taint their host-handle arguments).
    let host_facts = HostPurityFacts {
        returns_fresh_host_obj: Some(&returns_fresh_host_obj),
        host_param_mutators: (!host_param_mutators.is_empty()).then_some(&host_param_mutators),
        heap,
        committed_rcfree: (!committed_rcfree.is_empty()).then_some(committed_rcfree),
        table: Some(table),
    };
    let mut local_host_ro: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
    let mut host_ro_candidates: Vec<&JsName> = Vec::new();
    for name in live {
        if arg_mut_pure.contains(name) {
            local_host_ro.insert(name.clone(), Vec::new());
            continue;
        }
        let body_semantic = table
            .get(name)
            .and_then(|it| it.jir.body())
            .and_then(|b| b.semantic());
        if matches!(
            body_semantic,
            Some(BodySemantic::JsMarshalFromJs | BodySemantic::JsMarshalToJs)
        ) {
            local_host_ro.insert(name.clone(), Vec::new());
            continue;
        }
        if funcs.get(name).is_some_and(Result::is_ok) && interns_map.contains_key(name) {
            host_ro_candidates.push(name);
        }
    }
    if !host_ro_candidates.is_empty() {
        if let (Some(cache), Some(d)) = (ram_cache, digests) {
            use crate::link::thin_lto::stage2::post_o_cache::{
                combine_hash, CachedReactHostRoFnScan,
            };
            use mires_object::jir::hash::Hash128;

            let env_hash = compute_react_host_env_digest(
                table,
                funcs,
                items,
                &returns_fresh_host_obj,
                &host_param_mutators,
                heap,
                committed_rcfree,
            );
            let keys: Vec<Option<Hash128>> = host_ro_candidates
                .iter()
                .map(|&name| {
                    (!dirty_fns.contains(name))
                        .then(|| d.exact_of(name))
                        .flatten()
                        .map(|fh| combine_hash(b"mires.react.host_ro.fn.v1\0", fh, env_hash))
                })
                .collect();
            let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
            let cached_hits = cache.get_react_host_ro_fn_batch(&probe_keys);
            let mut hit_iter = cached_hits.into_iter();
            let mut misses: Vec<(&JsName, Option<Hash128>)> = Vec::new();
            for (&name, key_opt) in host_ro_candidates.iter().zip(keys) {
                let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                if let Some(entry) = hit {
                    if let Some(callees) = entry.callees {
                        local_host_ro.insert(name.clone(), callees);
                    }
                } else {
                    misses.push((name, key_opt));
                }
            }
            if !misses.is_empty() {
                let scan_one = |&(name, key_opt): &(&JsName, Option<Hash128>)| {
                    let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                    else {
                        return (name.clone(), key_opt, None);
                    };
                    (
                        name.clone(),
                        key_opt,
                        check_local_host_args_readonly(func, interns, items, funcs, host_facts),
                    )
                };
                let scanned: Vec<(JsName, Option<Hash128>, Option<Vec<JsName>>)> =
                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                        crate::par::map(&misses, scan_one)
                    } else {
                        misses.iter().map(scan_one).collect()
                    };
                let mut to_insert: Vec<(Hash128, CachedReactHostRoFnScan)> = Vec::new();
                for (name, key_opt, callees_opt) in scanned {
                    if let Some(k) = key_opt {
                        to_insert.push((
                            k,
                            CachedReactHostRoFnScan {
                                callees: callees_opt.clone(),
                            },
                        ));
                    }
                    if let Some(callees) = callees_opt {
                        local_host_ro.insert(name, callees);
                    }
                }
                if !to_insert.is_empty() {
                    cache.insert_react_host_ro_fn_batch(to_insert);
                }
            }
        } else {
            let local_host_ro_results = crate::par::map(&host_ro_candidates, |&name| {
                let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                else {
                    return (name, None);
                };
                (
                    name,
                    check_local_host_args_readonly(func, interns, items, funcs, host_facts),
                )
            });
            for (name, callees_opt) in local_host_ro_results {
                if let Some(callees) = callees_opt {
                    local_host_ro.insert(name.clone(), callees);
                }
            }
        }
    }
    let mut host_args_readonly: BTreeSet<JsName> = arg_mut_pure.clone();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| host_args_readonly.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            if !scc.iter().all(|m| local_host_ro.contains_key(m)) {
                continue;
            }
            let all_callees_ok = scc.iter().all(|m| {
                local_host_ro[m]
                    .iter()
                    .all(|c| scc_set.contains(c) || host_args_readonly.contains(c))
            });
            if all_callees_ok {
                for m in scc {
                    if host_args_readonly.insert(m.clone()) {
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // 3c. Compute whole-program mutable-`HostBox` / `react::useRef` summaries bottom-up on SCCs
    //     so hook-return stability, component scope planning, custom-hook memoization, and keyed
    //     list caching never key mutable box/ref reads on unchanged JS object identity.
    let mutable_box =
        analyze_mutable_boxes_program(&graph, table, funcs, &interns_map, live, items);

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
        let summary = compute_hook_return_summary(
            func,
            interns,
            items,
            &HookReturnSummaryEnv {
                callee_returns: &hook_returns,
                render_pure: &render_pure,
                host_args_readonly: &host_args_readonly,
                produces_jsx: &produces_jsx,
                mutable_box: &mutable_box,
            },
        );
        if summary != HookReturnSummary::Reactive {
            hook_returns.insert(name.clone(), summary);
        }
    }

    // 5. Compute field-precise read summaries for 2-arg `arg_mut_pure` `BoxRef` closures.
    let boxref_field_reads =
        collect_boxref_field_read_summaries(&extra_callees, funcs, &interns_map, &arg_mut_pure);

    let element_ctors = discover_element_ctor_helpers(&ElementCtorQuery {
        funcs,
        interns_map: &interns_map,
        live,
        graph: &graph,
        render_pure: &render_pure,
        calls_react_hook: &calls_react_hook,
        c0_anchors: &c0_anchors,
        has_nonzero_cache: &has_nonzero_cache,
    });

    let trivial_once_wrappers = collect_trivial_once_wrappers(funcs, &interns_map, live);

    ProgramReactFacts {
        graph,
        c0_anchors,
        no_memo_fns,
        no_memo_marker_wrappers,
        has_nonzero_cache,
        calls_react_hook,
        unconditional_custom_hooks,
        hook_returns,
        render_pure,
        arg_mut_pure,
        host_args_readonly,
        nontrivial_fn,
        produces_jsx,
        trivial_once_wrappers,
        element_ctors,
        returns_fresh_host_obj,
        reads_capacity,
        boxref_field_reads,
        committed_rcfree: committed_rcfree.clone(),
        mutable_box,
    }
}

/// Returns `true` when `func` is a loop-free, branch-free wrapper around a module-level
/// `HostIntrinsic::Once` or `HostIntrinsic::Init` lookup (e.g. `Child::__mires_component()`).
/// Such functions are already cached once at module scope and must not consume a per-instance
/// React `c(N)` cache slot (nor be misclassified as JSX-producing via `Once`'s closure ref).
fn collect_trivial_once_wrappers(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let live_fns: Vec<(&JsName, &Func, &Interns)> = live
        .iter()
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                return None;
            };
            Some((name, func.as_func(), interns))
        })
        .collect();
    let check_one = |&(name, func, interns): &(&JsName, &Func, &Interns)| {
        func_is_trivial_once_or_init_wrapper(func, interns).then(|| name.clone())
    };
    if live_fns.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&live_fns, check_one)
            .into_iter()
            .flatten()
            .collect()
    } else {
        live_fns.iter().filter_map(check_one).collect()
    }
}

fn func_is_trivial_once_or_init_wrapper(func: &Func, interns: &Interns) -> bool {
    let has_once_or_init = func.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Once | HostIntrinsic::Init)
            )
        })
    });
    if !has_once_or_init {
        return false;
    }
    let doms = Dominators::of(func);
    let in_loop = blocks_in_loops(func);
    let mut saw_once_or_init = false;
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if in_loop[bi.0 as usize] || matches!(blk.term, RTerm::Switch { .. }) {
            return false;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call { .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Once | HostIntrinsic::Init) => {
                        saw_once_or_init = true;
                    }
                    Some(
                        HostIntrinsic::Erase
                        | HostIntrinsic::Read
                        | HostIntrinsic::OpaqueToJs
                        | HostIntrinsic::OpaqueFromJs,
                    ) => {}
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
    saw_once_or_init
}

fn op_directly_reads_capacity(op: &Op, func: &Func, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecCapacity),
            ..
        } => true,
        OpKind::NativeVec(nv)
            if matches!(
                nv.action,
                mires_jir_ssa::repr::NativeVecAction::Capacity { .. }
            ) =>
        {
            true
        }
        OpKind::SoaVec(soa)
            if matches!(
                soa.action,
                mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
            ) =>
        {
            true
        }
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

/// Precomputed per-function cell stores, in-place mutation flags, and incoming block-param edges
/// shared by both hook-return stability and intra-function reactive analysis.
struct StabilityInputs {
    cell_stores: IndexVec<CellId, Vec<ValueId>>,
    cell_mutated_in_place: IndexVec<CellId, bool>,
    val_mutated_in_place: IndexVec<ValueId, bool>,
    val_mut_fields: BTreeMap<ValueId, BTreeSet<u32>>,
    param_in: IndexVec<ValueId, Vec<ValueId>>,
}

fn collect_stability_inputs(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    host_args_readonly: &BTreeSet<JsName>,
    produces_jsx: &BTreeSet<JsName>,
) -> StabilityInputs {
    let types = &interns.types;
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut cell_stores: IndexVec<CellId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_mutated_in_place: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut val_mutated_in_place: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut param_in: IndexVec<ValueId, Vec<ValueId>> = IndexVec::from_elem(Vec::new(), n_vals);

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

    let host_muts = collect_host_mutations(func, interns, items, host_args_readonly, produces_jsx);
    for (v, locs) in host_muts.val_mut_locs.iter_enumerated() {
        if !locs.is_empty() {
            val_mutated_in_place[v] = true;
        }
    }
    for (c, locs) in host_muts.cell_mut_locs.iter_enumerated() {
        if !locs.is_empty() {
            cell_mutated_in_place[c] = true;
        }
    }

    StabilityInputs {
        cell_stores,
        cell_mutated_in_place,
        val_mutated_in_place,
        val_mut_fields: host_muts.val_mut_fields,
        param_in,
    }
}

struct StabilityState<'a> {
    func: &'a Func,
    interns: &'a Interns,
    items: &'a ItemIndex,
    du: &'a DefsAndUses,
    mutable_box: &'a MutableBoxAnalysis,
    stable: IndexVec<ValueId, bool>,
    stable_fields_of: BTreeMap<ValueId, BTreeSet<u32>>,
    cell_stable: IndexVec<CellId, bool>,
}

impl<'a> StabilityState<'a> {
    fn new(
        func: &'a Func,
        interns: &'a Interns,
        items: &'a ItemIndex,
        du: &'a DefsAndUses,
        mutable_box: &'a MutableBoxAnalysis,
    ) -> Self {
        Self {
            func,
            interns,
            items,
            du,
            mutable_box,
            stable: IndexVec::from_elem(false, func.values.len()),
            stable_fields_of: BTreeMap::new(),
            cell_stable: IndexVec::from_elem(false, func.cells.len()),
        }
    }

    fn record_stable_fields(
        &mut self,
        res: ValueId,
        mut sf: BTreeSet<u32>,
        mut_fields: Option<&BTreeSet<u32>>,
        changed: &mut bool,
    ) {
        if let Some(mf) = mut_fields {
            sf.retain(|fi| !mf.contains(fi));
        }
        if sf.is_empty() {
            return;
        }
        if self.stable_fields_of.get(&res) != Some(&sf) {
            self.stable_fields_of.insert(res, sf);
            *changed = true;
        }
    }

    fn eval_elements_stability(
        &mut self,
        res: ValueId,
        elems: &[ValueId],
        mut_fields: Option<&BTreeSet<u32>>,
        changed: &mut bool,
    ) -> bool {
        let types = &self.interns.types;
        let mut sf = BTreeSet::new();
        let mut all_stable = true;
        for (i, &el) in elems.iter().enumerate() {
            let fi = i as u32;
            let field_mut = mut_fields.is_some_and(|mf| mf.contains(&fi));
            if !field_mut && (self.stable[el] || types.is_zst(self.func.values[el].ty)) {
                sf.insert(fi);
            } else {
                all_stable = false;
            }
        }
        if !all_stable && !sf.is_empty() {
            self.record_stable_fields(res, sf, mut_fields, changed);
        }
        all_stable
    }

    fn eval_slot_get_stability(&self, args: &[ValueId]) -> bool {
        let base = args[0];
        if self.mutable_box.vals[base] {
            return false;
        }
        if self.stable[base] {
            return true;
        }
        let Some(idx) = const_u32_val(self.func, &self.interns.types, &self.du.defs, args[1])
        else {
            return false;
        };
        u32::try_from(idx).ok().is_some_and(|u| {
            self.stable_fields_of
                .get(&base)
                .is_some_and(|sf| sf.contains(&u))
        })
    }

    fn apply_hook_return_summary(
        &mut self,
        res: ValueId,
        summary: &HookReturnSummary,
        mut_fields: Option<&BTreeSet<u32>>,
        changed: &mut bool,
    ) -> bool {
        match summary {
            HookReturnSummary::AlwaysStable => mut_fields.is_none(),
            HookReturnSummary::StableFields(sf) => {
                self.record_stable_fields(res, sf.clone(), mut_fields, changed);
                false
            }
            HookReturnSummary::Reactive => false,
        }
    }

    fn propagate_cells(&mut self, inputs: &StabilityInputs, changed: &mut bool) {
        for (ci, stores) in inputs.cell_stores.iter_enumerated() {
            if !self.cell_stable[ci]
                && !inputs.cell_mutated_in_place[ci]
                && !stores.is_empty()
                && stores.iter().all(|&v| self.stable[v])
            {
                self.cell_stable[ci] = true;
                *changed = true;
            }
        }
    }

    fn eval_hook_return_call(
        &mut self,
        op: &Op,
        res: ValueId,
        env: &HookReturnSummaryEnv<'_>,
        mut_fields: Option<&BTreeSet<u32>>,
        changed: &mut bool,
    ) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, self.interns) {
            match intr {
                HostIntrinsic::Undefined
                | HostIntrinsic::Null
                | HostIntrinsic::Init
                | HostIntrinsic::Once => true,
                HostIntrinsic::SlotGet if args.len() == 2 => self.eval_slot_get_stability(args),
                HostIntrinsic::ArrLit => {
                    self.eval_elements_stability(res, args, mut_fields, changed)
                }
                HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs
                | HostIntrinsic::ObjLit
                | HostIntrinsic::StrictEq
                | HostIntrinsic::Add => args.iter().all(|&a| self.stable[a]),
                _ => false,
            }
        } else if let Some(summary) = direct_react_hook_return_summary(op, self.interns) {
            self.apply_hook_return_summary(res, &summary, mut_fields, changed)
        } else if let RCallee::Direct { link_name, .. } = callee {
            let Some(cname) = self.interns.str(*link_name) else {
                return false;
            };
            let jn = JsName::new(cname.to_owned());
            if let Some(summary) = env.callee_returns.get(&jn) {
                self.apply_hook_return_summary(res, summary, mut_fields, changed)
            } else {
                let check_ctx = BoxReadCheckCtx {
                    func: self.func,
                    interns: self.interns,
                    items: self.items,
                    mb_facts: env.mutable_box,
                    du: self.du,
                    stable_values: Some(&self.stable),
                };
                matches!(semantic, CallSemantic::Ordinary)
                    && env.render_pure.contains(&jn)
                    && !self.mutable_box.op_reads_mutable_host_box(op, &check_ctx)
                    && args.iter().all(|&a| self.stable[a])
            }
        } else {
            false
        }
    }

    fn eval_func_call(
        &mut self,
        op: &Op,
        res: ValueId,
        facts: &ProgramReactFacts,
        mut_fields: Option<&BTreeSet<u32>>,
        changed: &mut bool,
    ) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        let types = &self.interns.types;
        if let Some(intr) = call_host_intrinsic(op, self.interns) {
            match intr {
                HostIntrinsic::Undefined
                | HostIntrinsic::Null
                | HostIntrinsic::Init
                | HostIntrinsic::Once => true,
                HostIntrinsic::SlotGet if args.len() == 2 => self.eval_slot_get_stability(args),
                HostIntrinsic::ArrLit => {
                    self.eval_elements_stability(res, args, mut_fields, changed)
                }
                HostIntrinsic::BoxNew if args.len() == 1 => {
                    !self.mutable_box.vals[res] && self.stable[args[0]]
                }
                HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs
                | HostIntrinsic::ObjLit
                | HostIntrinsic::StrictEq
                | HostIntrinsic::Add
                | HostIntrinsic::VecArr => args.iter().all(|&a| self.stable[a]),
                HostIntrinsic::Callback0
                | HostIntrinsic::Callback1
                | HostIntrinsic::Callback2
                | HostIntrinsic::Callback3
                | HostIntrinsic::Callback4 => {
                    let check_ctx = BoxReadCheckCtx {
                        func: self.func,
                        interns: self.interns,
                        items: self.items,
                        mb_facts: &facts.mutable_box,
                        du: self.du,
                        stable_values: Some(&self.stable),
                    };
                    args.iter().all(|&a| self.stable[a])
                        && !super::scopes::is_unsafe_mutable_callback(
                            op,
                            self.mutable_box,
                            &check_ctx,
                            &facts.element_ctors,
                        )
                }
                _ => false,
            }
        } else if let Some(summary) = direct_react_hook_return_summary(op, self.interns) {
            self.apply_hook_return_summary(res, &summary, mut_fields, changed)
        } else if is_jsx_element_creation_call(op, self.interns)
            || is_react_element_ctor_call(op, self.interns, &facts.element_ctors)
            || matches!(semantic, CallSemantic::GlobalAllocator)
        {
            args.iter().all(|&a| self.stable[a])
        } else if matches!(semantic, CallSemantic::Standard(_)) {
            !args
                .iter()
                .any(|&a| super::common::is_mut_ref_or_mut_ptr(types, self.func.values[a].ty))
                && args.iter().all(|&a| self.stable[a])
        } else if let RCallee::Direct { link_name, .. } = callee {
            let Some(cname) = self.interns.str(*link_name) else {
                return false;
            };
            let jn = JsName::new(cname.to_owned());
            if let Some(summary) = facts.hook_returns.get(&jn) {
                self.apply_hook_return_summary(res, summary, mut_fields, changed)
            } else {
                let check_ctx = BoxReadCheckCtx {
                    func: self.func,
                    interns: self.interns,
                    items: self.items,
                    mb_facts: &facts.mutable_box,
                    du: self.du,
                    stable_values: Some(&self.stable),
                };
                matches!(semantic, CallSemantic::Ordinary)
                    && facts.render_pure.contains(&jn)
                    && !self.mutable_box.op_reads_mutable_host_box(op, &check_ctx)
                    && args.iter().all(|&a| self.stable[a])
            }
        } else {
            false
        }
    }
}

struct HookReturnSummaryEnv<'a> {
    callee_returns: &'a BTreeMap<JsName, HookReturnSummary>,
    render_pure: &'a BTreeSet<JsName>,
    host_args_readonly: &'a BTreeSet<JsName>,
    produces_jsx: &'a BTreeSet<JsName>,
    mutable_box: &'a MutableBoxProgramFacts,
}

/// Computes `HookReturnSummary` for a hook-calling wrapper function by tracking render-invariant
/// SSA values forward across blocks, cells, and field projections.
fn compute_hook_return_summary(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    env: &HookReturnSummaryEnv<'_>,
) -> HookReturnSummary {
    let du = build_defs_and_uses(func);
    let types = &interns.types;
    let inputs = collect_stability_inputs(
        func,
        interns,
        items,
        env.host_args_readonly,
        env.produces_jsx,
    );
    let mutable_box = MutableBoxAnalysis::compute(func, interns, items, env.mutable_box, true);
    let mut state = StabilityState::new(func, interns, items, &du, &mutable_box);

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !state.stable[p]
                        && !inputs.val_mutated_in_place[p]
                        && !inputs.param_in[p].is_empty()
                    {
                        let mut_fields = inputs.val_mut_fields.get(&p);
                        let first = inputs.param_in[p][0];
                        if mut_fields.is_none()
                            && state.stable[first]
                            && inputs.param_in[p].iter().all(|&a| a == first)
                        {
                            state.stable[p] = true;
                            changed = true;
                        } else if let Some(sf) = intersect_param_stable_fields(
                            &inputs.param_in[p],
                            &state.stable,
                            &state.stable_fields_of,
                        ) {
                            state.record_stable_fields(p, sf, mut_fields, &mut changed);
                        }
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if state.stable[res] || inputs.val_mutated_in_place[res] {
                    continue;
                }
                let mut_fields = inputs.val_mut_fields.get(&res);
                let next_stable = match &op.kind {
                    OpKind::Const(_) => true,
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                        if let Some(sf) = state.stable_fields_of.get(s).cloned() {
                            state.record_stable_fields(res, sf, mut_fields, &mut changed);
                        }
                        state.stable[*s]
                    }
                    OpKind::Unary { v, .. } => state.stable[*v],
                    OpKind::Binary { l, r, .. } => state.stable[*l] && state.stable[*r],
                    OpKind::CellLoad(c) => state.cell_stable[*c],
                    OpKind::Aggregate {
                        variant: 0, fields, ..
                    } => state.eval_elements_stability(res, fields, mut_fields, &mut changed),
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        state.stable[*base]
                            || state
                                .stable_fields_of
                                .get(base)
                                .is_some_and(|sf| sf.contains(field))
                    }
                    OpKind::Call { .. } => {
                        state.eval_hook_return_call(op, res, env, mut_fields, &mut changed)
                    }
                    _ => false,
                };
                if next_stable && mut_fields.is_none() {
                    state.stable[res] = true;
                    changed = true;
                }
            }
        }
        state.propagate_cells(&inputs, &mut changed);
        if !changed {
            break;
        }
    }

    summarize_return_stability(func, types, &du, &state.stable, &state.stable_fields_of)
}

fn summarize_return_stability(
    func: &Func,
    types: &TypeTable,
    du: &DefsAndUses,
    stable: &IndexVec<ValueId, bool>,
    stable_fields_of: &BTreeMap<ValueId, BTreeSet<u32>>,
) -> HookReturnSummary {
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
    let mut ctx = ParamFieldReadCtx {
        funcs,
        interns_map,
        arg_mut_pure,
        visited: BTreeSet::new(),
    };
    ctx.compute(func, interns, 1, 4)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackedRef {
    /// `(&T,)` 1-tuple wrapper around `&T` — ONLY `Field(0)` unwraps it to `Path([])`.
    OneTuple,
    /// Value at `SmallFieldPath` relative to `*val_ref`.
    Path(SmallFieldPath),
}

struct ParamFieldReadCtx<'a> {
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &'a BTreeMap<JsName, &'a Interns>,
    arg_mut_pure: &'a BTreeSet<JsName>,
    visited: BTreeSet<(JsName, usize)>,
}

struct LocalParamReadState<'a> {
    func: &'a Func,
    interns: &'a Interns,
    reach_ret: Vec<bool>,
    cell_stores: IndexVec<CellId, Vec<ValueId>>,
    cell_loads: IndexVec<CellId, Vec<ValueId>>,
    tracked: BTreeMap<ValueId, TrackedRef>,
    queue: Vec<ValueId>,
    read_paths: BTreeSet<SmallFieldPath>,
}

impl<'a> LocalParamReadState<'a> {
    fn new(func: &'a Func, interns: &'a Interns, val_ref: ValueId, is_one_tuple: bool) -> Self {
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
        let mut tracked = BTreeMap::new();
        tracked.insert(
            val_ref,
            if is_one_tuple {
                TrackedRef::OneTuple
            } else {
                TrackedRef::Path(SmallFieldPath::empty())
            },
        );
        Self {
            func,
            interns,
            reach_ret,
            cell_stores,
            cell_loads,
            tracked,
            queue: vec![val_ref],
            read_paths: BTreeSet::new(),
        }
    }

    fn record_opaque_use(&mut self, cur_ref: TrackedRef) -> bool {
        match cur_ref {
            TrackedRef::OneTuple => false,
            TrackedRef::Path(p) if p.is_empty() => false,
            TrackedRef::Path(p) => {
                self.read_paths.insert(p);
                true
            }
        }
    }

    fn track_alias(&mut self, v: ValueId, next_ref: TrackedRef) -> bool {
        if let Some(&prev) = self.tracked.get(&v) {
            prev == next_ref
        } else {
            self.tracked.insert(v, next_ref);
            self.queue.push(v);
            true
        }
    }

    fn process_term_uses(&mut self, v: ValueId, cur_ref: TrackedRef) -> bool {
        let mut non_edge_term_use = false;
        for (bi, block) in self.func.blocks.iter_enumerated() {
            if !self.reach_ret[bi.0 as usize] {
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
                if !self.reach_ret[t.block.0 as usize] {
                    return;
                }
                for (pos, &arg) in t.args.iter().enumerate() {
                    if arg == v {
                        if let Some(&param) = self.func.blocks[t.block].params.get(pos) {
                            if let Some(&prev) = self.tracked.get(&param) {
                                if prev != cur_ref {
                                    non_edge_term_use = true;
                                }
                            } else {
                                self.tracked.insert(param, cur_ref);
                                self.queue.push(param);
                            }
                        } else {
                            non_edge_term_use = true;
                        }
                    }
                }
            });
        }
        if non_edge_term_use {
            return self.record_opaque_use(cur_ref);
        }
        true
    }

    fn process_field_use(&mut self, op: &Op, cur_ref: TrackedRef, field: u32) -> bool {
        let types = &self.interns.types;
        if cur_ref == TrackedRef::OneTuple {
            if field != 0 {
                return false;
            }
            let Some(r) = op.result else {
                return false;
            };
            return self.track_alias(r, TrackedRef::Path(SmallFieldPath::empty()));
        }
        let TrackedRef::Path(cur_path) = cur_ref else {
            return false;
        };
        let Some(next) = cur_path.push(field) else {
            if cur_path.is_empty() {
                return false;
            }
            self.read_paths.insert(cur_path);
            return true;
        };
        if let Some(r) = op.result {
            let r_ty = types.peeled(self.func.values[r].ty);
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
                if let Some(&prev) = self.tracked.get(&r) {
                    if prev != next_ref {
                        self.read_paths.insert(next);
                    }
                } else {
                    self.tracked.insert(r, next_ref);
                    self.queue.push(r);
                }
            } else {
                self.read_paths.insert(next);
            }
        } else {
            self.read_paths.insert(next);
        }
        true
    }

    fn process_view_use(&mut self, op: &Op, cur_ref: TrackedRef, projs: &[Proj]) -> bool {
        let TrackedRef::Path(cur_path) = cur_ref else {
            return false;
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
                        return false;
                    }
                    ok = false;
                    break;
                }
            }
        }
        if !saw_field {
            if let Some(r) = op.result {
                return self.track_alias(r, TrackedRef::Path(next));
            }
        } else if ok {
            self.read_paths.insert(next);
        } else {
            self.read_paths.insert(cur_path);
        }
        true
    }
}

impl ParamFieldReadCtx<'_> {
    fn compute(
        &mut self,
        func: &Func,
        interns: &Interns,
        param_idx: usize,
        depth: u8,
    ) -> BoxRefReadSummary {
        let Some((val_ref, is_one_tuple)) =
            inspect_multi_field_struct_ref_param(func, &interns.types, param_idx)
        else {
            return BoxRefReadSummary::Whole;
        };
        let du = build_defs_and_uses(func);
        let mut state = LocalParamReadState::new(func, interns, val_ref, is_one_tuple);

        while let Some(v) = state.queue.pop() {
            let cur_ref = state.tracked[&v];
            if du.term_uses[v] && !state.process_term_uses(v, cur_ref) {
                return BoxRefReadSummary::Whole;
            }
            for &(bi, oi) in &du.uses[v] {
                if !state.reach_ret[bi.0 as usize] {
                    continue;
                }
                let Some(op) = func.blocks[bi].op(oi) else {
                    if !state.record_opaque_use(cur_ref) {
                        return BoxRefReadSummary::Whole;
                    }
                    continue;
                };
                if !self.process_op_use(&mut state, op, v, cur_ref, depth) {
                    return BoxRefReadSummary::Whole;
                }
            }
        }

        if state.read_paths.is_empty() {
            BoxRefReadSummary::Whole
        } else {
            BoxRefReadSummary::Fields(state.read_paths)
        }
    }

    fn process_op_use(
        &mut self,
        state: &mut LocalParamReadState<'_>,
        op: &Op,
        v: ValueId,
        cur_ref: TrackedRef,
        depth: u8,
    ) -> bool {
        let types = &state.interns.types;
        match &op.kind {
            OpKind::Drop { .. } => true,
            OpKind::CellStore { cell, v: sv } if *sv == v => {
                if state.cell_stores[*cell].len() != 1 {
                    return state.record_opaque_use(cur_ref);
                }
                let loads = state.cell_loads[*cell].clone();
                loads
                    .into_iter()
                    .all(|loaded| state.track_alias(loaded, cur_ref))
            }
            OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                let Some(r) = op.result else { return false };
                state.track_alias(r, cur_ref)
            }
            OpKind::Deref(s) if *s == v => {
                let Some(r) = op.result else { return false };
                match cur_ref {
                    TrackedRef::OneTuple => false,
                    TrackedRef::Path(cur_path) if cur_path.is_empty() => {
                        state.track_alias(r, cur_ref)
                    }
                    TrackedRef::Path(cur_path) => {
                        state.read_paths.insert(cur_path);
                        true
                    }
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v => state.process_field_use(op, cur_ref, *field),
            OpKind::BorrowView {
                root: Root::Value(base),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(base),
                path: projs,
                ..
            } if *base == v => state.process_view_use(op, cur_ref, projs),
            OpKind::Aggregate { fields, .. }
                if cur_ref == TrackedRef::Path(SmallFieldPath::empty())
                    && fields.len() == 1
                    && fields[0] == v =>
            {
                let Some(r) = op.result else { return false };
                matches!(
                    types
                        .get(types.peeled(state.func.values[r].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Tuple(elems)) if elems.len() == 1
                ) && state.track_alias(r, TrackedRef::OneTuple)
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
                self.process_callee_forwarding(state, *link_name, args, v, depth)
            }
            _ => state.record_opaque_use(cur_ref),
        }
    }

    fn process_callee_forwarding(
        &mut self,
        state: &mut LocalParamReadState<'_>,
        link_name: StrId,
        args: &[ValueId],
        v: ValueId,
        depth: u8,
    ) -> bool {
        let Some(cname_str) = state.interns.str(link_name) else {
            return false;
        };
        let cname = JsName::new(cname_str.to_owned());
        if !self.arg_mut_pure.contains(&cname) {
            return false;
        }
        let (Some(Ok(cfunc)), Some(&cinterns)) =
            (self.funcs.get(&cname), self.interns_map.get(&cname))
        else {
            return false;
        };
        for (ai, &a) in args.iter().enumerate() {
            if a != v {
                continue;
            }
            if !self.visited.insert((cname.clone(), ai)) {
                return false;
            }
            let sub = self.compute(cfunc, cinterns, ai, depth - 1);
            self.visited.remove(&(cname.clone(), ai));
            match sub {
                BoxRefReadSummary::Whole => return false,
                BoxRefReadSummary::Fields(sub_paths) => {
                    state.read_paths.extend(sub_paths);
                }
            }
        }
        true
    }
}

fn inspect_multi_field_struct_ref_param(
    func: &Func,
    types: &TypeTable,
    param_idx: usize,
) -> Option<(ValueId, bool)> {
    let &val_ref = func.params().get(param_idx)?;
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
        _ => return None,
    };
    let is_multi_field_struct = matches!(
        types.get(types.peeled(pointee_ty)).map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) if fields.iter().filter(|f| !types.is_zst(f.ty)).count() >= 2
    );
    is_multi_field_struct.then_some((val_ref, is_one_tuple))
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
                ty = fields.get(crate::jir::types::FieldIdx(field_idx))?.ty;
            }
            TypeKind::Tuple(elems) => {
                ty = *elems.get(field_idx as usize)?;
            }
            _ => return None,
        }
    }
    Some(ty)
}

fn collect_param_aliases(func: &Func, interns: &Interns) -> BTreeSet<ValueId> {
    let types = &interns.types;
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
    param_aliases
}

struct PropReadJsxSites {
    raw_prop_reads: BTreeMap<ValueId, (ValueId, StrId)>,
    jsx_ops: BTreeSet<(RBlockId, usize)>,
}

fn collect_prop_reads_and_jsx_ops(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> PropReadJsxSites {
    let param_aliases = collect_param_aliases(func, interns);
    let mut raw_prop_reads: BTreeMap<ValueId, (ValueId, StrId)> = BTreeMap::new();
    let mut jsx_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    let mut inspect_op = |bi: RBlockId, oi: usize, op: &Op| {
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
    };

    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            inspect_op(bi, oi, op);
        }
        if let Some(inv) = block.invoke_op() {
            inspect_op(bi, block.plain_ops.len(), inv);
        }
    }

    PropReadJsxSites {
        raw_prop_reads,
        jsx_ops,
    }
}

impl FunctionReactAnalysis {
    /// Runs intra-function reactive analysis on a single component or custom hook `func`.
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

        let PropReadJsxSites {
            raw_prop_reads,
            jsx_ops,
        } = collect_prop_reads_and_jsx_ops(func, interns, &du, items, facts);

        // Propagate render-invariant (`stable_values`) forward through ops, cells, and block params.
        let inputs = collect_stability_inputs(
            func,
            interns,
            items,
            &facts.host_args_readonly,
            &facts.produces_jsx,
        );
        let mutable_box =
            MutableBoxAnalysis::compute(func, interns, items, &facts.mutable_box, true);
        let mut state = StabilityState::new(func, interns, items, &du, &mutable_box);

        for _ in 0..8 {
            let mut changed = false;
            for (bi, block) in func.blocks.iter_enumerated() {
                if bi != RBlockId(0) {
                    for &p in &block.params {
                        if !state.stable[p]
                            && !inputs.val_mutated_in_place[p]
                            && !inputs.param_in[p].is_empty()
                        {
                            let mut_fields = inputs.val_mut_fields.get(&p);
                            let first = inputs.param_in[p][0];
                            if mut_fields.is_none()
                                && state.stable[first]
                                && inputs.param_in[p].iter().all(|&a| a == first)
                            {
                                state.stable[p] = true;
                                changed = true;
                            }
                        }
                    }
                }
                for op in block.all_ops() {
                    let Some(res) = op.result else { continue };
                    if state.stable[res] || inputs.val_mutated_in_place[res] {
                        continue;
                    }
                    let mut_fields = inputs.val_mut_fields.get(&res);
                    let next_stable = match &op.kind {
                        OpKind::Const(_) => true,
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                            if let Some(sf) = state.stable_fields_of.get(s).cloned() {
                                state.record_stable_fields(res, sf, mut_fields, &mut changed);
                            }
                            state.stable[*s]
                        }
                        OpKind::Unary { v, .. }
                        | OpKind::Repeat { v, .. }
                        | OpKind::Discriminant(v) => state.stable[*v],
                        OpKind::Binary { l, r, .. } => state.stable[*l] && state.stable[*r],
                        OpKind::SliceView { ptr, len } => state.stable[*ptr] && state.stable[*len],
                        OpKind::CellLoad(c) => state.cell_stable[*c],
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } => state.cell_stable[*c],
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            ..
                        } => state.stable[*v],
                        OpKind::Aggregate {
                            variant: 0, fields, ..
                        } => state.eval_elements_stability(res, fields, mut_fields, &mut changed),
                        OpKind::Aggregate { fields, .. } => fields
                            .iter()
                            .all(|&f| state.stable[f] || types.is_zst(func.values[f].ty)),
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            state.stable[*base]
                                || state
                                    .stable_fields_of
                                    .get(base)
                                    .is_some_and(|sf| sf.contains(field))
                        }
                        OpKind::Field { base, .. } | OpKind::Deref(base) => state.stable[*base],
                        OpKind::Call { .. } => {
                            state.eval_func_call(op, res, facts, mut_fields, &mut changed)
                        }
                        _ => false,
                    };
                    if next_stable && mut_fields.is_none() {
                        state.stable[res] = true;
                        changed = true;
                    }
                }
            }
            state.propagate_cells(&inputs, &mut changed);
            if !changed {
                break;
            }
        }

        let stable_values = state.stable;
        Self {
            du,
            doms,
            in_loop,
            stable_values,
            mutable_box,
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
        || is_react_element_ctor_call(op, interns, &facts.element_ctors)
    {
        return true;
    }
    let OpKind::Call { callee, args, .. } = &op.kind else {
        return false;
    };
    let jsx_without_hooks = |name: &JsName| {
        facts.produces_jsx.contains(name)
            && !facts.calls_react_hook.contains(name)
            && !facts.trivial_once_wrappers.contains(name)
    };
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
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper without rcfree set used by unit tests"
    )
)]
pub(super) fn eq_class_of(interns: &Interns, heap: &HeapPlan, ty: TypeId) -> EqClass {
    classify_eq_class(interns, heap, ty, MAX_EQ_DEPTH)
}

/// Convenience wrapper for `classify_eq_class_with_rcfree` at default max depth.
pub(super) fn eq_class_of_with_rcfree(
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
) -> EqClass {
    classify_eq_class_with_rcfree(interns, heap, committed_rcfree, ty, MAX_EQ_DEPTH)
}

/// Returns `true` if `ty` can be stored directly in a `c(K)` cache slot without `HostBox` via
/// `RawToJs`/`RawFromJs` (deeply-`Freeze`, effectively no-op drop under GC `HeapPlan`, not a
/// ref/ptr or top-level host handle).
#[cfg(test)]
pub(super) fn is_raw_js_slot_storable(types: &TypeTable, heap: &HeapPlan, ty: TypeId) -> bool {
    let empty = BTreeSet::new();
    !is_any_ref_or_ptr(types, ty)
        && !is_host_handle_like(types, ty)
        && is_deeply_freeze_for_memo_elision(types, ty, MAX_EQ_DEPTH)
        && !ty_needs_effective_drop(types, heap, &empty, ty)
}

pub(super) fn is_raw_js_slot_storable_with_rcfree(
    interns: &Interns,
    heap: &HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    ty: TypeId,
) -> bool {
    let types = &interns.types;
    (!is_any_ref_or_ptr(types, ty) || is_thin_str_ref(types, heap, ty))
        && !is_host_handle_like(types, ty)
        && is_deeply_freeze_with_rcfree(interns, heap, ty, committed_rcfree, MAX_EQ_DEPTH)
        && !ty_needs_effective_drop(types, heap, committed_rcfree, ty)
}

#[cfg(test)]
mod vec_repr_tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, HeapAllocator, IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    use super::*;

    #[test]
    fn per_type_disqualified_vec_classifies_opaque_while_sibling_stays_native_vec() {
        let mut interns = Interns::default();
        let nz1 = NonZeroU64::new(1).expect("nz1");
        let nz4 = NonZeroU64::new(4).expect("nz4");
        let u8_ty = TypeId(0);
        let i32_ty = TypeId(1);
        let vec_u8 = TypeId(2);
        let vec_i32 = TypeId(3);
        let s_vec = interns.intern_str("Vec");

        interns.intern_type(TypeDescriptor {
            id: u8_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(u8_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(i32_ty),
        });
        for (id, elem) in [(vec_u8, u8_ty), (vec_i32, i32_ty)] {
            let mut js = JsFacts::plain(id);
            js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 10,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..Default::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4),
                js,
            });
        }

        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_vec_internally_accessed(BTreeSet::from([vec_u8]));
        assert_eq!(eq_class_of(&interns, &heap, vec_u8), EqClass::Opaque);
        assert_eq!(
            eq_class_of(&interns, &heap, vec_i32),
            EqClass::NativeVec(i32_ty)
        );
    }
}
