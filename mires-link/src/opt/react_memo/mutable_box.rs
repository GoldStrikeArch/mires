//! Whole-program and intra-function mutable-`HostBox` / `react::useRef` analysis.
//!
//! A `HostBox<T>` (or `react::useRef` object) whose inner payload mutates in place via
//! `HostIntrinsic::BoxMut`, `BoxTake`, `BoxDrop`, 2-arg `BoxNew` (`box_replace`), or
//! `PropSet(useRef, ...)` keeps the exact same JS object identity (`===`) across renders even when
//! its payload changes.
//!
//! Therefore:
//! - Passing the handle itself into an event callback or `use_effect` closure remains sound to
//!   key on handle identity (or treat as render-invariant when `stable_values[h] == true`).
//! - **Reading** the payload or property of a mutable handle (`BoxRef`, `BoxVal`, `BoxAlive`,
//!   `PropGet`, `SlotGet`, or calling any helper that reads a `HostBox` / ref parameter) MUST
//!   NEVER be marked render-invariant (`stable`) or memoized keyed on the handle's JS identity.
//!
//! All facts are derived purely from general SSA, callgraph SCC, and `TypeTable` semantics.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, JsOp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::analysis::callgraph::Callgraph;
use crate::analysis::heap::is_unsafe_cell_descriptor;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    CellId, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, DefinitionId, ItemId, StandardOperation, TypeId,
};
use crate::jir::types::{
    AdtKind, BoundaryKind, FloatWidth, IntWidth, RepresentationCandidate, TypeKind, TypeTable,
    WellKnownAdt,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

use super::common::{
    build_defs_and_uses, can_reach_return, decode_extern_desc, host_closure_arg_specs,
    is_direct_react_hook_call, is_enum_adt, is_freeze_box_payload, is_host_handle_like,
    resolve_closure_fn_name, resolve_env_closure_fn_name, single_non_zst_field,
    type_contains_interior_mutability, type_may_contain_host_handle, DefsAndUses,
};

/// How a function parameter (or closure environment) accesses a `HostBox` or host-ref handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ParamFieldAccess {
    /// Whole parameter (or an opaque/single-field-unwrapped projection of it).
    Whole,
    /// Only these specific product fields (e.g. closure upvar indices) are accessed.
    Fields(BTreeSet<u32>),
}

impl ParamFieldAccess {
    fn merge(&mut self, other: &Self) -> bool {
        match (self, other) {
            (Self::Whole, _) => false,
            (slot @ Self::Fields(_), Self::Whole) => {
                *slot = Self::Whole;
                true
            }
            (Self::Fields(dst), Self::Fields(src)) => {
                let before = dst.len();
                dst.extend(src.iter().copied());
                dst.len() != before
            }
        }
    }

    fn matches_fields(&self, fields: &BTreeSet<u32>) -> bool {
        match self {
            Self::Whole => !fields.is_empty(),
            Self::Fields(acc) => acc.iter().any(|f| fields.contains(f)),
        }
    }
}

/// Per-parameter summary of `HostBox` / host-ref accesses in a function.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ParamAccessSummary {
    pub(super) params: BTreeMap<usize, ParamFieldAccess>,
}

impl ParamAccessSummary {
    fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    fn record_origins(&mut self, origins: &BTreeMap<usize, ParamFieldAccess>) -> bool {
        let mut changed = false;
        for (&pi, acc) in origins {
            match self.params.get_mut(&pi) {
                Some(existing) => {
                    if existing.merge(acc) {
                        changed = true;
                    }
                }
                None => {
                    self.params.insert(pi, acc.clone());
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Distinguishes `HostBox` payload reads (`BoxRef`/`BoxVal`/`BoxAlive`) from general host
/// property/slot reads (`PropGet`/`SlotGet`) on function parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct HostReadParamSummary {
    pub(super) box_reads: ParamAccessSummary,
    pub(super) prop_reads: ParamAccessSummary,
}

impl HostReadParamSummary {
    fn is_empty(&self) -> bool {
        self.box_reads.is_empty() && self.prop_reads.is_empty()
    }
}

/// Summary of whether a function returns a mutable `HostBox` / `react::useRef`-derived handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum MutableBoxReturnSummary {
    /// Entire return value (or an unprojected/single-field return) may be a mutable box/ref.
    Whole,
    /// Product return where these field indices may be mutable box/ref handles.
    Fields(BTreeSet<u32>),
}

impl MutableBoxReturnSummary {
    fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Whole, _) => {}
            (slot @ Self::Fields(_), Self::Whole) => *slot = Self::Whole,
            (Self::Fields(dst), Self::Fields(src)) => dst.extend(src.iter().copied()),
        }
    }
}

/// Cross-`Interns` structural identity for a concrete `HostBox<T>` payload type `T`.
///
/// Distinguishes mutations on e.g. `HostBox<u32>` (`use_ref(|| 0_u32)`) from immutable
/// `HostBox<Board>` (`State<Board>::with`), while failing closed (`None` -> wildcard) on
/// erased/opaque/dynamic/closure/`JsValue` payloads or deeply nested types.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum HostBoxPayloadKey {
    Bool,
    Char,
    Integer {
        signed: bool,
        bits: u8,
    },
    Float(u8),
    Str,
    Never,
    Tuple(Vec<Self>),
    Array {
        element: Box<Self>,
        length: u64,
    },
    Slice(Box<Self>),
    Reference {
        mutable: bool,
        pointee: Box<Self>,
    },
    RawPointer {
        mutable: bool,
        pointee: Box<Self>,
    },
    Adt {
        def: DefinitionId,
        args: Vec<Self>,
    },
    Closure {
        def: DefinitionId,
        upvars: Vec<Self>,
    },
    FnDef(DefinitionId),
    Dynamic {
        principal: Option<mires_object::jir::semantic::TraitRefKey>,
        auto: Vec<DefinitionId>,
    },
    Pattern(Box<Self>),
}

/// Per-ADT-definition set of mutated `HostBox<T>` payload types.
///
/// `None` for a `DefinitionId` means fail-closed wildcard (an erased, non-generic, or
/// non-canonical payload type was mutated, so every `HostBox<*>` of that `DefinitionId` is
/// treated as mutable).
#[derive(Clone, Debug, Default)]
pub(super) struct MutatedHostBoxPayloads {
    by_def: BTreeMap<DefinitionId, Option<BTreeSet<HostBoxPayloadKey>>>,
}

impl MutatedHostBoxPayloads {
    fn record_key(&mut self, def: DefinitionId, key: Option<HostBoxPayloadKey>) {
        match key {
            Some(k) => match self.by_def.entry(def) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(Some(BTreeSet::from([k])));
                }
                std::collections::btree_map::Entry::Occupied(mut o) => {
                    if let Some(set) = o.get_mut() {
                        set.insert(k);
                    }
                }
            },
            None => {
                self.by_def.insert(def, None);
            }
        }
    }

    fn record(&mut self, types: &TypeTable, def: DefinitionId, ty: TypeId) {
        let key = peel_ref_first_adt_arg(types, ty)
            .and_then(|pt| canonical_host_box_payload_key(types, pt, 16));
        self.record_key(def, key);
    }

    fn merge(&mut self, other: Self) {
        for (def, entry) in other.by_def {
            match entry {
                None => {
                    self.by_def.insert(def, None);
                }
                Some(keys) => {
                    for k in keys {
                        self.record_key(def, Some(k));
                    }
                }
            }
        }
    }

    fn matches(&self, types: &TypeTable, def: DefinitionId, args: &[TypeId]) -> bool {
        let Some(Some(keys)) = self.by_def.get(&def) else {
            return true;
        };
        let Some(&payload_ty) = args.first() else {
            return true;
        };
        let Some(key) = canonical_host_box_payload_key(types, payload_ty, 16) else {
            return true;
        };
        keys.contains(&key)
    }
}

fn canonical_host_box_payload_key(
    types: &TypeTable,
    ty: TypeId,
    depth: u8,
) -> Option<HostBoxPayloadKey> {
    if depth == 0 {
        return None;
    }
    let desc = types.get(ty)?;
    if desc.boundary_kind() == BoundaryKind::HostAny {
        return None;
    }
    match &desc.kind {
        TypeKind::Bool => Some(HostBoxPayloadKey::Bool),
        TypeKind::Char => Some(HostBoxPayloadKey::Char),
        TypeKind::Integer { signed, width } => {
            let bits = match width {
                IntWidth::W8 => 8,
                IntWidth::W16 => 16,
                IntWidth::W32 => 32,
                IntWidth::W64 => 64,
                IntWidth::W128 => 128,
            };
            Some(HostBoxPayloadKey::Integer {
                signed: *signed,
                bits,
            })
        }
        TypeKind::Float(width) => {
            let bits = match width {
                FloatWidth::F16 => 16,
                FloatWidth::F32 => 32,
                FloatWidth::F64 => 64,
                FloatWidth::F128 => 128,
            };
            Some(HostBoxPayloadKey::Float(bits))
        }
        TypeKind::Str => Some(HostBoxPayloadKey::Str),
        TypeKind::Never => Some(HostBoxPayloadKey::Never),
        TypeKind::Tuple(elems) => elems
            .iter()
            .map(|&e| canonical_host_box_payload_key(types, e, depth - 1))
            .collect::<Option<Vec<_>>>()
            .map(HostBoxPayloadKey::Tuple),
        TypeKind::Array { element, length } => {
            canonical_host_box_payload_key(types, *element, depth - 1).map(|el| {
                HostBoxPayloadKey::Array {
                    element: Box::new(el),
                    length: *length,
                }
            })
        }
        TypeKind::Slice(element) => canonical_host_box_payload_key(types, *element, depth - 1)
            .map(|el| HostBoxPayloadKey::Slice(Box::new(el))),
        TypeKind::Reference { pointee, mutable } => {
            canonical_host_box_payload_key(types, *pointee, depth - 1).map(|pt| {
                HostBoxPayloadKey::Reference {
                    mutable: *mutable,
                    pointee: Box::new(pt),
                }
            })
        }
        TypeKind::RawPointer { pointee, mutable } => {
            canonical_host_box_payload_key(types, *pointee, depth - 1).map(|pt| {
                HostBoxPayloadKey::RawPointer {
                    mutable: *mutable,
                    pointee: Box::new(pt),
                }
            })
        }
        TypeKind::Pattern(inner) => canonical_host_box_payload_key(types, *inner, depth - 1)
            .map(|inner| HostBoxPayloadKey::Pattern(Box::new(inner))),
        TypeKind::Adt { def, args, .. } => args
            .iter()
            .map(|&a| canonical_host_box_payload_key(types, a, depth - 1))
            .collect::<Option<Vec<_>>>()
            .map(|args| HostBoxPayloadKey::Adt { def: *def, args }),
        TypeKind::Closure { def, upvars, .. } => upvars
            .iter()
            .map(|&u| canonical_host_box_payload_key(types, u, depth - 1))
            .collect::<Option<Vec<_>>>()
            .map(|upvars| HostBoxPayloadKey::Closure { def: *def, upvars }),
        TypeKind::FnDef { def, .. } => Some(HostBoxPayloadKey::FnDef(*def)),
        TypeKind::Dynamic { principal, auto } => Some(HostBoxPayloadKey::Dynamic {
            principal: *principal,
            auto: auto.clone(),
        }),
        TypeKind::Opaque
        | TypeKind::FnPtr { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => None,
    }
}

/// Returns `true` iff `callee` is the cold `RCallee::Runtime { member: "box_mut", sysroot: false }`
/// error-throw call emitted when `opt::inline` SSA-inlines a `HostIntrinsic::BoxMut` borrow.
fn is_inlined_box_mut_err_call(callee: &RCallee, interns: &Interns) -> bool {
    matches!(
        callee,
        RCallee::Runtime {
            sysroot: false,
            member,
        } if interns.str(*member) == Some(mires_runtime::rt_helper::ShimHelper::BoxMut.js_name())
    )
}

/// Whole-program mutable-`HostBox` / `useRef` facts computed once over `live` functions.
#[derive(Clone, Debug, Default)]
pub(super) struct MutableBoxProgramFacts {
    pub(super) forwards_param_to_return: BTreeMap<JsName, ParamAccessSummary>,
    pub(super) mutates_host_box_params: BTreeMap<JsName, ParamAccessSummary>,
    pub(super) reads_host_box_params: BTreeMap<JsName, HostReadParamSummary>,
    pub(super) returns_mutable_host_box: BTreeMap<JsName, MutableBoxReturnSummary>,
    pub(super) mutable_box_adt_defs: BTreeSet<DefinitionId>,
    /// Nominal typed host-handle ADTs passed directly to `Box*` intrinsics (`HostBox<T>`).
    /// Distinguished from dedicated mutable wrapper ADTs (`Ref<T>`, `NodeRef<T>`) so `State<T>` /
    /// `Memo<T>` local `HostBox<T>` conversions are not falsely tainted when `HostBox<T>` is
    /// mutated elsewhere.
    pub(super) host_box_adt_defs: BTreeSet<DefinitionId>,
    /// Concrete payload types `T` mutated on generic `HostBox<T>` handles (`None` = wildcard).
    pub(super) mutated_host_box_payloads: MutatedHostBoxPayloads,
    /// Dedicated mutable wrapper ADTs (`mutable_box_adt_defs \ host_box_adt_defs`, e.g. `Ref<T>`,
    /// `NodeRef<T>`).
    pub(super) dedicated_mutable_adt_defs: BTreeSet<DefinitionId>,
    /// `BoxRef` closure bodies whose payload parameter `&T` is not deeply `Freeze`.
    pub(super) non_freeze_boxref_closures: BTreeSet<JsName>,
    /// Functions that transitively execute a `BoxAlive` read or a `BoxRef`/`BoxVal` read on a
    /// non-`Freeze` payload type (e.g. `Cell`, `RefCell`, `Mutex`, `Atomic*`, `HostBox`).
    pub(super) reads_non_freeze_box: BTreeSet<JsName>,
    /// Functions that transitively read a dedicated mutable ref wrapper (`Ref<T>`, `NodeRef`), a
    /// `useRef` / mutated handle, an untracked `HostBox` (e.g. loaded through slice/iterator/
    /// map/TLS indirection where `reads_host_box_params` cannot map the read back to a parameter),
    /// or mutable `Rc`/`Arc` refcounts.
    pub(super) reads_mutable_box_anywhere: BTreeSet<JsName>,
    /// Live functions naming `alloc::fmt::format` / `std::fmt::format` / `format_inner`.
    pub(super) format_inner_fns: BTreeSet<JsName>,
    /// Live functions proven by `purity::func_only_formats_primitive_display` to format strictly
    /// builtin primitives / `&str` / `String` (never arbitrary user `Display` impls).
    pub(super) primitive_format_caller_items: BTreeSet<ItemId>,
}

/// Intra-function may-analysis of values (and product fields) that may hold a mutable `HostBox`
/// or `react::useRef` handle.
pub(super) struct MutableBoxAnalysis {
    pub(super) vals: IndexVec<ValueId, bool>,
    pub(super) fields: BTreeMap<ValueId, BTreeSet<u32>>,
}

/// Read-only context for checking whether an op reads a mutable `HostBox` / ref handle.
#[derive(Clone, Copy)]
pub(super) struct BoxReadCheckCtx<'a> {
    pub(super) func: &'a Func,
    pub(super) interns: &'a Interns,
    pub(super) items: &'a ItemIndex,
    pub(super) mb_facts: &'a MutableBoxProgramFacts,
    pub(super) du: &'a DefsAndUses,
    pub(super) stable_values: Option<&'a IndexVec<ValueId, bool>>,
}

/// Returns `true` iff `op` is a direct `module = "react"` `useRef` extern call.
pub(super) fn is_direct_use_ref_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Module(spec),
            ..
        } if spec.as_str() == "react" && desc.name == "useRef"
    )
}

/// Computes all whole-program mutable-`HostBox` / `useRef` facts bottom-up on `graph.sccs`.
pub(super) fn analyze_mutable_boxes_program(
    graph: &Callgraph,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> MutableBoxProgramFacts {
    let forwards_param_to_return = compute_forwards_param_to_return(graph, funcs, interns_map);
    let (mutates_host_box_params, reads_host_box_params, origin_tables) =
        compute_param_box_accesses(graph, funcs, interns_map, items, &forwards_param_to_return);
    let returns_mutable_host_box = compute_returns_mutable_host_box(
        graph,
        funcs,
        interns_map,
        items,
        &origin_tables,
        &forwards_param_to_return,
        &mutates_host_box_params,
    );
    let (mutable_box_adt_defs, host_box_adt_defs, mutated_host_box_payloads) =
        collect_mutable_box_adt_defs(
            funcs,
            interns_map,
            live,
            &forwards_param_to_return,
            &returns_mutable_host_box,
            &mutates_host_box_params,
        );
    let dedicated_mutable_adt_defs: BTreeSet<DefinitionId> = mutable_box_adt_defs
        .difference(&host_box_adt_defs)
        .copied()
        .collect();
    let (non_freeze_boxref_closures, reads_non_freeze_box) =
        compute_non_freeze_box_reads(graph, funcs, interns_map, live, items);
    let mut format_inner_fns: BTreeSet<JsName> = BTreeSet::new();
    let mut format_candidates: Vec<(&Func, &Interns)> = Vec::new();
    for name in live {
        if let Some(link_item) = table.get(name) {
            if super::purity::is_format_inner_link_item(name.as_str(), link_item) {
                format_inner_fns.insert(name.clone());
            }
        }
        if let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) {
            format_candidates.push((func.as_func(), interns));
        }
    }
    let check_fmt = |&(func, interns): &(&Func, &Interns)| {
        super::purity::func_only_formats_primitive_display(func, interns, Some(table), items)
            .then_some(func.item)
    };
    let primitive_format_caller_items: BTreeSet<ItemId> =
        if format_candidates.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&format_candidates, check_fmt)
                .into_iter()
                .flatten()
                .collect()
        } else {
            format_candidates.iter().filter_map(check_fmt).collect()
        };
    let mut facts = MutableBoxProgramFacts {
        forwards_param_to_return,
        mutates_host_box_params,
        reads_host_box_params,
        returns_mutable_host_box,
        mutable_box_adt_defs,
        host_box_adt_defs,
        mutated_host_box_payloads,
        dedicated_mutable_adt_defs,
        non_freeze_boxref_closures,
        reads_non_freeze_box,
        reads_mutable_box_anywhere: BTreeSet::new(),
        format_inner_fns,
        primitive_format_caller_items,
    };
    facts.reads_mutable_box_anywhere = compute_reads_mutable_box_anywhere(
        graph,
        funcs,
        interns_map,
        items,
        &origin_tables,
        &facts,
    );
    facts
}

/// Returns `true` iff `op` inside `func` is a stdlib `format!` call (`FormatArgsToString`,
/// `StringFmtWriteFmt`, or `alloc::fmt::format` / `format_inner`) AND `func` is proven by
/// `purity::func_only_formats_primitive_display` to format strictly builtin primitives / `&str` /
/// `String`, so `core::fmt::write`'s internal `RCallee::Indirect` cannot invoke user `Display`
/// impls or read mutable refs.
fn is_verified_primitive_format_call(
    op: &Op,
    func: &Func,
    interns: &Interns,
    facts: &MutableBoxProgramFacts,
) -> bool {
    if !facts.primitive_format_caller_items.contains(&func.item) {
        return false;
    }
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return false;
    };
    if matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::FormatArgsToString | StandardOperation::StringFmtWriteFmt
        )
    ) {
        return true;
    }
    if !matches!(semantic, CallSemantic::Ordinary) {
        return false;
    }
    let (RCallee::Direct { link_name, .. }, Some(res), [arg]) =
        (callee, op.result, args.as_slice())
    else {
        return false;
    };
    let Some(sym) = interns.str(*link_name) else {
        return false;
    };
    if !facts.format_inner_fns.contains(sym) {
        return false;
    }
    let Some(res_desc) = interns.types.get(interns.types.peeled(func.values[res].ty)) else {
        return false;
    };
    if res_desc.candidate() != RepresentationCandidate::String {
        return false;
    }
    let Some(arg_desc) = interns
        .types
        .get(interns.types.peeled(func.values[*arg].ty))
    else {
        return false;
    };
    matches!(
        &arg_desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Struct { name, .. },
            ..
        } if interns.str(*name) == Some("Arguments")
    )
}

/// Whether `semantic` is a non-host Rust function call whose MIR body (`RCallee::Direct`) can be
/// analyzed and propagated through mutable-box summaries (covering `Ordinary`, `Standard`,
/// `RawParts` such as `alloc::collections::retain::retain_raw`, and `GlobalAllocator`).
fn is_direct_rust_call_semantic(semantic: &CallSemantic) -> bool {
    !semantic.is_host()
}

fn is_handle_passthrough_intrinsic(intr: HostIntrinsic) -> bool {
    matches!(
        intr,
        HostIntrinsic::Erase
            | HostIntrinsic::Read
            | HostIntrinsic::RawToJs
            | HostIntrinsic::RawFromJs
            | HostIntrinsic::OpaqueToJs
            | HostIntrinsic::OpaqueFromJs
    )
}

fn is_copy_like_rust_intrinsic(interns: &Interns, name: crate::jir::interns::StrId) -> bool {
    matches!(
        interns.str(name),
        Some(
            "read_via_copy"
                | "transmute"
                | "transmute_unchecked"
                | "offset"
                | "arith_offset"
                | "slice_get_unchecked"
                | "aggregate_raw_ptr"
        )
    )
}

fn is_atomic_load_intrinsic(interns: &Interns, name: crate::jir::interns::StrId) -> bool {
    interns
        .str(name)
        .is_some_and(|n| n.starts_with("atomic_load"))
}

/// Returns `true` iff `op` observes mutable `Rc`/`Arc` reference counts.
fn std_op_observes_refcount(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::RcStrongCount
            | StandardOperation::RcGetMut
            | StandardOperation::RcMakeMut
            | StandardOperation::RcTryUnwrap
    )
}

/// Standard `Rc`/`Arc` bookkeeping operations whose internal MIR touches `RcInner::strong` /
/// `ArcInner::strong` without exposing refcounts or reading a `HostBox`.
fn std_op_is_rc_bookkeeping(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::RcNew
            | StandardOperation::RcClone
            | StandardOperation::RcDeref
            | StandardOperation::RcDrop
            | StandardOperation::RcFromVec
            | StandardOperation::RcFromSliceCopy
            | StandardOperation::RcFromBox
            | StandardOperation::RcFromStr
            | StandardOperation::RcFromString
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcPtrEq
            | StandardOperation::RcAllocSlice
            | StandardOperation::ArcAllocSlice
    )
}

/// Standard container/smart-pointer operations whose return value forwards `args[0]` even when the
/// callee's MIR body is absent or intercepted.
fn std_op_forwards_arg0(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::BoxNew
            | StandardOperation::VecAsSlice
            | StandardOperation::VecAsMutSlice
            | StandardOperation::VecPop
            | StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecSplitOff
            | StandardOperation::VecIndex
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecClone
            | StandardOperation::SliceToVec
            | StandardOperation::VecFromElem
            | StandardOperation::VecFromBoxArray
            | StandardOperation::VecIter
            | StandardOperation::VecIterMut
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecPop
            | StandardOperation::NativeVecIntoBoxedSlice
            | StandardOperation::NativeVecFromArray
            | StandardOperation::NativeVecFromRawParts
            | StandardOperation::RcNew
            | StandardOperation::RcDeref
            | StandardOperation::RcClone
            | StandardOperation::RcFromVec
            | StandardOperation::RcFromSliceCopy
            | StandardOperation::RcFromBox
            | StandardOperation::BTreeMapGet
            | StandardOperation::BTreeMapGetMut
            | StandardOperation::BTreeMapRemove
            | StandardOperation::BTreeMapClone
            | StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapIterClone
            | StandardOperation::BTreeMapKeys
            | StandardOperation::BTreeMapKeysClone
            | StandardOperation::BTreeMapValues
            | StandardOperation::BTreeMapValuesClone
            | StandardOperation::BTreeMapIntoIter
            | StandardOperation::BTreeMapIterNext
            | StandardOperation::BTreeMapIterNextBack
            | StandardOperation::BTreeMapKeysNext
            | StandardOperation::BTreeMapKeysNextBack
            | StandardOperation::BTreeMapValuesNext
            | StandardOperation::BTreeMapValuesNextBack
            | StandardOperation::BTreeMapIntoIterNext
            | StandardOperation::BTreeMapIntoIterNextBack
    )
}

fn soa_vec_forwards_arg0(action: &mires_jir_ssa::repr::SoaVecAction) -> bool {
    matches!(
        action,
        mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
    ) || action.std_op().is_some_and(std_op_forwards_arg0)
}

/// Returns `true` iff `ty` peels (through references) to a value-carrying `TypeKind::Closure`
/// whose body takes the captured environment as parameter 0 (excluding `FnDef`).
fn is_closure_env_ty(types: &TypeTable, ty: TypeId) -> bool {
    let mut cur = types.peeled(ty);
    for _ in 0..4 {
        let Some(desc) = types.get(cur) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => cur = types.peeled(*pointee),
            TypeKind::Closure { .. } => return true,
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `ty` (after peeling references/raw pointers) directly wraps an `UnsafeCell`
/// (`UnsafeCell`, `Cell`, `Atomic*`), excluding multi-field containers such as `RcInner`/`ArcInner`
/// and `Rc`/`Arc` handles themselves.
fn is_direct_unsafe_cell_wrapper(interns: &Interns, mut ty: TypeId) -> bool {
    let types = &interns.types;
    for _ in 0..4 {
        let Some(desc) = types.get(ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    for _ in 0..4 {
        let Some(desc) = types.get(ty) else {
            return false;
        };
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            return false;
        }
        if is_unsafe_cell_descriptor(desc, interns) {
            return true;
        }
        let next = desc
            .js
            .transparent
            .map(|tf| tf.ty)
            .or_else(|| single_non_zst_field(types, ty).map(|(_, fty)| fty));
        let Some(next) = next else {
            return false;
        };
        if next == ty {
            return false;
        }
        ty = next;
    }
    false
}

fn is_freeze_rc_or_arc_param(interns: &Interns, mut ty: TypeId) -> bool {
    let types = &interns.types;
    for _ in 0..4 {
        let Some(desc) = types.get(ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) && !type_contains_interior_mutability(interns, ty, 16)
}

fn type_may_carry_handle_or_ptr(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if type_may_contain_host_handle(table, ty, depth) {
        return true;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
    )
}

fn slice_arg_reaches_mutable_or_interior_mut(
    interns: &Interns,
    ty: TypeId,
    dedicated_defs: &BTreeSet<DefinitionId>,
) -> bool {
    type_contains_interior_mutability(interns, ty, 16)
        || (!dedicated_defs.is_empty()
            && type_contains_adt_def(&interns.types, ty, dedicated_defs, 16))
}

fn intrinsic_mem_write_src_dst(
    interns: &Interns,
    name: crate::jir::interns::StrId,
    args: &[ValueId],
) -> Option<(ValueId, ValueId)> {
    match interns.str(name)? {
        "write_via_move" if args.len() >= 2 => Some((args[1], args[0])),
        "copy" | "copy_nonoverlapping" if args.len() >= 2 => Some((args[0], args[1])),
        _ => None,
    }
}

fn collect_ptr_to_cell(func: &Func, doms: &Dominators) -> BTreeMap<ValueId, CellId> {
    let mut ptr_to_cell: BTreeMap<ValueId, CellId> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ptr_to_cell.contains_key(&res) {
                    continue;
                }
                let cell = match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => Some(*c),
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => ptr_to_cell.get(s).copied(),
                    _ => None,
                };
                if let Some(c) = cell {
                    ptr_to_cell.insert(res, c);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    ptr_to_cell
}

/// Maps non-cell pointers (e.g. heap allocations from `GlobalAllocator` / `Box::new`) through
/// whole-pointer aliases (`Copy`, `Move`, `Cast`, `Offset`, single-field wrappers, whole
/// `BorrowView`/`RawView`) to their base pointer value so `StoreThrough` and memory-write
/// intrinsics propagate taint and parameter origins to sibling aliases of the same allocation.
fn collect_ptr_to_root(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    ptr_to_cell: &BTreeMap<ValueId, CellId>,
) -> BTreeMap<ValueId, ValueId> {
    let types = &interns.types;
    let mut ptr_to_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ptr_to_cell.contains_key(&res) || ptr_to_root.contains_key(&res) {
                    continue;
                }
                let src = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::SliceView { ptr: s, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    } => Some(*s),
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if first_multi_field_proj(types, func.values[*s].ty, path).is_none() => {
                        Some(*s)
                    }
                    OpKind::Field {
                        base: s,
                        variant: None,
                        field,
                    } if single_non_zst_field(types, func.values[*s].ty).map(|(f, _)| f)
                        == Some(*field) =>
                    {
                        Some(*s)
                    }
                    OpKind::Aggregate { fields, .. } => {
                        single_non_zst_field(types, func.values[res].ty)
                            .and_then(|(fi, _)| fields.get(fi as usize).copied())
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if is_copy_like_rust_intrinsic(interns, *name) =>
                    {
                        args.first().copied()
                    }
                    _ => None,
                };
                if let Some(s) = src {
                    if !ptr_to_cell.contains_key(&s) {
                        let root = ptr_to_root.get(&s).copied().unwrap_or(s);
                        if root != res {
                            ptr_to_root.insert(res, root);
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    ptr_to_root
}

fn collect_reachable_incoming(func: &Func, doms: &Dominators) -> IndexVec<ValueId, Vec<ValueId>> {
    let mut incoming: IndexVec<ValueId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        block.term.for_each_target(|t| {
            let target_params = &func.blocks[t.block].params;
            for (&arg, &param) in t.args.iter().zip(target_params.iter()) {
                incoming[param].push(arg);
            }
        });
    }
    incoming
}

fn first_multi_field_proj(types: &TypeTable, mut cur_ty: TypeId, path: &[Proj]) -> Option<u32> {
    for proj in path {
        match proj {
            Proj::Deref => {
                cur_ty = match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => *pointee,
                    _ => types.pointee(cur_ty)?,
                };
            }
            Proj::Field { field, .. } => {
                if let Some((sf, fty)) = single_non_zst_field(types, cur_ty) {
                    if sf == *field {
                        cur_ty = fty;
                        continue;
                    }
                }
                return Some(*field);
            }
            _ => return None,
        }
    }
    None
}

/// Bottom-up SCC computation of which entry parameters (and product fields) can flow directly to
/// the return value through pure data movement, projections, pointer offsets, `Option::take`/
/// `expect`, or handle clone/conversion wrappers (never across `BoxRef`, `BoxVal`, `BoxNew`,
/// `PropGet`, `SlotGet`, or extern JS calls).
fn compute_forwards_param_to_return(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
) -> BTreeMap<JsName, ParamAccessSummary> {
    let mut eligible: Vec<(&JsName, &Func, &Interns, Vec<&str>)> = Vec::new();
    for scc in &graph.sccs {
        for name in scc {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                continue;
            };
            if !type_may_carry_handle_or_ptr(&interns.types, func.sig.result, 6) {
                continue;
            }
            if !func
                .params()
                .iter()
                .any(|&p| type_may_carry_handle_or_ptr(&interns.types, func.values[p].ty, 6))
            {
                continue;
            }
            let mut direct_callees = Vec::new();
            for blk in &func.blocks {
                for op in blk.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic:
                            CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
                        ..
                    } = &op.kind
                    {
                        if let Some(s) = interns.str(*link_name) {
                            direct_callees.push(s);
                        }
                    }
                }
            }
            eligible.push((name, func.as_func(), interns, direct_callees));
        }
    }

    let mut forwards: BTreeMap<JsName, ParamAccessSummary> = BTreeMap::new();
    let mut changed_names: Option<BTreeSet<JsName>> = None;
    for round in 0..8 {
        if round == 0 && eligible.len() >= 16 && crate::par::num_threads() > 1 {
            let initial = crate::par::map(&eligible, |&(name, func, interns, _)| {
                (name, analyze_fn_param_forwarding(func, interns, &forwards))
            });
            let mut next_changed: BTreeSet<JsName> = BTreeSet::new();
            for (name, next) in initial {
                if !next.is_empty() {
                    forwards.insert(name.clone(), next);
                    next_changed.insert(name.clone());
                }
            }
            if next_changed.is_empty() {
                break;
            }
            changed_names = Some(next_changed);
            continue;
        }
        let mut next_changed: BTreeSet<JsName> = BTreeSet::new();
        for &(name, func, interns, ref direct_callees) in &eligible {
            if let Some(prev_changed) = &changed_names {
                if !direct_callees
                    .iter()
                    .any(|&c| prev_changed.contains(c) || next_changed.contains(c))
                {
                    continue;
                }
            }
            let next = analyze_fn_param_forwarding(func, interns, &forwards);
            if !next.is_empty() && forwards.get(name) != Some(&next) {
                forwards.insert(name.clone(), next);
                next_changed.insert(name.clone());
            }
        }
        if next_changed.is_empty() {
            break;
        }
        changed_names = Some(next_changed);
    }
    forwards
}

struct ParamOriginEvalCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    forwards: &'a BTreeMap<JsName, ParamAccessSummary>,
    allow_prop_slot_get: bool,
}

fn lookup_forwarded_call_origins(
    ctx: &ParamOriginEvalCtx<'_>,
    op: &Op,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    val_origins: &IndexVec<ValueId, ParamOrigins>,
) -> ParamOrigins {
    if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
        if (is_handle_passthrough_intrinsic(intr) && args.len() == 1)
            || (ctx.allow_prop_slot_get
                && matches!(intr, HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                && args.len() == 2)
        {
            return val_origins[args[0]].clone();
        }
        return ParamOrigins::new();
    }
    if matches!(semantic, CallSemantic::RawParts)
        && matches!(callee, RCallee::Runtime { sysroot: true, .. })
    {
        return args
            .first()
            .map(|&a0| val_origins[a0].clone())
            .unwrap_or_default();
    }
    if let (
        CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
        RCallee::Direct { link_name, .. },
    ) = (semantic, callee)
    {
        if let Some(summary) = ctx
            .interns
            .str(*link_name)
            .and_then(|s| ctx.forwards.get(s))
        {
            let mut u = ParamOrigins::new();
            for (&pi, acc) in &summary.params {
                if let Some(&a) = args.get(pi) {
                    if let ParamFieldAccess::Fields(fs) = acc {
                        if let Some(agg_fields) = peel_to_local_aggregate(ctx.func, ctx.du, a) {
                            for &fi in fs {
                                if let Some(&fv) = agg_fields.get(fi as usize) {
                                    merge_param_origins(&mut u, &val_origins[fv]);
                                }
                            }
                            continue;
                        }
                    }
                    merge_param_origins(&mut u, &val_origins[a]);
                }
            }
            return u;
        }
        if let CallSemantic::Standard(std_op) = semantic {
            if std_op_forwards_arg0(*std_op) {
                return args
                    .first()
                    .map(|&a0| val_origins[a0].clone())
                    .unwrap_or_default();
            }
        }
    }
    ParamOrigins::new()
}

fn analyze_fn_param_forwarding(
    func: &Func,
    interns: &Interns,
    known: &BTreeMap<JsName, ParamAccessSummary>,
) -> ParamAccessSummary {
    let types = &interns.types;
    if !func
        .params()
        .iter()
        .any(|&p| type_may_carry_handle_or_ptr(types, func.values[p].ty, 6))
    {
        return ParamAccessSummary::default();
    }
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    let ptr_to_cell = collect_ptr_to_cell(func, &doms);
    let ptr_to_root = collect_ptr_to_root(func, interns, &doms, &ptr_to_cell);
    let incoming = collect_reachable_incoming(func, &doms);

    let mut val_orig: IndexVec<ValueId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.values.len());
    let mut cell_orig: IndexVec<CellId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.cells.len());

    for (pi, &p) in func.params().iter().enumerate() {
        if type_may_carry_handle_or_ptr(types, func.values[p].ty, 6) {
            val_orig[p].insert(pi, ParamFieldAccess::Whole);
        }
    }

    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &incoming[p] {
                        if !val_orig[arg].is_empty() {
                            let src = val_orig[arg].clone();
                            if merge_param_origins(&mut val_orig[p], &src) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if !val_orig[*v].is_empty() {
                            let src = val_orig[*v].clone();
                            if merge_param_origins(&mut cell_orig[*cell], &src) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if !val_orig[*v].is_empty() {
                            let src = val_orig[*v].clone();
                            if let Some(&c) = ptr_to_cell.get(ptr) {
                                if merge_param_origins(&mut cell_orig[c], &src) {
                                    changed = true;
                                }
                            } else {
                                if merge_param_origins(&mut val_orig[*ptr], &src) {
                                    changed = true;
                                }
                                if let Some(&root) = ptr_to_root.get(ptr) {
                                    if merge_param_origins(&mut val_orig[root], &src) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if !val_orig[*v].is_empty() {
                            let src = val_orig[*v].clone();
                            if merge_param_origins(&mut val_orig[*base], &src) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some((src_v, dst_ptr)) =
                            intrinsic_mem_write_src_dst(interns, *name, args)
                        {
                            if !val_orig[src_v].is_empty() {
                                let src = val_orig[src_v].clone();
                                if let Some(&c) = ptr_to_cell.get(&dst_ptr) {
                                    if merge_param_origins(&mut cell_orig[c], &src) {
                                        changed = true;
                                    }
                                } else {
                                    if merge_param_origins(&mut val_orig[dst_ptr], &src) {
                                        changed = true;
                                    }
                                    if let Some(&root) = ptr_to_root.get(&dst_ptr) {
                                        if merge_param_origins(&mut val_orig[root], &src) {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                let eval_ctx = ParamOriginEvalCtx {
                    func,
                    interns,
                    du: &du,
                    forwards: known,
                    allow_prop_slot_get: false,
                };
                let src = eval_op_param_origins(&eval_ctx, op, res, &val_orig, &cell_orig);
                if !src.is_empty() && merge_param_origins(&mut val_orig[res], &src) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = ParamAccessSummary::default();
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        if let RTerm::Return(Some(rv)) = block.term {
            out.record_origins(&val_orig[rv]);
        }
    }
    out
}

type ParamOrigins = BTreeMap<usize, ParamFieldAccess>;

fn merge_param_origins(dst: &mut ParamOrigins, src: &ParamOrigins) -> bool {
    let mut changed = false;
    for (&pi, acc) in src {
        match dst.get_mut(&pi) {
            Some(existing) => {
                if existing.merge(acc) {
                    changed = true;
                }
            }
            None => {
                dst.insert(pi, acc.clone());
                changed = true;
            }
        }
    }
    changed
}

fn refine_origins_field(src: &ParamOrigins, field: u32) -> ParamOrigins {
    let mut out = ParamOrigins::new();
    for (&pi, acc) in src {
        let next = match acc {
            ParamFieldAccess::Whole => ParamFieldAccess::Fields(BTreeSet::from([field])),
            ParamFieldAccess::Fields(fs) => ParamFieldAccess::Fields(fs.clone()),
        };
        out.insert(pi, next);
    }
    out
}

struct FnParamOriginTable {
    doms: Dominators,
    du: DefsAndUses,
    val_origins: IndexVec<ValueId, ParamOrigins>,
}

fn compute_fn_param_origins(
    func: &Func,
    interns: &Interns,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
) -> FnParamOriginTable {
    let doms = Dominators::of(func);
    let du = build_defs_and_uses(func);
    let mut val_origins: IndexVec<ValueId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.values.len());
    if func.params().is_empty() {
        return FnParamOriginTable {
            doms,
            du,
            val_origins,
        };
    }
    let ptr_to_cell = collect_ptr_to_cell(func, &doms);
    let ptr_to_root = collect_ptr_to_root(func, interns, &doms, &ptr_to_cell);
    let incoming = collect_reachable_incoming(func, &doms);
    let mut cell_origins: IndexVec<CellId, ParamOrigins> =
        IndexVec::from_elem(ParamOrigins::new(), func.cells.len());

    for (pi, &p) in func.params().iter().enumerate() {
        val_origins[p].insert(pi, ParamFieldAccess::Whole);
    }

    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &incoming[p] {
                        if !val_origins[arg].is_empty() {
                            let src = val_origins[arg].clone();
                            if merge_param_origins(&mut val_origins[p], &src) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if !val_origins[*v].is_empty() {
                            let src = val_origins[*v].clone();
                            if merge_param_origins(&mut cell_origins[*cell], &src) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if !val_origins[*v].is_empty() {
                            let src = val_origins[*v].clone();
                            if let Some(&c) = ptr_to_cell.get(ptr) {
                                if merge_param_origins(&mut cell_origins[c], &src) {
                                    changed = true;
                                }
                            } else {
                                if merge_param_origins(&mut val_origins[*ptr], &src) {
                                    changed = true;
                                }
                                if let Some(&root) = ptr_to_root.get(ptr) {
                                    if merge_param_origins(&mut val_origins[root], &src) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if !val_origins[*v].is_empty() {
                            let src = val_origins[*v].clone();
                            if merge_param_origins(&mut val_origins[*base], &src) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if let Some((src_v, dst_ptr)) =
                            intrinsic_mem_write_src_dst(interns, *name, args)
                        {
                            if !val_origins[src_v].is_empty() {
                                let src = val_origins[src_v].clone();
                                if let Some(&c) = ptr_to_cell.get(&dst_ptr) {
                                    if merge_param_origins(&mut cell_origins[c], &src) {
                                        changed = true;
                                    }
                                } else {
                                    if merge_param_origins(&mut val_origins[dst_ptr], &src) {
                                        changed = true;
                                    }
                                    if let Some(&root) = ptr_to_root.get(&dst_ptr) {
                                        if merge_param_origins(&mut val_origins[root], &src) {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                let eval_ctx = ParamOriginEvalCtx {
                    func,
                    interns,
                    du: &du,
                    forwards,
                    allow_prop_slot_get: true,
                };
                let src = eval_op_param_origins(&eval_ctx, op, res, &val_origins, &cell_origins);
                if !src.is_empty() && merge_param_origins(&mut val_origins[res], &src) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    FnParamOriginTable {
        doms,
        du,
        val_origins,
    }
}

fn eval_op_param_origins(
    ctx: &ParamOriginEvalCtx<'_>,
    op: &Op,
    res: ValueId,
    val_origins: &IndexVec<ValueId, ParamOrigins>,
    cell_origins: &IndexVec<CellId, ParamOrigins>,
) -> ParamOrigins {
    let func = ctx.func;
    let interns = ctx.interns;
    let types = &interns.types;
    match &op.kind {
        OpKind::Copy(s)
        | OpKind::Move(s)
        | OpKind::Cast { v: s, .. }
        | OpKind::Deref(s)
        | OpKind::Repeat { v: s, .. }
        | OpKind::SliceView { ptr: s, .. }
        | OpKind::Binary {
            op: BinaryOp::Offset,
            l: s,
            ..
        } => val_origins[*s].clone(),
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => match first_multi_field_proj(types, func.values[*s].ty, path) {
            Some(fi) => refine_origins_field(&val_origins[*s], fi),
            None => val_origins[*s].clone(),
        },
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => match first_multi_field_proj(types, func.cells[*c].ty, path) {
            Some(fi) => refine_origins_field(&cell_origins[*c], fi),
            None => cell_origins[*c].clone(),
        },
        OpKind::CellLoad(c) => cell_origins[*c].clone(),
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if variant.is_none()
                && single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    != Some(*field)
            {
                refine_origins_field(&val_origins[*base], *field)
            } else {
                val_origins[*base].clone()
            }
        }
        OpKind::Aggregate { fields, .. } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                fields
                    .get(fi as usize)
                    .map(|&fv| val_origins[fv].clone())
                    .unwrap_or_default()
            } else {
                let mut u = ParamOrigins::new();
                for &fv in fields {
                    if !types.is_zst(func.values[fv].ty) {
                        merge_param_origins(&mut u, &val_origins[fv]);
                    }
                }
                u
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(interns, *name) => args
            .first()
            .map(|&a| val_origins[a].clone())
            .unwrap_or_default(),
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => lookup_forwarded_call_origins(ctx, op, callee, args, semantic, val_origins),
        OpKind::NativeVec(nv) if std_op_forwards_arg0(nv.action.std_op()) => {
            let mut buf = [ValueId(0); 3];
            nv.action
                .args_buf(&mut buf)
                .first()
                .map(|&a0| val_origins[a0].clone())
                .unwrap_or_default()
        }
        OpKind::SoaVec(soa) if soa_vec_forwards_arg0(&soa.action) => {
            let mut buf = [ValueId(0); 3];
            soa.action
                .args_buf(&mut buf)
                .first()
                .map(|&a0| val_origins[a0].clone())
                .unwrap_or_default()
        }
        _ => ParamOrigins::new(),
    }
}

fn peel_to_local_aggregate<'a>(
    func: &'a Func,
    du: &DefsAndUses,
    mut v: ValueId,
) -> Option<&'a [ValueId]> {
    for _ in 0..4 {
        let (bi, oi) = du.defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if path.is_empty() => v = *s,
            OpKind::Aggregate { fields, .. } => return Some(fields.as_slice()),
            _ => return None,
        }
    }
    None
}

fn record_arg_param_access(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    origins: &FnParamOriginTable,
    out: &mut ParamAccessSummary,
) {
    if let ParamFieldAccess::Fields(fs) = acc {
        if let Some(agg_fields) = peel_to_local_aggregate(func, &origins.du, arg) {
            for &fi in fs {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    out.record_origins(&origins.val_origins[fv]);
                }
            }
            return;
        }
    }
    out.record_origins(&origins.val_origins[arg]);
}

fn compute_param_box_accesses(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
) -> (
    BTreeMap<JsName, ParamAccessSummary>,
    BTreeMap<JsName, HostReadParamSummary>,
    BTreeMap<JsName, FnParamOriginTable>,
) {
    let scc_fns: Vec<(&JsName, &Func, &Interns)> = graph
        .sccs
        .iter()
        .flat_map(|scc| scc.iter())
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                return None;
            };
            Some((name, func.as_func(), interns))
        })
        .collect();
    let origin_entries = crate::par::map(&scc_fns, |&(name, func, interns)| {
        (name, compute_fn_param_origins(func, interns, forwards))
    });
    let mut origin_tables: BTreeMap<JsName, FnParamOriginTable> = BTreeMap::new();
    for (name, table) in origin_entries {
        origin_tables.insert(name.clone(), table);
    }

    let mut mutates: BTreeMap<JsName, ParamAccessSummary> = BTreeMap::new();
    let mut reads: BTreeMap<JsName, HostReadParamSummary> = BTreeMap::new();

    let mut reverse_callers: BTreeMap<&JsName, Vec<&JsName>> = BTreeMap::new();
    for (caller, callees) in &graph.callees {
        for callee in callees {
            reverse_callers.entry(callee).or_default().push(caller);
        }
    }
    let mut dirty: Option<BTreeSet<&JsName>> = None;

    for round in 0..8 {
        let mut next_changed: Vec<&JsName> = Vec::new();
        if round == 0 && scc_fns.len() >= 16 && crate::par::num_threads() > 1 {
            let round0 = crate::par::map(&scc_fns, |&(name, func, interns)| {
                let orig = origin_tables.get(name)?;
                Some((
                    name,
                    scan_fn_box_accesses(func, interns, items, orig, &mutates, &reads),
                ))
            });
            for (name, (fn_mut, fn_read)) in round0.into_iter().flatten() {
                let mut changed_here = false;
                if !fn_mut.is_empty() && mutates.get(name) != Some(&fn_mut) {
                    mutates.insert(name.clone(), fn_mut);
                    changed_here = true;
                }
                if !fn_read.is_empty() && reads.get(name) != Some(&fn_read) {
                    reads.insert(name.clone(), fn_read);
                    changed_here = true;
                }
                if changed_here {
                    next_changed.push(name);
                }
            }
        } else {
            let round_work: Vec<(&JsName, &Func, &Interns)> = match &dirty {
                Some(dirty_set) => scc_fns
                    .iter()
                    .copied()
                    .filter(|(name, _, _)| dirty_set.contains(name))
                    .collect(),
                None => scc_fns.clone(),
            };
            if round_work.len() >= 16 && crate::par::num_threads() > 1 {
                let scanned = crate::par::map(&round_work, |&(name, func, interns)| {
                    let orig = origin_tables.get(name)?;
                    Some((
                        name,
                        scan_fn_box_accesses(func, interns, items, orig, &mutates, &reads),
                    ))
                });
                for (name, (fn_mut, fn_read)) in scanned.into_iter().flatten() {
                    let mut changed_here = false;
                    if !fn_mut.is_empty() && mutates.get(name) != Some(&fn_mut) {
                        mutates.insert(name.clone(), fn_mut);
                        changed_here = true;
                    }
                    if !fn_read.is_empty() && reads.get(name) != Some(&fn_read) {
                        reads.insert(name.clone(), fn_read);
                        changed_here = true;
                    }
                    if changed_here {
                        next_changed.push(name);
                    }
                }
            } else {
                for &(name, func, interns) in &round_work {
                    let Some(orig) = origin_tables.get(name) else {
                        continue;
                    };
                    let (fn_mut, fn_read) =
                        scan_fn_box_accesses(func, interns, items, orig, &mutates, &reads);
                    let mut changed_here = false;
                    if !fn_mut.is_empty() && mutates.get(name) != Some(&fn_mut) {
                        mutates.insert(name.clone(), fn_mut);
                        changed_here = true;
                    }
                    if !fn_read.is_empty() && reads.get(name) != Some(&fn_read) {
                        reads.insert(name.clone(), fn_read);
                        changed_here = true;
                    }
                    if changed_here {
                        next_changed.push(name);
                    }
                }
            }
        }
        if next_changed.is_empty() {
            break;
        }
        let mut next_dirty: BTreeSet<&JsName> = BTreeSet::new();
        for changed_fn in next_changed {
            if let Some(callers) = reverse_callers.get(changed_fn) {
                next_dirty.extend(callers.iter().copied());
            }
        }
        dirty = Some(next_dirty);
    }

    (mutates, reads, origin_tables)
}

fn scan_fn_box_accesses(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    orig: &FnParamOriginTable,
    mutates: &BTreeMap<JsName, ParamAccessSummary>,
    reads: &BTreeMap<JsName, HostReadParamSummary>,
) -> (ParamAccessSummary, HostReadParamSummary) {
    let types = &interns.types;
    let mut fn_mut = ParamAccessSummary::default();
    let mut fn_read = HostReadParamSummary::default();

    for (bi, block) in func.blocks.iter_enumerated() {
        if !orig.doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { fields, .. } => {
                    if let Some(res) = op.result {
                        if let Some(cfn) =
                            resolve_env_closure_fn_name(func.values[res].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                match acc {
                                    ParamFieldAccess::Whole => {
                                        for &fv in fields {
                                            if type_may_contain_host_handle(
                                                types,
                                                func.values[fv].ty,
                                                6,
                                            ) {
                                                fn_mut.record_origins(&orig.val_origins[fv]);
                                            }
                                        }
                                    }
                                    ParamFieldAccess::Fields(fs) => {
                                        for &fi in fs {
                                            if let Some(&fv) = fields.get(fi as usize) {
                                                fn_mut.record_origins(&orig.val_origins[fv]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    scan_call_box_accesses(
                        op,
                        callee,
                        args,
                        semantic,
                        func,
                        interns,
                        items,
                        orig,
                        mutates,
                        reads,
                        &mut fn_mut,
                        &mut fn_read,
                    );
                }
                _ => {}
            }
        }
    }

    (fn_mut, fn_read)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper recording call-site param box mutation and read summaries"
)]
fn scan_call_box_accesses(
    op: &Op,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    orig: &FnParamOriginTable,
    mutates: &BTreeMap<JsName, ParamAccessSummary>,
    reads: &BTreeMap<JsName, HostReadParamSummary>,
    fn_mut: &mut ParamAccessSummary,
    fn_read: &mut HostReadParamSummary,
) {
    if is_inlined_box_mut_err_call(callee, interns) {
        if let Some(&a0) = args.first() {
            fn_mut.record_origins(&orig.val_origins[a0]);
        }
        return;
    }

    if let Some(intr) = call_host_intrinsic(op, interns) {
        match intr {
            HostIntrinsic::BoxMut | HostIntrinsic::BoxTake | HostIntrinsic::BoxDrop => {
                if let Some(&a0) = args.first() {
                    fn_mut.record_origins(&orig.val_origins[a0]);
                }
                if intr == HostIntrinsic::BoxMut {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                record_arg_param_access(clos, acc, func, orig, fn_mut);
                            }
                        }
                    }
                }
            }
            HostIntrinsic::BoxNew if args.len() >= 2 => {
                fn_mut.record_origins(&orig.val_origins[args[1]]);
            }
            HostIntrinsic::BoxRef if args.len() >= 2 => {
                fn_read.box_reads.record_origins(&orig.val_origins[args[0]]);
                let clos = args[1];
                if let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items) {
                    if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                        record_arg_param_access(clos, acc, func, orig, fn_mut);
                    }
                    if let Some(rs) = reads.get(&cfn) {
                        if let Some(acc) = rs.box_reads.params.get(&0) {
                            record_arg_param_access(clos, acc, func, orig, &mut fn_read.box_reads);
                        }
                        if let Some(acc) = rs.prop_reads.params.get(&0) {
                            record_arg_param_access(clos, acc, func, orig, &mut fn_read.prop_reads);
                        }
                    }
                }
            }
            HostIntrinsic::BoxVal | HostIntrinsic::BoxAlive => {
                if let Some(&a0) = args.first() {
                    fn_read.box_reads.record_origins(&orig.val_origins[a0]);
                }
            }
            HostIntrinsic::PropGet | HostIntrinsic::SlotGet => {
                if let Some(&a0) = args.first() {
                    fn_read.prop_reads.record_origins(&orig.val_origins[a0]);
                }
            }
            HostIntrinsic::Try => {
                if let Some(&clos) = args.first() {
                    if let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items)
                    {
                        if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                            record_arg_param_access(clos, acc, func, orig, fn_mut);
                        }
                        if let Some(rs) = reads.get(&cfn) {
                            if let Some(acc) = rs.box_reads.params.get(&0) {
                                record_arg_param_access(
                                    clos,
                                    acc,
                                    func,
                                    orig,
                                    &mut fn_read.box_reads,
                                );
                            }
                            if let Some(acc) = rs.prop_reads.params.get(&0) {
                                record_arg_param_access(
                                    clos,
                                    acc,
                                    func,
                                    orig,
                                    &mut fn_read.prop_reads,
                                );
                            }
                        }
                    }
                }
            }
            _ => {
                for spec in host_closure_arg_specs(intr, args.len()) {
                    if let Some(&clos) = args.get(spec.arg_idx) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                                record_arg_param_access(clos, acc, func, orig, fn_mut);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if is_direct_rust_call_semantic(semantic) {
        if let RCallee::Direct { link_name, .. } = callee {
            if let Some(cname) = interns.str(*link_name) {
                if let Some(ms) = mutates.get(cname) {
                    for (&pi, acc) in &ms.params {
                        if let Some(&a) = args.get(pi) {
                            record_arg_param_access(a, acc, func, orig, fn_mut);
                        }
                    }
                }
                if let Some(rs) = reads.get(cname) {
                    for (&pi, acc) in &rs.box_reads.params {
                        if let Some(&a) = args.get(pi) {
                            record_arg_param_access(a, acc, func, orig, &mut fn_read.box_reads);
                        }
                    }
                    for (&pi, acc) in &rs.prop_reads.params {
                        if let Some(&a) = args.get(pi) {
                            record_arg_param_access(a, acc, func, orig, &mut fn_read.prop_reads);
                        }
                    }
                }
            }
        }
    }

    if matches!(semantic, CallSemantic::Standard(_)) {
        for &arg in args {
            if !is_closure_env_ty(&interns.types, func.values[arg].ty) {
                continue;
            }
            let Some(cfn) = resolve_closure_fn_name(func.values[arg].ty, interns, items) else {
                continue;
            };
            if let Some(acc) = mutates.get(&cfn).and_then(|ms| ms.params.get(&0)) {
                record_arg_param_access(arg, acc, func, orig, fn_mut);
            }
            if let Some(rs) = reads.get(&cfn) {
                if let Some(acc) = rs.box_reads.params.get(&0) {
                    record_arg_param_access(arg, acc, func, orig, &mut fn_read.box_reads);
                }
                if let Some(acc) = rs.prop_reads.params.get(&0) {
                    record_arg_param_access(arg, acc, func, orig, &mut fn_read.prop_reads);
                }
            }
        }
    }
}

fn compute_returns_mutable_host_box(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    origin_tables: &BTreeMap<JsName, FnParamOriginTable>,
    forwards_param_to_return: &BTreeMap<JsName, ParamAccessSummary>,
    mutates_host_box_params: &BTreeMap<JsName, ParamAccessSummary>,
) -> BTreeMap<JsName, MutableBoxReturnSummary> {
    let eligible: Vec<(&JsName, &Func, &Interns, &FnParamOriginTable)> = graph
        .sccs
        .iter()
        .flat_map(|scc| scc.iter())
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                funcs.get(name),
                interns_map.get(name),
                origin_tables.get(name),
            ) else {
                return None;
            };
            type_may_contain_host_handle(&interns.types, func.sig.result, 6).then_some((
                name,
                func.as_func(),
                interns,
                orig,
            ))
        })
        .collect();
    if eligible.is_empty() {
        return BTreeMap::new();
    }

    let mut reverse_callers: BTreeMap<&JsName, Vec<&JsName>> = BTreeMap::new();
    for (caller, callees) in &graph.callees {
        for callee in callees {
            reverse_callers.entry(callee).or_default().push(caller);
        }
    }

    let mut returns_mutable: BTreeMap<JsName, MutableBoxReturnSummary> = BTreeMap::new();
    let mut dirty: Option<BTreeSet<&JsName>> = None;
    for _ in 0..8 {
        let tmp_facts = MutableBoxProgramFacts {
            forwards_param_to_return: forwards_param_to_return.clone(),
            mutates_host_box_params: mutates_host_box_params.clone(),
            returns_mutable_host_box: returns_mutable.clone(),
            ..MutableBoxProgramFacts::default()
        };
        let work: Vec<&(&JsName, &Func, &Interns, &FnParamOriginTable)> = match &dirty {
            None => eligible.iter().collect(),
            Some(dirty_set) => eligible
                .iter()
                .filter(|(name, _, _, _)| dirty_set.contains(name))
                .collect(),
        };
        if work.is_empty() {
            break;
        }
        let compute_one = |&&(_name, func, interns, orig): &&(
            &JsName,
            &Func,
            &Interns,
            &FnParamOriginTable,
        )|
         -> Option<MutableBoxReturnSummary> {
            let mb = MutableBoxAnalysis::compute(func, interns, items, &tmp_facts, false);
            if !mb.vals.iter().any(|&v| v) && mb.fields.is_empty() {
                return None;
            }
            let mut summary: Option<MutableBoxReturnSummary> = None;
            for (bi, block) in func.blocks.iter_enumerated() {
                if !orig.doms.is_reachable(bi) {
                    continue;
                }
                if let RTerm::Return(Some(rv)) = block.term {
                    let next = if mb.vals[rv] {
                        Some(MutableBoxReturnSummary::Whole)
                    } else {
                        mb.fields
                            .get(&rv)
                            .filter(|fs| !fs.is_empty())
                            .map(|fs| MutableBoxReturnSummary::Fields(fs.clone()))
                    };
                    if let Some(n) = next {
                        match &mut summary {
                            Some(prev) => prev.merge(&n),
                            None => summary = Some(n),
                        }
                    }
                }
            }
            summary
        };
        let results: Vec<Option<MutableBoxReturnSummary>> =
            if work.len() >= 16 && crate::par::num_threads() > 1 {
                crate::par::map(&work, compute_one)
            } else {
                work.iter().map(compute_one).collect()
            };
        let mut next_dirty: BTreeSet<&JsName> = BTreeSet::new();
        let mut progress = false;
        for (&&(name, _, _, _), summary_opt) in work.iter().zip(results) {
            let Some(s) = summary_opt else {
                continue;
            };
            if returns_mutable.get(name) != Some(&s) {
                returns_mutable.insert(name.clone(), s);
                progress = true;
                if let Some(callers) = reverse_callers.get(name) {
                    next_dirty.extend(callers.iter().copied());
                }
            }
        }
        if !progress {
            break;
        }
        dirty = Some(next_dirty);
    }
    returns_mutable
}

/// Whether `ty` is a JS host handle directly (`is_host_handle_like`) OR a single-non-ZST-field
/// wrapper struct around one (even when `enum_repr` kept the outer struct indirect, e.g. because
/// `Ref<T>` is a vtable concrete type for `Box<dyn Trait>` / `Rc<dyn Trait>`).
fn is_host_handle_or_wrapper(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..8 {
        if is_host_handle_like(types, ty) {
            return true;
        }
        let Some(desc) = types.get(ty) else {
            return false;
        };
        if !desc.layout.is_sized() || desc.layout.is_zst() || desc.js.pointer_form().is_some() {
            return false;
        }
        let Some((_, inner)) = single_non_zst_field(types, ty) else {
            return false;
        };
        if inner == ty {
            return false;
        }
        ty = inner;
    }
    false
}

fn peel_ref_boundary_kind(types: &TypeTable, mut ty: TypeId) -> Option<BoundaryKind> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => return Some(desc.boundary_kind()),
        }
    }
    types
        .get(ty)
        .map(crate::jir::types::TypeDescriptor::boundary_kind)
}

fn peel_ref_adt_def(types: &TypeTable, mut ty: TypeId) -> Option<DefinitionId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    if !is_host_handle_or_wrapper(types, ty) {
        return None;
    }
    let TypeKind::Adt { def, .. } = &types.get(ty)?.kind else {
        return None;
    };
    Some(*def)
}

/// Returns the nominal `DefinitionId` of a typed host-handle wrapper ADT (`Ref<T>`, `NodeRef<T>`,
/// `HostBox<T>`, etc.), excluding bare `HostHandle(u32)` and untyped `JsValue`.
fn typed_host_handle_adt_def(
    types: &TypeTable,
    mut ty: TypeId,
    untyped_js_defs: &BTreeSet<DefinitionId>,
) -> Option<DefinitionId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    if !is_host_handle_or_wrapper(types, ty) {
        return None;
    }
    let TypeKind::Adt { def, .. } = &types.get(ty)?.kind else {
        return None;
    };
    if untyped_js_defs.contains(def) {
        return None;
    }
    let (_, inner_ty) = single_non_zst_field(types, ty)?;
    if !is_host_handle_or_wrapper(types, inner_ty) {
        return None;
    }
    Some(*def)
}

fn product_field_ty(types: &TypeTable, mut ty: TypeId, field_idx: u32) -> Option<TypeId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    let peeled = types.peeled(ty);
    match &types.get(peeled)?.kind {
        TypeKind::Tuple(elems) => elems.get(field_idx as usize).copied(),
        TypeKind::Closure { upvars, .. } => upvars.get(field_idx as usize).copied(),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .get(crate::jir::types::FieldIdx(field_idx))
            .map(|f| f.ty),
        _ => None,
    }
}

fn collect_mutable_box_adt_defs(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
    returns_mutable: &BTreeMap<JsName, MutableBoxReturnSummary>,
    mutates_params: &BTreeMap<JsName, ParamAccessSummary>,
) -> (
    BTreeSet<DefinitionId>,
    BTreeSet<DefinitionId>,
    MutatedHostBoxPayloads,
) {
    let live_fns: Vec<(&Func, &Interns)> = live
        .iter()
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
                return None;
            };
            Some((func.as_func(), interns))
        })
        .collect();

    // 1. Identify untyped JS carrier ADTs (`JsValue`) produced directly by untyped host ops.
    let scan_untyped = |&(func, interns): &(&Func, &Interns)| -> Vec<DefinitionId> {
        let mut local = Vec::new();
        let types = &interns.types;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let is_untyped_js = match call_host_intrinsic(op, interns) {
                    // `unbox_scalar` rewrites `HostBox::new` on scalarized `String`/`Rc` payloads
                    // into `RawToJs`/`OpaqueToJs` tagged with `UnboxBoxMarker` and result type
                    // `HostBox<U>`. Never treat that as an untyped `JsValue` carrier, or generic
                    // `DefinitionId(HostBox)` would poison `mutated_host_box_defs` crate-wide.
                    Some(HostIntrinsic::RawToJs | HostIntrinsic::OpaqueToJs)
                        if crate::lower::js::host_box::UnboxBoxMarker::from_op(op).is_some() =>
                    {
                        false
                    }
                    Some(
                        HostIntrinsic::Undefined
                        | HostIntrinsic::Null
                        | HostIntrinsic::Erase
                        | HostIntrinsic::ObjLit
                        | HostIntrinsic::ArrLit
                        | HostIntrinsic::PropGet
                        | HostIntrinsic::SlotGet
                        | HostIntrinsic::RawToJs
                        | HostIntrinsic::OpaqueToJs,
                    ) => true,
                    None => {
                        is_memo_cache_alloc(op, interns).is_some()
                            || is_direct_react_hook_call(op, interns)
                    }
                    _ => false,
                };
                if is_untyped_js
                    && peel_ref_boundary_kind(types, func.values[res].ty)
                        != Some(BoundaryKind::HostBox)
                {
                    if let Some(def) = peel_ref_adt_def(types, func.values[res].ty) {
                        local.push(def);
                    }
                }
            }
        }
        local
    };
    let untyped_js_defs: BTreeSet<DefinitionId> =
        if live_fns.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&live_fns, scan_untyped)
                .into_iter()
                .flatten()
                .collect()
        } else {
            live_fns.iter().flat_map(scan_untyped).collect()
        };

    let mut mutable_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut host_box_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut mutated_payloads = MutatedHostBoxPayloads::default();

    // 2. Nominal ADT wrappers returned by `returns_mutable_host_box` (e.g. `Ref<T>`, `NodeRef<T>`).
    for (name, summary) in returns_mutable {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        match summary {
            MutableBoxReturnSummary::Whole => {
                if let Some(def) =
                    typed_host_handle_adt_def(types, func.sig.result, &untyped_js_defs)
                {
                    mutable_defs.insert(def);
                    mutated_payloads.record(types, def, func.sig.result);
                }
            }
            MutableBoxReturnSummary::Fields(fs) => {
                for &fi in fs {
                    if let Some(fty) = product_field_ty(types, func.sig.result, fi) {
                        if let Some(def) = typed_host_handle_adt_def(types, fty, &untyped_js_defs) {
                            mutable_defs.insert(def);
                            mutated_payloads.record(types, def, fty);
                        }
                    }
                }
            }
        }
    }

    // 2b. Inlined `react::useRef` wrapper construction (e.g. `#[inline(always)] use_typed_dom_ref`
    //     wrapping `react::useRef(null)` directly into `NodeRef<T>` without an uninlined function
    //     entry in `returns_mutable`).
    collect_inlined_use_ref_adt_defs(
        funcs,
        interns_map,
        live,
        forwards,
        &untyped_js_defs,
        &mut mutable_defs,
        &mut mutated_payloads,
    );

    // 3. Nominal ADT wrappers used directly with `Box*` intrinsics (`HostBox<T>`) and those
    //    mutated via `BoxMut` / `BoxTake` / `BoxDrop` / 2-arg `BoxNew` or `mutates_host_box_params`.
    let scan_box_adts = |&(func, interns): &(&Func, &Interns)| -> (
        Vec<DefinitionId>,
        Vec<DefinitionId>,
        MutatedHostBoxPayloads,
    ) {
        let mut local_mut = Vec::new();
        let mut local_box = Vec::new();
        let mut local_payloads = MutatedHostBoxPayloads::default();
        let types = &interns.types;
        for block in &func.blocks {
            for op in block.all_ops() {
                let OpKind::Call { callee, args, .. } = &op.kind else {
                    continue;
                };
                if is_inlined_box_mut_err_call(callee, interns) {
                    if let Some(&v) = args.first() {
                        let vty = func.values[v].ty;
                        if let Some(def) = typed_host_handle_adt_def(types, vty, &untyped_js_defs) {
                            local_mut.push(def);
                            local_box.push(def);
                            local_payloads.record(types, def, vty);
                        }
                    }
                    continue;
                }
                let Some(intr) = call_host_intrinsic(op, interns) else {
                    continue;
                };
                let box_carrier_val = match intr {
                    HostIntrinsic::BoxRef
                    | HostIntrinsic::BoxVal
                    | HostIntrinsic::BoxAlive
                    | HostIntrinsic::BoxMut
                    | HostIntrinsic::BoxTake
                    | HostIntrinsic::BoxDrop => args.first().copied(),
                    HostIntrinsic::BoxNew => op.result.or_else(|| args.get(1).copied()),
                    _ => None,
                };
                if let Some(v) = box_carrier_val {
                    if let Some(def) =
                        typed_host_handle_adt_def(types, func.values[v].ty, &untyped_js_defs)
                    {
                        local_box.push(def);
                    }
                }
                let target_arg = match intr {
                    HostIntrinsic::BoxMut | HostIntrinsic::BoxTake | HostIntrinsic::BoxDrop => {
                        args.first().copied()
                    }
                    HostIntrinsic::BoxNew if args.len() >= 2 => Some(args[1]),
                    _ => None,
                };
                if let Some(v) = target_arg {
                    let vty = func.values[v].ty;
                    if let Some(def) = typed_host_handle_adt_def(types, vty, &untyped_js_defs) {
                        local_mut.push(def);
                        local_box.push(def);
                        local_payloads.record(types, def, vty);
                    }
                }
            }
        }
        (local_mut, local_box, local_payloads)
    };
    let box_adt_rows: Vec<(Vec<DefinitionId>, Vec<DefinitionId>, MutatedHostBoxPayloads)> =
        if live_fns.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(&live_fns, scan_box_adts)
        } else {
            live_fns.iter().map(scan_box_adts).collect()
        };
    for (lm, lb, lp) in box_adt_rows {
        mutable_defs.extend(lm);
        host_box_defs.extend(lb);
        mutated_payloads.merge(lp);
    }

    for (name, summary) in mutates_params {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let types = &interns.types;
        for (&pi, acc) in &summary.params {
            let Some(&p) = func.params().get(pi) else {
                continue;
            };
            match acc {
                ParamFieldAccess::Whole => {
                    let pty = func.values[p].ty;
                    if let Some(def) = typed_host_handle_adt_def(types, pty, &untyped_js_defs) {
                        mutable_defs.insert(def);
                        mutated_payloads.record(types, def, pty);
                    }
                }
                ParamFieldAccess::Fields(fs) => {
                    for &fi in fs {
                        if let Some(fty) = product_field_ty(types, func.values[p].ty, fi) {
                            if let Some(def) =
                                typed_host_handle_adt_def(types, fty, &untyped_js_defs)
                            {
                                mutable_defs.insert(def);
                                mutated_payloads.record(types, def, fty);
                            }
                        }
                    }
                }
            }
        }
    }

    (mutable_defs, host_box_defs, mutated_payloads)
}

fn step_handle_root_op(
    func: &Func,
    interns: &Interns,
    op: &Op,
    res: ValueId,
    val_root: &IndexVec<ValueId, Option<ValueId>>,
    cell_root: &IndexVec<CellId, Option<ValueId>>,
) -> Option<ValueId> {
    if val_root[res].is_some() {
        return None;
    }
    let types = &interns.types;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            val_root[*s]
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } if first_multi_field_proj(types, func.values[*s].ty, path).is_none() => val_root[*s],
        OpKind::CellLoad(c) => cell_root[*c],
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } if first_multi_field_proj(types, func.cells[*c].ty, path).is_none() => cell_root[*c],
        OpKind::Aggregate { fields, .. } => single_non_zst_field(types, func.values[res].ty)
            .and_then(|(fi, _)| fields.get(fi as usize))
            .and_then(|&fv| val_root[fv]),
        OpKind::Field {
            base,
            variant: None,
            field,
        } if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f) == Some(*field) => {
            val_root[*base]
        }
        OpKind::Call { args, .. }
            if args.len() == 1
                && call_host_intrinsic(op, interns)
                    .is_some_and(is_handle_passthrough_intrinsic) =>
        {
            val_root[args[0]]
        }
        _ => None,
    }
}

struct InlinedUseRefOpCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    forwards: &'a BTreeMap<JsName, ParamAccessSummary>,
    is_ref: &'a IndexVec<ValueId, bool>,
    cell_ref: &'a IndexVec<CellId, bool>,
    ref_root: &'a IndexVec<ValueId, Option<ValueId>>,
    box_use_ref_roots: &'a BTreeSet<ValueId>,
}

fn eval_inlined_use_ref_op(ctx: &InlinedUseRefOpCtx<'_>, op: &Op, res: ValueId) -> bool {
    let types = &ctx.interns.types;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            ctx.is_ref[*s]
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => {
            first_multi_field_proj(types, ctx.func.values[*s].ty, path).is_none() && ctx.is_ref[*s]
        }
        OpKind::CellLoad(c) => ctx.cell_ref[*c],
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => {
            first_multi_field_proj(types, ctx.func.cells[*c].ty, path).is_none() && ctx.cell_ref[*c]
        }
        OpKind::Aggregate { fields, .. } => single_non_zst_field(types, ctx.func.values[res].ty)
            .and_then(|(fi, _)| fields.get(fi as usize))
            .is_some_and(|&fv| ctx.is_ref[fv]),
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            single_non_zst_field(types, ctx.func.values[*base].ty).map(|(f, _)| f) == Some(*field)
                && ctx.is_ref[*base]
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(ctx.interns, *name) => {
            args.first().is_some_and(|&a0| ctx.is_ref[a0])
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
                (args.len() == 1 && is_handle_passthrough_intrinsic(intr) && ctx.is_ref[args[0]])
                    || (matches!(intr, HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                        && args.len() == 2
                        && ctx.ref_root[args[0]]
                            .is_some_and(|rr| ctx.box_use_ref_roots.contains(&rr)))
            } else if is_direct_rust_call_semantic(semantic) {
                if let RCallee::Direct { link_name, .. } = callee {
                    is_host_handle_or_wrapper(types, ctx.func.values[res].ty)
                        && ctx
                            .interns
                            .str(*link_name)
                            .and_then(|s| ctx.forwards.get(s))
                            .is_some_and(|summary| {
                                summary.params.iter().any(|(&pi, acc)| {
                                    *acc == ParamFieldAccess::Whole
                                        && args.get(pi).is_some_and(|&a| ctx.is_ref[a])
                                })
                            })
                } else {
                    false
                }
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Scans every live function for direct `react::useRef` results and propagates them through
/// direct single-handle wrapper construction (and through `PropGet`/`SlotGet` ONLY for `useRef`
/// objects proven to store a 1-arg `HostIntrinsic::BoxNew` value, so inlined `use_ref` -> `Ref<T>`
/// is caught while non-`BoxNew` values like `JsFn` stored by `use_stable_js_fn` are never tainted).
fn collect_inlined_use_ref_adt_defs(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
    untyped_js_defs: &BTreeSet<DefinitionId>,
    mutable_defs: &mut BTreeSet<DefinitionId>,
    mutated_payloads: &mut MutatedHostBoxPayloads,
) {
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let has_use_ref = func.blocks.iter().any(|blk| {
            blk.all_ops()
                .any(|op| op.result.is_some() && is_direct_use_ref_call(op, interns))
        });
        if !has_use_ref {
            continue;
        }
        let types = &interns.types;
        let doms = Dominators::of(func);
        let ptr_to_cell = collect_ptr_to_cell(func, &doms);
        let incoming = collect_reachable_incoming(func, &doms);
        let mut is_ref: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        let mut cell_ref: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
        let mut ref_root: IndexVec<ValueId, Option<ValueId>> =
            IndexVec::from_elem(None, func.values.len());
        let mut cell_ref_root: IndexVec<CellId, Option<ValueId>> =
            IndexVec::from_elem(None, func.cells.len());
        let mut box_new_root: IndexVec<ValueId, Option<ValueId>> =
            IndexVec::from_elem(None, func.values.len());
        let mut cell_box_new_root: IndexVec<CellId, Option<ValueId>> =
            IndexVec::from_elem(None, func.cells.len());
        let mut box_use_ref_roots: BTreeSet<ValueId> = BTreeSet::new();
        let mut any_seed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if is_direct_use_ref_call(op, interns) {
                        is_ref[res] = true;
                        ref_root[res] = Some(res);
                        any_seed = true;
                    } else if let OpKind::Call { args, .. } = &op.kind {
                        if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxNew)
                            && args.len() == 1
                        {
                            box_new_root[res] = Some(res);
                        }
                    }
                }
            }
        }
        if !any_seed {
            continue;
        }
        for _ in 0..8 {
            let mut changed = false;
            for (bi, block) in func.blocks.iter_enumerated() {
                if !doms.is_reachable(bi) {
                    continue;
                }
                if bi != RBlockId(0) {
                    for &p in &block.params {
                        if !is_ref[p] && incoming[p].iter().any(|&a| is_ref[a]) {
                            is_ref[p] = true;
                            changed = true;
                        }
                        if ref_root[p].is_none() {
                            if let Some(rr) = incoming[p].iter().find_map(|&a| ref_root[a]) {
                                ref_root[p] = Some(rr);
                                changed = true;
                            }
                        }
                        if box_new_root[p].is_none() {
                            if let Some(br) = incoming[p].iter().find_map(|&a| box_new_root[a]) {
                                box_new_root[p] = Some(br);
                                changed = true;
                            }
                        }
                    }
                }
                for op in block.all_ops() {
                    let stored_cell = match &op.kind {
                        OpKind::CellStore { cell, v } => Some((*cell, *v)),
                        OpKind::StoreThrough { ptr, v } => ptr_to_cell.get(ptr).map(|&c| (c, *v)),
                        _ => None,
                    };
                    if let Some((cell, v)) = stored_cell {
                        if is_ref[v]
                            && !cell_ref[cell]
                            && is_host_handle_or_wrapper(types, func.cells[cell].ty)
                        {
                            cell_ref[cell] = true;
                            changed = true;
                        }
                        if cell_ref_root[cell].is_none() {
                            if let Some(rr) = ref_root[v] {
                                cell_ref_root[cell] = Some(rr);
                                changed = true;
                            }
                        }
                        if cell_box_new_root[cell].is_none() {
                            if let Some(br) = box_new_root[v] {
                                cell_box_new_root[cell] = Some(br);
                                changed = true;
                            }
                        }
                    } else if let OpKind::Call { args, .. } = &op.kind {
                        if args.len() >= 3
                            && matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::PropSet | HostIntrinsic::SlotSet)
                            )
                        {
                            if let (Some(rr), Some(br)) = (ref_root[args[0]], box_new_root[args[2]])
                            {
                                if box_use_ref_roots.insert(rr) {
                                    changed = true;
                                }
                                if !is_ref[br] {
                                    is_ref[br] = true;
                                    changed = true;
                                }
                                if !is_ref[args[2]] {
                                    is_ref[args[2]] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    let Some(res) = op.result else { continue };
                    if let Some(rr) =
                        step_handle_root_op(func, interns, op, res, &ref_root, &cell_ref_root)
                    {
                        ref_root[res] = Some(rr);
                        changed = true;
                    }
                    if let Some(br) = step_handle_root_op(
                        func,
                        interns,
                        op,
                        res,
                        &box_new_root,
                        &cell_box_new_root,
                    ) {
                        box_new_root[res] = Some(br);
                        changed = true;
                    }
                    if is_ref[res] {
                        continue;
                    }
                    let op_ctx = InlinedUseRefOpCtx {
                        func,
                        interns,
                        forwards,
                        is_ref: &is_ref,
                        cell_ref: &cell_ref,
                        ref_root: &ref_root,
                        box_use_ref_roots: &box_use_ref_roots,
                    };
                    if eval_inlined_use_ref_op(&op_ctx, op, res) {
                        is_ref[res] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for (v, &reached) in is_ref.iter_enumerated() {
            if reached {
                let vty = func.values[v].ty;
                if let Some(def) = typed_host_handle_adt_def(types, vty, untyped_js_defs) {
                    mutable_defs.insert(def);
                    mutated_payloads.record(types, def, vty);
                }
            }
        }
    }
}

fn peel_ref_first_adt_arg(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..4 {
        let desc = types.get(ty)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    let TypeKind::Adt { args, .. } = &types.get(ty)?.kind else {
        return None;
    };
    args.first().copied()
}

fn boxref_closure_has_freeze_payload(
    clos_ty: TypeId,
    caller_interns: &Interns,
    cfn_func: &Func,
    cfn_interns: &Interns,
) -> bool {
    let mut cur = caller_interns.types.peeled(clos_ty);
    for _ in 0..4 {
        let Some(desc) = caller_interns.types.get(cur) else {
            break;
        };
        if let TypeKind::Reference { pointee, .. } = desc.kind {
            cur = caller_interns.types.peeled(pointee);
        } else {
            break;
        }
    }
    let is_fndef = matches!(
        caller_interns.types.get(cur).map(|d| &d.kind),
        Some(TypeKind::FnDef { .. })
    );
    let payload_idx = if is_fndef && cfn_func.sig.arguments.len() == 1 {
        0
    } else {
        1
    };
    let Some(&raw_arg_ty) = cfn_func.sig.arguments.get(payload_idx) else {
        return false;
    };
    let cfn_types = &cfn_interns.types;
    let unwrapped = match cfn_types.get(raw_arg_ty).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
        _ => raw_arg_ty,
    };
    let payload_ty = match cfn_types.get(unwrapped).map(|d| &d.kind) {
        Some(
            TypeKind::Reference {
                mutable: false,
                pointee,
            }
            | TypeKind::RawPointer {
                mutable: false,
                pointee,
            },
        ) => *pointee,
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. },
        ) => {
            return false;
        }
        _ => unwrapped,
    };
    is_freeze_box_payload(cfn_interns, payload_ty, 24)
}

fn box_op_has_freeze_payload(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    non_freeze_boxref_closures: &BTreeSet<JsName>,
    reads_non_freeze_box: &BTreeSet<JsName>,
) -> bool {
    let OpKind::Call { args, .. } = &op.kind else {
        return true;
    };
    let Some(intr) = call_host_intrinsic(op, interns) else {
        return true;
    };
    match intr {
        HostIntrinsic::BoxAlive => false,
        HostIntrinsic::BoxVal => {
            let mut checked_any = false;
            if let Some(&a0) = args.first() {
                if let Some(payload_ty) = peel_ref_first_adt_arg(&interns.types, func.values[a0].ty)
                {
                    checked_any = true;
                    if !is_freeze_box_payload(interns, payload_ty, 24) {
                        return false;
                    }
                }
            }
            if let Some(res) = op.result {
                checked_any = true;
                if !is_freeze_box_payload(interns, func.values[res].ty, 24) {
                    return false;
                }
            }
            checked_any
        }
        HostIntrinsic::BoxRef if args.len() >= 2 => {
            if let Some(payload_ty) =
                peel_ref_first_adt_arg(&interns.types, func.values[args[0]].ty)
            {
                if !is_freeze_box_payload(interns, payload_ty, 24) {
                    return false;
                }
            }
            let clos = args[1];
            let Some(cfn) = resolve_closure_fn_name(func.values[clos].ty, interns, items) else {
                return false;
            };
            !non_freeze_boxref_closures.contains(&cfn) && !reads_non_freeze_box.contains(&cfn)
        }
        _ => true,
    }
}

fn compute_non_freeze_box_reads(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> (BTreeSet<JsName>, BTreeSet<JsName>) {
    let mut non_freeze_clos: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        let has_box_ref = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(&op.kind, OpKind::Call { args, .. } if args.len() >= 2)
                    && call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef)
            })
        });
        if !has_box_ref {
            continue;
        }
        let doms = Dominators::of(func);
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                if call_host_intrinsic(op, interns) != Some(HostIntrinsic::BoxRef) || args.len() < 2
                {
                    continue;
                }
                let clos = args[1];
                let clos_ty = func.values[clos].ty;
                let Some(cfn) = resolve_closure_fn_name(clos_ty, interns, items) else {
                    continue;
                };
                if non_freeze_clos.contains(&cfn) {
                    continue;
                }
                let is_freeze = match (funcs.get(&cfn), interns_map.get(&cfn)) {
                    (Some(Ok(cfn_func)), Some(&cfn_interns)) => {
                        boxref_closure_has_freeze_payload(clos_ty, interns, cfn_func, cfn_interns)
                    }
                    _ => false,
                };
                if !is_freeze {
                    non_freeze_clos.insert(cfn);
                }
            }
        }
    }

    let mut reads_non_freeze: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                if reads_non_freeze.contains(name) {
                    continue;
                }
                let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name))
                else {
                    continue;
                };
                let may_hit = func.blocks.iter().any(|block| {
                    block.all_ops().any(|op| {
                        let OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            return false;
                        };
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            matches!(
                                intr,
                                HostIntrinsic::BoxAlive
                                    | HostIntrinsic::BoxVal
                                    | HostIntrinsic::BoxRef
                                    | HostIntrinsic::Try
                            )
                        } else if is_direct_rust_call_semantic(semantic) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                let skip_direct = matches!(
                                    semantic,
                                    CallSemantic::Standard(std_op) if std_op_is_rc_bookkeeping(*std_op)
                                );
                                if !skip_direct
                                    && interns
                                        .str(*link_name)
                                        .is_some_and(|s| reads_non_freeze.contains(s))
                                {
                                    return true;
                                }
                                if matches!(semantic, CallSemantic::Standard(_))
                                    && !reads_non_freeze.is_empty()
                                    && args.iter().any(|&a| {
                                        resolve_closure_fn_name(func.values[a].ty, interns, items)
                                            .is_some_and(|cfn| reads_non_freeze.contains(&cfn))
                                    })
                                {
                                    return true;
                                }
                            }
                            false
                        } else {
                            false
                        }
                    })
                });
                if !may_hit {
                    continue;
                }
                let doms = (func.blocks.len() > 1).then(|| Dominators::of(func));
                let mut hits = false;
                'scan: for (bi, block) in func.blocks.iter_enumerated() {
                    if let Some(d) = doms.as_ref() {
                        if !d.is_reachable(bi) {
                            continue;
                        }
                    }
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let bad = match intr {
                                HostIntrinsic::BoxAlive => true,
                                HostIntrinsic::BoxVal | HostIntrinsic::BoxRef => {
                                    !box_op_has_freeze_payload(
                                        op,
                                        func,
                                        interns,
                                        items,
                                        &non_freeze_clos,
                                        &reads_non_freeze,
                                    )
                                }
                                HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                                    resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                        .is_some_and(|cfn| reads_non_freeze.contains(&cfn))
                                }),
                                _ => false,
                            };
                            if bad {
                                hits = true;
                                break 'scan;
                            }
                        } else if is_direct_rust_call_semantic(semantic) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                let skip_direct = matches!(
                                    semantic,
                                    CallSemantic::Standard(std_op) if std_op_is_rc_bookkeeping(*std_op)
                                );
                                if !skip_direct
                                    && interns
                                        .str(*link_name)
                                        .is_some_and(|s| reads_non_freeze.contains(s))
                                {
                                    hits = true;
                                    break 'scan;
                                }
                                if matches!(semantic, CallSemantic::Standard(_))
                                    && args.iter().any(|&a| {
                                        resolve_closure_fn_name(func.values[a].ty, interns, items)
                                            .is_some_and(|cfn| reads_non_freeze.contains(&cfn))
                                    })
                                {
                                    hits = true;
                                    break 'scan;
                                }
                            }
                        }
                    }
                }
                if hits {
                    reads_non_freeze.insert(name.clone());
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    (non_freeze_clos, reads_non_freeze)
}

fn type_contains_adt_def(
    types: &TypeTable,
    ty: TypeId,
    defs: &BTreeSet<DefinitionId>,
    depth: u8,
) -> bool {
    type_contains_adt_def_filtered(types, ty, defs, None, depth)
}

fn direct_adt_matches_filter(
    types: &TypeTable,
    mut ty: TypeId,
    defs: &BTreeSet<DefinitionId>,
    payloads: Option<&MutatedHostBoxPayloads>,
) -> bool {
    for _ in 0..4 {
        let Some(desc) = types.get(ty) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    if !is_host_handle_or_wrapper(types, ty) {
        return false;
    }
    let Some(TypeKind::Adt { def, args, .. }) = types.get(ty).map(|d| &d.kind) else {
        return false;
    };
    defs.contains(def) && payloads.is_none_or(|ps| ps.matches(types, *def, args))
}

fn type_contains_adt_def_filtered(
    types: &TypeTable,
    ty: TypeId,
    defs: &BTreeSet<DefinitionId>,
    payloads: Option<&MutatedHostBoxPayloads>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.layout.is_zst() {
        return false;
    }
    match &desc.kind {
        TypeKind::Reference { pointee, .. }
        | TypeKind::RawPointer { pointee, .. }
        | TypeKind::Array {
            element: pointee, ..
        }
        | TypeKind::Slice(pointee)
        | TypeKind::Pattern(pointee) => {
            type_contains_adt_def_filtered(types, *pointee, defs, payloads, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| type_contains_adt_def_filtered(types, e, defs, payloads, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| type_contains_adt_def_filtered(types, u, defs, payloads, depth - 1)),
        TypeKind::Adt {
            def, args, kind, ..
        } => {
            if defs.contains(def) {
                if payloads.is_none_or(|ps| ps.matches(types, *def, args)) {
                    return true;
                }
                // Even when the outer `HostBox<U>` is not itself mutated (e.g. `HostBox<Rc<Cart>>`),
                // recurse into `U` so nested mutated `HostBox<T>` inside `U` are still detected.
                if !args.is_empty() {
                    return args.iter().any(|&a| {
                        type_contains_adt_def_filtered(types, a, defs, payloads, depth - 1)
                    });
                }
            }
            if (matches!(
                desc.candidate(),
                RepresentationCandidate::Vec
                    | RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
                    | RepresentationCandidate::BTreeMap
            ) || desc.well_known() == Some(WellKnownAdt::RawVec))
                && !args.is_empty()
            {
                return args
                    .iter()
                    .any(|&a| type_contains_adt_def_filtered(types, a, defs, payloads, depth - 1));
            }
            if let Some(tf) = desc.js.transparent {
                if tf.ty != ty
                    && type_contains_adt_def_filtered(types, tf.ty, defs, payloads, depth - 1)
                {
                    return true;
                }
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields.iter().any(|f| {
                    type_contains_adt_def_filtered(types, f.ty, defs, payloads, depth - 1)
                }),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields.iter().any(|f| {
                        type_contains_adt_def_filtered(types, f.ty, defs, payloads, depth - 1)
                    })
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        _ => false,
    }
}

fn seed_value_for_adt_defs(
    types: &TypeTable,
    ty: TypeId,
    v: ValueId,
    defs: &BTreeSet<DefinitionId>,
    payloads: Option<&MutatedHostBoxPayloads>,
    prop: &mut MutPropState<'_>,
) {
    let mut inner_ty = ty;
    for _ in 0..4 {
        let Some(desc) = types.get(inner_ty) else {
            return;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                inner_ty = *pointee;
            }
            _ => break,
        }
    }
    if direct_adt_matches_filter(types, inner_ty, defs, payloads) {
        prop.vals[v] = true;
        return;
    }
    if single_non_zst_field(types, inner_ty).is_none() {
        if let Some(desc) = types.get(inner_ty) {
            match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } if desc.js.transparent.is_none() => {
                    for (fi, f) in fields.iter().enumerate() {
                        if !types.is_zst(f.ty)
                            && type_contains_adt_def_filtered(types, f.ty, defs, payloads, 16)
                        {
                            prop.fields.entry(v).or_default().insert(fi as u32);
                        }
                    }
                    return;
                }
                TypeKind::Tuple(elems) => {
                    for (fi, &ety) in elems.iter().enumerate() {
                        if !types.is_zst(ety)
                            && type_contains_adt_def_filtered(types, ety, defs, payloads, 16)
                        {
                            prop.fields.entry(v).or_default().insert(fi as u32);
                        }
                    }
                    return;
                }
                TypeKind::Closure { upvars, .. } => {
                    for (fi, &uty) in upvars.iter().enumerate() {
                        if !types.is_zst(uty)
                            && type_contains_adt_def_filtered(types, uty, defs, payloads, 16)
                        {
                            prop.fields.entry(v).or_default().insert(fi as u32);
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    }
    if type_contains_adt_def_filtered(types, inner_ty, defs, payloads, 16) {
        prop.vals[v] = true;
    }
}

/// Returns `true` iff `ty` is a type-erased `dyn Trait` / `Opaque` value (or reference/raw pointer
/// to one), or an erased unit raw pointer (`*const ()` / `*mut ()`).
fn is_erased_dyn_or_opaque_ty(types: &TypeTable, mut ty: TypeId) -> bool {
    let mut saw_raw_ptr = false;
    for _ in 0..4 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::Opaque => return true,
            TypeKind::Reference { pointee, .. } => ty = *pointee,
            TypeKind::RawPointer { pointee, .. } => {
                saw_raw_ptr = true;
                ty = *pointee;
            }
            TypeKind::Tuple(elems) if saw_raw_ptr && elems.is_empty() => return true,
            _ => return false,
        }
    }
    false
}

fn is_opaque_host_box_producer(
    op: &Op,
    func: &Func,
    interns: &Interns,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
) -> bool {
    match &op.kind {
        OpKind::Const(_) => true,
        OpKind::Cast { v, from, .. } => {
            is_erased_dyn_or_opaque_ty(&interns.types, *from)
                || is_erased_dyn_or_opaque_ty(&interns.types, func.values[*v].ty)
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, interns) {
                !(intr == HostIntrinsic::BoxNew && args.len() == 1)
                    && !(is_handle_passthrough_intrinsic(intr) && args.len() == 1)
            } else if matches!(semantic, CallSemantic::RawParts)
                && matches!(callee, RCallee::Runtime { sysroot: true, .. })
            {
                false
            } else if let (
                CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
                RCallee::Direct { link_name, .. },
            ) = (semantic, callee)
            {
                if let CallSemantic::Standard(std_op) = semantic {
                    if std_op_forwards_arg0(*std_op) {
                        return false;
                    }
                }
                !interns
                    .str(*link_name)
                    .is_some_and(|s| forwards.contains_key(s))
            } else {
                true
            }
        }
        OpKind::NativeVec(nv) => !std_op_forwards_arg0(nv.action.std_op()),
        OpKind::SoaVec(soa) => !soa_vec_forwards_arg0(&soa.action),
        _ => false,
    }
}

fn mark_arg_mutable(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    vals: &mut IndexVec<ValueId, bool>,
    fields: &mut BTreeMap<ValueId, BTreeSet<u32>>,
) {
    match acc {
        ParamFieldAccess::Whole => {
            vals[arg] = true;
        }
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, du, arg) {
                for &fi in fs {
                    if let Some(&fv) = agg_fields.get(fi as usize) {
                        vals[fv] = true;
                    }
                }
                if single_non_zst_field(&interns.types, func.values[arg].ty)
                    .is_some_and(|(sf, _)| fs.contains(&sf))
                {
                    vals[arg] = true;
                }
            } else {
                fields.entry(arg).or_default().extend(fs.iter().copied());
                if single_non_zst_field(&interns.types, func.values[arg].ty)
                    .is_some_and(|(sf, _)| fs.contains(&sf))
                {
                    vals[arg] = true;
                }
            }
        }
    }
}

fn collect_use_ref_aliases(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    incoming: &IndexVec<ValueId, Vec<ValueId>>,
    returns_mutable: &BTreeMap<JsName, MutableBoxReturnSummary>,
) -> IndexVec<ValueId, bool> {
    let types = &interns.types;
    let mut is_ref: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut cell_ref: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());

    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let is_seed = is_direct_use_ref_call(op, interns)
                || matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic,
                        ..
                    } if is_direct_rust_call_semantic(semantic)
                        && interns
                            .str(*link_name)
                            .and_then(|s| returns_mutable.get(s))
                            == Some(&MutableBoxReturnSummary::Whole)
                );
            if is_seed {
                is_ref[res] = true;
            }
        }
    }
    if !is_ref.iter().any(|&b| b) {
        return is_ref;
    }

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !is_ref[p] && incoming[p].iter().any(|&a| is_ref[a]) {
                        is_ref[p] = true;
                        changed = true;
                    }
                }
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if is_ref[*v] && !cell_ref[*cell] {
                        cell_ref[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                if is_ref[res] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => is_ref[*s],
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_ref[*c],
                    OpKind::Aggregate { fields, .. } => {
                        single_non_zst_field(types, func.values[res].ty)
                            .and_then(|(fi, _)| fields.get(fi as usize))
                            .is_some_and(|&fv| is_ref[fv])
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                            == Some(*field)
                            && is_ref[*base]
                    }
                    OpKind::Call { args, .. } => {
                        args.len() == 1
                            && call_host_intrinsic(op, interns)
                                .is_some_and(is_handle_passthrough_intrinsic)
                            && is_ref[args[0]]
                    }
                    _ => false,
                };
                if next {
                    is_ref[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    is_ref
}

fn collect_entry_param_unpacked(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    incoming: &IndexVec<ValueId, Vec<ValueId>>,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
) -> IndexVec<ValueId, bool> {
    let mut derived: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut cell_derived: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
    for &p in func.params() {
        derived[p] = true;
    }
    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !derived[p] && incoming[p].iter().any(|&a| derived[a]) {
                        derived[p] = true;
                        changed = true;
                    }
                }
            }
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if derived[*v] && !cell_derived[*cell] {
                        cell_derived[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                if derived[res] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::Field { base: s, .. }
                    | OpKind::Repeat { v: s, .. }
                    | OpKind::SliceView { ptr: s, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => derived[*s],
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_derived[*c],
                    OpKind::Intrinsic { name, args, .. }
                        if is_copy_like_rust_intrinsic(interns, *name) =>
                    {
                        args.first().is_some_and(|&a0| derived[a0])
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => match call_host_intrinsic(op, interns) {
                        Some(intr) if is_handle_passthrough_intrinsic(intr) && args.len() == 1 => {
                            derived[args[0]]
                        }
                        Some(HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                            if args.len() == 2 =>
                        {
                            derived[args[0]]
                        }
                        Some(_) => false,
                        None if matches!(semantic, CallSemantic::RawParts)
                            && matches!(callee, RCallee::Runtime { sysroot: true, .. }) =>
                        {
                            args.first().is_some_and(|&a0| derived[a0])
                        }
                        None => match (semantic, callee) {
                            (
                                CallSemantic::Ordinary
                                | CallSemantic::Standard(_)
                                | CallSemantic::RawParts,
                                RCallee::Direct { link_name, .. },
                            ) => interns
                                .str(*link_name)
                                .and_then(|s| forwards.get(s))
                                .map_or_else(
                                    || {
                                        matches!(
                                            semantic,
                                            CallSemantic::Standard(std_op)
                                                if std_op_forwards_arg0(*std_op)
                                        ) && args.first().is_some_and(|&a0| derived[a0])
                                    },
                                    |summary| {
                                        summary
                                            .params
                                            .keys()
                                            .any(|&pi| args.get(pi).is_some_and(|&a| derived[a]))
                                    },
                                ),
                            _ => false,
                        },
                    },
                    OpKind::NativeVec(nv) if std_op_forwards_arg0(nv.action.std_op()) => {
                        let mut buf = [ValueId(0); 3];
                        nv.action
                            .args_buf(&mut buf)
                            .first()
                            .is_some_and(|&a0| derived[a0])
                    }
                    OpKind::SoaVec(soa) if soa_vec_forwards_arg0(&soa.action) => {
                        let mut buf = [ValueId(0); 3];
                        soa.action
                            .args_buf(&mut buf)
                            .first()
                            .is_some_and(|&a0| derived[a0])
                    }
                    _ => false,
                };
                if next {
                    derived[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    derived
}

fn merge_field_set(
    map: &mut BTreeMap<ValueId, BTreeSet<u32>>,
    key: ValueId,
    src: &BTreeSet<u32>,
) -> bool {
    if src.is_empty() {
        return false;
    }
    let entry = map.entry(key).or_default();
    let before = entry.len();
    entry.extend(src.iter().copied());
    entry.len() != before
}

fn merge_cell_field_set(
    map: &mut BTreeMap<CellId, BTreeSet<u32>>,
    key: CellId,
    src: &BTreeSet<u32>,
) -> bool {
    if src.is_empty() {
        return false;
    }
    let entry = map.entry(key).or_default();
    let before = entry.len();
    entry.extend(src.iter().copied());
    entry.len() != before
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AdtDefSeedMode {
    None,
    DedicatedAndOpaque,
    Full,
}

/// Returns `true` iff `func` reads an `UnsafeCell`/`Cell`/`Atomic` field reached directly by
/// dereferencing a Freeze `Rc<T>`/`Arc<T>` entry parameter (such as `Rc::weak_count` /
/// `Arc::weak_count`), without flagging `Rc::deref` (which only projects `.value: T`) or locally
/// constructed `Cell`s.
fn func_reads_rc_inner_cell(
    func: &Func,
    interns: &Interns,
    doms: &Dominators,
    forwards: &BTreeMap<JsName, ParamAccessSummary>,
) -> bool {
    let mut from_rc: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut any_rc_param = false;
    for &p in func.params() {
        if is_freeze_rc_or_arc_param(interns, func.values[p].ty) {
            from_rc[p] = true;
            any_rc_param = true;
        }
    }
    if !any_rc_param {
        return false;
    }
    let ptr_to_cell = collect_ptr_to_cell(func, doms);
    let incoming = collect_reachable_incoming(func, doms);
    let mut cell_rc: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());

    for _ in 0..8 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if !from_rc[p] && incoming[p].iter().any(|&a| from_rc[a]) {
                        from_rc[p] = true;
                        changed = true;
                    }
                }
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } if from_rc[*v] && !cell_rc[*cell] => {
                        cell_rc[*cell] = true;
                        changed = true;
                    }
                    OpKind::StoreThrough { ptr, v } if from_rc[*v] => {
                        if let Some(&c) = ptr_to_cell.get(ptr) {
                            if !cell_rc[c] {
                                cell_rc[c] = true;
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                if from_rc[res] {
                    continue;
                }
                let next = match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::Deref(s)
                    | OpKind::Field { base: s, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    } => from_rc[*s],
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => cell_rc[*c],
                    OpKind::Intrinsic { name, args, .. }
                        if is_copy_like_rust_intrinsic(interns, *name) =>
                    {
                        args.first().is_some_and(|&a0| from_rc[a0])
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => match callee {
                        RCallee::Direct { link_name, .. }
                            if is_direct_rust_call_semantic(semantic)
                                && !matches!(
                                    semantic,
                                    CallSemantic::Standard(std_op) if std_op_is_rc_bookkeeping(*std_op)
                                ) =>
                        {
                            interns
                                .str(*link_name)
                                .and_then(|s| forwards.get(s))
                                .is_some_and(|summary| {
                                    summary
                                        .params
                                        .keys()
                                        .any(|&pi| args.get(pi).is_some_and(|&a| from_rc[a]))
                                })
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if next {
                    from_rc[res] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field { base, .. }
                    if from_rc[*base]
                        && op.result.is_some_and(|r| {
                            is_direct_unsafe_cell_wrapper(interns, func.values[r].ty)
                        }) =>
                {
                    return true;
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    ..
                } if from_rc[*s]
                    && op.result.is_some_and(|r| {
                        is_direct_unsafe_cell_wrapper(interns, func.values[r].ty)
                    }) =>
                {
                    return true;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if cell_rc[*c]
                    && op.result.is_some_and(|r| {
                        is_direct_unsafe_cell_wrapper(interns, func.values[r].ty)
                    }) =>
                {
                    return true;
                }
                OpKind::Call { semantic, args, .. }
                    if !matches!(semantic, CallSemantic::Host(_) | CallSemantic::Standard(_))
                        && args.iter().any(|&a| {
                            from_rc[a] && is_direct_unsafe_cell_wrapper(interns, func.values[a].ty)
                        }) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn fn_has_potential_box_read(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    doms: &Dominators,
    reach_ret: &[bool],
    reads_host_box_params: &BTreeMap<JsName, HostReadParamSummary>,
) -> bool {
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        let can_return = reach_ret.get(bi.0 as usize).copied().unwrap_or(false);
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic { name, .. } if is_atomic_load_intrinsic(interns, *name) => {
                    return true;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        if matches!(
                            intr,
                            HostIntrinsic::BoxRef
                                | HostIntrinsic::BoxVal
                                | HostIntrinsic::BoxAlive
                                | HostIntrinsic::PropGet
                                | HostIntrinsic::SlotGet
                                | HostIntrinsic::Try
                        ) {
                            return true;
                        }
                    } else if let CallSemantic::Standard(std_op) = semantic {
                        if std_op_observes_refcount(*std_op)
                            || matches!(
                                std_op,
                                StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                            )
                            || args.iter().any(|&a| {
                                resolve_closure_fn_name(func.values[a].ty, interns, items).is_some()
                            })
                        {
                            return true;
                        }
                        if !std_op_is_rc_bookkeeping(*std_op) {
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if interns
                                        .str(*link_name)
                                        .is_some_and(|s| reads_host_box_params.contains_key(s))
                                    {
                                        return true;
                                    }
                                }
                                RCallee::Indirect { .. } | RCallee::Virtual { .. }
                                    if can_return =>
                                {
                                    return true;
                                }
                                _ => {}
                            }
                        }
                    } else if is_direct_rust_call_semantic(semantic) {
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if interns
                                    .str(*link_name)
                                    .is_some_and(|s| reads_host_box_params.contains_key(s))
                                {
                                    return true;
                                }
                            }
                            RCallee::Indirect { .. } | RCallee::Virtual { .. } if can_return => {
                                return true;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn arg_matches_mut_read(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    du: &DefsAndUses,
    mb: &MutableBoxAnalysis,
) -> bool {
    match acc {
        ParamFieldAccess::Whole => mb.vals[arg] || mb.fields.contains_key(&arg),
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, du, arg) {
                fs.iter().any(|&fi| {
                    agg_fields
                        .get(fi as usize)
                        .is_some_and(|&fv| mb.vals[fv] || mb.fields.contains_key(&fv))
                })
            } else {
                mb.vals[arg]
                    || mb
                        .fields
                        .get(&arg)
                        .is_some_and(|mfs| fs.iter().any(|f| mfs.contains(f)))
            }
        }
    }
}

fn arg_matches_untracked_mut_read(
    arg: ValueId,
    acc: &ParamFieldAccess,
    func: &Func,
    mb_full: &MutableBoxAnalysis,
    orig: &FnParamOriginTable,
) -> bool {
    match acc {
        ParamFieldAccess::Whole => {
            (mb_full.vals[arg] || mb_full.fields.contains_key(&arg))
                && orig.val_origins[arg].is_empty()
        }
        ParamFieldAccess::Fields(fs) => {
            if let Some(agg_fields) = peel_to_local_aggregate(func, &orig.du, arg) {
                fs.iter().any(|&fi| {
                    agg_fields.get(fi as usize).is_some_and(|&fv| {
                        (mb_full.vals[fv] || mb_full.fields.contains_key(&fv))
                            && orig.val_origins[fv].is_empty()
                    })
                })
            } else {
                (mb_full.vals[arg]
                    || mb_full
                        .fields
                        .get(&arg)
                        .is_some_and(|mfs| fs.iter().any(|f| mfs.contains(f))))
                    && orig.val_origins[arg].is_empty()
            }
        }
    }
}

struct SeedAnywhereCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    items: &'a ItemIndex,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &'a BTreeMap<JsName, &'a Interns>,
    orig: &'a FnParamOriginTable,
    mb_dedicated: &'a MutableBoxAnalysis,
    mb_full: &'a MutableBoxAnalysis,
    reads_host_box_params: &'a BTreeMap<JsName, HostReadParamSummary>,
    dedicated_defs: &'a BTreeSet<DefinitionId>,
    mutated_host_box_defs: &'a BTreeSet<DefinitionId>,
    mutated_host_box_payloads: &'a MutatedHostBoxPayloads,
}

fn erased_dyn_call_arg_reads_mutated_box(
    ctx: &SeedAnywhereCtx<'_>,
    cname: &str,
    pi: usize,
    arg: ValueId,
) -> bool {
    if !is_erased_dyn_or_opaque_ty(&ctx.interns.types, ctx.func.values[arg].ty) {
        return false;
    }
    let (Some(Ok(callee_func)), Some(&callee_interns)) =
        (ctx.funcs.get(cname), ctx.interns_map.get(cname))
    else {
        return false;
    };
    let Some(&param_v) = callee_func.params().get(pi) else {
        return false;
    };
    let param_ty = callee_func.values[param_v].ty;
    (!ctx.dedicated_defs.is_empty()
        && type_contains_adt_def(&callee_interns.types, param_ty, ctx.dedicated_defs, 16))
        || (!ctx.mutated_host_box_defs.is_empty()
            && type_contains_adt_def_filtered(
                &callee_interns.types,
                param_ty,
                ctx.mutated_host_box_defs,
                Some(ctx.mutated_host_box_payloads),
                16,
            ))
}

fn op_seeds_mutable_box_anywhere(op: &Op, can_return: bool, ctx: &SeedAnywhereCtx<'_>) -> bool {
    if let OpKind::Intrinsic { name, .. } = &op.kind {
        return is_atomic_load_intrinsic(ctx.interns, *name);
    }
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return false;
    };
    let check_handle = |h: ValueId| -> bool {
        ctx.mb_dedicated.vals[h] || (ctx.mb_full.vals[h] && ctx.orig.val_origins[h].is_empty())
    };
    let check_summary_on_arg = |arg: ValueId, acc: &ParamFieldAccess| -> bool {
        arg_matches_mut_read(arg, acc, ctx.func, &ctx.orig.du, ctx.mb_dedicated)
            || arg_matches_untracked_mut_read(arg, acc, ctx.func, ctx.mb_full, ctx.orig)
    };
    if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
        return match intr {
            HostIntrinsic::BoxAlive => true,
            HostIntrinsic::BoxRef if args.len() >= 2 => {
                if check_handle(args[0]) {
                    return true;
                }
                let clos = args[1];
                resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                    .and_then(|cfn| ctx.reads_host_box_params.get(&cfn))
                    .is_some_and(|rs| {
                        rs.box_reads
                            .params
                            .get(&0)
                            .is_some_and(|acc| check_summary_on_arg(clos, acc))
                            || rs
                                .prop_reads
                                .params
                                .get(&0)
                                .is_some_and(|acc| check_summary_on_arg(clos, acc))
                    })
            }
            HostIntrinsic::BoxVal | HostIntrinsic::PropGet | HostIntrinsic::SlotGet => {
                args.first().is_some_and(|&a0| check_handle(a0))
            }
            HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                    .and_then(|cfn| ctx.reads_host_box_params.get(&cfn))
                    .is_some_and(|rs| {
                        rs.box_reads
                            .params
                            .get(&0)
                            .is_some_and(|acc| check_summary_on_arg(clos, acc))
                            || rs
                                .prop_reads
                                .params
                                .get(&0)
                                .is_some_and(|acc| check_summary_on_arg(clos, acc))
                    })
            }),
            _ => false,
        };
    }
    if let CallSemantic::Standard(std_op) = semantic {
        if std_op_observes_refcount(*std_op) {
            return true;
        }
        if *std_op == StandardOperation::SliceSort
            && args.first().is_some_and(|&a0| {
                slice_arg_reaches_mutable_or_interior_mut(
                    ctx.interns,
                    ctx.func.values[a0].ty,
                    ctx.dedicated_defs,
                )
            })
        {
            return true;
        }
        for &arg in args {
            let Some(cfn) =
                resolve_closure_fn_name(ctx.func.values[arg].ty, ctx.interns, ctx.items)
            else {
                continue;
            };
            if type_contains_interior_mutability(ctx.interns, ctx.func.values[arg].ty, 16) {
                return true;
            }
            if is_closure_env_ty(&ctx.interns.types, ctx.func.values[arg].ty)
                && ctx.reads_host_box_params.get(&cfn).is_some_and(|rs| {
                    rs.box_reads
                        .params
                        .get(&0)
                        .is_some_and(|acc| check_summary_on_arg(arg, acc))
                        || rs
                            .prop_reads
                            .params
                            .get(&0)
                            .is_some_and(|acc| check_summary_on_arg(arg, acc))
                })
            {
                return true;
            }
        }
        if std_op_is_rc_bookkeeping(*std_op) {
            return false;
        }
    }
    if is_direct_rust_call_semantic(semantic) {
        match callee {
            RCallee::Direct { link_name, .. } => {
                if let Some(cname) = ctx.interns.str(*link_name) {
                    if let Some(rs) = ctx.reads_host_box_params.get(cname) {
                        for (&pi, acc) in &rs.box_reads.params {
                            if args.get(pi).is_some_and(|&a| {
                                check_summary_on_arg(a, acc)
                                    || erased_dyn_call_arg_reads_mutated_box(ctx, cname, pi, a)
                            }) {
                                return true;
                            }
                        }
                        for (&pi, acc) in &rs.prop_reads.params {
                            if args.get(pi).is_some_and(|&a| {
                                check_summary_on_arg(a, acc)
                                    || erased_dyn_call_arg_reads_mutated_box(ctx, cname, pi, a)
                            }) {
                                return true;
                            }
                        }
                    }
                }
            }
            RCallee::Indirect { .. } | RCallee::Virtual { .. } if can_return => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Computes whole-program functions that transitively read a dedicated mutable ref wrapper
/// (`Ref<T>`, `NodeRef`), a `useRef`/mutated box, an untracked `HostBox` (whose parameter
/// origin was lost through slice/iterator/map/TLS indirection), or mutable `Rc`/`Arc` refcounts.
///
/// Param-sensitive helpers over generic `HostBox<T>` (e.g. `HostBox::with_ref`, `State::get`,
/// `tot_state(&[State<i32>])`) are NOT flagged here and remain tracked precisely via
/// `reads_host_box_params`.
fn compute_reads_mutable_box_anywhere(
    graph: &Callgraph,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns_map: &BTreeMap<JsName, &Interns>,
    items: &ItemIndex,
    origin_tables: &BTreeMap<JsName, FnParamOriginTable>,
    facts: &MutableBoxProgramFacts,
) -> BTreeSet<JsName> {
    let mut reads_anywhere: BTreeSet<JsName> = BTreeSet::new();
    let mutated_host_box_defs: BTreeSet<DefinitionId> = facts
        .mutable_box_adt_defs
        .intersection(&facts.host_box_adt_defs)
        .copied()
        .collect();

    let scc_entries: Vec<(&JsName, &Func, &Interns, &FnParamOriginTable)> = graph
        .sccs
        .iter()
        .flat_map(|scc| scc.iter())
        .filter_map(|name| {
            let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                funcs.get(name),
                interns_map.get(name),
                origin_tables.get(name),
            ) else {
                return None;
            };
            Some((name, func.as_func(), interns, orig))
        })
        .collect();
    let seed_one =
        |&(_name, func, interns, orig): &(&JsName, &Func, &Interns, &FnParamOriginTable)| -> bool {
            if func_reads_rc_inner_cell(func, interns, &orig.doms, &facts.forwards_param_to_return)
            {
                return true;
            }
            let reach_ret = can_reach_return(func);
            if !fn_has_potential_box_read(
                func,
                interns,
                items,
                &orig.doms,
                &reach_ret,
                &facts.reads_host_box_params,
            ) {
                return false;
            }
            let mb_dedicated = MutableBoxAnalysis::compute_with_mode(
                func,
                interns,
                items,
                facts,
                AdtDefSeedMode::DedicatedAndOpaque,
            );
            let mb_full = MutableBoxAnalysis::compute_with_mode(
                func,
                interns,
                items,
                facts,
                AdtDefSeedMode::Full,
            );
            let seed_ctx = SeedAnywhereCtx {
                func,
                interns,
                items,
                funcs,
                interns_map,
                orig,
                mb_dedicated: &mb_dedicated,
                mb_full: &mb_full,
                reads_host_box_params: &facts.reads_host_box_params,
                dedicated_defs: &facts.dedicated_mutable_adt_defs,
                mutated_host_box_defs: &mutated_host_box_defs,
                mutated_host_box_payloads: &facts.mutated_host_box_payloads,
            };
            for (bi, block) in func.blocks.iter_enumerated() {
                if !orig.doms.is_reachable(bi) {
                    continue;
                }
                let can_return = reach_ret.get(bi.0 as usize).copied().unwrap_or(false);
                for op in block.all_ops() {
                    if op_seeds_mutable_box_anywhere(op, can_return, &seed_ctx) {
                        return true;
                    }
                }
            }
            false
        };
    let seeded: Vec<bool> = if scc_entries.len() >= 16 && crate::par::num_threads() > 1 {
        crate::par::map(&scc_entries, seed_one)
    } else {
        scc_entries.iter().map(seed_one).collect()
    };
    for (&(name, _, _, _), is_seeded) in scc_entries.iter().zip(seeded) {
        if is_seeded {
            reads_anywhere.insert(name.clone());
        }
    }

    for _ in 0..16 {
        let mut progress = false;
        for scc in &graph.sccs {
            for name in scc {
                if reads_anywhere.contains(name) {
                    continue;
                }
                let (Some(Ok(func)), Some(&interns), Some(orig)) = (
                    funcs.get(name),
                    interns_map.get(name),
                    origin_tables.get(name),
                ) else {
                    continue;
                };
                let mut hits = false;
                'prop: for (bi, block) in func.blocks.iter_enumerated() {
                    if !orig.doms.is_reachable(bi) {
                        continue;
                    }
                    for op in block.all_ops() {
                        let OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } = &op.kind
                        else {
                            continue;
                        };
                        if let Some(intr) = call_host_intrinsic(op, interns) {
                            let clos_opt = match intr {
                                HostIntrinsic::BoxRef => args.get(1).copied(),
                                HostIntrinsic::Try => args.first().copied(),
                                _ => None,
                            };
                            if clos_opt.is_some_and(|clos| {
                                resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                    .is_some_and(|cfn| reads_anywhere.contains(&cfn))
                            }) {
                                hits = true;
                                break 'prop;
                            }
                        } else if is_direct_rust_call_semantic(semantic) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                let skip_direct = matches!(
                                    semantic,
                                    CallSemantic::Standard(std_op) if std_op_is_rc_bookkeeping(*std_op)
                                ) || is_verified_primitive_format_call(
                                    op, func, interns, facts,
                                );
                                if !skip_direct
                                    && interns
                                        .str(*link_name)
                                        .is_some_and(|s| reads_anywhere.contains(s))
                                {
                                    hits = true;
                                    break 'prop;
                                }
                                if matches!(semantic, CallSemantic::Standard(_))
                                    && args.iter().any(|&a| {
                                        resolve_closure_fn_name(func.values[a].ty, interns, items)
                                            .is_some_and(|cfn| reads_anywhere.contains(&cfn))
                                    })
                                {
                                    hits = true;
                                    break 'prop;
                                }
                            }
                        }
                    }
                }
                if hits {
                    reads_anywhere.insert(name.clone());
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    reads_anywhere
}

impl MutableBoxAnalysis {
    /// Computes the intra-function may-analysis of mutable `HostBox` / `useRef` handles.
    pub(super) fn compute(
        func: &Func,
        interns: &Interns,
        items: &ItemIndex,
        mb_facts: &MutableBoxProgramFacts,
        use_adt_defs: bool,
    ) -> Self {
        Self::compute_with_mode(
            func,
            interns,
            items,
            mb_facts,
            if use_adt_defs {
                AdtDefSeedMode::Full
            } else {
                AdtDefSeedMode::None
            },
        )
    }

    fn compute_with_mode(
        func: &Func,
        interns: &Interns,
        items: &ItemIndex,
        mb_facts: &MutableBoxProgramFacts,
        seed_mode: AdtDefSeedMode,
    ) -> Self {
        if seed_mode == AdtDefSeedMode::None
            && !func_may_seed_mutable_box(func, interns, items, mb_facts)
        {
            return Self {
                vals: IndexVec::from_elem(false, func.values.len()),
                fields: BTreeMap::new(),
            };
        }
        let types = &interns.types;
        let doms = Dominators::of(func);
        let du = build_defs_and_uses(func);
        let ptr_to_cell = collect_ptr_to_cell(func, &doms);
        let ptr_to_root = collect_ptr_to_root(func, interns, &doms, &ptr_to_cell);
        let incoming = collect_reachable_incoming(func, &doms);
        let use_ref_vals = collect_use_ref_aliases(
            func,
            interns,
            &doms,
            &incoming,
            &mb_facts.returns_mutable_host_box,
        );

        let mut vals: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        let mut fields: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();
        let mut cell_mut: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
        let mut cell_fields: BTreeMap<CellId, BTreeSet<u32>> = BTreeMap::new();

        // Phase 1: Seed direct/interprocedural mutations & values stored into `react::useRef`,
        // then propagate backward along aliasing handles so sibling clones/originals are caught.
        seed_mutated_handles(
            func,
            interns,
            items,
            &doms,
            &du,
            &use_ref_vals,
            mb_facts,
            &mut vals,
            &mut fields,
        );
        let mut prop = MutPropState {
            vals: &mut vals,
            fields: &mut fields,
            cell_mut: &mut cell_mut,
            cell_fields: &mut cell_fields,
        };
        let prop_ctx = MutPropCtx {
            func,
            interns,
            doms: &doms,
            du: &du,
            ptr_to_cell: &ptr_to_cell,
            ptr_to_root: &ptr_to_root,
            incoming: &incoming,
            forwards: &mb_facts.forwards_param_to_return,
        };
        propagate_mutated_backward(&prop_ctx, &mut prop);

        // Phase 2: Add non-mutation mutable-box origins (`useRef`, `returns_mutable_host_box`,
        // entry-param-derived nominal mutable-box ADTs) and propagate forward (may-analysis).
        for (v, &is_ur) in use_ref_vals.iter_enumerated() {
            if is_ur {
                prop.vals[v] = true;
            }
        }
        for (bi, block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) {
                continue;
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    ..
                } = &op.kind
                {
                    if is_direct_rust_call_semantic(semantic) {
                        if let Some(summary) = interns
                            .str(*link_name)
                            .and_then(|s| mb_facts.returns_mutable_host_box.get(s))
                        {
                            match summary {
                                MutableBoxReturnSummary::Whole => prop.vals[res] = true,
                                MutableBoxReturnSummary::Fields(fs) => {
                                    merge_field_set(prop.fields, res, fs);
                                }
                            }
                        }
                    }
                }
            }
        }
        if seed_mode != AdtDefSeedMode::None && !mb_facts.mutable_box_adt_defs.is_empty() {
            let dedicated_defs = &mb_facts.dedicated_mutable_adt_defs;
            let mutated_host_box_defs: BTreeSet<DefinitionId> = mb_facts
                .mutable_box_adt_defs
                .intersection(&mb_facts.host_box_adt_defs)
                .copied()
                .collect();

            if !dedicated_defs.is_empty() {
                for &p in func.params() {
                    seed_value_for_adt_defs(
                        types,
                        func.values[p].ty,
                        p,
                        dedicated_defs,
                        None,
                        &mut prop,
                    );
                }
                for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    for &p in &block.params {
                        seed_value_for_adt_defs(
                            types,
                            func.values[p].ty,
                            p,
                            dedicated_defs,
                            None,
                            &mut prop,
                        );
                    }
                    for op in block.all_ops() {
                        if let Some(res) = op.result {
                            seed_value_for_adt_defs(
                                types,
                                func.values[res].ty,
                                res,
                                dedicated_defs,
                                None,
                                &mut prop,
                            );
                        }
                    }
                }
            }

            if !mutated_host_box_defs.is_empty() {
                let payloads = Some(&mb_facts.mutated_host_box_payloads);
                if seed_mode == AdtDefSeedMode::Full {
                    let unpacked = collect_entry_param_unpacked(
                        func,
                        interns,
                        &doms,
                        &incoming,
                        &mb_facts.forwards_param_to_return,
                    );
                    for (v, &is_unpacked) in unpacked.iter_enumerated() {
                        if is_unpacked {
                            seed_value_for_adt_defs(
                                types,
                                func.values[v].ty,
                                v,
                                &mutated_host_box_defs,
                                payloads,
                                &mut prop,
                            );
                        }
                    }
                }
                for (bi, block) in func.blocks.iter_enumerated() {
                    if !doms.is_reachable(bi) {
                        continue;
                    }
                    for op in block.all_ops() {
                        let Some(res) = op.result else { continue };
                        if is_opaque_host_box_producer(
                            op,
                            func,
                            interns,
                            &mb_facts.forwards_param_to_return,
                        ) {
                            seed_value_for_adt_defs(
                                types,
                                func.values[res].ty,
                                res,
                                &mutated_host_box_defs,
                                payloads,
                                &mut prop,
                            );
                        }
                    }
                }
            }
        }

        propagate_mutable_forward(&prop_ctx, &mut prop);

        Self { vals, fields }
    }

    /// Returns `true` iff a `Callback0..4` op constructs a closure that captures or reads a
    /// mutable or non-`Freeze` `HostBox` (or interior-mutable handle), or whose closure body
    /// cannot be statically resolved.
    pub(super) fn callback_reads_mutable_host_box(
        &self,
        op: &Op,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        let OpKind::Call { args, .. } = &op.kind else {
            return true;
        };
        if args.len() != 1 {
            return true;
        }
        let clos = args[0];
        if self.vals[clos]
            || self.fields.contains_key(&clos)
            || type_contains_interior_mutability(ctx.interns, ctx.func.values[clos].ty, 16)
        {
            return true;
        }
        let Some(cfn) = resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
        else {
            return true;
        };
        ctx.mb_facts.reads_non_freeze_box.contains(&cfn)
            || ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
            || ctx
                .mb_facts
                .reads_host_box_params
                .get(&cfn)
                .is_some_and(|rs| self.closure_arg_reads_mutable(clos, rs, ctx))
    }

    /// Returns `true` iff `op` reads the payload or property of a mutable `HostBox` / `useRef`
    /// handle, reads a `HostBox` with a non-`Freeze` payload (e.g. `Cell`/`RefCell`/`Mutex`/
    /// `Atomic*`/`HostBox`), probes box liveness (`BoxAlive`), or reads a `HostBox` whose handle
    /// is `stable_values[h] == true` and NOT a proven-immutable local `BoxNew`.
    pub(super) fn op_reads_mutable_host_box(&self, op: &Op, ctx: &BoxReadCheckCtx<'_>) -> bool {
        if let OpKind::Intrinsic { name, .. } = &op.kind {
            return is_atomic_load_intrinsic(ctx.interns, *name);
        }
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
            return match intr {
                HostIntrinsic::BoxRef if args.len() >= 2 => {
                    if !box_op_has_freeze_payload(
                        op,
                        ctx.func,
                        ctx.interns,
                        ctx.items,
                        &ctx.mb_facts.non_freeze_boxref_closures,
                        &ctx.mb_facts.reads_non_freeze_box,
                    ) {
                        return true;
                    }
                    if self.is_mutable_or_stable_nonlocal_box(args[0], true, ctx) {
                        return true;
                    }
                    let clos = args[1];
                    resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                        .is_some_and(|cfn| {
                            ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
                                || ctx
                                    .mb_facts
                                    .reads_host_box_params
                                    .get(&cfn)
                                    .is_some_and(|rs| self.closure_arg_reads_mutable(clos, rs, ctx))
                        })
                }
                HostIntrinsic::BoxAlive => true,
                HostIntrinsic::BoxVal => {
                    if !box_op_has_freeze_payload(
                        op,
                        ctx.func,
                        ctx.interns,
                        ctx.items,
                        &ctx.mb_facts.non_freeze_boxref_closures,
                        &ctx.mb_facts.reads_non_freeze_box,
                    ) {
                        return true;
                    }
                    args.first()
                        .is_some_and(|&a0| self.is_mutable_or_stable_nonlocal_box(a0, true, ctx))
                }
                HostIntrinsic::PropGet | HostIntrinsic::SlotGet => args
                    .first()
                    .is_some_and(|&a0| self.is_mutable_or_stable_nonlocal_box(a0, false, ctx)),
                HostIntrinsic::Try => args.first().is_some_and(|&clos| {
                    type_contains_interior_mutability(ctx.interns, ctx.func.values[clos].ty, 16)
                        || resolve_closure_fn_name(ctx.func.values[clos].ty, ctx.interns, ctx.items)
                            .is_some_and(|cfn| {
                                ctx.mb_facts.reads_non_freeze_box.contains(&cfn)
                                    || ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
                                    || ctx.mb_facts.reads_host_box_params.get(&cfn).is_some_and(
                                        |rs| self.closure_arg_reads_mutable(clos, rs, ctx),
                                    )
                            })
                }),
                _ => false,
            };
        }

        if is_verified_primitive_format_call(op, ctx.func, ctx.interns, ctx.mb_facts) {
            return false;
        }

        if let CallSemantic::Standard(std_op) = semantic {
            if std_op_observes_refcount(*std_op) {
                return true;
            }
            if *std_op == StandardOperation::SliceSort
                && args.first().is_some_and(|&a0| {
                    self.vals[a0]
                        || self.fields.contains_key(&a0)
                        || slice_arg_reaches_mutable_or_interior_mut(
                            ctx.interns,
                            ctx.func.values[a0].ty,
                            &ctx.mb_facts.dedicated_mutable_adt_defs,
                        )
                })
            {
                return true;
            }
            for &arg in args {
                let Some(cfn) =
                    resolve_closure_fn_name(ctx.func.values[arg].ty, ctx.interns, ctx.items)
                else {
                    continue;
                };
                if type_contains_interior_mutability(ctx.interns, ctx.func.values[arg].ty, 16)
                    || ctx.mb_facts.reads_non_freeze_box.contains(&cfn)
                    || ctx.mb_facts.reads_mutable_box_anywhere.contains(&cfn)
                    || (is_closure_env_ty(&ctx.interns.types, ctx.func.values[arg].ty)
                        && ctx
                            .mb_facts
                            .reads_host_box_params
                            .get(&cfn)
                            .is_some_and(|rs| self.closure_arg_reads_mutable(arg, rs, ctx)))
                {
                    return true;
                }
            }
            if std_op_is_rc_bookkeeping(*std_op) {
                return false;
            }
        } else if is_direct_rust_call_semantic(semantic)
            && args
                .iter()
                .any(|&a| type_contains_interior_mutability(ctx.interns, ctx.func.values[a].ty, 16))
        {
            return true;
        }

        if is_direct_rust_call_semantic(semantic) {
            match callee {
                RCallee::Direct { link_name, .. } => {
                    let Some(cname) = ctx.interns.str(*link_name) else {
                        return false;
                    };
                    if ctx.mb_facts.reads_non_freeze_box.contains(cname)
                        || ctx.mb_facts.reads_mutable_box_anywhere.contains(cname)
                    {
                        return true;
                    }
                    let Some(rs) = ctx.mb_facts.reads_host_box_params.get(cname) else {
                        return false;
                    };
                    for (&pi, acc) in &rs.box_reads.params {
                        if let Some(&arg) = args.get(pi) {
                            if self.arg_matches_read(arg, acc, true, ctx) {
                                return true;
                            }
                        }
                    }
                    for (&pi, acc) in &rs.prop_reads.params {
                        if let Some(&arg) = args.get(pi) {
                            if self.arg_matches_read(arg, acc, false, ctx) {
                                return true;
                            }
                        }
                    }
                }
                RCallee::Indirect { .. } | RCallee::Virtual { .. } => return true,
                RCallee::Foreign { .. } | RCallee::Runtime { .. } | RCallee::Nop => {}
            }
        }
        false
    }

    fn closure_arg_reads_mutable(
        &self,
        clos: ValueId,
        rs: &HostReadParamSummary,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if let Some(acc) = rs.box_reads.params.get(&0) {
            if self.arg_matches_read(clos, acc, true, ctx) {
                return true;
            }
        }
        if let Some(acc) = rs.prop_reads.params.get(&0) {
            if self.arg_matches_read(clos, acc, false, ctx) {
                return true;
            }
        }
        false
    }

    fn is_mutable_or_stable_nonlocal_box(
        &self,
        v: ValueId,
        check_stable_nonlocal: bool,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if self.vals[v] {
            return true;
        }
        if check_stable_nonlocal
            && ctx.stable_values.is_some_and(|sv| sv[v])
            && !self.is_proven_local_immutable_box_new(ctx.func, ctx.interns, ctx.du, v)
        {
            return true;
        }
        false
    }

    fn arg_matches_read(
        &self,
        arg: ValueId,
        acc: &ParamFieldAccess,
        check_stable_nonlocal: bool,
        ctx: &BoxReadCheckCtx<'_>,
    ) -> bool {
        if self.is_mutable_or_stable_nonlocal_box(arg, check_stable_nonlocal, ctx) {
            return true;
        }
        if self
            .fields
            .get(&arg)
            .is_some_and(|mfs| acc.matches_fields(mfs))
        {
            return true;
        }
        if let Some(agg_fields) = peel_to_local_aggregate(ctx.func, ctx.du, arg) {
            return match acc {
                ParamFieldAccess::Whole => agg_fields.iter().any(|&fv| {
                    self.is_mutable_or_stable_nonlocal_box(fv, check_stable_nonlocal, ctx)
                        || self.fields.contains_key(&fv)
                }),
                ParamFieldAccess::Fields(fs) => fs.iter().any(|&fi| {
                    agg_fields.get(fi as usize).is_some_and(|&fv| {
                        self.is_mutable_or_stable_nonlocal_box(fv, check_stable_nonlocal, ctx)
                            || self.fields.contains_key(&fv)
                    })
                }),
            };
        }
        false
    }

    fn is_proven_local_immutable_box_new(
        &self,
        func: &Func,
        interns: &Interns,
        du: &DefsAndUses,
        mut v: ValueId,
    ) -> bool {
        let types = &interns.types;
        for _ in 0..8 {
            if self.vals[v] {
                return false;
            }
            let Some((bi, oi)) = du.defs[v] else {
                return false;
            };
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
                OpKind::Aggregate { fields, .. } => {
                    let Some((fi, _)) = single_non_zst_field(types, func.values[v].ty) else {
                        return false;
                    };
                    let Some(&fv) = fields.get(fi as usize) else {
                        return false;
                    };
                    v = fv;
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
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::BoxNew) if args.len() == 1 => return true,
                    Some(intr) if is_handle_passthrough_intrinsic(intr) && args.len() == 1 => {
                        v = args[0];
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }
}

fn func_may_seed_mutable_box(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    mb_facts: &MutableBoxProgramFacts,
) -> bool {
    let has_mutators = !mb_facts.mutates_host_box_params.is_empty();
    let has_returns = !mb_facts.returns_mutable_host_box.is_empty();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate { .. } if has_mutators => {
                    if let Some(res) = op.result {
                        if let Some(cfn) =
                            resolve_env_closure_fn_name(func.values[res].ty, interns, items)
                        {
                            if mb_facts.mutates_host_box_params.contains_key(&cfn) {
                                return true;
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if op.result.is_some() && is_direct_use_ref_call(op, interns) {
                        return true;
                    }
                    if is_inlined_box_mut_err_call(callee, interns) {
                        return true;
                    }
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop => return true,
                            HostIntrinsic::BoxNew if args.len() >= 2 => return true,
                            _ if has_mutators => {
                                for spec in host_closure_arg_specs(intr, args.len()) {
                                    if let Some(&clos) = args.get(spec.arg_idx) {
                                        if let Some(cfn) = resolve_closure_fn_name(
                                            func.values[clos].ty,
                                            interns,
                                            items,
                                        ) {
                                            if mb_facts.mutates_host_box_params.contains_key(&cfn) {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else if is_direct_rust_call_semantic(semantic) {
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(sym) = interns.str(*link_name) {
                                if (has_mutators
                                    && mb_facts.mutates_host_box_params.contains_key(sym))
                                    || (has_returns
                                        && op.result.is_some()
                                        && mb_facts.returns_mutable_host_box.contains_key(sym))
                                {
                                    return true;
                                }
                            }
                        }
                        if has_mutators && matches!(semantic, CallSemantic::Standard(_)) {
                            for &arg in args {
                                if is_closure_env_ty(&interns.types, func.values[arg].ty) {
                                    if let Some(cfn) =
                                        resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                    {
                                        if mb_facts.mutates_host_box_params.contains_key(&cfn) {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal phase-1 mutation seeding helper"
)]
fn seed_mutated_handles(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    doms: &Dominators,
    du: &DefsAndUses,
    use_ref_vals: &IndexVec<ValueId, bool>,
    mb_facts: &MutableBoxProgramFacts,
    vals: &mut IndexVec<ValueId, bool>,
    fields: &mut BTreeMap<ValueId, BTreeSet<u32>>,
) {
    let types = &interns.types;
    for (bi, block) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Aggregate {
                    fields: agg_fields, ..
                } => {
                    if let Some(res) = op.result {
                        if let Some(cfn) =
                            resolve_env_closure_fn_name(func.values[res].ty, interns, items)
                        {
                            if let Some(acc) = mb_facts
                                .mutates_host_box_params
                                .get(&cfn)
                                .and_then(|ms| ms.params.get(&0))
                            {
                                match acc {
                                    ParamFieldAccess::Whole => {
                                        for &fv in agg_fields {
                                            if type_may_contain_host_handle(
                                                types,
                                                func.values[fv].ty,
                                                6,
                                            ) {
                                                vals[fv] = true;
                                            }
                                        }
                                    }
                                    ParamFieldAccess::Fields(fs) => {
                                        for &fi in fs {
                                            if let Some(&fv) = agg_fields.get(fi as usize) {
                                                vals[fv] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if is_inlined_box_mut_err_call(callee, interns) {
                        if let Some(&a0) = args.first() {
                            vals[a0] = true;
                        }
                    } else if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop => {
                                if let Some(&a0) = args.first() {
                                    vals[a0] = true;
                                }
                                if intr == HostIntrinsic::BoxMut {
                                    if let Some(&clos) = args.get(1) {
                                        if let Some(cfn) = resolve_closure_fn_name(
                                            func.values[clos].ty,
                                            interns,
                                            items,
                                        ) {
                                            if let Some(acc) = mb_facts
                                                .mutates_host_box_params
                                                .get(&cfn)
                                                .and_then(|ms| ms.params.get(&0))
                                            {
                                                mark_arg_mutable(
                                                    clos, acc, func, interns, du, vals, fields,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            HostIntrinsic::BoxNew if args.len() >= 2 => {
                                vals[args[1]] = true;
                            }
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet if args.len() >= 3 => {
                                if use_ref_vals[args[0]] {
                                    vals[args[2]] = true;
                                }
                            }
                            _ => {
                                for spec in host_closure_arg_specs(intr, args.len()) {
                                    if let Some(&clos) = args.get(spec.arg_idx) {
                                        if let Some(cfn) = resolve_closure_fn_name(
                                            func.values[clos].ty,
                                            interns,
                                            items,
                                        ) {
                                            if let Some(acc) = mb_facts
                                                .mutates_host_box_params
                                                .get(&cfn)
                                                .and_then(|ms| ms.params.get(&0))
                                            {
                                                mark_arg_mutable(
                                                    clos, acc, func, interns, du, vals, fields,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if is_direct_rust_call_semantic(semantic) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(ms) = interns
                                    .str(*link_name)
                                    .and_then(|s| mb_facts.mutates_host_box_params.get(s))
                                {
                                    for (&pi, acc) in &ms.params {
                                        if let Some(&a) = args.get(pi) {
                                            mark_arg_mutable(
                                                a, acc, func, interns, du, vals, fields,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if matches!(semantic, CallSemantic::Standard(_)) {
                            for &arg in args {
                                if !is_closure_env_ty(&interns.types, func.values[arg].ty) {
                                    continue;
                                }
                                if let Some(cfn) =
                                    resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                {
                                    if let Some(acc) = mb_facts
                                        .mutates_host_box_params
                                        .get(&cfn)
                                        .and_then(|ms| ms.params.get(&0))
                                    {
                                        mark_arg_mutable(arg, acc, func, interns, du, vals, fields);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

struct MutPropCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    doms: &'a Dominators,
    du: &'a DefsAndUses,
    ptr_to_cell: &'a BTreeMap<ValueId, CellId>,
    ptr_to_root: &'a BTreeMap<ValueId, ValueId>,
    incoming: &'a IndexVec<ValueId, Vec<ValueId>>,
    forwards: &'a BTreeMap<JsName, ParamAccessSummary>,
}

struct MutPropState<'a> {
    vals: &'a mut IndexVec<ValueId, bool>,
    fields: &'a mut BTreeMap<ValueId, BTreeSet<u32>>,
    cell_mut: &'a mut IndexVec<CellId, bool>,
    cell_fields: &'a mut BTreeMap<CellId, BTreeSet<u32>>,
}

fn propagate_mutated_backward(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>) {
    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in ctx.func.blocks.iter_enumerated() {
            if !ctx.doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    if st.vals[p] {
                        for &arg in &ctx.incoming[p] {
                            if !st.vals[arg] {
                                st.vals[arg] = true;
                                changed = true;
                            }
                        }
                    }
                    if let Some(pfs) = st.fields.get(&p).cloned() {
                        for &arg in &ctx.incoming[p] {
                            if merge_field_set(st.fields, arg, &pfs) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                if step_backward_op(ctx, st, op) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn step_backward_op(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let mut changed = false;
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            if st.cell_mut[*cell] && !st.vals[*v] {
                st.vals[*v] = true;
                changed = true;
            }
            if let Some(cfs) = st.cell_fields.get(cell).cloned() {
                if merge_field_set(st.fields, *v, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if let Some(&c) = ctx.ptr_to_cell.get(ptr) {
                if st.cell_mut[c] && !st.vals[*v] {
                    st.vals[*v] = true;
                    changed = true;
                }
                if let Some(cfs) = st.cell_fields.get(&c).cloned() {
                    if merge_field_set(st.fields, *v, &cfs) {
                        changed = true;
                    }
                }
            }
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            let base_mut = st.vals[*base]
                || (variant.is_none()
                    && st.fields.get(base).is_some_and(|bfs| bfs.contains(field)));
            if base_mut && !st.vals[*v] {
                st.vals[*v] = true;
                changed = true;
            }
        }
        _ => {}
    }
    let Some(res) = op.result else {
        return changed;
    };
    if st.vals[res] && step_backward_whole_val(ctx, st, op, res) {
        changed = true;
    }
    if let Some(rfs) = st.fields.get(&res).cloned() {
        if step_backward_fields(ctx, st, op, res, &rfs) {
            changed = true;
        }
    }
    changed
}

fn step_backward_whole_val(
    ctx: &MutPropCtx<'_>,
    st: &mut MutPropState<'_>,
    op: &Op,
    res: ValueId,
) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = false;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if !st.vals[*s] {
                st.vals[*s] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => {
            if let Some(fi) = first_multi_field_proj(types, func.values[*s].ty, path) {
                if st.fields.entry(*s).or_default().insert(fi) {
                    changed = true;
                }
            } else if !st.vals[*s] {
                st.vals[*s] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => {
            if let Some(fi) = first_multi_field_proj(types, func.cells[*c].ty, path) {
                if st.cell_fields.entry(*c).or_default().insert(fi) {
                    changed = true;
                }
            } else if !st.cell_mut[*c] {
                st.cell_mut[*c] = true;
                changed = true;
            }
        }
        OpKind::CellLoad(c) => {
            if !st.cell_mut[*c] {
                st.cell_mut[*c] = true;
                changed = true;
            }
        }
        OpKind::Aggregate {
            fields: agg_fields, ..
        } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if !st.vals[fv] {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            } else if is_enum_adt(types, func.values[res].ty) {
                for &fv in agg_fields {
                    if !types.is_zst(func.values[fv].ty)
                        && type_may_contain_host_handle(types, func.values[fv].ty, 6)
                        && !st.vals[fv]
                    {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if variant.is_none()
                && single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    != Some(*field)
            {
                if st.fields.entry(*base).or_default().insert(*field) {
                    changed = true;
                }
            } else if !st.vals[*base] {
                st.vals[*base] = true;
                changed = true;
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(ctx.interns, *name) => {
            if let Some(&a0) = args.first() {
                if !st.vals[a0] {
                    st.vals[a0] = true;
                    changed = true;
                }
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
                if is_handle_passthrough_intrinsic(intr) && args.len() == 1 && !st.vals[args[0]] {
                    st.vals[args[0]] = true;
                    changed = true;
                }
            } else if is_direct_rust_call_semantic(semantic) {
                if let RCallee::Direct { link_name, .. } = callee {
                    if is_host_handle_or_wrapper(types, func.values[res].ty) {
                        if let Some(summary) = ctx
                            .interns
                            .str(*link_name)
                            .and_then(|s| ctx.forwards.get(s))
                        {
                            for (&pi, acc) in &summary.params {
                                if let Some(&a) = args.get(pi) {
                                    match acc {
                                        ParamFieldAccess::Whole => {
                                            if !st.vals[a] {
                                                st.vals[a] = true;
                                                changed = true;
                                            }
                                        }
                                        ParamFieldAccess::Fields(fs) => {
                                            if merge_field_set(st.fields, a, fs) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    changed
}

fn step_backward_fields(
    ctx: &MutPropCtx<'_>,
    st: &mut MutPropState<'_>,
    op: &Op,
    res: ValueId,
    rfs: &BTreeSet<u32>,
) -> bool {
    let mut changed = false;
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if merge_field_set(st.fields, *s, rfs) {
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } if path.is_empty() => {
            if merge_field_set(st.fields, *s, rfs) {
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } if path.is_empty() => {
            if merge_cell_field_set(st.cell_fields, *c, rfs) {
                changed = true;
            }
        }
        OpKind::CellLoad(c) => {
            if merge_cell_field_set(st.cell_fields, *c, rfs) {
                changed = true;
            }
        }
        OpKind::Aggregate {
            variant: 0,
            fields: agg_fields,
            ..
        } if !is_enum_adt(&ctx.interns.types, ctx.func.values[res].ty) => {
            for &fi in rfs {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if !st.vals[fv] {
                        st.vals[fv] = true;
                        changed = true;
                    }
                }
            }
        }
        _ => {}
    }
    changed
}

fn propagate_mutable_forward(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>) {
    for _ in 0..16 {
        let mut changed = false;
        for (bi, block) in ctx.func.blocks.iter_enumerated() {
            if !ctx.doms.is_reachable(bi) {
                continue;
            }
            if bi != RBlockId(0) {
                for &p in &block.params {
                    for &arg in &ctx.incoming[p] {
                        if st.vals[arg] && !st.vals[p] {
                            st.vals[p] = true;
                            changed = true;
                        }
                        if let Some(afs) = st.fields.get(&arg).cloned() {
                            if merge_field_set(st.fields, p, &afs) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                if step_forward_op(ctx, st, op) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn step_forward_side_effects(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = false;
    match &op.kind {
        OpKind::CellStore { cell, v } => {
            if st.vals[*v] && !st.cell_mut[*cell] {
                st.cell_mut[*cell] = true;
                changed = true;
            }
            if let Some(vfs) = st.fields.get(v).cloned() {
                if merge_cell_field_set(st.cell_fields, *cell, &vfs) {
                    changed = true;
                }
            }
        }
        OpKind::StoreThrough { ptr, v } => {
            if let Some(&c) = ctx.ptr_to_cell.get(ptr) {
                if st.vals[*v] && !st.cell_mut[c] {
                    st.cell_mut[c] = true;
                    changed = true;
                }
                if let Some(vfs) = st.fields.get(v).cloned() {
                    if merge_cell_field_set(st.cell_fields, c, &vfs) {
                        changed = true;
                    }
                }
            } else if st.vals[*v] || st.fields.contains_key(v) {
                if !st.vals[*ptr] {
                    st.vals[*ptr] = true;
                    changed = true;
                }
                if let Some(&root) = ctx.ptr_to_root.get(ptr) {
                    if !st.vals[root] {
                        st.vals[root] = true;
                        changed = true;
                    }
                }
            }
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            if st.vals[*v] || st.fields.contains_key(v) {
                if single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                    == Some(*field)
                    || variant.is_some()
                {
                    if !st.vals[*base] {
                        st.vals[*base] = true;
                        changed = true;
                    }
                } else if st.fields.entry(*base).or_default().insert(*field) {
                    changed = true;
                }
            }
        }
        OpKind::Intrinsic { name, args, .. } => {
            if let Some((src_v, dst_ptr)) = intrinsic_mem_write_src_dst(ctx.interns, *name, args) {
                if let Some(&c) = ctx.ptr_to_cell.get(&dst_ptr) {
                    if st.vals[src_v] && !st.cell_mut[c] {
                        st.cell_mut[c] = true;
                        changed = true;
                    }
                    if let Some(vfs) = st.fields.get(&src_v).cloned() {
                        if merge_cell_field_set(st.cell_fields, c, &vfs) {
                            changed = true;
                        }
                    }
                } else if st.vals[src_v] || st.fields.contains_key(&src_v) {
                    if !st.vals[dst_ptr] {
                        st.vals[dst_ptr] = true;
                        changed = true;
                    }
                    if let Some(&root) = ctx.ptr_to_root.get(&dst_ptr) {
                        if !st.vals[root] {
                            st.vals[root] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        OpKind::NativeVec(nv) => {
            use mires_jir_ssa::repr::NativeVecAction as A;
            let dst_and_elem = match nv.action {
                A::Push { vec, elem } | A::PushMut { vec, elem } => Some((vec, elem)),
                A::ExtendFromSlice { vec, slice } => Some((vec, slice)),
                A::Append { dst, src } => Some((dst, src)),
                A::Insert { vec, elem, .. } => Some((vec, elem)),
                _ => None,
            };
            if let Some((dst, elem)) = dst_and_elem {
                if st.vals[elem] || st.fields.contains_key(&elem) {
                    if let Some(&c) = ctx.ptr_to_cell.get(&dst) {
                        if !st.cell_mut[c] {
                            st.cell_mut[c] = true;
                            changed = true;
                        }
                    } else {
                        if !st.vals[dst] {
                            st.vals[dst] = true;
                            changed = true;
                        }
                        if let Some(&root) = ctx.ptr_to_root.get(&dst) {
                            if !st.vals[root] {
                                st.vals[root] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        OpKind::SoaVec(soa) => {
            use mires_jir_ssa::repr::SoaVecAction as A;
            let dst_and_elem = match soa.action {
                A::Push { vec, elem }
                | A::PushMut { vec, elem }
                | A::Resize { vec, val: elem, .. } => Some((vec, elem)),
                A::PtrCopy { src, dst, .. } => Some((dst, src)),
                _ => None,
            };
            if let Some((dst, elem)) = dst_and_elem {
                if st.vals[elem] || st.fields.contains_key(&elem) {
                    if let Some(&c) = ctx.ptr_to_cell.get(&dst) {
                        if !st.cell_mut[c] {
                            st.cell_mut[c] = true;
                            changed = true;
                        }
                    } else {
                        if !st.vals[dst] {
                            st.vals[dst] = true;
                            changed = true;
                        }
                        if let Some(&root) = ctx.ptr_to_root.get(&dst) {
                            if !st.vals[root] {
                                st.vals[root] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        OpKind::Call { args, semantic, .. } => {
            if args.len() >= 3
                && matches!(
                    call_host_intrinsic(op, ctx.interns),
                    Some(HostIntrinsic::PropSet | HostIntrinsic::SlotSet)
                )
                && st.vals[args[0]]
                && !st.vals[args[2]]
            {
                st.vals[args[2]] = true;
                changed = true;
            } else if let CallSemantic::Standard(std_op) = semantic {
                let stored_mut = match std_op {
                    StandardOperation::VecPush
                    | StandardOperation::VecPushMut
                    | StandardOperation::NativeVecPush
                    | StandardOperation::NativeVecPushMut
                    | StandardOperation::VecExtendFromSlice
                    | StandardOperation::VecExtendFromVec
                    | StandardOperation::VecAppend => args
                        .get(1)
                        .is_some_and(|&v| st.vals[v] || st.fields.contains_key(&v)),
                    StandardOperation::VecInsert => args
                        .get(2)
                        .is_some_and(|&v| st.vals[v] || st.fields.contains_key(&v)),
                    StandardOperation::BTreeMapInsert => args.get(1..3).is_some_and(|kv| {
                        kv.iter().any(|&v| st.vals[v] || st.fields.contains_key(&v))
                    }),
                    _ => false,
                };
                if stored_mut {
                    if let Some(&dst) = args.first() {
                        if let Some(&c) = ctx.ptr_to_cell.get(&dst) {
                            if !st.cell_mut[c] {
                                st.cell_mut[c] = true;
                                changed = true;
                            }
                        } else {
                            if !st.vals[dst] {
                                st.vals[dst] = true;
                                changed = true;
                            }
                            if let Some(&root) = ctx.ptr_to_root.get(&dst) {
                                if !st.vals[root] {
                                    st.vals[root] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    changed
}

fn forward_arg_taint(
    arg: ValueId,
    acc: &ParamFieldAccess,
    res: ValueId,
    ctx: &MutPropCtx<'_>,
    st: &mut MutPropState<'_>,
) -> bool {
    let mut changed = false;
    let types = &ctx.interns.types;
    let func = ctx.func;
    match acc {
        ParamFieldAccess::Whole => {
            if st.vals[arg] {
                if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(afs) = st.fields.get(&arg).cloned() {
                if single_non_zst_field(types, func.values[res].ty).is_none()
                    && func.values[res].ty == func.values[arg].ty
                {
                    if merge_field_set(st.fields, res, &afs) {
                        changed = true;
                    }
                } else if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            }
        }
        ParamFieldAccess::Fields(fs) => {
            let matched = if let Some(agg_fields) = peel_to_local_aggregate(func, ctx.du, arg) {
                fs.iter().any(|&fi| {
                    agg_fields
                        .get(fi as usize)
                        .is_some_and(|&fv| st.vals[fv] || st.fields.contains_key(&fv))
                })
            } else {
                st.vals[arg]
                    || st
                        .fields
                        .get(&arg)
                        .is_some_and(|afs| fs.iter().any(|f| afs.contains(f)))
            };
            if matched && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
    }
    changed
}

fn step_forward_op(ctx: &MutPropCtx<'_>, st: &mut MutPropState<'_>, op: &Op) -> bool {
    let types = &ctx.interns.types;
    let func = ctx.func;
    let mut changed = step_forward_side_effects(ctx, st, op);
    let Some(res) = op.result else {
        return changed;
    };
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } | OpKind::Deref(s) => {
            if st.vals[*s] && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
            if let Some(sfs) = st.fields.get(s).cloned() {
                if merge_field_set(st.fields, res, &sfs) {
                    changed = true;
                }
            }
        }
        OpKind::Repeat { v: s, .. }
        | OpKind::SliceView { ptr: s, .. }
        | OpKind::Binary {
            op: BinaryOp::Offset,
            l: s,
            ..
        } => {
            if (st.vals[*s] || st.fields.contains_key(s)) && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::BorrowView {
            root: Root::Value(s),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Value(s),
            path,
            ..
        } => {
            if st.vals[*s] {
                if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(fi) = first_multi_field_proj(types, func.values[*s].ty, path) {
                if st.fields.get(s).is_some_and(|sfs| sfs.contains(&fi)) && !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(sfs) = st.fields.get(s).cloned() {
                if merge_field_set(st.fields, res, &sfs) {
                    changed = true;
                }
            }
        }
        OpKind::BorrowView {
            root: Root::Cell(c),
            path,
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            path,
            ..
        } => {
            if st.cell_mut[*c] {
                if !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(fi) = first_multi_field_proj(types, func.cells[*c].ty, path) {
                if st.cell_fields.get(c).is_some_and(|cfs| cfs.contains(&fi)) && !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if let Some(cfs) = st.cell_fields.get(c).cloned() {
                if merge_field_set(st.fields, res, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::CellLoad(c) => {
            if st.cell_mut[*c] && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
            if let Some(cfs) = st.cell_fields.get(c).cloned() {
                if merge_field_set(st.fields, res, &cfs) {
                    changed = true;
                }
            }
        }
        OpKind::Aggregate {
            variant,
            fields: agg_fields,
            ..
        } => {
            if let Some((fi, _)) = single_non_zst_field(types, func.values[res].ty) {
                if let Some(&fv) = agg_fields.get(fi as usize) {
                    if st.vals[fv] && !st.vals[res] {
                        st.vals[res] = true;
                        changed = true;
                    }
                    if let Some(ffs) = st.fields.get(&fv).cloned() {
                        if merge_field_set(st.fields, res, &ffs) {
                            changed = true;
                        }
                    }
                }
            } else if *variant == 0
                && !is_enum_adt(types, func.values[res].ty)
                && !matches!(
                    types
                        .get(types.peeled(func.values[res].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                )
            {
                let mut mut_idx = BTreeSet::new();
                for (i, &fv) in agg_fields.iter().enumerate() {
                    if st.vals[fv] || st.fields.contains_key(&fv) {
                        mut_idx.insert(i as u32);
                    }
                }
                if merge_field_set(st.fields, res, &mut_idx) {
                    changed = true;
                }
            } else if agg_fields
                .iter()
                .any(|&fv| st.vals[fv] || st.fields.contains_key(&fv))
                && !st.vals[res]
            {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            let is_mut = st.vals[*base]
                || if variant.is_none() {
                    st.fields.get(base).is_some_and(|bfs| bfs.contains(field))
                } else {
                    st.fields.get(base).is_some_and(|bfs| !bfs.is_empty())
                };
            if is_mut && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Intrinsic { name, args, .. } if is_copy_like_rust_intrinsic(ctx.interns, *name) => {
            if args.first().is_some_and(|&a0| st.vals[a0]) && !st.vals[res] {
                st.vals[res] = true;
                changed = true;
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let Some(intr) = call_host_intrinsic(op, ctx.interns) {
                let next_mut = if (is_handle_passthrough_intrinsic(intr) && args.len() == 1)
                    || (matches!(intr, HostIntrinsic::PropGet | HostIntrinsic::SlotGet)
                        && args.len() == 2)
                {
                    st.vals[args[0]]
                } else {
                    false
                };
                if next_mut && !st.vals[res] {
                    st.vals[res] = true;
                    changed = true;
                }
            } else if matches!(semantic, CallSemantic::RawParts)
                && matches!(callee, RCallee::Runtime { sysroot: true, .. })
            {
                if let Some(&a0) = args.first() {
                    if forward_arg_taint(a0, &ParamFieldAccess::Whole, res, ctx, st) {
                        changed = true;
                    }
                }
            } else if let (
                CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::RawParts,
                RCallee::Direct { link_name, .. },
            ) = (semantic, callee)
            {
                if let Some(summary) = ctx
                    .interns
                    .str(*link_name)
                    .and_then(|s| ctx.forwards.get(s))
                {
                    for (&pi, acc) in &summary.params {
                        if let Some(&a) = args.get(pi) {
                            if forward_arg_taint(a, acc, res, ctx, st) {
                                changed = true;
                            }
                        }
                    }
                } else if let CallSemantic::Standard(std_op) = semantic {
                    if std_op_forwards_arg0(*std_op) {
                        if let Some(&a0) = args.first() {
                            if forward_arg_taint(a0, &ParamFieldAccess::Whole, res, ctx, st) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        OpKind::NativeVec(nv) if std_op_forwards_arg0(nv.action.std_op()) => {
            let mut buf = [ValueId(0); 3];
            if let Some(&a0) = nv.action.args_buf(&mut buf).first() {
                if forward_arg_taint(a0, &ParamFieldAccess::Whole, res, ctx, st) {
                    changed = true;
                }
            }
        }
        OpKind::SoaVec(soa) if soa_vec_forwards_arg0(&soa.action) => {
            let mut buf = [ValueId(0); 3];
            if let Some(&a0) = soa.action.args_buf(&mut buf).first() {
                if forward_arg_taint(a0, &ParamFieldAccess::Whole, res, ctx, st) {
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}
