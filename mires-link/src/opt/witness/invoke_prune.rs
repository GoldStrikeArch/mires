//! Independent whole-program verification for `prune_invoke` (`RTerm::Invoke` -> `RTerm::Goto`).
//!
//! Intentionally avoids calling any solver or classifier from `opt::prune_invoke` so that a bug
//! in `prune_invoke` cannot certify itself during witness verification.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use mires_jsast::host::HostOperation;
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::index_vec::{Idx, IndexVec};

use crate::analysis::effects::classify_pure_js_string_op;
use crate::analysis::refs::{self, RefScan};
use crate::item::{AllocatorProvider, ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{
    Carrier, CellId, Func, Op, OpKind, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DropGlue, HostPayload, ItemId,
    StandardOperation, UnaryOp, VtableMethod,
};
use crate::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};
use crate::rt_helper::{is_non_throwing_sysroot_member, ShimHelper};

use super::{current_witness_fault, WitnessFailure};

/// Reason an `RTerm::Invoke` terminator was lowered to `RTerm::Goto`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InvokePruneReason {
    NoopUnwindChain,
    ProtectedOpCannotThrow,
}

/// One pre-DCE `RTerm::Invoke` block pruned by `prune_invoke`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct InvokePrunedSite {
    pub block: RBlockId,
    pub reason: InvokePruneReason,
}

fn is_invoke_prune_fault_injected() -> bool {
    current_witness_fault().is_some_and(|fault| fault.prune_invoke)
}

/// Reusable whole-program context for independent `prune_invoke` witness verification.
pub(crate) struct InvokeCheckProgram<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    fault_injected: bool,
    solved: OnceLock<SolvedThrowVerifier<'a>>,
}

impl<'a, F: Borrow<Func> + Sync> InvokeCheckProgram<'a, F> {
    pub(crate) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        Self {
            table,
            pre_funcs,
            live,
            extra_roots,
            fault_injected: is_invoke_prune_fault_injected(),
            solved: OnceLock::new(),
        }
    }

    pub(crate) fn prepare_for_sites<'b>(
        &self,
        sites: impl IntoIterator<Item = (&'b Func, &'b Interns, &'b [InvokePrunedSite])>,
    ) {
        if self.fault_injected || is_invoke_prune_fault_injected() {
            return;
        }
        if sites.into_iter().any(|(_, _, func_sites)| {
            func_sites
                .iter()
                .any(|s| s.reason == InvokePruneReason::ProtectedOpCannotThrow)
        }) {
            let _ = self.solved();
        }
    }

    fn solved(&self) -> &SolvedThrowVerifier<'a> {
        self.solved.get_or_init(|| {
            SolvedThrowVerifier::solve(self.table, self.pre_funcs, self.live, self.extra_roots)
        })
    }
}

/// Type-erased verifier interface for [`InvokeCheckProgram`] so [`crate::opt::tx::WitnessProof`]
/// does not need to parameterize over the caller's function container type `F`.
pub(crate) trait InvokePruneVerifier: Sync {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure>;
}

impl<F: Borrow<Func> + Sync> InvokePruneVerifier for InvokeCheckProgram<'_, F> {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure> {
        check_invoke_pruning_with_program(self, pre_func, interns, pruned_sites)
    }
}

/// Verifies `pruned_sites` against `pre_func` using independent [`InvokeCheckProgram`] facts.
pub(crate) fn check_invoke_pruning_with_program<F: Borrow<Func> + Sync>(
    program: &InvokeCheckProgram<'_, F>,
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
) -> Result<(), WitnessFailure> {
    if program.fault_injected || is_invoke_prune_fault_injected() {
        return Err(WitnessFailure::InvokePrune(
            "injected prune-invoke witness fault".to_owned(),
        ));
    }
    if pruned_sites.is_empty() {
        return Err(WitnessFailure::InvokePrune(
            "no invoke pruning sites recorded".to_owned(),
        ));
    }
    for site in pruned_sites {
        let block = pre_func.blocks.get(site.block).ok_or_else(|| {
            WitnessFailure::InvokePrune(format!("pruned block bb{} does not exist", site.block.0))
        })?;
        let RTerm::Invoke { unwind, .. } = &block.term else {
            return Err(WitnessFailure::InvokePrune(format!(
                "pruned block bb{} did not terminate in RTerm::Invoke",
                site.block.0
            )));
        };
        match site.reason {
            InvokePruneReason::NoopUnwindChain => {
                verify_noop_unwind_chain(pre_func, interns, unwind.block, program.pre_funcs)
                    .map_err(WitnessFailure::InvokePrune)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                let verifier = program.solved();
                for op in block.all_ops() {
                    if verifier.op_may_throw(pre_func, op, interns) {
                        return Err(WitnessFailure::InvokePrune(format!(
                            "pruned block bb{} contains an op that may throw",
                            site.block.0
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Convenience wrapper for verifying `prune_invoke` sites in unit tests.
#[cfg(test)]
pub(crate) fn check_invoke_pruning<F: Borrow<Func> + Sync>(
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<(), WitnessFailure> {
    let program = InvokeCheckProgram::new(table, pre_funcs, live, extra_roots);
    check_invoke_pruning_with_program(&program, pre_func, interns, pruned_sites)
}

// ---------------------------------------------------------------------------
// Independent local op throw classification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct VerifFnId(u32);

impl Idx for VerifFnId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("verified function count exceeds u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum DepKey {
    Func(VerifFnId),
    DynamicDrop,
    Virtual(u32),
    Indirect(TypeId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LocalOpThrow<'a> {
    Never,
    Always,
    Direct(&'a str),
    Foreign(&'a str),
    DynamicDrop,
    Virtual(u32),
    Indirect(TypeId),
}

fn host_payload_is_non_throwing(payload: &HostPayload, interns: &Interns) -> bool {
    match payload {
        HostPayload::Map { marker } => interns
            .str(*marker)
            .and_then(MapIntrinsic::from_marker)
            .is_some_and(|intrinsic| match intrinsic {
                MapIntrinsic::New
                | MapIntrinsic::Len
                | MapIntrinsic::Clear
                | MapIntrinsic::Has
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::TryGet
                | MapIntrinsic::TryGetMut
                | MapIntrinsic::Keys
                | MapIntrinsic::Values => true,
            }),
        HostPayload::Marker {
            section, helpers, ..
        } => {
            if !helpers.is_empty() {
                return false;
            }
            let Some(intrinsic) = interns.str(*section).and_then(HostIntrinsic::from_section)
            else {
                return false;
            };
            if intrinsic.is_map() {
                return false;
            }
            matches!(
                intrinsic,
                HostIntrinsic::ArrLit
                    | HostIntrinsic::RawToJs
                    | HostIntrinsic::RawFromJs
                    | HostIntrinsic::OpaqueToJs
                    | HostIntrinsic::OpaqueFromJs
                    | HostIntrinsic::SameCaptureIdentity
                    | HostIntrinsic::NoMemo
            ) || HostOperation::from_marker(intrinsic.marker_name())
                .is_some_and(|op| !op.may_throw())
        }
        _ => false,
    }
}

fn is_fmt_kernel_infallible_call(
    func: &Func,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
) -> bool {
    let has_fmt_carrier = |v: ValueId| {
        func.values
            .get(v)
            .is_some_and(|def| def.carrier == Carrier::FmtKernel)
    };
    match std_op {
        StandardOperation::FormatArgsToString => {
            args.len() == 1 && args.first().copied().is_some_and(has_fmt_carrier)
        }
        StandardOperation::StringFmtWriteFmt => {
            args.len() == 2 && args.get(1).copied().is_some_and(has_fmt_carrier)
        }
        StandardOperation::FormatArgsNew
        | StandardOperation::FormatArgumentNewDisplay
        | StandardOperation::FormatArgumentNewLowerHex
        | StandardOperation::FormatArgumentNewUpperHex => op.result.is_some_and(has_fmt_carrier),
        _ => false,
    }
}

fn classify_intrinsic_no_fallback<'a>(
    func: &Func,
    name: StrId,
    args: &[ValueId],
    interns: &'a Interns,
) -> LocalOpThrow<'a> {
    let Some(sym) = interns.str(name) else {
        return LocalOpThrow::Always;
    };
    match sym {
        "catch_unwind" => LocalOpThrow::Always,
        "const_eval_select" => {
            let Some(&runtime_arg) = args.get(2) else {
                return LocalOpThrow::Always;
            };
            let Some(vdef) = func.values.get(runtime_arg) else {
                return LocalOpThrow::Always;
            };
            let peeled = interns.types.peeled(vdef.ty);
            let Some(TypeKind::FnDef {
                instance: Some(instance),
                ..
            }) = interns.types.get(peeled).map(|d| &d.kind)
            else {
                return LocalOpThrow::Always;
            };
            let Some(target) = interns.str(instance.link_name) else {
                return LocalOpThrow::Always;
            };
            if crate::lower::js::host::is_marker_name(target) {
                LocalOpThrow::Always
            } else {
                LocalOpThrow::Direct(target)
            }
        }
        _ => LocalOpThrow::Never,
    }
}

fn classify_local_op<'a>(
    func: &Func,
    op: &Op,
    interns: &'a Interns,
    has_unwinding_panic: bool,
) -> LocalOpThrow<'a> {
    if !op.kind.effects().may_unwind() {
        return LocalOpThrow::Never;
    }
    match &op.kind {
        OpKind::Host { payload, .. } => {
            if host_payload_is_non_throwing(payload, interns) {
                LocalOpThrow::Never
            } else {
                LocalOpThrow::Always
            }
        }
        OpKind::Intrinsic {
            fallback: Some(target),
            ..
        } => match interns.str(target.link_name) {
            Some(name) => LocalOpThrow::Direct(name),
            None => LocalOpThrow::Always,
        },
        OpKind::Intrinsic {
            name,
            fallback: None,
            args,
            ..
        } => classify_intrinsic_no_fallback(func, *name, args, interns),
        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => LocalOpThrow::Never,
            DropGlue::Direct(target) => match interns.str(target.link_name) {
                Some(name) => LocalOpThrow::Direct(name),
                None => LocalOpThrow::Always,
            },
            DropGlue::Dynamic => LocalOpThrow::DynamicDrop,
        },
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let CallSemantic::Host(payload) = semantic {
                return if host_payload_is_non_throwing(payload, interns)
                    || classify_pure_js_string_op(
                        func,
                        &interns.types,
                        interns,
                        semantic,
                        args,
                        op.result,
                    )
                    .is_some()
                {
                    LocalOpThrow::Never
                } else {
                    LocalOpThrow::Always
                };
            }
            if let CallSemantic::Standard(std_op) = semantic {
                if is_fmt_kernel_infallible_call(func, op, *std_op, args) {
                    return LocalOpThrow::Never;
                }
            }
            match callee {
                RCallee::Nop => LocalOpThrow::Never,
                RCallee::Direct { link_name, .. } => match interns.str(*link_name) {
                    Some(name) if !crate::lower::js::host::is_marker_name(name) => {
                        LocalOpThrow::Direct(name)
                    }
                    _ => LocalOpThrow::Always,
                },
                RCallee::Runtime { member, sysroot } => {
                    if *sysroot
                        && interns
                            .str(*member)
                            .is_some_and(is_non_throwing_sysroot_member)
                    {
                        LocalOpThrow::Never
                    } else {
                        LocalOpThrow::Always
                    }
                }
                RCallee::Foreign { symbol, .. } => match interns.str(*symbol) {
                    Some(sym) => LocalOpThrow::Foreign(sym),
                    None => LocalOpThrow::Always,
                },
                RCallee::Virtual { slot, .. } => LocalOpThrow::Virtual(*slot),
                RCallee::Indirect { signature, .. } => LocalOpThrow::Indirect(*signature),
            }
        }
        OpKind::NativeMap(map) if map.may_panic() => {
            if has_unwinding_panic {
                LocalOpThrow::Always
            } else {
                LocalOpThrow::Never
            }
        }
        OpKind::NativeVec(nv) if !nv.effects().calls_unknown() => {
            if has_unwinding_panic {
                LocalOpThrow::Always
            } else {
                LocalOpThrow::Never
            }
        }
        OpKind::SoaVec(soa) if !soa.effects().calls_unknown() => {
            if has_unwinding_panic {
                LocalOpThrow::Always
            } else {
                LocalOpThrow::Never
            }
        }
        OpKind::Assert { .. } => {
            if has_unwinding_panic {
                LocalOpThrow::Always
            } else {
                LocalOpThrow::Never
            }
        }
        _ => LocalOpThrow::Always,
    }
}

// ---------------------------------------------------------------------------
// Independent whole-program scope scans and monotone greatest-fixpoint solver
// ---------------------------------------------------------------------------

enum ClosedVtables<'a> {
    Unknown,
    Closed {
        drops: Vec<&'a str>,
        methods: BTreeMap<u32, Vec<&'a str>>,
    },
}

enum ClosedIndirect<'a> {
    Unbounded,
    Bounded {
        scan: RefScan,
        by_item: BTreeMap<ItemId, Vec<&'a str>>,
        static_fn_refs: Vec<&'a str>,
    },
}

fn type_reaches_fn_ptr(root_ty: TypeId, types: &TypeTable) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            return true;
        };
        match &desc.kind {
            TypeKind::FnPtr { .. } => return true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. } => {
                stack.push(*elem);
            }
            TypeKind::Tuple(fields) => stack.extend(fields.iter().copied()),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            _ => {}
        }
    }
    false
}

fn panic_impl_reaches_unwind_helper<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    start: &str,
) -> bool {
    let panic_sym = ShimHelper::JsPanicError.js_name();
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut stack: Vec<&str> = vec![start];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == panic_sym {
            return true;
        }
        let Some(item) = table.get(cur) else {
            continue;
        };
        if let (Some(Ok(func)), Some(interns)) = (pre_funcs.get(cur), item.jir.interns()) {
            let func: &Func = func.borrow();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call { callee, .. } = &op.kind else {
                        continue;
                    };
                    match callee {
                        RCallee::Runtime { member, .. } => {
                            if interns.str(*member) == Some(panic_sym) {
                                return true;
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(sym) = interns.str(*symbol) {
                                if sym == panic_sym {
                                    return true;
                                }
                                if table.contains_key(sym) {
                                    stack.push(sym);
                                }
                            }
                        }
                        RCallee::Direct { link_name, .. } => {
                            if let Some(sym) = interns.str(*link_name) {
                                stack.push(sym);
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else {
            for r in &item.refs {
                stack.push(r.as_str());
            }
        }
    }
    false
}

fn scan_closed_vtables<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &'a BTreeSet<JsName>,
) -> ClosedVtables<'a> {
    let mut drops: BTreeSet<&'a str> = BTreeSet::new();
    let mut methods: BTreeMap<u32, BTreeSet<&'a str>> = BTreeMap::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            return ClosedVtables::Unknown;
        };
        let Some(vtable) = body.as_vtable() else {
            return ClosedVtables::Unknown;
        };
        if let Some(drop_fn) = vtable.drop_in_place {
            let Some(sym) = interns.str(drop_fn.link_name) else {
                return ClosedVtables::Unknown;
            };
            drops.insert(sym);
        }
        for (slot, entry) in vtable.enumerated_methods() {
            if let VtableMethod::Method(target) = entry {
                let Some(sym) = interns.str(target.link_name) else {
                    return ClosedVtables::Unknown;
                };
                methods.entry(slot).or_default().insert(sym);
            }
        }
    }
    ClosedVtables::Closed {
        drops: drops.into_iter().collect(),
        methods: methods
            .into_iter()
            .map(|(slot, targets)| (slot, targets.into_iter().collect()))
            .collect(),
    }
}

fn op_external_boundary_args<'a>(
    op: &'a Op,
    interns: Option<&Interns>,
    is_lowered_fn: impl FnOnce(&str) -> bool,
) -> Option<&'a [ValueId]> {
    match &op.kind {
        OpKind::Host { args, .. }
        | OpKind::Call {
            semantic: CallSemantic::Host(_),
            args,
            ..
        }
        | OpKind::Call {
            callee: RCallee::Runtime { sysroot: false, .. },
            args,
            ..
        } => Some(args.as_slice()),
        OpKind::Call {
            callee: RCallee::Foreign { symbol, .. },
            args,
            ..
        } => {
            let known = interns
                .and_then(|i| i.str(*symbol))
                .is_some_and(is_lowered_fn);
            (!known).then_some(args.as_slice())
        }
        _ => None,
    }
}

fn scan_closed_indirect<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: &IndexVec<VerifFnId, (&'a str, &'a Func, Option<&'a Interns>)>,
    name_to_fn: &BTreeMap<&'a str, VerifFnId>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
) -> ClosedIndirect<'a> {
    let mut static_fn_refs: BTreeSet<&'a str> = BTreeSet::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        match item.kind {
            ItemKind::Fn => {
                if !name_to_fn.contains_key(name.as_str()) {
                    return ClosedIndirect::Unbounded;
                }
            }
            ItemKind::Vtable | ItemKind::Alloc | ItemKind::Import => {}
            _ => {
                for r in &item.refs {
                    if name_to_fn.contains_key(r.as_str())
                        || table
                            .get(r)
                            .is_some_and(|it| matches!(it.kind, ItemKind::Fn | ItemKind::Import))
                    {
                        static_fn_refs.insert(r.as_str());
                    }
                }
            }
        }
    }

    let extra_roots_set: BTreeSet<&str> = extra_roots.iter().map(String::as_str).collect();
    for &(name, func, interns) in entries {
        let (Some(item), Some(interns)) = (table.get(name), interns) else {
            continue;
        };
        let is_root = item.linkage.is_root() || extra_roots_set.contains(name);
        if is_root
            && func
                .sig
                .arguments
                .iter()
                .any(|&arg_ty| type_reaches_fn_ptr(arg_ty, &interns.types))
        {
            return ClosedIndirect::Unbounded;
        }
    }

    let mut scan = RefScan::default();
    for &(_, func, interns) in entries {
        let types = interns.map(|i| &i.types);
        for block in &func.blocks {
            for op in block.all_ops() {
                refs::scan_op(func, op, types, &mut scan);
                if let Some(args) =
                    op_external_boundary_args(op, interns, |sym| name_to_fn.contains_key(sym))
                {
                    let Some(types) = types else {
                        return ClosedIndirect::Unbounded;
                    };
                    if let Some(vdef) = op.result.and_then(|res| func.values.get(res)) {
                        if type_reaches_fn_ptr(vdef.ty, types) {
                            return ClosedIndirect::Unbounded;
                        }
                    }
                    if args.iter().any(|&arg| {
                        func.values
                            .get(arg)
                            .is_some_and(|vdef| type_reaches_fn_ptr(vdef.ty, types))
                    }) {
                        return ClosedIndirect::Unbounded;
                    }
                }
            }
        }
    }

    let mut by_item: BTreeMap<ItemId, Vec<&'a str>> = BTreeMap::new();
    for &(name, func, _) in entries {
        by_item.entry(func.item).or_default().push(name);
    }

    ClosedIndirect::Bounded {
        scan,
        by_item,
        static_fn_refs: static_fn_refs.into_iter().collect(),
    }
}

enum TargetKind {
    Never,
    Always,
    Func(VerifFnId),
}

struct SolvedThrowVerifier<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: IndexVec<VerifFnId, (&'a str, &'a Func, Option<&'a Interns>)>,
    name_to_fn: BTreeMap<&'a str, VerifFnId>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    func_throws: IndexVec<VerifFnId, bool>,
    aborting_panic_impls: BTreeSet<&'a str>,
    has_custom_allocator: bool,
    has_unwinding_panic: bool,
    vtables: OnceLock<ClosedVtables<'a>>,
    indirect: OnceLock<ClosedIndirect<'a>>,
}

struct FixpointState<'a, 'b> {
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: &'b IndexVec<VerifFnId, (&'a str, &'a Func, Option<&'a Interns>)>,
    name_to_fn: &'b BTreeMap<&'a str, VerifFnId>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    aborting_panic_impls: &'b BTreeSet<&'a str>,
    has_custom_allocator: bool,
    has_unwinding_panic: bool,
    vtables: Option<ClosedVtables<'a>>,
    indirect: Option<ClosedIndirect<'a>>,
    func_throws: IndexVec<VerifFnId, bool>,
    dyn_drop_throws: Option<bool>,
    virtual_throws: BTreeMap<u32, bool>,
    indirect_throws: BTreeMap<TypeId, bool>,
    waiters: BTreeMap<DepKey, BTreeSet<VerifFnId>>,
    agg_waiters: BTreeMap<VerifFnId, BTreeSet<DepKey>>,
    dirty: VecDeque<DepKey>,
}

impl<'a> FixpointState<'a, '_> {
    fn resolve_target(&self, name: &str) -> TargetKind {
        if self.aborting_panic_impls.contains(name) {
            return TargetKind::Never;
        }
        if let Some(&fid) = self.name_to_fn.get(name) {
            return TargetKind::Func(fid);
        }
        if self
            .table
            .get(name)
            .is_some_and(|item| item.kind == ItemKind::Alloc && !self.has_custom_allocator)
        {
            return TargetKind::Never;
        }
        TargetKind::Always
    }

    fn vtables(&mut self) -> &ClosedVtables<'a> {
        let table = self.table;
        let live = self.live;
        self.vtables
            .get_or_insert_with(|| scan_closed_vtables(table, live))
    }

    fn indirect(&mut self) -> &ClosedIndirect<'a> {
        let table = self.table;
        let entries = self.entries;
        let name_to_fn = self.name_to_fn;
        let live = self.live;
        let extra_roots = self.extra_roots;
        self.indirect.get_or_insert_with(|| {
            scan_closed_indirect(table, entries, name_to_fn, live, extra_roots)
        })
    }

    fn set_agg_throws(&mut self, agg: DepKey) -> bool {
        let slot = match agg {
            DepKey::DynamicDrop => {
                let was = self.dyn_drop_throws.replace(true).unwrap_or(false);
                return !was;
            }
            DepKey::Virtual(s) => self.virtual_throws.entry(s).or_insert(false),
            DepKey::Indirect(sig) => self.indirect_throws.entry(sig).or_insert(false),
            DepKey::Func(_) => return false,
        };
        if !*slot {
            *slot = true;
            true
        } else {
            false
        }
    }

    fn wire_aggregate_targets(&mut self, agg: DepKey, targets: &[&'a str]) -> bool {
        let mut watch: Vec<VerifFnId> = Vec::new();
        for &target in targets {
            match self.resolve_target(target) {
                TargetKind::Never => {}
                TargetKind::Always => return true,
                TargetKind::Func(tfid) => {
                    if self.func_throws[tfid] {
                        return true;
                    }
                    watch.push(tfid);
                }
            }
        }
        for tfid in watch {
            self.agg_waiters.entry(tfid).or_default().insert(agg);
        }
        false
    }

    fn ensure_dep_ready(&mut self, dep: DepKey) -> bool {
        match dep {
            DepKey::Func(fid) => self.func_throws[fid],
            DepKey::DynamicDrop => {
                if let Some(t) = self.dyn_drop_throws {
                    return t;
                }
                let drops: Option<Vec<&'a str>> = match self.vtables() {
                    ClosedVtables::Unknown => None,
                    ClosedVtables::Closed { drops, .. } => Some(drops.clone()),
                };
                let throws = match drops {
                    None => true,
                    Some(drops) => self.wire_aggregate_targets(DepKey::DynamicDrop, &drops),
                };
                self.dyn_drop_throws = Some(throws);
                throws
            }
            DepKey::Virtual(slot) => {
                if let Some(&t) = self.virtual_throws.get(&slot) {
                    return t;
                }
                let targets: Option<Vec<&'a str>> = match self.vtables() {
                    ClosedVtables::Unknown => None,
                    ClosedVtables::Closed { methods, .. } => methods.get(&slot).cloned(),
                };
                let throws = match targets {
                    None => true,
                    Some(targets) => self.wire_aggregate_targets(DepKey::Virtual(slot), &targets),
                };
                self.virtual_throws.insert(slot, throws);
                throws
            }
            DepKey::Indirect(sig) => {
                if let Some(&t) = self.indirect_throws.get(&sig) {
                    return t;
                }
                let targets: Option<Vec<&'a str>> = match self.indirect() {
                    ClosedIndirect::Unbounded => None,
                    ClosedIndirect::Bounded {
                        scan,
                        by_item,
                        static_fn_refs,
                    } => {
                        let mut all: Vec<&'a str> = static_fn_refs.clone();
                        let mut closed = true;
                        for item in &scan.named {
                            match by_item.get(item) {
                                Some(names) => all.extend(names.iter().copied()),
                                None => {
                                    closed = false;
                                    break;
                                }
                            }
                        }
                        if closed {
                            match scan.fn_pointer_targets.get(&sig) {
                                Some(items) => {
                                    for item in items {
                                        match by_item.get(item) {
                                            Some(names) => all.extend(names.iter().copied()),
                                            None => {
                                                closed = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                None => closed = false,
                            }
                        }
                        closed.then_some(all)
                    }
                };
                let throws = match targets {
                    None => true,
                    Some(targets) => self.wire_aggregate_targets(DepKey::Indirect(sig), &targets),
                };
                self.indirect_throws.insert(sig, throws);
                throws
            }
        }
    }

    fn classify_dep(&self, func: &Func, op: &Op, interns: &Interns) -> Result<DepKey, bool> {
        match classify_local_op(func, op, interns, self.has_unwinding_panic) {
            LocalOpThrow::Never => Err(false),
            LocalOpThrow::Always => Err(true),
            LocalOpThrow::Direct(name) => match self.resolve_target(name) {
                TargetKind::Never => Err(false),
                TargetKind::Always => Err(true),
                TargetKind::Func(fid) => Ok(DepKey::Func(fid)),
            },
            LocalOpThrow::Foreign(sym) => {
                if !self.table.contains_key(sym) {
                    return Err(true);
                }
                match self.resolve_target(sym) {
                    TargetKind::Never => Err(false),
                    TargetKind::Always => Err(true),
                    TargetKind::Func(fid) => Ok(DepKey::Func(fid)),
                }
            }
            LocalOpThrow::DynamicDrop => Ok(DepKey::DynamicDrop),
            LocalOpThrow::Virtual(slot) => Ok(DepKey::Virtual(slot)),
            LocalOpThrow::Indirect(sig) => Ok(DepKey::Indirect(sig)),
        }
    }

    /// Evaluates whether `fid` can reach a catchable throw under the current monotone `func_throws`
    /// table, following `RTerm::Invoke::unwind` only when the protected op may throw.
    fn eval_func(&mut self, fid: VerifFnId) -> bool {
        if self.func_throws[fid] {
            return true;
        }
        let (name, func, interns) = self.entries[fid];
        if self.aborting_panic_impls.contains(name) {
            return false;
        }
        let Some(interns) = interns else {
            return true;
        };
        if func.blocks.is_empty() {
            return false;
        }

        let mut visited: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, func.blocks.len());
        let mut bfs: VecDeque<RBlockId> = VecDeque::new();
        let mut observed_deps: Vec<DepKey> = Vec::new();
        visited[RBlockId(0)] = true;
        bfs.push_back(RBlockId(0));

        while let Some(bi) = bfs.pop_front() {
            let block = &func.blocks[bi];
            if matches!(block.term, RTerm::Throw(_)) {
                return true;
            }
            for op in &block.plain_ops {
                match self.classify_dep(func, op, interns) {
                    Err(false) => {}
                    Err(true) => return true,
                    Ok(dep) => {
                        if self.ensure_dep_ready(dep) {
                            return true;
                        }
                        observed_deps.push(dep);
                    }
                }
            }
            match &block.term {
                RTerm::Invoke { op, normal, unwind } => {
                    if let Some(slot) = visited.get_mut(normal.block) {
                        if !*slot {
                            *slot = true;
                            bfs.push_back(normal.block);
                        }
                    }
                    let op_throws_now = match self.classify_dep(func, op, interns) {
                        Err(b) => b,
                        Ok(dep) => {
                            if self.ensure_dep_ready(dep) {
                                true
                            } else {
                                observed_deps.push(dep);
                                false
                            }
                        }
                    };
                    if op_throws_now {
                        if let Some(slot) = visited.get_mut(unwind.block) {
                            if !*slot {
                                *slot = true;
                                bfs.push_back(unwind.block);
                            }
                        }
                    }
                }
                other => {
                    for succ in other.successors() {
                        if let Some(slot) = visited.get_mut(succ) {
                            if !*slot {
                                *slot = true;
                                bfs.push_back(succ);
                            }
                        }
                    }
                }
            }
        }

        for dep in observed_deps {
            self.waiters.entry(dep).or_default().insert(fid);
        }
        false
    }
}

impl<'a> SolvedThrowVerifier<'a> {
    fn solve<F: Borrow<Func>>(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        let mut has_custom_allocator = false;
        let mut panic_impls: Vec<&'a str> = Vec::new();
        for (name, item) in table {
            if matches!(
                item.allocator_provider,
                AllocatorProvider::Custom | AllocatorProvider::Conflict
            ) {
                has_custom_allocator = true;
            }
            if item.kind == ItemKind::Fn && item.jir.semantic() == Some(BodySemantic::PanicImpl) {
                panic_impls.push(name.as_str());
            }
        }

        let mut has_unwinding_panic = false;
        let mut aborting_panic_impls: BTreeSet<&'a str> = BTreeSet::new();
        for name in panic_impls {
            if panic_impl_reaches_unwind_helper(table, pre_funcs, name) {
                has_unwinding_panic = true;
            } else {
                aborting_panic_impls.insert(name);
            }
        }

        let mut entries: IndexVec<VerifFnId, (&'a str, &'a Func, Option<&'a Interns>)> =
            IndexVec::with_capacity(pre_funcs.len());
        let mut name_to_fn: BTreeMap<&'a str, VerifFnId> = BTreeMap::new();
        for (name, res) in pre_funcs {
            let Ok(func) = res else {
                continue;
            };
            let interns = table.get(name).and_then(|item| item.jir.interns());
            let fid = entries.push((name.as_str(), func.borrow(), interns));
            name_to_fn.insert(name.as_str(), fid);
        }

        let func_count = entries.len();
        let mut state = FixpointState {
            table,
            entries: &entries,
            name_to_fn: &name_to_fn,
            live,
            extra_roots,
            aborting_panic_impls: &aborting_panic_impls,
            has_custom_allocator,
            has_unwinding_panic,
            vtables: None,
            indirect: None,
            func_throws: IndexVec::from_elem(false, func_count),
            dyn_drop_throws: None,
            virtual_throws: BTreeMap::new(),
            indirect_throws: BTreeMap::new(),
            waiters: BTreeMap::new(),
            agg_waiters: BTreeMap::new(),
            dirty: VecDeque::new(),
        };

        for idx in 0..func_count {
            let fid = VerifFnId::new(idx);
            if state.eval_func(fid) {
                state.func_throws[fid] = true;
                state.dirty.push_back(DepKey::Func(fid));
            }
        }

        while let Some(dep) = state.dirty.pop_front() {
            if let DepKey::Func(fid) = dep {
                if let Some(aggs) = state.agg_waiters.remove(&fid) {
                    for agg in aggs {
                        if state.set_agg_throws(agg) {
                            state.dirty.push_back(agg);
                        }
                    }
                }
            }
            if let Some(waiting) = state.waiters.remove(&dep) {
                for wfid in waiting {
                    if !state.func_throws[wfid] && state.eval_func(wfid) {
                        state.func_throws[wfid] = true;
                        state.dirty.push_back(DepKey::Func(wfid));
                    }
                }
            }
        }

        let func_throws = state.func_throws;
        let vtables = match state.vtables {
            Some(v) => OnceLock::from(v),
            None => OnceLock::new(),
        };
        let indirect = match state.indirect {
            Some(i) => OnceLock::from(i),
            None => OnceLock::new(),
        };

        Self {
            table,
            entries,
            name_to_fn,
            live,
            extra_roots,
            func_throws,
            aborting_panic_impls,
            has_custom_allocator,
            has_unwinding_panic,
            vtables,
            indirect,
        }
    }

    fn vtables(&self) -> &ClosedVtables<'a> {
        self.vtables
            .get_or_init(|| scan_closed_vtables(self.table, self.live))
    }

    fn indirect(&self) -> &ClosedIndirect<'a> {
        self.indirect.get_or_init(|| {
            scan_closed_indirect(
                self.table,
                &self.entries,
                &self.name_to_fn,
                self.live,
                self.extra_roots,
            )
        })
    }

    fn target_throws(&self, name: &str) -> bool {
        if self.aborting_panic_impls.contains(name) {
            return false;
        }
        if let Some(&fid) = self.name_to_fn.get(name) {
            return self.func_throws[fid];
        }
        !self
            .table
            .get(name)
            .is_some_and(|item| item.kind == ItemKind::Alloc && !self.has_custom_allocator)
    }

    fn op_may_throw(&self, func: &Func, op: &Op, interns: &Interns) -> bool {
        match classify_local_op(func, op, interns, self.has_unwinding_panic) {
            LocalOpThrow::Never => false,
            LocalOpThrow::Always => true,
            LocalOpThrow::Direct(name) => self.target_throws(name),
            LocalOpThrow::Foreign(sym) => !self.table.contains_key(sym) || self.target_throws(sym),
            LocalOpThrow::DynamicDrop => match self.vtables() {
                ClosedVtables::Unknown => true,
                ClosedVtables::Closed { drops, .. } => {
                    drops.iter().any(|&name| self.target_throws(name))
                }
            },
            LocalOpThrow::Virtual(slot) => match self.vtables() {
                ClosedVtables::Unknown => true,
                ClosedVtables::Closed { methods, .. } => methods
                    .get(&slot)
                    .is_none_or(|targets| targets.iter().any(|&name| self.target_throws(name))),
            },
            LocalOpThrow::Indirect(sig) => match self.indirect() {
                ClosedIndirect::Unbounded => true,
                ClosedIndirect::Bounded {
                    scan,
                    by_item,
                    static_fn_refs,
                } => {
                    static_fn_refs.iter().any(|&name| self.target_throws(name))
                        || scan.named.iter().any(|item| {
                            by_item
                                .get(item)
                                .is_none_or(|names| names.iter().any(|&n| self.target_throws(n)))
                        })
                        || scan.fn_pointer_targets.get(&sig).is_none_or(|items| {
                            items.iter().any(|item| {
                                by_item.get(item).is_none_or(|names| {
                                    names.iter().any(|&n| self.target_throws(n))
                                })
                            })
                        })
                }
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Independent NoopUnwindChain 3-color acyclic DFS verifier
// ---------------------------------------------------------------------------

const MAX_NOOP_UNWIND_BLOCKS: usize = 64;

fn is_empty_return_body(callee: &Func) -> bool {
    callee.blocks.len() == 1
        && matches!(callee.blocks[RBlockId(0)].term, RTerm::Return(None))
        && callee.blocks[RBlockId(0)].plain_ops.iter().all(|op| {
            op.kind.effects().is_pure()
                && matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } | OpKind::Call {
                        callee: RCallee::Nop,
                        semantic: CallSemantic::Ordinary,
                        ..
                    }
                )
        })
}

fn collect_escaped_cells(func: &Func) -> BTreeSet<CellId> {
    let mut escaped = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                    ..
                } => {
                    escaped.insert(*cell);
                }
                _ => {}
            }
        }
    }
    escaped
}

fn collect_used_values(func: &Func) -> BTreeSet<ValueId> {
    let mut used = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                used.insert(v);
            });
        }
        block.term.for_each_use(|v| {
            used.insert(v);
        });
    }
    used
}

fn is_bool_or_int_ty(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Integer { .. })
    )
}

fn verify_empty_callee<F: Borrow<Func>>(
    interns: &Interns,
    link_name: StrId,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> Result<(), String> {
    let name = interns
        .str(link_name)
        .ok_or_else(|| format!("unresolvable callee str#{}", link_name.0))?;
    let callee = pre_funcs
        .get(name)
        .and_then(|res| res.as_ref().ok())
        .map(Borrow::borrow)
        .ok_or_else(|| format!("unwind callee `{name}` is missing or declined"))?;
    if is_empty_return_body(callee) {
        Ok(())
    } else {
        Err(format!("unwind callee `{name}` is not an empty return"))
    }
}

struct NoopUnwindCx<'a, F> {
    func: &'a Func,
    interns: &'a Interns,
    pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    escaped_cells: Option<BTreeSet<CellId>>,
    used_values: Option<BTreeSet<ValueId>>,
}

impl<F: Borrow<Func>> NoopUnwindCx<'_, F> {
    fn verify_op(&mut self, op: &Op, block_id: RBlockId) -> Result<(), String> {
        let fx = op.kind.effects();
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. }
            | OpKind::Deref(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Discriminant(_)
            | OpKind::VtableEq { .. } => Ok(()),
            OpKind::CellStore { cell, .. } => {
                let func = self.func;
                let escaped = self
                    .escaped_cells
                    .get_or_insert_with(|| collect_escaped_cells(func));
                if escaped.contains(cell) {
                    Err(format!(
                        "cell store to escaped cell c{} in unwind block bb{}",
                        cell.0, block_id.0
                    ))
                } else {
                    Ok(())
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                ..
            } => Ok(()),
            OpKind::Unary {
                op: UnaryOp::Not | UnaryOp::Neg,
                ty,
                ..
            } => {
                if is_bool_or_int_ty(*ty, &self.interns.types) {
                    Ok(())
                } else {
                    Err(format!(
                        "unary op on non-bool/int type t{} in unwind block bb{}",
                        ty.0, block_id.0
                    ))
                }
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::Shr,
                ty,
                ..
            } if fx.is_pure() => {
                if is_bool_or_int_ty(*ty, &self.interns.types) {
                    Ok(())
                } else {
                    Err(format!(
                        "binary op on non-bool/int type t{} in unwind block bb{}",
                        ty.0, block_id.0
                    ))
                }
            }
            OpKind::Cast {
                kind:
                    CastKind::IntToInt
                    | CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion,
                ..
            } => Ok(()),
            OpKind::Intrinsic {
                name,
                fallback: None,
                ..
            } if matches!(
                self.interns.str(*name),
                Some("assume" | "forget" | "cold_path" | "likely" | "unlikely")
            ) =>
            {
                Ok(())
            }
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => Ok(()),
                DropGlue::Direct(target) => {
                    verify_empty_callee(self.interns, target.link_name, self.pre_funcs)
                }
                DropGlue::Dynamic => Err(format!("dynamic drop in unwind block bb{}", block_id.0)),
            },
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                ..
            } => {
                if let Some(res) = op.result {
                    let func = self.func;
                    let used = self
                        .used_values
                        .get_or_insert_with(|| collect_used_values(func));
                    if used.contains(&res) {
                        return Err(format!("unwind call result v{} is used", res.0));
                    }
                }
                verify_empty_callee(self.interns, *link_name, self.pre_funcs)
            }
            OpKind::Call {
                callee: RCallee::Nop,
                semantic: CallSemantic::Ordinary,
                ..
            } => {
                if let Some(res) = op.result {
                    let func = self.func;
                    let used = self
                        .used_values
                        .get_or_insert_with(|| collect_used_values(func));
                    if used.contains(&res) {
                        return Err(format!("unwind nop call result v{} is used", res.0));
                    }
                }
                Ok(())
            }
            other => Err(format!(
                "non-noop op {other:?} in unwind block bb{}",
                block_id.0
            )),
        }
    }
}

fn verify_noop_unwind_chain<F: Borrow<Func>>(
    func: &Func,
    interns: &Interns,
    start: RBlockId,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> Result<(), String> {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum DfsColor {
        Visiting,
        Finished,
    }

    let mut cx = NoopUnwindCx {
        func,
        interns,
        pre_funcs,
        escaped_cells: None,
        used_values: None,
    };
    let mut color: BTreeMap<RBlockId, DfsColor> = BTreeMap::new();
    let mut stack: Vec<(RBlockId, bool)> = vec![(start, false)];
    let mut saw_throw = false;

    while let Some((cur, exiting)) = stack.pop() {
        if exiting {
            color.insert(cur, DfsColor::Finished);
            continue;
        }
        match color.get(&cur).copied() {
            Some(DfsColor::Finished) => continue,
            Some(DfsColor::Visiting) => {
                return Err(format!("noop unwind DAG cycles at bb{}", cur.0));
            }
            None => {}
        }
        if color.len() >= MAX_NOOP_UNWIND_BLOCKS {
            return Err("noop unwind DAG exceeds 64-block bound".to_owned());
        }
        let block = func
            .blocks
            .get(cur)
            .ok_or_else(|| format!("missing unwind block bb{}", cur.0))?;
        for op in block.all_ops() {
            cx.verify_op(op, cur)?;
        }
        color.insert(cur, DfsColor::Visiting);
        stack.push((cur, true));
        let mut push_succ = |next: RBlockId| -> Result<(), String> {
            match color.get(&next).copied() {
                Some(DfsColor::Visiting) => Err(format!("noop unwind DAG cycles at bb{}", next.0)),
                Some(DfsColor::Finished) => Ok(()),
                None => {
                    stack.push((next, false));
                    Ok(())
                }
            }
        };
        match &block.term {
            RTerm::Throw(None) => {
                saw_throw = true;
            }
            RTerm::Unreachable => {}
            RTerm::Goto(target) | RTerm::Invoke { normal: target, .. } => {
                push_succ(target.block)?;
            }
            RTerm::Switch { cases, default, .. } => {
                push_succ(default.block)?;
                for case in cases {
                    push_succ(case.target.block)?;
                }
            }
            other => {
                return Err(format!(
                    "unwind block bb{} ends in non-noop terminator {other:?}",
                    cur.0
                ));
            }
        }
    }

    if color.is_empty() {
        Err("noop unwind DAG is empty".to_owned())
    } else if !saw_throw {
        Err("noop unwind DAG never reaches Throw(None)".to_owned())
    } else {
        Ok(())
    }
}
