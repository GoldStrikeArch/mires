//! Compact single-pass whole-program summary extracted once per JIR-S body during codegen.
//!
//! Stored eagerly in object section S2 inside [`super::SummaryPayload::Available`] so Stage 1
//! link-time analyses can inspect call edges, loop sites, vtable facts, escape boundaries, and
//! conservative hazard flags without decompressing or decoding S3 bodies.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use serde::{Deserialize, Serialize};

use crate::ident::JsName;
use crate::jir::interns::Interns;
use crate::jir::semantic::{
    AggregateKind, AssertMessage, BinaryOp, BlockId, Body, BodySemantic, BorrowKind, Call,
    CallSemantic, Callee, CastKind, ConstTree, Constant, DefinitionId, DropGlue, FnBody,
    GlobalReference, HostPayload, InlineHint, LocalId, Operand, OperandKind, Place, Projection,
    RawPointerKind, Rvalue, Statement, StatementKind, StaticBody, Terminator, TypeId, Unwind,
    VtableBody, VtableMethod,
};
use crate::jir::types::{
    AdtKind, IntWidth, NominalAbi, RepresentationCandidate, TypeKind, TypeTable,
};

/// Wire schema version of [`ThinSummary`].
pub const THIN_SUMMARY_FORMAT: u16 = 3;

/// Conservative bitset of whole-program facts for one JIR-S item.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ThinFlags(u32);

impl ThinFlags {
    pub const EMPTY: Self = Self(0);
    pub const HAS_CLEANUP: Self = Self(1 << 0);
    pub const MAY_THROW: Self = Self(1 << 1);
    pub const USES_JS_PANIC_ERROR: Self = Self(1 << 2);
    pub const HAS_GLOBAL_ALLOC: Self = Self(1 << 3);
    pub const HAS_NON_RC_ALLOC: Self = Self(1 << 4);
    pub const HAS_BOX_OR_UNSIZE: Self = Self(1 << 5);
    pub const HAS_RAW_BYTE_DEREF: Self = Self(1 << 6);
    pub const HAS_STR_PROV_SINK: Self = Self(1 << 7);
    pub const TOUCHES_STRING_INTERNALS: Self = Self(1 << 8);
    pub const TOUCHES_VEC_INTERNALS: Self = Self(1 << 9);
    pub const HAS_HOST_OR_ZOMBIE: Self = Self(1 << 10);
    pub const HAS_INDIRECT_OR_VIRTUAL_CALL: Self = Self(1 << 11);
    pub const HAS_INT_TO_PTR: Self = Self(1 << 12);
    pub const HAS_TYPE_ID: Self = Self(1 << 13);
    pub const IS_PURE_LEAF: Self = Self(1 << 14);
    pub const IS_DIVERGING: Self = Self(1 << 15);

    pub const fn empty() -> Self {
        Self::EMPTY
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Aggregated direct call-graph edge from a function to one resolved callee.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct ThinCallEdge {
    pub callee: JsName,
    pub in_loop: bool,
    pub const_arg_mask: u16,
    pub call_count: u16,
}

/// Eager vtable metadata for closed-world CHA and virtual-dispatch screening.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThinVtableFact {
    pub concrete: TypeId,
    pub trait_ref: Option<DefinitionId>,
    pub methods: Vec<Option<JsName>>,
}

/// Compact, canonical, single-pass summary of one JIR-S [`Body`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThinSummary {
    pub format: u16,
    pub flags: ThinFlags,
    pub inline_hint: InlineHint,
    pub block_count: u16,
    pub op_count: u16,
    pub est_bytes: u32,
    pub param_count: u8,
    pub call_edges: Vec<ThinCallEdge>,
    pub dyn_disqualified_traits: Vec<DefinitionId>,
    pub vtable_fact: Option<ThinVtableFact>,
    pub enum_escape_types: Vec<TypeId>,
    pub drop_glue_ty: Option<TypeId>,
}

impl ThinSummary {
    /// Computes the canonical [`ThinSummary`] of `body` in a single iterative pass.
    pub fn of(body: &Body, interns: &Interns) -> Self {
        match body {
            Body::Function(func) => summarize_function(func, interns),
            Body::Vtable(vtable) => summarize_vtable(vtable, interns),
            Body::Static(static_body) => summarize_static(static_body, interns),
        }
    }
}

fn summarize_vtable(vtable: &VtableBody, interns: &Interns) -> ThinSummary {
    let methods = vtable
        .methods
        .iter()
        .map(|method| match method {
            VtableMethod::Method(target) => interns
                .str(target.link_name)
                .map(|s| JsName::new(s.to_owned())),
            VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => None,
        })
        .collect();
    let est_bytes = (16usize.saturating_add(vtable.methods.len().saturating_mul(8)))
        .min(u32::MAX as usize) as u32;
    ThinSummary {
        format: THIN_SUMMARY_FORMAT,
        flags: ThinFlags::HAS_BOX_OR_UNSIZE,
        inline_hint: InlineHint::None,
        block_count: 0,
        op_count: 0,
        est_bytes,
        param_count: 0,
        call_edges: Vec::new(),
        dyn_disqualified_traits: Vec::new(),
        vtable_fact: Some(ThinVtableFact {
            concrete: vtable.concrete,
            trait_ref: vtable.trait_ref,
            methods,
        }),
        enum_escape_types: Vec::new(),
        drop_glue_ty: None,
    }
}

fn summarize_static(static_body: &StaticBody, interns: &Interns) -> ThinSummary {
    let mut flags = ThinFlags::empty();
    scan_const_tree(&static_body.init, &mut flags, true);
    let types = &interns.types;
    if !const_tree_is_zero_container(&static_body.init) {
        if ty_contains_candidate_by_value(types, static_body.ty, RepresentationCandidate::String) {
            flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
        }
        if ty_contains_candidate_by_value(types, static_body.ty, RepresentationCandidate::Vec) {
            flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
        }
    }
    ThinSummary {
        format: THIN_SUMMARY_FORMAT,
        flags,
        inline_hint: InlineHint::None,
        block_count: 0,
        op_count: 0,
        est_bytes: 0,
        param_count: 0,
        call_edges: Vec::new(),
        dyn_disqualified_traits: Vec::new(),
        vtable_fact: None,
        enum_escape_types: Vec::new(),
        drop_glue_ty: None,
    }
}

fn summarize_function(func: &FnBody, interns: &Interns) -> ThinSummary {
    let cfg = analyze_cfg(func);
    let mut scan = ThinScan::new(func, interns, &cfg.reachable);
    scan.scan_function_header();

    for &block_id in &cfg.reachable {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        let block_in_loop = cfg
            .in_loop
            .get(block_id.0 as usize)
            .copied()
            .unwrap_or(false);
        scan.scan_block(block_in_loop, block);
    }

    scan.finish(cfg.reachable.len())
}

// -------------------------------------------------------------------------------------------
// Iterative CFG reachability and SCC cycle detection (Tarjan)
// -------------------------------------------------------------------------------------------

struct CfgReach {
    reachable: Vec<BlockId>,
    in_loop: Vec<bool>,
}

enum SmallSuccs {
    Inline { buf: [BlockId; 3], len: u8 },
    Heap(Vec<BlockId>),
}

impl SmallSuccs {
    fn of(terminator: &Terminator) -> Self {
        let mut buf = [BlockId(0); 3];
        let mut len = 0usize;
        let mut push = |block: BlockId| {
            buf[len] = block;
            len += 1;
        };
        match terminator {
            Terminator::Goto(target)
            | Terminator::FalseEdge { real: target, .. }
            | Terminator::FalseUnwind { real: target, .. } => push(*target),
            Terminator::Switch {
                targets, otherwise, ..
            } => {
                if targets.len() <= 2 {
                    for &(_, target) in targets {
                        push(target);
                    }
                    push(*otherwise);
                } else {
                    let mut out = Vec::with_capacity(targets.len() + 1);
                    out.extend(targets.iter().map(|&(_, target)| target));
                    out.push(*otherwise);
                    return Self::Heap(out);
                }
            }
            Terminator::Call(call) => {
                if let Some(target) = call.target {
                    push(target);
                }
                if let Unwind::Cleanup(block) = call.unwind {
                    push(block);
                }
            }
            Terminator::Drop {
                target,
                unwind,
                async_drop,
                ..
            } => {
                push(*target);
                if let Some(block) = *async_drop {
                    push(block);
                }
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Assert { target, unwind, .. } => {
                push(*target);
                if let Unwind::Cleanup(block) = *unwind {
                    push(block);
                }
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
        Self::Inline {
            buf,
            len: len as u8,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[BlockId] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

/// Iterative Tarjan SCC over real runtime CFG edges from `BlockId(0)`.
///
/// Discovers all reachable blocks and marks every block on any natural loop or irreducible cycle
/// in O(|V| + |E|) without recursion, invariant under block renumbering and dead blocks.
fn analyze_cfg(func: &FnBody) -> CfgReach {
    let n = func.blocks.len();
    if n == 0 {
        return CfgReach {
            reachable: Vec::new(),
            in_loop: Vec::new(),
        };
    }
    if n == 1 {
        let succs = SmallSuccs::of(&func.blocks[BlockId(0)].terminator);
        let self_loop = succs.as_slice().contains(&BlockId(0));
        return CfgReach {
            reachable: vec![BlockId(0)],
            in_loop: vec![self_loop],
        };
    }

    let mut index = vec![0u32; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut in_loop = vec![false; n];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(n.min(64));
    let mut dfs_stack: Vec<(u32, SmallSuccs, usize)> = Vec::with_capacity(n.min(64));
    let mut reachable = Vec::with_capacity(n);
    let mut next_index = 1u32;

    index[0] = next_index;
    lowlink[0] = next_index;
    next_index += 1;
    tarjan_stack.push(0);
    on_stack[0] = true;
    reachable.push(BlockId(0));
    dfs_stack.push((0, SmallSuccs::of(&func.blocks[BlockId(0)].terminator), 0));

    while let Some((v_ref, succs, edge_idx)) = dfs_stack.last_mut() {
        let v = *v_ref;
        let slice = succs.as_slice();
        if *edge_idx < slice.len() {
            let w_block = slice[*edge_idx];
            *edge_idx += 1;
            let w = w_block.0 as usize;
            if w >= n {
                continue;
            }
            if w == v as usize {
                in_loop[w] = true;
            }
            if index[w] == 0 {
                index[w] = next_index;
                lowlink[w] = next_index;
                next_index += 1;
                tarjan_stack.push(w as u32);
                on_stack[w] = true;
                reachable.push(w_block);
                dfs_stack.push((
                    w as u32,
                    SmallSuccs::of(&func.blocks[w_block].terminator),
                    0,
                ));
            } else if on_stack[w] {
                let target_idx = index[w];
                let slot = &mut lowlink[v as usize];
                if target_idx < *slot {
                    *slot = target_idx;
                }
            }
        } else {
            dfs_stack.pop();
            if lowlink[v as usize] == index[v as usize] {
                let pos = tarjan_stack
                    .iter()
                    .rposition(|&node| node == v)
                    .expect("invariant: Tarjan SCC root must be present on stack");
                let multi = tarjan_stack.len() - pos > 1;
                for node in tarjan_stack.drain(pos..) {
                    on_stack[node as usize] = false;
                    if multi {
                        in_loop[node as usize] = true;
                    }
                }
            }
            if let Some(&(parent, _, _)) = dfs_stack.last() {
                let child_low = lowlink[v as usize];
                let parent_low = &mut lowlink[parent as usize];
                if child_low < *parent_low {
                    *parent_low = child_low;
                }
            }
        }
    }

    CfgReach { reachable, in_loop }
}

// -------------------------------------------------------------------------------------------
// Single-pass function scanner
// -------------------------------------------------------------------------------------------

struct ThinScan<'a> {
    func: &'a FnBody,
    interns: &'a Interns,
    reachable: &'a [BlockId],
    local_ptr_origins: Vec<LocalPtrOrigin>,
    flags: ThinFlags,
    is_pure_leaf: bool,
    has_return: bool,
    op_count: u32,
    raw_bytes: u64,
    call_edges: BTreeMap<JsName, (bool, u16, u16)>,
    dyn_disqualified: BTreeSet<DefinitionId>,
    enum_escapes: BTreeSet<TypeId>,
    visited_dyn: BTreeSet<TypeId>,
    visited_enum: BTreeSet<TypeId>,
    type_stack: Vec<TypeId>,
}

impl<'a> ThinScan<'a> {
    fn new(func: &'a FnBody, interns: &'a Interns, reachable: &'a [BlockId]) -> Self {
        let params = u64::from(func.signature.abi.parameters);
        let local_ptr_origins = compute_local_ptr_origins(func, reachable, &interns.types);
        Self {
            func,
            interns,
            reachable,
            local_ptr_origins,
            flags: ThinFlags::empty(),
            is_pure_leaf: true,
            has_return: false,
            op_count: 0,
            raw_bytes: 15 + 2 * params,
            call_edges: BTreeMap::new(),
            dyn_disqualified: BTreeSet::new(),
            enum_escapes: BTreeSet::new(),
            visited_dyn: BTreeSet::new(),
            visited_enum: BTreeSet::new(),
            type_stack: Vec::new(),
        }
    }

    #[inline]
    fn types(&self) -> &'a TypeTable {
        &self.interns.types
    }

    fn operand_is_known_non_str(&self, op: &Operand) -> bool {
        operand_is_known_non_str(op, &self.local_ptr_origins, self.types())
    }

    fn scan_function_header(&mut self) {
        if is_js_boundary_semantic(self.func.semantic) {
            self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
            self.is_pure_leaf = false;
            for &arg_ty in &self.func.signature.arguments {
                self.disqualify_dyn_principals(arg_ty);
                self.collect_escaped_enums(arg_ty);
            }
            self.disqualify_dyn_principals(self.func.signature.result);
            self.collect_escaped_enums(self.func.signature.result);
        }
        if let BodySemantic::Standard(op) = self.func.semantic {
            if op.is_type_id_cmp() {
                self.flags.insert(ThinFlags::HAS_TYPE_ID);
            }
        }
    }

    fn scan_block(&mut self, block_in_loop: bool, block: &crate::jir::semantic::BasicBlock) {
        if block.cleanup {
            self.flags.insert(ThinFlags::HAS_CLEANUP);
            self.is_pure_leaf = false;
        }
        for stmt in &block.statements {
            self.scan_statement(stmt);
        }
        self.op_count = self.op_count.saturating_add(1);
        self.scan_terminator(block_in_loop, &block.terminator);
    }

    fn scan_statement(&mut self, stmt: &Statement) {
        match &stmt.kind {
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
            StatementKind::Assign { destination, value } => {
                self.op_count = self.op_count.saturating_add(1);
                self.raw_bytes = self.raw_bytes.saturating_add(rvalue_est_bytes(value));
                self.scan_place(destination, true);
                self.scan_rvalue(destination, value);
            }
            StatementKind::SetDiscriminant { place, .. } => {
                self.op_count = self.op_count.saturating_add(1);
                self.raw_bytes = self.raw_bytes.saturating_add(10);
                self.scan_place(place, true);
            }
            StatementKind::Assume(operand) => {
                self.op_count = self.op_count.saturating_add(1);
                self.raw_bytes = self.raw_bytes.saturating_add(6);
                self.scan_operand(operand);
            }
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.op_count = self.op_count.saturating_add(1);
                self.raw_bytes = self.raw_bytes.saturating_add(20);
                self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
                self.is_pure_leaf = false;
                self.scan_operand(source);
                self.scan_operand(destination);
                self.scan_operand(count);
            }
        }
    }

    fn scan_rvalue(&mut self, destination: &Place, value: &Rvalue) {
        match value {
            Rvalue::Use(op)
            | Rvalue::Repeat { value: op, .. }
            | Rvalue::Unary { value: op, .. }
            | Rvalue::WrapUnsafeBinder(op) => self.scan_operand(op),
            Rvalue::Reference { place, .. } | Rvalue::Reborrow { place, .. } => {
                self.scan_place(place, false);
                if !place.projection.is_empty() && self.types().is_zst(place.ty) {
                    self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                }
            }
            Rvalue::RawPointer { kind, place } => {
                self.scan_raw_pointer_place(*kind, place);
            }
            Rvalue::Cast {
                kind,
                value: op,
                result,
            } => {
                self.scan_operand(op);
                self.scan_cast(destination, *kind, op, *result);
            }
            Rvalue::Binary { op, left, right } => {
                self.scan_operand(left);
                self.scan_operand(right);
                let types = self.types();
                if is_ptr_cmp_op(*op)
                    && !is_null_ptr_operand(left)
                    && !is_null_ptr_operand(right)
                    && !(self.operand_is_known_non_str(left)
                        && self.operand_is_known_non_str(right))
                    && (raw_ptr_may_be_str_or_byte(types, left.ty)
                        || raw_ptr_may_be_str_or_byte(types, right.ty))
                {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            Rvalue::Discriminant(place) | Rvalue::CopyForDeref(place) => {
                self.scan_place(place, false);
            }
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => {
                for op in operands {
                    self.scan_operand(op);
                }
                if matches!(kind, AggregateKind::RawPointer { .. }) {
                    self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
                }
                self.check_direct_container_ty(*result);
                self.disqualify_dyn_principals(*result);
            }
        }
    }

    fn scan_raw_pointer_place(&mut self, kind: RawPointerKind, place: &Place) {
        self.scan_place(place, false);
        let types = self.types();
        let may_box = match types.get(place.ty) {
            Some(desc) => {
                desc.js.is_indirect || desc.layout.is_zst() || !place.projection.is_empty()
            }
            None => true,
        };
        if may_box {
            self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
        }
        // Creating a raw pointer alone does not observe provenance; any downstream observation,
        // non-str retyping (`PtrToPtr`), or raw-ptr call sink catches it. Only fail closed when
        // the place's type metadata is missing.
        if kind != RawPointerKind::FakeForMetadata && types.get(types.peeled(place.ty)).is_none() {
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
        }
        self.collect_escaped_enums(place.ty);
        if let Some(local) = self.func.locals.get(place.local) {
            if !place.projection.is_empty() {
                self.collect_escaped_enums(local.ty);
            }
        }
    }

    fn scan_cast(&mut self, destination: &Place, kind: CastKind, op: &Operand, result: TypeId) {
        let types = self.types();
        match kind {
            CastKind::PointerExposeProvenance => {
                if !self.operand_is_known_non_str(op)
                    && direct_ty_may_be_str_or_byte_ptr(types, op.ty)
                    && !(destination.projection.is_empty()
                        && is_pure_align_or_null_exposed_local(
                            self.func,
                            self.reachable,
                            destination.local,
                        ))
                {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            CastKind::PointerWithExposedProvenance => {
                if !is_small_const_addr(op)
                    && (types.get(result).is_none() || ty_contains_ptr(types, result))
                {
                    self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
                }
            }
            CastKind::DynUpcast { .. } => {
                self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                self.disqualify_dyn_principals(result);
            }
            CastKind::PointerCoercion => {
                if pointer_coercion_may_box_or_unsize(types, op.ty, result) {
                    self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                }
                if ptr_cast_may_retype_bytes(types, op.ty, result, false) {
                    self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
                }
                // Catch inlined `Argument::new_pointer` / `{:p}` / `{:?}` coercing a raw-ptr
                // formatter or provenance-observing `FnDef` into a function pointer.
                if let Some(TypeKind::FnDef { sig, instance, .. }) =
                    types.get(types.peeled(op.ty)).map(|d| &d.kind)
                {
                    let sym_observes = instance.as_ref().is_some_and(|inst| {
                        self.interns
                            .str(inst.link_name)
                            .is_none_or(|sym| is_str_prov_symbol(sym) || is_ptr_addr_symbol(sym))
                    });
                    let sig_takes_raw_byte_ptr = self.interns.sigs.get(*sig).is_none_or(|s| {
                        s.inputs
                            .iter()
                            .any(|&arg_ty| arg_carries_str_or_byte_raw_ptr(types, arg_ty))
                    });
                    if sym_observes || sig_takes_raw_byte_ptr {
                        self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                    }
                }
            }
            CastKind::PtrToPtr => {
                self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                if ptr_cast_may_retype_bytes(types, op.ty, result, true) {
                    self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
                }
                // Retyping a str/byte/void pointer into an unrelated nominal pointer type can
                // smuggle `&str` provenance past typed downstream sinks; preserving str/byte/void
                // pointer shape (e.g. `*const str -> *const u8` in `Arguments::from_str`) keeps
                // every downstream sink armed.
                if types.get(types.peeled(op.ty)).is_none()
                    || types.get(types.peeled(result)).is_none()
                    || (!self.operand_is_known_non_str(op)
                        && !is_dyn_downcast_to_str_or_string_ptr(types, op.ty, result)
                        && direct_ty_may_be_str_or_byte_ptr(types, op.ty)
                        && !direct_ty_may_be_str_or_byte_ptr(types, result))
                {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
                self.disqualify_dyn_principals(result);
                self.collect_escaped_enums(op.ty);
                self.collect_escaped_enums(result);
            }
            CastKind::Transmute => {
                self.scan_transmute(destination, op.ty, result, Some(op));
            }
            CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::Subtype => {}
        }
    }

    fn scan_transmute(
        &mut self,
        destination: &Place,
        from: TypeId,
        to: TypeId,
        op: Option<&Operand>,
    ) {
        let types = self.types();
        self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
        if ty_involves_ptr_or_byte(types, from) || ty_involves_ptr_or_byte(types, to) {
            self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
        }
        let known_non_str_ptr =
            op.is_some_and(|o| is_ptr_or_ref_ty(types, from) && self.operand_is_known_non_str(o));
        let pure_align_or_null = destination.projection.is_empty()
            && is_pure_align_or_null_exposed_local(self.func, self.reachable, destination.local);
        let preserves_str_byte_ptr_carrier = direct_ty_may_be_str_or_byte_ptr(types, from)
            && is_pure_str_or_byte_ptr_carrier(types, to);
        let identity_repr_cast = types_same_modulo_uninit_and_unit_array(types, from, to);
        if !known_non_str_ptr
            && !pure_align_or_null
            && !preserves_str_byte_ptr_carrier
            && !identity_repr_cast
            && ty_involves_str_or_byte_ptr(types, from)
            && ty_involves_int_or_raw_ptr(types, to)
        {
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
        }
        if ty_contains_ptr(types, to)
            && !ty_contains_ptr(types, from)
            && !op.is_some_and(is_small_const_addr)
        {
            self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
        }
        if types.peeled(from) != types.peeled(to) {
            if transmute_touches_candidate(types, from, to, RepresentationCandidate::String) {
                self.flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
            }
            if transmute_touches_candidate(types, from, to, RepresentationCandidate::Vec) {
                self.flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
            }
        }
        self.disqualify_dyn_principals(to);
        self.collect_escaped_enums(from);
        self.collect_escaped_enums(to);
    }

    fn scan_terminator(&mut self, block_in_loop: bool, terminator: &Terminator) {
        match terminator {
            Terminator::Goto(_) | Terminator::FalseEdge { .. } | Terminator::FalseUnwind { .. } => {
                self.raw_bytes = self.raw_bytes.saturating_add(4);
            }
            Terminator::Return => {
                self.has_return = true;
                self.raw_bytes = self.raw_bytes.saturating_add(8);
            }
            Terminator::Unreachable => {
                self.raw_bytes = self.raw_bytes.saturating_add(10);
            }
            Terminator::UnwindResume | Terminator::UnwindTerminate(_) => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.is_pure_leaf = false;
                self.raw_bytes = self.raw_bytes.saturating_add(10);
            }
            Terminator::Switch {
                discriminant,
                targets,
                ..
            } => {
                self.raw_bytes = self
                    .raw_bytes
                    .saturating_add(16 + (targets.len() as u64).saturating_mul(8));
                self.scan_operand(discriminant);
            }
            Terminator::Assert {
                condition,
                message,
                unwind,
                ..
            } => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.is_pure_leaf = false;
                let cleanup_cost = self.record_unwind(*unwind);
                self.raw_bytes = self.raw_bytes.saturating_add(20 + cleanup_cost);
                self.scan_operand(condition);
                self.scan_assert_message(message);
            }
            Terminator::Drop {
                place,
                unwind,
                glue,
                ..
            } => {
                self.scan_place(place, false);
                let cleanup_cost = self.record_unwind(*unwind);
                if !matches!(glue, DropGlue::None) {
                    self.flags.insert(ThinFlags::MAY_THROW);
                    self.is_pure_leaf = false;
                    self.raw_bytes = self.raw_bytes.saturating_add(16 + cleanup_cost);
                }
            }
            Terminator::Call(call) => {
                self.is_pure_leaf = false;
                self.scan_call(block_in_loop, call);
            }
        }
    }

    fn scan_call(&mut self, block_in_loop: bool, call: &Call) {
        let cleanup_cost = self.record_unwind(call.unwind);
        let is_nop = matches!(call.callee, Callee::Nop) && !call.semantic.is_host();
        if !is_nop {
            self.raw_bytes = self.raw_bytes.saturating_add(
                20 + (call.arguments.len() as u64).saturating_mul(2) + cleanup_cost,
            );
        }

        self.scan_place(&call.destination, true);
        for arg in &call.arguments {
            self.scan_operand(arg);
        }

        match &call.semantic {
            CallSemantic::Ordinary => {}
            CallSemantic::GlobalAllocator => {
                self.flags.insert(ThinFlags::HAS_GLOBAL_ALLOC);
                self.flags.insert(ThinFlags::HAS_NON_RC_ALLOC);
            }
            CallSemantic::RawParts => {
                self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
            }
            CallSemantic::Standard(op) => {
                if op.is_type_id_cmp() {
                    self.flags.insert(ThinFlags::HAS_TYPE_ID);
                }
            }
            CallSemantic::Host(payload) => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.scan_host_payload(payload);
                self.record_boundary_call_types(call);
            }
        }

        match &call.callee {
            Callee::Direct(target) => {
                if matches!(call.unwind, Unwind::Cleanup(_) | Unwind::Continue) {
                    self.flags.insert(ThinFlags::MAY_THROW);
                }
                match self.interns.str(target.link_name) {
                    Some(name) => {
                        self.record_direct_call_edge(name, block_in_loop, &call.arguments);
                        self.scan_direct_or_foreign_symbol(name, call);
                    }
                    None => {
                        self.flags.insert(ThinFlags::MAY_THROW);
                        if call_touches_str_or_byte_ptr(self.types(), call) {
                            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                        }
                    }
                }
            }
            Callee::Foreign { symbol, .. } => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.record_boundary_call_types(call);
                if self.call_passes_str_or_byte_raw_ptr(call) {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
                match self.interns.str(*symbol) {
                    Some(sym) => {
                        self.scan_direct_or_foreign_symbol(sym, call);
                        if !is_raw_alloc_shim_name(sym)
                            && !sym.contains("__rust_alloc_error_handler")
                            && ty_contains_ptr(self.types(), call.destination.ty)
                        {
                            self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
                        }
                    }
                    None => {
                        self.flags.insert(ThinFlags::USES_JS_PANIC_ERROR);
                        self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
                        if call_touches_str_or_byte_ptr(self.types(), call) {
                            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                        }
                    }
                }
            }
            Callee::Indirect { function, .. } => {
                self.scan_operand(function);
                self.flags.insert(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL);
                self.flags.insert(ThinFlags::MAY_THROW);
                if self.call_passes_str_or_byte_raw_ptr(call) {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            Callee::Virtual { .. } => {
                self.flags.insert(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL);
                self.flags.insert(ThinFlags::MAY_THROW);
                if self.call_passes_str_or_byte_raw_ptr(call) {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            Callee::Runtime { member, sysroot } => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.disqualify_call_dyn_types(call);
                if !*sysroot {
                    self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                    self.collect_call_escaped_enums(call);
                }
                self.scan_runtime_member(*member, call);
            }
            Callee::Intrinsic {
                name,
                types: intr_types,
                fallback,
            } => {
                if fallback.is_some() {
                    self.flags.insert(ThinFlags::MAY_THROW);
                }
                self.scan_intrinsic(*name, intr_types, call);
            }
            Callee::Nop => {}
        }
    }

    fn scan_host_payload(&mut self, payload: &HostPayload) {
        match payload {
            HostPayload::Block(_) | HostPayload::Extern(_) => {
                self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
            }
            HostPayload::Marker { section, .. } => {
                if let Some(sec) = self.interns.str(*section) {
                    if HostIntrinsic::from_section(sec).is_some_and(HostIntrinsic::is_host_box) {
                        self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                    }
                } else {
                    self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                }
            }
            HostPayload::Map { .. } => {}
        }
    }

    fn call_passes_str_or_byte_raw_ptr(&self, call: &Call) -> bool {
        let types = self.types();
        call.arguments.iter().any(|arg| {
            !self.operand_is_known_non_str(arg) && arg_carries_str_or_byte_raw_ptr(types, arg.ty)
        })
    }

    fn scan_direct_or_foreign_symbol(&mut self, name: &str, call: &Call) {
        if matches!(name, "js_panic_error" | "js_catch_unwind" | "catch_unwind") {
            self.flags.insert(ThinFlags::USES_JS_PANIC_ERROR);
        }
        if is_raw_alloc_shim_name(name) {
            self.flags.insert(ThinFlags::HAS_GLOBAL_ALLOC);
            self.flags.insert(ThinFlags::HAS_NON_RC_ALLOC);
        }
        let types = self.types();
        let raw_ptr_escape = call.semantic != CallSemantic::RawParts
            && !is_benign_raw_ptr_stdlib_op(name)
            && self.call_passes_str_or_byte_raw_ptr(call);
        if raw_ptr_escape
            || (is_str_prov_symbol(name) && call_touches_str_or_byte_ptr(types, call))
            || (is_ptr_addr_symbol(name)
                && call.arguments.first().is_some_and(|arg| {
                    !self.operand_is_known_non_str(arg) && raw_ptr_may_be_str_or_byte(types, arg.ty)
                }))
            || (is_ptr_cast_symbol(name)
                && call.arguments.first().is_some_and(|arg| {
                    !self.operand_is_known_non_str(arg)
                        && direct_ty_may_be_str_or_byte_ptr(types, arg.ty)
                })
                && !direct_ty_may_be_str_or_byte_ptr(types, call.destination.ty))
        {
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
        }
    }

    fn scan_runtime_member(&mut self, member: crate::jir::interns::StrId, call: &Call) {
        let Some(name) = self.interns.str(member) else {
            self.flags.insert(ThinFlags::USES_JS_PANIC_ERROR);
            self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
            return;
        };
        match name {
            "js_panic_error" | "js_catch_unwind" => {
                self.flags.insert(ThinFlags::USES_JS_PANIC_ERROR);
            }
            "alloc" | "alloc_zeroed" | "realloc" | "dealloc" => {
                self.flags.insert(ThinFlags::HAS_GLOBAL_ALLOC);
                self.flags.insert(ThinFlags::HAS_NON_RC_ALLOC);
            }
            "box" | "unref" | "tail_ref" | "tail_slice" => {
                self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
            }
            "scale" | "scale_scalar" | "unscale" | "unscale_scalar" | "unscale_uninit"
            | "unscale_1_ind" | "retype" | "read_byte" | "write_byte" => {
                self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
            }
            "str_bytes" => {
                self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
            }
            "addr" | "offset_from" | "ptr_eq" => {
                if call_touches_str_or_byte_ptr(self.types(), call)
                    && !call
                        .arguments
                        .iter()
                        .all(|arg| self.operand_is_known_non_str(arg))
                {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            "resolve_addr" => {
                self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
            }
            _ => {}
        }
    }

    fn scan_intrinsic(
        &mut self,
        name: crate::jir::interns::StrId,
        intr_types: &[TypeId],
        call: &Call,
    ) {
        self.disqualify_dyn_principals(call.destination.ty);
        for arg in &call.arguments {
            if is_mut_ptr_or_ref(self.types(), arg.ty) {
                self.disqualify_dyn_principals(arg.ty);
            }
        }
        let Some(sym) = self.interns.str(name) else {
            self.flags.insert(ThinFlags::MAY_THROW);
            self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
            return;
        };
        match sym {
            "catch_unwind" => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.flags.insert(ThinFlags::USES_JS_PANIC_ERROR);
            }
            "const_eval_select" => {
                self.flags.insert(ThinFlags::MAY_THROW);
            }
            "type_id" | "type_id_eq" => {
                self.flags.insert(ThinFlags::HAS_TYPE_ID);
            }
            "transmute" | "transmute_unchecked" => {
                if let [from, to] = intr_types {
                    self.scan_transmute(&call.destination, *from, *to, call.arguments.first());
                } else {
                    self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                    self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                    for &ty in intr_types {
                        self.disqualify_dyn_principals(ty);
                        self.collect_escaped_enums(ty);
                        if ty_contains_candidate_by_value(
                            self.types(),
                            ty,
                            RepresentationCandidate::String,
                        ) {
                            self.flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
                        }
                        if ty_contains_candidate_by_value(
                            self.types(),
                            ty,
                            RepresentationCandidate::Vec,
                        ) {
                            self.flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
                        }
                    }
                    self.collect_call_escaped_enums(call);
                }
            }
            "copy_nonoverlapping"
            | "copy"
            | "write_bytes"
            | "read_unaligned"
            | "write_unaligned"
            | "unaligned_volatile_load"
            | "unaligned_volatile_store"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "volatile_set_memory"
            | "compare_bytes"
            | "aggregate_raw_ptr"
            | "raw_eq" => {
                self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr" | "ptr_guaranteed_cmp" => {
                let types = self.types();
                let all_known_non_str = !call.arguments.is_empty()
                    && call
                        .arguments
                        .iter()
                        .all(|arg| self.operand_is_known_non_str(arg));
                if !all_known_non_str
                    && ((intr_types.is_empty() && call.arguments.is_empty())
                        || intr_types
                            .iter()
                            .any(|&ty| pointee_ty_may_be_str_or_byte(types, ty))
                        || call
                            .arguments
                            .iter()
                            .any(|arg| direct_ty_may_be_str_or_byte_ptr(types, arg.ty)))
                {
                    self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
                }
            }
            other
                if other.contains("exposed_provenance")
                    && !call.arguments.first().is_some_and(is_small_const_addr) =>
            {
                self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
            }
            _ => {}
        }
    }

    fn record_direct_call_edge(&mut self, name: &str, block_in_loop: bool, args: &[Operand]) {
        let mut arg_mask: u16 = 0;
        for (idx, arg) in args.iter().enumerate().take(16) {
            if matches!(
                arg.kind,
                OperandKind::Constant(_) | OperandKind::RuntimeCheck(_)
            ) {
                arg_mask |= 1u16 << idx;
            }
        }
        let entry = self
            .call_edges
            .entry(JsName::new(name.to_owned()))
            .or_insert((false, 0, 0));
        entry.0 |= block_in_loop;
        entry.1 |= arg_mask;
        entry.2 = entry.2.saturating_add(1);
    }

    fn record_unwind(&mut self, unwind: Unwind) -> u64 {
        if matches!(unwind, Unwind::Cleanup(_)) {
            self.flags.insert(ThinFlags::HAS_CLEANUP);
            self.flags.insert(ThinFlags::MAY_THROW);
            self.is_pure_leaf = false;
            12
        } else {
            0
        }
    }

    fn record_boundary_call_types(&mut self, call: &Call) {
        self.disqualify_call_dyn_types(call);
        self.collect_call_escaped_enums(call);
    }

    fn disqualify_call_dyn_types(&mut self, call: &Call) {
        self.disqualify_dyn_principals(call.destination.ty);
        for arg in &call.arguments {
            self.disqualify_dyn_principals(arg.ty);
        }
    }

    fn collect_call_escaped_enums(&mut self, call: &Call) {
        self.collect_escaped_enums(call.destination.ty);
        for arg in &call.arguments {
            self.collect_escaped_enums(arg.ty);
        }
    }

    fn scan_assert_message(&mut self, message: &AssertMessage) {
        message.for_each_operand(|op| self.scan_operand(op));
    }

    fn scan_operand(&mut self, operand: &Operand) {
        match &operand.kind {
            OperandKind::Copy(place) | OperandKind::Move(place) => self.scan_place(place, false),
            OperandKind::Constant(constant) => self.scan_constant(constant, operand.ty),
            OperandKind::RuntimeCheck(_) => {}
        }
    }

    fn scan_constant(&mut self, constant: &Constant, ty: TypeId) {
        let types = self.types();
        match constant {
            Constant::ZeroSized | Constant::String(_) => {}
            Constant::Scalar { bits, .. } => {
                if *bits >= 4096 && ty_contains_ptr(types, ty) {
                    self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
                }
            }
            Constant::Pointer { target, .. } => {
                if matches!(target, GlobalReference::Type(_)) {
                    self.flags.insert(ThinFlags::HAS_TYPE_ID);
                }
            }
            Constant::Memory(tree) => {
                scan_const_tree(tree, &mut self.flags, false);
                if !const_tree_is_zero_container(tree) {
                    if ty_contains_candidate_by_value(types, ty, RepresentationCandidate::String) {
                        self.flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
                    }
                    if ty_contains_candidate_by_value(types, ty, RepresentationCandidate::Vec) {
                        self.flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
                    }
                }
            }
        }
    }

    fn scan_place(&mut self, place: &Place, is_write: bool) {
        let types = self.types();
        let mut cur_ty = self.func.locals.get(place.local).map(|local| local.ty);
        for proj in &place.projection {
            match proj {
                Projection::Deref => {
                    if is_write {
                        self.is_pure_leaf = false;
                    }
                    cur_ty = cur_ty.and_then(|ty| types.pointee(ty));
                }
                Projection::Field { ty, .. } => {
                    if let Some(container_ty) = cur_ty {
                        self.check_direct_container_ty(container_ty);
                        if union_has_int_and_ptr(types, container_ty) && ty_contains_ptr(types, *ty)
                        {
                            self.flags.insert(ThinFlags::HAS_INT_TO_PTR);
                        }
                    }
                    cur_ty = Some(*ty);
                }
                Projection::Index(_) | Projection::ConstantIndex { .. } => {
                    cur_ty = cur_ty.and_then(|ty| seq_element_ty(types, ty));
                }
                Projection::OpaqueCast(ty) | Projection::UnwrapUnsafeBinder(ty) => {
                    cur_ty = Some(*ty);
                }
                Projection::Downcast { .. } | Projection::Subslice { .. } => {}
            }
        }
    }

    fn check_direct_container_ty(&mut self, ty: TypeId) {
        if let Some(desc) = self.types().get(ty) {
            match desc.candidate() {
                RepresentationCandidate::String => {
                    self.flags.insert(ThinFlags::TOUCHES_STRING_INTERNALS);
                }
                RepresentationCandidate::Vec => {
                    self.flags.insert(ThinFlags::TOUCHES_VEC_INTERNALS);
                }
                _ => {}
            }
        }
    }

    /// Iteratively walks `ty` through pointers and structural fields to record any reachable
    /// `TypeKind::Dynamic { principal: Some(def), .. }` in `dyn_disqualified`.
    fn disqualify_dyn_principals(&mut self, ty: TypeId) {
        if !self.visited_dyn.insert(ty) {
            return;
        }
        let types = self.types();
        self.type_stack.clear();
        self.type_stack.push(ty);
        while let Some(cur) = self.type_stack.pop() {
            let Some(desc) = types.get(cur) else {
                continue;
            };
            match &desc.kind {
                TypeKind::Dynamic {
                    principal: Some(def),
                    ..
                } => {
                    self.dyn_disqualified.insert(*def);
                }
                TypeKind::Tuple(elems) => {
                    for &elem in elems.iter().rev() {
                        if self.visited_dyn.insert(elem) {
                            self.type_stack.push(elem);
                        }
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
                } => {
                    if self.visited_dyn.insert(*element) {
                        self.type_stack.push(*element);
                    }
                }
                TypeKind::Adt { kind, .. } => match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for field in fields.iter().rev() {
                            if self.visited_dyn.insert(field.ty) {
                                self.type_stack.push(field.ty);
                            }
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for variant in variants.iter().rev() {
                            for field in variant.fields.iter().rev() {
                                if self.visited_dyn.insert(field.ty) {
                                    self.type_stack.push(field.ty);
                                }
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                },
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &upvar in upvars.iter().rev() {
                        if self.visited_dyn.insert(upvar) {
                            self.type_stack.push(upvar);
                        }
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for saved in coro.saved_locals.iter().rev() {
                        if self.visited_dyn.insert(saved.ty) {
                            self.type_stack.push(saved.ty);
                        }
                    }
                    for &upvar in coro.upvars.iter().rev() {
                        if self.visited_dyn.insert(upvar) {
                            self.type_stack.push(upvar);
                        }
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic {
                    principal: None, ..
                }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    /// Iteratively walks `ty` and records every reachable enum `TypeId` in `enum_escapes`.
    fn collect_escaped_enums(&mut self, ty: TypeId) {
        if !self.visited_enum.insert(ty) {
            return;
        }
        let types = self.types();
        self.type_stack.clear();
        self.type_stack.push(ty);
        while let Some(cur) = self.type_stack.pop() {
            let Some(desc) = types.get(cur) else {
                continue;
            };
            if desc.js.enum_repr.is_some()
                || matches!(
                    desc.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    }
                )
            {
                self.enum_escapes.insert(cur);
            }
            if desc.js.peeled != cur && self.visited_enum.insert(desc.js.peeled) {
                self.type_stack.push(desc.js.peeled);
            }
            if let Some(transparent) = desc.js.transparent {
                if self.visited_enum.insert(transparent.ty) {
                    self.type_stack.push(transparent.ty);
                }
            }
            if let Some(tail) = desc.js.unsized_tail {
                if self.visited_enum.insert(tail.ty) {
                    self.type_stack.push(tail.ty);
                }
            }
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    for &elem in elems.iter().rev() {
                        if self.visited_enum.insert(elem) {
                            self.type_stack.push(elem);
                        }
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
                } => {
                    if self.visited_enum.insert(*element) {
                        self.type_stack.push(*element);
                    }
                }
                TypeKind::Adt { args, kind, .. } => {
                    for &arg in args.iter().rev() {
                        if self.visited_enum.insert(arg) {
                            self.type_stack.push(arg);
                        }
                    }
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for field in fields.iter().rev() {
                                if self.visited_enum.insert(field.ty) {
                                    self.type_stack.push(field.ty);
                                }
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants.iter().rev() {
                                for field in variant.fields.iter().rev() {
                                    if self.visited_enum.insert(field.ty) {
                                        self.type_stack.push(field.ty);
                                    }
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    for &upvar in upvars.iter().rev() {
                        if self.visited_enum.insert(upvar) {
                            self.type_stack.push(upvar);
                        }
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for saved in coro.saved_locals.iter().rev() {
                        if self.visited_enum.insert(saved.ty) {
                            self.type_stack.push(saved.ty);
                        }
                    }
                    for &upvar in coro.upvars.iter().rev() {
                        if self.visited_enum.insert(upvar) {
                            self.type_stack.push(upvar);
                        }
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
            }
        }
    }

    fn finish(mut self, reachable_blocks: usize) -> ThinSummary {
        if self.is_pure_leaf
            && !self.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
            && !self.flags.contains(ThinFlags::MAY_THROW)
            && !self.flags.contains(ThinFlags::HAS_CLEANUP)
        {
            self.flags.insert(ThinFlags::IS_PURE_LEAF);
        }
        if !self.has_return {
            self.flags.insert(ThinFlags::IS_DIVERGING);
        }
        let call_edges = self
            .call_edges
            .into_iter()
            .map(
                |(callee, (in_loop, const_arg_mask, call_count))| ThinCallEdge {
                    callee,
                    in_loop,
                    const_arg_mask,
                    call_count,
                },
            )
            .collect();
        let est_bytes = (self.raw_bytes.saturating_mul(3) / 2).min(u32::MAX as u64) as u32;
        ThinSummary {
            format: THIN_SUMMARY_FORMAT,
            flags: self.flags,
            inline_hint: self.func.signature.abi.inline,
            block_count: reachable_blocks.min(u16::MAX as usize) as u16,
            op_count: self.op_count.min(u32::from(u16::MAX)) as u16,
            est_bytes,
            param_count: self.func.signature.abi.parameters.min(255) as u8,
            call_edges,
            dyn_disqualified_traits: self.dyn_disqualified.into_iter().collect(),
            vtable_fact: None,
            enum_escape_types: self.enum_escapes.into_iter().collect(),
            drop_glue_ty: self.func.semantic.drop_glue_ty(),
        }
    }
}

// -------------------------------------------------------------------------------------------
// Iterative ConstTree and TypeTable helpers
// -------------------------------------------------------------------------------------------

fn scan_const_tree(root: &ConstTree, flags: &mut ThinFlags, is_static_init: bool) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Dyn { data, .. } => {
                flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                stack.push(data);
            }
            ConstTree::Global { target, .. } => match target {
                GlobalReference::Function(_) if is_static_init => {
                    flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                }
                GlobalReference::Type(_) => {
                    flags.insert(ThinFlags::HAS_TYPE_ID);
                }
                GlobalReference::Function(_) | GlobalReference::Static(_) => {}
            },
            ConstTree::Address(address) | ConstTree::SliceAddress { address, .. } => {
                if *address >= 4096 {
                    flags.insert(ThinFlags::HAS_INT_TO_PTR);
                }
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(items)
            | ConstTree::Variant { fields: items, .. }
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
        }
    }
}

fn const_tree_is_zero_container(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit | ConstTree::Address(_) => {}
            ConstTree::Scalar { bits: 0, .. } => {}
            ConstTree::Aggregate(fields) => stack.extend(fields.iter()),
            _ => return false,
        }
    }
    true
}

fn rvalue_est_bytes(value: &Rvalue) -> u64 {
    match value {
        Rvalue::Aggregate { operands, .. } => 10 + (operands.len() as u64).saturating_mul(3),
        Rvalue::Repeat { .. } => 12,
        _ => 10,
    }
}

const fn is_js_boundary_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::JsExport
            | BodySemantic::JsExportUnchecked
            | BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
    )
}

fn is_raw_alloc_shim_name(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

fn is_str_prov_symbol(name: &str) -> bool {
    name.contains("offset_from")
        || name.contains("ptr_eq")
        || name.contains("ptr$eq")
        || name.contains("addr_eq")
        || name.contains("sub_ptr")
        || name.contains("substr_range")
        || name.contains("subslice_range")
        || name.contains("element_offset")
        || name.contains("expose_provenance")
        || name.contains("expose_addr")
        || name.contains("new_pointer")
        || name.contains("Pointer$fmt")
}

/// Whether a mangled `mires` link name ends in the function/method name `method` (either a free
/// function `...$<method>$h...` or an inherent/trait method `..._impl_N_<method>$h...`).
fn has_mangled_method(name: &str, method: &str) -> bool {
    let base = match name.rfind("$h") {
        Some(pos) => &name[..pos],
        None => name,
    };
    if base == method {
        return true;
    }
    base.strip_suffix(method)
        .is_some_and(|prefix| prefix.ends_with('$') || prefix.ends_with('_'))
}

/// Core/alloc raw-pointer constructors, offsets, null checks, and typed memory accesses that
/// cannot observe pointer address provenance on their own.
fn is_benign_raw_ptr_stdlib_op(name: &str) -> bool {
    if name.starts_with("core$ptr$drop_in_place") || name.starts_with("alloc$alloc$mires_typed_") {
        return true;
    }
    let is_core_ptr_or_slice = name.starts_with("core$ptr$") || name.starts_with("core$slice$");
    if !is_core_ptr_or_slice {
        return false;
    }
    if is_str_prov_symbol(name) || is_ptr_addr_symbol(name) {
        return false;
    }
    [
        "new",
        "new_unchecked",
        "as_ptr",
        "as_mut_ptr",
        "as_non_null_ptr",
        "cast",
        "cast_const",
        "cast_mut",
        "dangling",
        "from_ref",
        "from_mut",
        "as_ref",
        "as_mut",
        "is_null",
        "read",
        "read_unaligned",
        "read_volatile",
        "write",
        "write_unaligned",
        "write_volatile",
        "write_bytes",
        "copy",
        "copy_to",
        "copy_to_nonoverlapping",
        "copy_from",
        "copy_from_nonoverlapping",
        "copy_nonoverlapping",
        "add",
        "sub",
        "offset",
        "byte_add",
        "byte_sub",
        "byte_offset",
        "wrapping_add",
        "wrapping_sub",
        "wrapping_offset",
        "wrapping_byte_add",
        "wrapping_byte_sub",
        "wrapping_byte_offset",
        "slice_from_raw_parts",
        "slice_from_raw_parts_mut",
        "from_raw_parts",
        "from_raw_parts_mut",
        "metadata",
        "len",
        "is_empty",
    ]
    .iter()
    .any(|method| has_mangled_method(name, method))
}

fn is_ptr_addr_symbol(name: &str) -> bool {
    has_mangled_method(name, "addr")
}

fn is_ptr_cast_symbol(name: &str) -> bool {
    (name.contains("ptr$") || name.contains("NonNull")) && has_mangled_method(name, "cast")
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LocalPtrOrigin {
    Unassigned,
    KnownNonStr,
    UnknownOrStr,
}

impl LocalPtrOrigin {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unassigned, x) | (x, Self::Unassigned) => x,
            (Self::KnownNonStr, Self::KnownNonStr) => Self::KnownNonStr,
            _ => Self::UnknownOrStr,
        }
    }
}

fn is_null_ptr_operand(op: &Operand) -> bool {
    matches!(
        op.kind,
        OperandKind::Constant(
            Constant::Scalar { bits: 0, .. }
                | Constant::Memory(ConstTree::Address(0) | ConstTree::Scalar { bits: 0, .. })
        )
    )
}

fn operand_is_known_non_str(op: &Operand, origins: &[LocalPtrOrigin], types: &TypeTable) -> bool {
    if is_null_ptr_operand(op) || !direct_ty_may_be_str_or_byte_ptr(types, op.ty) {
        return true;
    }
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) if place.projection.is_empty() => {
            origins
                .get(place.local.0 as usize)
                .is_some_and(|&origin| origin == LocalPtrOrigin::KnownNonStr)
        }
        _ => false,
    }
}

/// Computes a conservative per-local provenance lattice over reachable MIR blocks so type-erased
/// debug alignment/null checks (`Box<Query> -> *const Query -> *const () -> usize`) remain
/// recognizable as `KnownNonStr` while any str/byte/void parameter or mixed control-flow join
/// fails closed to `UnknownOrStr`.
fn compute_local_ptr_origins(
    func: &FnBody,
    reachable: &[BlockId],
    types: &TypeTable,
) -> Vec<LocalPtrOrigin> {
    let n = func.locals.len();
    let mut origins = vec![LocalPtrOrigin::Unassigned; n];
    let arg_count = func.signature.arguments.len();
    for (idx, slot) in origins.iter_mut().enumerate().take(arg_count + 1).skip(1) {
        if let Some(local) = func.locals.get(LocalId(idx as u32)) {
            *slot = if !direct_ty_may_be_str_or_byte_ptr(types, local.ty) {
                LocalPtrOrigin::KnownNonStr
            } else {
                LocalPtrOrigin::UnknownOrStr
            };
        }
    }

    // Any local whose address is taken mutably or modified through a field/deref projection
    // fails closed to `UnknownOrStr`.
    for &bid in reachable {
        let Some(block) = func.blocks.get(bid) else {
            continue;
        };
        for stmt in &block.statements {
            if let StatementKind::Assign { destination, value } = &stmt.kind {
                if !destination.projection.is_empty() {
                    if let Some(slot) = origins.get_mut(destination.local.0 as usize) {
                        *slot = LocalPtrOrigin::UnknownOrStr;
                    }
                }
                match value {
                    Rvalue::Reference {
                        kind: BorrowKind::Mutable | BorrowKind::TwoPhase,
                        place,
                    }
                    | Rvalue::Reborrow {
                        mutable: true,
                        place,
                    }
                    | Rvalue::RawPointer {
                        kind: RawPointerKind::Mutable,
                        place,
                    } if place.projection.is_empty() => {
                        if let Some(slot) = origins.get_mut(place.local.0 as usize) {
                            *slot = LocalPtrOrigin::UnknownOrStr;
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Terminator::Call(call) = &block.terminator {
            if !call.destination.projection.is_empty() {
                if let Some(slot) = origins.get_mut(call.destination.local.0 as usize) {
                    *slot = LocalPtrOrigin::UnknownOrStr;
                }
            }
        }
    }

    for _ in 0..4 {
        let mut changed = false;
        for &bid in reachable {
            let Some(block) = func.blocks.get(bid) else {
                continue;
            };
            for stmt in &block.statements {
                let StatementKind::Assign { destination, value } = &stmt.kind else {
                    continue;
                };
                if !destination.projection.is_empty() {
                    continue;
                }
                let rhs = match value {
                    Rvalue::Use(op)
                    | Rvalue::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        value: op,
                        ..
                    }
                    | Rvalue::WrapUnsafeBinder(op) => {
                        if operand_is_known_non_str(op, &origins, types) {
                            LocalPtrOrigin::KnownNonStr
                        } else {
                            LocalPtrOrigin::UnknownOrStr
                        }
                    }
                    Rvalue::Cast {
                        kind: CastKind::Transmute,
                        value: op,
                        ..
                    } => {
                        if is_ptr_or_ref_ty(types, op.ty)
                            && operand_is_known_non_str(op, &origins, types)
                        {
                            LocalPtrOrigin::KnownNonStr
                        } else {
                            LocalPtrOrigin::UnknownOrStr
                        }
                    }
                    Rvalue::Reference { place, .. }
                    | Rvalue::Reborrow { place, .. }
                    | Rvalue::RawPointer { place, .. } => {
                        if !pointee_ty_may_be_str_or_byte(types, place.ty) {
                            LocalPtrOrigin::KnownNonStr
                        } else {
                            LocalPtrOrigin::UnknownOrStr
                        }
                    }
                    Rvalue::CopyForDeref(place) => {
                        if !direct_ty_may_be_str_or_byte_ptr(types, place.ty)
                            || (place.projection.is_empty()
                                && origins.get(place.local.0 as usize)
                                    == Some(&LocalPtrOrigin::KnownNonStr))
                        {
                            LocalPtrOrigin::KnownNonStr
                        } else {
                            LocalPtrOrigin::UnknownOrStr
                        }
                    }
                    _ => LocalPtrOrigin::UnknownOrStr,
                };
                if let Some(slot) = origins.get_mut(destination.local.0 as usize) {
                    let next = slot.join(rhs);
                    if next != *slot {
                        *slot = next;
                        changed = true;
                    }
                }
            }
            if let Terminator::Call(call) = &block.terminator {
                if call.destination.projection.is_empty() {
                    let rhs = if !direct_ty_may_be_str_or_byte_ptr(types, call.destination.ty) {
                        LocalPtrOrigin::KnownNonStr
                    } else {
                        LocalPtrOrigin::UnknownOrStr
                    };
                    if let Some(slot) = origins.get_mut(call.destination.local.0 as usize) {
                        let next = slot.join(rhs);
                        if next != *slot {
                            *slot = next;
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

    for slot in &mut origins {
        if *slot == LocalPtrOrigin::Unassigned {
            *slot = LocalPtrOrigin::UnknownOrStr;
        }
    }
    origins
}

fn operand_reads_local(op: &Operand, local: LocalId) -> bool {
    match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => place.local == local,
        OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => false,
    }
}

fn operand_const_bits(op: &Operand) -> Option<u128> {
    match op.kind {
        OperandKind::Constant(Constant::Scalar { bits, .. }) => Some(bits),
        _ => None,
    }
}

/// Returns `true` only when `dest` is a single-assignment non-return local whose every use in
/// `reachable` is a pure small-alignment mask (`& <= 63`, `% pow2 <= 64`) or null check (`== 0` /
/// `!= 0`). Fails closed to `false` on any call, return, escape, subtraction, or address-taking.
fn is_pure_align_or_null_exposed_local(
    func: &FnBody,
    reachable: &[BlockId],
    dest: LocalId,
) -> bool {
    if dest.0 == 0 || (dest.0 as usize) <= func.signature.arguments.len() {
        return false;
    }
    let mut writes = 0usize;
    let mut saw_safe_use = false;
    for &bid in reachable {
        let Some(block) = func.blocks.get(bid) else {
            continue;
        };
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
                StatementKind::SetDiscriminant { place, .. } => {
                    if place.local == dest {
                        return false;
                    }
                }
                StatementKind::Assume(op) => {
                    if operand_reads_local(op, dest) {
                        return false;
                    }
                }
                StatementKind::CopyNonOverlapping {
                    source,
                    destination,
                    count,
                } => {
                    if operand_reads_local(source, dest)
                        || operand_reads_local(destination, dest)
                        || operand_reads_local(count, dest)
                    {
                        return false;
                    }
                }
                StatementKind::Assign { destination, value } => {
                    if destination.local == dest {
                        if !destination.projection.is_empty() {
                            return false;
                        }
                        writes += 1;
                        if writes > 1 {
                            return false;
                        }
                    }
                    match value {
                        Rvalue::Binary { op, left, right }
                            if operand_reads_local(left, dest)
                                || operand_reads_local(right, dest) =>
                        {
                            let (lhs_match, rhs_match) = (
                                operand_reads_local(left, dest),
                                operand_reads_local(right, dest),
                            );
                            if lhs_match && rhs_match {
                                return false;
                            }
                            let (used, other) = if lhs_match {
                                (left, right)
                            } else {
                                (right, left)
                            };
                            let empty_proj = matches!(
                                &used.kind,
                                OperandKind::Copy(p) | OperandKind::Move(p)
                                    if p.projection.is_empty()
                            );
                            if !empty_proj {
                                return false;
                            }
                            let safe = match (op, operand_const_bits(other)) {
                                (BinaryOp::BitAnd, Some(mask)) => mask <= 63,
                                (BinaryOp::Rem, Some(align)) => {
                                    lhs_match && align > 0 && align <= 64 && align.is_power_of_two()
                                }
                                (BinaryOp::Eq | BinaryOp::Ne, Some(0)) => true,
                                _ => false,
                            };
                            if !safe {
                                return false;
                            }
                            saw_safe_use = true;
                        }
                        Rvalue::Use(op)
                        | Rvalue::Repeat { value: op, .. }
                        | Rvalue::Unary { value: op, .. }
                        | Rvalue::WrapUnsafeBinder(op)
                        | Rvalue::Cast { value: op, .. } => {
                            if operand_reads_local(op, dest) {
                                return false;
                            }
                        }
                        Rvalue::Binary { .. } => {}
                        Rvalue::Reference { place, .. }
                        | Rvalue::Reborrow { place, .. }
                        | Rvalue::RawPointer { place, .. }
                        | Rvalue::Discriminant(place)
                        | Rvalue::CopyForDeref(place) => {
                            if place.local == dest {
                                return false;
                            }
                        }
                        Rvalue::Aggregate { operands, .. } => {
                            if operands.iter().any(|op| operand_reads_local(op, dest)) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        match &block.terminator {
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
            Terminator::Switch { discriminant, .. } => {
                if operand_reads_local(discriminant, dest) {
                    return false;
                }
            }
            Terminator::Assert {
                condition, message, ..
            } => {
                if operand_reads_local(condition, dest) {
                    return false;
                }
                let mut used = false;
                message.for_each_operand(|op| {
                    if operand_reads_local(op, dest) {
                        used = true;
                    }
                });
                if used {
                    return false;
                }
            }
            Terminator::Drop { place, .. } => {
                if place.local == dest {
                    return false;
                }
            }
            Terminator::Call(call) => {
                if call.destination.local == dest
                    || call
                        .arguments
                        .iter()
                        .any(|arg| operand_reads_local(arg, dest))
                {
                    return false;
                }
                if let Callee::Indirect { function, .. } = &call.callee {
                    if operand_reads_local(function, dest) {
                        return false;
                    }
                }
            }
        }
    }
    writes == 1 && saw_safe_use
}

fn is_ptr_or_ref_ty(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::RawPointer { .. } | TypeKind::Reference { .. } => return true,
            TypeKind::Adt { meta, .. } if meta.candidate == RepresentationCandidate::Box => {
                return true;
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                meta,
                ..
            } if meta.abi == NominalAbi::Transparent => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                    ty = only.ty;
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

/// Whether `ty` is purely a str/byte/void pointer or reference carrier (including transparent
/// single-field wrappers such as `NonNull<u8>`), with no integer representation exposed.
fn is_pure_str_or_byte_ptr_carrier(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::RawPointer { .. } | TypeKind::Reference { .. } => {
                return direct_ty_may_be_str_or_byte_ptr(types, peeled);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                meta,
                ..
            } if meta.abi == NominalAbi::Transparent => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                    ty = only.ty;
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

/// Peels `MaybeUninit`-shaped unions (one non-ZST field), single-element `[T; 1]` arrays,
/// transparent wrappers, and `types.peeled` so structural identity transmutes (`T <->
/// MaybeUninit<T>`, `T <-> [T; 1]`, `[T; N] <-> [MaybeUninit<T>; N]`) are recognized soundly.
fn peel_uninit_and_unit_array(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return peeled;
        };
        match &desc.kind {
            TypeKind::Array { element, length: 1 } => {
                ty = *element;
            }
            TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            } => {
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                    ty = only.ty;
                } else {
                    return peeled;
                }
            }
            _ => return peeled,
        }
    }
    types.peeled(ty)
}

fn types_same_modulo_uninit_and_unit_array(types: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let mut stack = vec![(a, b)];
    let mut steps = 0usize;
    while let Some((lhs, rhs)) = stack.pop() {
        steps += 1;
        if steps > 64 {
            return false;
        }
        let pa = peel_uninit_and_unit_array(types, lhs);
        let pb = peel_uninit_and_unit_array(types, rhs);
        if pa == pb {
            continue;
        }
        let (Some(da), Some(db)) = (types.get(pa), types.get(pb)) else {
            return false;
        };
        match (&da.kind, &db.kind) {
            (
                TypeKind::Array {
                    element: ea,
                    length: la,
                },
                TypeKind::Array {
                    element: eb,
                    length: lb,
                },
            ) if la == lb => {
                stack.push((*ea, *eb));
            }
            (TypeKind::Tuple(ea), TypeKind::Tuple(eb)) if ea.len() == eb.len() => {
                for (&x, &y) in ea.iter().zip(eb.iter()) {
                    stack.push((x, y));
                }
            }
            _ => return false,
        }
    }
    true
}

/// Whether `PtrToPtr` is a `dyn Any` downcast to `*const &str` or `*const String` (as in
/// `std::panic::PanicHookInfo::payload_as_str`), which yields a normal `&str`/`String` pointer
/// rather than smuggling raw string bytes past typed downstream sinks.
fn is_dyn_downcast_to_str_or_string_ptr(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let Some(TypeKind::RawPointer { pointee: src_p, .. }) =
        types.get(types.peeled(from)).map(|d| &d.kind)
    else {
        return false;
    };
    if !matches!(
        types.get(types.peeled(*src_p)).map(|d| &d.kind),
        Some(TypeKind::Dynamic { .. })
    ) {
        return false;
    }
    let Some(TypeKind::RawPointer { pointee: dst_p, .. }) =
        types.get(types.peeled(to)).map(|d| &d.kind)
    else {
        return false;
    };
    let dst_peeled = types.peeled(*dst_p);
    match types.get(dst_peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt { meta, .. }) => meta.candidate == RepresentationCandidate::String,
        Some(TypeKind::Reference { pointee, .. }) => matches!(
            types.get(types.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        ),
        _ => false,
    }
}

/// Whether `ty` carries a str/byte/void/opaque raw pointer directly, via a transparent wrapper
/// (`NonNull<u8>`), via reference (`&*const u8`), or as a slice/array of them (`&[*const u8]`).
///
/// Safe `&str`, `String`, `Box<T>`, `&[u8]`, `&&str`, `core::fmt::Arguments`, and non-byte raw
/// pointers (`*const Statement`, `*const &str`) return `false`. Fails closed on missing `TypeId`.
fn arg_carries_str_or_byte_raw_ptr(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..16 {
        let Some(raw_desc) = types.get(ty) else {
            return true;
        };
        if matches!(
            &raw_desc.kind,
            TypeKind::Adt { meta, .. } if meta.candidate == RepresentationCandidate::Box
        ) {
            return false;
        }
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::RawPointer { .. } => return direct_ty_may_be_str_or_byte_ptr(types, peeled),
            TypeKind::Reference { pointee, .. }
            | TypeKind::Slice(pointee)
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Pattern(pointee) => {
                ty = *pointee;
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                meta,
                ..
            } => {
                if meta.candidate == RepresentationCandidate::Box {
                    return false;
                }
                if meta.abi == NominalAbi::Transparent {
                    let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                    if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                        ty = only.ty;
                        continue;
                    }
                }
                return false;
            }
            TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            } => return true,
            _ => return false,
        }
    }
    true
}

const fn is_ptr_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_small_const_addr(op: &Operand) -> bool {
    matches!(
        op.kind,
        OperandKind::Constant(Constant::Scalar { bits, .. }) if bits < 4096
    )
}

fn raw_ptr_may_be_str_or_byte(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    match types.get(peeled).map(|d| &d.kind) {
        None => true,
        Some(TypeKind::RawPointer { .. }) => direct_ty_may_be_str_or_byte_ptr(types, peeled),
        _ => false,
    }
}

fn direct_ty_may_be_str_or_byte_ptr(types: &TypeTable, ty: TypeId) -> bool {
    ty_may_be_str_or_byte_ptr_inner(types, ty, false)
}

fn pointee_ty_may_be_str_or_byte(types: &TypeTable, ty: TypeId) -> bool {
    ty_may_be_str_or_byte_ptr_inner(types, ty, true)
}

/// Sound iterative check of whether `ty` can directly hold or point to `&str` / `String` / byte /
/// type-erased-void / opaque / union storage without recursing into fields of arbitrary nominal
/// structs (so `*const Statement`, `Vec<Statement>::as_ptr`, `*const String`, and `*const &str`
/// return `false`). Fails closed to `true` on missing `TypeId` or depth overflow.
fn ty_may_be_str_or_byte_ptr_inner(
    types: &TypeTable,
    mut ty: TypeId,
    mut crossed_indirection: bool,
) -> bool {
    let mut crossed_raw_or_seq = false;
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.js.byte_element {
            return crossed_indirection;
        }
        match &desc.kind {
            TypeKind::Str | TypeKind::Foreign(_) | TypeKind::Dynamic { .. } | TypeKind::Opaque => {
                return true;
            }
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            } => return crossed_indirection,
            TypeKind::Tuple(fields) => return crossed_indirection && fields.is_empty(),
            TypeKind::Reference { pointee, .. } => {
                if crossed_raw_or_seq {
                    return false;
                }
                crossed_indirection = true;
                ty = *pointee;
            }
            TypeKind::RawPointer { pointee, .. } => {
                if crossed_raw_or_seq {
                    return false;
                }
                crossed_indirection = true;
                crossed_raw_or_seq = true;
                ty = *pointee;
            }
            TypeKind::Slice(element) => {
                crossed_indirection = true;
                crossed_raw_or_seq = true;
                ty = *element;
            }
            TypeKind::Array { element, .. } => {
                crossed_raw_or_seq = true;
                ty = *element;
            }
            TypeKind::Pattern(inner) => {
                ty = *inner;
            }
            TypeKind::Adt {
                args, kind, meta, ..
            } => {
                if meta.candidate == RepresentationCandidate::String {
                    return !crossed_raw_or_seq;
                }
                if meta.candidate == RepresentationCandidate::Box {
                    if crossed_raw_or_seq {
                        return false;
                    }
                    crossed_indirection = true;
                    crossed_raw_or_seq = true;
                    let Some(&inner) = args.first() else {
                        return true;
                    };
                    ty = inner;
                    continue;
                }
                match kind {
                    AdtKind::Opaque | AdtKind::Union { .. } => return true,
                    AdtKind::Enum { variants, .. } => {
                        return crossed_indirection && variants.is_empty();
                    }
                    AdtKind::Struct { fields, .. } => {
                        if let Some(tail) = desc.js.unsized_tail {
                            crossed_indirection = true;
                            ty = tail.ty;
                            continue;
                        }
                        if meta.abi == NominalAbi::Transparent {
                            let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                            if let (Some(only), None) = (non_zst.next(), non_zst.next()) {
                                ty = only.ty;
                                continue;
                            }
                        }
                        return false;
                    }
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. } => return false,
        }
    }
    true
}

fn call_touches_str_or_byte_ptr(types: &TypeTable, call: &Call) -> bool {
    direct_ty_may_be_str_or_byte_ptr(types, call.destination.ty)
        || call
            .arguments
            .iter()
            .any(|arg| direct_ty_may_be_str_or_byte_ptr(types, arg.ty))
}

fn is_mut_ptr_or_ref(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

fn seq_element_ty(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => Some(*element),
        _ => None,
    }
}

fn peel_unsize_pointee(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        match &types.get(peeled)?.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(types.peeled(*pointee));
            }
            TypeKind::Adt { kind, .. } => {
                let fields = match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.as_slice()
                    }
                    AdtKind::Enum { variants, .. } if variants.len() == 1 => {
                        variants[0].fields.as_slice()
                    }
                    AdtKind::Enum { .. } | AdtKind::Opaque => return Some(peeled),
                };
                let mut non_zst = fields.iter().filter(|f| !types.is_zst(f.ty));
                let first = non_zst.next()?;
                if non_zst.next().is_some() {
                    return Some(peeled);
                }
                ty = first.ty;
            }
            _ => return Some(peeled),
        }
    }
    None
}

fn pointer_coercion_may_box_or_unsize(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if types.get(from).is_none() || types.get(to).is_none() {
        return true;
    }
    if let Some(pointee) = peel_unsize_pointee(types, to) {
        if matches!(
            types.get(pointee).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        ) || types.unsized_tail(pointee).is_some()
        {
            return true;
        }
    }
    // `&T -> *const T` / `&mut T -> *mut T` on an indirect aggregate may call `__rt.box`.
    if let (Some((from_pt, _, false)), Some((_, _, true))) =
        (types.ptr_info(from), types.ptr_info(to))
    {
        if types.is_indirect(types.peeled(from_pt)) {
            return true;
        }
    }
    false
}

fn pointee_is_byte_like(types: &TypeTable, pointee: TypeId) -> bool {
    let peeled = types.peeled(pointee);
    if types.byte_element(peeled) {
        return true;
    }
    match types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
            types.byte_element(types.peeled(*elem))
        }
        None => true,
        _ => false,
    }
}

fn ptr_cast_may_retype_bytes(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    is_ptr_to_ptr: bool,
) -> bool {
    if types.get(from).is_none() || types.get(to).is_none() {
        return is_ptr_to_ptr;
    }
    let (Some(from_pt), Some(to_pt)) = (types.pointee(from), types.pointee(to)) else {
        return is_ptr_to_ptr;
    };
    let fp = types.peeled(from_pt);
    let tp = types.peeled(to_pt);
    if is_ptr_to_ptr {
        fp != tp || pointee_is_byte_like(types, fp) || pointee_is_byte_like(types, tp)
    } else {
        fp != tp && (pointee_is_byte_like(types, fp) || pointee_is_byte_like(types, tp))
    }
}

fn ty_involves_ptr_or_byte(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let peeled = types.peeled(cur);
        if types.byte_element(peeled) {
            return true;
        }
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Str => return true,
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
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

fn ty_involves_str_or_byte_ptr(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let peeled = types.peeled(cur);
        if direct_ty_may_be_str_or_byte_ptr(types, peeled) {
            return true;
        }
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => return true,
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            _ => {}
        }
    }
    false
}

fn ty_involves_int_or_raw_ptr(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Integer { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::Foreign(_) => return true,
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Pattern(element) => stack.push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => return true,
            },
            _ => {}
        }
    }
    false
}

fn ty_contains_ptr(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => {
                return true;
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Pattern(element) => stack.push(*element),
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

fn ty_contains_int(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Integer { .. } => return true,
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Pattern(element) => stack.push(*element),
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

fn union_has_int_and_ptr(types: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    }) = types.get(ty).map(|d| &d.kind)
    else {
        return false;
    };
    let mut has_int = false;
    let mut has_ptr = false;
    for field in fields {
        if !has_int && ty_contains_int(types, field.ty) {
            has_int = true;
        }
        if !has_ptr && ty_contains_ptr(types, field.ty) {
            has_ptr = true;
        }
        if has_int && has_ptr {
            return true;
        }
    }
    false
}

fn ty_contains_candidate_by_value(
    types: &TypeTable,
    ty: TypeId,
    target: RepresentationCandidate,
) -> bool {
    let mut found = false;
    types.visit_types(ty, crate::jir::types::TypeWalk::ByValue, &mut |cur| {
        if !found
            && types
                .get(types.peeled(cur))
                .is_some_and(|d| d.candidate() == target)
        {
            found = true;
        }
    });
    found
}

fn transmute_touches_candidate(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
    target: RepresentationCandidate,
) -> bool {
    if ty_contains_candidate_by_value(types, from, target)
        || ty_contains_candidate_by_value(types, to, target)
    {
        return true;
    }
    let pt_from = types.pointee(from).map(|p| types.peeled(p));
    let pt_to = types.pointee(to).map(|p| types.peeled(p));
    match (pt_from, pt_to) {
        (Some(a), Some(b)) if a != b => {
            let a_hit = types.get(a).is_some_and(|d| d.candidate() == target);
            let b_hit = types.get(b).is_some_and(|d| d.candidate() == target);
            (a_hit && !types.is_zst(b)) || (b_hit && !types.is_zst(a))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::index_vec::IndexVec;
    use crate::jir::origin::CallerLocation;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, DropGlueLoop, ItemId, Local, LocalId, LocalRole, RawPointerKind,
        Signature, StaticBody, VtableBody,
    };
    use crate::jir::types::{
        AdtMeta, AllocatorIdentity, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth,
        JsFacts, LayoutFacts, PointerForm, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };

    const UNIT: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const I32: TypeId = TypeId(3);
    const USIZE: TypeId = TypeId(4);
    const STR: TypeId = TypeId(5);
    const REF_STR: TypeId = TypeId(6);
    const PTR_U8: TypeId = TypeId(7);
    const PTR_I32: TypeId = TypeId(8);
    const DYN_TRAIT: TypeId = TypeId(9);
    const REF_DYN_TRAIT: TypeId = TypeId(10);
    const ENUM_TY: TypeId = TypeId(11);
    const STRING_TY: TypeId = TypeId(12);
    const VEC_TY: TypeId = TypeId(13);
    const STRUCT_TY: TypeId = TypeId(14);
    const REF_STRUCT: TypeId = TypeId(15);
    const PTR_STRUCT: TypeId = TypeId(16);

    const TRAIT_DEF: DefinitionId = DefinitionId {
        crate_id: 2,
        local_hash: 77,
    };

    fn def(local_hash: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash,
        }
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: u128::from(n),
        }
    }

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("non-zero align")),
            js: JsFacts {
                int,
                is_indirect: size == 0,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        let none_s = interns.intern_str("None");
        let some_s = interns.intern_str("Some");
        let f0_s = interns.intern_str("_0");
        let vec_field = interns.intern_str("vec");
        let buf_field = interns.intern_str("buf");
        let s_name = interns.intern_str("MyStruct");
        let str_name = interns.intern_str("String");
        let vec_name = interns.intern_str("Vec");

        interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));

        let mut u8_desc = base_desc(
            U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        u8_desc.js.byte_element = true;
        interns.intern_type(u8_desc);

        interns.intern_type(base_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.intern_type(base_desc(
            USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));

        let mut str_desc = base_desc(STR, TypeKind::Str, 0);
        str_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
        str_desc.js.is_indirect = true;
        interns.intern_type(str_desc);

        let mut ref_str = base_desc(
            REF_STR,
            TypeKind::Reference {
                pointee: STR,
                mutable: false,
            },
            8,
        );
        ref_str.js.pointer_form = Some(PointerForm::Str);
        interns.intern_type(ref_str);

        let mut ptr_u8 = base_desc(
            PTR_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            4,
        );
        ptr_u8.js.pointer_form = Some(PointerForm::Slot);
        interns.intern_type(ptr_u8);

        let mut ptr_i32 = base_desc(
            PTR_I32,
            TypeKind::RawPointer {
                pointee: I32,
                mutable: true,
            },
            4,
        );
        ptr_i32.js.pointer_form = Some(PointerForm::Slot);
        interns.intern_type(ptr_i32);

        let mut dyn_desc = base_desc(
            DYN_TRAIT,
            TypeKind::Dynamic {
                principal: Some(TRAIT_DEF),
                auto: Vec::new(),
            },
            0,
        );
        dyn_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
        dyn_desc.js.is_indirect = true;
        interns.intern_type(dyn_desc);

        let mut ref_dyn = base_desc(
            REF_DYN_TRAIT,
            TypeKind::Reference {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            8,
        );
        ref_dyn.js.pointer_form = Some(PointerForm::FatDyn);
        interns.intern_type(ref_dyn);

        let mut enum_desc = base_desc(
            ENUM_TY,
            TypeKind::Adt {
                def: def(11),
                args: vec![I32],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_s,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_s,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_s),
                                ty: I32,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            8,
        );
        enum_desc.js.is_indirect = true;
        enum_desc.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(enum_desc);

        let mut vec_desc = base_desc(
            VEC_TY,
            TypeKind::Adt {
                def: def(13),
                args: vec![U8],
                kind: AdtKind::Struct {
                    name: vec_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(buf_field),
                        ty: PTR_U8,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Vec,
                    allocator: AllocatorIdentity::Global,
                    ..AdtMeta::default()
                },
            },
            12,
        );
        vec_desc.js.is_indirect = true;
        interns.intern_type(vec_desc);

        let mut string_desc = base_desc(
            STRING_TY,
            TypeKind::Adt {
                def: def(12),
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: str_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(vec_field),
                        ty: VEC_TY,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::String,
                    allocator: AllocatorIdentity::Global,
                    ..AdtMeta::default()
                },
            },
            12,
        );
        string_desc.js.is_indirect = true;
        interns.intern_type(string_desc);

        let mut struct_desc = base_desc(
            STRUCT_TY,
            TypeKind::Adt {
                def: def(14),
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f0_s),
                        ty: I32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
        );
        struct_desc.js.is_indirect = true;
        interns.intern_type(struct_desc);

        let mut ref_struct = base_desc(
            REF_STRUCT,
            TypeKind::Reference {
                pointee: STRUCT_TY,
                mutable: false,
            },
            4,
        );
        ref_struct.js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(ref_struct);

        let mut ptr_struct = base_desc(
            PTR_STRUCT,
            TypeKind::RawPointer {
                pointee: STRUCT_TY,
                mutable: false,
            },
            4,
        );
        ptr_struct.js.pointer_form = Some(PointerForm::Slot);
        interns.intern_type(ptr_struct);

        interns
    }

    fn place(local: u32, ty: TypeId) -> Place {
        Place {
            local: LocalId(local),
            projection: Vec::new(),
            ty,
        }
    }

    fn copy(local: u32, ty: TypeId) -> Operand {
        Operand {
            ty,
            kind: OperandKind::Copy(place(local, ty)),
        }
    }

    fn const_i32(bits: u128) -> Operand {
        Operand {
            ty: I32,
            kind: OperandKind::Constant(Constant::Scalar { bits, bytes: 4 }),
        }
    }

    fn mk_fn(
        semantic: BodySemantic,
        args: Vec<TypeId>,
        result: TypeId,
        inline: InlineHint,
        extra_locals: Vec<TypeId>,
        blocks: Vec<BasicBlock>,
    ) -> Body {
        let param_count = args.len() as u16;
        let mut locals = vec![Local {
            role: LocalRole::Return,
            ty: result,
        }];
        for &ty in &args {
            locals.push(Local {
                role: LocalRole::Argument,
                ty,
            });
        }
        for ty in extra_locals {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty,
            });
        }
        Body::Function(FnBody {
            item: item(1),
            semantic,
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature {
                    parameters: param_count,
                    inline,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
        })
    }

    #[test]
    fn pure_leaf_function_and_postcard_round_trip() {
        let interns = test_interns();
        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![I32],
            I32,
            InlineHint::Always,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::StorageLive(LocalId(1)),
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, I32),
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(1, I32),
                                right: const_i32(1),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Nop,
                    },
                ],
                terminator: Terminator::Return,
            }],
        );
        let thin = ThinSummary::of(&body, &interns);
        assert_eq!(thin.format, THIN_SUMMARY_FORMAT);
        assert_eq!(thin.flags, ThinFlags::IS_PURE_LEAF);
        assert_eq!(thin.inline_hint, InlineHint::Always);
        assert_eq!(thin.block_count, 1);
        assert_eq!(thin.op_count, 2);
        assert_eq!(thin.param_count, 1);
        assert!(thin.est_bytes > 0);
        assert!(thin.call_edges.is_empty());
        assert!(thin.dyn_disqualified_traits.is_empty());
        assert!(thin.enum_escape_types.is_empty());
        assert_eq!(thin.vtable_fact, None);
        assert_eq!(thin.drop_glue_ty, None);

        let encoded = postcard::to_allocvec(&thin).expect("serialize ThinSummary");
        let decoded: ThinSummary = postcard::from_bytes(&encoded).expect("deserialize ThinSummary");
        assert_eq!(decoded, thin);
    }

    #[test]
    fn loop_detection_and_const_arg_masks_merge_call_edges() {
        let mut interns = test_interns();
        let callee_a = interns.intern_str("alpha$h1");
        let callee_b = interns.intern_str("beta$h2");
        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![I32],
            I32,
            InlineHint::None,
            Vec::new(),
            vec![
                // bb0 (pre-header, not in loop): calls beta(arg0, const 1) -> bb1
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(crate::jir::semantic::DirectItemRef {
                            item: item(2),
                            link_name: callee_b,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy(1, I32), const_i32(1)],
                        destination: place(0, I32),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb1 (loop header): switches to bb2 (body) or bb3 (exit)
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: copy(0, I32),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(2),
                    },
                },
                // bb2 (loop body): calls alpha(const 7, arg0) and loops back to bb1
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(crate::jir::semantic::DirectItemRef {
                            item: item(3),
                            link_name: callee_a,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![const_i32(7), copy(1, I32)],
                        destination: place(0, I32),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb3 (exit): calls alpha(arg0, const 9) -> bb4
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(crate::jir::semantic::DirectItemRef {
                            item: item(3),
                            link_name: callee_a,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy(1, I32), const_i32(9)],
                        destination: place(0, I32),
                        target: Some(BlockId(4)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb4: return
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
                // bb5 (dead unreachable block): must not affect summary
                BasicBlock {
                    cleanup: true,
                    statements: Vec::new(),
                    terminator: Terminator::UnwindResume,
                },
            ],
        );

        let thin = ThinSummary::of(&body, &interns);
        assert_eq!(thin.block_count, 5, "unreachable bb5 excluded");
        assert!(!thin.flags.contains(ThinFlags::HAS_CLEANUP));
        assert!(thin.flags.contains(ThinFlags::MAY_THROW));
        assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
        assert!(!thin.flags.contains(ThinFlags::IS_DIVERGING));
        assert_eq!(
            thin.call_edges,
            vec![
                ThinCallEdge {
                    callee: JsName::new("alpha$h1".to_owned()),
                    in_loop: true,
                    const_arg_mask: 0b11,
                    call_count: 2,
                },
                ThinCallEdge {
                    callee: JsName::new("beta$h2".to_owned()),
                    in_loop: false,
                    const_arg_mask: 0b10,
                    call_count: 1,
                },
            ]
        );
    }

    #[test]
    fn cleanup_panic_and_diverging_flags() {
        let mut interns = test_interns();
        let panic_err = interns.intern_str("js_panic_error");
        let body = mk_fn(
            BodySemantic::PanicImpl,
            vec![REF_STR],
            UNIT,
            InlineHint::Never,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Runtime {
                            member: panic_err,
                            sysroot: true,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy(1, REF_STR)],
                        destination: place(0, UNIT),
                        target: None,
                        unwind: Unwind::Cleanup(BlockId(1)),
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: true,
                    statements: Vec::new(),
                    terminator: Terminator::UnwindResume,
                },
            ],
        );
        let thin = ThinSummary::of(&body, &interns);
        assert!(thin.flags.contains(ThinFlags::HAS_CLEANUP));
        assert!(thin.flags.contains(ThinFlags::MAY_THROW));
        assert!(thin.flags.contains(ThinFlags::USES_JS_PANIC_ERROR));
        assert!(thin.flags.contains(ThinFlags::IS_DIVERGING));
        assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
        assert_eq!(thin.inline_hint, InlineHint::Never);
    }

    #[test]
    fn raw_alloc_byte_deref_str_prov_int_to_ptr_and_type_id_flags() {
        let mut interns = test_interns();
        let alloc_sym = interns.intern_str("__rust_alloc");
        let type_id_intr = interns.intern_str("type_id");
        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![USIZE, PTR_I32, PTR_U8],
            PTR_U8,
            InlineHint::None,
            vec![PTR_U8, USIZE],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        // Cast *mut i32 -> *const u8 (PtrToPtr => box + raw byte deref)
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(4, PTR_U8),
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: copy(2, PTR_I32),
                                    result: PTR_U8,
                                },
                            },
                        },
                        // Expose provenance on byte-ptr parameter (ptr -> usize => HAS_STR_PROV_SINK)
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(5, USIZE),
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerExposeProvenance,
                                    value: copy(3, PTR_U8),
                                    result: USIZE,
                                },
                            },
                        },
                        // With exposed provenance (usize -> *const u8 => HAS_INT_TO_PTR)
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(0, PTR_U8),
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerWithExposedProvenance,
                                    value: copy(1, USIZE),
                                    result: PTR_U8,
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Foreign {
                            definition: def(50),
                            symbol: alloc_sym,
                        },
                        semantic: CallSemantic::GlobalAllocator,
                        arguments: vec![copy(1, USIZE)],
                        destination: place(0, PTR_U8),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Intrinsic {
                            name: type_id_intr,
                            types: vec![I32],
                            fallback: None,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: place(5, USIZE),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );

        let thin = ThinSummary::of(&body, &interns);
        assert!(thin.flags.contains(ThinFlags::HAS_GLOBAL_ALLOC));
        assert!(thin.flags.contains(ThinFlags::HAS_NON_RC_ALLOC));
        assert!(thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
        assert!(thin.flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF));
        assert!(thin.flags.contains(ThinFlags::HAS_STR_PROV_SINK));
        assert!(thin.flags.contains(ThinFlags::HAS_INT_TO_PTR));
        assert!(thin.flags.contains(ThinFlags::HAS_TYPE_ID));
    }

    #[test]
    fn container_internals_cha_disqualification_enum_escape_and_drop_glue() {
        let mut interns = test_interns();
        let host_block = interns.intern_bytes(b"return 0;");
        let body = mk_fn(
            BodySemantic::DropGlue {
                ty: ENUM_TY,
                loop_bound: DropGlueLoop::General,
            },
            vec![STRING_TY, REF_DYN_TRAIT, ENUM_TY, STRUCT_TY],
            UNIT,
            InlineHint::None,
            vec![PTR_U8, REF_DYN_TRAIT, PTR_STRUCT],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        // Field projection into String.vec.buf => touches both String & Vec internals
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(5, PTR_U8),
                                value: Rvalue::Use(Operand {
                                    ty: PTR_U8,
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: vec![
                                            Projection::Field {
                                                field: 0,
                                                ty: VEC_TY,
                                            },
                                            Projection::Field {
                                                field: 0,
                                                ty: PTR_U8,
                                            },
                                        ],
                                        ty: PTR_U8,
                                    }),
                                }),
                            },
                        },
                        // DynUpcast disqualifies TRAIT_DEF
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(6, REF_DYN_TRAIT),
                                value: Rvalue::Cast {
                                    kind: CastKind::DynUpcast { slot: Some(3) },
                                    value: copy(2, REF_DYN_TRAIT),
                                    result: REF_DYN_TRAIT,
                                },
                            },
                        },
                        // RawPointer to indirect struct => HAS_BOX_OR_UNSIZE
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(7, PTR_STRUCT),
                                value: Rvalue::RawPointer {
                                    kind: RawPointerKind::Const,
                                    place: place(4, STRUCT_TY),
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Virtual {
                            slot: 3,
                            receiver: DYN_TRAIT,
                        },
                        semantic: CallSemantic::Host(HostPayload::Block(host_block)),
                        arguments: vec![copy(3, ENUM_TY)],
                        destination: place(0, UNIT),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );

        let thin = ThinSummary::of(&body, &interns);
        assert!(thin.flags.contains(ThinFlags::TOUCHES_STRING_INTERNALS));
        assert!(thin.flags.contains(ThinFlags::TOUCHES_VEC_INTERNALS));
        assert!(thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
        assert!(thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
        assert!(thin.flags.contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL));
        assert_eq!(thin.dyn_disqualified_traits, vec![TRAIT_DEF]);
        assert_eq!(thin.enum_escape_types, vec![ENUM_TY]);
        assert_eq!(thin.drop_glue_ty, Some(ENUM_TY));
    }

    #[test]
    fn vtable_and_static_summaries() {
        let mut interns = test_interns();
        let method_a = interns.intern_str("impl_a$h1");
        let super_vt = interns.intern_str("super_vt$h2");
        let vt_body = Body::Vtable(VtableBody {
            item: item(10),
            concrete: STRUCT_TY,
            trait_ref: Some(TRAIT_DEF),
            drop_in_place: None,
            size: 4,
            align: NonZeroU64::new(4).expect("non-zero"),
            methods: vec![
                VtableMethod::Method(crate::jir::semantic::DirectItemRef {
                    item: item(11),
                    link_name: method_a,
                }),
                VtableMethod::Vacant,
                VtableMethod::TraitVPtr(super_vt),
            ],
        });
        let vt_thin = ThinSummary::of(&vt_body, &interns);
        assert!(vt_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
        assert_eq!(
            vt_thin.vtable_fact,
            Some(ThinVtableFact {
                concrete: STRUCT_TY,
                trait_ref: Some(TRAIT_DEF),
                methods: vec![Some(JsName::new("impl_a$h1".to_owned())), None, None],
            })
        );

        let static_body = Body::Static(StaticBody {
            item: item(20),
            ty: REF_DYN_TRAIT,
            init: ConstTree::Dyn {
                data: Box::new(ConstTree::Global {
                    target: GlobalReference::Function(crate::jir::semantic::DirectItemRef {
                        item: item(11),
                        link_name: method_a,
                    }),
                    offset: 0,
                }),
                concrete: STRUCT_TY,
                vtable: super_vt,
            },
            mutable: false,
        });
        let static_thin = ThinSummary::of(&static_body, &interns);
        assert!(static_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
        assert!(static_thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
        assert_eq!(static_thin.vtable_fact, None);
    }

    #[test]
    fn store_through_clears_pure_leaf() {
        let interns = test_interns();
        let body = mk_fn(
            BodySemantic::Ordinary,
            vec![PTR_I32],
            UNIT,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(1),
                            projection: vec![Projection::Deref],
                            ty: I32,
                        },
                        value: Rvalue::Use(const_i32(42)),
                    },
                }],
                terminator: Terminator::Return,
            }],
        );
        let thin = ThinSummary::of(&body, &interns);
        assert!(!thin.flags.contains(ThinFlags::IS_PURE_LEAF));
        assert!(!thin.flags.contains(ThinFlags::IS_DIVERGING));
    }

    #[test]
    fn normalization_noise_and_irreducible_cycles_are_canonical() {
        let mut interns = test_interns();
        let callee = interns.intern_str("cycle_callee$h1");
        let direct = crate::jir::semantic::DirectItemRef {
            item: item(9),
            link_name: callee,
        };

        // Irreducible cycle: bb0 -> Switch(bb1, bb2), bb1 -> Call(callee) -> bb2,
        // bb2 -> Switch(bb3, bb1), bb3 -> Return.
        let plain = mk_fn(
            BodySemantic::Ordinary,
            vec![I32],
            I32,
            InlineHint::Hint,
            Vec::new(),
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: copy(1, I32),
                        targets: vec![(0, BlockId(1))],
                        otherwise: BlockId(2),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(direct),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![const_i32(3)],
                        destination: place(0, I32),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: copy(0, I32),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(1),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );

        // Same CFG with storage markers, nops, dead cleanup block at bb1, and renumbered blocks.
        let noisy = mk_fn(
            BodySemantic::Ordinary,
            vec![I32],
            I32,
            InlineHint::Hint,
            vec![I32],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::StorageLive(LocalId(2)),
                        },
                        Statement {
                            kind: StatementKind::Nop,
                        },
                    ],
                    terminator: Terminator::Switch {
                        discriminant: copy(1, I32),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(2),
                    },
                },
                BasicBlock {
                    cleanup: true,
                    statements: Vec::new(),
                    terminator: Terminator::UnwindResume,
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::StorageDead(LocalId(2)),
                    }],
                    terminator: Terminator::Switch {
                        discriminant: copy(0, I32),
                        targets: vec![(0, BlockId(4))],
                        otherwise: BlockId(3),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Nop,
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(direct),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![const_i32(3)],
                        destination: place(0, I32),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );

        let plain_thin = ThinSummary::of(&plain, &interns);
        let noisy_thin = ThinSummary::of(&noisy, &interns);
        assert_eq!(plain_thin, noisy_thin);
        assert_eq!(plain_thin.call_edges.len(), 1);
        assert!(
            plain_thin.call_edges[0].in_loop,
            "call inside irreducible cycle must be marked in_loop"
        );
    }

    #[test]
    fn js_export_host_box_dangling_and_const_type_id() {
        let mut interns = test_interns();
        let box_new_sec = interns.intern_str("mires.host.boxnew");
        let helper_link = interns.intern_str("box_marker$h1");

        // Small dangling constant (< 4096) does not set HAS_INT_TO_PTR.
        let dangling = mk_fn(
            BodySemantic::Ordinary,
            Vec::new(),
            PTR_U8,
            InlineHint::None,
            Vec::new(),
            vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(0, PTR_U8),
                        value: Rvalue::Cast {
                            kind: CastKind::PointerWithExposedProvenance,
                            value: Operand {
                                ty: USIZE,
                                kind: OperandKind::Constant(Constant::Scalar { bits: 4, bytes: 4 }),
                            },
                            result: PTR_U8,
                        },
                    },
                }],
                terminator: Terminator::Return,
            }],
        );
        let dangling_thin = ThinSummary::of(&dangling, &interns);
        assert!(!dangling_thin.flags.contains(ThinFlags::HAS_INT_TO_PTR));

        // JsExport boundary + HostIntrinsic::BoxNew + ConstTree::Global(Type)
        let exported = mk_fn(
            BodySemantic::JsExport,
            vec![REF_DYN_TRAIT],
            ENUM_TY,
            InlineHint::None,
            vec![USIZE],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(2, USIZE),
                            value: Rvalue::Use(Operand {
                                ty: USIZE,
                                kind: OperandKind::Constant(Constant::Memory(ConstTree::Global {
                                    target: GlobalReference::Type(I32),
                                    offset: 0,
                                })),
                            }),
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(crate::jir::semantic::DirectItemRef {
                            item: item(30),
                            link_name: helper_link,
                        }),
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section: box_new_sec,
                            def: def(30),
                            helpers: Vec::new(),
                        }),
                        arguments: Vec::new(),
                        destination: place(0, ENUM_TY),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );
        let exp_thin = ThinSummary::of(&exported, &interns);
        assert!(exp_thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE));
        assert!(exp_thin.flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE));
        assert!(exp_thin.flags.contains(ThinFlags::HAS_TYPE_ID));
        assert_eq!(exp_thin.dyn_disqualified_traits, vec![TRAIT_DEF]);
        assert_eq!(exp_thin.enum_escape_types, vec![ENUM_TY]);

        // ThinFlags operations
        let mut flags = ThinFlags::empty();
        assert!(flags.is_empty());
        assert_eq!(flags.bits(), 0);
        flags.insert(ThinFlags::HAS_CLEANUP);
        let both = flags.union(ThinFlags::MAY_THROW);
        assert!(both.contains(ThinFlags::HAS_CLEANUP));
        assert!(both.contains(ThinFlags::MAY_THROW));
        assert!(!both.is_empty());
    }

    struct StrProvTestWorld {
        interns: Interns,
        ref_string: TypeId,
        ptr_string: TypeId,
        ref_slice_u8: TypeId,
        ptr_slice_u8: TypeId,
        ptr_str: TypeId,
        ptr_unit: TypeId,
        ptr_ref_str: TypeId,
        ref_ref_slice_u8: TypeId,
        struct_with_string: TypeId,
        ptr_struct_with_string: TypeId,
        ref_slice_struct_with_string: TypeId,
        ref_vec_struct_with_string: TypeId,
        ref_vec_string: TypeId,
        ref_vec_ref_str: TypeId,
        tup_usize_usize: TypeId,
        tup_ref_str: TypeId,
        arr_u8_4: TypeId,
        nonnull_u8: TypeId,
        nonnull_struct: TypeId,
        ref_slice_string: TypeId,
        missing_ty: TypeId,
    }

    impl StrProvTestWorld {
        fn new() -> Self {
            const REF_STRING: TypeId = TypeId(101);
            const PTR_STRING: TypeId = TypeId(102);
            const SLICE_U8: TypeId = TypeId(103);
            const REF_SLICE_U8: TypeId = TypeId(104);
            const PTR_SLICE_U8: TypeId = TypeId(105);
            const PTR_STR: TypeId = TypeId(106);
            const PTR_UNIT: TypeId = TypeId(107);
            const PTR_REF_STR: TypeId = TypeId(108);
            const REF_REF_SLICE_U8: TypeId = TypeId(109);
            const STRUCT_WITH_STRING: TypeId = TypeId(110);
            const PTR_STRUCT_WITH_STRING: TypeId = TypeId(111);
            const SLICE_STRUCT_WITH_STRING: TypeId = TypeId(112);
            const REF_SLICE_STRUCT_WITH_STRING: TypeId = TypeId(113);
            const VEC_STRUCT_WITH_STRING: TypeId = TypeId(114);
            const REF_VEC_STRUCT_WITH_STRING: TypeId = TypeId(115);
            const VEC_STRING: TypeId = TypeId(116);
            const REF_VEC_STRING: TypeId = TypeId(117);
            const VEC_REF_STR: TypeId = TypeId(118);
            const REF_VEC_REF_STR: TypeId = TypeId(119);
            const TUP_USIZE_USIZE: TypeId = TypeId(120);
            const TUP_REF_STR: TypeId = TypeId(121);
            const ARR_U8_4: TypeId = TypeId(122);
            const NONNULL_U8: TypeId = TypeId(123);
            const NONNULL_STRUCT: TypeId = TypeId(124);
            const SLICE_STRING: TypeId = TypeId(125);
            const REF_SLICE_STRING: TypeId = TypeId(126);
            const MISSING_TY: TypeId = TypeId(9999);

            let mut interns = test_interns();
            let f_text = interns.intern_str("text");
            let f_buf = interns.intern_str("buf");
            let f_len = interns.intern_str("len");
            let sws_name = interns.intern_str("StructWithString");
            let vec_name = interns.intern_str("Vec");
            let nn_name = interns.intern_str("NonNull");

            let mk_ref = |id: TypeId, pointee: TypeId, form: PointerForm| {
                let mut d = base_desc(
                    id,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    },
                    4,
                );
                d.js.pointer_form = Some(form);
                d
            };
            let mk_ptr = |id: TypeId, pointee: TypeId, form: PointerForm| {
                let mut d = base_desc(
                    id,
                    TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    },
                    4,
                );
                d.js.pointer_form = Some(form);
                d
            };
            let mk_slice = |id: TypeId, elem: TypeId| {
                let mut d = base_desc(id, TypeKind::Slice(elem), 0);
                d.layout = LayoutFacts::unsized_layout(0, NonZeroU64::MIN);
                d.js.is_indirect = true;
                d
            };

            interns.intern_type(mk_ref(REF_STRING, STRING_TY, PointerForm::Thin));
            interns.intern_type(mk_ptr(PTR_STRING, STRING_TY, PointerForm::Slot));
            interns.intern_type(mk_slice(SLICE_U8, U8));
            interns.intern_type(mk_ref(REF_SLICE_U8, SLICE_U8, PointerForm::FatSlice));
            interns.intern_type(mk_ptr(PTR_SLICE_U8, SLICE_U8, PointerForm::FatSlice));
            interns.intern_type(mk_ptr(PTR_STR, STR, PointerForm::FatSlice));
            interns.intern_type(mk_ptr(PTR_UNIT, UNIT, PointerForm::Slot));
            interns.intern_type(mk_ptr(PTR_REF_STR, REF_STR, PointerForm::Slot));
            interns.intern_type(mk_ref(REF_REF_SLICE_U8, REF_SLICE_U8, PointerForm::Slot));

            let mut sws = base_desc(
                STRUCT_WITH_STRING,
                TypeKind::Adt {
                    def: def(110),
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: sws_name,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(f_text),
                                ty: STRING_TY,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(f_len),
                                ty: USIZE,
                                offset: 12,
                            },
                        ],
                    },
                    meta: AdtMeta::default(),
                },
                16,
            );
            sws.js.is_indirect = true;
            interns.intern_type(sws);
            interns.intern_type(mk_ptr(
                PTR_STRUCT_WITH_STRING,
                STRUCT_WITH_STRING,
                PointerForm::Slot,
            ));
            interns.intern_type(mk_slice(SLICE_STRUCT_WITH_STRING, STRUCT_WITH_STRING));
            interns.intern_type(mk_ref(
                REF_SLICE_STRUCT_WITH_STRING,
                SLICE_STRUCT_WITH_STRING,
                PointerForm::FatSlice,
            ));

            let mk_vec = |id: TypeId, hash: u64, elem: TypeId, ptr_elem: TypeId| {
                let mut d = base_desc(
                    id,
                    TypeKind::Adt {
                        def: def(hash),
                        args: vec![elem],
                        kind: AdtKind::Struct {
                            name: vec_name,
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f_buf),
                                    ty: ptr_elem,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(f_len),
                                    ty: USIZE,
                                    offset: 4,
                                },
                            ],
                        },
                        meta: AdtMeta {
                            candidate: RepresentationCandidate::Vec,
                            allocator: AllocatorIdentity::Global,
                            ..AdtMeta::default()
                        },
                    },
                    12,
                );
                d.js.is_indirect = true;
                d
            };
            interns.intern_type(mk_vec(
                VEC_STRUCT_WITH_STRING,
                114,
                STRUCT_WITH_STRING,
                PTR_STRUCT_WITH_STRING,
            ));
            interns.intern_type(mk_ref(
                REF_VEC_STRUCT_WITH_STRING,
                VEC_STRUCT_WITH_STRING,
                PointerForm::Thin,
            ));
            interns.intern_type(mk_vec(VEC_STRING, 116, STRING_TY, PTR_STRING));
            interns.intern_type(mk_ref(REF_VEC_STRING, VEC_STRING, PointerForm::Thin));
            interns.intern_type(mk_vec(VEC_REF_STR, 118, REF_STR, PTR_REF_STR));
            interns.intern_type(mk_ref(REF_VEC_REF_STR, VEC_REF_STR, PointerForm::Thin));

            interns.intern_type(base_desc(
                TUP_USIZE_USIZE,
                TypeKind::Tuple(vec![USIZE, USIZE]),
                8,
            ));
            interns.intern_type(base_desc(TUP_REF_STR, TypeKind::Tuple(vec![REF_STR]), 8));
            interns.intern_type(base_desc(
                ARR_U8_4,
                TypeKind::Array {
                    element: U8,
                    length: 4,
                },
                4,
            ));

            let mk_nonnull = |id: TypeId, hash: u64, inner_ptr: TypeId| {
                let mut d = base_desc(
                    id,
                    TypeKind::Adt {
                        def: def(hash),
                        args: vec![inner_ptr],
                        kind: AdtKind::Struct {
                            name: nn_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Transparent,
                                ty: inner_ptr,
                                offset: 0,
                            }],
                        },
                        meta: AdtMeta {
                            abi: NominalAbi::Transparent,
                            ..AdtMeta::default()
                        },
                    },
                    4,
                );
                d.js.peeled = inner_ptr;
                d
            };
            interns.intern_type(mk_nonnull(NONNULL_U8, 123, PTR_U8));
            interns.intern_type(mk_nonnull(NONNULL_STRUCT, 124, PTR_STRUCT_WITH_STRING));
            interns.intern_type(mk_slice(SLICE_STRING, STRING_TY));
            interns.intern_type(mk_ref(
                REF_SLICE_STRING,
                SLICE_STRING,
                PointerForm::FatSlice,
            ));

            Self {
                interns,
                ref_string: REF_STRING,
                ptr_string: PTR_STRING,
                ref_slice_u8: REF_SLICE_U8,
                ptr_slice_u8: PTR_SLICE_U8,
                ptr_str: PTR_STR,
                ptr_unit: PTR_UNIT,
                ptr_ref_str: PTR_REF_STR,
                ref_ref_slice_u8: REF_REF_SLICE_U8,
                struct_with_string: STRUCT_WITH_STRING,
                ptr_struct_with_string: PTR_STRUCT_WITH_STRING,
                ref_slice_struct_with_string: REF_SLICE_STRUCT_WITH_STRING,
                ref_vec_struct_with_string: REF_VEC_STRUCT_WITH_STRING,
                ref_vec_string: REF_VEC_STRING,
                ref_vec_ref_str: REF_VEC_REF_STR,
                tup_usize_usize: TUP_USIZE_USIZE,
                tup_ref_str: TUP_REF_STR,
                arr_u8_4: ARR_U8_4,
                nonnull_u8: NONNULL_U8,
                nonnull_struct: NONNULL_STRUCT,
                ref_slice_string: REF_SLICE_STRING,
                missing_ty: MISSING_TY,
            }
        }

        fn has_sink_stmt(&self, args: Vec<TypeId>, res: TypeId, rvalue: Rvalue) -> bool {
            let body = mk_fn(
                BodySemantic::Ordinary,
                args,
                res,
                InlineHint::None,
                Vec::new(),
                vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, res),
                            value: rvalue,
                        },
                    }],
                    terminator: Terminator::Return,
                }],
            );
            ThinSummary::of(&body, &self.interns)
                .flags
                .contains(ThinFlags::HAS_STR_PROV_SINK)
        }

        fn has_sink_call(
            &self,
            callee: Callee,
            semantic: CallSemantic,
            arg_tys: Vec<TypeId>,
            res: TypeId,
        ) -> bool {
            let call_args: Vec<Operand> = arg_tys
                .iter()
                .enumerate()
                .map(|(i, &ty)| copy((i + 1) as u32, ty))
                .collect();
            let body = mk_fn(
                BodySemantic::Ordinary,
                arg_tys,
                res,
                InlineHint::None,
                Vec::new(),
                vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee,
                            semantic,
                            arguments: call_args,
                            destination: place(0, res),
                            target: Some(BlockId(1)),
                            unwind: Unwind::Unreachable,
                            track_caller: CallerLocation::None,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ],
            );
            ThinSummary::of(&body, &self.interns)
                .flags
                .contains(ThinFlags::HAS_STR_PROV_SINK)
        }

        fn direct(&mut self, sym: &str) -> Callee {
            let link_name = self.interns.intern_str(sym);
            Callee::Direct(crate::jir::semantic::DirectItemRef {
                item: item(77),
                link_name,
            })
        }
    }

    #[test]
    fn str_prov_sink_positive_cases_fail_closed() {
        let mut w = StrProvTestWorld::new();
        let sym_ptr_eq = w.direct("core$ptr$eq$h5");
        let sym_substr_range = w.direct("core$str$impl_str$substr_range$h6");
        let sym_new_pointer = w.direct("core$fmt$rt$Argument$new_pointer$h7");
        let sym_btree_insert = w.direct("alloc$collections$btree$set$BTreeSet$insert$h9");
        let intr_offset_from = w.interns.intern_str("ptr_offset_from");

        assert!(w.has_sink_call(
            sym_substr_range,
            CallSemantic::Ordinary,
            vec![REF_STR, REF_STR],
            w.tup_usize_usize,
        ));
        assert!(w.has_sink_call(
            sym_new_pointer,
            CallSemantic::Ordinary,
            vec![w.ref_ref_slice_u8],
            UNIT,
        ));
        // Passing `*const u8` / `NonNull<u8>` to a generic container/stdlib op (e.g. `BTreeSet::insert`).
        assert!(w.has_sink_call(
            sym_btree_insert.clone(),
            CallSemantic::Ordinary,
            vec![PTR_U8],
            UNIT,
        ));
        assert!(w.has_sink_call(
            sym_btree_insert,
            CallSemantic::Ordinary,
            vec![w.nonnull_u8],
            UNIT,
        ));

        for ptr_ty in [
            PTR_U8,
            w.ptr_str,
            w.ptr_unit,
            w.ptr_slice_u8,
            w.nonnull_u8,
            w.missing_ty,
        ] {
            assert!(
                w.has_sink_stmt(
                    vec![ptr_ty],
                    USIZE,
                    Rvalue::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        value: copy(1, ptr_ty),
                        result: USIZE,
                    },
                ),
                "PointerExposeProvenance on {ptr_ty:?} must set HAS_STR_PROV_SINK"
            );
            assert!(
                w.has_sink_call(
                    sym_ptr_eq.clone(),
                    CallSemantic::Ordinary,
                    vec![ptr_ty, ptr_ty],
                    I32,
                ),
                "ptr::eq on {ptr_ty:?} must set HAS_STR_PROV_SINK"
            );
        }

        // Non-null raw pointer comparison on `*const u8`, `*const str`, `*const ()`.
        for ptr_ty in [PTR_U8, w.ptr_str, w.ptr_unit, w.ptr_slice_u8] {
            assert!(
                w.has_sink_stmt(
                    vec![ptr_ty, ptr_ty],
                    I32,
                    Rvalue::Binary {
                        op: BinaryOp::Eq,
                        left: copy(1, ptr_ty),
                        right: copy(2, ptr_ty),
                    },
                ),
                "non-null BinaryOp::Eq on {ptr_ty:?} must set HAS_STR_PROV_SINK"
            );
        }

        // PtrToPtr smuggling `*const u8 -> *const StructWithString` and `*const () -> *const StructWithString`.
        assert!(w.has_sink_stmt(
            vec![PTR_U8],
            w.ptr_struct_with_string,
            Rvalue::Cast {
                kind: CastKind::PtrToPtr,
                value: copy(1, PTR_U8),
                result: w.ptr_struct_with_string,
            },
        ));
        assert!(w.has_sink_stmt(
            vec![w.ptr_unit],
            w.ptr_struct_with_string,
            Rvalue::Cast {
                kind: CastKind::PtrToPtr,
                value: copy(1, w.ptr_unit),
                result: w.ptr_struct_with_string,
            },
        ));

        // Transmute `&str -> (usize, usize)` and `(&str,) -> (usize, usize)`.
        assert!(w.has_sink_stmt(
            vec![REF_STR],
            w.tup_usize_usize,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, REF_STR),
                result: w.tup_usize_usize,
            },
        ));
        assert!(w.has_sink_stmt(
            vec![w.tup_ref_str],
            w.tup_usize_usize,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, w.tup_ref_str),
                result: w.tup_usize_usize,
            },
        ));

        // ptr_offset_from intrinsic on `*const u8`.
        assert!(w.has_sink_call(
            Callee::Intrinsic {
                name: intr_offset_from,
                types: vec![U8],
                fallback: None,
            },
            CallSemantic::Ordinary,
            vec![PTR_U8, PTR_U8],
            USIZE,
        ));

        // Indirect / virtual call passing `*const u8`.
        let fn_ptr_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
            inputs: vec![PTR_U8],
            output: UNIT,
            abi: crate::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let fn_ptr_ty = TypeId(150);
        w.interns
            .types
            .insert(base_desc(fn_ptr_ty, TypeKind::FnPtr { sig: fn_ptr_sig }, 8));
        assert!(w.has_sink_call(
            Callee::Indirect {
                function: Box::new(copy(2, fn_ptr_ty)),
                signature: fn_ptr_ty,
            },
            CallSemantic::Ordinary,
            vec![PTR_U8, fn_ptr_ty],
            UNIT,
        ));
        assert!(w.has_sink_call(
            Callee::Virtual {
                slot: 3,
                receiver: PTR_U8,
            },
            CallSemantic::Ordinary,
            vec![PTR_U8],
            UNIT,
        ));

        // PointerCoercion of `FnDef(<*const u8 as Pointer>::fmt)` (inlined `write!(w, "{:p}", p)`).
        let ref_ptr_u8 = TypeId(151);
        w.interns.types.insert(base_desc(
            ref_ptr_u8,
            TypeKind::Reference {
                pointee: PTR_U8,
                mutable: false,
            },
            8,
        ));
        let ptr_fmt_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
            inputs: vec![ref_ptr_u8],
            output: UNIT,
            abi: crate::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let ptr_fmt_name = w.interns.intern_str("core$fmt$impl_0_fmt$h1");
        let ptr_fmt_fndef = TypeId(152);
        w.interns.types.insert(base_desc(
            ptr_fmt_fndef,
            TypeKind::FnDef {
                def: def(91),
                sig: ptr_fmt_sig,
                instance: Some(crate::jir::semantic::DirectItemRef {
                    item: item(91),
                    link_name: ptr_fmt_name,
                }),
            },
            0,
        ));
        assert!(w.has_sink_stmt(
            vec![ptr_fmt_fndef],
            fn_ptr_ty,
            Rvalue::Cast {
                kind: CastKind::PointerCoercion,
                value: copy(1, ptr_fmt_fndef),
                result: fn_ptr_ty,
            },
        ));
    }

    #[test]
    fn str_prov_sink_mixed_phi_and_fndef_fail_closed() {
        let w = StrProvTestWorld::new();
        // Mixed control-flow join: branch 1 casts `*const Struct -> *const ()`, branch 2 casts
        // `*const u8 -> *const ()`; exposing provenance on the joined `*const ()` must fail closed.
        let mixed_body = mk_fn(
            BodySemantic::Ordinary,
            vec![I32, w.ptr_struct_with_string, PTR_U8],
            USIZE,
            InlineHint::None,
            vec![w.ptr_unit],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: copy(1, I32),
                        targets: vec![(0, BlockId(1))],
                        otherwise: BlockId(2),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(4, w.ptr_unit),
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: copy(2, w.ptr_struct_with_string),
                                result: w.ptr_unit,
                            },
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(4, w.ptr_unit),
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: copy(3, PTR_U8),
                                result: w.ptr_unit,
                            },
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, USIZE),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: copy(4, w.ptr_unit),
                                result: USIZE,
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ],
        );
        assert!(
            ThinSummary::of(&mixed_body, &w.interns)
                .flags
                .contains(ThinFlags::HAS_STR_PROV_SINK),
            "mixed `*const Struct` + `*const u8` -> `*const ()` -> `usize` must fail closed"
        );
    }

    #[test]
    fn str_prov_sink_negative_cases_ignore_non_byte_pointers() {
        let mut w = StrProvTestWorld::new();
        let sym_vec_as_ptr = w.direct("alloc$vec$Vec$as_ptr$h4");
        let sym_slice_as_ptr = w.direct("core$slice$impl$as_ptr$h3");
        let sym_str_as_ptr = w.direct("core$str$impl_str$as_ptr$h1");
        let sym_slice_from_ref = w.direct("core$slice$from_ref$h8");
        let sym_nonnull_new = w.direct("core$ptr$non_null$impl_0_new_unchecked$h1");

        // Vec<StructWithString>::as_ptr, [StructWithString]::as_ptr, Vec<String>::as_ptr,
        // Vec<&str>::as_ptr, str::as_ptr (extraction alone), NonNull::new_unchecked.
        assert!(!w.has_sink_call(
            sym_vec_as_ptr.clone(),
            CallSemantic::Ordinary,
            vec![w.ref_vec_struct_with_string],
            w.ptr_struct_with_string,
        ));
        assert!(!w.has_sink_call(
            sym_slice_as_ptr.clone(),
            CallSemantic::Ordinary,
            vec![w.ref_slice_struct_with_string],
            w.ptr_struct_with_string,
        ));
        assert!(!w.has_sink_call(
            sym_vec_as_ptr.clone(),
            CallSemantic::Ordinary,
            vec![w.ref_vec_string],
            w.ptr_string,
        ));
        assert!(!w.has_sink_call(
            sym_vec_as_ptr,
            CallSemantic::Ordinary,
            vec![w.ref_vec_ref_str],
            w.ptr_ref_str,
        ));
        assert!(!w.has_sink_call(
            sym_slice_from_ref,
            CallSemantic::Ordinary,
            vec![w.ref_string],
            w.ref_slice_string,
        ));
        assert!(!w.has_sink_call(
            sym_str_as_ptr,
            CallSemantic::Ordinary,
            vec![REF_STR],
            PTR_U8,
        ));
        assert!(!w.has_sink_call(
            sym_nonnull_new,
            CallSemantic::Ordinary,
            vec![PTR_U8],
            w.nonnull_u8,
        ));

        // Inlined `Arguments::from_str`: `&raw const *s` (`*const str`) -> `*const u8` (`PtrToPtr`),
        // `RawParts` (`slice::from_raw_parts`), and `BinaryOp::Offset` on `*const u8`.
        assert!(!w.has_sink_stmt(
            vec![w.ptr_str],
            PTR_U8,
            Rvalue::Cast {
                kind: CastKind::PtrToPtr,
                value: copy(1, w.ptr_str),
                result: PTR_U8,
            },
        ));
        assert!(!w.has_sink_stmt(
            vec![REF_STR],
            w.ptr_str,
            Rvalue::RawPointer {
                kind: RawPointerKind::Const,
                place: Place {
                    local: LocalId(1),
                    projection: vec![Projection::Deref],
                    ty: STR,
                },
            },
        ));
        assert!(!w.has_sink_call(
            sym_slice_as_ptr,
            CallSemantic::RawParts,
            vec![PTR_U8, USIZE],
            w.ref_slice_u8,
        ));
        assert!(!w.has_sink_stmt(
            vec![PTR_U8, USIZE],
            PTR_U8,
            Rvalue::Binary {
                op: BinaryOp::Offset,
                left: copy(1, PTR_U8),
                right: copy(2, USIZE),
            },
        ));

        // Null pointer comparison `p == 0 as *const u8`.
        assert!(!w.has_sink_stmt(
            vec![PTR_U8],
            I32,
            Rvalue::Binary {
                op: BinaryOp::Eq,
                left: copy(1, PTR_U8),
                right: Operand {
                    ty: PTR_U8,
                    kind: OperandKind::Constant(Constant::Scalar { bits: 0, bytes: 8 }),
                },
            },
        ));

        // Debug-mode `Box<StructWithString>` alignment check: `*const StructWithString -> *const () -> usize`
        // (even if the exposed address is passed to `panic_misaligned_pointer_dereference`!).
        let panic_misalign = w.direct("core$panicking$panic_misaligned_pointer_dereference$h1");
        let debug_align_body = mk_fn(
            BodySemantic::Ordinary,
            vec![w.ptr_struct_with_string],
            UNIT,
            InlineHint::None,
            vec![w.ptr_unit, USIZE],
            vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(2, w.ptr_unit),
                                value: Rvalue::Cast {
                                    kind: CastKind::PtrToPtr,
                                    value: copy(1, w.ptr_struct_with_string),
                                    result: w.ptr_unit,
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: place(3, USIZE),
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerExposeProvenance,
                                    value: copy(2, w.ptr_unit),
                                    result: USIZE,
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: panic_misalign,
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy(3, USIZE)],
                        destination: place(0, UNIT),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        );
        assert!(
            !ThinSummary::of(&debug_align_body, &w.interns)
                .flags
                .contains(ThinFlags::HAS_STR_PROV_SINK),
            "debug alignment check on `*const Struct -> *const () -> usize` must NOT set HAS_STR_PROV_SINK"
        );
    }

    #[test]
    fn str_prov_sink_negative_align_identity_transmute_and_downcast() {
        let mut w = StrProvTestWorld::new();
        // Pure small-alignment check `(p as usize) & 7` on `*const u8`.
        let small_align_body = mk_fn(
            BodySemantic::Ordinary,
            vec![PTR_U8],
            USIZE,
            InlineHint::None,
            vec![USIZE],
            vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(2, USIZE),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: copy(1, PTR_U8),
                                result: USIZE,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, USIZE),
                            value: Rvalue::Binary {
                                op: BinaryOp::BitAnd,
                                left: copy(2, USIZE),
                                right: Operand {
                                    ty: USIZE,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 7,
                                        bytes: 8,
                                    }),
                                },
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }],
        );
        assert!(
            !ThinSummary::of(&small_align_body, &w.interns)
                .flags
                .contains(ThinFlags::HAS_STR_PROV_SINK),
            "pure small-alignment mask `(p as usize) & 7` must NOT set HAS_STR_PROV_SINK"
        );

        // PointerCoercion of `FnDef(<&str as Display>::fmt)` (inlined `write!(w, "{}", s)`).
        let ref_ref_str = TypeId(153);
        w.interns.types.insert(base_desc(
            ref_ref_str,
            TypeKind::Reference {
                pointee: REF_STR,
                mutable: false,
            },
            8,
        ));
        let disp_sig = w.interns.sigs.intern(crate::jir::types::SigDescriptor {
            inputs: vec![ref_ref_str],
            output: UNIT,
            abi: crate::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let disp_name = w.interns.intern_str("core$fmt$impl_82_fmt$h1");
        let disp_fndef = TypeId(154);
        w.interns.types.insert(base_desc(
            disp_fndef,
            TypeKind::FnDef {
                def: def(92),
                sig: disp_sig,
                instance: Some(crate::jir::semantic::DirectItemRef {
                    item: item(92),
                    link_name: disp_name,
                }),
            },
            0,
        ));
        let disp_fnptr = TypeId(155);
        w.interns
            .types
            .insert(base_desc(disp_fnptr, TypeKind::FnPtr { sig: disp_sig }, 8));
        assert!(!w.has_sink_stmt(
            vec![disp_fndef],
            disp_fnptr,
            Rvalue::Cast {
                kind: CastKind::PointerCoercion,
                value: copy(1, disp_fndef),
                result: disp_fnptr,
            },
        ));
    }

    #[test]
    fn str_prov_sink_negative_non_str_ptrs_and_identity_transmutes() {
        let mut w = StrProvTestWorld::new();
        let sym_slice_as_ptr = w.direct("core$slice$impl$as_ptr$h3");
        let sym_ptr_eq = w.direct("core$ptr$eq$h5");
        let intr_offset_from = w.interns.intern_str("ptr_offset_from");

        for non_str_ptr in [
            PTR_STRUCT,
            w.ptr_struct_with_string,
            w.ptr_string,
            w.ptr_ref_str,
            w.nonnull_struct,
        ] {
            assert!(
                !w.has_sink_stmt(
                    vec![non_str_ptr, USIZE],
                    non_str_ptr,
                    Rvalue::Binary {
                        op: BinaryOp::Offset,
                        left: copy(1, non_str_ptr),
                        right: copy(2, USIZE),
                    },
                ),
                "BinaryOp::Offset on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
            );
            assert!(
                !w.has_sink_stmt(
                    vec![non_str_ptr, non_str_ptr],
                    I32,
                    Rvalue::Binary {
                        op: BinaryOp::Eq,
                        left: copy(1, non_str_ptr),
                        right: copy(2, non_str_ptr),
                    },
                ),
                "BinaryOp::Eq on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
            );
            assert!(
                !w.has_sink_stmt(
                    vec![non_str_ptr],
                    USIZE,
                    Rvalue::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        value: copy(1, non_str_ptr),
                        result: USIZE,
                    },
                ),
                "PointerExposeProvenance on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
            );
            assert!(
                !w.has_sink_call(
                    sym_ptr_eq.clone(),
                    CallSemantic::Ordinary,
                    vec![non_str_ptr, non_str_ptr],
                    I32,
                ),
                "ptr::eq on {non_str_ptr:?} must NOT set HAS_STR_PROV_SINK"
            );
        }

        // RawParts on [StructWithString].
        assert!(!w.has_sink_call(
            sym_slice_as_ptr,
            CallSemantic::RawParts,
            vec![w.ptr_struct_with_string, USIZE],
            w.ref_slice_struct_with_string,
        ));

        // ptr_offset_from intrinsic on `*const StructWithString`.
        assert!(!w.has_sink_call(
            Callee::Intrinsic {
                name: intr_offset_from,
                types: vec![w.struct_with_string],
                fallback: None,
            },
            CallSemantic::Ordinary,
            vec![w.ptr_struct_with_string, w.ptr_struct_with_string],
            USIZE,
        ));

        // Transmutes unrelated to `&str` provenance (`[u8; 4] -> i32`, `*const MyStruct -> usize`).
        assert!(!w.has_sink_stmt(
            vec![w.arr_u8_4],
            I32,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, w.arr_u8_4),
                result: I32,
            },
        ));
        assert!(!w.has_sink_stmt(
            vec![w.ptr_struct_with_string],
            USIZE,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, w.ptr_struct_with_string),
                result: USIZE,
            },
        ));

        // Identity transmutes: `T -> [T; 1]` and `[MaybeUninit<T>; 3] -> [T; 3]`.
        let arr_sws_1 = TypeId(156);
        w.interns.types.insert(base_desc(
            arr_sws_1,
            TypeKind::Array {
                element: w.struct_with_string,
                length: 1,
            },
            24,
        ));
        assert!(!w.has_sink_stmt(
            vec![w.struct_with_string],
            arr_sws_1,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, w.struct_with_string),
                result: arr_sws_1,
            },
        ));
        let f_uninit = w.interns.intern_str("uninit");
        let f_value = w.interns.intern_str("value");
        let mu_name = w.interns.intern_str("MaybeUninit");
        let maybe_uninit_sws = TypeId(157);
        w.interns.types.insert(base_desc(
            maybe_uninit_sws,
            TypeKind::Adt {
                def: def(93),
                args: vec![w.struct_with_string],
                meta: AdtMeta::default(),
                kind: AdtKind::Union {
                    name: mu_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_uninit),
                            ty: UNIT,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_value),
                            ty: w.struct_with_string,
                            offset: 0,
                        },
                    ],
                },
            },
            24,
        ));
        let arr_uninit_3 = TypeId(158);
        w.interns.types.insert(base_desc(
            arr_uninit_3,
            TypeKind::Array {
                element: maybe_uninit_sws,
                length: 3,
            },
            72,
        ));
        let arr_sws_3 = TypeId(159);
        w.interns.types.insert(base_desc(
            arr_sws_3,
            TypeKind::Array {
                element: w.struct_with_string,
                length: 3,
            },
            72,
        ));
        assert!(!w.has_sink_stmt(
            vec![arr_uninit_3],
            arr_sws_3,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, arr_uninit_3),
                result: arr_sws_3,
            },
        ));

        // Safe `Box<dyn Trait>` argument to a direct call must NOT be mistaken for a raw byte ptr.
        let box_name = w.interns.intern_str("Box");
        let mut box_dyn = base_desc(
            TypeId(160),
            TypeKind::Adt {
                def: def(94),
                args: vec![DYN_TRAIT],
                meta: AdtMeta {
                    abi: NominalAbi::Rust,
                    candidate: RepresentationCandidate::Box,
                    ..AdtMeta::default()
                },
                kind: AdtKind::Struct {
                    name: box_name,
                    fields: Vec::new(),
                },
            },
            16,
        );
        box_dyn.js.peeled = w.ptr_unit;
        w.interns.types.insert(box_dyn);
        let sym_resume = w.direct("std$panicking$resume_unwind$h1");
        assert!(!w.has_sink_call(sym_resume, CallSemantic::Ordinary, vec![TypeId(160)], UNIT,));

        // `Any::downcast_ref::<&str>`: `PtrToPtr(*const dyn Trait -> *const &str)` is clean,
        // while `PtrToPtr(*const dyn Trait -> *const StructWithString)` still fails closed.
        let ptr_dyn = TypeId(161);
        w.interns.types.insert(base_desc(
            ptr_dyn,
            TypeKind::RawPointer {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            16,
        ));
        assert!(!w.has_sink_stmt(
            vec![ptr_dyn],
            w.ptr_ref_str,
            Rvalue::Cast {
                kind: CastKind::PtrToPtr,
                value: copy(1, ptr_dyn),
                result: w.ptr_ref_str,
            },
        ));
        assert!(w.has_sink_stmt(
            vec![ptr_dyn],
            w.ptr_struct_with_string,
            Rvalue::Cast {
                kind: CastKind::PtrToPtr,
                value: copy(1, ptr_dyn),
                result: w.ptr_struct_with_string,
            },
        ));

        // Soundness guard: transmuting a by-value struct containing `String` to `(usize, usize)`
        // MUST still set `HAS_STR_PROV_SINK` even though `direct_ty_may_be_str_or_byte_ptr` is false.
        assert!(w.has_sink_stmt(
            vec![w.struct_with_string],
            w.tup_usize_usize,
            Rvalue::Cast {
                kind: CastKind::Transmute,
                value: copy(1, w.struct_with_string),
                result: w.tup_usize_usize,
            },
        ));
    }
}
