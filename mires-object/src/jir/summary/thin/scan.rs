//! Single-pass function scanner and iterative `ConstTree` / `TypeTable` provenance helpers.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;

use crate::ident::JsName;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::CallerLocation;
use crate::jir::semantic::{
    AggregateKind, AssertMessage, BasicBlock, BinaryOp, BlockId, BodySemantic, BorrowKind, Call,
    CallSemantic, Callee, CastKind, ConstTree, Constant, DefinitionId, DropGlue, FnBody,
    GlobalReference, HostPayload, LocalId, Operand, OperandKind, Place, Projection, RawPointerKind,
    Rvalue, StandardOperation, Statement, StatementKind, Terminator, TypeId, Unwind,
};
use crate::jir::types::{
    AdtKind, FieldIdx, IntWidth, NominalAbi, RepresentationCandidate, TypeKind, TypeTable,
    TypeWalk, VariantIdx,
};

use super::{ThinCallEdge, ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind};

pub(super) struct ThinScan<'a> {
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
    pub(super) fn new(func: &'a FnBody, interns: &'a Interns, reachable: &'a [BlockId]) -> Self {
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

    pub(super) fn scan_function_header(&mut self) {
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
            match op {
                StandardOperation::PanicHookInstall => {
                    self.flags.insert(ThinFlags::IS_PANIC_HOOK_INSTALL);
                }
                StandardOperation::PanicHasCustomHook => {
                    self.flags.insert(ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK);
                }
                _ => {}
            }
        }
    }

    pub(super) fn scan_block(&mut self, block_in_loop: bool, block: &BasicBlock) {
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
                    self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
                }
                self.check_direct_container_ty(*result);
                if matches!(kind, AggregateKind::RawPointer { .. })
                    || is_forging_aggregate_ty(self.types(), *result)
                {
                    self.disqualify_dyn_principals(*result);
                }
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
                // `core::slice::align_to` and incompatible aggregate pointer-cast zombies both
                // query `JsCx::current_fact()` / `fact_of()` even when source maps are disabled.
                self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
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
                if !is_safe_ptr_to_ptr_for_cha(types, op.ty, result) {
                    self.disqualify_dyn_principals(result);
                }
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
        // Unsupported transmutes may emit lowering zombies that read `OriginTable` spans.
        self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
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
        let safe_const_dangling = is_thin_sized_raw_ptr(types, to)
            && op.is_some_and(is_provenance_free_const_scalar_operand);
        if !is_safe_ptr_to_ptr_for_cha(types, from, to) && !safe_const_dangling {
            self.disqualify_dyn_principals(to);
        }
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
                track_caller,
                ..
            } => {
                self.flags.insert(ThinFlags::MAY_THROW);
                self.is_pure_leaf = false;
                if !self.func.signature.abi.caller_location
                    && matches!(
                        track_caller,
                        CallerLocation::None | CallerLocation::NotTracked
                    )
                {
                    self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
                }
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
                self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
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
            HostPayload::Block(_) => {
                self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                self.flags.insert(ThinFlags::HAS_HOST_BLOCK);
                self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
            }
            HostPayload::Extern(_) => {
                self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
            }
            HostPayload::Marker { section, .. } => {
                if let Some(sec) = self.interns.str(*section) {
                    if HostIntrinsic::from_section(sec).is_some_and(HostIntrinsic::is_host_box) {
                        self.flags.insert(ThinFlags::HAS_BOX_OR_UNSIZE);
                    }
                } else {
                    self.flags.insert(ThinFlags::HAS_HOST_OR_ZOMBIE);
                    self.flags.insert(ThinFlags::HAS_HOST_BLOCK);
                    self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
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

    fn scan_runtime_member(&mut self, member: StrId, call: &Call) {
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

    fn scan_intrinsic(&mut self, name: StrId, intr_types: &[TypeId], call: &Call) {
        let sym_opt = self.interns.str(name);
        let non_forging_cha = sym_opt.is_some_and(|sym| {
            is_non_forging_cha_intrinsic(sym) || matches!(sym, "transmute" | "transmute_unchecked")
        });
        if !non_forging_cha {
            self.disqualify_dyn_principals(call.destination.ty);
            for arg in &call.arguments {
                if is_mut_ptr_or_ref(self.types(), arg.ty) {
                    self.disqualify_dyn_principals(arg.ty);
                }
            }
        }
        let Some(sym) = sym_opt else {
            self.flags.insert(ThinFlags::MAY_THROW);
            self.flags.insert(ThinFlags::HAS_RAW_BYTE_DEREF);
            self.flags.insert(ThinFlags::HAS_STR_PROV_SINK);
            self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
            return;
        };
        if sym == "caller_location" {
            if !self.func.signature.abi.caller_location
                && matches!(
                    call.track_caller,
                    CallerLocation::None | CallerLocation::NotTracked
                )
            {
                self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
            }
        } else if !is_infallible_intrinsic(sym, intr_types, self.types()) {
            self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
        }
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
                    self.disqualify_dyn_principals(call.destination.ty);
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
                    if let Some(ptr_ty) = cur_ty {
                        if let Some(desc) = types.get(types.peeled(ptr_ty)) {
                            if desc.js.pointer_form()
                                == Some(crate::jir::types::PointerForm::FatTail)
                            {
                                if let Some(pointee) = types.pointee(ptr_ty) {
                                    if let Some(tail) = types.unsized_tail(types.peeled(pointee)) {
                                        // Iteratively peel nested DST wrappers (e.g.
                                        // `Outer<Inner<Foreign>>`) to check the leaf unsized tail;
                                        // bound depth to fail closed on cyclic descriptors.
                                        let mut cur = types.peeled(tail.ty);
                                        let mut depth = 0usize;
                                        let mut cyclic = false;
                                        while let Some(next_tail) = types.unsized_tail(cur) {
                                            depth += 1;
                                            if depth > 64 {
                                                cyclic = true;
                                                break;
                                            }
                                            cur = types.peeled(next_tail.ty);
                                        }
                                        let tail_supported = !cyclic
                                            && matches!(
                                                types.get(cur).map(|d| &d.kind),
                                                Some(
                                                    TypeKind::Slice(_)
                                                        | TypeKind::Str
                                                        | TypeKind::Dynamic { .. }
                                                )
                                            );
                                        if !tail_supported {
                                            self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if is_write {
                        self.is_pure_leaf = false;
                    }
                    cur_ty = cur_ty.and_then(|ty| types.pointee(ty));
                    if is_write
                        && cur_ty.is_some_and(|ty| {
                            matches!(
                                types.get(types.peeled(ty)).map(|d| &d.kind),
                                Some(TypeKind::Str)
                            )
                        })
                    {
                        self.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
                    }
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
                    principal: Some(key),
                    ..
                } => {
                    self.dyn_disqualified.insert(key.def);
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
            if desc.js.enum_repr().is_some()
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
            if let Some(tail) = desc.js.unsized_tail() {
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

    pub(super) fn finish(mut self, reachable_blocks: usize) -> ThinSummary {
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
        ThinSummary::new(
            self.flags,
            est_bytes,
            ThinSummaryKind::Function(ThinFnSummary {
                inline_hint: self.func.signature.abi.inline,
                block_count: reachable_blocks.min(u16::MAX as usize) as u16,
                op_count: self.op_count.min(u32::from(u16::MAX)) as u16,
                param_count: self.func.signature.abi.parameters.min(255) as u8,
                call_edges,
                dyn_disqualified_traits: self.dyn_disqualified.into_iter().collect(),
                enum_escape_types: self.enum_escapes.into_iter().collect(),
                drop_glue_ty: self.func.semantic.drop_glue_ty(),
            }),
        )
    }
}

// -------------------------------------------------------------------------------------------
// Iterative ConstTree and TypeTable helpers
// -------------------------------------------------------------------------------------------

pub(super) fn scan_const_tree(root: &ConstTree, flags: &mut ThinFlags, is_static_init: bool) {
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

pub(super) fn const_tree_is_zero_container(root: &ConstTree) -> bool {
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
        if desc.candidate() == RepresentationCandidate::Box {
            return true;
        }
        match &desc.kind {
            TypeKind::RawPointer { .. } | TypeKind::Reference { .. } => return true,
            TypeKind::Adt {
                abi: NominalAbi::Transparent,
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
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
                abi: NominalAbi::Transparent,
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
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
    let Some(dst_desc) = types.get(dst_peeled) else {
        return false;
    };
    if dst_desc.candidate() == RepresentationCandidate::String {
        return true;
    }
    match &dst_desc.kind {
        TypeKind::Reference { pointee, .. } => matches!(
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
        if raw_desc.candidate() == RepresentationCandidate::Box {
            return false;
        }
        let peeled = types.peeled(ty);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.candidate() == RepresentationCandidate::Box {
            return false;
        }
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
                abi,
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if *abi == NominalAbi::Transparent {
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
                args, abi, kind, ..
            } => {
                if desc.candidate() == RepresentationCandidate::String {
                    return !crossed_raw_or_seq;
                }
                if desc.candidate() == RepresentationCandidate::Box {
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
                        if let Some(tail) = desc.js.unsized_tail() {
                            crossed_indirection = true;
                            ty = tail.ty;
                            continue;
                        }
                        if *abi == NominalAbi::Transparent {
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
                        variants[VariantIdx(0)].fields.as_slice()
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

pub(super) fn ty_contains_candidate_by_value(
    types: &TypeTable,
    ty: TypeId,
    target: RepresentationCandidate,
) -> bool {
    let mut found = false;
    types.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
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

fn type_carries_any_dyn(types: &TypeTable, root: TypeId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } => return true,
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => stack.push(*element),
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
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
                stack.extend(coro.upvars.iter().copied());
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
            | TypeKind::Foreign(_) => {}
        }
    }
    false
}

fn unsized_dyn_principal(types: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let mut cur = ty;
    for _ in 0..16 {
        let peeled = types.peeled(cur);
        let desc = types.get(peeled)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => return principal.map(|key| key.def),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !desc.layout.is_sized() => {
                cur = desc
                    .js
                    .unsized_tail()
                    .map(|tf| tf.ty)
                    .or_else(|| fields.last().map(|f| f.ty))?;
            }
            _ => return None,
        }
    }
    None
}

fn unsized_non_tail_carries_dyn(types: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..16 {
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } => return false,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !desc.layout.is_sized() => {
                let tail_idx = desc
                    .js
                    .unsized_tail()
                    .map(|tf| tf.field)
                    .or_else(|| fields.len().checked_sub(1).map(|i| FieldIdx(i as u32)));
                let Some(tail_idx) = tail_idx else {
                    return true;
                };
                for (i, field) in fields.iter_enumerated() {
                    if i != tail_idx && type_carries_any_dyn(types, field.ty) {
                        return true;
                    }
                }
                let Some(tail_field) = fields.get(tail_idx) else {
                    return true;
                };
                cur = tail_field.ty;
            }
            _ => return true,
        }
    }
    true
}

fn same_dyn_principal_cast(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_p = types.peeled(from);
    let to_p = types.peeled(to);
    if from_p == to_p {
        return true;
    }
    let (Some(from_pt), Some(to_pt)) = (types.pointee(from_p), types.pointee(to_p)) else {
        return false;
    };
    let from_pt_p = types.peeled(from_pt);
    let to_pt_p = types.peeled(to_pt);
    if from_pt_p == to_pt_p {
        return true;
    }
    if let (Some(p_from), Some(p_to)) = (
        unsized_dyn_principal(types, from_pt_p),
        unsized_dyn_principal(types, to_pt_p),
    ) {
        return p_from == p_to && !unsized_non_tail_carries_dyn(types, to_pt_p);
    }
    false
}

fn is_thin_sized_raw_ptr(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    matches!(
        types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if types.get(types.peeled(*pointee)).is_some_and(|d| d.layout.is_sized())
    )
}

fn is_provenance_free_const_scalar_operand(op: &Operand) -> bool {
    match &op.kind {
        OperandKind::Constant(Constant::Scalar { .. }) => true,
        OperandKind::Constant(Constant::Memory(tree)) => {
            matches!(tree, ConstTree::Scalar { .. })
                || matches!(tree, ConstTree::Variant { fields, .. } if fields.is_empty())
        }
        _ => false,
    }
}

fn is_safe_ptr_to_ptr_for_cha(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if same_dyn_principal_cast(types, from, to) {
        return true;
    }
    let from_p = types.peeled(from);
    let to_p = types.peeled(to);
    let (
        Some(TypeKind::RawPointer {
            pointee: from_pt, ..
        }),
        Some(TypeKind::RawPointer { pointee: to_pt, .. }),
    ) = (
        types.get(from_p).map(|d| &d.kind),
        types.get(to_p).map(|d| &d.kind),
    )
    else {
        return false;
    };
    let from_pt_p = types.peeled(*from_pt);
    let to_pt_p = types.peeled(*to_pt);
    if !types.get(to_pt_p).is_some_and(|d| d.layout.is_sized()) {
        return false;
    }
    if types.byte_element(from_pt_p) || types.is_zst(from_pt_p) {
        return true;
    }
    if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
        types.get(from_pt_p).map(|d| &d.kind)
    {
        if types.peeled(*elem) == to_pt_p {
            return true;
        }
    }
    if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
        types.get(to_pt_p).map(|d| &d.kind)
    {
        if types.peeled(*elem) == from_pt_p {
            return true;
        }
    }
    false
}

fn is_multi_payload_union(types: &TypeTable, ty: TypeId) -> bool {
    for candidate in [ty, types.peeled(ty)] {
        if let Some(TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        }) = types.get(candidate).map(|d| &d.kind)
        {
            let non_zst = fields.iter().filter(|f| !types.is_zst(f.ty)).count();
            if non_zst > 1 {
                return true;
            }
        }
    }
    false
}

fn is_forging_aggregate_ty(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. })
    ) || is_multi_payload_union(types, ty)
}

fn is_non_forging_cha_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "copy"
            | "copy_nonoverlapping"
            | "read_via_copy"
            | "write_via_move"
            | "forget"
            | "black_box"
            | "likely"
            | "unlikely"
            | "assume"
            | "size_of_val"
            | "align_of_val"
            | "min_align_of_val"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_guaranteed_cmp"
            | "is_val_statically_known"
            | "raw_eq"
    )
}

/// Returns `true` only for intrinsics whose lowering never calls `JsCx::zombie` or
/// `JsCx::current_fact` (so `OriginTable` spans are never read when source maps are off).
fn is_infallible_intrinsic(name: &str, intr_types: &[TypeId], types: &TypeTable) -> bool {
    match name {
        "assume"
        | "likely"
        | "unlikely"
        | "forget"
        | "black_box"
        | "breakpoint"
        | "abort"
        | "cold_path"
        | "is_val_statically_known"
        | "assert_inhabited"
        | "assert_zero_valid"
        | "assert_mem_uninitialized_valid"
        | "discriminant_value"
        | "needs_drop"
        | "type_id"
        | "type_name"
        | "catch_unwind"
        | "ptr_metadata"
        | "select_unpredictable" => true,
        "size_of" | "align_of" => intr_types
            .first()
            .and_then(|&ty| types.get(ty))
            .is_some_and(|d| d.layout.size().is_some()),
        _ => false,
    }
}
