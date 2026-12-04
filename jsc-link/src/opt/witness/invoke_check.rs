//! Independent conservative verifier for whole-program `prune_invoke` rewrites.
//!
//! Deliberately imports NOTHING from `super::super::prune_invoke`: maintains its own exhaustive
//! op-throw classifier, audited sysroot runtime allowlist, unwind-chain validator, and panic-mode
//! detector so a bug in `prune_invoke` cannot validate itself.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use crate::analysis::refs::{self, RefScan};
use crate::item::{AllocatorProvider, ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, CellId, Func, Op, OpKind, RBlock, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, BodyKind, BodySemantic, CallSemantic, Callee, CastKind, DropGlue, HostPayload,
    ItemId, StandardOperation, UnaryOp, VtableEntry,
};
use crate::jir::types::{TypeId, TypeKind, TypeTable};

use super::{current_witness_fault, InvokePruneReason, InvokePrunedSite, WitnessError};

const MAX_UNWIND_DAG_BLOCKS: usize = 64;

const WITNESS_PAR_FUNC_THRESHOLD: usize = 32;
const WITNESS_SCAN_CHUNK_SIZE: usize = 128;

fn is_invoke_prune_fault_injected() -> bool {
    current_witness_fault().is_some_and(|fault| {
        fault
            .split(|c: char| c == ',' || c.is_whitespace())
            .any(|tok| matches!(tok, "prune-invoke" | "all" | "1"))
    })
}

/// Reusable whole-program context for independent `prune_invoke` witness verification.
///
/// Built once per `prune_invoke::run_checked` batch on the calling thread (capturing any
/// thread-local test fault injection) and shared (`Sync`) across parallel per-function checks via
/// `OnceLock`-cached independent whole-program facts.
pub(crate) struct InvokeCheckProgram<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    fault_injected: bool,
    base: OnceLock<WitnessBaseFacts<'a>>,
    vtable_scope: OnceLock<Result<WitnessVtableScope<'a>, String>>,
    indirect_scope: OnceLock<Result<WitnessIndirectScope<'a>, String>>,
    may_throw: OnceLock<WitnessMayThrow<'a>>,
}

impl<'a> InvokeCheckProgram<'a> {
    pub(crate) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        Self {
            table,
            pre_funcs,
            live,
            extra_roots,
            fault_injected: is_invoke_prune_fault_injected(),
            base: OnceLock::new(),
            vtable_scope: OnceLock::new(),
            indirect_scope: OnceLock::new(),
            may_throw: OnceLock::new(),
        }
    }

    /// Pre-computes shared whole-program facts on the calling thread before parallel per-function
    /// verification when any planned site requires callee throwability analysis.
    pub(crate) fn prepare_for_sites<'b>(
        &self,
        sites: impl IntoIterator<Item = (&'b Func, &'b Interns, &'b [InvokePrunedSite])>,
    ) {
        if self.fault_injected || is_invoke_prune_fault_injected() {
            return;
        }
        let mut needs_base = false;
        let mut needs_may_throw = false;
        for (func, interns, func_sites) in sites {
            for site in func_sites {
                if site.reason != InvokePruneReason::ProtectedOpCannotThrow {
                    continue;
                }
                let Some(block) = func.blocks.get(site.block) else {
                    continue;
                };
                for op in block.all_ops() {
                    if matches!(op.kind, OpKind::Assert { .. }) {
                        needs_base = true;
                    }
                    match witness_classify_op_throw(func, op, interns, || {
                        self.base().has_unwinding_panic
                    }) {
                        WitnessOpThrow::CannotThrow | WitnessOpThrow::DirectThrow(_) => {}
                        WitnessOpThrow::DirectCallee(name)
                        | WitnessOpThrow::ForeignCallee(name) => {
                            needs_base = true;
                            if self.pre_funcs.get(name).is_some_and(Result::is_ok)
                                && !self.base().aborting_panic_impls.contains(name)
                            {
                                needs_may_throw = true;
                                break;
                            }
                        }
                        WitnessOpThrow::DynamicDrop
                        | WitnessOpThrow::VirtualCall { .. }
                        | WitnessOpThrow::IndirectCall { .. } => {
                            needs_may_throw = true;
                            break;
                        }
                    }
                }
                if needs_may_throw {
                    break;
                }
            }
            if needs_may_throw {
                break;
            }
        }
        if needs_may_throw {
            let _ = self.may_throw();
        } else if needs_base {
            let _ = self.base();
        }
    }

    fn base(&self) -> &WitnessBaseFacts<'a> {
        self.base
            .get_or_init(|| build_witness_base_facts(self.table, self.pre_funcs))
    }

    fn vtables(&self) -> Result<&WitnessVtableScope<'a>, String> {
        match self
            .vtable_scope
            .get_or_init(|| build_witness_vtable_scope(&self.base().table_map, self.live))
        {
            Ok(scope) => Ok(scope),
            Err(err) => Err(err.clone()),
        }
    }

    fn indirect(&self) -> Result<&WitnessIndirectScope<'a>, String> {
        match self.indirect_scope.get_or_init(|| {
            build_witness_indirect_scope(
                &self.base().table_map,
                self.pre_funcs,
                self.live,
                self.extra_roots,
            )
        }) {
            Ok(scope) => Ok(scope),
            Err(err) => Err(err.clone()),
        }
    }

    fn may_throw(&self) -> &WitnessMayThrow<'a> {
        self.may_throw.get_or_init(|| WitnessMayThrow::build(self))
    }

    fn verify_callee_cannot_throw(&self, name: &str) -> Result<(), String> {
        let base = self.base();
        if base.aborting_panic_impls.contains(name) {
            return Ok(());
        }
        if self.pre_funcs.get(name).is_some_and(Result::is_ok) {
            let mt = self.may_throw();
            if mt
                .name_to_id
                .get(name)
                .is_none_or(|&id| mt.node_throws[id as usize])
            {
                return Err(format!("callee `{name}` may throw"));
            }
            return Ok(());
        }
        let item = base
            .table_map
            .get(name)
            .copied()
            .ok_or_else(|| format!("unresolved callee `{name}` may throw"))?;
        match item.kind {
            ItemKind::Alloc => {
                if base.has_custom_allocator {
                    return Err(format!(
                        "allocator shim `{name}` with custom allocator may throw"
                    ));
                }
                Ok(())
            }
            ItemKind::Import => Err(format!("foreign import `{name}` may throw")),
            ItemKind::Fn => Err(format!(
                "JIR-declined or opaque function `{name}` may throw"
            )),
            other => Err(format!("callee `{name}` of kind {other:?} may throw")),
        }
    }

    fn verify_dynamic_drop_cannot_throw(&self) -> Result<(), String> {
        let vtables = self.vtables()?;
        if vtables.drops.is_empty() {
            return Ok(());
        }
        let mt = self.may_throw();
        if let Some(nid) = mt.dyn_drop_node {
            return if mt.node_throws[nid as usize] {
                Err("dynamic drop target may throw".to_owned())
            } else {
                Ok(())
            };
        }
        for &drop_name in &vtables.drops {
            self.verify_callee_cannot_throw(drop_name)?;
        }
        Ok(())
    }

    fn verify_virtual_call_cannot_throw(&self, slot: u32) -> Result<(), String> {
        let vtables = self.vtables()?;
        let targets = vtables
            .methods
            .get(&slot)
            .ok_or_else(|| format!("unbounded virtual call at slot {slot}"))?;
        let mt = self.may_throw();
        if let Some(&nid) = mt.virtual_nodes.get(&slot) {
            return if mt.node_throws[nid as usize] {
                Err(format!("virtual call at slot {slot} may throw"))
            } else {
                Ok(())
            };
        }
        for &method_name in targets {
            self.verify_callee_cannot_throw(method_name)?;
        }
        Ok(())
    }

    fn verify_indirect_call_cannot_throw(&self, signature: TypeId) -> Result<(), String> {
        let indirect = self.indirect()?;
        let targets = indirect
            .scan
            .fn_pointer_targets
            .get(&signature)
            .ok_or_else(|| format!("unbounded indirect call for signature ty#{}", signature.0))?;
        let mt = self.may_throw();
        if let Some(&nid) = mt.indirect_sig_nodes.get(&signature) {
            return if mt.node_throws[nid as usize] {
                Err(format!(
                    "indirect call for signature ty#{} may throw",
                    signature.0
                ))
            } else {
                Ok(())
            };
        }
        for &name in &indirect.static_fn_refs {
            self.verify_callee_cannot_throw(name)?;
        }
        for item_id in indirect.scan.named.iter().chain(targets.iter()) {
            let item_names = indirect
                .by_item
                .get(item_id)
                .ok_or_else(|| format!("indirect target {item_id:?} has no JIR item"))?;
            for &name in item_names {
                self.verify_callee_cannot_throw(name)?;
            }
        }
        Ok(())
    }
}

/// Independent validator for `prune_invoke` using a pre-constructed [`InvokeCheckProgram`].
pub(crate) fn check_invoke_pruning_with_program(
    program: &InvokeCheckProgram<'_>,
    pre_func: &Func,
    interns: &Interns,
    sites: &[InvokePrunedSite],
) -> Result<(), WitnessError> {
    if program.fault_injected || is_invoke_prune_fault_injected() {
        return Err(WitnessError::InvokePruneFaultInjected);
    }
    if sites.is_empty() {
        return Err(WitnessError::InvokePruneNoSites);
    }

    for site in sites {
        let block = pre_func
            .blocks
            .get(site.block)
            .ok_or(WitnessError::InvokePruneMissingBlock(site.block))?;
        let RTerm::Invoke { unwind, .. } = &block.term else {
            return Err(WitnessError::InvokePruneNotInvoke(site.block));
        };
        match site.reason {
            InvokePruneReason::NoopUnwindChain => {
                witness_check_noop_unwind_chain(pre_func, interns, unwind.0, |link_name| {
                    verify_empty_return_callee(interns, link_name, program.pre_funcs)
                })
                .map_err(WitnessError::InvokePruneNoopChain)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                verify_protected_block_cannot_throw(pre_func, block, interns, program)
                    .map_err(WitnessError::InvokePruneMayThrow)?;
            }
        }
    }
    Ok(())
}

/// Independent validator for `prune_invoke`: re-derives every pruned `Invoke` claim against
/// pre-prune `pre_funcs`, `table`, and `live` without calling any `prune_invoke` helper.
#[cfg(test)]
pub(crate) fn check_invoke_pruning(
    pre_func: &Func,
    interns: &Interns,
    sites: &[InvokePrunedSite],
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<(), WitnessError> {
    let program = InvokeCheckProgram::new(table, pre_funcs, live, extra_roots);
    check_invoke_pruning_with_program(&program, pre_func, interns, sites)
}

/// Independent conservative allowlist of non-host-throwing sysroot runtime helpers in
/// `runtime/shim.js`. Any helper throwing bare JS errors (e.g. `bstr_utf8_bytes`, `bstr_str_in`),
/// calling user callbacks (e.g. `bstr_sub*`), constructing Proxy membranes (`bstr_ref*`), or
/// creating catchable Rust panics (`js_panic_error`) is strictly excluded.
pub(super) fn witness_is_non_throwing_sysroot_member(sym: &str) -> bool {
    matches!(
        sym,
        "alloc"
            | "dealloc"
            | "realloc"
            | "alloc_zeroed"
            | "alloc_error"
            | "panic"
            | "abort"
            | "abort_error"
            | "js_abort"
            | "unreachable"
            | "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "bcmp"
            | "strlen"
            | "copy"
            | "copy_nonoverlapping"
            | "write_bytes"
            | "compare_bytes"
            | "overwrite"
            | "_put"
            | "box"
            | "prefix"
            | "unproject"
            | "pod_unproject_or"
            | "field_ptr"
            | "unproject_field"
            | "unproject_field_or"
            | "pod_stride_view"
            | "union_field"
            | "erase"
            | "unref"
            | "unscale"
            | "unscale_scalar"
            | "unscale_pod_scalar"
            | "unscale_uninit"
            | "unscale_1_ind"
            | "dyn_from_raw"
            | "scale"
            | "scale_scalar"
            | "byte_sign"
            | "read_byte"
            | "write_byte"
            | "read_byte_at"
            | "write_byte_at"
            | "retype"
            | "retype_rc"
            | "offset"
            | "offset_from"
            | "ptr_eq"
            | "slice_ptr_eq"
            | "fat_ptr_eq"
            | "ptr_cmp"
            | "slice_ptr_cmp"
            | "fat_ptr_cmp"
            | "addr"
            | "slice_from_parts"
            | "sfp"
            | "nstr_into_vec"
            | "nstr_ascii_lower"
            | "nstr_ascii_upper"
            | "bstr_cmp"
            | "bstr_find_char"
            | "bstr_rfind_char"
            | "bstr_find_str"
            | "bstr_rfind_str"
            | "chunk_slice"
            | "thin"
            | "tail_raw"
            | "tail_ref"
            | "tail_slice"
            | "tail_slice_raw"
            | "read_array"
            | "array_ref"
            | "write_array"
            | "unwindow"
            | "unwindow_slice"
            | "byte_slice_ref"
            | "str_bytes"
            | "str_bytes_mut"
            | "detach_str_memo"
            | "bytes_str"
            | "str_len"
            | "bstr_in"
            | "bstr_out"
            | "fstr_out"
            | "bstr_char"
            | "bstr_bytes"
            | "bstr_bytes_mut"
            | "bstr_of"
            | "bstr_boundary"
            | "bstr_get"
            | "bstr_get_from"
            | "bstr_get_to"
            | "bytes_is_ascii"
            | "bstr_trim"
            | "bstr_trim_start"
            | "bstr_trim_end"
            | "sb_new"
            | "sb_push"
            | "sb_push_char"
            | "sb_take"
            | "map_new"
            | "map_len"
            | "map_clear"
            | "map_has"
            | "map_set"
            | "map_get"
            | "map_del"
            | "map_keys"
            | "map_values"
            | "f2i"
            | "f2i_big"
            | "i2f32_big"
            | "fmod"
            | "fmodf"
            | "clone"
            | "u8array_from_bytes"
            | "native_f64_to_string"
            | "native_f32_to_string"
            | "fmt_float_fixed"
            | "fmt_int_hex"
            | "fmt_int_dec"
            | "rcgjs_fmt_float_parts"
            | "parse_f64"
            | "parse_f32"
            | "native_vec_new"
            | "typed_vec_push"
            | "native_vec_set_capacity"
            | "native_vec_set_len"
            | "ptr_is_null"
            | "host_str_to_lowercase"
            | "host_str_to_uppercase"
            | "_put_plain"
            | "_put_tracked"
            | "t_box_new_tracked"
            | "t_alloc_arr"
            | "t_alloc_z"
            | "t_realloc_ta"
            | "t_realloc_ta_checked"
            | "t_realloc_arr"
            | "t_realloc_arr_checked"
            | "t_dealloc_maybe"
            | "nv_grow_u8"
            | "nv_grow_i8"
            | "nv_grow_u16"
            | "nv_grow_i16"
            | "nv_grow_u32"
            | "nv_grow_i32"
            | "nv_grow_f32"
            | "nv_grow_f64"
            | "nv_with_cap_u8"
            | "nv_with_cap_i8"
            | "nv_with_cap_u16"
            | "nv_with_cap_i16"
            | "nv_with_cap_u32"
            | "nv_with_cap_i32"
            | "nv_with_cap_f32"
            | "nv_with_cap_f64"
            | "nv_zeroed_u8"
            | "nv_zeroed_i8"
            | "nv_zeroed_u16"
            | "nv_zeroed_i16"
            | "nv_zeroed_u32"
            | "nv_zeroed_i32"
            | "nv_zeroed_f32"
            | "nv_zeroed_f64"
            | "nv_reserve_u8"
            | "nv_reserve_i8"
            | "nv_reserve_u16"
            | "nv_reserve_i16"
            | "nv_reserve_u32"
            | "nv_reserve_i32"
            | "nv_reserve_f32"
            | "nv_reserve_f64"
            | "nv_zeroed_arr_p"
            | "nv_zeroed_arr_fn_p"
            | "nv_zeroed_arr_fn_tracked_p"
            | "nv_resize_zero_ta"
            | "nv_with_cap_arr"
            | "nv_zeroed_arr"
            | "nv_box_track_arr"
            | "nv_box_track_slot"
            | "nv_from_raw_ta"
            | "nv_from_raw_arr"
            | "nv_grow_one_arr"
            | "nv_reserve_arr"
            | "nv_try_reserve_ta"
            | "nv_try_reserve_arr"
            | "nv_shrink_ta"
            | "nv_shrink_arr"
            | "nstr_into_nvec"
    )
}

enum WitnessOpThrow<'a> {
    CannotThrow,
    DirectThrow(String),
    DirectCallee(&'a str),
    ForeignCallee(&'a str),
    DynamicDrop,
    VirtualCall { slot: u32 },
    IndirectCall { signature: TypeId },
}

fn witness_host_payload_cannot_throw(payload: &HostPayload, interns: &Interns) -> bool {
    match payload {
        HostPayload::Map { marker } => interns.str(*marker).is_some_and(|m| {
            matches!(
                m,
                "new"
                    | "len"
                    | "clear"
                    | "has"
                    | "set"
                    | "get"
                    | "getmut"
                    | "try_get"
                    | "try_getmut"
                    | "del"
                    | "keys"
                    | "values"
            )
        }),
        HostPayload::Marker {
            section, helpers, ..
        } => {
            if !helpers.is_empty() {
                return false;
            }
            interns
                .str(*section)
                .and_then(|s| s.strip_prefix("rcgjs.host."))
                .is_some_and(|marker| {
                    matches!(marker, "arrlit" | "rawpack" | "ssresc")
                        || rcgjs_object::host::HostOperation::from_marker(marker)
                            .is_some_and(|op| !op.may_throw())
                })
        }
        _ => false,
    }
}

fn witness_is_committed_fmt_kernel_call(
    func: &Func,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
) -> bool {
    let is_host_str = |v: ValueId| {
        func.values
            .get(v)
            .is_some_and(|def| def.carrier == Carrier::HostString)
    };
    match std_op {
        StandardOperation::FormatArgsToString => {
            args.len() == 1 && args.first().copied().is_some_and(is_host_str)
        }
        StandardOperation::StringFmtWriteFmt => {
            args.len() == 2 && args.get(1).copied().is_some_and(is_host_str)
        }
        StandardOperation::FormatArgsNew
        | StandardOperation::FormatArgumentNewDisplay
        | StandardOperation::FormatArgumentNewLowerHex
        | StandardOperation::FormatArgumentNewUpperHex => op.result.is_some_and(is_host_str),
        _ => false,
    }
}

fn witness_classify_intrinsic<'a>(
    func: &Func,
    name: StrId,
    args: &[ValueId],
    interns: &'a Interns,
) -> WitnessOpThrow<'a> {
    let Some(sym) = interns.str(name) else {
        return WitnessOpThrow::DirectThrow(format!("unresolvable intrinsic str#{}", name.0));
    };
    match sym {
        "catch_unwind" => WitnessOpThrow::DirectThrow(
            "intrinsic `catch_unwind` executes closure that may throw".to_owned(),
        ),
        "const_eval_select" => {
            let Some(runtime_arg) = args.get(2) else {
                return WitnessOpThrow::DirectThrow(
                    "const_eval_select missing runtime arm".to_owned(),
                );
            };
            let Some(vdef) = func.values.get(*runtime_arg) else {
                return WitnessOpThrow::DirectThrow(
                    "const_eval_select runtime arm value missing".to_owned(),
                );
            };
            let peeled = interns.types.peeled(vdef.ty);
            let Some(desc) = interns.types.get(peeled) else {
                return WitnessOpThrow::DirectThrow(
                    "const_eval_select runtime arm type missing".to_owned(),
                );
            };
            let TypeKind::FnDef {
                instance: Some(instance),
                ..
            } = &desc.kind
            else {
                return WitnessOpThrow::DirectThrow(
                    "const_eval_select runtime arm is not a resolved FnDef".to_owned(),
                );
            };
            let Some(target) = interns.str(instance.link_name) else {
                return WitnessOpThrow::DirectThrow(
                    "const_eval_select target link_name unresolvable".to_owned(),
                );
            };
            if crate::lower::js::host::is_marker_name(target) {
                return WitnessOpThrow::DirectThrow(format!(
                    "const_eval_select target `{target}` is a host marker"
                ));
            }
            WitnessOpThrow::DirectCallee(target)
        }
        _ => WitnessOpThrow::CannotThrow,
    }
}

/// Exhaustive conservative throw classifier — no wildcard arm on `OpKind` so any newly added JIR-R
/// op must be explicitly audited here.
fn witness_classify_op_throw<'a>(
    func: &Func,
    op: &Op,
    interns: &'a Interns,
    has_unwinding_panic: impl FnOnce() -> bool,
) -> WitnessOpThrow<'a> {
    let resolve = |id: StrId, label: &'static str| match interns.str(id) {
        Some(name) => WitnessOpThrow::DirectCallee(name),
        None => WitnessOpThrow::DirectThrow(format!("unresolvable {label} str#{}", id.0)),
    };
    match &op.kind {
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Const(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Materialize(_)
        | OpKind::Convert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. } => WitnessOpThrow::CannotThrow,
        OpKind::Zombie(_) => WitnessOpThrow::DirectThrow("zombie op may trap or throw".to_owned()),

        OpKind::Assert { .. } => {
            if !has_unwinding_panic() {
                WitnessOpThrow::CannotThrow
            } else {
                WitnessOpThrow::DirectThrow("assert may throw catchable panic".to_owned())
            }
        }
        OpKind::Host { payload, .. } => {
            if witness_host_payload_cannot_throw(payload, interns) {
                WitnessOpThrow::CannotThrow
            } else {
                WitnessOpThrow::DirectThrow("host payload may throw".to_owned())
            }
        }
        OpKind::Intrinsic {
            fallback: Some(d), ..
        } => resolve(d.link_name, "intrinsic fallback"),
        OpKind::Intrinsic {
            name,
            fallback: None,
            args,
            ..
        } => witness_classify_intrinsic(func, *name, args, interns),
        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => WitnessOpThrow::CannotThrow,
            DropGlue::Direct { link_name, .. } => resolve(*link_name, "direct drop"),
            DropGlue::Dynamic => WitnessOpThrow::DynamicDrop,
        },
        OpKind::Call {
            callee,
            args,
            semantic,
            host,
            ..
        } => {
            if let Some(hp) = host {
                return if witness_host_payload_cannot_throw(hp, interns) {
                    WitnessOpThrow::CannotThrow
                } else {
                    WitnessOpThrow::DirectThrow("call host payload may throw".to_owned())
                };
            }
            if matches!(semantic, CallSemantic::Host | CallSemantic::RawJavaScript) {
                return WitnessOpThrow::DirectThrow(format!(
                    "call semantic {semantic:?} may throw"
                ));
            }
            if let CallSemantic::Standard(std_op) = semantic {
                if witness_is_committed_fmt_kernel_call(func, op, *std_op, args) {
                    return WitnessOpThrow::CannotThrow;
                }
            }
            match callee {
                Callee::Nop => WitnessOpThrow::CannotThrow,
                Callee::Direct { link_name, .. } => {
                    let Some(s) = interns.str(*link_name) else {
                        return WitnessOpThrow::DirectThrow(format!(
                            "unresolvable direct call str#{}",
                            link_name.0
                        ));
                    };
                    if crate::lower::js::host::is_marker_name(s) {
                        return WitnessOpThrow::DirectThrow(format!(
                            "marker-named direct call `{s}` may throw"
                        ));
                    }
                    WitnessOpThrow::DirectCallee(s)
                }
                Callee::Intrinsic {
                    fallback: Some(d), ..
                } => resolve(d.link_name, "intrinsic fallback"),
                Callee::Intrinsic {
                    name,
                    fallback: None,
                    ..
                } => witness_classify_intrinsic(func, *name, args, interns),
                Callee::Runtime { member, sysroot } => {
                    let Some(m) = interns.str(*member) else {
                        return WitnessOpThrow::DirectThrow(format!(
                            "unresolvable runtime member str#{}",
                            member.0
                        ));
                    };
                    if !*sysroot {
                        return WitnessOpThrow::DirectThrow(format!(
                            "non-sysroot Callee::Runtime `{m}` may throw"
                        ));
                    }
                    if witness_is_non_throwing_sysroot_member(m) {
                        WitnessOpThrow::CannotThrow
                    } else {
                        WitnessOpThrow::DirectThrow(format!(
                            "sysroot runtime member `{m}` may throw"
                        ))
                    }
                }
                Callee::Foreign { symbol, .. } => match interns.str(*symbol) {
                    Some(sym) => WitnessOpThrow::ForeignCallee(sym),
                    None => WitnessOpThrow::DirectThrow(format!(
                        "unresolvable foreign symbol str#{}",
                        symbol.0
                    )),
                },
                Callee::Virtual { slot, .. } => WitnessOpThrow::VirtualCall { slot: *slot },
                Callee::Indirect { signature } => WitnessOpThrow::IndirectCall {
                    signature: *signature,
                },
            }
        }
    }
}

fn witness_is_empty_return_func(func: &Func) -> bool {
    func.blocks.len() == 1
        && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(None))
        && func.blocks[RBlockId(0)].plain_ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } | OpKind::Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                    function: None,
                    ..
                }
            )
        })
}

fn verify_empty_return_callee(
    interns: &Interns,
    link_name: StrId,
    pre_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
) -> Result<(), String> {
    let name = interns
        .str(link_name)
        .ok_or_else(|| format!("unresolvable str#{} in unwind noop call", link_name.0))?;
    let callee = pre_funcs
        .get(name)
        .and_then(|res| res.as_ref().ok())
        .ok_or_else(|| format!("unwind callee `{name}` has no compiled JIR body"))?;
    if witness_is_empty_return_func(callee) {
        Ok(())
    } else {
        Err(format!("unwind callee `{name}` is not an empty return"))
    }
}

fn witness_is_bool_or_int(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Integer { .. })
    )
}

fn witness_collect_escaped_cells(func: &Func) -> BTreeSet<CellId> {
    let mut escaped = BTreeSet::new();
    for b in &func.blocks {
        for op in b.all_ops() {
            if let OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            } = &op.kind
            {
                escaped.insert(*c);
            }
        }
    }
    escaped
}

fn witness_check_noop_unwind_chain<F>(
    func: &Func,
    interns: &Interns,
    start: RBlockId,
    mut check_empty_callee: F,
) -> Result<(), String>
where
    F: FnMut(StrId) -> Result<(), String>,
{
    let is_used = |v: ValueId| -> bool {
        func.blocks.iter().any(|b| {
            let mut found = false;
            for op in b.all_ops() {
                op.kind.for_each_use(|u| {
                    if u == v {
                        found = true;
                    }
                });
                if found {
                    return true;
                }
            }
            b.term.for_each_use(|u| {
                if u == v {
                    found = true;
                }
            });
            found
        })
    };
    let mut escaped_cells: Option<BTreeSet<CellId>> = None;

    let mut color: BTreeMap<RBlockId, u8> = BTreeMap::new();
    let mut stack: Vec<(RBlockId, bool)> = vec![(start, false)];
    let mut saw_throw = false;
    while let Some((cur, exiting)) = stack.pop() {
        if exiting {
            color.insert(cur, 2);
            continue;
        }
        match color.get(&cur).copied() {
            Some(2) => continue,
            Some(1) => return Err(format!("noop unwind DAG cycles at bb{}", cur.0)),
            _ => {}
        }
        if color.len() >= MAX_UNWIND_DAG_BLOCKS {
            return Err("noop unwind DAG exceeds 64-block bound".to_owned());
        }
        let block = func
            .blocks
            .get(cur)
            .ok_or_else(|| format!("missing unwind block bb{}", cur.0))?;
        for op in block.all_ops() {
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
                | OpKind::Discriminant(_) => {}
                OpKind::CellStore { cell, .. } => {
                    let escaped =
                        escaped_cells.get_or_insert_with(|| witness_collect_escaped_cells(func));
                    if escaped.contains(cell) {
                        return Err(format!(
                            "cell store to escaped cell c{} in unwind block bb{}",
                            cell.0, cur.0
                        ));
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                } => {}
                OpKind::Unary {
                    op: UnaryOp::Not | UnaryOp::Neg,
                    ty,
                    ..
                } => {
                    if !witness_is_bool_or_int(*ty, &interns.types) {
                        return Err(format!(
                            "unary op on non-bool/int type t{} in unwind block bb{}",
                            ty.0, cur.0
                        ));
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
                } => {
                    if !witness_is_bool_or_int(*ty, &interns.types) {
                        return Err(format!(
                            "binary op on non-bool/int type t{} in unwind block bb{}",
                            ty.0, cur.0
                        ));
                    }
                }
                OpKind::Cast {
                    kind:
                        CastKind::IntToInt
                        | CastKind::Subtype
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion,
                    ..
                } => {}
                OpKind::Intrinsic {
                    name,
                    fallback: None,
                    ..
                } if matches!(
                    interns.str(*name),
                    Some("assume" | "forget" | "cold_path" | "likely" | "unlikely")
                ) => {}
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct { link_name, .. } => check_empty_callee(*link_name)?,
                    DropGlue::Dynamic => {
                        return Err(format!("dynamic drop in unwind block bb{}", cur.0));
                    }
                },
                OpKind::Call {
                    callee: Callee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
                    host: None,
                    function: None,
                    ..
                } => {
                    if let Some(res) = op.result {
                        if is_used(res) {
                            return Err(format!("unwind call result v{} is used", res.0));
                        }
                    }
                    check_empty_callee(*link_name)?;
                }
                OpKind::Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                    function: None,
                    ..
                } => {
                    if let Some(res) = op.result {
                        if is_used(res) {
                            return Err(format!("unwind nop call result v{} is used", res.0));
                        }
                    }
                }
                other => {
                    return Err(format!("non-noop op {other:?} in unwind block bb{}", cur.0));
                }
            }
        }
        color.insert(cur, 1);
        stack.push((cur, true));
        match &block.term {
            RTerm::Throw(None) => {
                saw_throw = true;
            }
            RTerm::Unreachable => {}
            RTerm::Goto(next, _) => {
                stack.push((*next, false));
            }
            RTerm::Invoke { normal, unwind, .. } => {
                stack.push((unwind.0, false));
                stack.push((normal.0, false));
            }
            RTerm::Switch { cases, default, .. } => {
                stack.push((default.0, false));
                for &(_, target, _) in cases {
                    stack.push((target, false));
                }
            }
            other => {
                return Err(format!(
                    "unwind block bb{} terminates with {other:?}, not Throw(None)",
                    cur.0
                ));
            }
        }
    }
    if saw_throw {
        Ok(())
    } else {
        Err("noop unwind DAG never reaches Throw(None)".to_owned())
    }
}

fn witness_type_contains_fn_ptr(
    ty: TypeId,
    types: &TypeTable,
    seen: &mut BTreeSet<TypeId>,
) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    let Some(desc) = types.get(ty) else {
        return true;
    };
    match &desc.kind {
        TypeKind::FnPtr { .. } => true,
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            witness_type_contains_fn_ptr(*pointee, types, seen)
        }
        TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. } => {
            witness_type_contains_fn_ptr(*elem, types, seen)
        }
        TypeKind::Tuple(fields) => fields
            .iter()
            .any(|f| witness_type_contains_fn_ptr(*f, types, seen)),
        TypeKind::Adt { variants, .. } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| witness_type_contains_fn_ptr(f.ty, types, seen))
        }),
        _ => false,
    }
}

fn witness_op_fn_ptr_boundary_args<'a>(
    op: &'a Op,
    interns: Option<&Interns>,
    is_known_ok: impl FnOnce(&str) -> bool,
) -> Option<&'a [ValueId]> {
    match &op.kind {
        OpKind::Host { args, .. }
        | OpKind::Call {
            host: Some(_),
            args,
            ..
        } => Some(args.as_slice()),
        OpKind::Call {
            callee: Callee::Runtime { sysroot: false, .. },
            args,
            ..
        } => Some(args.as_slice()),
        OpKind::Call {
            callee: Callee::Foreign { symbol, .. },
            args,
            ..
        } => {
            let known_ok = interns
                .and_then(|i| i.str(*symbol))
                .is_some_and(is_known_ok);
            (!known_ok).then_some(args.as_slice())
        }
        _ => None,
    }
}

fn witness_panic_impl_reaches_js_panic_error(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    start: &str,
) -> bool {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut work: Vec<&str> = vec![start];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == "js_panic_error" {
            return true;
        }
        let Some(item) = table.get(cur) else {
            continue;
        };
        if let (Some(Ok(func)), Some(interns)) = (funcs.get(cur), item.jir.interns()) {
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call { callee, .. } = &op.kind else {
                        continue;
                    };
                    match callee {
                        Callee::Runtime { member, .. } => {
                            if interns.str(*member) == Some("js_panic_error") {
                                return true;
                            }
                        }
                        Callee::Foreign { symbol, .. } => {
                            if let Some(sym) = interns.str(*symbol) {
                                if sym == "js_panic_error" {
                                    return true;
                                }
                                if table.contains_key(sym) {
                                    work.push(sym);
                                }
                            }
                        }
                        Callee::Direct { link_name, .. } => {
                            if let Some(sym) = interns.str(*link_name) {
                                work.push(sym);
                            }
                        }
                        Callee::Intrinsic {
                            fallback: Some(d), ..
                        } => {
                            if let Some(sym) = interns.str(d.link_name) {
                                work.push(sym);
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else {
            for r in &item.refs {
                work.push(r.as_str());
            }
        }
    }
    false
}

struct WitnessBaseFacts<'a> {
    table_map: HashMap<&'a str, &'a LinkItem>,
    has_custom_allocator: bool,
    has_unwinding_panic: bool,
    aborting_panic_impls: HashSet<&'a str>,
}

struct WitnessVtableScope<'a> {
    drops: Vec<&'a str>,
    methods: HashMap<u32, Vec<&'a str>>,
}

struct WitnessIndirectScope<'a> {
    scan: RefScan,
    by_item: HashMap<ItemId, Vec<&'a str>>,
    static_fn_refs: Vec<&'a str>,
}

struct WitnessMayThrow<'a> {
    name_to_id: HashMap<&'a str, u32>,
    node_throws: Vec<bool>,
    dyn_drop_node: Option<u32>,
    virtual_nodes: HashMap<u32, u32>,
    indirect_sig_nodes: HashMap<TypeId, u32>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum WitnessDep {
    Func(u32),
    DynamicDrop,
    Virtual(u32),
    Indirect(TypeId),
}

enum WitnessTargetRes {
    CannotThrow,
    AlwaysThrows,
    Func(u32),
}

enum WitnessOpOutcome {
    CannotThrow,
    AlwaysThrows,
    Dep(WitnessDep),
}

enum WitnessInitFunc {
    NeverThrows,
    AlwaysThrows,
    Pending {
        direct_deps: Vec<WitnessDep>,
        pending_unwinds: Vec<(WitnessDep, RBlockId)>,
        visited: Vec<bool>,
    },
}

#[derive(Clone, Copy)]
enum WitnessListener {
    Propagate(u32),
    Unwind { fid: u32, block: RBlockId },
}

fn build_witness_base_facts<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
) -> WitnessBaseFacts<'a> {
    let mut table_map: HashMap<&'a str, &'a LinkItem> = HashMap::with_capacity(table.len());
    let mut has_custom_allocator = false;
    let mut panic_impls: Vec<&'a str> = Vec::new();
    for (name, item) in table {
        table_map.insert(name.as_str(), item);
        if matches!(
            item.allocator_provider,
            AllocatorProvider::Custom | AllocatorProvider::Conflict
        ) {
            has_custom_allocator = true;
        }
        if item.kind == ItemKind::Fn
            && item
                .jir
                .body
                .as_ref()
                .is_some_and(|body| body.semantic == BodySemantic::PanicImpl)
        {
            panic_impls.push(name.as_str());
        }
    }
    let mut has_unwinding_panic = false;
    let mut aborting_panic_impls = HashSet::new();
    for name in panic_impls {
        if witness_panic_impl_reaches_js_panic_error(table, pre_funcs, name) {
            has_unwinding_panic = true;
        } else {
            aborting_panic_impls.insert(name);
        }
    }
    WitnessBaseFacts {
        table_map,
        has_custom_allocator,
        has_unwinding_panic,
        aborting_panic_impls,
    }
}

fn build_witness_vtable_scope<'a>(
    table_map: &HashMap<&'a str, &'a LinkItem>,
    live: &BTreeSet<JsName>,
) -> Result<WitnessVtableScope<'a>, String> {
    let mut drops: Vec<&'a str> = Vec::new();
    let mut methods: HashMap<u32, Vec<&'a str>> = HashMap::new();
    for name in live {
        let Some(&item) = table_map.get(name.as_str()) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            return Err(format!("live vtable `{name}` lacks JIR body or interns"));
        };
        let BodyKind::Vtable { entries, .. } = &body.kind else {
            return Err(format!("live vtable `{name}` has non-vtable body kind"));
        };
        for (slot, entry) in entries.iter().enumerate() {
            match entry {
                VtableEntry::Drop(Some(d)) => {
                    let s = interns.str(d.link_name).ok_or_else(|| {
                        format!("live vtable `{name}` drop entry has invalid str")
                    })?;
                    drops.push(s);
                }
                VtableEntry::Method(m) => {
                    let s = interns.str(m.link_name).ok_or_else(|| {
                        format!("live vtable `{name}` slot {slot} has invalid str")
                    })?;
                    methods.entry(slot as u32).or_default().push(s);
                }
                _ => {}
            }
        }
    }
    drops.sort_unstable();
    drops.dedup();
    for targets in methods.values_mut() {
        targets.sort_unstable();
        targets.dedup();
    }
    Ok(WitnessVtableScope { drops, methods })
}

fn merge_witness_ref_scan(dst: &mut RefScan, src: RefScan) {
    dst.named.extend(src.named);
    dst.dropped.extend(src.dropped);
    for (ty, items) in src.fn_pointer_targets {
        dst.fn_pointer_targets.entry(ty).or_default().extend(items);
    }
}

fn build_witness_indirect_scope<'a>(
    table_map: &HashMap<&'a str, &'a LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<WitnessIndirectScope<'a>, String> {
    let mut static_fn_refs: Vec<&'a str> = Vec::new();
    for name in live {
        let Some(&item) = table_map.get(name.as_str()) else {
            continue;
        };
        match item.kind {
            ItemKind::Fn => {
                if !pre_funcs.get(name).is_some_and(Result::is_ok) {
                    return Err(format!(
                        "unbounded indirect call: live function `{name}` has no JIR body"
                    ));
                }
            }
            ItemKind::Vtable | ItemKind::Alloc | ItemKind::Import => {}
            _ => {
                for r in &item.refs {
                    if pre_funcs.get(r).is_some_and(Result::is_ok)
                        || table_map
                            .get(r.as_str())
                            .is_some_and(|it| matches!(it.kind, ItemKind::Fn | ItemKind::Import))
                    {
                        static_fn_refs.push(r.as_str());
                    }
                }
            }
        }
    }
    static_fn_refs.sort_unstable();
    static_fn_refs.dedup();

    let mut ok_entries: Vec<(&'a JsName, &'a Func)> = Vec::with_capacity(pre_funcs.len());
    let mut ok_names: HashSet<&'a str> = HashSet::with_capacity(pre_funcs.len());
    let mut by_item: HashMap<ItemId, Vec<&'a str>> = HashMap::with_capacity(pre_funcs.len());
    for (name, res) in pre_funcs {
        if let Ok(func) = res {
            ok_entries.push((name, func));
            ok_names.insert(name.as_str());
            by_item.entry(func.item).or_default().push(name.as_str());
        }
    }

    let extra_roots_set: HashSet<&str> = extra_roots.iter().map(String::as_str).collect();
    let mut seen = BTreeSet::new();
    for &(name, func) in &ok_entries {
        let Some(&item) = table_map.get(name.as_str()) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let is_root = item.linkage.root || extra_roots_set.contains(name.as_str());
        if is_root
            && func.sig.arguments.iter().any(|&arg_ty| {
                seen.clear();
                witness_type_contains_fn_ptr(arg_ty, &interns.types, &mut seen)
            })
        {
            return Err(format!(
                "unbounded indirect call: root `{name}` accepts a function pointer"
            ));
        }
    }

    let scan_chunk = |chunk: &[(&'a JsName, &'a Func)]| -> Result<RefScan, String> {
        let mut local_scan = RefScan::default();
        let mut local_seen = BTreeSet::new();
        for &(name, func) in chunk {
            let interns = table_map
                .get(name.as_str())
                .copied()
                .and_then(|it| it.jir.interns());
            let types = interns.map(|i| &i.types);
            for block in &func.blocks {
                for op in block.all_ops() {
                    refs::scan_op(func, op, types, &mut local_scan);
                    if let Some(args) =
                        witness_op_fn_ptr_boundary_args(op, interns, |s| ok_names.contains(s))
                    {
                        let Some(types) = types else {
                            return Err(format!(
                                "unbounded indirect call: missing types for `{name}`"
                            ));
                        };
                        if let Some(vdef) = op.result.and_then(|res_val| func.values.get(res_val)) {
                            local_seen.clear();
                            if witness_type_contains_fn_ptr(vdef.ty, types, &mut local_seen) {
                                return Err(format!(
                                    "unbounded indirect call: external/host op in `{name}` returns a fn ptr"
                                ));
                            }
                        }
                        if args.iter().any(|arg| {
                            func.values.get(*arg).is_some_and(|vdef| {
                                local_seen.clear();
                                witness_type_contains_fn_ptr(vdef.ty, types, &mut local_seen)
                            })
                        }) {
                            return Err(format!(
                                "unbounded indirect call: external/host op in `{name}` receives a fn ptr"
                            ));
                        }
                    }
                }
            }
        }
        Ok(local_scan)
    };

    let scan = if ok_entries.len() >= WITNESS_PAR_FUNC_THRESHOLD {
        let chunks: Vec<&[(&'a JsName, &'a Func)]> =
            ok_entries.chunks(WITNESS_SCAN_CHUNK_SIZE).collect();
        let partials = crate::par::map(&chunks, |&chunk| scan_chunk(chunk));
        let mut merged = RefScan::default();
        for part in partials {
            merge_witness_ref_scan(&mut merged, part?);
        }
        merged
    } else {
        scan_chunk(&ok_entries)?
    };

    Ok(WitnessIndirectScope {
        scan,
        by_item,
        static_fn_refs,
    })
}

fn witness_resolve_target(
    target: &str,
    base: &WitnessBaseFacts<'_>,
    name_to_id: &HashMap<&str, u32>,
) -> WitnessTargetRes {
    if base.aborting_panic_impls.contains(target) {
        return WitnessTargetRes::CannotThrow;
    }
    if let Some(&id) = name_to_id.get(target) {
        return WitnessTargetRes::Func(id);
    }
    if base
        .table_map
        .get(target)
        .is_some_and(|item| item.kind == ItemKind::Alloc && !base.has_custom_allocator)
    {
        return WitnessTargetRes::CannotThrow;
    }
    WitnessTargetRes::AlwaysThrows
}

fn witness_classify_op_dep(
    func: &Func,
    op: &Op,
    interns: &Interns,
    base: &WitnessBaseFacts<'_>,
    name_to_id: &HashMap<&str, u32>,
) -> WitnessOpOutcome {
    match witness_classify_op_throw(func, op, interns, || base.has_unwinding_panic) {
        WitnessOpThrow::CannotThrow => WitnessOpOutcome::CannotThrow,
        WitnessOpThrow::DirectThrow(_) => WitnessOpOutcome::AlwaysThrows,
        WitnessOpThrow::DirectCallee(name) => {
            match witness_resolve_target(name, base, name_to_id) {
                WitnessTargetRes::CannotThrow => WitnessOpOutcome::CannotThrow,
                WitnessTargetRes::AlwaysThrows => WitnessOpOutcome::AlwaysThrows,
                WitnessTargetRes::Func(id) => WitnessOpOutcome::Dep(WitnessDep::Func(id)),
            }
        }
        WitnessOpThrow::ForeignCallee(sym) => {
            if !base.table_map.contains_key(sym) {
                return WitnessOpOutcome::AlwaysThrows;
            }
            match witness_resolve_target(sym, base, name_to_id) {
                WitnessTargetRes::CannotThrow => WitnessOpOutcome::CannotThrow,
                WitnessTargetRes::AlwaysThrows => WitnessOpOutcome::AlwaysThrows,
                WitnessTargetRes::Func(id) => WitnessOpOutcome::Dep(WitnessDep::Func(id)),
            }
        }
        WitnessOpThrow::DynamicDrop => WitnessOpOutcome::Dep(WitnessDep::DynamicDrop),
        WitnessOpThrow::VirtualCall { slot } => WitnessOpOutcome::Dep(WitnessDep::Virtual(slot)),
        WitnessOpThrow::IndirectCall { signature } => {
            WitnessOpOutcome::Dep(WitnessDep::Indirect(signature))
        }
    }
}

fn witness_init_func(
    name: &JsName,
    func: &Func,
    interns: Option<&Interns>,
    base: &WitnessBaseFacts<'_>,
    name_to_id: &HashMap<&str, u32>,
) -> WitnessInitFunc {
    if base.aborting_panic_impls.contains(name.as_str()) {
        return WitnessInitFunc::NeverThrows;
    }
    let Some(interns) = interns else {
        return WitnessInitFunc::AlwaysThrows;
    };
    if func.blocks.is_empty() {
        return WitnessInitFunc::NeverThrows;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut work = vec![RBlockId(0)];
    let mut direct_deps = Vec::new();
    let mut pending_unwinds = Vec::new();
    while let Some(bi) = work.pop() {
        if visited.get(bi.0 as usize).copied().unwrap_or(true) {
            continue;
        }
        visited[bi.0 as usize] = true;
        let block = &func.blocks[bi];
        if matches!(block.term, RTerm::Throw(_)) {
            return WitnessInitFunc::AlwaysThrows;
        }
        for op in &block.plain_ops {
            match witness_classify_op_dep(func, op, interns, base, name_to_id) {
                WitnessOpOutcome::CannotThrow => {}
                WitnessOpOutcome::AlwaysThrows => return WitnessInitFunc::AlwaysThrows,
                WitnessOpOutcome::Dep(dep) => direct_deps.push(dep),
            }
        }
        match &block.term {
            RTerm::Invoke { op, normal, unwind } => {
                work.push(normal.0);
                match witness_classify_op_dep(func, op, interns, base, name_to_id) {
                    WitnessOpOutcome::CannotThrow => {}
                    WitnessOpOutcome::AlwaysThrows => work.push(unwind.0),
                    WitnessOpOutcome::Dep(dep) => pending_unwinds.push((dep, unwind.0)),
                }
            }
            other => {
                for succ in other.successors() {
                    work.push(succ);
                }
            }
        }
    }
    pending_unwinds.retain(|(_, bb)| !visited.get(bb.0 as usize).copied().unwrap_or(true));
    if direct_deps.is_empty() && pending_unwinds.is_empty() {
        return WitnessInitFunc::NeverThrows;
    }
    direct_deps.sort_unstable();
    direct_deps.dedup();
    pending_unwinds.sort_unstable();
    pending_unwinds.dedup();
    if pending_unwinds.is_empty() {
        visited = Vec::new();
    }
    WitnessInitFunc::Pending {
        direct_deps,
        pending_unwinds,
        visited,
    }
}

struct WitnessSolver<'a, 'b> {
    program: &'b InvokeCheckProgram<'a>,
    base: &'b WitnessBaseFacts<'a>,
    ok_entries: &'b [(&'a JsName, &'a Func, Option<&'a Interns>)],
    name_to_id: &'b HashMap<&'a str, u32>,
    node_throws: Vec<bool>,
    listeners: Vec<Vec<WitnessListener>>,
    queue: Vec<u32>,
    visited_by_func: Vec<Vec<bool>>,
    dyn_drop_node: Option<u32>,
    virtual_nodes: HashMap<u32, u32>,
    indirect_base_node: Option<u32>,
    indirect_sig_nodes: HashMap<TypeId, u32>,
}

impl WitnessSolver<'_, '_> {
    fn alloc_node(&mut self) -> u32 {
        let id = u32::try_from(self.node_throws.len()).expect("witness node count exceeds u32");
        self.node_throws.push(false);
        self.listeners.push(Vec::new());
        id
    }

    fn mark_node_throws(&mut self, id: u32) {
        let idx = id as usize;
        if !self.node_throws[idx] {
            self.node_throws[idx] = true;
            self.queue.push(id);
        }
    }

    fn wire_target_to_aggregate(&mut self, agg_node: u32, target: &str) -> bool {
        match witness_resolve_target(target, self.base, self.name_to_id) {
            WitnessTargetRes::CannotThrow => false,
            WitnessTargetRes::AlwaysThrows => {
                self.mark_node_throws(agg_node);
                true
            }
            WitnessTargetRes::Func(tfid) => {
                if self.node_throws[tfid as usize] {
                    self.mark_node_throws(agg_node);
                    true
                } else {
                    self.listeners[tfid as usize].push(WitnessListener::Propagate(agg_node));
                    false
                }
            }
        }
    }

    fn ensure_indirect_base_node(&mut self) -> u32 {
        if let Some(id) = self.indirect_base_node {
            return id;
        }
        let id = self.alloc_node();
        self.indirect_base_node = Some(id);
        let program = self.program;
        let Ok(indirect) = program.indirect() else {
            self.mark_node_throws(id);
            return id;
        };
        for &name in &indirect.static_fn_refs {
            if self.wire_target_to_aggregate(id, name) {
                return id;
            }
        }
        for item_id in &indirect.scan.named {
            let Some(names) = indirect.by_item.get(item_id) else {
                self.mark_node_throws(id);
                return id;
            };
            for &name in names {
                if self.wire_target_to_aggregate(id, name) {
                    return id;
                }
            }
        }
        id
    }

    fn ensure_dep_node(&mut self, dep: WitnessDep) -> u32 {
        match dep {
            WitnessDep::Func(fid) => fid,
            WitnessDep::DynamicDrop => {
                if let Some(id) = self.dyn_drop_node {
                    return id;
                }
                let id = self.alloc_node();
                self.dyn_drop_node = Some(id);
                let program = self.program;
                let Ok(vtables) = program.vtables() else {
                    self.mark_node_throws(id);
                    return id;
                };
                for &drop_name in &vtables.drops {
                    if self.wire_target_to_aggregate(id, drop_name) {
                        return id;
                    }
                }
                id
            }
            WitnessDep::Virtual(slot) => {
                if let Some(&id) = self.virtual_nodes.get(&slot) {
                    return id;
                }
                let id = self.alloc_node();
                self.virtual_nodes.insert(slot, id);
                let program = self.program;
                let Ok(vtables) = program.vtables() else {
                    self.mark_node_throws(id);
                    return id;
                };
                let Some(targets) = vtables.methods.get(&slot) else {
                    self.mark_node_throws(id);
                    return id;
                };
                for &method_name in targets {
                    if self.wire_target_to_aggregate(id, method_name) {
                        return id;
                    }
                }
                id
            }
            WitnessDep::Indirect(signature) => {
                if let Some(&id) = self.indirect_sig_nodes.get(&signature) {
                    return id;
                }
                let base_id = self.ensure_indirect_base_node();
                let id = self.alloc_node();
                self.indirect_sig_nodes.insert(signature, id);
                if self.node_throws[base_id as usize] {
                    self.mark_node_throws(id);
                    return id;
                }
                self.listeners[base_id as usize].push(WitnessListener::Propagate(id));
                let program = self.program;
                let Ok(indirect) = program.indirect() else {
                    self.mark_node_throws(id);
                    return id;
                };
                let Some(targets) = indirect.scan.fn_pointer_targets.get(&signature) else {
                    self.mark_node_throws(id);
                    return id;
                };
                for item_id in targets {
                    let Some(names) = indirect.by_item.get(item_id) else {
                        self.mark_node_throws(id);
                        return id;
                    };
                    for &name in names {
                        if self.wire_target_to_aggregate(id, name) {
                            return id;
                        }
                    }
                }
                id
            }
        }
    }

    fn activate_unwind(&mut self, fid: u32, start_block: RBlockId) {
        if self.node_throws[fid as usize] {
            return;
        }
        let mut visited = std::mem::take(&mut self.visited_by_func[fid as usize]);
        if visited.get(start_block.0 as usize).copied().unwrap_or(true) {
            self.visited_by_func[fid as usize] = visited;
            return;
        }
        let (_, func, interns) = self.ok_entries[fid as usize];
        let Some(interns) = interns else {
            self.mark_node_throws(fid);
            return;
        };
        let mut work = vec![start_block];
        while let Some(bi) = work.pop() {
            if visited.get(bi.0 as usize).copied().unwrap_or(true) {
                continue;
            }
            visited[bi.0 as usize] = true;
            let block = &func.blocks[bi];
            if matches!(block.term, RTerm::Throw(_)) {
                self.mark_node_throws(fid);
                return;
            }
            for op in &block.plain_ops {
                match witness_classify_op_dep(func, op, interns, self.base, self.name_to_id) {
                    WitnessOpOutcome::CannotThrow => {}
                    WitnessOpOutcome::AlwaysThrows => {
                        self.mark_node_throws(fid);
                        return;
                    }
                    WitnessOpOutcome::Dep(dep) => {
                        let dep_node = self.ensure_dep_node(dep);
                        if self.node_throws[dep_node as usize] {
                            self.mark_node_throws(fid);
                            return;
                        }
                        self.listeners[dep_node as usize].push(WitnessListener::Propagate(fid));
                    }
                }
            }
            match &block.term {
                RTerm::Invoke { op, normal, unwind } => {
                    work.push(normal.0);
                    match witness_classify_op_dep(func, op, interns, self.base, self.name_to_id) {
                        WitnessOpOutcome::CannotThrow => {}
                        WitnessOpOutcome::AlwaysThrows => work.push(unwind.0),
                        WitnessOpOutcome::Dep(dep) => {
                            let dep_node = self.ensure_dep_node(dep);
                            if self.node_throws[dep_node as usize] {
                                work.push(unwind.0);
                            } else {
                                self.listeners[dep_node as usize].push(WitnessListener::Unwind {
                                    fid,
                                    block: unwind.0,
                                });
                            }
                        }
                    }
                }
                other => {
                    for succ in other.successors() {
                        work.push(succ);
                    }
                }
            }
        }
        self.visited_by_func[fid as usize] = visited;
    }

    fn drain_queue(&mut self) {
        while let Some(node) = self.queue.pop() {
            let node_listeners = std::mem::take(&mut self.listeners[node as usize]);
            for listener in node_listeners {
                match listener {
                    WitnessListener::Propagate(target) => self.mark_node_throws(target),
                    WitnessListener::Unwind { fid, block } => self.activate_unwind(fid, block),
                }
            }
        }
    }
}

impl<'a> WitnessMayThrow<'a> {
    fn build(program: &InvokeCheckProgram<'a>) -> Self {
        let base = program.base();
        let mut ok_entries: Vec<(&'a JsName, &'a Func, Option<&'a Interns>)> =
            Vec::with_capacity(program.pre_funcs.len());
        let mut name_to_id: HashMap<&'a str, u32> = HashMap::with_capacity(program.pre_funcs.len());
        for (name, res) in program.pre_funcs {
            if let Ok(func) = res {
                let id = u32::try_from(ok_entries.len()).expect("function count exceeds u32");
                let interns = base
                    .table_map
                    .get(name.as_str())
                    .copied()
                    .and_then(|item| item.jir.interns());
                name_to_id.insert(name.as_str(), id);
                ok_entries.push((name, func, interns));
            }
        }
        let n = ok_entries.len();
        let init_results: Vec<WitnessInitFunc> = if n >= WITNESS_PAR_FUNC_THRESHOLD {
            crate::par::map(&ok_entries, |&(name, func, interns)| {
                witness_init_func(name, func, interns, base, &name_to_id)
            })
        } else {
            ok_entries
                .iter()
                .map(|&(name, func, interns)| {
                    witness_init_func(name, func, interns, base, &name_to_id)
                })
                .collect()
        };

        let mut solver = WitnessSolver {
            program,
            base,
            ok_entries: &ok_entries,
            name_to_id: &name_to_id,
            node_throws: vec![false; n],
            listeners: vec![Vec::new(); n],
            queue: Vec::new(),
            visited_by_func: vec![Vec::new(); n],
            dyn_drop_node: None,
            virtual_nodes: HashMap::new(),
            indirect_base_node: None,
            indirect_sig_nodes: HashMap::new(),
        };

        for (fid, init) in init_results.iter().enumerate() {
            if matches!(init, WitnessInitFunc::AlwaysThrows) {
                solver.mark_node_throws(fid as u32);
            }
        }

        for (fid, init) in init_results.into_iter().enumerate() {
            let WitnessInitFunc::Pending {
                direct_deps,
                pending_unwinds,
                visited,
            } = init
            else {
                continue;
            };
            let fid_u32 = fid as u32;
            solver.visited_by_func[fid] = visited;
            let mut already_throws = false;
            for dep in direct_deps {
                let dep_node = solver.ensure_dep_node(dep);
                if solver.node_throws[dep_node as usize] {
                    already_throws = true;
                    break;
                }
                solver.listeners[dep_node as usize].push(WitnessListener::Propagate(fid_u32));
            }
            if already_throws {
                solver.visited_by_func[fid] = Vec::new();
                solver.mark_node_throws(fid_u32);
                continue;
            }
            let mut immediate_unwinds = Vec::new();
            for (dep, block) in pending_unwinds {
                let dep_node = solver.ensure_dep_node(dep);
                if solver.node_throws[dep_node as usize] {
                    immediate_unwinds.push(block);
                } else {
                    solver.listeners[dep_node as usize].push(WitnessListener::Unwind {
                        fid: fid_u32,
                        block,
                    });
                }
            }
            for block in immediate_unwinds {
                if solver.node_throws[fid] {
                    break;
                }
                solver.activate_unwind(fid_u32, block);
            }
        }

        solver.drain_queue();
        let WitnessSolver {
            node_throws,
            dyn_drop_node,
            virtual_nodes,
            indirect_sig_nodes,
            ..
        } = solver;

        Self {
            name_to_id,
            node_throws,
            dyn_drop_node,
            virtual_nodes,
            indirect_sig_nodes,
        }
    }
}

fn verify_protected_block_cannot_throw(
    pre_func: &Func,
    block: &RBlock,
    interns: &Interns,
    program: &InvokeCheckProgram<'_>,
) -> Result<(), String> {
    for op in block.all_ops() {
        match witness_classify_op_throw(pre_func, op, interns, || {
            program.base().has_unwinding_panic
        }) {
            WitnessOpThrow::CannotThrow => {}
            WitnessOpThrow::DirectThrow(reason) => return Err(reason),
            WitnessOpThrow::DirectCallee(name) => {
                program.verify_callee_cannot_throw(name)?;
            }
            WitnessOpThrow::ForeignCallee(sym) => {
                if !program.base().table_map.contains_key(sym) {
                    return Err(format!("unresolved foreign symbol `{sym}` may throw"));
                }
                program.verify_callee_cannot_throw(sym)?;
            }
            WitnessOpThrow::DynamicDrop => {
                program.verify_dynamic_drop_cannot_throw()?;
            }
            WitnessOpThrow::VirtualCall { slot } => {
                program.verify_virtual_call_cannot_throw(slot)?;
            }
            WitnessOpThrow::IndirectCall { signature } => {
                program.verify_indirect_call_cannot_throw(signature)?;
            }
        }
    }
    Ok(())
}
