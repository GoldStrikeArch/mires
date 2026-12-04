//! Independent conservative verifier for whole-program `prune_invoke` rewrites.
//!
//! Deliberately imports NOTHING from `super::super::prune_invoke`: maintains its own exhaustive
//! op-throw classifier, audited sysroot runtime allowlist, unwind-chain validator, and panic-mode
//! detector so a bug in `prune_invoke` cannot validate itself.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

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

/// Independent validator for `prune_invoke`: re-derives every pruned `Invoke` claim against
/// pre-prune `pre_funcs`, `table`, and `live` without calling any `prune_invoke` helper.
pub(crate) fn check_invoke_pruning(
    pre_func: &Func,
    interns: &Interns,
    sites: &[InvokePrunedSite],
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<(), WitnessError> {
    if let Some(fault) = current_witness_fault() {
        if fault
            .split(|c: char| c == ',' || c.is_whitespace())
            .any(|tok| matches!(tok, "prune-invoke" | "all" | "1"))
        {
            return Err(WitnessError::InvokePruneFaultInjected);
        }
    }
    if sites.is_empty() {
        return Err(WitnessError::InvokePruneNoSites);
    }

    let mut cx = InvokeCheckCx::new(table, pre_funcs, live, extra_roots);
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
                    verify_empty_return_callee(interns, link_name, pre_funcs)
                })
                .map_err(WitnessError::InvokePruneNoopChain)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                verify_protected_block_cannot_throw(pre_func, block, interns, &mut cx)
                    .map_err(WitnessError::InvokePruneMayThrow)?;
            }
        }
    }
    Ok(())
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
                    matches!(marker, "arrlit" | "rawpack")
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

fn witness_program_has_unwinding_panic(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
) -> bool {
    table.iter().any(|(name, item)| {
        item.kind == ItemKind::Fn
            && item
                .jir
                .body
                .as_ref()
                .is_some_and(|body| body.semantic == BodySemantic::PanicImpl)
            && witness_panic_impl_reaches_js_panic_error(table, funcs, name.as_str())
    })
}

fn witness_is_aborting_panic_impl(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    name: &str,
) -> bool {
    let is_panic_impl = table
        .get(name)
        .filter(|item| item.kind == ItemKind::Fn)
        .and_then(|item| item.jir.body.as_ref())
        .is_some_and(|body| body.semantic == BodySemantic::PanicImpl);
    is_panic_impl && !witness_panic_impl_reaches_js_panic_error(table, funcs, name)
}

struct InvokeCheckCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    has_custom_allocator: bool,
    has_unwinding_panic: Option<bool>,
    vtable_scope: Option<Result<WitnessVtableScope, String>>,
    indirect_scope: Option<Result<WitnessIndirectScope, String>>,
    proven_no_throw: BTreeSet<JsName>,
}

struct WitnessVtableScope {
    drops: Vec<JsName>,
    methods: BTreeMap<u32, Vec<JsName>>,
}

struct WitnessIndirectScope {
    scan: RefScan,
    by_item: BTreeMap<ItemId, Vec<JsName>>,
    static_fn_refs: Vec<JsName>,
}

impl<'a> InvokeCheckCx<'a> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        let has_custom_allocator = table.values().any(|item| {
            matches!(
                item.allocator_provider,
                AllocatorProvider::Custom | AllocatorProvider::Conflict
            )
        });
        Self {
            table,
            pre_funcs,
            live,
            extra_roots,
            has_custom_allocator,
            has_unwinding_panic: None,
            vtable_scope: None,
            indirect_scope: None,
            proven_no_throw: BTreeSet::new(),
        }
    }

    fn has_unwinding_panic(&mut self) -> bool {
        *self
            .has_unwinding_panic
            .get_or_insert_with(|| witness_program_has_unwinding_panic(self.table, self.pre_funcs))
    }

    fn vtables(&mut self) -> Result<&WitnessVtableScope, String> {
        if self.vtable_scope.is_none() {
            self.vtable_scope = Some(build_witness_vtable_scope(self.table, self.live));
        }
        match self.vtable_scope.as_ref().expect("initialized above") {
            Ok(scope) => Ok(scope),
            Err(err) => Err(err.clone()),
        }
    }

    fn indirect(&mut self) -> Result<&WitnessIndirectScope, String> {
        if self.indirect_scope.is_none() {
            self.indirect_scope = Some(build_witness_indirect_scope(
                self.table,
                self.pre_funcs,
                self.live,
                self.extra_roots,
            ));
        }
        match self.indirect_scope.as_ref().expect("initialized above") {
            Ok(scope) => Ok(scope),
            Err(err) => Err(err.clone()),
        }
    }
}

fn build_witness_vtable_scope(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> Result<WitnessVtableScope, String> {
    let mut drops = Vec::new();
    let mut methods: BTreeMap<u32, Vec<JsName>> = BTreeMap::new();
    for name in live {
        let Some(item) = table.get(name) else {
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
                    drops.push(JsName::new(s.to_owned()));
                }
                VtableEntry::Method(m) => {
                    let s = interns.str(m.link_name).ok_or_else(|| {
                        format!("live vtable `{name}` slot {slot} has invalid str")
                    })?;
                    methods
                        .entry(slot as u32)
                        .or_default()
                        .push(JsName::new(s.to_owned()));
                }
                _ => {}
            }
        }
    }
    Ok(WitnessVtableScope { drops, methods })
}

fn build_witness_indirect_scope(
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<WitnessIndirectScope, String> {
    let mut static_fn_refs = Vec::new();
    for name in live {
        let Some(item) = table.get(name) else {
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
                        || table
                            .get(r)
                            .is_some_and(|it| matches!(it.kind, ItemKind::Fn | ItemKind::Import))
                    {
                        static_fn_refs.push(r.clone());
                    }
                }
            }
        }
    }

    let mut scan = RefScan::default();
    let mut by_item: BTreeMap<ItemId, Vec<JsName>> = BTreeMap::new();
    for (name, res) in pre_funcs {
        let Ok(func) = res else { continue };
        by_item.entry(func.item).or_default().push(name.clone());
        let interns = table.get(name).and_then(|it| it.jir.interns());
        let types = interns.map(|i| &i.types);
        if let (Some(item), Some(types)) = (table.get(name), types) {
            let is_root = item.linkage.root || extra_roots.iter().any(|r| r == name.as_str());
            if is_root
                && func.sig.arguments.iter().any(|&arg_ty| {
                    witness_type_contains_fn_ptr(arg_ty, types, &mut BTreeSet::new())
                })
            {
                return Err(format!(
                    "unbounded indirect call: root `{name}` accepts a function pointer"
                ));
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                refs::scan_op(func, op, types, &mut scan);
                if let Some(args) = witness_op_fn_ptr_boundary_args(op, interns, |s| {
                    pre_funcs.get(s).is_some_and(Result::is_ok)
                }) {
                    let Some(types) = types else {
                        return Err(format!(
                            "unbounded indirect call: missing types for `{name}`"
                        ));
                    };
                    if let Some(res_val) = op.result {
                        if let Some(vdef) = func.values.get(res_val) {
                            if witness_type_contains_fn_ptr(vdef.ty, types, &mut BTreeSet::new()) {
                                return Err(format!(
                                    "unbounded indirect call: external/host op in `{name}` returns a fn ptr"
                                ));
                            }
                        }
                    }
                    if args.iter().any(|arg| {
                        func.values.get(*arg).is_some_and(|vdef| {
                            witness_type_contains_fn_ptr(vdef.ty, types, &mut BTreeSet::new())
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
    Ok(WitnessIndirectScope {
        scan,
        by_item,
        static_fn_refs,
    })
}

fn verify_protected_block_cannot_throw(
    pre_func: &Func,
    block: &RBlock,
    interns: &Interns,
    cx: &mut InvokeCheckCx<'_>,
) -> Result<(), String> {
    let mut queue = VecDeque::new();
    let mut visited_callees = BTreeSet::new();
    for op in block.all_ops() {
        check_op_no_throw(pre_func, op, interns, cx, &mut visited_callees, &mut queue)?;
    }
    drain_callee_queue(cx, &mut visited_callees, &mut queue)?;
    cx.proven_no_throw.extend(visited_callees);
    Ok(())
}

fn drain_callee_queue(
    cx: &mut InvokeCheckCx<'_>,
    visited_callees: &mut BTreeSet<JsName>,
    queue: &mut VecDeque<JsName>,
) -> Result<(), String> {
    while let Some(callee_name) = queue.pop_front() {
        if cx.proven_no_throw.contains(&callee_name)
            || witness_is_aborting_panic_impl(cx.table, cx.pre_funcs, callee_name.as_str())
        {
            continue;
        }
        if let Some(Ok(callee_func)) = cx.pre_funcs.get(&callee_name) {
            let callee_interns = cx
                .table
                .get(&callee_name)
                .and_then(|item| item.jir.interns())
                .ok_or_else(|| format!("callee `{callee_name}` missing JIR interns"))?;
            if callee_func.blocks.is_empty() {
                continue;
            }
            let mut visited_blocks = vec![false; callee_func.blocks.len()];
            let mut work = vec![RBlockId(0)];
            while let Some(bi) = work.pop() {
                if visited_blocks.get(bi.0 as usize).copied().unwrap_or(true) {
                    continue;
                }
                visited_blocks[bi.0 as usize] = true;
                let cb = &callee_func.blocks[bi];
                if matches!(cb.term, RTerm::Throw(_)) {
                    return Err(format!(
                        "callee `{callee_name}` reaches RTerm::Throw at bb{}",
                        bi.0
                    ));
                }
                match &cb.term {
                    RTerm::Invoke { op, normal, unwind } => {
                        work.push(normal.0);
                        for plain_op in &cb.plain_ops {
                            check_op_no_throw(
                                callee_func,
                                plain_op,
                                callee_interns,
                                cx,
                                visited_callees,
                                queue,
                            )?;
                        }
                        match op_no_throw_isolated(
                            callee_func,
                            op,
                            callee_interns,
                            cx,
                            visited_callees,
                        ) {
                            Ok(sub_visited) => *visited_callees = sub_visited,
                            Err(_) => work.push(unwind.0),
                        }
                    }
                    other => {
                        for op in &cb.plain_ops {
                            check_op_no_throw(
                                callee_func,
                                op,
                                callee_interns,
                                cx,
                                visited_callees,
                                queue,
                            )?;
                        }
                        for succ in other.successors() {
                            work.push(succ);
                        }
                    }
                }
            }
        } else {
            let item = cx
                .table
                .get(&callee_name)
                .ok_or_else(|| format!("unresolved callee `{callee_name}` may throw"))?;
            match item.kind {
                ItemKind::Alloc => {
                    if cx.has_custom_allocator {
                        return Err(format!(
                            "allocator shim `{callee_name}` with custom allocator may throw"
                        ));
                    }
                }
                ItemKind::Import => {
                    return Err(format!("foreign import `{callee_name}` may throw"));
                }
                ItemKind::Fn => {
                    return Err(format!(
                        "JIR-declined or opaque function `{callee_name}` may throw"
                    ));
                }
                other => {
                    return Err(format!(
                        "callee `{callee_name}` of kind {other:?} may throw"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn op_no_throw_isolated(
    func: &Func,
    op: &Op,
    interns: &Interns,
    cx: &mut InvokeCheckCx<'_>,
    outer_visited: &BTreeSet<JsName>,
) -> Result<BTreeSet<JsName>, String> {
    let mut sub_visited = outer_visited.clone();
    let mut sub_queue = VecDeque::new();
    check_op_no_throw(func, op, interns, cx, &mut sub_visited, &mut sub_queue)?;
    drain_callee_queue(cx, &mut sub_visited, &mut sub_queue)?;
    Ok(sub_visited)
}

fn enqueue_callee(name: JsName, visited: &mut BTreeSet<JsName>, queue: &mut VecDeque<JsName>) {
    if visited.insert(name.clone()) {
        queue.push_back(name);
    }
}

fn enqueue_callee_str(name: &str, visited: &mut BTreeSet<JsName>, queue: &mut VecDeque<JsName>) {
    if !visited.contains(name) {
        let owned = JsName::new(name.to_owned());
        visited.insert(owned.clone());
        queue.push_back(owned);
    }
}

fn check_op_no_throw(
    func: &Func,
    op: &Op,
    interns: &Interns,
    cx: &mut InvokeCheckCx<'_>,
    visited: &mut BTreeSet<JsName>,
    queue: &mut VecDeque<JsName>,
) -> Result<(), String> {
    match witness_classify_op_throw(func, op, interns, || cx.has_unwinding_panic()) {
        WitnessOpThrow::CannotThrow => Ok(()),
        WitnessOpThrow::DirectThrow(reason) => Err(reason),
        WitnessOpThrow::DirectCallee(name) => {
            enqueue_callee_str(name, visited, queue);
            Ok(())
        }
        WitnessOpThrow::ForeignCallee(sym) => {
            if !cx.table.contains_key(sym) {
                return Err(format!("unresolved foreign symbol `{sym}` may throw"));
            }
            enqueue_callee_str(sym, visited, queue);
            Ok(())
        }
        WitnessOpThrow::DynamicDrop => {
            for name in cx.vtables()?.drops.clone() {
                enqueue_callee(name, visited, queue);
            }
            Ok(())
        }
        WitnessOpThrow::VirtualCall { slot } => {
            let targets = cx
                .vtables()?
                .methods
                .get(&slot)
                .ok_or_else(|| format!("unbounded virtual call at slot {slot}"))?
                .clone();
            for name in targets {
                enqueue_callee(name, visited, queue);
            }
            Ok(())
        }
        WitnessOpThrow::IndirectCall { signature } => {
            let indirect = cx.indirect()?;
            let targets = indirect
                .scan
                .fn_pointer_targets
                .get(&signature)
                .ok_or_else(|| {
                    format!("unbounded indirect call for signature ty#{}", signature.0)
                })?;
            let mut names = indirect.static_fn_refs.clone();
            for item_id in indirect.scan.named.iter().chain(targets.iter()) {
                let item_names = indirect
                    .by_item
                    .get(item_id)
                    .ok_or_else(|| format!("indirect target {item_id:?} has no JIR item"))?;
                names.extend(item_names.iter().cloned());
            }
            for name in names {
                enqueue_callee(name, visited, queue);
            }
            Ok(())
        }
    }
}
