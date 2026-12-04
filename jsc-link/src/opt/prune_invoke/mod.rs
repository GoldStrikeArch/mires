//! Whole-program sound pruning of provably non-throwing `RTerm::Invoke` terminators.
//!
//! Computes a monotone fixed point over the JIR call graph tracking which functions can transitively
//! reach a catchable JavaScript/host throw: a throwing `HostOperation` (`may_throw()`), a host /
//! view-ABI / raw-JS call, an unresolved or foreign (`extern "C-unwind"`) import, an explicit
//! `RTerm::Throw`, or an indirect/vtable/drop call not proven non-throwing. An `Invoke` whose
//! protected operation cannot throw a catchable exception is lowered to `RTerm::Goto` to its normal
//! edge, and unreachable unwind/cleanup blocks are swept by `dce::run_with`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::witness::{self, InvokePruneReason, InvokePrunedSite};
use crate::analysis::refs::{self, RefScan};
use crate::item::AllocatorProvider;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, BodyKind, BodySemantic, CallSemantic, Callee, CastKind, DropGlue, HostPayload,
    ItemId, StandardOperation, UnaryOp, VtableEntry,
};
use crate::jir::types::{TypeId, TypeKind, TypeTable};

/// Statistics and witness outcomes for one [`run_checked`] pass.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PruneInvokeStats {
    pub modified: usize,
    pub witnesses_recorded: u32,
    pub witnesses_failed: u32,
}

/// Known non-host-throwing sysroot runtime helpers and abort/runtime symbols.
///
/// Any panic/abort helper here throws an `AbortError`, which every `TryCatch` handler
/// immediately rethrows (`if (__rt.is_abort($caught)) throw $caught;`) without running `Drop`s.
/// Consulted ONLY for `Callee::Runtime { sysroot: true, .. }`.
///
/// Deliberately excluded after line-by-line audit of `runtime/shim.js`:
/// - `bstr_utf8_bytes`, `bstr_str_in`: throw bare `TypeError` on non-string values.
/// - `bstr_ref`, `bstr_ref_in`: construct Proxy membranes / call `bstr_str_in` / `Reflect.*`.
/// - `bstr_sub`, `bstr_sub_from`, `bstr_sub_to`: invoke caller-supplied `fail` callback argument.
pub(crate) fn is_non_throwing_sysroot_shim_member(sym: &str) -> bool {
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

pub(crate) fn type_contains_fn_ptr(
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
            type_contains_fn_ptr(*pointee, types, seen)
        }
        TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. } => {
            type_contains_fn_ptr(*elem, types, seen)
        }
        TypeKind::Tuple(fields) => fields.iter().any(|f| type_contains_fn_ptr(*f, types, seen)),
        TypeKind::Adt { variants, .. } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| type_contains_fn_ptr(f.ty, types, seen))
        }),
        _ => false,
    }
}

/// Whether `name` is an aborting `#[panic_handler]` (`LangItem::PanicImpl`), established
/// strictly from the rustc semantic tag (`BodySemantic::PanicImpl`), never from symbol names.
///
/// The emitter wraps `PanicImpl` bodies in `try { ... } catch ($e) { throw __rt.abort_error($e); }`
/// (unless already an unconditional literal abort). Under `mires-std` with `-C panic=unwind`,
/// `#[panic_handler]` calls `__rt.js_panic_error`, which `abort_error` leaves catchable so
/// `std::panic::catch_unwind` and live `Drop` landing pads observe Rust panics. A `PanicImpl` is
/// therefore only guaranteed non-catchable when it cannot transitively reach `js_panic_error`
/// (which holds for all `#![no_std]` panic handlers and `-C panic=abort`).
/// Whether any `PanicImpl` in `table` can unwind via catchable `js_panic_error` (rather than
/// unconditionally aborting). Used to decide whether `OpKind::Assert` can trigger a catchable
/// unwind that must preserve `RTerm::Invoke` landing pads.
pub(crate) fn program_has_unwinding_panic(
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
            && panic_impl_reaches_js_panic_error(table, funcs, name.as_str())
    })
}

/// Whether any reachable function in the program directly invokes `__rt.js_panic_error`
/// (either via `mires-std`'s `#[panic_handler]` or via `std::rt::begin_panic` / `resume_unwind`).
/// When `true`, emitted Rust cleanup landing pads bracket their `Drop` paths with
/// `__rt.unwind_enter` / `__rt.unwind_exit` so `std::thread::panicking()` and double-panic
/// detection stay exact across both `catch_unwind` and uncaught JS boundary exits.
pub(crate) fn program_uses_js_panic_error(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
) -> bool {
    funcs.iter().any(|(name, res)| {
        let Ok(func) = res else {
            return false;
        };
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            return false;
        };
        func.blocks.iter().any(|block| {
            block.all_ops().any(|op| {
                let OpKind::Call { callee, .. } = &op.kind else {
                    return false;
                };
                match callee {
                    Callee::Runtime { member, .. } => {
                        interns.str(*member) == Some("js_panic_error")
                    }
                    Callee::Foreign { symbol, .. } => {
                        interns.str(*symbol) == Some("js_panic_error")
                    }
                    _ => false,
                }
            })
        })
    })
}

pub(crate) fn is_panic_impl_item(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    name: &(impl AsRef<str> + ?Sized),
) -> bool {
    let is_panic_impl = table
        .get(name.as_ref())
        .filter(|item| item.kind == ItemKind::Fn)
        .and_then(|item| item.jir.body.as_ref())
        .is_some_and(|body| body.semantic == BodySemantic::PanicImpl);
    if !is_panic_impl {
        return false;
    }
    !panic_impl_reaches_js_panic_error(table, funcs, name.as_ref())
}

fn panic_impl_reaches_js_panic_error(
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

pub(crate) fn host_payload_cannot_throw(payload: &HostPayload, interns: &Interns) -> bool {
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

/// Reason a single [`Op`] directly threatens a catchable throw without traversing a callee body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DirectThrowReason<'a> {
    HostPayload,
    CallSemantic(CallSemantic),
    UnresolvableStr { label: &'static str, id: StrId },
    IntrinsicCatchUnwind,
    ConstEvalSelectMissingArg,
    ConstEvalSelectMissingValue,
    ConstEvalSelectMissingType,
    ConstEvalSelectNotFnDef,
    ConstEvalSelectUnresolvableTarget,
    ConstEvalSelectHostMarker(&'a str),
    DirectHostMarker(&'a str),
    NonSysrootRuntime(&'a str),
    ThrowingSysrootRuntime(&'a str),
    UnwindingAssert,
}

impl fmt::Display for DirectThrowReason<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostPayload => f.write_str("host payload may throw"),
            Self::CallSemantic(semantic) => write!(f, "call semantic {semantic:?} may throw"),
            Self::UnresolvableStr { label, id } => {
                write!(f, "unresolvable {label} str#{}", id.0)
            }
            Self::IntrinsicCatchUnwind => {
                f.write_str("intrinsic `catch_unwind` calls closure uncaught")
            }
            Self::ConstEvalSelectMissingArg => f.write_str("const_eval_select missing runtime arm"),
            Self::ConstEvalSelectMissingValue => {
                f.write_str("const_eval_select runtime arm value missing")
            }
            Self::ConstEvalSelectMissingType => {
                f.write_str("const_eval_select runtime arm type missing")
            }
            Self::ConstEvalSelectNotFnDef => {
                f.write_str("const_eval_select runtime arm is not a resolved FnDef")
            }
            Self::ConstEvalSelectUnresolvableTarget => {
                f.write_str("const_eval_select target link_name unresolvable")
            }
            Self::ConstEvalSelectHostMarker(target) => {
                write!(f, "const_eval_select target `{target}` is a host marker")
            }
            Self::DirectHostMarker(s) => write!(f, "marker-named direct call `{s}` may throw"),
            Self::NonSysrootRuntime(m) => {
                write!(f, "non-sysroot Callee::Runtime `{m}` may throw")
            }
            Self::ThrowingSysrootRuntime(m) => {
                write!(f, "sysroot runtime member `{m}` may throw")
            }
            Self::UnwindingAssert => f.write_str("assert may throw catchable panic"),
        }
    }
}

/// Canonical throw classification of one [`Op`] without inspecting callee bodies.
///
/// Consumed by both [`ThrowAnalysis::op_throws`] and [`witness::check_invoke_pruning`] so the pass
/// and its independent witness share identical op, intrinsic, call, drop, and assert throw rules.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OpThrow<'a> {
    /// Operation cannot throw a catchable exception and invokes no callee.
    CannotThrow,
    /// Operation may directly throw a catchable exception.
    DirectThrow(DirectThrowReason<'a>),
    /// Operation invokes a single resolved direct/fallback/drop/`const_eval_select` callee.
    DirectCallee(&'a str),
    /// Operation invokes a `Callee::Foreign` symbol (must exist in `table` to be checked).
    ForeignCallee(&'a str),
    /// Operation performs a dynamic drop across all live vtable drop glues.
    DynamicDrop,
    /// Operation performs a virtual call through vtable `slot`.
    VirtualCall { slot: u32 },
    /// Operation performs an indirect call through a function pointer of `signature`.
    IndirectCall { signature: TypeId },
}

/// Canonical throw classification for an intrinsic (`OpKind::Intrinsic` or `Callee::Intrinsic`)
/// that has no compiled fallback body (`fallback: None`).
pub(crate) fn classify_intrinsic_without_fallback<'a>(
    func: &Func,
    name: StrId,
    args: &[ValueId],
    interns: &'a Interns,
) -> OpThrow<'a> {
    let Some(sym) = interns.str(name) else {
        return OpThrow::DirectThrow(DirectThrowReason::UnresolvableStr {
            label: "intrinsic",
            id: name,
        });
    };
    match sym {
        "catch_unwind" => OpThrow::DirectThrow(DirectThrowReason::IntrinsicCatchUnwind),
        "const_eval_select" => {
            let Some(runtime_arg) = args.get(2) else {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectMissingArg);
            };
            let Some(vdef) = func.values.get(*runtime_arg) else {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectMissingValue);
            };
            let peeled = interns.types.peeled(vdef.ty);
            let Some(desc) = interns.types.get(peeled) else {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectMissingType);
            };
            let TypeKind::FnDef {
                instance: Some(instance),
                ..
            } = &desc.kind
            else {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectNotFnDef);
            };
            let Some(target) = interns.str(instance.link_name) else {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectUnresolvableTarget);
            };
            if crate::lower::js::host::is_marker_name(target) {
                return OpThrow::DirectThrow(DirectThrowReason::ConstEvalSelectHostMarker(target));
            }
            OpThrow::DirectCallee(target)
        }
        _ => OpThrow::CannotThrow,
    }
}

/// Canonical single-op throw classifier shared by `prune_invoke` and `witness`.
pub(crate) fn classify_op_throw<'a>(
    func: &Func,
    op: &Op,
    interns: &'a Interns,
    has_unwinding_panic: impl FnOnce() -> bool,
) -> OpThrow<'a> {
    let resolve = |id: StrId, label: &'static str| match interns.str(id) {
        Some(name) => OpThrow::DirectCallee(name),
        None => OpThrow::DirectThrow(DirectThrowReason::UnresolvableStr { label, id }),
    };
    match &op.kind {
        OpKind::Host { payload, .. } => {
            if host_payload_cannot_throw(payload, interns) {
                OpThrow::CannotThrow
            } else {
                OpThrow::DirectThrow(DirectThrowReason::HostPayload)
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
        } => classify_intrinsic_without_fallback(func, *name, args, interns),
        OpKind::Drop { glue, .. } => match glue {
            DropGlue::None => OpThrow::CannotThrow,
            DropGlue::Direct { link_name, .. } => resolve(*link_name, "direct drop"),
            DropGlue::Dynamic => OpThrow::DynamicDrop,
        },
        OpKind::Call {
            callee,
            args,
            semantic,
            host,
            ..
        } => {
            if let Some(hp) = host {
                return if host_payload_cannot_throw(hp, interns) {
                    OpThrow::CannotThrow
                } else {
                    OpThrow::DirectThrow(DirectThrowReason::HostPayload)
                };
            }
            if matches!(semantic, CallSemantic::Host | CallSemantic::RawJavaScript) {
                return OpThrow::DirectThrow(DirectThrowReason::CallSemantic(*semantic));
            }
            if let CallSemantic::Standard(std_op) = semantic {
                if is_committed_fmt_kernel_call(func, op, *std_op, args) {
                    return OpThrow::CannotThrow;
                }
            }
            match callee {
                Callee::Nop => OpThrow::CannotThrow,
                Callee::Direct { link_name, .. } => {
                    let Some(s) = interns.str(*link_name) else {
                        return OpThrow::DirectThrow(DirectThrowReason::UnresolvableStr {
                            label: "direct call",
                            id: *link_name,
                        });
                    };
                    if crate::lower::js::host::is_marker_name(s) {
                        return OpThrow::DirectThrow(DirectThrowReason::DirectHostMarker(s));
                    }
                    OpThrow::DirectCallee(s)
                }
                Callee::Intrinsic {
                    fallback: Some(d), ..
                } => resolve(d.link_name, "intrinsic fallback"),
                Callee::Intrinsic {
                    name,
                    fallback: None,
                    ..
                } => classify_intrinsic_without_fallback(func, *name, args, interns),
                Callee::Runtime { member, sysroot } => {
                    if !*sysroot {
                        let m = interns.str(*member).unwrap_or("<invalid>");
                        return OpThrow::DirectThrow(DirectThrowReason::NonSysrootRuntime(m));
                    }
                    let Some(m) = interns.str(*member) else {
                        return OpThrow::DirectThrow(DirectThrowReason::UnresolvableStr {
                            label: "runtime member",
                            id: *member,
                        });
                    };
                    if is_non_throwing_sysroot_shim_member(m) {
                        OpThrow::CannotThrow
                    } else {
                        OpThrow::DirectThrow(DirectThrowReason::ThrowingSysrootRuntime(m))
                    }
                }
                Callee::Foreign { symbol, .. } => match interns.str(*symbol) {
                    Some(sym) => OpThrow::ForeignCallee(sym),
                    None => OpThrow::DirectThrow(DirectThrowReason::UnresolvableStr {
                        label: "foreign symbol",
                        id: *symbol,
                    }),
                },
                Callee::Virtual { slot, .. } => OpThrow::VirtualCall { slot: *slot },
                Callee::Indirect { signature } => OpThrow::IndirectCall {
                    signature: *signature,
                },
            }
        }
        OpKind::Assert { .. } => {
            if !has_unwinding_panic() {
                OpThrow::CannotThrow
            } else {
                OpThrow::DirectThrow(DirectThrowReason::UnwindingAssert)
            }
        }
        _ => OpThrow::CannotThrow,
    }
}

/// Returns the argument slice if `op` crosses an external/host/unknown-foreign call boundary
/// capable of injecting or escaping function pointers into indirect call targets.
pub(crate) fn op_fn_ptr_boundary_args<'a>(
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

/// Whether `op` is a committed universal `NativeString` format-kernel call (`fmt_kernel`)
/// whose emitter intercepts the call into infallible JS string concatenation / formatting
/// helpers without invoking the Rust `core::fmt` callee.
fn is_committed_fmt_kernel_call(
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

/// Whether `func` consists solely of a single no-op entry block returning `None`.
pub(crate) fn is_empty_return_func(func: &Func) -> bool {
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

/// Prunes `RTerm::Invoke` terminators whose protected operation cannot throw a catchable host
/// exception, converting them to `RTerm::Goto` and sweeping unreachable cleanup blocks with DCE.
///
/// Returns the number of functions modified.
#[cfg(test)]
pub(crate) fn run(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
) -> usize {
    run_checked(table, funcs, live, &[]).modified
}

/// Whole-program scope and monotone throw-reachability solver for `prune_invoke`.
struct ThrowAnalysis<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    extra_roots: &'a [String],
    interns_map: BTreeMap<JsName, &'a Interns>,
    ok_funcs: BTreeSet<JsName>,
    by_item: BTreeMap<ItemId, BTreeSet<JsName>>,
    scan: RefScan,
    external_fn_ptr: bool,
    has_custom_allocator: bool,
    has_opaque_fn: bool,
    vtable_methods: BTreeMap<u32, BTreeSet<JsName>>,
    vtable_drops: BTreeSet<JsName>,
    vtable_unknown: bool,
    static_refs: BTreeSet<JsName>,
    aborting_panic_impls: BTreeSet<JsName>,
    has_unwinding_panic: bool,
}

impl<'a> ThrowAnalysis<'a> {
    fn collect_program_scope(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
        live: &BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        let interns_map: BTreeMap<JsName, &'a Interns> = table
            .iter()
            .filter_map(|(name, item)| Some((name.clone(), item.jir.interns()?)))
            .collect();

        let ok_funcs: BTreeSet<JsName> = funcs
            .iter()
            .filter(|(_, res)| res.is_ok())
            .map(|(name, _)| name.clone())
            .collect();

        let mut by_item: BTreeMap<ItemId, BTreeSet<JsName>> = BTreeMap::new();
        let mut scan = RefScan::default();
        let mut external_fn_ptr = false;

        for (name, res) in funcs.iter() {
            let Ok(func) = res else { continue };
            by_item.entry(func.item).or_default().insert(name.clone());
            let interns = interns_map.get(name).copied();
            let types = interns.map(|i| &i.types);
            if let (Some(item), Some(types)) = (table.get(name), types) {
                let is_root = item.linkage.root || extra_roots.iter().any(|r| r == name.as_str());
                if is_root
                    && func
                        .sig
                        .arguments
                        .iter()
                        .any(|&arg_ty| type_contains_fn_ptr(arg_ty, types, &mut BTreeSet::new()))
                {
                    external_fn_ptr = true;
                }
            }
            for block in &func.blocks {
                for op in block.all_ops() {
                    refs::scan_op(func, op, types, &mut scan);
                    if let Some(args) =
                        op_fn_ptr_boundary_args(op, interns, |s| ok_funcs.contains(s))
                    {
                        let Some(types) = types else {
                            external_fn_ptr = true;
                            continue;
                        };
                        if let Some(res_val) = op.result {
                            if let Some(vdef) = func.values.get(res_val) {
                                if type_contains_fn_ptr(vdef.ty, types, &mut BTreeSet::new()) {
                                    external_fn_ptr = true;
                                }
                            }
                        }
                        if args.iter().any(|arg| {
                            func.values.get(*arg).is_some_and(|vdef| {
                                type_contains_fn_ptr(vdef.ty, types, &mut BTreeSet::new())
                            })
                        }) {
                            external_fn_ptr = true;
                        }
                    }
                }
            }
        }

        let has_custom_allocator = table.values().any(|item| {
            matches!(
                item.allocator_provider,
                AllocatorProvider::Custom | AllocatorProvider::Conflict
            )
        });

        let mut has_opaque_fn = false;
        let mut vtable_methods: BTreeMap<u32, BTreeSet<JsName>> = BTreeMap::new();
        let mut vtable_drops: BTreeSet<JsName> = BTreeSet::new();
        let mut vtable_unknown = false;
        let mut static_refs: BTreeSet<JsName> = BTreeSet::new();

        for name in live {
            let Some(item) = table.get(name) else {
                continue;
            };
            match item.kind {
                ItemKind::Fn => {
                    if !funcs.get(name).is_some_and(Result::is_ok) {
                        has_opaque_fn = true;
                    }
                }
                ItemKind::Vtable => {
                    let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns())
                    else {
                        vtable_unknown = true;
                        continue;
                    };
                    let BodyKind::Vtable { entries, .. } = &body.kind else {
                        vtable_unknown = true;
                        continue;
                    };
                    for (slot, entry) in entries.iter().enumerate() {
                        match entry {
                            VtableEntry::Drop(Some(d)) => {
                                if let Some(s) = interns.str(d.link_name) {
                                    vtable_drops.insert(JsName::new(s.to_owned()));
                                } else {
                                    vtable_unknown = true;
                                }
                            }
                            VtableEntry::Method(m) => {
                                if let Some(s) = interns.str(m.link_name) {
                                    vtable_methods
                                        .entry(slot as u32)
                                        .or_default()
                                        .insert(JsName::new(s.to_owned()));
                                } else {
                                    vtable_unknown = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                ItemKind::Alloc | ItemKind::Import => {}
                _ => {
                    static_refs.extend(item.refs.iter().cloned());
                }
            }
        }

        let aborting_panic_impls: BTreeSet<JsName> = table
            .keys()
            .filter(|name| is_panic_impl_item(table, funcs, name))
            .cloned()
            .collect();
        let has_unwinding_panic = program_has_unwinding_panic(table, funcs);

        Self {
            table,
            extra_roots,
            interns_map,
            ok_funcs,
            by_item,
            scan,
            external_fn_ptr,
            has_custom_allocator,
            has_opaque_fn,
            vtable_methods,
            vtable_drops,
            vtable_unknown,
            static_refs,
            aborting_panic_impls,
            has_unwinding_panic,
        }
    }

    fn target_name_throws(&self, target: &str, may_throw: &BTreeSet<JsName>) -> bool {
        if self.aborting_panic_impls.contains(target) {
            return false;
        }
        if self.ok_funcs.contains(target) {
            return may_throw.contains(target);
        }
        if let Some(item) = self.table.get(target) {
            return match item.kind {
                ItemKind::Alloc => self.has_custom_allocator,
                _ => true,
            };
        }
        true
    }

    fn op_throws(
        &self,
        func: &Func,
        op: &Op,
        interns: &Interns,
        may_throw: &BTreeSet<JsName>,
    ) -> bool {
        match classify_op_throw(func, op, interns, || self.has_unwinding_panic) {
            OpThrow::CannotThrow => false,
            OpThrow::DirectThrow(_) => true,
            OpThrow::DirectCallee(name) => self.target_name_throws(name, may_throw),
            OpThrow::ForeignCallee(sym) => {
                !self.table.contains_key(sym) || self.target_name_throws(sym, may_throw)
            }
            OpThrow::DynamicDrop => {
                self.vtable_unknown
                    || self
                        .vtable_drops
                        .iter()
                        .any(|n| self.target_name_throws(n.as_str(), may_throw))
            }
            OpThrow::VirtualCall { slot } => {
                self.vtable_unknown
                    || self.vtable_methods.get(&slot).is_none_or(|ms| {
                        ms.iter()
                            .any(|m| self.target_name_throws(m.as_str(), may_throw))
                    })
            }
            OpThrow::IndirectCall { signature } => {
                self.external_fn_ptr
                    || self.has_opaque_fn
                    || self.static_refs.iter().any(|n| {
                        (self.ok_funcs.contains(n)
                            || self.table.get(n).is_some_and(|it| {
                                matches!(it.kind, ItemKind::Fn | ItemKind::Import)
                            }))
                            && self.target_name_throws(n.as_str(), may_throw)
                    })
                    || self.scan.named.iter().any(|it| {
                        self.by_item.get(it).is_none_or(|names| {
                            names
                                .iter()
                                .any(|n| self.target_name_throws(n.as_str(), may_throw))
                        })
                    })
                    || self
                        .scan
                        .fn_pointer_targets
                        .get(&signature)
                        .is_none_or(|items| {
                            items.iter().any(|it| {
                                self.by_item.get(it).is_none_or(|names| {
                                    names
                                        .iter()
                                        .any(|n| self.target_name_throws(n.as_str(), may_throw))
                                })
                            })
                        })
            }
        }
    }

    fn solve_may_throw(&self, funcs: &BTreeMap<JsName, Result<Func, Decline>>) -> BTreeSet<JsName> {
        let mut may_throw_host: BTreeSet<JsName> = BTreeSet::new();
        loop {
            let mut changed = false;
            for (name, res) in funcs.iter() {
                if may_throw_host.contains(name) || self.aborting_panic_impls.contains(name) {
                    continue;
                }
                let Ok(func) = res else { continue };
                let Some(interns) = self.interns_map.get(name).copied() else {
                    may_throw_host.insert(name.clone());
                    changed = true;
                    continue;
                };
                // Traverse only reachable blocks from entry, following an `Invoke` unwind edge only
                // when the protected op can actually throw; otherwise dead `RTerm::Throw(None)`
                // cleanup pads would falsely taint non-throwing callers and block transitive pruning.
                let mut throws = false;
                if !func.blocks.is_empty() {
                    let mut visited = vec![false; func.blocks.len()];
                    let mut work = vec![RBlockId(0)];
                    while let Some(bi) = work.pop() {
                        if visited.get(bi.0 as usize).copied().unwrap_or(true) {
                            continue;
                        }
                        visited[bi.0 as usize] = true;
                        let block = &func.blocks[bi];
                        if matches!(block.term, RTerm::Throw(_)) {
                            throws = true;
                            break;
                        }
                        match &block.term {
                            RTerm::Invoke { op, normal, unwind } => {
                                if block
                                    .plain_ops
                                    .iter()
                                    .any(|op| self.op_throws(func, op, interns, &may_throw_host))
                                {
                                    throws = true;
                                    break;
                                }
                                work.push(normal.0);
                                if self.op_throws(func, op, interns, &may_throw_host) {
                                    work.push(unwind.0);
                                }
                            }
                            _ => {
                                if block
                                    .plain_ops
                                    .iter()
                                    .any(|op| self.op_throws(func, op, interns, &may_throw_host))
                                {
                                    throws = true;
                                    break;
                                }
                                for succ in block.term.successors() {
                                    work.push(succ);
                                }
                            }
                        }
                    }
                }
                if throws {
                    may_throw_host.insert(name.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        may_throw_host
    }

    fn rewrite_prunable_invokes(
        &self,
        pre_func: &Func,
        rewritten: &mut Func,
        interns: &Interns,
        may_throw_host: &BTreeSet<JsName>,
        noop_funcs: &BTreeSet<JsName>,
    ) -> Option<(Vec<InvokePrunedSite>, Vec<witness::Witness>)> {
        let mut pruned_sites = Vec::new();
        let block_count = rewritten.blocks.len();
        for bi in 0..block_count {
            let block_id = RBlockId(bi as u32);
            let unwind_target = match &rewritten.blocks[block_id].term {
                RTerm::Invoke { unwind, .. } => unwind.0,
                _ => continue,
            };
            let block = &rewritten.blocks[block_id];
            let block_throws = block
                .all_ops()
                .any(|op| self.op_throws(rewritten, op, interns, may_throw_host));
            let reason = if !block_throws {
                Some(InvokePruneReason::ProtectedOpCannotThrow)
            } else if is_noop_unwind_chain(pre_func, interns, unwind_target, noop_funcs) {
                Some(InvokePruneReason::NoopUnwindChain)
            } else {
                None
            };
            if let Some(reason) = reason {
                let block = &mut rewritten.blocks[block_id];
                let RTerm::Invoke { op, normal, .. } =
                    std::mem::replace(&mut block.term, RTerm::Unreachable)
                else {
                    unreachable!("checked Invoke above");
                };
                block.plain_ops.push(*op);
                block.term = RTerm::Goto(normal.0, normal.1);
                pruned_sites.push(InvokePrunedSite {
                    block: block_id,
                    reason,
                });
            }
        }
        if pruned_sites.is_empty() {
            return None;
        }
        let dce_opts = crate::opt::dce::Options {
            no_constant_params: false,
            no_deletions: false,
            pure_call: None,
        };
        let mut dce_witnesses = Vec::new();
        let _ = crate::opt::dce::run_with(rewritten, &interns.types, &dce_opts, &mut dce_witnesses);
        Some((pruned_sites, dce_witnesses))
    }

    fn commit_verified_prunes(
        &self,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        live: &BTreeSet<JsName>,
        may_throw_host: &BTreeSet<JsName>,
    ) -> PruneInvokeStats {
        let noop_funcs: BTreeSet<JsName> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let f = res.as_ref().ok()?;
                is_empty_return_func(f).then(|| name.clone())
            })
            .collect();

        let func_names: Vec<JsName> = funcs.keys().cloned().collect();
        let mut stats = PruneInvokeStats::default();
        let mut approved = Vec::new();
        for name in func_names {
            let Some(interns) = self.interns_map.get(&name).copied() else {
                continue;
            };
            let Some(Ok(pre_func)) = funcs.get(&name) else {
                continue;
            };
            if !pre_func.has_invoke() {
                continue;
            }
            match super::tx::try_rewrite_func(
                pre_func,
                &interns.types,
                |rewritten| {
                    self.rewrite_prunable_invokes(
                        pre_func,
                        rewritten,
                        interns,
                        may_throw_host,
                        &noop_funcs,
                    )
                },
                |rewritten, (pruned_sites, dce_witnesses)| {
                    witness::check_all(dce_witnesses, rewritten, &interns.types).is_ok()
                        && witness::check_invoke_pruning(
                            pre_func,
                            interns,
                            pruned_sites,
                            self.table,
                            funcs,
                            live,
                            self.extra_roots,
                        )
                        .is_ok()
                },
            ) {
                super::tx::TxOutcome::Unchanged => {}
                super::tx::TxOutcome::RolledBack => {
                    stats.witnesses_failed += 1;
                }
                super::tx::TxOutcome::Committed {
                    func: rewritten, ..
                } => {
                    stats.witnesses_recorded += 1;
                    approved.push((name, rewritten));
                }
            }
        }

        for (name, rewritten) in approved {
            funcs.insert(name, Ok(rewritten));
            stats.modified += 1;
        }
        stats
    }
}

/// Prunes `RTerm::Invoke` terminators with independent witness checking and per-function rollback.
pub(crate) fn run_checked(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> PruneInvokeStats {
    let analysis = ThrowAnalysis::collect_program_scope(table, funcs, live, extra_roots);
    let may_throw = analysis.solve_may_throw(funcs);
    analysis.commit_verified_prunes(funcs, live, &may_throw)
}

const MAX_NOOP_UNWIND_BLOCKS: usize = 64;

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
                    glue: DropGlue::Direct { .. } | DropGlue::Dynamic,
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

fn is_bool_or_int(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Integer { .. })
    )
}

fn is_noop_unwind_chain(
    func: &Func,
    interns: &Interns,
    start: RBlockId,
    noop_funcs: &BTreeSet<JsName>,
) -> bool {
    check_noop_unwind_chain(func, interns, start, |link_name| {
        let name = interns
            .str(link_name)
            .ok_or_else(|| format!("unresolvable str#{}", link_name.0))?;
        if noop_funcs.contains(name) {
            Ok(())
        } else {
            Err(format!("unwind callee `{name}` is not an empty return"))
        }
    })
    .is_ok()
}

pub(crate) fn check_noop_unwind_chain<F>(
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

    // 3-color iterative DFS over the cleanup subgraph starting at `start`:
    // absent = unvisited, 1 = visiting (on active path), 2 = finished (acyclic, all live paths
    // terminate in `RTerm::Throw(None)`). Any back-edge (color == 1) rejects cycles.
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
        if color.len() >= MAX_NOOP_UNWIND_BLOCKS {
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
                    let escaped = escaped_cells.get_or_insert_with(|| collect_escaped_cells(func));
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
                    if !is_bool_or_int(*ty, &interns.types) {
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
                    if !is_bool_or_int(*ty, &interns.types) {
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
            RTerm::Goto(next, _)
            | RTerm::Invoke {
                normal: (next, _), ..
            } => {
                // For `RTerm::Invoke`, `block.all_ops()` above already proved the embedded op
                // is a pure non-throwing no-op (e.g. `DropGlue::None` or an empty callee), so
                // its unwind edge is unreachable and control always continues to `normal.0`.
                if color.get(next).copied() == Some(1) {
                    return Err(format!("noop unwind DAG cycles at bb{}", next.0));
                }
                if !color.contains_key(next) {
                    stack.push((*next, false));
                }
            }
            RTerm::Switch { cases, default, .. } => {
                if color.get(&default.0).copied() == Some(1) {
                    return Err(format!("noop unwind DAG cycles at bb{}", default.0 .0));
                }
                if !color.contains_key(&default.0) {
                    stack.push((default.0, false));
                }
                for &(_, target, _) in cases {
                    if color.get(&target).copied() == Some(1) {
                        return Err(format!("noop unwind DAG cycles at bb{}", target.0));
                    }
                    if !color.contains_key(&target) {
                        stack.push((target, false));
                    }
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

#[cfg(test)]
mod tests;
