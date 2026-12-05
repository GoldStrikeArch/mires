//! Whole-program sound pruning of provably non-throwing `RTerm::Invoke` terminators.
//!
//! Computes a monotone fixed point over the JIR call graph tracking which functions can transitively
//! reach a catchable JavaScript/host throw: a throwing `HostOperation` (`may_throw()`), a host /
//! view-ABI / raw-JS call, an unresolved or foreign (`extern "C-unwind"`) import, an explicit
//! `RTerm::Throw`, or an indirect/vtable/drop call not proven non-throwing. An `Invoke` whose
//! protected operation cannot throw a catchable exception is lowered to `RTerm::Goto` to its normal
//! edge, and unreachable unwind/cleanup blocks are swept by `dce::run_with`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::OnceLock;

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};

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
use crate::rt_helper::RtHelper;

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
/// Delegates to [`crate::rt_helper::is_non_throwing_sysroot_member`], the single canonical
/// source of truth for `__rt.*` purity and throw metadata.
pub(crate) fn is_non_throwing_sysroot_shim_member(sym: &str) -> bool {
    crate::rt_helper::is_non_throwing_sysroot_member(sym)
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
                        interns.str(*member) == Some(RtHelper::JsPanicError.js_name())
                    }
                    Callee::Foreign { symbol, .. } => {
                        interns.str(*symbol) == Some(RtHelper::JsPanicError.js_name())
                    }
                    _ => false,
                }
            })
        })
    })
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
        if cur == RtHelper::JsPanicError.js_name() {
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
                            if interns.str(*member) == Some(RtHelper::JsPanicError.js_name()) {
                                return true;
                            }
                        }
                        Callee::Foreign { symbol, .. } => {
                            if let Some(sym) = interns.str(*symbol) {
                                if sym == RtHelper::JsPanicError.js_name() {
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
                | MapIntrinsic::Get
                | MapIntrinsic::GetMut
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
            interns
                .str(*section)
                .and_then(HostIntrinsic::from_section)
                .is_some_and(|intrinsic| match intrinsic {
                    HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::IsUndefined
                    | HostIntrinsic::IsNull
                    | HostIntrinsic::Truthy
                    | HostIntrinsic::StrictEq
                    | HostIntrinsic::IsBoolean
                    | HostIntrinsic::IsNumber
                    | HostIntrinsic::IsBigInt
                    | HostIntrinsic::IsString
                    | HostIntrinsic::IsFunction
                    | HostIntrinsic::IsObject
                    | HostIntrinsic::IsInteger
                    | HostIntrinsic::Erase
                    | HostIntrinsic::Uint8ArrayFromBytes
                    | HostIntrinsic::Abort
                    | HostIntrinsic::ArrLit
                    | HostIntrinsic::RawToJs
                    | HostIntrinsic::RawFromJs => true,
                    HostIntrinsic::Add
                    | HostIntrinsic::IsError
                    | HostIntrinsic::BigIntRange
                    | HostIntrinsic::Read
                    | HostIntrinsic::BadRead
                    | HostIntrinsic::Invoke
                    | HostIntrinsic::Construct
                    | HostIntrinsic::Try
                    | HostIntrinsic::Throw
                    | HostIntrinsic::Uint8ArrayLength
                    | HostIntrinsic::Uint8ArrayIntoBytes
                    | HostIntrinsic::Base64Url
                    | HostIntrinsic::Base64UrlNative
                    | HostIntrinsic::Base64UrlSupported
                    | HostIntrinsic::ObjLit
                    | HostIntrinsic::SlotGet
                    | HostIntrinsic::SlotSet
                    | HostIntrinsic::PropGet
                    | HostIntrinsic::PropSet
                    | HostIntrinsic::VecArr
                    | HostIntrinsic::Callback0
                    | HostIntrinsic::Callback1
                    | HostIntrinsic::Callback2
                    | HostIntrinsic::Callback3
                    | HostIntrinsic::Callback4
                    | HostIntrinsic::CallbackMut
                    | HostIntrinsic::CallbackOnce
                    | HostIntrinsic::CallbackDisposable
                    | HostIntrinsic::CallbackScoped
                    | HostIntrinsic::CallbackScopedMut
                    | HostIntrinsic::CallbackScopedOnce
                    | HostIntrinsic::LocalWaker
                    | HostIntrinsic::Microtask
                    | HostIntrinsic::Settled
                    | HostIntrinsic::Promise
                    | HostIntrinsic::Task
                    | HostIntrinsic::Spawn
                    | HostIntrinsic::SpawnScoped
                    | HostIntrinsic::FuturePromise
                    | HostIntrinsic::FutureNativePromise
                    | HostIntrinsic::BoxNew
                    | HostIntrinsic::BoxRef
                    | HostIntrinsic::BoxMut
                    | HostIntrinsic::BoxVal
                    | HostIntrinsic::BoxTake
                    | HostIntrinsic::BoxDrop
                    | HostIntrinsic::BoxAlive
                    | HostIntrinsic::Init
                    | HostIntrinsic::Once
                    | HostIntrinsic::ImportChunk
                    | HostIntrinsic::Map(_) => false,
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
/// Consumed by [`ThrowAnalysis::op_throws_solved`] for single-op throw classification.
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

const PRUNE_PAR_FUNC_THRESHOLD: usize = 32;
const PRUNE_VERIFY_PAR_THRESHOLD: usize = 4;
const PRUNE_SCAN_CHUNK_SIZE: usize = 128;

struct VtableScope<'a> {
    drops: Vec<&'a str>,
    methods: HashMap<u32, Vec<&'a str>>,
    unknown: bool,
}

struct IndirectScope<'a> {
    unbounded: bool,
    scan: RefScan,
    by_item: HashMap<ItemId, Vec<&'a str>>,
    static_fn_refs: Vec<&'a str>,
}

impl IndirectScope<'_> {
    fn unbounded() -> Self {
        Self {
            unbounded: true,
            scan: RefScan::default(),
            by_item: HashMap::new(),
            static_fn_refs: Vec::new(),
        }
    }
}

pub(crate) struct SolvedMayThrow {
    node_throws: Vec<bool>,
    dyn_drop_node: Option<u32>,
    virtual_nodes: HashMap<u32, u32>,
    indirect_sig_nodes: HashMap<TypeId, u32>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ThrowDep {
    Func(u32),
    DynamicDrop,
    Virtual(u32),
    Indirect(TypeId),
}

enum TargetRes {
    CannotThrow,
    AlwaysThrows,
    Func(u32),
}

enum OpOutcome {
    CannotThrow,
    AlwaysThrows,
    Dep(ThrowDep),
}

enum InitFunc {
    NeverThrows,
    AlwaysThrows,
    Pending {
        direct_deps: Vec<ThrowDep>,
        pending_unwinds: Vec<(ThrowDep, RBlockId)>,
        visited: Vec<bool>,
    },
}

#[derive(Clone, Copy)]
enum ThrowListener {
    Propagate(u32),
    Unwind { fid: u32, block: RBlockId },
}

fn merge_ref_scan(dst: &mut RefScan, src: RefScan) {
    dst.named.extend(src.named);
    dst.dropped.extend(src.dropped);
    for (ty, items) in src.fn_pointer_targets {
        dst.fn_pointer_targets.entry(ty).or_default().extend(items);
    }
}

/// Whole-program scope and monotone throw-reachability solver for `prune_invoke`.
pub(crate) struct ThrowAnalysis<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    table_map: HashMap<&'a str, &'a LinkItem>,
    ok_entries: Vec<(&'a JsName, &'a Func, Option<&'a Interns>)>,
    name_to_id: HashMap<&'a str, u32>,
    invoke_candidates: Vec<u32>,
    noop_funcs: HashSet<&'a str>,
    has_custom_allocator: bool,
    aborting_panic_impls: HashSet<&'a str>,
    has_unwinding_panic: bool,
    vtable_scope: OnceLock<VtableScope<'a>>,
    indirect_scope: OnceLock<IndirectScope<'a>>,
}

impl<'a> ThrowAnalysis<'a> {
    pub(crate) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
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
            if panic_impl_reaches_js_panic_error(table, funcs, name) {
                has_unwinding_panic = true;
            } else {
                aborting_panic_impls.insert(name);
            }
        }

        let mut ok_entries: Vec<(&'a JsName, &'a Func, Option<&'a Interns>)> =
            Vec::with_capacity(funcs.len());
        let mut name_to_id: HashMap<&'a str, u32> = HashMap::with_capacity(funcs.len());
        let mut invoke_candidates = Vec::new();
        let mut noop_funcs: HashSet<&'a str> = HashSet::new();
        for (name, res) in funcs {
            let Ok(func) = res else { continue };
            let id = u32::try_from(ok_entries.len()).expect("function count exceeds u32");
            let interns = table_map
                .get(name.as_str())
                .copied()
                .and_then(|item| item.jir.interns());
            name_to_id.insert(name.as_str(), id);
            if interns.is_some() && func.has_invoke() {
                invoke_candidates.push(id);
            }
            if is_empty_return_func(func) {
                noop_funcs.insert(name.as_str());
            }
            ok_entries.push((name, func, interns));
        }

        Self {
            table,
            funcs,
            live,
            extra_roots,
            table_map,
            ok_entries,
            name_to_id,
            invoke_candidates,
            noop_funcs,
            has_custom_allocator,
            aborting_panic_impls,
            has_unwinding_panic,
            vtable_scope: OnceLock::new(),
            indirect_scope: OnceLock::new(),
        }
    }

    fn vtables(&self) -> &VtableScope<'a> {
        self.vtable_scope.get_or_init(|| {
            let mut drops: Vec<&'a str> = Vec::new();
            let mut methods: HashMap<u32, Vec<&'a str>> = HashMap::new();
            let mut unknown = false;
            for name in self.live {
                let Some(&item) = self.table_map.get(name.as_str()) else {
                    continue;
                };
                if item.kind != ItemKind::Vtable {
                    continue;
                }
                let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns())
                else {
                    unknown = true;
                    continue;
                };
                let BodyKind::Vtable { entries, .. } = &body.kind else {
                    unknown = true;
                    continue;
                };
                for (slot, entry) in entries.iter().enumerate() {
                    match entry {
                        VtableEntry::Drop(Some(d)) => {
                            if let Some(s) = interns.str(d.link_name) {
                                drops.push(s);
                            } else {
                                unknown = true;
                            }
                        }
                        VtableEntry::Method(m) => {
                            if let Some(s) = interns.str(m.link_name) {
                                methods.entry(slot as u32).or_default().push(s);
                            } else {
                                unknown = true;
                            }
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
            VtableScope {
                drops,
                methods,
                unknown,
            }
        })
    }

    fn indirect(&self) -> &IndirectScope<'a> {
        self.indirect_scope
            .get_or_init(|| self.build_indirect_scope())
    }

    fn build_indirect_scope(&self) -> IndirectScope<'a> {
        let mut static_fn_refs: Vec<&'a str> = Vec::new();
        for name in self.live {
            let Some(&item) = self.table_map.get(name.as_str()) else {
                continue;
            };
            match item.kind {
                ItemKind::Fn => {
                    if !self.name_to_id.contains_key(name.as_str()) {
                        return IndirectScope::unbounded();
                    }
                }
                ItemKind::Vtable | ItemKind::Alloc | ItemKind::Import => {}
                _ => {
                    for r in &item.refs {
                        if self.name_to_id.contains_key(r.as_str())
                            || self.table_map.get(r.as_str()).is_some_and(|it| {
                                matches!(it.kind, ItemKind::Fn | ItemKind::Import)
                            })
                        {
                            static_fn_refs.push(r.as_str());
                        }
                    }
                }
            }
        }
        static_fn_refs.sort_unstable();
        static_fn_refs.dedup();

        let extra_roots_set: HashSet<&str> = self.extra_roots.iter().map(String::as_str).collect();
        let mut seen = BTreeSet::new();
        for &(name, func, interns) in &self.ok_entries {
            let (Some(&item), Some(interns)) = (self.table_map.get(name.as_str()), interns) else {
                continue;
            };
            let is_root = item.linkage.root || extra_roots_set.contains(name.as_str());
            if is_root
                && func.sig.arguments.iter().any(|&arg_ty| {
                    seen.clear();
                    type_contains_fn_ptr(arg_ty, &interns.types, &mut seen)
                })
            {
                return IndirectScope::unbounded();
            }
        }

        let scan_chunk =
            |chunk: &[(&'a JsName, &'a Func, Option<&'a Interns>)]| -> Option<RefScan> {
                let mut local_scan = RefScan::default();
                let mut local_seen = BTreeSet::new();
                for &(_, func, interns) in chunk {
                    let types = interns.map(|i| &i.types);
                    for block in &func.blocks {
                        for op in block.all_ops() {
                            refs::scan_op(func, op, types, &mut local_scan);
                            if let Some(args) = op_fn_ptr_boundary_args(op, interns, |s| {
                                self.name_to_id.contains_key(s)
                            }) {
                                let types = types?;
                                if let Some(vdef) =
                                    op.result.and_then(|res_val| func.values.get(res_val))
                                {
                                    local_seen.clear();
                                    if type_contains_fn_ptr(vdef.ty, types, &mut local_seen) {
                                        return None;
                                    }
                                }
                                if args.iter().any(|arg| {
                                    func.values.get(*arg).is_some_and(|vdef| {
                                        local_seen.clear();
                                        type_contains_fn_ptr(vdef.ty, types, &mut local_seen)
                                    })
                                }) {
                                    return None;
                                }
                            }
                        }
                    }
                }
                Some(local_scan)
            };

        let scan = if self.ok_entries.len() >= PRUNE_PAR_FUNC_THRESHOLD {
            let chunks: Vec<&[(&'a JsName, &'a Func, Option<&'a Interns>)]> =
                self.ok_entries.chunks(PRUNE_SCAN_CHUNK_SIZE).collect();
            let partials = crate::par::map(&chunks, |&chunk| scan_chunk(chunk));
            let mut merged = RefScan::default();
            for part in partials {
                let Some(local_scan) = part else {
                    return IndirectScope::unbounded();
                };
                merge_ref_scan(&mut merged, local_scan);
            }
            merged
        } else {
            let Some(local_scan) = scan_chunk(&self.ok_entries) else {
                return IndirectScope::unbounded();
            };
            local_scan
        };

        let mut by_item: HashMap<ItemId, Vec<&'a str>> =
            HashMap::with_capacity(self.ok_entries.len());
        for &(name, func, _) in &self.ok_entries {
            by_item.entry(func.item).or_default().push(name.as_str());
        }

        IndirectScope {
            unbounded: false,
            scan,
            by_item,
            static_fn_refs,
        }
    }

    fn resolve_target(&self, target: &str) -> TargetRes {
        if self.aborting_panic_impls.contains(target) {
            return TargetRes::CannotThrow;
        }
        if let Some(&id) = self.name_to_id.get(target) {
            return TargetRes::Func(id);
        }
        if self
            .table_map
            .get(target)
            .is_some_and(|item| item.kind == ItemKind::Alloc && !self.has_custom_allocator)
        {
            return TargetRes::CannotThrow;
        }
        TargetRes::AlwaysThrows
    }

    fn classify_op_dep(&self, func: &Func, op: &Op, interns: &Interns) -> OpOutcome {
        match classify_op_throw(func, op, interns, || self.has_unwinding_panic) {
            OpThrow::CannotThrow => OpOutcome::CannotThrow,
            OpThrow::DirectThrow(_) => OpOutcome::AlwaysThrows,
            OpThrow::DirectCallee(name) => match self.resolve_target(name) {
                TargetRes::CannotThrow => OpOutcome::CannotThrow,
                TargetRes::AlwaysThrows => OpOutcome::AlwaysThrows,
                TargetRes::Func(id) => OpOutcome::Dep(ThrowDep::Func(id)),
            },
            OpThrow::ForeignCallee(sym) => {
                if !self.table_map.contains_key(sym) {
                    return OpOutcome::AlwaysThrows;
                }
                match self.resolve_target(sym) {
                    TargetRes::CannotThrow => OpOutcome::CannotThrow,
                    TargetRes::AlwaysThrows => OpOutcome::AlwaysThrows,
                    TargetRes::Func(id) => OpOutcome::Dep(ThrowDep::Func(id)),
                }
            }
            OpThrow::DynamicDrop => OpOutcome::Dep(ThrowDep::DynamicDrop),
            OpThrow::VirtualCall { slot } => OpOutcome::Dep(ThrowDep::Virtual(slot)),
            OpThrow::IndirectCall { signature } => OpOutcome::Dep(ThrowDep::Indirect(signature)),
        }
    }

    fn init_func(&self, name: &JsName, func: &Func, interns: Option<&Interns>) -> InitFunc {
        if self.aborting_panic_impls.contains(name.as_str()) {
            return InitFunc::NeverThrows;
        }
        let Some(interns) = interns else {
            return InitFunc::AlwaysThrows;
        };
        if func.blocks.is_empty() {
            return InitFunc::NeverThrows;
        }
        // Traverse only reachable blocks from entry, following an `Invoke` unwind edge only when
        // the protected op can actually throw; otherwise dead `RTerm::Throw(None)` cleanup pads
        // would falsely taint non-throwing callers and block transitive pruning.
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
                return InitFunc::AlwaysThrows;
            }
            for op in &block.plain_ops {
                match self.classify_op_dep(func, op, interns) {
                    OpOutcome::CannotThrow => {}
                    OpOutcome::AlwaysThrows => return InitFunc::AlwaysThrows,
                    OpOutcome::Dep(dep) => direct_deps.push(dep),
                }
            }
            match &block.term {
                RTerm::Invoke { op, normal, unwind } => {
                    work.push(normal.0);
                    match self.classify_op_dep(func, op, interns) {
                        OpOutcome::CannotThrow => {}
                        OpOutcome::AlwaysThrows => work.push(unwind.0),
                        OpOutcome::Dep(dep) => pending_unwinds.push((dep, unwind.0)),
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
            return InitFunc::NeverThrows;
        }
        direct_deps.sort_unstable();
        direct_deps.dedup();
        pending_unwinds.sort_unstable();
        pending_unwinds.dedup();
        if pending_unwinds.is_empty() {
            visited = Vec::new();
        }
        InitFunc::Pending {
            direct_deps,
            pending_unwinds,
            visited,
        }
    }

    pub(crate) fn solve_may_throw(&self) -> SolvedMayThrow {
        let n = self.ok_entries.len();
        let init_results: Vec<InitFunc> = if n >= PRUNE_PAR_FUNC_THRESHOLD {
            crate::par::map(&self.ok_entries, |&(name, func, interns)| {
                self.init_func(name, func, interns)
            })
        } else {
            self.ok_entries
                .iter()
                .map(|&(name, func, interns)| self.init_func(name, func, interns))
                .collect()
        };

        let mut solver = ThrowSolver {
            analysis: self,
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
            if matches!(init, InitFunc::AlwaysThrows) {
                solver.mark_node_throws(fid as u32);
            }
        }

        for (fid, init) in init_results.into_iter().enumerate() {
            let InitFunc::Pending {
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
                solver.listeners[dep_node as usize].push(ThrowListener::Propagate(fid_u32));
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
                    solver.listeners[dep_node as usize].push(ThrowListener::Unwind {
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

        SolvedMayThrow {
            node_throws: solver.node_throws,
            dyn_drop_node: solver.dyn_drop_node,
            virtual_nodes: solver.virtual_nodes,
            indirect_sig_nodes: solver.indirect_sig_nodes,
        }
    }

    fn target_throws_solved(&self, target: &str, solved: &SolvedMayThrow) -> bool {
        match self.resolve_target(target) {
            TargetRes::CannotThrow => false,
            TargetRes::AlwaysThrows => true,
            TargetRes::Func(id) => solved.node_throws[id as usize],
        }
    }

    pub(crate) fn op_throws_solved(
        &self,
        func: &Func,
        op: &Op,
        interns: &Interns,
        solved: &SolvedMayThrow,
    ) -> bool {
        match classify_op_throw(func, op, interns, || self.has_unwinding_panic) {
            OpThrow::CannotThrow => false,
            OpThrow::DirectThrow(_) => true,
            OpThrow::DirectCallee(name) => self.target_throws_solved(name, solved),
            OpThrow::ForeignCallee(sym) => {
                !self.table_map.contains_key(sym) || self.target_throws_solved(sym, solved)
            }
            OpThrow::DynamicDrop => {
                if let Some(nid) = solved.dyn_drop_node {
                    return solved.node_throws[nid as usize];
                }
                let vtables = self.vtables();
                vtables.unknown
                    || vtables
                        .drops
                        .iter()
                        .any(|&n| self.target_throws_solved(n, solved))
            }
            OpThrow::VirtualCall { slot } => {
                if let Some(&nid) = solved.virtual_nodes.get(&slot) {
                    return solved.node_throws[nid as usize];
                }
                let vtables = self.vtables();
                vtables.unknown
                    || vtables
                        .methods
                        .get(&slot)
                        .is_none_or(|ms| ms.iter().any(|&m| self.target_throws_solved(m, solved)))
            }
            OpThrow::IndirectCall { signature } => {
                if let Some(&nid) = solved.indirect_sig_nodes.get(&signature) {
                    return solved.node_throws[nid as usize];
                }
                let indirect = self.indirect();
                indirect.unbounded
                    || indirect
                        .static_fn_refs
                        .iter()
                        .any(|&n| self.target_throws_solved(n, solved))
                    || indirect.scan.named.iter().any(|it| {
                        indirect.by_item.get(it).is_none_or(|names| {
                            names.iter().any(|&n| self.target_throws_solved(n, solved))
                        })
                    })
                    || indirect
                        .scan
                        .fn_pointer_targets
                        .get(&signature)
                        .is_none_or(|items| {
                            items.iter().any(|it| {
                                indirect.by_item.get(it).is_none_or(|names| {
                                    names.iter().any(|&n| self.target_throws_solved(n, solved))
                                })
                            })
                        })
            }
        }
    }

    fn plan_prunable_invokes(
        &self,
        pre_func: &Func,
        interns: &Interns,
        solved: &SolvedMayThrow,
    ) -> Vec<InvokePrunedSite> {
        let mut pruned_sites = Vec::new();
        for (bi, block) in pre_func.blocks.iter().enumerate() {
            let RTerm::Invoke { unwind, .. } = &block.term else {
                continue;
            };
            let block_id = RBlockId(bi as u32);
            let block_throws = block
                .all_ops()
                .any(|op| self.op_throws_solved(pre_func, op, interns, solved));
            let reason = if !block_throws {
                Some(InvokePruneReason::ProtectedOpCannotThrow)
            } else if is_noop_unwind_chain(pre_func, interns, unwind.0, &self.noop_funcs) {
                Some(InvokePruneReason::NoopUnwindChain)
            } else {
                None
            };
            if let Some(reason) = reason {
                pruned_sites.push(InvokePrunedSite {
                    block: block_id,
                    reason,
                });
            }
        }
        pruned_sites
    }

    fn plan_and_verify_prunes(
        &self,
        solved: &SolvedMayThrow,
    ) -> (Vec<(JsName, Func)>, PruneInvokeStats) {
        let plan_one = |&fid: &u32| -> Option<(u32, Vec<InvokePrunedSite>)> {
            let (_, pre_func, interns) = self.ok_entries[fid as usize];
            let interns = interns.expect("invoke_candidates all have interns");
            let sites = self.plan_prunable_invokes(pre_func, interns, solved);
            (!sites.is_empty()).then_some((fid, sites))
        };
        let planned_opts: Vec<Option<(u32, Vec<InvokePrunedSite>)>> =
            if self.invoke_candidates.len() >= PRUNE_PAR_FUNC_THRESHOLD {
                crate::par::map(&self.invoke_candidates, plan_one)
            } else {
                self.invoke_candidates.iter().map(plan_one).collect()
            };
        let planned: Vec<(u32, Vec<InvokePrunedSite>)> =
            planned_opts.into_iter().flatten().collect();
        if planned.is_empty() {
            return (Vec::new(), PruneInvokeStats::default());
        }

        let check_program =
            witness::InvokeCheckProgram::new(self.table, self.funcs, self.live, self.extra_roots);
        if witness::enabled() {
            check_program.prepare_for_sites(planned.iter().map(|(fid, sites)| {
                let (_, pre_func, interns) = self.ok_entries[*fid as usize];
                (
                    pre_func,
                    interns.expect("invoke_candidates all have interns"),
                    sites.as_slice(),
                )
            }));
        }

        let mut order: Vec<usize> = (0..planned.len()).collect();
        if planned.len() >= PRUNE_VERIFY_PAR_THRESHOLD {
            order.sort_unstable_by(|&a, &b| {
                let fa = self.ok_entries[planned[a].0 as usize].1;
                let fb = self.ok_entries[planned[b].0 as usize].1;
                fb.blocks
                    .len()
                    .cmp(&fa.blocks.len())
                    .then_with(|| a.cmp(&b))
            });
        }

        let verify_one = |&plan_idx: &usize| {
            let (fid, pruned_sites) = &planned[plan_idx];
            let (name, pre_func, interns) = self.ok_entries[*fid as usize];
            let interns = interns.expect("invoke_candidates all have interns");
            let outcome = super::tx::try_rewrite_func(
                pre_func,
                &interns.types,
                |rewritten| {
                    Some(apply_pruned_invokes_and_dce(
                        rewritten,
                        interns,
                        pruned_sites,
                    ))
                },
                |rewritten, dce_witnesses| {
                    witness::check_all(dce_witnesses, rewritten, &interns.types).is_ok()
                        && witness::check_invoke_pruning_with_program(
                            &check_program,
                            pre_func,
                            interns,
                            pruned_sites,
                        )
                        .is_ok()
                },
            );
            (plan_idx, name, outcome)
        };

        let mut outcomes = if order.len() >= PRUNE_VERIFY_PAR_THRESHOLD {
            crate::par::map(&order, verify_one)
        } else {
            order.iter().map(verify_one).collect()
        };
        outcomes.sort_unstable_by_key(|(plan_idx, _, _)| *plan_idx);

        let mut stats = PruneInvokeStats::default();
        let mut approved = Vec::new();
        for (_, name, outcome) in outcomes {
            match outcome {
                super::tx::TxOutcome::Unchanged => {}
                super::tx::TxOutcome::RolledBack => {
                    stats.witnesses_failed += 1;
                }
                super::tx::TxOutcome::Committed {
                    func: rewritten, ..
                } => {
                    stats.witnesses_recorded += 1;
                    approved.push((name.clone(), rewritten));
                }
            }
        }
        (approved, stats)
    }
}

struct ThrowSolver<'a, 'b> {
    analysis: &'b ThrowAnalysis<'a>,
    node_throws: Vec<bool>,
    listeners: Vec<Vec<ThrowListener>>,
    queue: Vec<u32>,
    visited_by_func: Vec<Vec<bool>>,
    dyn_drop_node: Option<u32>,
    virtual_nodes: HashMap<u32, u32>,
    indirect_base_node: Option<u32>,
    indirect_sig_nodes: HashMap<TypeId, u32>,
}

impl ThrowSolver<'_, '_> {
    fn alloc_node(&mut self) -> u32 {
        let id = u32::try_from(self.node_throws.len()).expect("throw graph node count exceeds u32");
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
        match self.analysis.resolve_target(target) {
            TargetRes::CannotThrow => false,
            TargetRes::AlwaysThrows => {
                self.mark_node_throws(agg_node);
                true
            }
            TargetRes::Func(tfid) => {
                if self.node_throws[tfid as usize] {
                    self.mark_node_throws(agg_node);
                    true
                } else {
                    self.listeners[tfid as usize].push(ThrowListener::Propagate(agg_node));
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
        let analysis = self.analysis;
        let indirect = analysis.indirect();
        if indirect.unbounded {
            self.mark_node_throws(id);
            return id;
        }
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

    fn ensure_dep_node(&mut self, dep: ThrowDep) -> u32 {
        match dep {
            ThrowDep::Func(fid) => fid,
            ThrowDep::DynamicDrop => {
                if let Some(id) = self.dyn_drop_node {
                    return id;
                }
                let id = self.alloc_node();
                self.dyn_drop_node = Some(id);
                let analysis = self.analysis;
                let vtables = analysis.vtables();
                if vtables.unknown {
                    self.mark_node_throws(id);
                    return id;
                }
                for &drop_name in &vtables.drops {
                    if self.wire_target_to_aggregate(id, drop_name) {
                        return id;
                    }
                }
                id
            }
            ThrowDep::Virtual(slot) => {
                if let Some(&id) = self.virtual_nodes.get(&slot) {
                    return id;
                }
                let id = self.alloc_node();
                self.virtual_nodes.insert(slot, id);
                let analysis = self.analysis;
                let vtables = analysis.vtables();
                if vtables.unknown {
                    self.mark_node_throws(id);
                    return id;
                }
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
            ThrowDep::Indirect(signature) => {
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
                self.listeners[base_id as usize].push(ThrowListener::Propagate(id));
                let analysis = self.analysis;
                let indirect = analysis.indirect();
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
        let (_, func, interns) = self.analysis.ok_entries[fid as usize];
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
                match self.analysis.classify_op_dep(func, op, interns) {
                    OpOutcome::CannotThrow => {}
                    OpOutcome::AlwaysThrows => {
                        self.mark_node_throws(fid);
                        return;
                    }
                    OpOutcome::Dep(dep) => {
                        let dep_node = self.ensure_dep_node(dep);
                        if self.node_throws[dep_node as usize] {
                            self.mark_node_throws(fid);
                            return;
                        }
                        self.listeners[dep_node as usize].push(ThrowListener::Propagate(fid));
                    }
                }
            }
            match &block.term {
                RTerm::Invoke { op, normal, unwind } => {
                    work.push(normal.0);
                    match self.analysis.classify_op_dep(func, op, interns) {
                        OpOutcome::CannotThrow => {}
                        OpOutcome::AlwaysThrows => work.push(unwind.0),
                        OpOutcome::Dep(dep) => {
                            let dep_node = self.ensure_dep_node(dep);
                            if self.node_throws[dep_node as usize] {
                                work.push(unwind.0);
                            } else {
                                self.listeners[dep_node as usize].push(ThrowListener::Unwind {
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
                    ThrowListener::Propagate(target) => self.mark_node_throws(target),
                    ThrowListener::Unwind { fid, block } => self.activate_unwind(fid, block),
                }
            }
        }
    }
}

fn apply_pruned_invokes_and_dce(
    rewritten: &mut Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
) -> Vec<witness::Witness> {
    for site in pruned_sites {
        let block = &mut rewritten.blocks[site.block];
        let RTerm::Invoke { op, normal, .. } =
            std::mem::replace(&mut block.term, RTerm::Unreachable)
        else {
            unreachable!("checked Invoke in plan_prunable_invokes");
        };
        block.plain_ops.push(*op);
        block.term = RTerm::Goto(normal.0, normal.1);
    }
    let dce_opts = crate::opt::dce::Options {
        no_constant_params: false,
        no_deletions: false,
        pure_call: None,
    };
    let mut dce_witnesses = Vec::new();
    let _ = crate::opt::dce::run_with(rewritten, &interns.types, &dce_opts, &mut dce_witnesses);
    dce_witnesses
}

/// Prunes `RTerm::Invoke` terminators with independent witness checking and per-function rollback.
pub(crate) fn run_checked(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> PruneInvokeStats {
    if !funcs
        .values()
        .any(|res| res.as_ref().is_ok_and(Func::has_invoke))
    {
        return PruneInvokeStats::default();
    }
    let (approved, mut stats) = {
        let analysis = ThrowAnalysis::new(table, funcs, live, extra_roots);
        if analysis.invoke_candidates.is_empty() {
            return PruneInvokeStats::default();
        }
        let solved = analysis.solve_may_throw();
        analysis.plan_and_verify_prunes(&solved)
    };
    for (name, rewritten) in approved {
        funcs.insert(name, Ok(rewritten));
        stats.modified += 1;
    }
    stats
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
    noop_funcs: &HashSet<&str>,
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
mod host_intrinsic_tests {
    use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};

    use super::*;
    use crate::jir::semantic::{DefinitionId, DirectItemRef};

    #[test]
    fn host_payload_cannot_throw_matches_host_operation_and_map_intrinsics() {
        let mut interns = Interns::new();
        let def = DefinitionId {
            crate_id: 1,
            local_hash: 1,
        };
        let helper_key = interns.intern_str("poll_once");
        let helper_link = interns.intern_str("poll_once_fn");
        let helper_ref = DirectItemRef {
            item: ItemId {
                definition: def,
                instantiation: 1,
            },
            link_name: helper_link,
        };

        for &map in MapIntrinsic::ALL {
            let marker = interns.intern_str(map.marker_name());
            assert!(
                host_payload_cannot_throw(&HostPayload::Map { marker }, &interns),
                "MapIntrinsic::{map:?} must be non-throwing"
            );
        }
        let unknown_map = interns.intern_str("unknown_map_op");
        assert!(!host_payload_cannot_throw(
            &HostPayload::Map {
                marker: unknown_map,
            },
            &interns
        ));

        for &intrinsic in HostIntrinsic::ALL {
            let section = interns.intern_str(intrinsic.section_name());
            let payload = HostPayload::Marker {
                section,
                def,
                helpers: Vec::new(),
            };
            let expected = if intrinsic.is_map() {
                false
            } else {
                matches!(
                    intrinsic,
                    HostIntrinsic::ArrLit | HostIntrinsic::RawToJs | HostIntrinsic::RawFromJs
                ) || mires_jsast::host::HostOperation::from_marker(intrinsic.marker_name())
                    .is_some_and(|op| !op.may_throw())
            };
            assert_eq!(
                host_payload_cannot_throw(&payload, &interns),
                expected,
                "throw classification mismatch for {intrinsic:?}"
            );

            // Any marker carrying sibling helpers must remain conservatively throwing.
            let with_helpers = HostPayload::Marker {
                section,
                def,
                helpers: vec![(helper_key, helper_ref)],
            };
            assert!(
                !host_payload_cannot_throw(&with_helpers, &interns),
                "marker {intrinsic:?} with helpers must not be classified non-throwing"
            );
        }
    }
}

#[cfg(test)]
mod tests;
