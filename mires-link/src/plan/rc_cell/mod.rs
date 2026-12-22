//! Whole-type `rcfree` (`Rc<T, Global>` / `Arc<T, Global>`) refcount elision and `cell_form`
//! (`RefCell<T>`) non-reentrant borrow-flag & guard elision.
//!
//! Runs inside `plan::native_types::plan_and_commit` in a single joint fixpoint over reachable
//! items (excluding already-committed `NativeBody` collections/box drops and active candidate
//! bodies):
//!
//! 1. **`cell_form` (`RefCell<T>`)**: proves that every reachable use of `RefCell<T>` stays within
//!    supported operations (`new`, `borrow`, `borrow_mut`, `into_inner`, `get_mut`, `replace`,
//!    `Ref::deref`, `RefMut::deref`, `RefMut::deref_mut`, and drop glues), that `Ref`/`RefMut`
//!    guards never escape their creating function, and via transitive call-graph effect summaries
//!    plus a per-function forward CFG worklist (including unwind edges) that no conflicting borrow
//!    can ever execute while a guard is live. Replaces `RefCell<T>` with `{ value }`, guards with
//!    the cell object itself (zero guard allocation, zero borrow counter, no-op guard drops), and
//!    records no-op drop glues for `opt::prune_drops`.
//! 2. **`rcfree` (`Rc<T, Global>` / `Arc<T, Global>`)**: under the default global allocator, proves
//!    coinductively that `T` has no observable `Drop` side effects and that every reachable use of
//!    `Rc<T>`/`Arc<T>` stays within `new`, `clone`, `deref`/`as_ref`/`borrow`, and `drop` (never
//!    observing `strong_count`, `weak_count`, `Weak`, `get_mut`, `make_mut`, `try_unwrap`,
//!    `into_raw`, `from_raw`, `as_ptr`, `ptr_eq`, unsizing, casts, or host boundaries). Replaces
//!    the refcounted heap header with `{ ptr }` (target object for indirect `T`, `{ $b: [v], $o: 0 }`
//!    for direct/ZST `T`), eliminating all refcount updates, heap registration, and drop glues.
//!
//! Both passes emit `NativeBody` replacements (so indirect calls and vtables remain sound) AND
//! populate `ReprOutcome::rc_cell_ops` so Phase C lowers direct call sites inline with zero JS
//! function call overhead.

#![deny(clippy::wildcard_enum_match_arm)]

mod audit;
mod discover;
#[cfg(test)]
mod tests;

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, VerifiedFunc};
use mires_jsast::{jsast, ptr};
use mires_object::jir::semantic::{Body, BodySemantic, StandardOperation, VtableMethod};
use mires_object::jir::types::TypeId;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::link::compile::ReprDecision;
use crate::lower::js::ast_util::{call_rt, TypedArrayKind};
use crate::plan::native_types::{NativeBody, ReprCx, ReprOutcome};
use mires_runtime::rt_helper::ShimHelper;

use self::audit::{
    audit_const_tree, func_calls_zeroed_alloc, ActivePlanView, AuditDisqualifications, CallEffects,
    CellVtableIndex, RcCellAuditCx, RcCellAuditor, RcCellTypeMemo, ReachabilityCx,
};
use self::discover::{discover_candidates, payload_is_drop_free, Discovery};

/// Exact JS encoding of `Result::Ok(val)` (variant 0) for a `Mutex`/`RwLock` method whose return
/// type is `LockResult<T>` or `TryLockResult<T>`, matching `plan::enum_repr`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LockOkRepr {
    /// Unboxed `Ok(val)` (`ErrBox`, `NullNiche`, or `SentinelNiche` with `some_variant == 0`).
    Bare,
    /// `NullNiche` where variant 0 (`Ok(())`) is `none_variant` (`null`).
    NullNone,
    /// Fieldless integer discriminant `0` (`IntTag { fieldless: true }` or `Number` with discr 0).
    IntTagZero,
    /// Tagged object with integer discriminant `0` and ZST payload (`{ TAG: 0 }`).
    IntTagEmptyObj,
    /// Tagged object with integer discriminant `0` and payload at `"_0"` (`true`) or `"0"` (`false`).
    IntTagField0 { key_is_underscore: bool },
    /// Fieldless string discriminant `"Ok"` (`Tag { fieldless: true }`).
    TagOkStr,
    /// Tagged object with string discriminant `"Ok"` and ZST payload (`{ TAG: "Ok" }`).
    TagOkEmptyObj,
    /// Tagged object with string discriminant `"Ok"` and payload at `"_0"` (`true`) or `"0"` (`false`).
    TagOkField0 { key_is_underscore: bool },
}

impl LockOkRepr {
    pub(crate) fn wrap_ok(self, val: jsast::Expr) -> jsast::Expr {
        match self {
            Self::Bare => val,
            Self::NullNone => jsast::null(),
            Self::IntTagZero => jsast::num(0),
            Self::IntTagEmptyObj => jsast::object_of(vec![("TAG", jsast::num(0))]),
            Self::IntTagField0 { key_is_underscore } => jsast::object_of(vec![
                ("TAG", jsast::num(0)),
                (if key_is_underscore { "_0" } else { "0" }, val),
            ]),
            Self::TagOkStr => jsast::string("Ok"),
            Self::TagOkEmptyObj => jsast::object_of(vec![("TAG", jsast::string("Ok"))]),
            Self::TagOkField0 { key_is_underscore } => jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                (if key_is_underscore { "_0" } else { "0" }, val),
            ]),
        }
    }
}

/// Payload representation kind for a committed `rcfree` `Rc<T>` / `Arc<T>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RcPayloadKind {
    Sized {
        indirect: bool,
        zst: bool,
    },
    Slice {
        elem_ty: TypeId,
        elem_zst: bool,
        elem_align: u64,
        elem_indirect: bool,
        elem_ta: Option<TypedArrayKind>,
        elem_utf16_str: bool,
    },
    Str,
}

/// Direct call-site inline lowering metadata for a committed `rcfree` or `cell_form` item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public inline-lowering metadata struct constructed and read by lower/"
)]
pub struct RcCellInlineOp {
    pub op: StandardOperation,
    pub payload_indirect: bool,
    pub payload_zst: bool,
    /// Structured payload kind for `rcfree` `Rc<T>` / `Arc<T>` operations (`None` for cell ops).
    pub(crate) rc_payload: Option<RcPayloadKind>,
    /// True when `Rc<T>` / `Arc<T>` itself was newtype-erased to a direct JS carrier by
    /// `enum_repr` (so `&Rc<T>` is a `{ $b, $o }` slot holding the target directly, with zero
    /// `{ ptr }` wrapper object).
    pub rc_direct: bool,
    /// True when the dereferenced guard type (`RwLockReadGuard`, or `MutexGuard`/`RwLockWriteGuard`
    /// under `panic=abort`) is direct (`!types.is_indirect(guard_ty)`), so `&guard`/`&mut guard`
    /// arrives as a `{ $b, $o }` slot holding the cell `{ value }`.
    pub guard_direct: bool,
    /// `Result::Ok` wrapper encoding for `Mutex`/`RwLock` operations returning `LockResult`/`TryLockResult`.
    pub lock_ok_repr: Option<LockOkRepr>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RcOpKind {
    New,
    Clone,
    Deref,
    Drop,
    DropGlue,
    FromVec,
    FromSliceCopy,
    FromBox,
    FromStr,
    FromString,
    SameAlloc,
}

impl RcOpKind {
    fn as_std_op(self) -> Option<StandardOperation> {
        match self {
            Self::New => Some(StandardOperation::RcNew),
            Self::Clone => Some(StandardOperation::RcClone),
            Self::Deref => Some(StandardOperation::RcDeref),
            Self::Drop => Some(StandardOperation::RcDrop),
            Self::FromVec => Some(StandardOperation::RcFromVec),
            Self::FromSliceCopy => Some(StandardOperation::RcFromSliceCopy),
            Self::FromBox => Some(StandardOperation::RcFromBox),
            Self::FromStr => Some(StandardOperation::RcFromStr),
            Self::FromString => Some(StandardOperation::RcFromString),
            Self::SameAlloc => Some(StandardOperation::RcSameAlloc),
            Self::DropGlue => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum CellKind {
    RefCell,
    Mutex,
    RwLock,
}

impl CellKind {
    const fn label(self) -> &'static str {
        match self {
            Self::RefCell => "RefCell",
            Self::Mutex => "Mutex",
            Self::RwLock => "RwLock",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CellOpKind {
    New,
    Borrow,
    BorrowMut,
    TryBorrow,
    TryBorrowMut,
    IntoInner,
    GetMut,
    Replace,
    IsPoisoned,
    ClearPoison,
    RefDeref,
    RefMutDeref,
    RefMutDerefMut,
    DropGlue,
    GuardDropGlue,
    GuardResultDropGlue,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SupportedRcItem {
    pub(super) rc_ty: TypeId,
    pub(super) op: RcOpKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SupportedCellItem {
    pub(super) cell_ty: TypeId,
    pub(super) op: CellOpKind,
    pub(super) std_op: Option<StandardOperation>,
    pub(super) guard_direct: bool,
    pub(super) lock_ok_repr: Option<LockOkRepr>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PlanState {
    Active,
    Declined(&'static str),
}

impl PlanState {
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

#[derive(Clone, Debug)]
pub(super) struct RcCandidate {
    pub(super) is_arc: bool,
    pub(super) rc_direct: bool,
    pub(super) payload_ty: TypeId,
    pub(super) payload_kind: RcPayloadKind,
    pub(super) state: PlanState,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CellPayloadLayout {
    pub(super) indirect: bool,
    pub(super) zst: bool,
    pub(super) needs_drop: bool,
}

#[derive(Clone, Debug)]
pub(super) struct CellCandidate {
    pub(super) kind: CellKind,
    pub(super) can_poison: bool,
    pub(super) payload_ty: TypeId,
    pub(super) payload_layout: CellPayloadLayout,
    pub(super) elem_drop_glue: Option<JsName>,
    pub(super) guard_tys: BTreeSet<TypeId>,
    pub(super) state: PlanState,
}

fn rc_cell_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::DisableRcCell))
}

pub(crate) fn wrap_rc_target(rc_direct: bool, target: jsast::Expr) -> jsast::Expr {
    if rc_direct {
        target
    } else {
        jsast::object_of(vec![("ptr", target)])
    }
}

pub(crate) fn build_rc_slice_copy_stmts(
    src: jsast::Expr,
    elem_ta: Option<TypedArrayKind>,
    l_name: &str,
    dst_name: &str,
    sb_name: &str,
    so_name: &str,
    i_name: &str,
) -> (Vec<jsast::Stmt>, jsast::Expr) {
    let l_id = jsast::id(l_name);
    let dst_id = jsast::id(dst_name);
    let sb_id = jsast::id(sb_name);
    let so_id = jsast::id(so_name);
    let i_id = jsast::id(i_name);
    let (empty_expr, fast_cond, fast_copy, fallback_alloc) = match elem_ta {
        Some(ta) => {
            let ctor = jsast::id(ta.ctor_name());
            (
                jsast::new(ctor.clone(), vec![jsast::num(0)]),
                jsast::binary(
                    jsast::BinOp::Instanceof,
                    ptr::slot_buf(src.clone()),
                    ctor.clone(),
                ),
                jsast::method_call(
                    ptr::slot_buf(src.clone()),
                    "slice",
                    vec![
                        ptr::slot_off(src.clone()),
                        jsast::binary(jsast::BinOp::Add, ptr::slot_off(src.clone()), l_id.clone()),
                    ],
                ),
                jsast::new(ctor, vec![l_id.clone()]),
            )
        }
        None => (
            jsast::array(vec![]),
            jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![ptr::slot_buf(src.clone())],
            ),
            jsast::method_call(
                ptr::slot_buf(src.clone()),
                "slice",
                vec![
                    ptr::slot_off(src.clone()),
                    jsast::binary(jsast::BinOp::Add, ptr::slot_off(src.clone()), l_id.clone()),
                ],
            ),
            jsast::new(jsast::id("Array"), vec![l_id.clone()]),
        ),
    };
    let copy_loop = jsast::while_(
        jsast::binary(jsast::BinOp::Lt, i_id.clone(), l_id.clone()),
        vec![
            jsast::assign_stmt(
                jsast::AssignTarget::Index(Box::new(dst_id.clone()), Box::new(i_id.clone())),
                jsast::index(sb_id, jsast::binary(jsast::BinOp::Add, so_id, i_id)),
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident(i_name.to_owned()),
                jsast::num(1),
            )),
        ],
    );
    let stmts = vec![
        jsast::const_(l_name, ptr::slot_len(src.clone())),
        jsast::let_uninit(dst_name),
        jsast::if_else(
            jsast::binary(jsast::BinOp::StrictEq, l_id.clone(), jsast::num(0)),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_name.to_owned()),
                empty_expr,
            )],
            vec![jsast::if_else(
                fast_cond,
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst_name.to_owned()),
                    fast_copy,
                )],
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_name.to_owned()),
                        fallback_alloc,
                    ),
                    jsast::const_(sb_name, ptr::slot_buf(src.clone())),
                    jsast::const_(so_name, ptr::slot_off(src)),
                    jsast::let_(i_name, jsast::num(0)),
                    copy_loop,
                ],
            )],
        ),
    ];
    let slice_target = ptr::fat_slice(dst_id, jsast::num(0), l_id);
    (stmts, slice_target)
}

pub(crate) fn build_rc_same_alloc_expr(
    payload_kind: RcPayloadKind,
    ta: jsast::Expr,
    tb: jsast::Expr,
) -> jsast::Expr {
    let direct_eq = jsast::binary(jsast::BinOp::StrictEq, ta.clone(), tb.clone());
    match payload_kind {
        RcPayloadKind::Str
        | RcPayloadKind::Sized { indirect: true, .. }
        | RcPayloadKind::Slice {
            elem_utf16_str: true,
            ..
        } => direct_eq,
        RcPayloadKind::Sized {
            indirect: false, ..
        } => jsast::binary(
            jsast::BinOp::Or,
            direct_eq,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    ptr::slot_buf(ta.clone()),
                    ptr::slot_buf(tb.clone()),
                ),
                jsast::binary(jsast::BinOp::StrictEq, ptr::slot_off(ta), ptr::slot_off(tb)),
            ),
        ),
        RcPayloadKind::Slice { .. } => jsast::binary(
            jsast::BinOp::Or,
            direct_eq,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        ptr::slot_buf(ta.clone()),
                        ptr::slot_buf(tb.clone()),
                    ),
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        ptr::slot_off(ta.clone()),
                        ptr::slot_off(tb.clone()),
                    ),
                ),
                jsast::binary(jsast::BinOp::StrictEq, ptr::slot_len(ta), ptr::slot_len(tb)),
            ),
        ),
    }
}

fn build_rc_native_body(cand: &RcCandidate, op: RcOpKind) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    match op {
        RcOpKind::New => {
            let RcPayloadKind::Sized { indirect, zst } = cand.payload_kind else {
                unreachable!("invariant: RcNew requires sized payload");
            };
            let target = if indirect {
                arg0
            } else if zst {
                ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
            } else {
                ptr::slot(jsast::array(vec![arg0]), jsast::num(0))
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
            }
        }
        RcOpKind::Clone => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(if cand.rc_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                jsast::object_of(vec![("ptr", jsast::member(arg0, "ptr"))])
            })],
        },
        RcOpKind::Deref => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(if cand.rc_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                jsast::member(arg0, "ptr")
            })],
        },
        RcOpKind::Drop | RcOpKind::DropGlue => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret_void()],
        },
        RcOpKind::FromVec => {
            let RcPayloadKind::Slice {
                elem_zst,
                elem_align,
                elem_utf16_str,
                ..
            } = cand.payload_kind
            else {
                unreachable!("invariant: RcFromVec requires slice payload");
            };
            let target = if elem_utf16_str {
                jsast::member(arg0, "buf")
            } else {
                let buf = if elem_zst {
                    jsast::num(elem_align as f64)
                } else {
                    jsast::member(arg0.clone(), "buf")
                };
                ptr::fat_slice(buf, jsast::num(0), jsast::member(arg0, "len"))
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
            }
        }
        RcOpKind::FromSliceCopy => {
            let RcPayloadKind::Slice {
                elem_zst,
                elem_align,
                elem_ta,
                elem_utf16_str,
                ..
            } = cand.payload_kind
            else {
                unreachable!("invariant: RcFromSliceCopy requires slice payload");
            };
            if elem_utf16_str {
                return NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, arg0))],
                };
            }
            if elem_zst {
                let target = ptr::fat_slice(
                    jsast::num(elem_align as f64),
                    jsast::num(0),
                    ptr::slot_len(arg0),
                );
                return NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
                };
            }
            let (mut stmts, target) =
                build_rc_slice_copy_stmts(arg0, elem_ta, "$rl", "$rdst", "$rsb", "$rso", "$ri");
            stmts.push(jsast::ret(wrap_rc_target(cand.rc_direct, target)));
            NativeBody {
                parameters: vec![p0],
                statements: stmts,
            }
        }
        RcOpKind::FromBox => {
            let target = match cand.payload_kind {
                RcPayloadKind::Slice { .. } => arg0,
                RcPayloadKind::Str => call_rt(
                    ShimHelper::BstrOf,
                    vec![
                        ptr::slot_buf(arg0.clone()),
                        ptr::slot_off(arg0.clone()),
                        ptr::slot_len(arg0),
                    ],
                ),
                RcPayloadKind::Sized { zst: true, .. } => {
                    ptr::slot(jsast::array(vec![jsast::undefined()]), jsast::num(0))
                }
                RcPayloadKind::Sized { indirect: true, .. } => ptr::slot_element(arg0),
                RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                } => arg0,
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, target))],
            }
        }
        RcOpKind::FromStr => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, arg0))],
        },
        RcOpKind::FromString => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_rc_target(
                cand.rc_direct,
                jsast::member(arg0, "s"),
            ))],
        },
        RcOpKind::SameAlloc => {
            let p1 = "$native1".to_owned();
            let arg1 = jsast::id("$native1");
            let unwrap = |arg: jsast::Expr| {
                if cand.rc_direct {
                    jsast::index(ptr::slot_buf(arg.clone()), ptr::slot_off(arg))
                } else {
                    jsast::member(arg, "ptr")
                }
            };
            let ta_expr = unwrap(arg0);
            let tb_expr = unwrap(arg1);
            let stmts = match cand.payload_kind {
                RcPayloadKind::Str
                | RcPayloadKind::Sized { indirect: true, .. }
                | RcPayloadKind::Slice {
                    elem_utf16_str: true,
                    ..
                } => {
                    vec![jsast::ret(build_rc_same_alloc_expr(
                        cand.payload_kind,
                        ta_expr,
                        tb_expr,
                    ))]
                }
                RcPayloadKind::Sized {
                    indirect: false, ..
                }
                | RcPayloadKind::Slice {
                    elem_utf16_str: false,
                    ..
                } => vec![
                    jsast::const_("$ra", ta_expr),
                    jsast::const_("$rb", tb_expr),
                    jsast::ret(build_rc_same_alloc_expr(
                        cand.payload_kind,
                        jsast::id("$ra"),
                        jsast::id("$rb"),
                    )),
                ],
            };
            NativeBody {
                parameters: vec![p0, p1],
                statements: stmts,
            }
        }
    }
}

fn build_cell_native_body(
    cand: &CellCandidate,
    info: SupportedCellItem,
    drop_is_noop: bool,
) -> NativeBody {
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    let deref_expr = |recv: jsast::Expr| {
        if cand.payload_layout.indirect {
            jsast::member(recv, "value")
        } else {
            ptr::slot(recv, jsast::string("value"))
        }
    };
    let wrap_ok = |expr: jsast::Expr| match info.lock_ok_repr {
        Some(repr) => repr.wrap_ok(expr),
        None => expr,
    };
    match info.op {
        CellOpKind::New => {
            let val = if cand.payload_layout.zst {
                jsast::undefined()
            } else {
                arg0
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(jsast::object_of(vec![("value", val)]))],
            }
        }
        CellOpKind::Borrow
        | CellOpKind::BorrowMut
        | CellOpKind::TryBorrow
        | CellOpKind::TryBorrowMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_ok(arg0))],
        },
        CellOpKind::IntoInner => {
            let val = if cand.payload_layout.zst {
                jsast::undefined()
            } else {
                jsast::member(arg0, "value")
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_ok(val))],
            }
        }
        CellOpKind::GetMut => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(wrap_ok(deref_expr(arg0)))],
        },
        CellOpKind::RefDeref | CellOpKind::RefMutDeref | CellOpKind::RefMutDerefMut => {
            let cell_obj = if info.guard_direct {
                jsast::index(ptr::slot_buf(arg0.clone()), ptr::slot_off(arg0))
            } else {
                arg0
            };
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(deref_expr(cell_obj))],
            }
        }
        CellOpKind::IsPoisoned => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(jsast::Expr::Bool(false))],
        },
        CellOpKind::ClearPoison | CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue => {
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret_void()],
            }
        }
        CellOpKind::Replace => {
            let new_val = if cand.payload_layout.zst {
                jsast::undefined()
            } else {
                jsast::id("$native1")
            };
            NativeBody {
                parameters: vec![p0, "$native1".to_owned()],
                statements: vec![
                    jsast::const_("$old", jsast::member(arg0.clone(), "value")),
                    jsast::expr_stmt(jsast::assign(
                        jsast::AssignTarget::member(arg0, "value"),
                        new_val,
                    )),
                    jsast::ret(jsast::id("$old")),
                ],
            }
        }
        CellOpKind::DropGlue => {
            if drop_is_noop {
                NativeBody {
                    parameters: vec![p0],
                    statements: vec![jsast::ret_void()],
                }
            } else {
                let glue = cand
                    .elem_drop_glue
                    .as_ref()
                    .expect("invariant: non-noop cell drop glue must have elem_drop_glue");
                NativeBody {
                    parameters: vec![p0],
                    statements: vec![
                        jsast::expr_stmt(jsast::call(
                            jsast::id(glue.as_str()),
                            vec![deref_expr(arg0)],
                        )),
                        jsast::ret_void(),
                    ],
                }
            }
        }
    }
}

fn screen_drop_freeness(
    table: &BTreeMap<JsName, LinkItem>,
    discovery: &mut Discovery,
    active_rc: &BTreeSet<TypeId>,
    committed_native_types: &BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &crate::analysis::heap::HeapPlan,
) -> (BTreeSet<TypeId>, bool) {
    let mut demoted = false;
    let mut cell_drop_is_noop: BTreeSet<TypeId> = BTreeSet::new();
    for (&rc_ty, cand) in &mut discovery.rc_candidates {
        if !cand.state.is_active() {
            continue;
        }
        let sample_types = discovery
            .supported_rc_items
            .iter()
            .filter(|(_, info)| info.rc_ty == rc_ty)
            .filter_map(|(n, _)| table.get(n)?.jir.interns())
            .find(|interns| interns.types.get(cand.payload_ty).is_some());
        let Some(interns) = sample_types else {
            cand.state = PlanState::Declined("legality.missing-jir missing Rc payload type");
            demoted = true;
            continue;
        };
        if !payload_is_drop_free(
            &interns.types,
            cand.payload_ty,
            active_rc,
            committed_native_types,
            default_allocator,
            heap,
        ) {
            cand.state =
                PlanState::Declined("legality.observable-drop Rc payload has observable Drop");
            demoted = true;
        }
    }
    for (&cell_ty, cand) in &mut discovery.cell_candidates {
        if !cand.state.is_active() {
            continue;
        }
        if !cand.payload_layout.needs_drop {
            cell_drop_is_noop.insert(cell_ty);
            continue;
        }
        let sample_types = discovery
            .supported_cell_items
            .iter()
            .filter(|(_, info)| info.cell_ty == cell_ty)
            .filter_map(|(n, _)| table.get(n)?.jir.interns())
            .find(|interns| interns.types.get(cand.payload_ty).is_some());
        if let Some(interns) = sample_types {
            if payload_is_drop_free(
                &interns.types,
                cand.payload_ty,
                active_rc,
                committed_native_types,
                default_allocator,
                heap,
            ) {
                cell_drop_is_noop.insert(cell_ty);
                continue;
            }
        }
        if cand.elem_drop_glue.is_none()
            && discovery
                .supported_cell_items
                .values()
                .any(|info| info.cell_ty == cell_ty && info.op == CellOpKind::DropGlue)
        {
            cand.state = PlanState::Declined("legality.drop-glue missing cell payload drop glue");
            demoted = true;
        }
    }
    (cell_drop_is_noop, demoted)
}

fn audit_reachable_iteration<F: Borrow<Func>>(
    audit_cx: &RcCellAuditCx<'_>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    outcome: &ReprOutcome,
) -> AuditDisqualifications {
    let mut disq = AuditDisqualifications::default();
    let mut type_memo = RcCellTypeMemo::default();
    let view = audit_cx.view;

    for name in audit_cx.reachable {
        if disq.rc.len() == view.active_rc.len() && disq.cell.len() == view.active_cell.len() {
            break;
        }
        let Some(item) = audit_cx.table.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;
        let b_item = disq.cell.len();

        if item.linkage.is_exported() || item.linkage.is_root() {
            if let Some(body) = item.jir.body_ref() {
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        type_memo.collect_mentioned_targets(types, ty, view, &mut disq);
                    }
                } else if let Some(st) = body.as_static() {
                    type_memo.collect_mentioned_targets(types, st.ty, view, &mut disq);
                } else if let Some(vt) = body.as_vtable() {
                    type_memo.collect_mentioned_targets(types, vt.concrete, view, &mut disq);
                }
            }
        }

        if view
            .discovery
            .supported_rc_items
            .get(name)
            .is_some_and(|info| view.active_rc.contains(&info.rc_ty))
            || view
                .discovery
                .supported_cell_items
                .get(name)
                .is_some_and(|info| view.active_cell.contains(&info.cell_ty))
            || outcome.bodies.contains_key(name)
            || crate::analysis::heap::is_dead_native_hook_item(audit_cx.heap, item)
            || crate::analysis::heap::native_vec_drop_glue_elem(audit_cx.heap, item).is_some()
        {
            continue;
        }

        let func: &Func = match outcome
            .ssa_bodies
            .get(name)
            .map(VerifiedFunc::as_func)
            .or_else(|| {
                funcs
                    .get(name)
                    .and_then(|r| r.as_ref().ok().map(Borrow::borrow))
            }) {
            Some(func) => func,
            None => {
                if let Some(body) = item.jir.body() {
                    match body {
                        Body::Static(st) => {
                            audit_const_tree(
                                &st.init,
                                st.ty,
                                interns,
                                audit_cx.reachable,
                                view,
                                &mut type_memo,
                                &mut disq,
                            );
                        }
                        Body::Vtable(vt) => {
                            if view.active_rc.contains(&vt.concrete) {
                                disq.rc.insert(vt.concrete);
                            }
                            let p = types.peeled(vt.concrete);
                            if view.active_rc.contains(&p) {
                                disq.rc.insert(p);
                            }
                            if let Some(&owner) = view.discovery.guard_to_cell.get(&vt.concrete) {
                                if view.active_cell.contains(&owner) {
                                    disq.cell.insert(owner);
                                }
                            }
                            if let Some(&owner) =
                                view.discovery.guard_result_to_cell.get(&vt.concrete)
                            {
                                if view.active_cell.contains(&owner) {
                                    disq.cell.insert(owner);
                                }
                            }
                            let method_ok = |s: &str| {
                                let Some(t) = audit_cx.reachable.get(s) else {
                                    return false;
                                };
                                outcome.bodies.contains_key(t)
                                    || outcome.ssa_bodies.contains_key(t)
                                    || view
                                        .discovery
                                        .supported_rc_items
                                        .get(t)
                                        .is_some_and(|i| view.active_rc.contains(&i.rc_ty))
                                    || view
                                        .discovery
                                        .supported_cell_items
                                        .get(t)
                                        .is_some_and(|i| view.active_cell.contains(&i.cell_ty))
                                    || funcs.get(t).is_some_and(Result::is_ok)
                            };
                            let all_ok =
                                vt.drop_in_place.as_ref().is_none_or(|d| {
                                    interns.str(d.link_name).is_some_and(method_ok)
                                }) && vt.methods.iter().all(|m| match m {
                                    VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => true,
                                    VtableMethod::Method(r) => {
                                        interns.str(r.link_name).is_some_and(method_ok)
                                    }
                                });
                            if !all_ok {
                                type_memo.collect_mentioned_targets(
                                    types,
                                    vt.concrete,
                                    view,
                                    &mut disq,
                                );
                            }
                        }
                        Body::Function(fn_body) => {
                            for &ty in fn_body
                                .signature
                                .arguments
                                .iter()
                                .chain(std::iter::once(&fn_body.signature.result))
                                .chain(fn_body.locals.iter().map(|l| &l.ty))
                            {
                                type_memo.collect_mentioned_targets(types, ty, view, &mut disq);
                            }
                        }
                    }
                }
                if audit_cx.explain && disq.cell.len() > b_item {
                    eprintln!("[rc_cell.disq] non-func item {name} kind={:?}", item.kind);
                }
                continue;
            }
        };
        if audit_cx.explain && disq.cell.len() > b_item {
            eprintln!("[rc_cell.disq] exported/root item {name}");
        }

        let (item_crate_name, item_path) =
            crate::lower::semantic_ops::item_origin_info(item, interns);
        let is_alloc_std_op = matches!(
            item.jir.body_ref().and_then(|b| b.semantic()),
            Some(BodySemantic::Standard(
                StandardOperation::BoxNew
                    | StandardOperation::TypedAlloc
                    | StandardOperation::TypedRealloc
                    | StandardOperation::TypedDealloc
            ))
        );
        let alloc_non_zeroed = (is_alloc_std_op
            || item_crate_name == "alloc"
            || item_path.starts_with("alloc::")
            || item_path.starts_with("<alloc::"))
            && !func_calls_zeroed_alloc(func, interns);

        RcCellAuditor::new(
            audit_cx,
            name.as_str(),
            alloc_non_zeroed,
            func,
            interns,
            &mut type_memo,
            &mut disq,
        )
        .run();
    }

    disq
}

fn commit_rc_candidates(
    discovery: &Discovery,
    final_reachable: &BTreeSet<JsName>,
    outcome: &mut ReprOutcome,
) {
    let mut rc_items_by_ty: BTreeMap<TypeId, Vec<(JsName, RcOpKind)>> = BTreeMap::new();
    for name in final_reachable {
        if let Some(info) = discovery.supported_rc_items.get(name) {
            rc_items_by_ty
                .entry(info.rc_ty)
                .or_default()
                .push((name.clone(), info.op));
        }
    }
    for (&rc_ty, cand) in &discovery.rc_candidates {
        let items_for_ty = rc_items_by_ty.get(&rc_ty);
        let subject = format!(
            "{}#{:016x}",
            if cand.is_arc { "Arc" } else { "Rc" },
            rc_ty.0 as u64
        );
        let alternatives = vec!["baseline".to_owned(), "rcfree".to_owned()];
        match cand.state {
            PlanState::Active => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let mut touched_set = BTreeSet::new();
                for (name, op) in items_list {
                    let body = build_rc_native_body(cand, *op);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    if let Some(std_op) = op.as_std_op() {
                        let (payload_indirect, payload_zst) = match cand.payload_kind {
                            RcPayloadKind::Sized { indirect, zst } => (indirect, zst),
                            RcPayloadKind::Slice { .. } | RcPayloadKind::Str => (false, false),
                        };
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect,
                                payload_zst,
                                rc_payload: Some(cand.payload_kind),
                                rc_direct: cand.rc_direct,
                                guard_direct: false,
                                lock_ok_repr: None,
                            },
                        );
                    }
                    if matches!(op, RcOpKind::Drop | RcOpKind::DropGlue) {
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                outcome.committed_native_types.insert(rc_ty);
                outcome.committed_rc_cell_types.insert(rc_ty);
                outcome.committed_rcfree_types.insert(rc_ty);
                outcome.block.committed += 1;
                outcome.block.decisions.push(ReprDecision::committed(
                    subject,
                    "rcfree",
                    "rcfree",
                    alternatives,
                    touched_set,
                ));
            }
            PlanState::Declined(reason) => {
                let items_set: BTreeSet<JsName> = items_for_ty
                    .into_iter()
                    .flatten()
                    .map(|(n, _)| n.clone())
                    .collect();
                outcome.block.decisions.push(ReprDecision::declined(
                    subject,
                    "rcfree",
                    reason.to_owned(),
                    alternatives,
                    items_set,
                ));
            }
        }
    }
}

fn commit_cell_candidates(
    discovery: &Discovery,
    final_reachable: &BTreeSet<JsName>,
    final_cell_drop_noop: &BTreeSet<TypeId>,
    outcome: &mut ReprOutcome,
) {
    let mut cell_items_by_ty: BTreeMap<TypeId, Vec<(JsName, SupportedCellItem)>> = BTreeMap::new();
    for name in final_reachable {
        if let Some(&info) = discovery.supported_cell_items.get(name) {
            cell_items_by_ty
                .entry(info.cell_ty)
                .or_default()
                .push((name.clone(), info));
        }
    }
    for (&cell_ty, cand) in &discovery.cell_candidates {
        let items_for_ty = cell_items_by_ty.get(&cell_ty);
        let subject = format!("{}#{:016x}", cand.kind.label(), cell_ty.0 as u64);
        let alternatives = vec!["baseline".to_owned(), "cell_form".to_owned()];
        match cand.state {
            PlanState::Active => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let drop_is_noop = final_cell_drop_noop.contains(&cell_ty);
                let mut touched_set = BTreeSet::new();
                for (name, info) in items_list {
                    let body = build_cell_native_body(cand, *info, drop_is_noop);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    if let Some(std_op) = info.std_op {
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect: cand.payload_layout.indirect,
                                payload_zst: cand.payload_layout.zst,
                                rc_payload: None,
                                rc_direct: false,
                                guard_direct: info.guard_direct,
                                lock_ok_repr: info.lock_ok_repr,
                            },
                        );
                    }
                    if matches!(
                        info.op,
                        CellOpKind::GuardDropGlue | CellOpKind::GuardResultDropGlue
                    ) || (info.op == CellOpKind::DropGlue && drop_is_noop)
                    {
                        outcome.noop_drop_glues.insert(name.clone());
                    }
                }
                outcome.committed_native_types.insert(cell_ty);
                outcome.committed_rc_cell_types.insert(cell_ty);
                for &g_ty in &cand.guard_tys {
                    outcome.committed_native_types.insert(g_ty);
                    outcome.committed_rc_cell_types.insert(g_ty);
                }
                outcome.block.committed += 1;
                outcome.block.decisions.push(ReprDecision::committed(
                    subject,
                    "cell_form",
                    "cell_form",
                    alternatives,
                    touched_set,
                ));
            }
            PlanState::Declined(reason) => {
                let items_set: BTreeSet<JsName> = items_for_ty
                    .into_iter()
                    .flatten()
                    .map(|(n, _)| n.clone())
                    .collect();
                outcome.block.decisions.push(ReprDecision::declined(
                    subject,
                    "cell_form",
                    reason.to_owned(),
                    alternatives,
                    items_set,
                ));
            }
        }
    }
}

/// Runs the joint `cell_form` + `rcfree` whole-type planner and commits surviving `Rc`/`Arc` and
/// `RefCell`/`Mutex`/`RwLock` replacements directly into `outcome`.
pub(crate) fn plan_and_commit<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    cx: &ReprCx<'_>,
    default_allocator: bool,
    outcome: &mut ReprOutcome,
) {
    if !cx.opts.is_optimized() || rc_cell_disabled() {
        return;
    }

    let mut discovery = discover_candidates(
        table,
        live,
        cx,
        default_allocator,
        &outcome.bodies,
        &outcome.ssa_bodies,
    );
    if discovery.rc_candidates.is_empty() && discovery.cell_candidates.is_empty() {
        return;
    }

    // Joint monotone fixpoint over `rc_candidates` and `cell_candidates`.
    let (final_reachable, final_cell_drop_noop) = loop {
        let active_rc: BTreeSet<TypeId> = discovery
            .rc_candidates
            .iter()
            .filter_map(|(&ty, c)| c.state.is_active().then_some(ty))
            .collect();
        let active_cell: BTreeSet<TypeId> = discovery
            .cell_candidates
            .iter()
            .filter_map(|(&ty, c)| c.state.is_active().then_some(ty))
            .collect();

        if active_rc.is_empty() && active_cell.is_empty() {
            break (BTreeSet::new(), BTreeSet::new());
        }

        // 1. Coinductive payload drop-free check for active `Rc`/`Arc` and cell drop elision.
        let (cell_drop_is_noop, mut demoted) = screen_drop_freeness(
            table,
            &mut discovery,
            &active_rc,
            &outcome.committed_native_types,
            default_allocator,
            cx.heap,
        );
        if demoted {
            continue;
        }

        let view = ActivePlanView {
            discovery: &discovery,
            active_rc: &active_rc,
            active_cell: &active_cell,
        };
        let reach_cx = ReachabilityCx {
            table,
            funcs,
            live,
            cx,
            existing_bodies: &outcome.bodies,
            existing_ssa_bodies: &outcome.ssa_bodies,
            view,
            cell_drop_is_noop: &cell_drop_is_noop,
        };

        // 2. Reachability excluding active `Rc`/cell bodies and committed `outcome.bodies` / `ssa_bodies`.
        let reachable = reach_cx.reachable_excluding_active();

        // 3. Closed-world vtable index + interprocedural call-effect summary (only needed when at
        //    least one cell is active).
        let (vtable_idx, effects) = if active_cell.is_empty() {
            (CellVtableIndex::default(), CallEffects::default())
        } else {
            let vtable_idx = reach_cx.build_vtable_index(&reachable);
            let effects = reach_cx.compute_call_effects(&reachable, default_allocator, &vtable_idx);
            (vtable_idx, effects)
        };

        // 4. Audit every reachable item.
        let audit_cx = RcCellAuditCx {
            default_allocator,
            table,
            reachable: &reachable,
            heap: cx.heap,
            view,
            effects: &effects,
            vtable_idx: &vtable_idx,
            explain: crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr),
        };
        let disq = audit_reachable_iteration(&audit_cx, funcs, outcome);

        for ty in disq.rc {
            if let Some(cand) = discovery.rc_candidates.get_mut(&ty) {
                if cand.state.is_active() {
                    cand.state = PlanState::Declined(
                        "legality.rc-observed Rc/Arc observed by unsupported op, cast, or escape",
                    );
                    demoted = true;
                }
            }
        }
        for ty in disq.cell {
            if let Some(cand) = discovery.cell_candidates.get_mut(&ty) {
                if cand.state.is_active() {
                    cand.state = PlanState::Declined(
                        "legality.cell-overlap cell observed by unsupported op, escaping guard, overlapping lock, or unwind poison",
                    );
                    demoted = true;
                }
            }
        }

        if !demoted {
            break (reachable, cell_drop_is_noop);
        }
    };

    commit_rc_candidates(&discovery, &final_reachable, outcome);
    commit_cell_candidates(&discovery, &final_reachable, &final_cell_drop_noop, outcome);
}
