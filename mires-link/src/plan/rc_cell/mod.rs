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
//!    `into_raw`, `from_raw`, `as_ptr`, unsizing, casts, or host boundaries; `ptr_eq` is allowed
//!    only for sized payloads with guaranteed unique per-allocation JS object/slot identity). Replaces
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
use mires_object::jir::semantic::{
    Body, BodySemantic, DefinitionId, ItemId, StandardOperation, VtableMethod,
};
use mires_object::jir::types::TypeId;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::link::compile::ReprDecision;
use crate::lower::js::ast_util::{call_rt, TypedArrayKind};
use crate::plan::native_types::{NativeBody, ReprCx, ReprOutcome};
use mires_runtime::rt_helper::ShimHelper;

use self::audit::{
    audit_const_tree, func_calls_zeroed_alloc, ActivePlanView, AuditDisqualifications, CallEffects,
    CellFnPtrIndex, CellVtableIndex, RcCellAuditCx, RcCellAuditor, RcCellTypeMemo, ReachabilityCx,
};
pub(crate) use self::audit::{func_returns_never, live_blocks_with_const_switches};
use self::discover::{
    discover_candidates, dyn_ty_is_noop_drop, payload_is_drop_free_with_dyn,
    rc_ty_from_committed_std_op, Discovery,
};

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

/// Exact JS encoding of `Option<&mut T>` returned by `Rc::get_mut` / `Arc::get_mut` under
/// `rc_counted` (`GcBox1`), matching `plan::enum_repr`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RcOptionRepr {
    /// `None` is `null`, `Some(r)` is bare `r`.
    NullNiche,
    /// `None` is module sentinel `$sn`, `Some(r)` is bare `r`.
    SentinelNiche { sentinel: String },
    /// Tagged object with integer discriminants (`none_tag` / `some_tag`).
    IntTag {
        none_tag: u32,
        some_tag: u32,
        key_is_underscore: bool,
    },
    /// Tagged object with string discriminants (`"None"` / `"Some"`).
    Tag { key_is_underscore: bool },
}

impl RcOptionRepr {
    pub(crate) fn wrap_some(&self, val: jsast::Expr) -> jsast::Expr {
        match self {
            Self::NullNiche | Self::SentinelNiche { .. } => val,
            Self::IntTag {
                some_tag,
                key_is_underscore,
                ..
            } => jsast::object_of(vec![
                ("TAG", jsast::num(f64::from(*some_tag))),
                (if *key_is_underscore { "_0" } else { "0" }, val),
            ]),
            Self::Tag { key_is_underscore } => jsast::object_of(vec![
                ("TAG", jsast::string("Some")),
                (if *key_is_underscore { "_0" } else { "0" }, val),
            ]),
        }
    }

    pub(crate) fn none_expr(&self) -> jsast::Expr {
        match self {
            Self::NullNiche => jsast::null(),
            Self::SentinelNiche { sentinel } => jsast::id(sentinel.clone()),
            Self::IntTag { none_tag, .. } => {
                jsast::object_of(vec![("TAG", jsast::num(f64::from(*none_tag)))])
            }
            Self::Tag { .. } => jsast::object_of(vec![("TAG", jsast::string("None"))]),
        }
    }
}

/// Exact JS encoding of `Result<T, Rc<T>>` / `Result<T, Arc<T>>` returned by `Rc::try_unwrap` /
/// `Arc::try_unwrap` under `rc_counted` (`GcBox1`), matching `plan::enum_repr`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RcResultRepr {
    /// `Ok(())` (ZST) is `null`, `Err(rc)` is bare `rc`.
    NullNicheOkNone,
    /// `Ok(())` (ZST) is module sentinel `$sn`, `Err(rc)` is bare `rc`.
    SentinelNicheOkNone { sentinel: String },
    /// `Ok(v)` is bare `v`, `Err(rc)` is `new $er(rc)`.
    ErrBox { ctor: String },
    /// Tagged object with integer discriminants `0` (`Ok`) / `1` (`Err`).
    IntTag {
        ok_zst: bool,
        ok_key_is_underscore: bool,
        err_key_is_underscore: bool,
    },
    /// Tagged object with string discriminants `"Ok"` / `"Err"`.
    Tag {
        ok_zst: bool,
        ok_key_is_underscore: bool,
        err_key_is_underscore: bool,
    },
}

impl RcResultRepr {
    pub(crate) fn wrap_ok(&self, val: jsast::Expr) -> jsast::Expr {
        match self {
            Self::NullNicheOkNone => jsast::null(),
            Self::SentinelNicheOkNone { sentinel } => jsast::id(sentinel.clone()),
            Self::ErrBox { .. } => val,
            Self::IntTag { ok_zst: true, .. } => jsast::object_of(vec![("TAG", jsast::num(0))]),
            Self::IntTag {
                ok_zst: false,
                ok_key_is_underscore,
                ..
            } => jsast::object_of(vec![
                ("TAG", jsast::num(0)),
                (if *ok_key_is_underscore { "_0" } else { "0" }, val),
            ]),
            Self::Tag { ok_zst: true, .. } => jsast::object_of(vec![("TAG", jsast::string("Ok"))]),
            Self::Tag {
                ok_zst: false,
                ok_key_is_underscore,
                ..
            } => jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                (if *ok_key_is_underscore { "_0" } else { "0" }, val),
            ]),
        }
    }

    pub(crate) fn wrap_err(&self, rc: jsast::Expr) -> jsast::Expr {
        match self {
            Self::NullNicheOkNone | Self::SentinelNicheOkNone { .. } => rc,
            Self::ErrBox { ctor } => jsast::new(jsast::id(ctor.clone()), vec![rc]),
            Self::IntTag {
                err_key_is_underscore,
                ..
            } => jsast::object_of(vec![
                ("TAG", jsast::num(1)),
                (if *err_key_is_underscore { "_0" } else { "0" }, rc),
            ]),
            Self::Tag {
                err_key_is_underscore,
                ..
            } => jsast::object_of(vec![
                ("TAG", jsast::string("Err")),
                (if *err_key_is_underscore { "_0" } else { "0" }, rc),
            ]),
        }
    }
}

/// How `Rc::make_mut` / `Arc::make_mut` clones the payload `T` when `$rc !== 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RcMakeMutClone {
    /// Unpeeled primitive scalar (`bool`, `char`, integer, float): pure value copy (`c.v`).
    CopyScalar,
    /// Direct call to `<T as Clone>::clone(&T) -> T` extracted from `make_mut`'s original body.
    Call(JsName),
}

/// Operation-specific lowering metadata for a committed `rc_counted` (`GcBox1`) operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RcCountedDetail {
    /// `New`, `Clone`, `Deref`, `FromBox`, `SameAlloc`, `PtrEq`, `StrongCount`.
    Basic,
    /// `Drop` / `DropGlue`: optional payload drop glue when `T` is not drop-free.
    Drop { elem_drop_glue: Option<JsName> },
    /// `GetMut`: exact `Option<&mut T>` encoding.
    GetMut { option_repr: RcOptionRepr },
    /// `MakeMut`: payload clone strategy plus optional old-payload drop glue (for re-entrant
    /// `T::clone` dropping all other `Rc` handles during clone).
    MakeMut {
        clone_mode: RcMakeMutClone,
        elem_drop_glue: Option<JsName>,
    },
    /// `TryUnwrap`: exact `Result<T, Rc<T>>` encoding.
    TryUnwrap { result_repr: RcResultRepr },
}

/// Payload representation kind for a committed `rcfree` or `rc_counted` (`GcBox1`) `Rc<T>` / `Arc<T>`.
#[derive(Clone, Debug, Eq, PartialEq)]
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
    /// Single-cell GC-managed refcount for sized `T`: `{ $rc: 1, v: payload }` when
    /// `!intrusive`, or `{ $rc: 1, ...fields }` directly on eligible indirect `Struct`/`Enum`
    /// payloads when `intrusive`.
    Counted {
        indirect: bool,
        zst: bool,
        intrusive: bool,
        detail: RcCountedDetail,
    },
}

impl RcPayloadKind {
    /// Returns `true` strictly for zero-refcount `rcfree` carriers (never `rc_counted`).
    #[inline]
    pub(crate) const fn is_rcfree(&self) -> bool {
        matches!(self, Self::Sized { .. } | Self::Slice { .. } | Self::Str)
    }
}

/// Direct call-site inline lowering metadata for a committed `rcfree`, `rc_counted`, or `cell_form` item.
#[derive(Clone, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public inline-lowering metadata struct constructed and read by lower/"
)]
pub struct RcCellInlineOp {
    pub op: StandardOperation,
    pub payload_indirect: bool,
    pub payload_zst: bool,
    /// Structured payload kind for `rcfree` / `rc_counted` `Rc<T>` / `Arc<T>` operations (`None` for cell ops).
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
    PtrEq,
    AsPtr,
    StrongCount,
    WeakCount,
    GetMut,
    MakeMut,
    TryUnwrap,
}

impl RcOpKind {
    fn as_std_op(self) -> Option<StandardOperation> {
        match self {
            Self::New => Some(StandardOperation::RcNew),
            Self::Clone => Some(StandardOperation::RcClone),
            Self::Deref | Self::AsPtr => Some(StandardOperation::RcDeref),
            Self::Drop => Some(StandardOperation::RcDrop),
            Self::FromVec => Some(StandardOperation::RcFromVec),
            Self::FromSliceCopy => Some(StandardOperation::RcFromSliceCopy),
            Self::FromBox => Some(StandardOperation::RcFromBox),
            Self::FromStr => Some(StandardOperation::RcFromStr),
            Self::FromString => Some(StandardOperation::RcFromString),
            Self::SameAlloc => Some(StandardOperation::RcSameAlloc),
            Self::PtrEq => Some(StandardOperation::RcPtrEq),
            Self::StrongCount => Some(StandardOperation::RcStrongCount),
            Self::GetMut => Some(StandardOperation::RcGetMut),
            Self::MakeMut => Some(StandardOperation::RcMakeMut),
            Self::TryUnwrap => Some(StandardOperation::RcTryUnwrap),
            Self::DropGlue | Self::WeakCount => None,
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SupportedRcItem {
    pub(super) rc_ty: TypeId,
    pub(super) op: RcOpKind,
    pub(super) option_repr: Option<RcOptionRepr>,
    pub(super) result_repr: Option<RcResultRepr>,
    pub(super) make_mut_clone: Option<RcMakeMutClone>,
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
pub(super) enum RcTier {
    /// Zero-refcount GC-managed carrier (`rcfree`).
    Free,
    /// Single-cell GC-managed refcount (`GcBox1` / `rc_counted`: `{ $rc: 1, v: payload }`).
    Counted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RcPlanState {
    Active(RcTier),
    Declined(&'static str),
}

impl RcPlanState {
    #[inline]
    pub(super) const fn is_active(self) -> bool {
        matches!(self, Self::Active(_))
    }

    #[inline]
    pub(super) const fn tier(self) -> Option<RcTier> {
        match self {
            Self::Active(tier) => Some(tier),
            Self::Declined(_) => None,
        }
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RcIntrusiveMode {
    Eligible,
    Disqualified,
}

impl RcIntrusiveMode {
    pub(super) const fn from_bool(eligible: bool) -> Self {
        if eligible {
            Self::Eligible
        } else {
            Self::Disqualified
        }
    }

    pub(super) const fn is_eligible(self) -> bool {
        matches!(self, Self::Eligible)
    }
}

#[derive(Clone, Debug)]
pub(super) struct RcCandidate {
    pub(super) is_arc: bool,
    pub(super) rc_direct: bool,
    pub(super) payload_ty: TypeId,
    pub(super) payload_kind: RcPayloadKind,
    /// Present iff `payload_ty` (peeled) is a CHA-verified drop-free `TypeKind::Dynamic`
    /// principal trait eligible strictly for `RcTier::Free` (`rcfree`).
    pub(super) dyn_principal: Option<DefinitionId>,
    pub(super) payload_needs_drop: bool,
    pub(super) elem_drop_glue: Option<JsName>,
    /// Whether this `Rc<T>` / `Arc<T>` may store `$rc` directly on the indirect `Struct`/`Enum`
    /// payload object when committing to `RcTier::Counted` (cleared by incompatible ops such as
    /// `TryUnwrap` or `FromBox`).
    pub(super) intrusive: RcIntrusiveMode,
    pub(super) state: RcPlanState,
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

#[expect(
    clippy::too_many_arguments,
    reason = "takes distinct JS temp identifier names and declaration mode for inline vs standalone slice-copy lowering"
)]
pub(crate) fn build_rc_slice_copy_stmts(
    src: jsast::Expr,
    elem_ta: Option<TypedArrayKind>,
    l_name: &str,
    dst_name: &str,
    sb_name: &str,
    so_name: &str,
    i_name: &str,
    declare_vars: bool,
) -> (Vec<jsast::Stmt>, jsast::Expr) {
    let l_id = jsast::id(l_name);
    let dst_id = jsast::id(dst_name);
    let sb_id = jsast::id(sb_name);
    let so_id = jsast::id(so_name);
    let i_id = jsast::id(i_name);
    let bind_const = |name: &str, rhs: jsast::Expr| {
        if declare_vars {
            jsast::const_(name, rhs)
        } else {
            jsast::assign_stmt(jsast::AssignTarget::ident(name.to_owned()), rhs)
        }
    };
    let bind_let = |name: &str, rhs: jsast::Expr| {
        if declare_vars {
            jsast::let_(name, rhs)
        } else {
            jsast::assign_stmt(jsast::AssignTarget::ident(name.to_owned()), rhs)
        }
    };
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
    let mut stmts = Vec::with_capacity(3);
    stmts.push(bind_const(l_name, ptr::slot_len(src.clone())));
    if declare_vars {
        stmts.push(jsast::let_uninit(dst_name));
    }
    stmts.push(jsast::if_else(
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
                bind_const(sb_name, ptr::slot_buf(src.clone())),
                bind_const(so_name, ptr::slot_off(src)),
                bind_let(i_name, jsast::num(0)),
                copy_loop,
            ],
        )],
    ));
    let slice_target = ptr::fat_slice(dst_id, jsast::num(0), l_id);
    (stmts, slice_target)
}

pub(crate) fn build_rc_same_alloc_expr(
    payload_kind: &RcPayloadKind,
    ta: jsast::Expr,
    tb: jsast::Expr,
) -> jsast::Expr {
    let direct_eq = jsast::binary(jsast::BinOp::StrictEq, ta.clone(), tb.clone());
    match payload_kind {
        RcPayloadKind::Str
        | RcPayloadKind::Sized { indirect: true, .. }
        | RcPayloadKind::Counted { .. }
        | RcPayloadKind::Slice {
            elem_utf16_str: true,
            ..
        } => direct_eq,
        // Non-ZST, non-UTF-16 `rcfree` fat slices (`{ $b, $o, $l }`):
        // - Empty slices (`$l === 0`) may share `_nv_ea` as `$b`, so they compare equal ONLY on
        //   identical wrapper reference (`ta === tb`: cloned empty `Rc::from(vec![])` is `true`,
        //   while two distinct empty `Rc::from(vec![])` allocations are `false`).
        // - Non-empty slices (`$l > 0`) own a unique backing JS array `$b` per allocation
        //   (`FromVec`, `FromSliceCopy`, or `Rc<[T; N]> -> Rc<[T]>` with `N >= 1`), so comparing
        //   `ta.$l > 0 && ta.$b === tb.$b && ta.$o === tb.$o && ta.$l === tb.$l` keeps separately
        //   coerced clones of the same `Rc<[T; N]>` equal while keeping distinct allocations
        //   unequal.
        RcPayloadKind::Slice {
            elem_zst: false,
            elem_utf16_str: false,
            ..
        } => jsast::binary(
            jsast::BinOp::Or,
            direct_eq,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::Gt, ptr::slot_len(ta.clone()), jsast::num(0)),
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
        ),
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

pub(crate) fn rc_counted_ref_to_v(
    indirect: bool,
    intrusive: bool,
    cell: jsast::Expr,
) -> jsast::Expr {
    if intrusive {
        cell
    } else if indirect {
        jsast::member(cell, "v")
    } else {
        ptr::slot(cell, jsast::string("v"))
    }
}

pub(crate) fn rc_counted_dec_expr(cell: jsast::Expr) -> jsast::Expr {
    jsast::assign(
        jsast::AssignTarget::member(cell.clone(), "$rc"),
        jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(jsast::BinOp::Sub, jsast::member(cell, "$rc"), jsast::num(1)),
            jsast::num(0),
        ),
    )
}

pub(crate) fn rc_counted_inc_expr(cell: jsast::Expr) -> jsast::Expr {
    jsast::assign(
        jsast::AssignTarget::member(cell.clone(), "$rc"),
        jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(jsast::BinOp::Add, jsast::member(cell, "$rc"), jsast::num(1)),
            jsast::num(0),
        ),
    )
}

fn unwrap_rc_ref_expr(rc_direct: bool, arg: jsast::Expr) -> jsast::Expr {
    if rc_direct {
        jsast::index(ptr::slot_buf(arg.clone()), ptr::slot_off(arg))
    } else {
        jsast::member(arg, "ptr")
    }
}

fn build_rc_counted_native_body(
    cand: &RcCandidate,
    info: &SupportedRcItem,
    drop_is_noop: bool,
) -> NativeBody {
    let RcPayloadKind::Sized { indirect, zst } = cand.payload_kind else {
        unreachable!("invariant: rc_counted requires sized payload");
    };
    let intrusive = cand.intrusive.is_eligible() && indirect && !zst;
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    let elem_glue = (!drop_is_noop).then(|| {
        cand.elem_drop_glue
            .as_ref()
            .expect("invariant: non-noop rc_counted drop must have elem_drop_glue")
    });
    match info.op {
        RcOpKind::New => {
            if intrusive {
                return NativeBody {
                    parameters: vec![p0],
                    statements: vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(arg0.clone(), "$rc"),
                            jsast::num(1),
                        ),
                        jsast::ret(wrap_rc_target(cand.rc_direct, arg0)),
                    ],
                };
            }
            let val = if zst { jsast::undefined() } else { arg0 };
            let cell = jsast::object_of(vec![("$rc", jsast::num(1)), ("v", val)]);
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, cell))],
            }
        }
        RcOpKind::FromBox => {
            debug_assert!(
                !intrusive,
                "invariant: FromBox disqualifies intrusive rc_counted"
            );
            let val = if zst {
                jsast::undefined()
            } else {
                ptr::slot_element(arg0)
            };
            let cell = jsast::object_of(vec![("$rc", jsast::num(1)), ("v", val)]);
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(wrap_rc_target(cand.rc_direct, cell))],
            }
        }
        RcOpKind::Clone => {
            let c_id = jsast::id("$c");
            NativeBody {
                parameters: vec![p0],
                statements: vec![
                    jsast::const_("$c", unwrap_rc_ref_expr(cand.rc_direct, arg0)),
                    jsast::expr_stmt(rc_counted_inc_expr(c_id.clone())),
                    jsast::ret(wrap_rc_target(cand.rc_direct, c_id)),
                ],
            }
        }
        RcOpKind::Deref => {
            let c_expr = unwrap_rc_ref_expr(cand.rc_direct, arg0);
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(rc_counted_ref_to_v(indirect, intrusive, c_expr))],
            }
        }
        RcOpKind::Drop | RcOpKind::DropGlue => {
            let c_id = jsast::id("$c");
            let mut stmts = vec![jsast::const_(
                "$c",
                unwrap_rc_ref_expr(cand.rc_direct, arg0),
            )];
            if let Some(glue) = elem_glue {
                stmts.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        rc_counted_dec_expr(c_id.clone()),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(glue.as_str()),
                        vec![rc_counted_ref_to_v(indirect, intrusive, c_id)],
                    ))],
                ));
            } else {
                stmts.push(jsast::expr_stmt(rc_counted_dec_expr(c_id)));
            }
            stmts.push(jsast::ret_void());
            NativeBody {
                parameters: vec![p0],
                statements: stmts,
            }
        }
        RcOpKind::SameAlloc | RcOpKind::PtrEq => {
            let p1 = "$native1".to_owned();
            let arg1 = jsast::id("$native1");
            let ca = unwrap_rc_ref_expr(cand.rc_direct, arg0);
            let cb = unwrap_rc_ref_expr(cand.rc_direct, arg1);
            NativeBody {
                parameters: vec![p0, p1],
                statements: vec![jsast::ret(jsast::binary(jsast::BinOp::StrictEq, ca, cb))],
            }
        }
        RcOpKind::StrongCount => {
            let c_expr = unwrap_rc_ref_expr(cand.rc_direct, arg0);
            NativeBody {
                parameters: vec![p0],
                statements: vec![jsast::ret(jsast::member(c_expr, "$rc"))],
            }
        }
        RcOpKind::WeakCount => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(jsast::num(0))],
        },
        RcOpKind::GetMut => {
            let option_repr = info
                .option_repr
                .as_ref()
                .expect("invariant: rc_counted GetMut must have option_repr");
            let c_id = jsast::id("$c");
            NativeBody {
                parameters: vec![p0],
                statements: vec![
                    jsast::const_("$c", unwrap_rc_ref_expr(cand.rc_direct, arg0)),
                    jsast::ret(jsast::cond(
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::member(c_id.clone(), "$rc"),
                            jsast::num(1),
                        ),
                        option_repr.wrap_some(rc_counted_ref_to_v(indirect, intrusive, c_id)),
                        option_repr.none_expr(),
                    )),
                ],
            }
        }
        RcOpKind::MakeMut => build_rc_counted_make_mut_body(
            cand,
            info.make_mut_clone
                .as_ref()
                .expect("invariant: rc_counted MakeMut must have make_mut_clone"),
            elem_glue,
        ),
        RcOpKind::TryUnwrap => {
            debug_assert!(
                !intrusive,
                "invariant: TryUnwrap disqualifies intrusive rc_counted"
            );
            let result_repr = info
                .result_repr
                .as_ref()
                .expect("invariant: rc_counted TryUnwrap must have result_repr");
            let c_id = jsast::id("$c");
            let ok_val = if zst {
                jsast::undefined()
            } else {
                jsast::member(c_id.clone(), "v")
            };
            let mut stmts = Vec::new();
            if cand.rc_direct {
                stmts.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(arg0.clone(), "$rc"),
                        jsast::num(1),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(arg0.clone(), "$rc"),
                            jsast::num(0),
                        ),
                        jsast::ret(result_repr.wrap_ok(if zst {
                            jsast::undefined()
                        } else {
                            jsast::member(arg0.clone(), "v")
                        })),
                    ],
                ));
                stmts.push(jsast::ret(result_repr.wrap_err(arg0)));
            } else {
                stmts.push(jsast::const_("$c", jsast::member(arg0.clone(), "ptr")));
                stmts.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(c_id.clone(), "$rc"),
                        jsast::num(1),
                    ),
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::member(c_id, "$rc"), jsast::num(0)),
                        jsast::ret(result_repr.wrap_ok(ok_val)),
                    ],
                ));
                stmts.push(jsast::ret(result_repr.wrap_err(arg0)));
            }
            NativeBody {
                parameters: vec![p0],
                statements: stmts,
            }
        }
        RcOpKind::FromVec
        | RcOpKind::FromSliceCopy
        | RcOpKind::FromStr
        | RcOpKind::FromString
        | RcOpKind::AsPtr => {
            unreachable!("invariant: rcfree-only Rc op cannot commit as rc_counted")
        }
    }
}

fn build_rc_counted_make_mut_body(
    cand: &RcCandidate,
    clone_mode: &RcMakeMutClone,
    elem_glue: Option<&JsName>,
) -> NativeBody {
    let RcPayloadKind::Sized { indirect, zst } = cand.payload_kind else {
        unreachable!("invariant: rc_counted requires sized payload");
    };
    let intrusive = cand.intrusive.is_eligible() && indirect && !zst;
    let rc_direct = cand.rc_direct;
    let p0 = "$native0".to_owned();
    let arg0 = jsast::id("$native0");
    let c_id = jsast::id("$c");
    let nc_id = jsast::id("$nc");
    let mut slow_stmts = Vec::new();
    // Clone payload FIRST before mutating `$c.$rc` or `*r` so unwinding during `T::clone`
    // leaves the original `Rc<T>` and its refcount completely intact.
    let cloned_val = match clone_mode {
        RcMakeMutClone::CopyScalar => {
            debug_assert!(
                !intrusive,
                "invariant: CopyScalar clone_mode requires non-intrusive scalar payload"
            );
            jsast::member(c_id.clone(), "v")
        }
        RcMakeMutClone::Call(clone_fn) => {
            let call = jsast::call(
                jsast::id(clone_fn.as_str()),
                vec![rc_counted_ref_to_v(indirect, intrusive, c_id.clone())],
            );
            if zst {
                slow_stmts.push(jsast::expr_stmt(call));
                jsast::undefined()
            } else if intrusive {
                slow_stmts.push(jsast::const_("$nc", call));
                nc_id.clone()
            } else {
                slow_stmts.push(jsast::const_("$cl", call));
                jsast::id("$cl")
            }
        }
    };
    if intrusive {
        slow_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(nc_id.clone(), "$rc"),
            jsast::num(1),
        ));
    } else {
        slow_stmts.push(jsast::const_(
            "$nc",
            jsast::object_of(vec![("$rc", jsast::num(1)), ("v", cloned_val)]),
        ));
    }
    let write_target = if rc_direct {
        jsast::AssignTarget::Index(
            Box::new(ptr::slot_buf(arg0.clone())),
            Box::new(ptr::slot_off(arg0.clone())),
        )
    } else {
        jsast::AssignTarget::member(arg0.clone(), "ptr")
    };
    slow_stmts.push(jsast::assign_stmt(write_target, nc_id.clone()));
    // Decrement old cell AFTER installing `$nc` into `*r`. If `T::clone` dropped all other
    // handles to `$c`, `$c.$rc` reaches 0 here and old payload drop glue runs cleanly.
    if let Some(glue) = elem_glue {
        slow_stmts.push(jsast::if_(
            jsast::binary(
                jsast::BinOp::StrictEq,
                rc_counted_dec_expr(c_id.clone()),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(glue.as_str()),
                vec![rc_counted_ref_to_v(indirect, intrusive, c_id.clone())],
            ))],
        ));
    } else {
        slow_stmts.push(jsast::expr_stmt(rc_counted_dec_expr(c_id.clone())));
    }
    slow_stmts.push(jsast::ret(rc_counted_ref_to_v(indirect, intrusive, nc_id)));
    NativeBody {
        parameters: vec![p0],
        statements: vec![
            jsast::const_("$c", unwrap_rc_ref_expr(rc_direct, arg0)),
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictNe,
                    jsast::member(c_id.clone(), "$rc"),
                    jsast::num(1),
                ),
                slow_stmts,
            ),
            jsast::ret(rc_counted_ref_to_v(indirect, intrusive, c_id)),
        ],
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
        RcOpKind::Deref | RcOpKind::AsPtr => NativeBody {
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
            let (mut stmts, target) = build_rc_slice_copy_stmts(
                arg0, elem_ta, "$rl", "$rdst", "$rsb", "$rso", "$ri", true,
            );
            stmts.push(jsast::ret(wrap_rc_target(cand.rc_direct, target)));
            NativeBody {
                parameters: vec![p0],
                statements: stmts,
            }
        }
        RcOpKind::FromBox => {
            let target = match cand.payload_kind {
                RcPayloadKind::Slice { .. } => arg0,
                // `plan::rc_cell` runs before `HostStrRegion`, so the standalone `NativeBody`
                // fails closed to `Bytes` (`__rt.bstr_of`). Direct 1-arg calls in `HostUtf16`
                // functions lower inline via `__rt.fstr_out` (`lower/js/call/mod.rs`), while
                // `host_str_region.rs` forces `Bytes` whenever this `NativeBody` is indirectly
                // reachable (fn ptr, vtable, export/root).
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
                RcPayloadKind::Counted { .. } => {
                    unreachable!("invariant: rc_counted must use build_rc_counted_native_body")
                }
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
        RcOpKind::SameAlloc | RcOpKind::PtrEq => {
            let p1 = "$native1".to_owned();
            let arg1 = jsast::id("$native1");
            let ta_expr = unwrap_rc_ref_expr(cand.rc_direct, arg0);
            let tb_expr = unwrap_rc_ref_expr(cand.rc_direct, arg1);
            let stmts = match cand.payload_kind {
                RcPayloadKind::Str
                | RcPayloadKind::Sized { indirect: true, .. }
                | RcPayloadKind::Counted { .. }
                | RcPayloadKind::Slice {
                    elem_utf16_str: true,
                    ..
                } => {
                    vec![jsast::ret(build_rc_same_alloc_expr(
                        &cand.payload_kind,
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
                        &cand.payload_kind,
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
        RcOpKind::WeakCount => NativeBody {
            parameters: vec![p0],
            statements: vec![jsast::ret(jsast::num(0))],
        },
        RcOpKind::StrongCount | RcOpKind::GetMut | RcOpKind::MakeMut | RcOpKind::TryUnwrap => {
            unreachable!("invariant: counted-only Rc op must use build_rc_counted_native_body")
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
    active_rcfree: &BTreeSet<TypeId>,
    committed_native_types: &BTreeSet<TypeId>,
    default_allocator: bool,
    heap: &crate::analysis::heap::HeapPlan,
) -> (BTreeSet<TypeId>, BTreeSet<TypeId>, bool) {
    let mut demoted = false;
    let mut rc_counted_drop_is_noop: BTreeSet<TypeId> = BTreeSet::new();
    let mut cell_drop_is_noop: BTreeSet<TypeId> = BTreeSet::new();
    for (&rc_ty, cand) in &mut discovery.rc_candidates {
        let Some(tier) = cand.state.tier() else {
            continue;
        };
        let sample_types = discovery
            .supported_rc_items
            .iter()
            .filter(|(_, info)| info.rc_ty == rc_ty)
            .filter_map(|(n, _)| table.get(n)?.jir.interns())
            .find(|interns| interns.types.get(cand.payload_ty).is_some());
        let Some(interns) = sample_types else {
            cand.state = RcPlanState::Declined("legality.missing-jir missing Rc payload type");
            demoted = true;
            continue;
        };
        let is_drop_free = if cand.dyn_principal.is_some() {
            dyn_ty_is_noop_drop(
                &interns.types,
                cand.payload_ty,
                heap,
                &discovery.local_noop_drop_dyn,
            )
        } else {
            !cand.payload_needs_drop
                || payload_is_drop_free_with_dyn(
                    &interns.types,
                    cand.payload_ty,
                    active_rcfree,
                    committed_native_types,
                    default_allocator,
                    heap,
                    &discovery.local_noop_drop_dyn,
                    &discovery.local_count_observed_rc,
                )
        };
        match tier {
            RcTier::Free => {
                if !is_drop_free {
                    let has_free_only_op = discovery
                        .supported_rc_items
                        .values()
                        .any(|i| i.rc_ty == rc_ty && i.op == RcOpKind::AsPtr);
                    let can_demote_counted = !has_free_only_op
                        && cand.dyn_principal.is_none()
                        && matches!(
                            cand.payload_kind,
                            RcPayloadKind::Sized { indirect, zst } if !(indirect && zst)
                        )
                        && cand.elem_drop_glue.is_some();
                    if can_demote_counted {
                        cand.state = RcPlanState::Active(RcTier::Counted);
                    } else {
                        cand.state = RcPlanState::Declined(
                            "legality.observable-drop Rc payload has observable Drop",
                        );
                    }
                    demoted = true;
                }
            }
            RcTier::Counted => {
                if is_drop_free {
                    rc_counted_drop_is_noop.insert(rc_ty);
                } else if cand.elem_drop_glue.is_none() {
                    cand.state =
                        RcPlanState::Declined("legality.drop-glue missing Rc payload drop glue");
                    demoted = true;
                }
            }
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
            if payload_is_drop_free_with_dyn(
                &interns.types,
                cand.payload_ty,
                active_rcfree,
                committed_native_types,
                default_allocator,
                heap,
                &discovery.local_noop_drop_dyn,
                &discovery.local_count_observed_rc,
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
    (rc_counted_drop_is_noop, cell_drop_is_noop, demoted)
}

#[expect(
    clippy::too_many_lines,
    reason = "audits every reachable item (functions, statics, vtables) plus fail-closed checks on Rc<str>::ptr_eq and Rc::as_ptr"
)]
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
        let is_opaque_bodyless = || {
            !matches!(
                item.kind,
                crate::item::ItemKind::Alloc
                    | crate::item::ItemKind::Const
                    | crate::item::ItemKind::Import
            ) && !(item.kind == crate::item::ItemKind::Fn
                && crate::link::compile::is_weak_getrandom_fallback(item))
                && !matches!(
                    item.synthesized,
                    Some(mires_object::item::SynthesizedItem::AllocShim { .. })
                )
        };
        let Some(interns) = item.jir.interns() else {
            if !outcome.bodies.contains_key(name)
                && !outcome.ssa_bodies.contains_key(name)
                && is_opaque_bodyless()
            {
                // Un-decoded (`SummaryOnly` / `Encoded`) reachable item with no interns:
                // fail closed rather than silently trusting an unaudited body.
                disq.rc.extend(view.active_rc.iter().copied());
                disq.cell.extend(view.active_cell.iter().copied());
            }
            continue;
        };
        let types = &interns.types;
        let b_item = disq.cell.len();

        if item.linkage.is_exported() || item.linkage.is_root() {
            if view.discovery.rc_str_ptr_eq_items.contains(name)
                || view.discovery.rc_as_ptr_items.contains(name)
            {
                if let Some(info) = view.discovery.supported_rc_items.get(name) {
                    if view.active_rc.contains(&info.rc_ty) {
                        disq.rc.insert(info.rc_ty);
                    }
                }
            }
            if let Some(body) = item.jir.body_ref() {
                if let Some(sig) = body.fn_signature() {
                    for &ty in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
                        type_memo.collect_exported_sig_targets(types, ty, view, &mut disq);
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
                                true,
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
                            if let Some(&(owner, _)) =
                                view.discovery.guard_option_to_cell.get(&vt.concrete)
                            {
                                if view.active_cell.contains(&owner) {
                                    disq.cell.insert(owner);
                                }
                            }
                            if let Some(&(owner, _)) =
                                view.discovery.guard_ref_option_to_cell.get(&vt.concrete)
                            {
                                if view.active_cell.contains(&owner) {
                                    disq.cell.insert(owner);
                                }
                            }
                            if let Some(&owner) =
                                view.discovery.guard_both_result_to_cell.get(&vt.concrete)
                            {
                                if view.active_cell.contains(&owner) {
                                    disq.cell.insert(owner);
                                }
                            }
                            if let Some(&owners) =
                                view.discovery.guard_mixed_result_to_cell.get(&vt.concrete)
                            {
                                for owner in owners.into_iter().flatten() {
                                    if view.active_cell.contains(&owner) {
                                        disq.cell.insert(owner);
                                    }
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
                                        if let Some(s) = interns.str(r.link_name) {
                                            if view.discovery.rc_str_ptr_eq_items.contains(s)
                                                || view.discovery.rc_as_ptr_items.contains(s)
                                            {
                                                if let Some(info) =
                                                    view.discovery.supported_rc_items.get(s)
                                                {
                                                    if view.active_rc.contains(&info.rc_ty) {
                                                        disq.rc.insert(info.rc_ty);
                                                    }
                                                }
                                            }
                                            method_ok(s)
                                        } else {
                                            false
                                        }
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
                } else if is_opaque_bodyless() {
                    // Un-decoded (`SummaryOnly` / `Encoded`) or unbuilt `EvictedFn` reachable
                    // item: fail closed rather than assuming it never touches active Rc/Cell.
                    disq.rc.extend(view.active_rc.iter().copied());
                    disq.cell.extend(view.active_cell.iter().copied());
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

    // Fail closed for any reachable `Rc<str>::ptr_eq` / `Arc<str>::ptr_eq` item that either:
    // (a) is referenced by a reachable non-audited item (e.g. opaque fallback/JS body/static/vtable),
    //     or
    // (b) was never observed at a verified `PartialEq` shortcut call site in an audited SSA body.
    if !view.discovery.rc_str_ptr_eq_items.is_empty() {
        for name in audit_cx.reachable {
            let Some(item) = audit_cx.table.get(name) else {
                continue;
            };
            let is_active_rc_item = view
                .discovery
                .supported_rc_items
                .get(name)
                .is_some_and(|info| view.active_rc.contains(&info.rc_ty));
            if !is_active_rc_item && !audit_cx.audited_ssa_fns.contains(name) {
                for r in &item.refs {
                    if view.discovery.rc_str_ptr_eq_items.contains(r) {
                        if let Some(info) = view.discovery.supported_rc_items.get(r) {
                            if view.active_rc.contains(&info.rc_ty) {
                                disq.rc.insert(info.rc_ty);
                            }
                        }
                    }
                }
            }
        }
        for peq_name in &view.discovery.rc_str_ptr_eq_items {
            if audit_cx.reachable.contains(peq_name)
                && !disq.verified_rc_str_ptr_eq_items.contains(peq_name)
            {
                if let Some(info) = view.discovery.supported_rc_items.get(peq_name) {
                    if view.active_rc.contains(&info.rc_ty) {
                        disq.rc.insert(info.rc_ty);
                    }
                }
            }
        }
    }

    // Fail closed for any reachable `Rc::as_ptr` / `Arc::as_ptr` item referenced by a reachable
    // non-audited item (e.g. opaque fallback/JS body/static/vtable) or never observed at a
    // verified identity-only call site.
    if !view.discovery.rc_as_ptr_items.is_empty() {
        for name in audit_cx.reachable {
            let Some(item) = audit_cx.table.get(name) else {
                continue;
            };
            let is_active_rc_item = view
                .discovery
                .supported_rc_items
                .get(name)
                .is_some_and(|info| view.active_rc.contains(&info.rc_ty));
            if !is_active_rc_item && !audit_cx.audited_ssa_fns.contains(name) {
                for r in &item.refs {
                    if view.discovery.rc_as_ptr_items.contains(r) {
                        if let Some(info) = view.discovery.supported_rc_items.get(r) {
                            if view.active_rc.contains(&info.rc_ty) {
                                disq.rc.insert(info.rc_ty);
                            }
                        }
                    }
                }
            }
        }
        for ap_name in &view.discovery.rc_as_ptr_items {
            if audit_cx.reachable.contains(ap_name)
                && !disq.verified_rc_as_ptr_items.contains(ap_name)
            {
                if let Some(info) = view.discovery.supported_rc_items.get(ap_name) {
                    if view.active_rc.contains(&info.rc_ty) {
                        disq.rc.insert(info.rc_ty);
                    }
                }
            }
        }
    }

    // Fail closed for any reachable `Rc::weak_count` / `Arc::weak_count` (`RcOpKind::WeakCount`)
    // when a `Weak` handle sharing the same allocation could be constructed anywhere in `reachable`.
    for name in audit_cx.reachable {
        if let Some(info) = view.discovery.supported_rc_items.get(name) {
            if info.op == RcOpKind::WeakCount && view.active_rc.contains(&info.rc_ty) {
                let constructed = audit_cx
                    .table
                    .get(name)
                    .and_then(|it| it.jir.interns())
                    .is_none_or(|interns| {
                        audit_cx.constructed_weaks.is_weak_constructed(
                            &interns.types,
                            info.rc_ty,
                            audit_cx.heap.std_crate_ids(),
                        )
                    });
                if constructed {
                    disq.rc.insert(info.rc_ty);
                }
            }
        }
    }

    disq
}

fn commit_rc_candidates(
    discovery: &Discovery,
    final_reachable: &BTreeSet<JsName>,
    final_rc_counted_drop_noop: &BTreeSet<TypeId>,
    outcome: &mut ReprOutcome,
) {
    let mut reachable_rc_tys: BTreeSet<TypeId> = BTreeSet::new();
    for name in final_reachable {
        if let Some(info) = discovery.supported_rc_items.get(name) {
            if info.op != RcOpKind::WeakCount {
                reachable_rc_tys.insert(info.rc_ty);
            }
        }
    }
    // Once an `rc_ty` commits to `rcfree` or `rc_counted`, commit EVERY discovered
    // `supported_rc_items` entry for `rc_ty` (not just the `final_reachable` subset) so no hook
    // or forwarding wrapper exposed later (e.g. via `SpecFromIterNested`/`Map::fold` or Phase O
    // inlining) can fall through to an unreplaced baseline `RcInner` body.
    let mut rc_items_by_ty: BTreeMap<TypeId, Vec<(JsName, &SupportedRcItem)>> = BTreeMap::new();
    for (name, info) in &discovery.supported_rc_items {
        if reachable_rc_tys.contains(&info.rc_ty) {
            rc_items_by_ty
                .entry(info.rc_ty)
                .or_default()
                .push((name.clone(), info));
        }
    }
    for (&rc_ty, cand) in &discovery.rc_candidates {
        let items_for_ty = rc_items_by_ty.get(&rc_ty);
        let subject = format!(
            "{}#{:016x}",
            if cand.is_arc { "Arc" } else { "Rc" },
            rc_ty.0 as u64
        );
        let alternatives = vec![
            "baseline".to_owned(),
            "rcfree".to_owned(),
            "rc_counted".to_owned(),
        ];
        match cand.state {
            RcPlanState::Active(RcTier::Free) => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let mut touched_set = BTreeSet::new();
                for (name, info) in items_list {
                    let body = build_rc_native_body(cand, info.op);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    let inline_std_op = info.op.as_std_op().or_else(|| {
                        (info.op == RcOpKind::DropGlue).then_some(StandardOperation::RcDrop)
                    });
                    if let Some(std_op) = inline_std_op {
                        let (payload_indirect, payload_zst) = match cand.payload_kind {
                            RcPayloadKind::Sized { indirect, zst } => (indirect, zst),
                            RcPayloadKind::Slice { .. }
                            | RcPayloadKind::Str
                            | RcPayloadKind::Counted { .. } => (false, false),
                        };
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect,
                                payload_zst,
                                rc_payload: Some(cand.payload_kind.clone()),
                                rc_direct: cand.rc_direct,
                                guard_direct: false,
                                lock_ok_repr: None,
                            },
                        );
                    }
                    if matches!(info.op, RcOpKind::Drop | RcOpKind::DropGlue) {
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
            RcPlanState::Active(RcTier::Counted) => {
                let Some(items_list) = items_for_ty.filter(|v| !v.is_empty()) else {
                    continue;
                };
                let RcPayloadKind::Sized { indirect, zst } = cand.payload_kind else {
                    unreachable!("invariant: rc_counted requires sized payload");
                };
                let intrusive = cand.intrusive.is_eligible() && indirect && !zst;
                let drop_is_noop = final_rc_counted_drop_noop.contains(&rc_ty);
                let elem_drop_glue = (!drop_is_noop).then(|| {
                    cand.elem_drop_glue
                        .clone()
                        .expect("invariant: non-noop rc_counted drop must have elem_drop_glue")
                });
                let mut touched_set = BTreeSet::new();
                for (name, info) in items_list {
                    let body = build_rc_counted_native_body(cand, info, drop_is_noop);
                    outcome.bodies.insert(name.clone(), body);
                    outcome.touched.insert(name.clone());
                    touched_set.insert(name.clone());
                    let inline_std_op = info.op.as_std_op().or_else(|| {
                        (info.op == RcOpKind::DropGlue).then_some(StandardOperation::RcDrop)
                    });
                    if let Some(std_op) = inline_std_op {
                        let detail = match info.op {
                            RcOpKind::Drop | RcOpKind::DropGlue => RcCountedDetail::Drop {
                                elem_drop_glue: elem_drop_glue.clone(),
                            },
                            RcOpKind::GetMut => RcCountedDetail::GetMut {
                                option_repr: info
                                    .option_repr
                                    .clone()
                                    .expect("invariant: GetMut has option_repr"),
                            },
                            RcOpKind::MakeMut => RcCountedDetail::MakeMut {
                                clone_mode: info
                                    .make_mut_clone
                                    .clone()
                                    .expect("invariant: MakeMut has make_mut_clone"),
                                elem_drop_glue: elem_drop_glue.clone(),
                            },
                            RcOpKind::TryUnwrap => RcCountedDetail::TryUnwrap {
                                result_repr: info
                                    .result_repr
                                    .clone()
                                    .expect("invariant: TryUnwrap has result_repr"),
                            },
                            RcOpKind::New
                            | RcOpKind::Clone
                            | RcOpKind::Deref
                            | RcOpKind::FromBox
                            | RcOpKind::SameAlloc
                            | RcOpKind::PtrEq
                            | RcOpKind::StrongCount
                            | RcOpKind::WeakCount => RcCountedDetail::Basic,
                            RcOpKind::FromVec
                            | RcOpKind::FromSliceCopy
                            | RcOpKind::FromStr
                            | RcOpKind::FromString
                            | RcOpKind::AsPtr => {
                                unreachable!("invariant: unsized/free-only Rc op cannot commit as rc_counted")
                            }
                        };
                        outcome.rc_cell_ops.insert(
                            name.clone(),
                            RcCellInlineOp {
                                op: std_op,
                                payload_indirect: indirect,
                                payload_zst: zst,
                                rc_payload: Some(RcPayloadKind::Counted {
                                    indirect,
                                    zst,
                                    intrusive,
                                    detail,
                                }),
                                rc_direct: cand.rc_direct,
                                guard_direct: false,
                                lock_ok_repr: None,
                            },
                        );
                    }
                }
                // `rc_counted` types MUST NOT enter `committed_rcfree_types` or `noop_drop_glues`
                // because refcount decrements and payload destructors remain observable.
                outcome.committed_native_types.insert(rc_ty);
                outcome.committed_rc_cell_types.insert(rc_ty);
                outcome.committed_rc_counted_types.insert(rc_ty);
                outcome.block.committed += 1;
                outcome.block.decisions.push(ReprDecision::committed(
                    subject,
                    "rc_counted",
                    "rc_counted",
                    alternatives,
                    touched_set,
                ));
            }
            RcPlanState::Declined(reason) => {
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

/// Returns `true` when unpeeled `ty` (`Rc<T, Global>` or `Arc<T, Global>`) is committed strictly
/// to zero-refcount `rcfree` (never `rc_counted`) in `rc_cell_ops`.
pub(crate) fn is_rcfree_committed_ty(
    rc_cell_ops: Option<&BTreeMap<JsName, RcCellInlineOp>>,
    items: &crate::lower::js::host::ItemIndex,
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
) -> bool {
    let Some(rc_cell_ops) = rc_cell_ops else {
        return false;
    };
    if rc_cell_ops.is_empty() || !crate::analysis::heap::is_global_rc_or_arc_ty(table, ty) {
        return false;
    }
    for entry in items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if !inline
            .rc_payload
            .as_ref()
            .is_some_and(RcPayloadKind::is_rcfree)
        {
            continue;
        }
        if rc_ty_from_committed_std_op(inline.op, &entry.arguments, entry.result, table) == Some(ty)
        {
            return true;
        }
    }
    false
}

/// Returns `true` when unpeeled `ty` (`Rc<T, Global>` or `Arc<T, Global>`) is committed to
/// `plan::rc_cell` (`rcfree` or `rc_counted`) in `rc_cell_ops`, taking precedence over universal
/// `NativeRc` lowering.
pub(crate) fn is_rc_cell_committed_ty(
    rc_cell_ops: Option<&BTreeMap<JsName, RcCellInlineOp>>,
    items: &crate::lower::js::host::ItemIndex,
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
) -> bool {
    let Some(rc_cell_ops) = rc_cell_ops else {
        return false;
    };
    if rc_cell_ops.is_empty() || !crate::analysis::heap::is_global_rc_or_arc_ty(table, ty) {
        return false;
    }
    for entry in items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if inline.rc_payload.is_none() {
            continue;
        }
        if rc_ty_from_committed_std_op(inline.op, &entry.arguments, entry.result, table) == Some(ty)
        {
            return true;
        }
    }
    false
}

/// Runs the joint `cell_form` + `rcfree` whole-type planner and commits surviving `Rc`/`Arc` and
/// `RefCell`/`Mutex`/`RwLock` replacements directly into `outcome`.
#[expect(
    clippy::too_many_lines,
    reason = "joint rcfree/rc_counted/cell_form monotone fixpoint orchestration and commitment"
)]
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
        funcs,
        live,
        cx,
        default_allocator,
        &outcome.bodies,
        &outcome.ssa_bodies,
    );
    if discovery.rc_candidates.is_empty() && discovery.cell_candidates.is_empty() {
        return;
    }

    // Build deterministic unique `ItemId -> JsName` index over `live` items so `HostBox::with_ref` /
    // `with_mut` closure targets resolve statically (`None` marks ambiguity and fails closed).
    let mut item_id_to_name: BTreeMap<ItemId, Option<JsName>> = BTreeMap::new();
    for name in live {
        if let Some(id) = table
            .get(name)
            .and_then(|it| it.jir.body_ref())
            .map(|b| b.item())
        {
            item_id_to_name
                .entry(id)
                .and_modify(|slot| {
                    if slot.as_ref() != Some(name) {
                        *slot = None;
                    }
                })
                .or_insert_with(|| Some(name.clone()));
        }
    }

    // Joint monotone fixpoint over `rc_candidates` (`Free` -> `Counted` -> `Declined`) and
    // `cell_candidates` (`Active` -> `Declined`).
    let (final_reachable, final_rc_counted_drop_noop, final_cell_drop_noop) = loop {
        let active_rcfree: BTreeSet<TypeId> = discovery
            .rc_candidates
            .iter()
            .filter_map(|(&ty, c)| (c.state.tier() == Some(RcTier::Free)).then_some(ty))
            .collect();
        let active_rc_counted: BTreeSet<TypeId> = discovery
            .rc_candidates
            .iter()
            .filter_map(|(&ty, c)| (c.state.tier() == Some(RcTier::Counted)).then_some(ty))
            .collect();
        let active_rc: BTreeSet<TypeId> = active_rcfree
            .iter()
            .chain(active_rc_counted.iter())
            .copied()
            .collect();
        let active_cell: BTreeSet<TypeId> = discovery
            .cell_candidates
            .iter()
            .filter_map(|(&ty, c)| c.state.is_active().then_some(ty))
            .collect();

        if active_rc.is_empty() && active_cell.is_empty() {
            break (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        }

        // 0. Coinductively re-solve local drop-free `dyn Trait` principals/types against the
        //    current `active_rcfree` and `committed_native_types` sets (monotonically shrinking).
        discovery.local_noop_drop_dyn = discovery.local_noop_drop_dyn_graph.solve(
            table,
            &active_rcfree,
            &outcome.committed_native_types,
            default_allocator,
            cx.heap,
            &discovery.local_count_observed_rc,
        );

        // 1. Coinductive payload drop-free check for active `Rc`/`Arc` and cell drop elision.
        let (rc_counted_drop_is_noop, cell_drop_is_noop, mut demoted) = screen_drop_freeness(
            table,
            &mut discovery,
            &active_rcfree,
            &outcome.committed_native_types,
            default_allocator,
            cx.heap,
        );
        if demoted {
            continue;
        }

        // 2. Reachability excluding active `Rc`/cell bodies and committed `outcome.bodies` / `ssa_bodies`.
        let reachable = {
            let view = ActivePlanView {
                discovery: &discovery,
                active_rc: &active_rc,
                active_rc_counted: &active_rc_counted,
                active_cell: &active_cell,
            };
            let reach_cx = ReachabilityCx {
                table,
                funcs,
                live,
                cx,
                default_allocator,
                active_rcfree: &active_rcfree,
                committed_native_types: &outcome.committed_native_types,
                existing_bodies: &outcome.bodies,
                existing_ssa_bodies: &outcome.ssa_bodies,
                item_id_to_name: &item_id_to_name,
                view,
                rc_counted_drop_is_noop: &rc_counted_drop_is_noop,
                cell_drop_is_noop: &cell_drop_is_noop,
            };
            reach_cx.reachable_excluding_active()
        };

        // Any active `Rc` candidate with zero reachable `SupportedRcItem`s will not commit ops
        // into `rc_cell_ops` (which would break `is_rcfree_committed_ty` for coercions targeting
        // it). Decline it now so coupled `Rc<Concrete> -> Rc<dyn Trait>` coercions stay aligned.
        let mut reachable_rc_tys: BTreeSet<TypeId> = BTreeSet::new();
        for name in &reachable {
            if let Some(info) = discovery.supported_rc_items.get(name) {
                if info.op != RcOpKind::WeakCount {
                    reachable_rc_tys.insert(info.rc_ty);
                }
            }
        }
        let mut pruned_empty_rc = false;
        for (&rc_ty, cand) in &mut discovery.rc_candidates {
            if cand.state.is_active() && !reachable_rc_tys.contains(&rc_ty) {
                cand.state =
                    RcPlanState::Declined("legality.rc-no-reachable-ops no reachable Rc/Arc ops");
                pruned_empty_rc = true;
            }
        }
        if pruned_empty_rc {
            continue;
        }

        let view = ActivePlanView {
            discovery: &discovery,
            active_rc: &active_rc,
            active_rc_counted: &active_rc_counted,
            active_cell: &active_cell,
        };
        let reach_cx = ReachabilityCx {
            table,
            funcs,
            live,
            cx,
            default_allocator,
            active_rcfree: &active_rcfree,
            committed_native_types: &outcome.committed_native_types,
            existing_bodies: &outcome.bodies,
            existing_ssa_bodies: &outcome.ssa_bodies,
            item_id_to_name: &item_id_to_name,
            view,
            rc_counted_drop_is_noop: &rc_counted_drop_is_noop,
            cell_drop_is_noop: &cell_drop_is_noop,
        };

        // 3. Closed-world vtable + fn-ptr indices and interprocedural call-effect summary (only
        //    needed when at least one cell is active).
        let has_custom_panic_hook = reach_cx.program_has_custom_panic_hook(&reachable);
        let has_unwinding_panic =
            !active_cell.is_empty() && reach_cx.program_has_unwinding_panic(has_custom_panic_hook);
        let (vtable_idx, fn_ptr_idx, effects) = if active_cell.is_empty() {
            (
                CellVtableIndex::default(),
                CellFnPtrIndex::default(),
                CallEffects::default(),
            )
        } else {
            let vtable_idx = reach_cx.build_vtable_index(&reachable, has_custom_panic_hook);
            let fn_ptr_idx = reach_cx.build_fn_ptr_index(&reachable, has_custom_panic_hook);
            let effects = reach_cx.compute_call_effects(
                &reachable,
                default_allocator,
                &vtable_idx,
                &fn_ptr_idx,
                has_custom_panic_hook,
                has_unwinding_panic,
            );
            (vtable_idx, fn_ptr_idx, effects)
        };

        // 4. Collect the set of reachable items whose SSA body will be audited in this iteration
        //    (used to verify concrete `Placeholder` formatters such as `<Rc<T> as Display>::fmt`),
        //    then audit every reachable item.
        let audited_ssa_fns: BTreeSet<JsName> = reachable
            .iter()
            .filter(|name| {
                let Some(item) = table.get(*name) else {
                    return false;
                };
                if item.jir.interns().is_none()
                    || discovery
                        .supported_rc_items
                        .get(*name)
                        .is_some_and(|info| active_rc.contains(&info.rc_ty))
                    || discovery
                        .supported_cell_items
                        .get(*name)
                        .is_some_and(|info| active_cell.contains(&info.cell_ty))
                    || outcome.bodies.contains_key(*name)
                    || crate::analysis::heap::is_dead_native_hook_item(cx.heap, item)
                    || crate::analysis::heap::native_vec_drop_glue_elem(cx.heap, item).is_some()
                {
                    return false;
                }
                outcome.ssa_bodies.contains_key(*name)
                    || funcs.get(*name).is_some_and(Result::is_ok)
            })
            .cloned()
            .collect();
        let constructed_weaks = discover::compute_constructed_weaks(
            &reachable,
            Some((&active_rc, &discovery.supported_rc_items)),
            /* ignore_ephemeral_ptr_eq */ false,
            table,
            funcs,
            &outcome.bodies,
            &outcome.ssa_bodies,
            cx.heap,
            cx.heap.std_crate_ids(),
            default_allocator,
        );
        let audit_cx = RcCellAuditCx {
            default_allocator,
            table,
            reachable: &reachable,
            audited_ssa_fns: &audited_ssa_fns,
            active_rcfree: &active_rcfree,
            committed_native_types: &outcome.committed_native_types,
            committed_map_bodies: &outcome.bodies,
            committed_map_proofs: &outcome.committed_map_proofs,
            heap: cx.heap,
            drop_glue: cx.drop_glue,
            item_id_to_name: &item_id_to_name,
            has_custom_panic_hook,
            view,
            rc_counted_drop_is_noop: &rc_counted_drop_is_noop,
            constructed_weaks: &constructed_weaks,
            effects: &effects,
            vtable_idx: &vtable_idx,
            fn_ptr_idx: &fn_ptr_idx,
            explain: crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr),
        };
        let disq = audit_reachable_iteration(&audit_cx, funcs, outcome);

        for ty in disq.rc {
            if let Some(cand) = discovery.rc_candidates.get_mut(&ty) {
                if cand.state.is_active() {
                    cand.state = RcPlanState::Declined(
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
            break (reachable, rc_counted_drop_is_noop, cell_drop_is_noop);
        }
    };

    commit_rc_candidates(
        &discovery,
        &final_reachable,
        &final_rc_counted_drop_noop,
        outcome,
    );
    if crate::env::knob_enabled(crate::env::EnvKnob::ExplainRepr) {
        let mut free_n = 0usize;
        let mut counted_n = 0usize;
        let mut declined_n = 0usize;
        for (&ty, c) in &discovery.rc_candidates {
            match c.state {
                RcPlanState::Active(RcTier::Free) => free_n += 1,
                RcPlanState::Active(RcTier::Counted) => counted_n += 1,
                RcPlanState::Declined(reason) => {
                    declined_n += 1;
                    eprintln!("[rc_cell.rc] declined rc#{:016x}: {reason}", ty.0 as u64);
                }
            }
        }
        eprintln!(
            "[rc_cell] summary: rcfree={free_n} rc_counted={counted_n} rc_declined={declined_n}"
        );
    }
    commit_cell_candidates(&discovery, &final_reachable, &final_cell_drop_noop, outcome);
}
