//! Direct GC'd JS object box lowering (`mires.host.box*` markers for `mires::HostBox<T>`).

use std::collections::BTreeSet;
use std::fmt;

use crate::item::JsName;
use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, PtrProp};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::semantic::{CallSemantic, DefinitionId, HostPayload, ItemId, TypeId};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, RepresentationCandidate, SpecializedEnumRepr,
    TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use super::{decline, value, JsCx, Res};

/// Typed namespace prefixes encoded inside `WholeProgramPlans::readonly_callees` for
/// `HostBox`-specific interprocedural facts (`SharedSafe`, `MutSafe`, `NoopDropGlue`,
/// `IdentityMarshal`). Every prefix starts with `#hb:`, which is not a valid JS identifier
/// and therefore can never match `Expr::Ident` lookups in `loop_opt` or `post_opt`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBoxStreamlineKey {
    /// Callee has no transitive `BoxMut`/`BoxTake`/`BoxDrop`/`box_replace` or opaque call
    /// (safe to streamline `HostIntrinsic::BoxRef`, skipping `$b += 1 / -= 1` and `try/catch`).
    SharedSafe,
    /// Callee has no transitive `HostBox` borrow/take/drop/val/alive or opaque call
    /// (safe to streamline `HostIntrinsic::BoxMut`, skipping `$b = -1 / = 0` and `try/catch`).
    MutSafe,
    /// Drop glue proven to execute zero observable effects, unwinds, or aborts (safe to omit
    /// `FinalizationRegistry` registration and post-borrow drop calls).
    NoopDropGlue,
    /// `BodySemantic::JsMarshalFromJs` intrinsic proven to lower to `function ($p0) { return $p0; }`.
    IdentityMarshal,
}

impl HostBoxStreamlineKey {
    const ROOT_PREFIX: &'static str = "#hb:";
    const SHARED_PREFIX: &'static str = "#hb:ref:";
    const MUT_PREFIX: &'static str = "#hb:mut:";
    const NOOP_DROP_PREFIX: &'static str = "#hb:nd:";
    const IDENTITY_MARSHAL_PREFIX: &'static str = "#hb:id:";

    const fn prefix(self) -> &'static str {
        match self {
            Self::SharedSafe => Self::SHARED_PREFIX,
            Self::MutSafe => Self::MUT_PREFIX,
            Self::NoopDropGlue => Self::NOOP_DROP_PREFIX,
            Self::IdentityMarshal => Self::IDENTITY_MARSHAL_PREFIX,
        }
    }

    #[must_use]
    pub(crate) fn encode(self, callee: &str) -> JsName {
        let prefix = self.prefix();
        let mut out = String::with_capacity(prefix.len() + callee.len());
        out.push_str(prefix);
        out.push_str(callee);
        JsName::new(out)
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_any_encoded(set: &BTreeSet<JsName>) -> bool {
        // ASCII `#` (35) sorts strictly before all valid JS identifiers (`$`, `A..Z`, `_`, `a..z`).
        set.first()
            .is_some_and(|first| first.as_str().starts_with(Self::ROOT_PREFIX))
    }

    #[must_use]
    pub(crate) fn contains(self, set: &BTreeSet<JsName>, callee: &str) -> bool {
        if !Self::has_any_encoded(set) {
            return false;
        }
        set.contains(self.encode(callee).as_str())
    }

    /// Extracts the underlying callee link name if `entry` is any encoded [`Self`] key.
    #[must_use]
    pub(crate) fn decode_callee(entry: &str) -> Option<&str> {
        entry
            .strip_prefix(Self::SHARED_PREFIX)
            .or_else(|| entry.strip_prefix(Self::MUT_PREFIX))
            .or_else(|| entry.strip_prefix(Self::NOOP_DROP_PREFIX))
            .or_else(|| entry.strip_prefix(Self::IDENTITY_MARSHAL_PREFIX))
    }
}

/// Mutability of a `HostBox` borrow marker (`mires.host.boxref` vs `mires.host.boxmut`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BoxBorrowKind {
    Shared,
    Mutable,
}

impl BoxBorrowKind {
    const fn intrinsic(self) -> HostIntrinsic {
        match self {
            Self::Shared => HostIntrinsic::BoxRef,
            Self::Mutable => HostIntrinsic::BoxMut,
        }
    }

    const fn shim_helper(self) -> ShimHelper {
        match self {
            Self::Shared => ShimHelper::BoxRef,
            Self::Mutable => ShimHelper::BoxMut,
        }
    }
}

impl fmt::Display for BoxBorrowKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.intrinsic(), f)
    }
}

/// Typed subset of [`HostIntrinsic`] handled by `host_box`.
///
/// Parsing at the module boundary via [`TryFrom<HostIntrinsic>`] guarantees that inner lowering
/// matches exhaustively with no wildcard fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBoxOp {
    BoxNew,
    Borrow(BoxBorrowKind),
    BoxVal,
    BoxTake,
    BoxDrop,
    BoxAlive,
    RawToJs,
    RawFromJs,
    OpaqueToJs,
    OpaqueFromJs,
}

impl HostBoxOp {
    const fn intrinsic(self) -> HostIntrinsic {
        match self {
            Self::BoxNew => HostIntrinsic::BoxNew,
            Self::Borrow(kind) => kind.intrinsic(),
            Self::BoxVal => HostIntrinsic::BoxVal,
            Self::BoxTake => HostIntrinsic::BoxTake,
            Self::BoxDrop => HostIntrinsic::BoxDrop,
            Self::BoxAlive => HostIntrinsic::BoxAlive,
            Self::RawToJs => HostIntrinsic::RawToJs,
            Self::RawFromJs => HostIntrinsic::RawFromJs,
            Self::OpaqueToJs => HostIntrinsic::OpaqueToJs,
            Self::OpaqueFromJs => HostIntrinsic::OpaqueFromJs,
        }
    }
}

impl TryFrom<HostIntrinsic> for HostBoxOp {
    type Error = HostIntrinsic;

    fn try_from(intrinsic: HostIntrinsic) -> Result<Self, Self::Error> {
        match intrinsic {
            HostIntrinsic::BoxNew => Ok(Self::BoxNew),
            HostIntrinsic::BoxRef => Ok(Self::Borrow(BoxBorrowKind::Shared)),
            HostIntrinsic::BoxMut => Ok(Self::Borrow(BoxBorrowKind::Mutable)),
            HostIntrinsic::BoxVal => Ok(Self::BoxVal),
            HostIntrinsic::BoxTake => Ok(Self::BoxTake),
            HostIntrinsic::BoxDrop => Ok(Self::BoxDrop),
            HostIntrinsic::BoxAlive => Ok(Self::BoxAlive),
            HostIntrinsic::RawToJs => Ok(Self::RawToJs),
            HostIntrinsic::RawFromJs => Ok(Self::RawFromJs),
            HostIntrinsic::OpaqueToJs => Ok(Self::OpaqueToJs),
            HostIntrinsic::OpaqueFromJs => Ok(Self::OpaqueFromJs),
            other => Err(other),
        }
    }
}

/// Whether `marker` (stripped of `mires.host.`) is handled by this module.
#[cfg(test)]
fn is_marker(marker: &str) -> bool {
    HostIntrinsic::from_host_marker(marker).is_some_and(HostIntrinsic::is_host_box)
}

/// Synthetic `HostPayload::Marker::def` tags shared between `opt::react_memo::unbox_scalar` and
/// `lower::js::host_box` for conditionally-unboxed `HostBox<T>` representations (`String`,
/// `Option<String>`, `Rc<T>`/`Arc<T>`, `Option<Rc<T>>`/`Option<Arc<T>>`).
///
/// Every tag lives inside `react_memo`'s synthetic `DefinitionId` prefix (`0x4d45_4d4f_0000_0000`)
/// so `FlatFields` preserves struct flattening across `RawToJs`/`RawFromJs` transfers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UnboxBoxMarker {
    /// `BoxNew(String)` -> `s.s` when `native_string_enabled`, else `__rt.box_new`.
    NativeStringNew,
    /// `BoxVal(HostBox<String>)` -> `{ s: c, cap: c.length }` when `native_string_enabled`.
    NativeStringVal,
    /// `BoxRef(HostBox<String>)` -> `{ s: c, cap: c.length }` when `native_string_enabled`, else `__rt.box_val`.
    NativeStringRef,
    /// `BoxNew(Option<String>)` (`NullNiche`) -> `o === null ? null : o.s` when `native_string_enabled`, else `__rt.box_new`.
    OptionNativeStringNew,
    /// `BoxVal(HostBox<Option<String>>)` (`NullNiche`) -> `c === null ? null : { s: c, cap: c.length }` when `native_string_enabled`.
    OptionNativeStringVal,
    /// `BoxRef(HostBox<Option<String>>)` (`NullNiche`) -> `c === null ? null : { s: c, cap: c.length }` when `native_string_enabled`, else `__rt.box_val`.
    OptionNativeStringRef,
    /// `BoxNew(Rc<T>|Arc<T>)` -> `rc` (`rc_direct`) / `rc.ptr` (`!rc_direct`) when `committed_rcfree`, else `__rt.box_new`.
    RcFreeNew,
    /// `BoxVal(HostBox<Rc<T>|Arc<T>>)` -> `c` (`rc_direct`) / `{ ptr: c }` (`!rc_direct`) when `committed_rcfree`.
    RcFreeVal,
    /// `BoxRef(HostBox<Rc<T>|Arc<T>>)` -> `c` (`rc_direct`) / `{ ptr: c }` (`!rc_direct`) when `committed_rcfree`, else `__rt.box_val`.
    RcFreeRef,
    /// `BoxNew(Option<Rc<T>|Arc<T>>)` (`NullNiche`) -> `o` (`rc_direct`) / `o === null ? null : o.ptr` (`!rc_direct`) when `committed_rcfree`, else `__rt.box_new`.
    OptionRcFreeNew,
    /// `BoxVal(HostBox<Option<Rc<T>|Arc<T>>>)` (`NullNiche`) -> `c` (`rc_direct`) / `c === null ? null : { ptr: c }` (`!rc_direct`) when `committed_rcfree`.
    OptionRcFreeVal,
    /// `BoxRef(HostBox<Option<Rc<T>|Arc<T>>>)` (`NullNiche`) -> `c` (`rc_direct`) / `c === null ? null : { ptr: c }` (`!rc_direct`) when `committed_rcfree`, else `__rt.box_val`.
    OptionRcFreeRef,
}

impl UnboxBoxMarker {
    const SYNTH_DEF_PREFIX: u64 = 0x4d45_4d4f_0000_0000;

    /// Low-32-bit salt passed to `react_memo::common::synthetic_def`.
    #[must_use]
    pub(crate) const fn salt(self) -> u64 {
        match self {
            Self::NativeStringNew => 0x0055_4E01,
            Self::NativeStringVal => 0x0055_4E02,
            Self::NativeStringRef => 0x0055_4E03,
            Self::OptionNativeStringNew => 0x0055_4E04,
            Self::OptionNativeStringVal => 0x0055_4E05,
            Self::OptionNativeStringRef => 0x0055_4E06,
            Self::RcFreeNew => 0x0055_4E07,
            Self::RcFreeVal => 0x0055_4E08,
            Self::RcFreeRef => 0x0055_4E09,
            Self::OptionRcFreeNew => 0x0055_4E0A,
            Self::OptionRcFreeVal => 0x0055_4E0B,
            Self::OptionRcFreeRef => 0x0055_4E0C,
        }
    }

    /// Canonical synthetic [`DefinitionId`] embedded in `HostPayload::Marker::def`.
    #[must_use]
    pub(crate) const fn def_id(self) -> DefinitionId {
        DefinitionId {
            crate_id: 0,
            local_hash: Self::SYNTH_DEF_PREFIX ^ self.salt(),
        }
    }

    /// Extracts the [`UnboxBoxMarker`] from a call's `HostPayload::Marker::def`, if any.
    #[must_use]
    pub(crate) fn from_op(op: &Op) -> Option<Self> {
        let OpKind::Call {
            semantic: CallSemantic::Host(HostPayload::Marker { def, .. }),
            ..
        } = &op.kind
        else {
            return None;
        };
        if def.crate_id != 0 {
            return None;
        }
        match def.local_hash ^ Self::SYNTH_DEF_PREFIX {
            0x0055_4E01 => Some(Self::NativeStringNew),
            0x0055_4E02 => Some(Self::NativeStringVal),
            0x0055_4E03 => Some(Self::NativeStringRef),
            0x0055_4E04 => Some(Self::OptionNativeStringNew),
            0x0055_4E05 => Some(Self::OptionNativeStringVal),
            0x0055_4E06 => Some(Self::OptionNativeStringRef),
            0x0055_4E07 => Some(Self::RcFreeNew),
            0x0055_4E08 => Some(Self::RcFreeVal),
            0x0055_4E09 => Some(Self::RcFreeRef),
            0x0055_4E0A => Some(Self::OptionRcFreeNew),
            0x0055_4E0B => Some(Self::OptionRcFreeVal),
            0x0055_4E0C => Some(Self::OptionRcFreeRef),
            _ => None,
        }
    }
}

/// Returns the `Some(P)` payload type iff `ty` (unpeeled) is a `NullNiche` `core::option::Option<P>`
/// with an empty `None`, 1-field `Some(P)`, and no own `Drop` impl.
fn null_niche_option_payload(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Option
        || desc.layout.has_own_drop()
        || table.is_indirect(ty)
    {
        return None;
    }
    let EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    }) = table.enum_repr(ty)?
    else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let none_v = variants.get(none_variant)?;
    let some_v = variants.get(some_variant)?;
    if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
        return None;
    }
    Some(some_v.fields.iter().next()?.ty)
}

/// Fast-path classification for `mires.host.boxval(cell)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoxValMode {
    /// Zero-sized type: check liveness/borrows, yield `undefined`.
    Zst,
    /// Primitive / opaque handle / immutable ref with `!needs_clone`: return `__rt.box_val(cell)`.
    Direct,
    /// Native `{ s, cap }` `alloc::string::String`: return `__rt.box_val_nstr(cell)`.
    NativeString,
    /// Unboxed bare JS `string` `HostBox<String>`: return `{ s: cell, cap: cell.length }`.
    UnboxedNativeString,
    /// Unboxed `null | string` `HostBox<Option<String>>`: return `cell === null ? null : { s, cap }`.
    UnboxedOptionNativeString,
    /// Unboxed `rcfree` `rc_direct` `HostBox<Rc<T>>` / `HostBox<Option<Rc<T>>>`: return `cell`.
    UnboxedRcFreeDirect,
    /// Unboxed `rcfree` `!rc_direct` `HostBox<Rc<T>>`: return `{ ptr: cell }`.
    UnboxedRcFreeIndirect,
    /// Unboxed `rcfree` `!rc_direct` `HostBox<Option<Rc<T>>>`: return `cell === null ? null : { ptr: cell }`.
    UnboxedOptionRcFreeIndirect,
}

fn classify_box_val(cx: &JsCx<'_>, op: &Op) -> Option<BoxValMode> {
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let result_id = op.result?;
    let result_ty = cx.ty_of(result_id).ok()?;
    let desc = cx.table.get(result_ty)?;
    if let Some(marker) = UnboxBoxMarker::from_op(op) {
        return match marker {
            UnboxBoxMarker::NativeStringVal => (cx.heap().native_string_enabled()
                && desc.candidate() == RepresentationCandidate::String)
                .then_some(BoxValMode::UnboxedNativeString),
            UnboxBoxMarker::OptionNativeStringVal => (cx.heap().native_string_enabled()
                && null_niche_option_payload(cx.table, result_ty)
                    .and_then(|p| cx.table.get(p))
                    .is_some_and(|d| d.candidate() == RepresentationCandidate::String))
            .then_some(BoxValMode::UnboxedOptionNativeString),
            UnboxBoxMarker::RcFreeVal => {
                if matches!(
                    desc.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                ) && super::host::committed_rcfree_types(cx).contains(&result_ty)
                {
                    Some(if cx.table.is_indirect(result_ty) {
                        BoxValMode::UnboxedRcFreeIndirect
                    } else {
                        BoxValMode::UnboxedRcFreeDirect
                    })
                } else {
                    None
                }
            }
            UnboxBoxMarker::OptionRcFreeVal => {
                let rc_ty = null_niche_option_payload(cx.table, result_ty)?;
                let rc_desc = cx.table.get(rc_ty)?;
                if matches!(
                    rc_desc.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                ) && super::host::committed_rcfree_types(cx).contains(&rc_ty)
                {
                    Some(if cx.table.is_indirect(rc_ty) {
                        BoxValMode::UnboxedOptionRcFreeIndirect
                    } else {
                        BoxValMode::UnboxedRcFreeDirect
                    })
                } else {
                    None
                }
            }
            UnboxBoxMarker::NativeStringNew
            | UnboxBoxMarker::NativeStringRef
            | UnboxBoxMarker::OptionNativeStringNew
            | UnboxBoxMarker::OptionNativeStringRef
            | UnboxBoxMarker::RcFreeNew
            | UnboxBoxMarker::RcFreeRef
            | UnboxBoxMarker::OptionRcFreeNew
            | UnboxBoxMarker::OptionRcFreeRef => None,
        };
    }
    if cx.table.is_zst(result_ty) {
        // Bypass `T::clone()` only for built-in empty unit/never ZSTs; user ZST ADTs may carry
        // side-effecting `impl Clone`.
        return matches!(
            &desc.kind,
            TypeKind::Tuple(elems) if elems.is_empty()
        )
        .then_some(BoxValMode::Zst);
    }
    if cx.heap().native_string_enabled() && desc.candidate() == RepresentationCandidate::String {
        return Some(BoxValMode::NativeString);
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        // Non-`rcfree` `Rc<T>` / `Arc<T>` may peel through `SingleFieldNewtype` to a raw pointer
        // with `!needs_clone`, yet its `Clone` MUST bump the strong refcount; only committed
        // `rcfree` handles have an identity `Clone`.
        return super::host::committed_rcfree_types(cx)
            .contains(&result_ty)
            .then_some(BoxValMode::Direct);
    }
    if cx.table.needs_clone(result_ty) || desc.layout.needs_drop() {
        return None;
    }
    // Check `desc.kind` directly WITHOUT peeling arbitrary `Adt`s: a single-field transparent
    // struct around a primitive or raw pointer can still define a non-trivial `impl Clone`.
    // Built-in `mires` host handle wrappers (`JsValue`, `HostBox`, `JsString`, etc.) carry an
    // explicit `BoundaryKind` with bitwise `Clone`.
    match desc.boundary_kind() {
        mires_object::jir::types::BoundaryKind::HostAny
        | mires_object::jir::types::BoundaryKind::JsString
        | mires_object::jir::types::BoundaryKind::JsArray
        | mires_object::jir::types::BoundaryKind::JsUint8Array
        | mires_object::jir::types::BoundaryKind::JsFn
        | mires_object::jir::types::BoundaryKind::Promise
        | mires_object::jir::types::BoundaryKind::TypedPromise
        | mires_object::jir::types::BoundaryKind::JsObject
        | mires_object::jir::types::BoundaryKind::HostBox
        | mires_object::jir::types::BoundaryKind::DisposableCallback
        | mires_object::jir::types::BoundaryKind::JsCallback => return Some(BoxValMode::Direct),
        _ => {}
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Reference { mutable: false, .. } => Some(BoxValMode::Direct),
        _ => None,
    }
}

/// Whether `mires.host.boxval` can lower directly without running the Rust `Clone::clone` fallback.
pub(super) fn can_intercept_boxval(cx: &JsCx<'_>, op: &Op) -> bool {
    classify_box_val(cx, op).is_some()
}

/// Lowers one `mires.host.box*` or `mires.host.raw*` marker call.
pub(super) fn lower_marker(
    cx: &mut JsCx<'_>,
    op: &Op,
    intrinsic: HostIntrinsic,
    args: &[ValueId],
) -> Res<Expr> {
    let box_op = HostBoxOp::try_from(intrinsic)
        .map_err(|other| decline(OpClass::Host, format!("`{other}` is not a HostBox marker")))?;
    lower_op(cx, op, box_op, args)
}

fn lower_op(cx: &mut JsCx<'_>, op: &Op, box_op: HostBoxOp, args: &[ValueId]) -> Res<Expr> {
    match box_op {
        HostBoxOp::BoxNew => lower_box_new(cx, args),
        HostBoxOp::Borrow(kind) => lower_box_borrow(cx, kind, args),
        HostBoxOp::BoxVal => lower_box_val(cx, op, args),
        HostBoxOp::BoxTake => lower_box_take(cx, op, args),
        HostBoxOp::BoxDrop => lower_box_drop(cx, args),
        HostBoxOp::BoxAlive => lower_box_alive(cx, args),
        HostBoxOp::RawToJs | HostBoxOp::OpaqueToJs => {
            lower_raw_to_js(cx, box_op.intrinsic(), op, args)
        }
        HostBoxOp::RawFromJs | HostBoxOp::OpaqueFromJs => {
            lower_raw_from_js(cx, box_op.intrinsic(), op, args)
        }
    }
}

fn bind_ident_or_temp(cx: &mut JsCx<'_>, expr: Expr) -> (Option<Expr>, Expr) {
    match expr {
        Expr::Ident(_) => (None, expr),
        other => {
            let tmp = cx.alloc_temp();
            (
                Some(jsast::assign(jsast::AssignTarget::ident(&tmp), other)),
                jsast::id(tmp),
            )
        }
    }
}

fn wrap_nstr_from_js_str(cx: &mut JsCx<'_>, expr: Expr) -> Expr {
    let (setup, s) = bind_ident_or_temp(cx, expr);
    super::ptr::sequenced(
        setup,
        jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))]),
    )
}

fn wrap_opt_nstr_from_js(cx: &mut JsCx<'_>, expr: Expr) -> Expr {
    let (setup, s) = bind_ident_or_temp(cx, expr);
    let is_null = jsast::binary(BinOp::StrictEq, s.clone(), jsast::null());
    let some = jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))]);
    super::ptr::sequenced(setup, jsast::cond(is_null, jsast::null(), some))
}

fn unwrap_opt_member_to_js(cx: &mut JsCx<'_>, expr: Expr, prop: &str) -> Expr {
    let (setup, o) = bind_ident_or_temp(cx, expr);
    let is_null = jsast::binary(BinOp::StrictEq, o.clone(), jsast::null());
    super::ptr::sequenced(
        setup,
        jsast::cond(is_null, jsast::null(), jsast::member(o, prop)),
    )
}

fn wrap_opt_rc_indirect_from_js(cx: &mut JsCx<'_>, expr: Expr) -> Expr {
    let (setup, c) = bind_ident_or_temp(cx, expr);
    let is_null = jsast::binary(BinOp::StrictEq, c.clone(), jsast::null());
    super::ptr::sequenced(
        setup,
        jsast::cond(is_null, jsast::null(), jsast::object_of(vec![("ptr", c)])),
    )
}

/// Lowers `mires.host.boxval(cell)` to a closure-free `__rt.box_val(cell)` / `__rt.box_val_nstr(cell)`,
/// or direct reconstruction when `unbox_scalar` unboxed `HostBox<T>`.
fn lower_box_val(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxval` takes one box handle argument",
        ));
    };
    let Some(mode) = classify_box_val(cx, op) else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxval` result type is not eligible for direct value read",
        ));
    };
    let cell_expr = cx.expr_of(*cell)?;
    match mode {
        BoxValMode::Zst => Ok(jsast::seq(vec![
            jsast::rt_call(ShimHelper::BoxVal.name(), vec![cell_expr]),
            jsast::undefined(),
        ])),
        BoxValMode::Direct => Ok(jsast::rt_call(ShimHelper::BoxVal.name(), vec![cell_expr])),
        BoxValMode::NativeString => Ok(jsast::rt_call(
            ShimHelper::BoxValNstr.name(),
            vec![cell_expr],
        )),
        BoxValMode::UnboxedNativeString => Ok(wrap_nstr_from_js_str(cx, cell_expr)),
        BoxValMode::UnboxedOptionNativeString => Ok(wrap_opt_nstr_from_js(cx, cell_expr)),
        BoxValMode::UnboxedRcFreeDirect => Ok(cell_expr),
        BoxValMode::UnboxedRcFreeIndirect => Ok(jsast::object_of(vec![("ptr", cell_expr)])),
        BoxValMode::UnboxedOptionRcFreeIndirect => Ok(wrap_opt_rc_indirect_from_js(cx, cell_expr)),
    }
}

/// Lowers `mires.host.boxnew(val)` to `__rt.box_new(val[, drop])`, or its link-time stabilized
/// 2-arg form `mires.host.boxnew(val, prev)` to `__rt.box_replace(prev, val[, drop])`.
fn lower_box_new(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    match args {
        [val] => {
            let val_ty = cx.ty_of(*val)?;
            let val_expr = cx.expr_of(*val)?;
            let mut rt_args = vec![val_expr];
            if let Some(drop_cb) = box_drop_callback(cx, val_ty, Some(*val))? {
                rt_args.push(drop_cb);
            }
            Ok(jsast::rt_call(ShimHelper::BoxNew.name(), rt_args))
        }
        [val, prev] => {
            let val_ty = cx.ty_of(*val)?;
            let val_expr = cx.expr_of(*val)?;
            let prev_expr = cx.expr_of(*prev)?;
            let mut rt_args = vec![prev_expr, val_expr];
            if let Some(drop_cb) = box_drop_callback(cx, val_ty, Some(*val))? {
                rt_args.push(drop_cb);
            }
            Ok(jsast::rt_call(ShimHelper::BoxReplace.name(), rt_args))
        }
        _ => Err(decline(
            OpClass::Host,
            "`mires.host.boxnew` takes one value argument",
        )),
    }
}

/// Builds the optional `($v) => drop_glue(ref_of_v)` callback for `mires.host.boxnew`, returning
/// `Ok(None)` when `val` / `val_ty` has no observable drop effect (including native `String` /
/// `Vec`, committed `rcfree` `Rc`/`Arc`, proven no-op drop glues, and value-sensitive local
/// drop-free aggregates/unsized trait objects under the active plans).
fn box_drop_callback(cx: &JsCx<'_>, val_ty: TypeId, val: Option<ValueId>) -> Res<Option<Expr>> {
    if !super::host::needs_observable_drop_val(cx, val_ty, val) {
        return Ok(None);
    }
    let peeled = cx.table.peeled(val_ty);
    let Some(glue) = cx
        .plans
        .drop_glue
        .get(&val_ty)
        .or_else(|| cx.plans.drop_glue.get(&peeled))
    else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxnew` value needs dropping, and this program has no drop glue item \
             for its type",
        ));
    };
    if super::host::is_known_noop_drop_glue(cx, glue) {
        return Ok(None);
    }
    if cx.table.is_zst(val_ty) {
        return Ok(Some(jsast::arrow(
            Vec::new(),
            jsast::call(jsast::id(glue.clone()), vec![jsast::undefined()]),
        )));
    }
    let arg = if cx.table.is_indirect(val_ty) {
        jsast::id("$v")
    } else {
        ptr::slot(jsast::array(vec![jsast::id("$v")]), jsast::num(0))
    };
    Ok(Some(jsast::arrow(
        vec!["$v".to_owned()],
        jsast::call(jsast::id(glue.clone()), vec![arg]),
    )))
}

struct BorrowClosureDrop {
    glue: String,
    /// `true` when the closure body takes `env` by value (`FnOnce`), so calling the body itself
    /// drops `env` (meaning `glue` runs ONLY when borrow validation throws before invoking).
    /// `false` when the closure body takes `&env`/`&mut env` (`Fn`/`FnMut`), so `glue` must run
    /// on both validation failure and after the body completes or unwinds.
    drops_self_on_call: bool,
}

fn borrow_closure_drop(cx: &JsCx<'_>, closure: ValueId) -> Res<Option<BorrowClosureDrop>> {
    let closure_ty = cx.ty_of(closure)?;
    if !super::host::needs_observable_drop_val(cx, closure_ty, Some(closure)) {
        return Ok(None);
    }
    let peeled = cx.table.peeled(closure_ty);
    let Some(glue) = cx
        .plans
        .drop_glue
        .get(&closure_ty)
        .or_else(|| cx.plans.drop_glue.get(&peeled))
    else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxref`/`boxmut` closure needs dropping, and this program has no drop \
             glue item for its type",
        ));
    };
    if super::host::is_known_noop_drop_glue(cx, glue) {
        return Ok(None);
    }
    let drops_self_on_call = match value::kind(cx.table, peeled) {
        Some(TypeKind::Closure { def, .. }) => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            cx.plans
                .items
                .get(&item)
                .and_then(|entry| entry.arguments.first().copied())
                .is_some_and(|env_param_ty| {
                    !matches!(
                        value::kind(cx.table, cx.table.peeled(env_param_ty)),
                        Some(TypeKind::Reference { .. })
                    )
                })
        }
        _ => false,
    };
    Ok(Some(BorrowClosureDrop {
        glue: glue.clone(),
        drops_self_on_call,
    }))
}

fn build_borrow_drop_call(cx: &JsCx<'_>, closure_ty: TypeId, glue: &str, env_expr: Expr) -> Expr {
    if cx.table.is_zst(closure_ty) {
        return jsast::call(jsast::id(glue), vec![jsast::undefined()]);
    }
    let arg = if cx.table.is_indirect(closure_ty) {
        env_expr
    } else {
        ptr::slot(jsast::array(vec![env_expr]), jsast::num(0))
    };
    jsast::call(jsast::id(glue), vec![arg])
}

struct PreparedBoxBorrow {
    inner_ty: TypeId,
    closure_ty: TypeId,
    cell_expr: Expr,
    setup: Option<Expr>,
    callee: Box<Expr>,
    call_args: Vec<jsast::ArgOrElem>,
    env_expr: Option<Expr>,
    drop_info: Option<BorrowClosureDrop>,
}

fn prepare_box_borrow(
    cx: &mut JsCx<'_>,
    kind: BoxBorrowKind,
    args: &[ValueId],
) -> Res<PreparedBoxBorrow> {
    let [cell, closure] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`{kind}` takes a box handle and a closure"),
        ));
    };
    let inner_ty = box_inner_ty(cx, kind, *cell, *closure)?;
    let cell_expr = cx.expr_of(*cell)?;
    let closure_ty = cx.ty_of(*closure)?;
    let closure_peeled = cx.table.peeled(closure_ty);
    let is_closure = matches!(
        value::kind(cx.table, closure_peeled),
        Some(TypeKind::Closure { .. })
    );
    // Internal Rust `&T` / `&mut T` borrow: never apply JS boundary string conversions.
    let (setup, _arrow, call) = super::host::closure_thunk_with(cx, *closure, false, false)?;
    let Expr::Call(callee, call_args) = call else {
        return Err(decline(
            OpClass::Host,
            format!("`{kind}` closure thunk did not produce a direct call"),
        ));
    };
    let expected_args = if is_closure { 2 } else { 1 };
    let valid_param = matches!(call_args.last(), Some(jsast::ArgOrElem::Value(Expr::Ident(name))) if name == "$a0");
    if call_args.len() != expected_args || !valid_param {
        return Err(decline(
            OpClass::Host,
            format!("`{kind}` closure must take exactly one reference argument"),
        ));
    }
    let env_expr = if is_closure {
        call_args
            .first()
            .and_then(jsast::ArgOrElem::as_value)
            .cloned()
    } else {
        None
    };
    let drop_info = borrow_closure_drop(cx, *closure)?;
    Ok(PreparedBoxBorrow {
        inner_ty,
        closure_ty,
        cell_expr,
        setup,
        callee,
        call_args,
        env_expr,
        drop_info,
    })
}

fn ref_of_box_cell(cx: &JsCx<'_>, inner_ty: TypeId, cell: Expr) -> Expr {
    if cx.table.is_zst(inner_ty) {
        jsast::undefined()
    } else if cx.table.is_indirect(inner_ty) {
        ptr::prop(cell, PtrProp::BoxVal)
    } else {
        ptr::slot(cell, jsast::string(PtrProp::BoxVal.as_str()))
    }
}

fn lower_streamlined_borrow(
    cx: &mut JsCx<'_>,
    kind: BoxBorrowKind,
    mut prep: PreparedBoxBorrow,
) -> Expr {
    let mut seq_steps: Vec<Expr> = Vec::new();
    if let Some(setup_expr) = prep.setup {
        seq_steps.push(setup_expr);
    }
    let c_expr = match prep.cell_expr {
        Expr::Ident(_) => prep.cell_expr,
        other => {
            let c_tmp = cx.alloc_temp();
            seq_steps.push(jsast::assign(jsast::AssignTarget::ident(&c_tmp), other));
            jsast::id(c_tmp)
        }
    };
    let borrow_prop = ptr::prop(c_expr.clone(), PtrProp::Buf);
    let state_ok = match kind {
        BoxBorrowKind::Shared => jsast::binary(BinOp::Ge, borrow_prop.clone(), jsast::num(0.0)),
        BoxBorrowKind::Mutable => {
            jsast::binary(BinOp::StrictEq, borrow_prop.clone(), jsast::num(0.0))
        }
    };
    let valid_cell = jsast::binary(
        BinOp::And,
        c_expr.clone(),
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, borrow_prop),
                jsast::string("number"),
            ),
            state_ok,
        ),
    );
    let err_call = match kind {
        BoxBorrowKind::Shared => jsast::rt_call(ShimHelper::BoxVal.name(), vec![c_expr.clone()]),
        BoxBorrowKind::Mutable => jsast::rt_call(
            ShimHelper::BoxMut.name(),
            vec![c_expr.clone(), jsast::undefined()],
        ),
    };
    let validated_ref = if cx.table.is_zst(prep.inner_ty) {
        jsast::cond(
            valid_cell,
            jsast::undefined(),
            jsast::seq(vec![err_call, jsast::undefined()]),
        )
    } else if cx.table.is_indirect(prep.inner_ty) {
        jsast::cond(valid_cell, ptr::prop(c_expr, PtrProp::BoxVal), err_call)
    } else {
        jsast::cond(
            valid_cell,
            ptr::slot(c_expr, jsast::string(PtrProp::BoxVal.as_str())),
            err_call,
        )
    };
    if let Some(last) = prep.call_args.last_mut() {
        *last = jsast::ArgOrElem::Value(validated_ref);
    }
    super::ptr::sequenced_vec(seq_steps, Expr::Call(prep.callee, prep.call_args))
}

fn emit_inline_borrow_stmts(
    cx: &mut JsCx<'_>,
    kind: BoxBorrowKind,
    mut prep: PreparedBoxBorrow,
    want_result: bool,
) -> (Vec<jsast::Stmt>, Option<Expr>) {
    let mut stmts: Vec<jsast::Stmt> = Vec::new();
    if let Some(setup_expr) = prep.setup {
        stmts.push(jsast::expr_stmt(setup_expr));
    }
    let c_expr = match prep.cell_expr {
        Expr::Ident(_) => prep.cell_expr,
        other => {
            let c_tmp = cx.alloc_temp();
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(&c_tmp),
                other,
            ));
            jsast::id(c_tmp)
        }
    };
    let borrow_prop = ptr::prop(c_expr.clone(), PtrProp::Buf);
    let state_bad = match kind {
        BoxBorrowKind::Shared => jsast::binary(BinOp::Lt, borrow_prop.clone(), jsast::num(0.0)),
        BoxBorrowKind::Mutable => {
            jsast::binary(BinOp::StrictNe, borrow_prop.clone(), jsast::num(0.0))
        }
    };
    let invalid_cell = jsast::binary(
        BinOp::Or,
        jsast::not(c_expr.clone()),
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictNe,
                jsast::unary(jsast::UnOp::TypeOf, borrow_prop),
                jsast::string("number"),
            ),
            state_bad,
        ),
    );
    let mut err_body = Vec::new();
    if let Some(ref drop_info) = prep.drop_info {
        let env = prep.env_expr.clone().unwrap_or_else(jsast::undefined);
        err_body.push(jsast::expr_stmt(build_borrow_drop_call(
            cx,
            prep.closure_ty,
            &drop_info.glue,
            env,
        )));
    }
    // Delegate error construction to the runtime shim so invalid/taken/borrow-conflict
    // exceptions keep bit-identical Error/TypeError types and messages without duplicating
    // error strings at every call site.
    let err_call = match kind {
        BoxBorrowKind::Shared => jsast::rt_call(ShimHelper::BoxVal.name(), vec![c_expr.clone()]),
        BoxBorrowKind::Mutable => jsast::rt_call(
            ShimHelper::BoxMut.name(),
            vec![c_expr.clone(), jsast::undefined()],
        ),
    };
    err_body.push(jsast::expr_stmt(err_call));
    stmts.push(jsast::if_(invalid_cell, err_body));

    let acquire_stmt = match kind {
        BoxBorrowKind::Shared => jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            jsast::AssignTarget::member(c_expr.clone(), PtrProp::Buf.as_str()),
            jsast::num(1.0),
        )),
        BoxBorrowKind::Mutable => jsast::assign_stmt(
            jsast::AssignTarget::member(c_expr.clone(), PtrProp::Buf.as_str()),
            jsast::num(-1.0),
        ),
    };
    let release_stmt = match kind {
        BoxBorrowKind::Shared => jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Sub,
            jsast::AssignTarget::member(c_expr.clone(), PtrProp::Buf.as_str()),
            jsast::num(1.0),
        )),
        BoxBorrowKind::Mutable => jsast::assign_stmt(
            jsast::AssignTarget::member(c_expr.clone(), PtrProp::Buf.as_str()),
            jsast::num(0.0),
        ),
    };
    stmts.push(acquire_stmt);

    let ref_of_cell = ref_of_box_cell(cx, prep.inner_ty, c_expr);
    if let Some(last) = prep.call_args.last_mut() {
        *last = jsast::ArgOrElem::Value(ref_of_cell);
    }
    let call_expr = Expr::Call(prep.callee, prep.call_args);

    let post_drop_stmt = prep
        .drop_info
        .as_ref()
        .filter(|info| !info.drops_self_on_call)
        .map(|info| {
            let env = prep.env_expr.clone().unwrap_or_else(jsast::undefined);
            jsast::expr_stmt(build_borrow_drop_call(cx, prep.closure_ty, &info.glue, env))
        });

    let catch_binding = "$be".to_owned();
    let mut catch_handler = vec![release_stmt.clone()];
    if let Some(ref drop_stmt) = post_drop_stmt {
        catch_handler.push(drop_stmt.clone());
    }
    catch_handler.push(jsast::throw(jsast::id(catch_binding.clone())));

    let (try_body, result_expr) = if want_result {
        let res_tmp = cx.alloc_temp();
        (
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(&res_tmp),
                call_expr,
            )],
            Some(jsast::id(res_tmp)),
        )
    } else {
        (vec![jsast::expr_stmt(call_expr)], None)
    };
    stmts.push(jsast::Stmt::TryCatch {
        body: try_body,
        binding: catch_binding,
        handler: catch_handler,
    });
    stmts.push(release_stmt);
    if let Some(drop_stmt) = post_drop_stmt {
        stmts.push(drop_stmt);
    }
    (stmts, result_expr)
}

/// Whether `callee_name` is proven non-reentrant with respect to `HostBox` for a borrow of `kind`:
/// - `Shared`: no transitive `BoxMut`/`BoxTake`/`BoxDrop`/`box_replace` or opaque call
///   (`SharedSafe`/`MutSafe`, whole-program `readonly_callees`, or non-reentrant `rc_cell_ops`).
/// - `Mutable`: no transitive `HostBox` borrow/take/drop/val/alive or opaque call (`MutSafe`).
fn is_streamlined_borrow_callee(cx: &JsCx<'_>, kind: BoxBorrowKind, callee_name: &str) -> bool {
    match kind {
        BoxBorrowKind::Shared => {
            if cx.plans.readonly_callees.is_some_and(|ro| {
                ro.contains(callee_name)
                    || HostBoxStreamlineKey::SharedSafe.contains(ro, callee_name)
                    || HostBoxStreamlineKey::MutSafe.contains(ro, callee_name)
            }) {
                return true;
            }
            cx.plans
                .repr
                .rc_cell_ops
                .and_then(|ops| ops.get(callee_name))
                .is_some_and(|inline| {
                    matches!(
                        inline.op,
                        mires_object::jir::semantic::StandardOperation::RefCellBorrow
                            | mires_object::jir::semantic::StandardOperation::RefCellRefDeref
                            | mires_object::jir::semantic::StandardOperation::RefCellBorrowMut
                            | mires_object::jir::semantic::StandardOperation::RefCellRefMutDeref
                            | mires_object::jir::semantic::StandardOperation::RefCellRefMutDerefMut
                            | mires_object::jir::semantic::StandardOperation::RefCellReplace
                            | mires_object::jir::semantic::StandardOperation::RefCellGetMut
                            | mires_object::jir::semantic::StandardOperation::RefCellNew
                            | mires_object::jir::semantic::StandardOperation::RefCellIntoInner
                            | mires_object::jir::semantic::StandardOperation::RcDeref
                            | mires_object::jir::semantic::StandardOperation::RcClone
                            | mires_object::jir::semantic::StandardOperation::RcNew
                    )
                })
        }
        BoxBorrowKind::Mutable => cx
            .plans
            .readonly_callees
            .is_some_and(|ro| HostBoxStreamlineKey::MutSafe.contains(ro, callee_name)),
    }
}

/// Lowers `mires.host.boxref` / `mires.host.boxmut` without allocating a throwaway JS arrow
/// closure: non-reentrant borrows inline the validity check directly without `$b` mutation or
/// `try/catch`; general shared and mutable borrows emit an inline `try { ... } catch { restore; throw; }`.
pub(super) fn lower_borrow_stmt(
    cx: &mut JsCx<'_>,
    op: &Op,
    kind: BoxBorrowKind,
    args: &[ValueId],
) -> Res<super::call::Lowered> {
    let prep = prepare_box_borrow(cx, kind, args)?;
    let is_inline = op.result.is_some_and(|r| cx.is_inline(r));
    let is_zst_result = op.result.is_some_and(|r| cx.is_zst_value(r));
    let is_streamlined = prep.drop_info.is_none()
        && matches!(
            prep.callee.as_ref(),
            Expr::Ident(name) if is_streamlined_borrow_callee(cx, kind, name.as_str())
        );
    if is_streamlined {
        let expr = lower_streamlined_borrow(cx, kind, prep);
        if is_zst_result {
            let stmts = vec![jsast::expr_stmt(expr)];
            return Ok(if is_inline {
                super::call::Lowered::Value(stmts, jsast::undefined())
            } else {
                super::call::Lowered::Done(stmts)
            });
        }
        return Ok(super::call::Lowered::value(expr));
    }
    let want_result = op.result.is_some() && !is_zst_result;
    let (stmts, res) = emit_inline_borrow_stmts(cx, kind, prep, want_result);
    Ok(match res {
        Some(expr) => super::call::Lowered::Value(stmts, expr),
        None if is_inline => super::call::Lowered::Value(stmts, jsast::undefined()),
        None => super::call::Lowered::Done(stmts),
    })
}

/// Lowers `mires.host.boxref(cell, closure)` and `mires.host.boxmut(cell, closure)` in
/// expression position.
fn lower_box_borrow(cx: &mut JsCx<'_>, kind: BoxBorrowKind, args: &[ValueId]) -> Res<Expr> {
    let mut prep = prepare_box_borrow(cx, kind, args)?;
    // Fast path for non-reentrant borrows: when the direct closure/fn callee is proven safe for
    // `kind` (`SharedSafe` / `MutSafe` / `readonly_callees`) and needs no drop, it cannot observe
    // `cell.$b` or violate borrow rules. Inline the exact validity check and call
    // `callee(env?, ref_of_cell)` directly — zero arrow allocation, zero `try/catch`, zero
    // `$b` counter traffic, delegating invalid/taken/borrow-conflict handles to `__rt.box_val` /
    // `__rt.box_mut` for bit-identical error types and messages.
    let is_streamlined = prep.drop_info.is_none()
        && matches!(
            prep.callee.as_ref(),
            Expr::Ident(name) if is_streamlined_borrow_callee(cx, kind, name.as_str())
        );
    if is_streamlined {
        return Ok(lower_streamlined_borrow(cx, kind, prep));
    }
    if prep.drop_info.is_some() {
        let (mut stmts, res) = emit_inline_borrow_stmts(cx, kind, prep, true);
        stmts.push(jsast::ret(res.unwrap_or_else(jsast::undefined)));
        return Ok(jsast::call(
            jsast::arrow_block(Vec::new(), stmts),
            Vec::new(),
        ));
    }

    let cell_param = if matches!(
        prep.call_args.first(),
        Some(jsast::ArgOrElem::Value(Expr::Ident(name))) if name == "$c"
    ) {
        "$bc"
    } else {
        "$c"
    };
    let ref_of_cell = ref_of_box_cell(cx, prep.inner_ty, jsast::id(cell_param));
    if let Some(last) = prep.call_args.last_mut() {
        *last = jsast::ArgOrElem::Value(ref_of_cell);
    }
    let callback = jsast::arrow(
        vec![cell_param.to_owned()],
        Expr::Call(prep.callee, prep.call_args),
    );
    Ok(super::ptr::sequenced(
        prep.setup,
        jsast::rt_call(kind.shim_helper().name(), vec![prep.cell_expr, callback]),
    ))
}

/// Resolves the boxed inner Rust type `T` for `boxref` / `boxmut`: first from the unpeeled
/// `HostBox<T>` ADT argument on `cell` (guaranteed to live in the caller's `TypeTable` across
/// CGUs), falling back to inspecting the closure's `&T` / `&mut T` parameter type.
fn box_inner_ty(
    cx: &JsCx<'_>,
    kind: BoxBorrowKind,
    cell: ValueId,
    closure: ValueId,
) -> Res<TypeId> {
    let cell_ty = cx.ty_of(cell)?;
    let unwrapped_cell_ty = match cx.table.get(cell_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => cell_ty,
    };
    if let Some(TypeKind::Adt { args, .. }) = cx.table.get(unwrapped_cell_ty).map(|d| &d.kind) {
        if let Some(&inner) = args.first() {
            return Ok(inner);
        }
    }
    if let Some(inner) = inner_ty_from_closure(cx, cx.ty_of(closure)?) {
        return Ok(inner);
    }
    Err(decline(
        OpClass::Host,
        format!("`{kind}` cannot determine the boxed value type"),
    ))
}

/// Fallback extraction of `T` from a closure or `FnDef` taking `(&T,)` / `&T` / `&mut T`.
fn inner_ty_from_closure(cx: &JsCx<'_>, closure_ty: TypeId) -> Option<TypeId> {
    let peeled = cx.table.peeled(closure_ty);
    let ref_ty = match value::kind(cx.table, peeled)? {
        TypeKind::Closure { def, .. } => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let entry = cx.plans.items.get(&item)?;
            let user_end = entry
                .arguments
                .len()
                .saturating_sub(usize::from(entry.caller_location));
            let user_args = entry.arguments.get(1..user_end)?;
            if user_args.len() != 1 {
                return None;
            }
            match value::kind(cx.table, cx.table.peeled(user_args[0])) {
                Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
                _ => user_args[0],
            }
        }
        TypeKind::FnDef { def, sig, .. } => {
            if let Some(input) = cx
                .interns
                .sigs
                .get(*sig)
                .and_then(|s| s.inputs.first().copied())
            {
                input
            } else {
                let item = ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                };
                cx.plans.items.get(&item)?.arguments.first().copied()?
            }
        }
        _ => return None,
    };
    match value::kind(cx.table, cx.table.peeled(ref_ty)) {
        Some(TypeKind::Reference { pointee, .. }) => Some(*pointee),
        _ => None,
    }
}

/// Lowers `mires.host.boxtake(cell)` to
/// `($tN = __rt.box_take(cell), $tN.ok ? <Some($tN.value)> : <None>)`, respecting the exact
/// `Option<T>` representation (`Tag`, `IntTag`, `NullNiche`, `SentinelNiche`, `Number`, and ZST).
fn lower_box_take(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxtake` takes one box handle argument",
        ));
    };
    let cell_expr = cx.expr_of(*cell)?;
    let take_call = jsast::rt_call(ShimHelper::BoxTake.name(), vec![cell_expr]);
    let Some(result) = op.result else {
        return Ok(take_call);
    };
    let peeled = cx.table.peeled(cx.ty_of(result)?);
    let variants = cx.table.variants(peeled);
    let variant_index = |name: &str| -> Option<u32> {
        variants
            .iter()
            .position(|variant| value::variant_name(cx.interns, variant) == name)
            .map(|idx| idx as u32)
    };
    let (Some(some_idx), Some(none_idx)) = (variant_index("Some"), variant_index("None")) else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxtake` result must be an `Option<T>`",
        ));
    };

    let tmp_name = cx.alloc_temp();
    let tmp = jsast::id(tmp_name.clone());
    let is_niche = cx
        .table
        .enum_repr(peeled)
        .is_some_and(EnumRepr::is_null_or_sentinel_niche);
    let some_fields = match variants[some_idx as usize].fields.first() {
        Some(field) if !matches!(field.key, FieldKey::Transparent) || is_niche => {
            let key = match field.key {
                FieldKey::Name(id) => cx
                    .interned_str(id, OpClass::Host, "Option payload field name")?
                    .to_owned(),
                FieldKey::Index(idx) => format!("_{idx}"),
                FieldKey::Transparent => "_0".to_owned(),
            };
            let payload = if cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                jsast::member(tmp.clone(), "value")
            };
            vec![(key, payload)]
        }
        _ => Vec::new(),
    };
    let some_val = value::enum_value(cx.table, cx.interns, peeled, some_idx, some_fields)
        .ok_or_else(|| {
            decline(
                OpClass::Host,
                "`mires.host.boxtake` `Option` result has no enum representation",
            )
        })?;
    let none_val = value::enum_value(cx.table, cx.interns, peeled, none_idx, Vec::new())
        .ok_or_else(|| {
            decline(
                OpClass::Host,
                "`mires.host.boxtake` `Option` result has no enum representation",
            )
        })?;
    let setup = Some(jsast::assign(
        jsast::AssignTarget::ident(tmp_name),
        take_call,
    ));
    let chosen = jsast::cond(jsast::member(tmp, "ok"), some_val, none_val);
    Ok(super::ptr::sequenced(setup, chosen))
}

/// Lowers `mires.host.boxdrop(cell)` to `__rt.box_drop(cell)`.
fn lower_box_drop(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxdrop` takes one box handle argument",
        ));
    };
    Ok(jsast::rt_call(
        ShimHelper::BoxDrop.name(),
        vec![cx.expr_of(*cell)?],
    ))
}

/// Lowers `mires.host.boxalive(cell)` to `__rt.box_alive(cell)`.
fn lower_box_alive(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [cell] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.boxalive` takes one box handle argument",
        ));
    };
    Ok(jsast::rt_call(
        ShimHelper::BoxAlive.name(),
        vec![cx.expr_of(*cell)?],
    ))
}

/// Lowers `mires.host.rawtojs(val)` / `mires.host.opaquetojs(val)` directly to `val`, or
/// `undefined` when `T` is a ZST, with representation-aware unboxing for `unbox_scalar`'s
/// [`UnboxBoxMarker`] transfers (`String`, `Option<String>`, `Rc<T>`/`Arc<T>`, `Option<Rc<T>>`).
///
/// Leaves `val` untouched without `host_argument` boundary conversion so any Rust value can be
/// carried inside an opaque `JsValue` and later recovered by `rawfromjs` / `opaquefromjs`.
fn lower_raw_to_js(
    cx: &mut JsCx<'_>,
    intrinsic: HostIntrinsic,
    op: &Op,
    args: &[ValueId],
) -> Res<Expr> {
    let [val] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`{intrinsic}` takes one value argument"),
        ));
    };
    let val_ty = cx.ty_of(*val)?;
    if let Some(marker) = UnboxBoxMarker::from_op(op) {
        match marker {
            UnboxBoxMarker::NativeStringNew => {
                if cx.heap().native_string_enabled()
                    && cx
                        .table
                        .get(val_ty)
                        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
                {
                    return Ok(jsast::member(cx.expr_of(*val)?, "s"));
                }
                return lower_box_new(cx, args);
            }
            UnboxBoxMarker::OptionNativeStringNew => {
                if cx.heap().native_string_enabled()
                    && null_niche_option_payload(cx.table, val_ty)
                        .and_then(|p| cx.table.get(p))
                        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
                {
                    let val_expr = cx.expr_of(*val)?;
                    return Ok(unwrap_opt_member_to_js(cx, val_expr, "s"));
                }
                return lower_box_new(cx, args);
            }
            UnboxBoxMarker::RcFreeNew => {
                if cx.table.get(val_ty).is_some_and(|d| {
                    matches!(
                        d.candidate(),
                        RepresentationCandidate::Rc | RepresentationCandidate::Arc
                    )
                }) && super::host::committed_rcfree_types(cx).contains(&val_ty)
                {
                    let val_expr = cx.expr_of(*val)?;
                    return Ok(if cx.table.is_indirect(val_ty) {
                        jsast::member(val_expr, "ptr")
                    } else {
                        val_expr
                    });
                }
                return lower_box_new(cx, args);
            }
            UnboxBoxMarker::OptionRcFreeNew => {
                if let Some(rc_ty) = null_niche_option_payload(cx.table, val_ty) {
                    if cx.table.get(rc_ty).is_some_and(|d| {
                        matches!(
                            d.candidate(),
                            RepresentationCandidate::Rc | RepresentationCandidate::Arc
                        )
                    }) && super::host::committed_rcfree_types(cx).contains(&rc_ty)
                    {
                        let val_expr = cx.expr_of(*val)?;
                        return Ok(if cx.table.is_indirect(rc_ty) {
                            unwrap_opt_member_to_js(cx, val_expr, "ptr")
                        } else {
                            val_expr
                        });
                    }
                }
                return lower_box_new(cx, args);
            }
            UnboxBoxMarker::NativeStringVal
            | UnboxBoxMarker::NativeStringRef
            | UnboxBoxMarker::OptionNativeStringVal
            | UnboxBoxMarker::OptionNativeStringRef
            | UnboxBoxMarker::RcFreeVal
            | UnboxBoxMarker::RcFreeRef
            | UnboxBoxMarker::OptionRcFreeVal
            | UnboxBoxMarker::OptionRcFreeRef => {}
        }
    }
    if cx.table.is_zst(val_ty) {
        return Ok(jsast::undefined());
    }
    cx.expr_of(*val)
}

/// Lowers `mires.host.rawfromjs(raw)` / `mires.host.opaquefromjs(raw)` directly to `raw`, or
/// `undefined` when `T` is a ZST, with representation-aware reconstruction for `unbox_scalar`'s
/// [`UnboxBoxMarker`] transfers.
fn lower_raw_from_js(
    cx: &mut JsCx<'_>,
    intrinsic: HostIntrinsic,
    op: &Op,
    args: &[ValueId],
) -> Res<Expr> {
    let [raw] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`{intrinsic}` takes one JsValue argument"),
        ));
    };
    if let Some(res) = op.result {
        let res_ty = cx.ty_of(res)?;
        if let Some(marker) = UnboxBoxMarker::from_op(op) {
            match marker {
                UnboxBoxMarker::NativeStringRef => {
                    let raw_expr = cx.expr_of(*raw)?;
                    if cx.heap().native_string_enabled()
                        && cx
                            .table
                            .get(res_ty)
                            .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
                    {
                        return Ok(wrap_nstr_from_js_str(cx, raw_expr));
                    }
                    return Ok(jsast::rt_call(ShimHelper::BoxVal.name(), vec![raw_expr]));
                }
                UnboxBoxMarker::OptionNativeStringRef => {
                    let raw_expr = cx.expr_of(*raw)?;
                    if cx.heap().native_string_enabled()
                        && null_niche_option_payload(cx.table, res_ty)
                            .and_then(|p| cx.table.get(p))
                            .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
                    {
                        return Ok(wrap_opt_nstr_from_js(cx, raw_expr));
                    }
                    return Ok(jsast::rt_call(ShimHelper::BoxVal.name(), vec![raw_expr]));
                }
                UnboxBoxMarker::RcFreeRef => {
                    let raw_expr = cx.expr_of(*raw)?;
                    if cx.table.get(res_ty).is_some_and(|d| {
                        matches!(
                            d.candidate(),
                            RepresentationCandidate::Rc | RepresentationCandidate::Arc
                        )
                    }) && super::host::committed_rcfree_types(cx).contains(&res_ty)
                    {
                        return Ok(if cx.table.is_indirect(res_ty) {
                            jsast::object_of(vec![("ptr", raw_expr)])
                        } else {
                            raw_expr
                        });
                    }
                    return Ok(jsast::rt_call(ShimHelper::BoxVal.name(), vec![raw_expr]));
                }
                UnboxBoxMarker::OptionRcFreeRef => {
                    let raw_expr = cx.expr_of(*raw)?;
                    if let Some(rc_ty) = null_niche_option_payload(cx.table, res_ty) {
                        if cx.table.get(rc_ty).is_some_and(|d| {
                            matches!(
                                d.candidate(),
                                RepresentationCandidate::Rc | RepresentationCandidate::Arc
                            )
                        }) && super::host::committed_rcfree_types(cx).contains(&rc_ty)
                        {
                            return Ok(if cx.table.is_indirect(rc_ty) {
                                wrap_opt_rc_indirect_from_js(cx, raw_expr)
                            } else {
                                raw_expr
                            });
                        }
                    }
                    return Ok(jsast::rt_call(ShimHelper::BoxVal.name(), vec![raw_expr]));
                }
                UnboxBoxMarker::NativeStringNew
                | UnboxBoxMarker::NativeStringVal
                | UnboxBoxMarker::OptionNativeStringNew
                | UnboxBoxMarker::OptionNativeStringVal
                | UnboxBoxMarker::RcFreeNew
                | UnboxBoxMarker::RcFreeVal
                | UnboxBoxMarker::OptionRcFreeNew
                | UnboxBoxMarker::OptionRcFreeVal => {}
            }
        }
        if cx.table.is_zst(res_ty) {
            return Ok(jsast::undefined());
        }
    }
    cx.expr_of(*raw)
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RBlockId, RTerm};
    use mires_jsast::jsast;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, HostPayload, InlineHint, ItemId, Signature,
        TypeId,
    };
    use mires_object::jir::types::{
        EnumRepr, FieldDescriptor, FieldKey, HeapAllocator, JsFacts, LayoutFacts, StructCandidate,
        TransparentField, TypeDescriptor, TypeKind, VariantDescriptor,
    };
    use mires_object::opts::Opts;
    use test_node::Node;

    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::host::{lower_call, DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::TestLowerConfig;
    use crate::lower::plan::{Plan, NO_ORIGIN};
    use crate::lower::{CommittedReprBundle, WholeProgramPlans};

    const RUNTIME: &str = include_str!("../../../../runtime/shim.js");

    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const I32: TypeId = TypeId(3);
    const HANDLE: TypeId = TypeId(4);
    const INDIRECT_COPY: TypeId = TypeId(5);
    const INDIRECT_DROP: TypeId = TypeId(6);
    const DIRECT_DROP: TypeId = TypeId(7);
    const ZST_DROP: TypeId = TypeId(8);
    const GUARD_WRAP: TypeId = TypeId(9);
    const NATIVE_STRING: TypeId = TypeId(10);
    const NATIVE_VEC_I32: TypeId = TypeId(11);
    const NATIVE_VEC_DROP: TypeId = TypeId(12);
    const BOX_I32: TypeId = TypeId(20);
    const BOX_INDIRECT: TypeId = TypeId(21);
    const BOX_UNIT: TypeId = TypeId(22);
    const CLOSURE_TY: TypeId = TypeId(30);
    const REF_I32: TypeId = TypeId(31);
    const TUPLE_REF_I32: TypeId = TypeId(32);
    const FN_DEF_TY: TypeId = TypeId(33);
    const OPT_TAG: TypeId = TypeId(40);
    const OPT_INT_TAG: TypeId = TypeId(41);
    const OPT_NULL_NICHE: TypeId = TypeId(42);
    const OPT_SENTINEL: TypeId = TypeId(43);
    const OPT_UNIT_TAG: TypeId = TypeId(44);

    fn def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: n,
        }
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: u128::from(n),
        }
    }

    fn base_desc(
        id: TypeId,
        kind: TypeKind,
        is_indirect: bool,
        needs_drop: bool,
        zst: bool,
    ) -> TypeDescriptor {
        let mut layout = if zst {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
        };
        if needs_drop {
            layout.drop = mires_object::jir::types::DropKind::Structural;
        }
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect,
                ..JsFacts::plain(id)
            },
        }
    }

    fn empty_summary() -> mires_object::jir::summary::ItemSummary {
        mires_object::jir::summary::ItemSummary::synthetic_available(
            mires_object::item::JsName::from("test_fn"),
            None,
        )
    }

    fn register_option(
        interns: &mut Interns,
        id: TypeId,
        inner: TypeId,
        repr: EnumRepr,
        transparent_field: bool,
    ) {
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let field_name = interns.intern_str("_0");
        let mut desc = base_desc(
            id,
            TypeKind::Adt {
                def: def(500 + id.0 as u64),
                args: vec![inner],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: if transparent_field {
                                        FieldKey::Transparent
                                    } else {
                                        FieldKey::Name(field_name)
                                    },
                                    ty: inner,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            matches!(
                repr,
                EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false })
                    | EnumRepr::Specialized(
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false }
                    )
            ),
            false,
            false,
        );
        let (wire_repr, spec_repr) = match repr {
            EnumRepr::Wire(w) => (w, None),
            EnumRepr::Specialized(s) => (
                mires_object::jir::types::WireEnumRepr::Tag {
                    fieldless: matches!(
                        s,
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true }
                    ),
                },
                Some(s),
            ),
        };
        desc.js.shape = mires_object::jir::types::JsShape::Enum(wire_repr);
        interns.intern_type(desc);
        if let Some(spec) = spec_repr {
            interns.types.set_specialized_enum_repr(id, spec);
        }
    }

    fn build_interns() -> Interns {
        let mut interns = Interns::default();
        interns.intern_type(base_desc(
            UNIT,
            TypeKind::Tuple(Vec::new()),
            false,
            false,
            true,
        ));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, false, false, false));
        interns.intern_type(base_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            HANDLE,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            INDIRECT_COPY,
            TypeKind::Adt {
                def: def(101),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            INDIRECT_DROP,
            TypeKind::Adt {
                def: def(102),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            DIRECT_DROP,
            TypeKind::Adt {
                def: def(103),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            ZST_DROP,
            TypeKind::Adt {
                def: def(104),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            true,
            true,
        ));
        // Transparent wrapper around non-drop `I32`, with its own `Drop` impl (`has_own_drop`).
        let mut guard = base_desc(
            GUARD_WRAP,
            TypeKind::Adt {
                def: def(105),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            true,
            false,
        );
        guard.layout.drop = mires_object::jir::types::DropKind::Own;
        guard.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: I32,
        });
        guard.js.peeled = I32;
        interns.intern_type(guard);

        // Native `String` whose drop becomes a no-op when `native_string_enabled` holds.
        let mut nstr = base_desc(
            NATIVE_STRING,
            TypeKind::Adt {
                def: def(106),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
            false,
        );
        nstr.struct_meta_mut().unwrap().candidate = StructCandidate::String;
        interns.intern_type(nstr);

        for (vec_id, elem_id, d) in [
            (NATIVE_VEC_I32, I32, 107),
            (NATIVE_VEC_DROP, INDIRECT_DROP, 108),
        ] {
            let mut nvec = base_desc(
                vec_id,
                TypeKind::Adt {
                    def: def(d),
                    args: vec![elem_id],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                true,
                true,
                false,
            );
            // Real `alloc::vec::Vec<T>` implements `Drop` (`DropKind::Own`), which
            // `ty_effectively_needs_drop` elides under `native_vec_enabled` when `T` needs no drop.
            nvec.layout.drop = mires_object::jir::types::DropKind::Own;
            nvec.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
            interns.intern_type(nvec);
        }

        register_box_and_option_types(&mut interns);
        interns
    }

    fn register_box_and_option_types(interns: &mut Interns) {
        for (box_id, inner) in [
            (BOX_I32, I32),
            (BOX_INDIRECT, INDIRECT_COPY),
            (BOX_UNIT, UNIT),
        ] {
            let mut hb = base_desc(
                box_id,
                TypeKind::Adt {
                    def: def(200),
                    args: vec![inner],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                false,
                false,
                false,
            );
            hb.js.transparent = Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: HANDLE,
            });
            hb.js.peeled = HANDLE;
            interns.intern_type(hb);
        }

        interns.intern_type(base_desc(
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            TUPLE_REF_I32,
            TypeKind::Tuple(vec![REF_I32]),
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            CLOSURE_TY,
            TypeKind::Closure {
                def: def(300),
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            true,
            false,
            false,
        ));
        let fn_sig = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![REF_I32],
            output: I32,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(base_desc(
            FN_DEF_TY,
            TypeKind::FnDef {
                def: def(301),
                sig: fn_sig,
                instance: None,
            },
            false,
            false,
            true,
        ));

        register_option(
            interns,
            OPT_TAG,
            I32,
            EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            false,
        );
        register_option(
            interns,
            OPT_INT_TAG,
            I32,
            EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: false,
            }),
            false,
        );
        register_option(
            interns,
            OPT_NULL_NICHE,
            INDIRECT_COPY,
            EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            }),
            true,
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));
        register_option(
            interns,
            OPT_SENTINEL,
            I32,
            EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::SentinelNiche {
                    none_variant: mires_object::jir::types::VariantIdx(0),
                    some_variant: mires_object::jir::types::VariantIdx(1),
                    some_field: mires_object::jir::types::FieldIdx(0),
                },
            ),
            true,
        );
        register_option(
            interns,
            OPT_UNIT_TAG,
            UNIT,
            EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: true }),
            true,
        );
    }

    fn lower_single_call(
        interns: &mut Interns,
        marker: &str,
        arg_specs: &[(TypeId, &str)],
        result_ty: TypeId,
        items: &ItemIndex,
        drop_glue: &DropGlueIndex,
        heap: Option<&HeapPlan>,
    ) -> Res<String> {
        let section = interns.intern_str(&format!("mires.host.{marker}"));
        let link_name = interns.intern_str(&format!("host_{marker}"));
        let sig = Signature {
            abi: AbiSignature {
                parameters: arg_specs.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: arg_specs.iter().map(|(ty, _)| *ty).collect(),
            result: result_ty,
        };
        let mut b = FuncBuilder::new(item(1), sig);
        let mut plan = Plan::default();
        let mut params = Vec::with_capacity(arg_specs.len());
        for (ty, name) in arg_specs {
            let v = b.param(*ty, NO_ORIGIN);
            plan.names.insert(v, (*name).to_owned());
            params.push(v);
        }
        let _call = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: item(2),
                    link_name,
                },
                args: params,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(2),
                    helpers: Vec::new(),
                }),
            },
            result_ty,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)]
            .all_ops()
            .next()
            .expect("host box call op");
        let summary = empty_summary();
        let opts = Opts::default();
        let plans = WholeProgramPlans {
            items,
            drop_glue,
            heap: heap.unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN),
            ..WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &plans,
                ..TestLowerConfig::default()
            },
        );
        lower_call(&mut cx, op).map(|expr| jsast::expr_to_string(&expr))
    }

    fn closure_items(arity: usize) -> ItemIndex {
        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(300),
                instantiation: CLOSURE_TY.0,
            },
            ItemEntry {
                name: "user_cb".to_owned(),
                params: Some(1 + arity),
                result: Some(I32),
                arguments: if arity == 1 {
                    vec![CLOSURE_TY, TUPLE_REF_I32]
                } else {
                    vec![CLOSURE_TY]
                },
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items
    }

    #[test]
    fn is_marker_matches_only_box_markers() {
        for m in [
            "boxnew",
            "boxref",
            "boxmut",
            "boxval",
            "boxtake",
            "boxdrop",
            "boxalive",
            "rawtojs",
            "rawfromjs",
            "opaquetojs",
            "opaquefromjs",
        ] {
            assert!(is_marker(m), "{m} should be recognized");
        }
        for m in [
            "box",
            "invoke",
            "callback0",
            "spawn",
            "objlit",
            "rawpack",
            "rawunpack",
        ] {
            assert!(!is_marker(m), "{m} should not be recognized");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test exercises boxnew lowering across indirect, direct, ZST, native String, and Vec drop callbacks"
    )]
    fn boxnew_lowers_with_appropriate_drop_callback() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(INDIRECT_DROP, "drop_indirect".to_owned());
        drop_glue.insert(DIRECT_DROP, "drop_direct".to_owned());
        drop_glue.insert(ZST_DROP, "drop_zst".to_owned());
        drop_glue.insert(GUARD_WRAP, "drop_guard".to_owned());
        drop_glue.insert(NATIVE_STRING, "drop_string".to_owned());
        drop_glue.insert(NATIVE_VEC_I32, "drop_vec_i32".to_owned());
        drop_glue.insert(NATIVE_VEC_DROP, "drop_vec_drop".to_owned());

        // Non-drop direct, indirect, and ZST values omit the drop argument entirely.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(I32, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(INDIRECT_COPY, "v")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(UNIT, "v")],
                BOX_UNIT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(undefined)"
        );

        // Indirect drop passes `$v` directly; direct drop wraps `$v` in a 1-element slot.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(INDIRECT_DROP, "v")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_indirect($v))"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(DIRECT_DROP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_direct({ $b: [$v], $o: 0 }))"
        );
        // Transparent drop wrapper over non-drop `i32` must keep its own drop glue.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(GUARD_WRAP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_guard({ $b: [$v], $o: 0 }))"
        );
        // ZST with Drop calls glue(undefined).
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(ZST_DROP, "v")],
                BOX_UNIT,
                &items,
                &drop_glue,
                None
            )
            .unwrap(),
            "__rt.box_new(undefined, () => drop_zst(undefined))"
        );

        // Native String and native Vec<Copy> skip drop registration when enabled (and raw allocs
        // are absent), while Vec<DropType> retains its drop glue.
        let native_heap = HeapPlan::default()
            .with_native_string(true)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_STRING, "s")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(s)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_VEC_I32, "xs")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(xs)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(NATIVE_VEC_DROP, "ys")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap)
            )
            .unwrap(),
            "__rt.box_new(ys, ($v) => drop_vec_drop($v))"
        );

        // Missing drop glue must decline cleanly.
        let empty_glue = DropGlueIndex::new();
        let err = lower_single_call(
            &mut interns,
            "boxnew",
            &[(INDIRECT_DROP, "v")],
            BOX_INDIRECT,
            &items,
            &empty_glue,
            None,
        )
        .expect_err("missing drop glue must decline");
        assert!(err.to_string().contains("no drop glue"), "{err}");

        // Own-drop wrapper retains drop glue even when native String/Vec drop elision is active.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(GUARD_WRAP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                Some(&native_heap),
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_guard({ $b: [$v], $o: 0 }))"
        );

        // Transparent struct over non-drop `I32` + `ZST_DROP` must retain its drop callback
        // even though `peeled` (`I32`) does not need drop.
        const TRANS_ZST_DROP: TypeId = TypeId(90);
        const TUPLE_I32_NSTR: TypeId = TypeId(91);
        let mut trans_zst = base_desc(
            TRANS_ZST_DROP,
            TypeKind::Adt {
                def: def(190),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: ZST_DROP,
                            offset: 0,
                        },
                    ]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            true,
            false,
        );
        trans_zst.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: I32,
        });
        trans_zst.js.peeled = I32;
        interns.intern_type(trans_zst);
        interns.intern_type(base_desc(
            TUPLE_I32_NSTR,
            TypeKind::Tuple(vec![I32, NATIVE_STRING]),
            true,
            true,
            false,
        ));
        drop_glue.insert(TRANS_ZST_DROP, "drop_trans_zst".to_owned());
        drop_glue.insert(TUPLE_I32_NSTR, "drop_tuple_nstr".to_owned());

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(TRANS_ZST_DROP, "v")],
                BOX_I32,
                &items,
                &drop_glue,
                Some(&native_heap),
            )
            .unwrap(),
            "__rt.box_new(v, ($v) => drop_trans_zst({ $b: [$v], $o: 0 }))"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(TUPLE_I32_NSTR, "t")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                Some(&native_heap),
            )
            .unwrap(),
            "__rt.box_new(t)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(TUPLE_I32_NSTR, "t")],
                BOX_INDIRECT,
                &items,
                &drop_glue,
                None,
            )
            .unwrap(),
            "__rt.box_new(t, ($v) => drop_tuple_nstr($v))"
        );
    }

    #[test]
    fn boxref_and_boxmut_lower_for_direct_indirect_zst_and_fallback_handle() {
        let mut interns = build_interns();
        let items = closure_items(1);
        let glue = DropGlueIndex::new();

        // Direct i32 passes a slot pointing into `$c["$v"]`.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxmut",
                &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_mut(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );

        // Indirect struct passes `$c.$v` directly.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(BOX_INDIRECT, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, $c.$v))"
        );

        // ZST inner type passes `undefined`.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxmut",
                &[(BOX_UNIT, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_mut(cell, ($c) => user_cb(env, undefined))"
        );

        // Fallback when `cell` is a bare `HostHandle` resolves `T` from the closure's `(&T,)` arg.
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(HANDLE, "cell"), (CLOSURE_TY, "env")],
                I32,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => user_cb(env, { $b: $c, $o: \"$v\" }))"
        );

        // FnDef item (such as `Clone::clone`) has no closure environment argument.
        let mut fn_items = closure_items(1);
        fn_items.insert(
            ItemId {
                definition: def(301),
                instantiation: FN_DEF_TY.0,
            },
            ItemEntry {
                name: "clone_i32".to_owned(),
                params: Some(1),
                result: Some(I32),
                arguments: vec![REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxref",
                &[(HANDLE, "cell"), (FN_DEF_TY, "f")],
                I32,
                &fn_items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_ref(cell, ($c) => clone_i32({ $b: $c, $o: \"$v\" }))"
        );

        // Wrong closure arity must decline cleanly.
        let bad_items = closure_items(0);
        let err = lower_single_call(
            &mut interns,
            "boxref",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &bad_items,
            &glue,
            None,
        )
        .expect_err("zero-arity closure must decline");
        assert!(err.to_string().contains("exactly one"), "{err}");
    }

    #[test]
    fn boxtake_supports_all_option_enum_representations() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? { TAG: \"Some\", _0: $t0.value } : { TAG: \"None\" }"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_INT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? { TAG: 1, _0: $t0.value } : { TAG: 0 }"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_INDIRECT, "cell")],
                OPT_NULL_NICHE,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? $t0.value : null"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_I32, "cell")],
                OPT_SENTINEL,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? $t0.value : $sn"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxtake",
                &[(BOX_UNIT, "cell")],
                OPT_UNIT_TAG,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "$t0 = __rt.box_take(cell), $t0.ok ? \"Some\" : \"None\""
        );

        let err = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            I32,
            &items,
            &glue,
            None,
        )
        .expect_err("non-Option result must decline");
        assert!(err.to_string().contains("Option<T>"), "{err}");
    }

    #[test]
    fn boxdrop_and_boxalive_lower_and_check_arity() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxdrop",
                &[(BOX_I32, "cell")],
                UNIT,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_drop(cell)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxalive",
                &[(BOX_I32, "cell")],
                BOOL,
                &items,
                &glue,
                None
            )
            .unwrap(),
            "__rt.box_alive(cell)"
        );
        assert!(
            lower_single_call(&mut interns, "boxdrop", &[], UNIT, &items, &glue, None).is_err()
        );
        assert!(
            lower_single_call(&mut interns, "boxalive", &[], BOOL, &items, &glue, None).is_err()
        );
    }

    #[test]
    fn lowered_host_box_js_executes_against_runtime_shim_in_node() {
        let mut interns = build_interns();
        let items = closure_items(1);
        let mut glue = DropGlueIndex::new();
        glue.insert(DIRECT_DROP, "drop_direct".to_owned());
        glue.insert(INDIRECT_DROP, "drop_indirect".to_owned());
        glue.insert(ZST_DROP, "drop_zst".to_owned());

        let js_new_direct = lower_single_call(
            &mut interns,
            "boxnew",
            &[(DIRECT_DROP, "v")],
            BOX_I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_ref_direct = lower_single_call(
            &mut interns,
            "boxref",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_mut_direct = lower_single_call(
            &mut interns,
            "boxmut",
            &[(BOX_I32, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_tag = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            OPT_TAG,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_sentinel = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_I32, "cell")],
            OPT_SENTINEL,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_new_indirect = lower_single_call(
            &mut interns,
            "boxnew",
            &[(INDIRECT_DROP, "v")],
            BOX_INDIRECT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_mut_indirect = lower_single_call(
            &mut interns,
            "boxmut",
            &[(BOX_INDIRECT, "cell"), (CLOSURE_TY, "env")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_drop = lower_single_call(
            &mut interns,
            "boxdrop",
            &[(BOX_INDIRECT, "cell")],
            UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_alive = lower_single_call(
            &mut interns,
            "boxalive",
            &[(BOX_INDIRECT, "cell")],
            BOOL,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_new_zst = lower_single_call(
            &mut interns,
            "boxnew",
            &[(ZST_DROP, "v")],
            BOX_UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        let js_take_zst = lower_single_call(
            &mut interns,
            "boxtake",
            &[(BOX_UNIT, "cell")],
            OPT_UNIT_TAG,
            &items,
            &glue,
            None,
        )
        .unwrap();

        let script = format!(
            r#"{RUNTIME}
const $sn = {{}};
let directDrops = [];
let indirectDrops = [];
let zstDrops = 0;
function drop_direct(slot) {{ directDrops.push(slot.$b[slot.$o]); }}
function drop_indirect(obj) {{ indirectDrops.push(obj.count); }}
function drop_zst(u) {{ if (u !== undefined) throw new Error("expected undefined"); zstDrops += 1; }}
function assert(cond, msg) {{ if (!cond) throw new Error("assert failed: " + msg); }}

// 1. Direct slot box: read, nested read, mutate via slot, take, idempotent empty take.
{{
  let $t0;
  let v = 10;
  let cell = {js_new_direct};
  assert({js_alive} === true, "direct alive");
  let user_cb = (env, slot) => slot.$b[slot.$o] + env;
  let env = 5;
  assert(({js_ref_direct}) === 15, "direct ref read");
  user_cb = (env, slot) => {{ slot.$b[slot.$o] += env; return slot.$b[slot.$o]; }};
  assert(({js_mut_direct}) === 15, "direct mut write");

  // Re-entrancy throws while mutably borrowed.
  let threw = false;
  user_cb = (_env, _slot) => {{
    try {{ return {js_ref_direct}; }} catch (e) {{ threw = e.message.includes("already mutably borrowed"); return 0; }}
  }};
  {js_mut_direct};
  assert(threw, "reentrant ref inside mut must throw");

  let opt1 = ({js_take_tag});
  assert(opt1.TAG === "Some" && opt1._0 === 15, "first take Some(15)");
  assert({js_alive} === false, "dead after take");
  let opt2 = ({js_take_tag});
  assert(opt2.TAG === "None", "second take None");
  assert(directDrops.length === 0, "take must not run drop");
}}

// 2. Direct drop_now runs drop_direct with slot and is idempotent.
{{
  let v = 99;
  let cell = {js_new_direct};
  {js_drop};
  {js_drop};
  assert(directDrops.length === 1 && directDrops[0] === 99, "direct drop ran once with 99");
}}

// 3. SentinelNiche take preserves null/undefined inner values distinct from $sn.
{{
  let $t0;
  let v = null;
  let cell = {js_new_direct};
  let taken = ({js_take_sentinel});
  assert(taken === null, "Some(null) preserved");
  assert(({js_take_sentinel}) === $sn, "empty take yields $sn");
}}

// 4. Indirect struct box: mutate in place, drop_now observes mutated object.
{{
  let v = {{ count: 1 }};
  let cell = {js_new_indirect};
  let env = 41;
  let user_cb = (env, obj) => {{ obj.count += env; return obj.count; }};
  assert(({js_mut_indirect}) === 42, "indirect mut write");
  {js_drop};
  {js_drop};
  assert(indirectDrops.length === 1 && indirectDrops[0] === 42, "indirect drop ran once with 42");
  assert({js_alive} === false, "indirect dead after drop");
}}

// 5. ZST box tracks alive/take and drop cleanly.
{{
  let $t0;
  let cell = {js_new_zst};
  assert({js_alive} === true, "zst alive");
  assert(({js_take_zst}) === "Some", "zst take Some");
  assert(({js_take_zst}) === "None", "zst take None");
  assert(zstDrops === 0, "zst take does not drop");
  cell = {js_new_zst};
  {js_drop};
  {js_drop};
  assert(zstDrops === 1, "zst drop ran once");
}}
console.log("HOST_BOX_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "HOST_BOX_NODE_OK"
        );
    }

    #[test]
    fn rawtojs_and_rawfromjs_lower_directly_for_indirect_direct_and_zst() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        // `rawtojs`: indirect & direct pass through directly, ZST lowers to `undefined`.
        let js_to_indirect = lower_single_call(
            &mut interns,
            "rawtojs",
            &[(INDIRECT_COPY, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_indirect, "val");

        let js_to_direct = lower_single_call(
            &mut interns,
            "rawtojs",
            &[(I32, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_direct, "val");

        let js_to_zst = lower_single_call(
            &mut interns,
            "rawtojs",
            &[(UNIT, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_zst, "undefined");

        // `rawfromjs`: indirect & direct recover directly, ZST lowers to `undefined`.
        let js_from_indirect = lower_single_call(
            &mut interns,
            "rawfromjs",
            &[(HANDLE, "raw")],
            INDIRECT_COPY,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_indirect, "raw");

        let js_from_direct = lower_single_call(
            &mut interns,
            "rawfromjs",
            &[(HANDLE, "raw")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_direct, "raw");

        let js_from_zst = lower_single_call(
            &mut interns,
            "rawfromjs",
            &[(HANDLE, "raw")],
            UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_zst, "undefined");

        // Wrong arity must decline cleanly.
        assert!(
            lower_single_call(&mut interns, "rawtojs", &[], HANDLE, &items, &glue, None).is_err()
        );
        assert!(
            lower_single_call(&mut interns, "rawfromjs", &[], I32, &items, &glue, None).is_err()
        );
        assert!(lower_single_call(
            &mut interns,
            "rawfromjs",
            &[(HANDLE, "raw"), (HANDLE, "extra")],
            I32,
            &items,
            &glue,
            None,
        )
        .is_err());

        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
{{
  const val = {{ total: 32 }};
  const raw = {js_to_indirect};
  const recovered = {js_from_indirect};
  assert.strictEqual(recovered, val);
  assert.equal(recovered.total, 32);
}}
{{
  const val = 42;
  const raw = {js_to_direct};
  const recovered = {js_from_direct};
  assert.equal(recovered, 42);
}}
{{
  const val = undefined;
  const raw = {js_to_zst};
  assert.strictEqual(raw, undefined);
  assert.strictEqual({js_from_zst}, undefined);
}}
console.log("RAW_TO_FROM_JS_OK");
"#
        );
        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "RAW_TO_FROM_JS_OK"
        );
    }

    #[test]
    fn opaquetojs_and_opaquefromjs_lower_directly_for_indirect_direct_and_zst() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();

        let js_to_indirect = lower_single_call(
            &mut interns,
            "opaquetojs",
            &[(INDIRECT_COPY, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_indirect, "val");

        let js_to_direct = lower_single_call(
            &mut interns,
            "opaquetojs",
            &[(I32, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_direct, "val");

        let js_to_zst = lower_single_call(
            &mut interns,
            "opaquetojs",
            &[(UNIT, "val")],
            HANDLE,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_to_zst, "undefined");

        let js_from_indirect = lower_single_call(
            &mut interns,
            "opaquefromjs",
            &[(HANDLE, "raw")],
            INDIRECT_COPY,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_indirect, "raw");

        let js_from_direct = lower_single_call(
            &mut interns,
            "opaquefromjs",
            &[(HANDLE, "raw")],
            I32,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_direct, "raw");

        let js_from_zst = lower_single_call(
            &mut interns,
            "opaquefromjs",
            &[(HANDLE, "raw")],
            UNIT,
            &items,
            &glue,
            None,
        )
        .unwrap();
        assert_eq!(js_from_zst, "undefined");

        assert!(
            lower_single_call(&mut interns, "opaquetojs", &[], HANDLE, &items, &glue, None)
                .is_err()
        );
        assert!(
            lower_single_call(&mut interns, "opaquefromjs", &[], I32, &items, &glue, None).is_err()
        );
        assert!(lower_single_call(
            &mut interns,
            "opaquefromjs",
            &[(HANDLE, "raw"), (HANDLE, "extra")],
            I32,
            &items,
            &glue,
            None,
        )
        .is_err());
    }

    #[test]
    fn boxval_lowers_directly_for_primitives_zst_and_native_string() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let glue = DropGlueIndex::new();
        let heap_nstr = HeapPlan::default().with_native_string(true);

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                I32,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_val(cell)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                UNIT,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_val(cell), undefined"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                NATIVE_STRING,
                &items,
                &glue,
                Some(&heap_nstr),
            )
            .unwrap(),
            "__rt.box_val_nstr(cell)"
        );
        assert!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                NATIVE_STRING,
                &items,
                &glue,
                None,
            )
            .is_err(),
            "String without native_string_enabled must not intercept boxval"
        );
        assert!(
            lower_single_call(
                &mut interns,
                "boxval",
                &[(HANDLE, "cell")],
                INDIRECT_COPY,
                &items,
                &glue,
                Some(&heap_nstr),
            )
            .is_err(),
            "arbitrary indirect struct must fall back to Clone::clone"
        );
    }

    #[test]
    fn host_box_op_try_from_matches_is_host_box_and_round_trips() {
        for &intrinsic in HostIntrinsic::ALL {
            let parsed = HostBoxOp::try_from(intrinsic);
            assert_eq!(
                parsed.is_ok(),
                intrinsic.is_host_box(),
                "HostBoxOp::try_from({intrinsic:?}) diverged from HostIntrinsic::is_host_box"
            );
            match parsed {
                Ok(op) => assert_eq!(op.intrinsic(), intrinsic),
                Err(other) => assert_eq!(other, intrinsic),
            }
        }
    }

    #[test]
    fn two_arg_box_new_lowers_to_box_replace_with_drop_glue_and_runs_in_node() {
        let mut interns = build_interns();
        let items = ItemIndex::new();
        let mut glue = DropGlueIndex::new();
        glue.insert(INDIRECT_DROP, "drop_cb".to_owned());

        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(I32, "val"), (HANDLE, "prev")],
                HANDLE,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_replace(prev, val)"
        );
        assert_eq!(
            lower_single_call(
                &mut interns,
                "boxnew",
                &[(INDIRECT_DROP, "val"), (HANDLE, "prev")],
                HANDLE,
                &items,
                &glue,
                None,
            )
            .unwrap(),
            "__rt.box_replace(prev, val, ($v) => drop_cb($v))"
        );

        let script = r#"
            const sentinel = Symbol.for("react.memo_cache_sentinel");
            const dropped = [];
            const d1 = (v) => dropped.push("d1:" + v);
            const d2 = (v) => dropped.push("d2:" + v);
            // 1. Sentinel allocates a fresh HostBox.
            const b1 = globalThis.__rt.box_replace(sentinel, "v1", d1);
            if (!b1 || b1.$v !== "v1" || b1.$b !== 0) throw new Error("bad b1");
            // 2. Existing unborrowed HostBox updates in place, preserves ===, drops old value.
            const b2 = globalThis.__rt.box_replace(b1, "v2", d2);
            if (b2 !== b1) throw new Error("expected === identity");
            if (b2.$v !== "v2" || dropped.join(",") !== "d1:v1") throw new Error("bad replace");
            // 3. Borrowed HostBox falls back cleanly to a fresh box without clobbering active borrow.
            b2.$b = 1;
            const b3 = globalThis.__rt.box_replace(b2, "v3", d1);
            if (b3 === b2 || b3.$v !== "v3" || b2.$v !== "v2") throw new Error("bad borrowed fallback");
        "#;
        let combined = format!("{RUNTIME}\n{script}");
        let output = test_node::run(Node::Stdin(&combined)).expect("node executes");
        assert!(
            output.status.success(),
            "box_replace Node check failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn boxnew_elides_drop_callback_for_committed_rcfree_types() {
        use std::collections::BTreeMap;

        use mires_object::item::JsName;
        use mires_object::jir::semantic::StandardOperation;

        const RC_U32: TypeId = TypeId(95);

        let mut interns = build_interns();
        let mut rc_desc = base_desc(
            RC_U32,
            TypeKind::Adt {
                def: def(195),
                args: vec![I32],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
            false,
        );
        rc_desc.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(rc_desc);

        let mut items = ItemIndex::new();
        items.insert(
            item(195),
            ItemEntry {
                name: "rc_u32_new".to_owned(),
                params: Some(1),
                result: Some(RC_U32),
                arguments: vec![I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcNew),
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(RC_U32, "drop_rc_u32".to_owned());

        let mut rc_ops = BTreeMap::new();
        rc_ops.insert(
            JsName::new("rc_u32_new".to_owned()),
            crate::plan::rc_cell::RcCellInlineOp {
                op: StandardOperation::RcNew,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                }),
                rc_direct: false,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );

        let section = interns.intern_str("mires.host.boxnew");
        let link_name = interns.intern_str("host_boxnew");
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![RC_U32],
            result: HANDLE,
        };
        let mut b = FuncBuilder::new(item(1), sig);
        let mut plan = Plan::default();
        let v = b.param(RC_U32, NO_ORIGIN);
        plan.names.insert(v, "rc".to_owned());
        let _call = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: item(2),
                    link_name,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(2),
                    helpers: Vec::new(),
                }),
            },
            HANDLE,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)]
            .all_ops()
            .next()
            .expect("boxnew call op");
        let summary = empty_summary();
        let opts = Opts::default();

        // Without rcfree, retains drop callback.
        let plain_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            ..WholeProgramPlans::default()
        };
        let mut cx_plain = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &plain_plans,
                ..TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_plain, op).unwrap()),
            "__rt.box_new(rc, ($v) => drop_rc_u32($v))"
        );

        // With committed rcfree, elides drop callback.
        let rcfree_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            ..WholeProgramPlans::default()
        };
        let mut cx_rcfree = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &rcfree_plans,
                ..TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_rcfree, op).unwrap()),
            "__rt.box_new(rc)"
        );
    }

    #[test]
    fn boxval_rejects_non_rcfree_transparent_rc_and_accepts_committed_rcfree() {
        use crate::item::JsName;
        use crate::jir::semantic::StandardOperation;
        use crate::lower::js::host::ItemEntry;
        use crate::lower::CommittedReprBundle;

        let mut interns = build_interns();
        let drop_glue = DropGlueIndex::new();
        let items = ItemIndex::new();
        let summary = empty_summary();
        let opts = Opts::default();
        let plain_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            ..WholeProgramPlans::default()
        };

        // Regression: a transparent `Rc<T>` peeling to a raw pointer MUST NOT intercept
        // `boxval` unless it is committed to `rcfree` (skipping `Rc::clone` underflows `strong`).
        let mut rc_trans_desc = base_desc(
            TypeId(902),
            TypeKind::Adt {
                def: def(902),
                args: vec![I32],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(mires_object::jir::StrId(0)),
                        ty: TypeId(903),
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            false,
            true,
            false,
        );
        rc_trans_desc.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: TypeId(903),
        });
        rc_trans_desc.js.peeled = TypeId(903);
        interns.intern_type(base_desc(
            TypeId(903),
            TypeKind::RawPointer {
                pointee: I32,
                mutable: false,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(rc_trans_desc);

        let boxval_section = interns.intern_str("mires.host.boxval");
        let boxval_link = interns.intern_str("host_boxval_rc");
        let mut b_val = FuncBuilder::new(
            item(9),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![HANDLE],
                result: TypeId(902),
            },
        );
        let mut plan_val = Plan::default();
        let c = b_val.param(HANDLE, NO_ORIGIN);
        plan_val.names.insert(c, "cell".to_owned());
        let _bv = b_val.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::repr::RCallee::Direct {
                    item: item(10),
                    link_name: boxval_link,
                },
                args: vec![c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: boxval_section,
                    def: def(10),
                    helpers: Vec::new(),
                }),
            },
            TypeId(902),
            NO_ORIGIN,
        );
        b_val.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func_val = b_val.finish();
        let op_val = func_val.blocks[RBlockId(0)]
            .all_ops()
            .next()
            .expect("boxval call op");
        let mut cx_plain_bv = JsCx::for_test(
            &func_val,
            &plan_val,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &plain_plans,
                ..TestLowerConfig::default()
            },
        );
        assert!(
            !can_intercept_boxval(&cx_plain_bv, op_val),
            "non-rcfree transparent Rc<T> peeling to RawPointer MUST NOT intercept boxval"
        );
        assert!(lower_call(&mut cx_plain_bv, op_val).is_err());

        // When committed to `rcfree`, `Rc::clone` is identity so `boxval` lowers to `__rt.box_val`.
        let mut items_rc2 = items.clone();
        items_rc2.insert(
            item(910),
            ItemEntry {
                name: "rc_trans_clone".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcClone),
                arguments: vec![TypeId(903)],
                result: Some(TypeId(902)),
            },
        );
        let mut rc_ops2 = std::collections::BTreeMap::new();
        rc_ops2.insert(
            JsName::new("rc_trans_clone".to_owned()),
            crate::plan::rc_cell::RcCellInlineOp {
                op: StandardOperation::RcClone,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        let rcfree_plans2 = WholeProgramPlans {
            items: &items_rc2,
            drop_glue: &drop_glue,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops2),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            ..WholeProgramPlans::default()
        };
        let mut cx_rcfree_bv = JsCx::for_test(
            &func_val,
            &plan_val,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &rcfree_plans2,
                ..TestLowerConfig::default()
            },
        );
        assert!(can_intercept_boxval(&cx_rcfree_bv, op_val));
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_rcfree_bv, op_val).unwrap()),
            "__rt.box_val(cell)"
        );
    }

    #[test]
    fn inlines_readonly_boxref_and_keeps_boxmut_and_effectful_boxref_guarded() {
        use std::collections::BTreeSet;
        use std::sync::Arc;

        use crate::item::JsName;
        use crate::lower::js::host::ItemEntry;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntWidth, NominalAbi, PinnedBoundary, StructMeta,
        };

        let mut interns = build_interns();
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_box_marker = interns.intern_str("box_marker");
        let s_field_x = interns.intern_str("x");
        let s_state = interns.intern_str("State");

        let t_u32 = TypeId(910);
        let t_state = TypeId(911);
        let t_ref_state = TypeId(912);
        let t_mut_state = TypeId(913);
        let t_box = TypeId(914);
        let t_cl_ro = TypeId(915);
        let t_cl_eff = TypeId(916);

        interns.intern_type(base_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_state,
            TypeKind::Adt {
                def: def(911),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_state,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_field_x),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_ref_state,
            TypeKind::Reference {
                pointee: t_state,
                mutable: false,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_mut_state,
            TypeKind::Reference {
                pointee: t_state,
                mutable: true,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_box,
            TypeKind::Adt {
                def: def(914),
                args: vec![t_state],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Opaque,
            },
            false,
            false,
            false,
        ));
        let cl_ro_def = def(915);
        let cl_eff_def = def(916);
        interns.intern_type(base_desc(
            t_cl_ro,
            TypeKind::Closure {
                def: cl_ro_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            false,
            false,
            true,
        ));
        interns.intern_type(base_desc(
            t_cl_eff,
            TypeKind::Closure {
                def: cl_eff_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            false,
            false,
            true,
        ));

        let mut items = ItemIndex::new();
        for (cl_def, cl_ty, name) in [
            (cl_ro_def, t_cl_ro, "ro_reader"),
            (cl_eff_def, t_cl_eff, "eff_reader"),
        ] {
            items.insert(
                ItemId {
                    definition: cl_def,
                    instantiation: cl_ty.0,
                },
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(2),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: true,
                    standard: None,
                    arguments: vec![cl_ty, t_ref_state],
                    result: Some(t_u32),
                },
            );
        }
        let drop_glue = DropGlueIndex::new();
        let ro_callees = Arc::new(BTreeSet::from([JsName::new("ro_reader".to_owned())]));
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            readonly_callees: Some(&ro_callees),
            ..WholeProgramPlans::default()
        };

        let mut b = FuncBuilder::new(
            item(920),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![t_box],
                result: t_u32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let mut plan = Plan::default();
        let cell = b.param(t_box, NO_ORIGIN);
        plan.names.insert(cell, "cell".to_owned());
        let cl_ro = b.op(e, OpKind::Const(ConstTree::Unit), t_cl_ro, NO_ORIGIN);
        let cl_eff = b.op(e, OpKind::Const(ConstTree::Unit), t_cl_eff, NO_ORIGIN);
        let mk_box_call = |h: u64, section, cl| OpKind::Call {
            callee: crate::jir::repr::RCallee::Direct {
                item: item(h),
                link_name: s_box_marker,
            },
            args: vec![cell, cl],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: def(h),
                helpers: Vec::new(),
            }),
        };
        let _r_ro = b.op(e, mk_box_call(921, s_boxref, cl_ro), t_u32, NO_ORIGIN);
        let _r_eff = b.op(e, mk_box_call(922, s_boxref, cl_eff), t_u32, NO_ORIGIN);
        let r_mut = b.op(e, mk_box_call(923, s_boxmut, cl_ro), t_u32, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(r_mut)));
        let func = b.finish();
        let opts = Opts::default();
        let summary = empty_summary();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &plans,
                ..TestLowerConfig::default()
            },
        );
        let op_ro = &func.blocks[e].plain_ops[2];
        let op_eff = &func.blocks[e].plain_ops[3];
        let op_mut = &func.blocks[e].plain_ops[4];

        let js_ro = jsast::expr_to_string(&lower_call(&mut cx, op_ro).unwrap());
        assert!(
            !js_ro.contains("__rt.box_ref")
                && !js_ro.contains("=>")
                && js_ro.contains("ro_reader(")
                && js_ro.contains("typeof")
                && js_ro.contains("__rt.box_val("),
            "readonly box_ref must inline without closure or __rt.box_ref: {js_ro}"
        );
        let js_eff = jsast::expr_to_string(&lower_call(&mut cx, op_eff).unwrap());
        assert!(
            js_eff.contains("__rt.box_ref"),
            "non-readonly box_ref must keep __rt.box_ref borrow guard: {js_eff}"
        );
        let js_mut = jsast::expr_to_string(&lower_call(&mut cx, op_mut).unwrap());
        assert!(
            js_mut.contains("__rt.box_mut"),
            "box_mut must always keep __rt.box_mut borrow guard: {js_mut}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers active and fail-closed fallback lowering for all 12 UnboxBoxMarker variants (String, Option<String>, rc_direct/!rc_direct Rc, Option<Rc>)"
    )]
    fn unbox_box_marker_lowers_unboxed_string_option_rc_and_falls_back_when_disabled() {
        use crate::item::JsName;
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, NominalAbi, PinnedBoundary, StructMeta,
            VariantIdx, WireEnumRepr,
        };

        let mut interns = build_interns();
        let t_rc_dir = TypeId(950);
        let t_rc_ind = TypeId(951);
        let t_opt_str = TypeId(952);
        let t_opt_rc_dir = TypeId(953);
        let t_opt_rc_ind = TypeId(954);
        let t_ref_rc_dir = TypeId(955);
        let t_ref_rc_ind = TypeId(956);

        let mk_rc = |id: TypeId, is_indirect: bool, hash: u64| {
            let mut d = base_desc(
                id,
                TypeKind::Adt {
                    def: def(hash),
                    args: vec![I32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                is_indirect,
                true,
                false,
            );
            d.layout.drop = mires_object::jir::types::DropKind::Own;
            d
        };
        interns.intern_type(mk_rc(t_rc_dir, false, 950));
        interns.intern_type(mk_rc(t_rc_ind, true, 951));
        interns.intern_type(base_desc(
            t_ref_rc_dir,
            TypeKind::Reference {
                pointee: t_rc_dir,
                mutable: false,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_ref_rc_ind,
            TypeKind::Reference {
                pointee: t_rc_ind,
                mutable: false,
            },
            false,
            false,
            false,
        ));

        let register_std_null_niche_opt = |ins: &mut Interns, id: TypeId, inner: TypeId| {
            let none_name = ins.intern_str("None");
            let some_name = ins.intern_str("Some");
            let mut d = base_desc(
                id,
                TypeKind::Adt {
                    def: def(960 + id.0 as u64),
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: none_name,
                                fields: mires_object::index_vec::IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: some_name,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: FieldKey::Transparent,
                                        ty: inner,
                                        offset: 0,
                                    },
                                ]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Option,
                        },
                    },
                },
                false,
                false,
                false,
            );
            d.js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            ins.intern_type(d);
            ins.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        };
        register_std_null_niche_opt(&mut interns, t_opt_str, NATIVE_STRING);
        register_std_null_niche_opt(&mut interns, t_opt_rc_dir, t_rc_dir);
        register_std_null_niche_opt(&mut interns, t_opt_rc_ind, t_rc_ind);

        let s_rawtojs = interns.intern_str("mires.host.rawtojs");
        let s_rawfromjs = interns.intern_str("mires.host.rawfromjs");
        let s_boxval = interns.intern_str("mires.host.boxval");
        let s_link = interns.intern_str("__mires_react_memo");

        let mut items = ItemIndex::new();
        items.insert(
            item(970),
            ItemEntry {
                name: "rc_dir_clone".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcClone),
                arguments: vec![t_ref_rc_dir],
                result: Some(t_rc_dir),
            },
        );
        items.insert(
            item(971),
            ItemEntry {
                name: "rc_ind_clone".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcClone),
                arguments: vec![t_ref_rc_ind],
                result: Some(t_rc_ind),
            },
        );
        let mut rc_ops = std::collections::BTreeMap::new();
        for (name, rc_direct) in [("rc_dir_clone", true), ("rc_ind_clone", false)] {
            rc_ops.insert(
                JsName::new(name.to_owned()),
                crate::plan::rc_cell::RcCellInlineOp {
                    op: StandardOperation::RcClone,
                    payload_indirect: false,
                    payload_zst: false,
                    rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                        indirect: false,
                        zst: false,
                    }),
                    rc_direct,
                    guard_direct: false,
                    lock_ok_repr: None,
                },
            );
        }
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(NATIVE_STRING, "drop_string".to_owned());
        drop_glue.insert(t_rc_dir, "drop_rc_dir".to_owned());
        drop_glue.insert(t_rc_ind, "drop_rc_ind".to_owned());

        let heap_nstr = HeapPlan::default().with_native_string(true);
        let heap_off = HeapPlan::default();
        let active_nstr_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            heap: &heap_nstr,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            ..WholeProgramPlans::default()
        };
        let active_off_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            heap: &heap_off,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            ..WholeProgramPlans::default()
        };
        let plain_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            heap: &heap_nstr,
            ..WholeProgramPlans::default()
        };
        let opts = Opts::default();
        let summary = empty_summary();

        let lower_marker_op = |section,
                               marker: UnboxBoxMarker,
                               arg_ty: TypeId,
                               res_ty: TypeId,
                               plans: &WholeProgramPlans<'_>|
         -> (bool, Result<String, crate::jir::decline::Decline>) {
            let mut b = FuncBuilder::new(
                item(980),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![arg_ty],
                    result: res_ty,
                },
            );
            let mut plan = Plan::default();
            let p = b.param(arg_ty, NO_ORIGIN);
            plan.names.insert(p, "x".to_owned());
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: ItemId {
                            definition: marker.def_id(),
                            instantiation: 0,
                        },
                        link_name: s_link,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: marker.def_id(),
                        helpers: Vec::new(),
                    }),
                },
                res_ty,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            let func = b.finish();
            let op = func.blocks[RBlockId(0)].all_ops().next().unwrap();
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                TestLowerConfig {
                    plans,
                    ..TestLowerConfig::default()
                },
            );
            let intercept = can_intercept_boxval(&cx, op);
            let js = lower_call(&mut cx, op).map(|e| jsast::expr_to_string(&e));
            (intercept, js)
        };

        // 1. NativeString active vs fallback.
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::NativeStringNew,
                NATIVE_STRING,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x.s"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::NativeStringVal,
                HANDLE,
                NATIVE_STRING,
                &active_nstr_plans,
            ),
            (true, Ok("{ s: x, cap: x.length }".to_owned()))
        );
        assert_eq!(
            lower_marker_op(
                s_rawfromjs,
                UnboxBoxMarker::NativeStringRef,
                HANDLE,
                NATIVE_STRING,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "{ s: x, cap: x.length }"
        );
        assert!(lower_marker_op(
            s_rawtojs,
            UnboxBoxMarker::NativeStringNew,
            NATIVE_STRING,
            HANDLE,
            &active_off_plans,
        )
        .1
        .unwrap()
        .starts_with("__rt.box_new(x"));
        assert!(
            !lower_marker_op(
                s_boxval,
                UnboxBoxMarker::NativeStringVal,
                HANDLE,
                NATIVE_STRING,
                &active_off_plans,
            )
            .0
        );
        assert_eq!(
            lower_marker_op(
                s_rawfromjs,
                UnboxBoxMarker::NativeStringRef,
                HANDLE,
                NATIVE_STRING,
                &active_off_plans,
            )
            .1
            .unwrap(),
            "__rt.box_val(x)"
        );

        // 2. Option<String> active vs fallback.
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::OptionNativeStringNew,
                t_opt_str,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x === null ? null : x.s"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::OptionNativeStringVal,
                HANDLE,
                t_opt_str,
                &active_nstr_plans,
            ),
            (
                true,
                Ok("x === null ? null : { s: x, cap: x.length }".to_owned())
            )
        );
        assert_eq!(
            lower_marker_op(
                s_rawfromjs,
                UnboxBoxMarker::OptionNativeStringRef,
                HANDLE,
                t_opt_str,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x === null ? null : { s: x, cap: x.length }"
        );
        assert!(
            !lower_marker_op(
                s_boxval,
                UnboxBoxMarker::OptionNativeStringVal,
                HANDLE,
                t_opt_str,
                &active_off_plans,
            )
            .0
        );

        // 3. Committed rcfree Rc (rc_direct & !rc_direct) active vs non-rcfree fallback.
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::RcFreeNew,
                t_rc_dir,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::RcFreeVal,
                HANDLE,
                t_rc_dir,
                &active_nstr_plans,
            ),
            (true, Ok("x".to_owned()))
        );
        assert_eq!(
            lower_marker_op(
                s_rawfromjs,
                UnboxBoxMarker::RcFreeRef,
                HANDLE,
                t_rc_dir,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x"
        );
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::RcFreeNew,
                t_rc_ind,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x.ptr"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::RcFreeVal,
                HANDLE,
                t_rc_ind,
                &active_nstr_plans,
            ),
            (true, Ok("{ ptr: x }".to_owned()))
        );
        assert!(lower_marker_op(
            s_rawtojs,
            UnboxBoxMarker::RcFreeNew,
            t_rc_dir,
            HANDLE,
            &plain_plans,
        )
        .1
        .unwrap()
        .starts_with("__rt.box_new(x"));
        assert!(
            !lower_marker_op(
                s_boxval,
                UnboxBoxMarker::RcFreeVal,
                HANDLE,
                t_rc_dir,
                &plain_plans,
            )
            .0
        );
        assert_eq!(
            lower_marker_op(
                s_rawfromjs,
                UnboxBoxMarker::RcFreeRef,
                HANDLE,
                t_rc_dir,
                &plain_plans,
            )
            .1
            .unwrap(),
            "__rt.box_val(x)"
        );

        // 4. Option<Rc> active (rc_direct & !rc_direct) vs non-rcfree fallback.
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::OptionRcFreeNew,
                t_opt_rc_dir,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::OptionRcFreeVal,
                HANDLE,
                t_opt_rc_dir,
                &active_nstr_plans,
            ),
            (true, Ok("x".to_owned()))
        );
        assert_eq!(
            lower_marker_op(
                s_rawtojs,
                UnboxBoxMarker::OptionRcFreeNew,
                t_opt_rc_ind,
                HANDLE,
                &active_nstr_plans,
            )
            .1
            .unwrap(),
            "x === null ? null : x.ptr"
        );
        assert_eq!(
            lower_marker_op(
                s_boxval,
                UnboxBoxMarker::OptionRcFreeVal,
                HANDLE,
                t_opt_rc_ind,
                &active_nstr_plans,
            ),
            (true, Ok("x === null ? null : { ptr: x }".to_owned()))
        );
        assert!(
            !lower_marker_op(
                s_boxval,
                UnboxBoxMarker::OptionRcFreeVal,
                HANDLE,
                t_opt_rc_dir,
                &plain_plans,
            )
            .0
        );
    }

    #[test]
    fn inline_borrow_stmt_eliminates_arrow_and_preserves_fnonce_vs_fn_drops_in_node() {
        let mut interns = build_interns();
        // Register a droppable `FnOnce` closure (takes env by value) and a droppable `Fn` closure
        // (takes `&env` by reference), both with observable drop glue.
        const DROP_ONCE_CL: TypeId = TypeId(170);
        const DROP_FN_CL: TypeId = TypeId(171);
        const REF_DROP_FN_CL: TypeId = TypeId(172);
        interns.intern_type(base_desc(
            DROP_ONCE_CL,
            TypeKind::Closure {
                def: def(500),
                upvars: vec![INDIRECT_DROP],
                fn_pointer_shim: None,
            },
            true,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            DROP_FN_CL,
            TypeKind::Closure {
                def: def(501),
                upvars: vec![INDIRECT_DROP],
                fn_pointer_shim: None,
            },
            true,
            true,
            false,
        ));
        interns.intern_type(base_desc(
            REF_DROP_FN_CL,
            TypeKind::Reference {
                pointee: DROP_FN_CL,
                mutable: false,
            },
            false,
            false,
            false,
        ));

        let mut items = ItemIndex::new();
        // `FnOnce`: `arguments[0] == DROP_ONCE_CL` (owned env -> callee drops env on call).
        items.insert(
            ItemId {
                definition: def(500),
                instantiation: DROP_ONCE_CL.0,
            },
            ItemEntry {
                name: "cl_once".to_owned(),
                params: Some(2),
                result: Some(I32),
                arguments: vec![DROP_ONCE_CL, TUPLE_REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        // `Fn`: `arguments[0] == &DROP_FN_CL` (borrowed env -> caller drops env after call/catch).
        items.insert(
            ItemId {
                definition: def(501),
                instantiation: DROP_FN_CL.0,
            },
            ItemEntry {
                name: "cl_fn".to_owned(),
                params: Some(2),
                result: Some(I32),
                arguments: vec![REF_DROP_FN_CL, TUPLE_REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut glue = DropGlueIndex::new();
        glue.insert(DROP_ONCE_CL, "drop_once_env".to_owned());
        glue.insert(DROP_FN_CL, "drop_fn_env".to_owned());

        let lower_stmt =
            |interns: &mut Interns, marker: &str, box_ty: TypeId, cl_ty: TypeId| -> String {
                let section = interns.intern_str(&format!("mires.host.{marker}"));
                let sym = interns.intern_str(&format!("host_{marker}"));
                let mut b = FuncBuilder::new(
                    item(950),
                    Signature {
                        arguments: vec![box_ty, cl_ty],
                        result: I32,
                        abi: AbiSignature {
                            parameters: 2,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::None,
                        },
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p_cell = b.param(box_ty, NO_ORIGIN);
                let p_cl = b.param(cl_ty, NO_ORIGIN);
                let call_res = b.op(
                    e,
                    OpKind::Call {
                        callee: mires_jir_ssa::repr::RCallee::Direct {
                            item: item(951),
                            link_name: sym,
                        },
                        args: vec![p_cell, p_cl],
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section,
                            def: def(951),
                            helpers: Vec::new(),
                        }),
                        track_caller: CallerLocation::None,
                    },
                    I32,
                    NO_ORIGIN,
                );
                b.terminate(e, RTerm::Return(Some(call_res)));
                let func = b.finish();
                let mut plan = Plan::default();
                plan.names.insert(p_cell, "cell".to_owned());
                plan.names.insert(p_cl, "env".to_owned());
                plan.names.insert(call_res, "res".to_owned());
                let opts = Opts::default().with_optimized();
                let summary = empty_summary();
                let plans = WholeProgramPlans {
                    items: &items,
                    drop_glue: &glue,
                    ..WholeProgramPlans::default()
                };
                let mut cx = JsCx::for_test(
                    &func,
                    &plan,
                    &interns.types,
                    interns,
                    &opts,
                    &summary,
                    TestLowerConfig {
                        plans: &plans,
                        ..TestLowerConfig::default()
                    },
                );
                let op = &func.blocks[e].plain_ops[0];
                let lowered = crate::lower::js::host::lower_call_lowered(&mut cx, op)
                    .expect("lower_call_lowered must succeed");
                match lowered {
                    crate::lower::js::call::Lowered::Value(mut stmts, expr) => {
                        stmts.push(jsast::ret(expr));
                        jsast::stmt_to_string(&jsast::function(
                            "run",
                            vec!["cell".to_owned(), "env".to_owned()],
                            stmts,
                        ))
                    }
                    _ => panic!("expected Lowered::Value for boxref/boxmut"),
                }
            };

        let js_ref_once = lower_stmt(&mut interns, "boxref", BOX_I32, DROP_ONCE_CL);
        let js_mut_fn = lower_stmt(&mut interns, "boxmut", BOX_I32, DROP_FN_CL);

        for (label, js) in [("boxref_once", &js_ref_once), ("boxmut_fn", &js_mut_fn)] {
            assert!(
                !js.contains("=>"),
                "{label} must lower inline without allocating a JS arrow closure:\n{js}"
            );
            assert!(
                js.contains("try {") && js.contains("catch ("),
                "{label} must emit inline try/catch borrow guard:\n{js}"
            );
        }
        assert!(
            js_ref_once.contains("drop_once_env") && js_mut_fn.contains("drop_fn_env"),
            "droppable closures must emit drop glue on error/exit:\nref:\n{js_ref_once}\nmut:\n{js_mut_fn}"
        );

        let program = format!(
            "{RUNTIME}\n\
             let drops = [];\n\
             function drop_once_env(e) {{ drops.push('once:' + e.tag); }}\n\
             function drop_fn_env(e) {{ drops.push('fn:' + e.tag); }}\n\
             function cl_once(env, r) {{\n\
               try {{\n\
                 if (env.throwNow) throw new Error('once_boom');\n\
                 return r.$b[r.$o] + env.delta;\n\
               }} finally {{\n\
                 drop_once_env(env);\n\
               }}\n\
             }}\n\
             function cl_fn(env, r) {{\n\
               if (env.throwNow) throw new Error('fn_boom');\n\
               r.$b[r.$o] += env.delta;\n\
               return r.$b[r.$o];\n\
             }}\n\
             const run_ref_once = ({js_ref_once_fn});\n\
             const run_mut_fn = ({js_mut_fn_fn});\n\
             const box = __rt.box_new(10);\n\
             // 1. Valid FnOnce shared borrow: callee drops env exactly once, $b restored to 0.\n\
             if (run_ref_once(box, {{ tag: 'ok1', delta: 5 }}) !== 15) throw new Error('bad ref result');\n\
             if (box.$b !== 0) throw new Error('box.$b not restored');\n\
             // 2. Unwind inside FnOnce shared borrow: callee drops env once, $b restored to 0.\n\
             let caught = false;\n\
             try {{ run_ref_once(box, {{ tag: 'err1', throwNow: true }}); }} catch (e) {{ caught = e.message === 'once_boom'; }}\n\
             if (!caught || box.$b !== 0) throw new Error('unwind ref failed');\n\
             // 3. Valid Fn mut borrow: mutates box to 20, caller drops env once, $b restored to 0.\n\
             if (run_mut_fn(box, {{ tag: 'ok2', delta: 10 }}) !== 20) throw new Error('bad mut result');\n\
             if (box.$b !== 0 || box.$v !== 20) throw new Error('box mut failed');\n\
             // 4. Unwind inside Fn mut borrow: caller drops env once, $b restored to 0.\n\
             caught = false;\n\
             try {{ run_mut_fn(box, {{ tag: 'err2', throwNow: true }}); }} catch (e) {{ caught = e.message === 'fn_boom'; }}\n\
             if (!caught || box.$b !== 0) throw new Error('unwind mut failed');\n\
             // 5. Validation failure (already mutably borrowed): drops FnOnce env before throwing.\n\
             box.$b = -1;\n\
             caught = false;\n\
             try {{ run_ref_once(box, {{ tag: 'fail_once' }}); }} catch (e) {{ caught = true; }}\n\
             if (!caught || box.$b !== -1) throw new Error('reentrant ref did not fail cleanly');\n\
             caught = false;\n\
             try {{ run_mut_fn(box, {{ tag: 'fail_fn' }}); }} catch (e) {{ caught = true; }}\n\
             if (!caught || box.$b !== -1) throw new Error('reentrant mut did not fail cleanly');\n\
             console.log(drops.join(','));\n",
            js_ref_once_fn = js_ref_once.replacen("function run(", "function(", 1),
            js_mut_fn_fn = js_mut_fn.replacen("function run(", "function(", 1),
        );
        let out = test_node::run(Node::Stdin(&program)).expect("node execution must succeed");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "once:ok1,once:err1,fn:ok2,fn:err2,once:fail_once,fn:fail_fn"
        );
    }

    #[test]
    fn inline_single_use_box_ref_and_box_mut_execute_in_node_without_closure() {
        use mires_jir_ssa::repr::RCallee;
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
        use test_node::Node;

        use crate::lower::js::host::EMPTY_DROP_GLUE;

        const RUNTIME: &str = include_str!("../../../../runtime/shim.js");

        let mut interns = build_interns();
        let sym_box_ref = interns.intern_str("mires.host.boxref");
        let sym_box_mut = interns.intern_str("mires.host.boxmut");

        const CL_REF_I32: TypeId = TypeId(185);
        const CL_MUT_UNIT: TypeId = TypeId(186);

        let cl_ref_def = def(801);
        let cl_mut_def = def(802);
        interns.intern_type(base_desc(
            CL_REF_I32,
            TypeKind::Closure {
                def: cl_ref_def,
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            true,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            CL_MUT_UNIT,
            TypeKind::Closure {
                def: cl_mut_def,
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            true,
            false,
            false,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: cl_ref_def,
                instantiation: CL_REF_I32.0,
            },
            ItemEntry {
                name: "cl_ref_read".to_owned(),
                params: Some(2),
                result: Some(I32),
                arguments: vec![CL_REF_I32, TUPLE_REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            ItemId {
                definition: cl_mut_def,
                instantiation: CL_MUT_UNIT.0,
            },
            ItemEntry {
                name: "cl_mut_add".to_owned(),
                params: Some(2),
                result: Some(UNIT),
                arguments: vec![CL_MUT_UNIT, TUPLE_REF_I32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        // Function with single-use `BoxMut` (returning ZST `()`) followed by single-use `BoxRef`
        // (returning `i32`, directly returned so `plan.inline` marks BOTH results single-use!).
        let mut b = FuncBuilder::new(
            item(800),
            Signature {
                arguments: vec![BOX_I32, CL_MUT_UNIT, CL_REF_I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let p_box = b.param(BOX_I32, NO_ORIGIN);
        let p_mut_cl = b.param(CL_MUT_UNIT, NO_ORIGIN);
        let p_ref_cl = b.param(CL_REF_I32, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let _mut_zst = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(810),
                    link_name: sym_box_mut,
                },
                args: vec![p_box, p_mut_cl],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: sym_box_mut,
                    def: def(810),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            UNIT,
            NO_ORIGIN,
        );
        let ref_val = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(811),
                    link_name: sym_box_ref,
                },
                args: vec![p_box, p_ref_cl],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: sym_box_ref,
                    def: def(811),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(ref_val)));
        let func = b.finish();

        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = crate::item::JsName::new("single_use_borrow".to_owned());
        let summary = crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: EMPTY_DROP_GLUE,
            vtables: &vtables,
            ..WholeProgramPlans::default()
        };
        let input_l = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input_l.table)
            .expect("valid func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input_l, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            !js.contains("=>") && !js.contains("box_ref("),
            "single-use inlined BoxRef/BoxMut must inline borrow guard without arrow closures:\n{js}"
        );
        assert!(
            js.contains("try {") && js.contains("catch ("),
            "single-use inlined BoxRef/BoxMut must emit inline try/catch borrow guard:\n{js}"
        );

        let program = format!(
            "{RUNTIME}\n\
             {js}\n\
             function cl_mut_add(env, r) {{\n\
               if (env.throwNow) throw new Error('mut_boom');\n\
               r.$b[r.$o] += env.delta;\n\
             }}\n\
             function cl_ref_read(env, r) {{\n\
               if (env.throwNow) throw new Error('ref_boom');\n\
               if (env.reenter) __rt.box_mut(env.reenter, () => {{}});\n\
               return r.$b[r.$o] + env.bias;\n\
             }}\n\
             const b = __rt.box_new(10);\n\
             if (single_use_borrow(b, {{ delta: 7 }}, {{ bias: 3 }}) !== 20) throw new Error('bad sum');\n\
             if (b.$b !== 0 || b.$v !== 17) throw new Error('bad final box state');\n\
             let boom = false;\n\
             try {{ single_use_borrow(b, {{ delta: 1, throwNow: true }}, {{ bias: 0 }}); }} catch (e) {{ boom = e.message === 'mut_boom'; }}\n\
             if (!boom || b.$b !== 0) throw new Error('mut unwind did not release borrow');\n\
             let conflict = false;\n\
             try {{ single_use_borrow(b, {{ delta: 0 }}, {{ bias: 0, reenter: b }}); }} catch (e) {{ conflict = true; }}\n\
             if (!conflict || b.$b !== 0) throw new Error('reentrant mut during shared ref must throw and restore $b');\n\
             console.log('ok');\n"
        );
        let out = test_node::run(Node::Stdin(&program)).expect("node run");
        assert!(
            out.status.success(),
            "node failed:\nstdout: {}\nstderr: {}\njs:\n{js}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture verifying SharedSafe, MutSafe, NoopDropGlue lowering and Node runtime execution"
    )]
    fn streamlined_box_ref_box_mut_reentrancy_keys_and_noop_box_new_execute_in_node() {
        use std::sync::Arc;
        use test_node::Node;

        let mut interns = build_interns();
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_marker = interns.intern_str("host_box_marker");

        let t_u32 = TypeId(990);
        let t_ref_u32 = TypeId(991);
        let t_mut_u32 = TypeId(992);
        let t_box = TypeId(993);
        let t_cl_shared = TypeId(994);
        let t_cl_mut = TypeId(995);
        let t_noop_val = TypeId(996);
        let t_real_val = TypeId(997);

        let d_cl_shared = def(994);
        let d_cl_mut = def(995);

        interns.intern_type(base_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_ref_u32,
            TypeKind::Reference {
                mutable: false,
                pointee: t_u32,
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_mut_u32,
            TypeKind::Reference {
                mutable: true,
                pointee: t_u32,
            },
            false,
            false,
            false,
        ));
        let s_host_box = interns.intern_str("HostBox");
        interns.intern_type(base_desc(
            t_box,
            TypeKind::Adt {
                def: def(993),
                args: vec![t_u32],
                abi: mires_object::jir::types::NominalAbi::Transparent,
                boundary: mires_object::jir::types::PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_host_box,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
            false,
        ));
        interns.intern_type(base_desc(
            t_cl_shared,
            TypeKind::Closure {
                def: d_cl_shared,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            false,
            false,
            true,
        ));
        interns.intern_type(base_desc(
            t_cl_mut,
            TypeKind::Closure {
                def: d_cl_mut,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            false,
            false,
            true,
        ));
        let mut d_noop_val = base_desc(t_noop_val, TypeKind::Tuple(vec![t_u32]), true, true, false);
        d_noop_val.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(d_noop_val);
        let mut d_real_val = base_desc(t_real_val, TypeKind::Tuple(vec![t_u32]), true, true, false);
        d_real_val.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(d_real_val);

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: d_cl_shared,
                instantiation: t_cl_shared.0,
            },
            ItemEntry {
                name: "shared_only_cl".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
                arguments: vec![t_cl_shared, t_ref_u32],
                result: Some(t_u32),
            },
        );
        items.insert(
            ItemId {
                definition: d_cl_mut,
                instantiation: t_cl_mut.0,
            },
            ItemEntry {
                name: "mut_safe_cl".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
                arguments: vec![t_cl_mut, t_mut_u32],
                result: Some(t_u32),
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(t_noop_val, "drop_noop_box".to_owned());
        drop_glue.insert(t_real_val, "drop_real_box".to_owned());

        let ro_callees = Arc::new(BTreeSet::from([
            HostBoxStreamlineKey::SharedSafe.encode("shared_only_cl"),
            HostBoxStreamlineKey::SharedSafe.encode("mut_safe_cl"),
            HostBoxStreamlineKey::MutSafe.encode("mut_safe_cl"),
            HostBoxStreamlineKey::NoopDropGlue.encode("drop_noop_box"),
        ]));
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            readonly_callees: Some(&ro_callees),
            ..WholeProgramPlans::default()
        };

        let mut b = FuncBuilder::new(
            item(999),
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![t_box, t_noop_val, t_real_val],
                result: t_u32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_cell = b.param(t_box, NO_ORIGIN);
        let p_noop = b.param(t_noop_val, NO_ORIGIN);
        let p_real = b.param(t_real_val, NO_ORIGIN);
        let v_cl_shared = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
            t_cl_shared,
            NO_ORIGIN,
        );
        let v_cl_mut = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
            t_cl_mut,
            NO_ORIGIN,
        );
        let mk_call = |h: u64, section, args| OpKind::Call {
            callee: crate::jir::repr::RCallee::Direct {
                item: item(h),
                link_name: s_marker,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: def(h),
                helpers: Vec::new(),
            }),
        };
        let r_ref_shared = b.op(
            e,
            mk_call(1001, s_boxref, vec![p_cell, v_cl_shared]),
            t_u32,
            NO_ORIGIN,
        );
        let _r_mut_safe = b.op(
            e,
            mk_call(1002, s_boxmut, vec![p_cell, v_cl_mut]),
            t_u32,
            NO_ORIGIN,
        );
        let _r_mut_failclosed = b.op(
            e,
            mk_call(1003, s_boxmut, vec![p_cell, v_cl_shared]),
            t_u32,
            NO_ORIGIN,
        );
        let _r_box_noop = b.op(e, mk_call(1004, s_boxnew, vec![p_noop]), t_box, NO_ORIGIN);
        let _r_box_real = b.op(e, mk_call(1005, s_boxnew, vec![p_real]), t_box, NO_ORIGIN);
        b.terminate(e, RTerm::Return(Some(r_ref_shared)));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_cell, "cell".to_owned());
        plan.names.insert(p_noop, "v_noop".to_owned());
        plan.names.insert(p_real, "v_real".to_owned());

        let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let summary = empty_summary();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            TestLowerConfig {
                plans: &plans,
                ..TestLowerConfig::default()
            },
        );
        let ops = &func.blocks[e].plain_ops;
        // 1. BoxRef with SharedSafe streamlines (no try/catch, no $b++/$b--).
        let crate::lower::js::call::Lowered::Value(pre_ref, expr_ref) =
            crate::lower::js::host::lower_call_lowered(&mut cx, &ops[2]).unwrap()
        else {
            panic!("expected streamlined BoxRef");
        };
        assert!(pre_ref.is_empty());
        let js_ref = jsast::expr_to_string(&expr_ref);
        assert!(
            !js_ref.contains("try")
                && js_ref.contains("shared_only_cl(")
                && js_ref.contains("__rt.box_val("),
            "SharedSafe BoxRef must streamline without try/catch: {js_ref}"
        );

        // 2. BoxMut with MutSafe streamlines (checks $b === 0, delegates error to __rt.box_mut, no try/catch).
        let crate::lower::js::call::Lowered::Value(pre_mut, expr_mut) =
            crate::lower::js::host::lower_call_lowered(&mut cx, &ops[3]).unwrap()
        else {
            panic!("expected streamlined BoxMut");
        };
        assert!(pre_mut.is_empty());
        let js_mut_safe = jsast::expr_to_string(&expr_mut);
        assert!(
            !js_mut_safe.contains("try")
                && js_mut_safe.contains("mut_safe_cl(")
                && js_mut_safe.contains("=== 0")
                && js_mut_safe.contains("__rt.box_mut("),
            "MutSafe BoxMut must streamline without try/catch: {js_mut_safe}"
        );

        // 3. BoxMut with ONLY SharedSafe (NOT MutSafe) MUST fail closed and emit try/catch + $b = -1/0.
        let crate::lower::js::call::Lowered::Value(pre_fc, _) =
            crate::lower::js::host::lower_call_lowered(&mut cx, &ops[4]).unwrap()
        else {
            panic!("expected fail-closed BoxMut");
        };
        let js_mut_fc = jsast::program_to_string(&pre_fc);
        assert!(
            js_mut_fc.contains("try {") && js_mut_fc.contains("= -1") && js_mut_fc.contains("= 0"),
            "SharedSafe-only BoxMut MUST fail closed with try/catch and $b = -1/0:\n{js_mut_fc}"
        );

        // 4. BoxNew with NoopDropGlue omits drop callback (skips FinalizationRegistry); real drop keeps it.
        let js_new_noop = jsast::expr_to_string(&lower_call(&mut cx, &ops[5]).unwrap());
        let js_new_real = jsast::expr_to_string(&lower_call(&mut cx, &ops[6]).unwrap());
        assert_eq!(js_new_noop, "__rt.box_new(v_noop)");
        assert_eq!(
            js_new_real,
            "__rt.box_new(v_real, ($v) => drop_real_box($v))"
        );

        // 5. Execute streamlined BoxRef and BoxMut in Node against real runtime/shim.js.
        let script = format!(
            "{RUNTIME}\n\
             const assert = require('node:assert/strict');\n\
             function shared_only_cl(_env, r) {{ return r.$b[r.$o] + 1; }}\n\
             function mut_safe_cl(_env, r) {{ r.$b[r.$o] += 5; return r.$b[r.$o]; }}\n\
             function do_ref(cell) {{ return {js_ref}; }}\n\
             function do_mut(cell) {{ return {js_mut_safe}; }}\n\
             const b = __rt.box_new(10);\n\
             assert.strictEqual(do_ref(b), 11);\n\
             assert.strictEqual(b.$b, 0);\n\
             assert.strictEqual(do_mut(b), 15);\n\
             assert.strictEqual(b.$b, 0);\n\
             assert.strictEqual(b.$v, 15);\n\
             assert.throws(() => do_ref(null), TypeError);\n\
             assert.throws(() => do_mut(null), TypeError);\n\
             b.$b = 1;\n\
             assert.strictEqual(do_ref(b), 16);\n\
             assert.throws(() => do_mut(b), /already borrowed/);\n\
             b.$b = -1;\n\
             assert.throws(() => do_ref(b), /already mutably borrowed/);\n\
             assert.throws(() => do_mut(b), /already borrowed/);\n\
             b.$b = -2;\n\
             assert.throws(() => do_ref(b), /taken or dropped/);\n\
             assert.throws(() => do_mut(b), /taken or dropped/);\n"
        );
        let out = test_node::run(Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "streamlined BoxRef/BoxMut Node execution failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
