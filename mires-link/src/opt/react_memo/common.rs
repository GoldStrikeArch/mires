//! Shared React descriptor, type, CFG, and IR-builder helpers.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{
    BindingRoot, Descriptor, IndexedRoot, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::index_vec::IndexVec;
use mires_object::jir::{BytesId, StrId};

use crate::analysis::heap::{is_unsafe_cell_descriptor, HeapPlan};
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    CellId, Func, Op, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    CallSemantic, ConstTree, DefinitionId, DropGlue, HostPayload, ItemId, TypeId,
};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth,
    JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    RepresentationCandidate, SpecializedEnumRepr, StructBoundaryKind, StructMeta, TransparentField,
    TypeDescriptor, TypeKind, TypeTable, WellKnownAdt, WireEnumRepr,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};

// =================================================================================================
// Shared React descriptor & type classifiers
// =================================================================================================

fn is_unit(ty: TypeId, interns: &Interns) -> bool {
    matches!(
        interns.types.get(ty).map(|desc| &desc.kind),
        Some(TypeKind::Tuple(fields)) if fields.is_empty()
    )
}

/// Only the typed, zero-argument host marker is erasable. An ordinary function may have
/// a matching link name, and a non-unit result cannot be replaced by a marker.
pub(super) fn is_no_memo_marker_op(func: &Func, op: &Op, interns: &Interns) -> bool {
    let (OpKind::Call {
        semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
        args,
        ..
    }
    | OpKind::Host {
        payload: HostPayload::Marker { section, .. },
        args,
    }) = &op.kind
    else {
        return false;
    };
    args.is_empty()
        && interns.str(*section).and_then(HostIntrinsic::from_section)
            == Some(HostIntrinsic::NoMemo)
        && op
            .result
            .is_none_or(|v| is_unit(func.values[v].ty, interns))
}

/// Returns `true` if `func` is a zero-parameter wrapper whose sole effect is executing a
/// `no_memo` opt-out marker (such as an uninlined `mires_react::memo_cache::mark_no_memo()`
/// in `release-fast`).
///
/// Recognizing pure marker wrappers lets `react_memo` propagate opt-out to their direct callers
/// even when the inliner has not run (e.g. `release-fast`), without ever propagating `no_memo`
/// from an ordinary `#[component(no_memo)]` child component to its parent.
pub(super) fn is_pure_no_memo_marker_fn(func: &Func, interns: &Interns) -> bool {
    if !func.params().is_empty()
        || !func.sig.arguments.is_empty()
        || !is_unit(func.sig.result, interns)
    {
        return false;
    }
    // Erasing a call must preserve termination, even when the caller ignores its result.
    // Follow only unconditional edges. More steps than blocks would revisit a block.
    let mut next = RBlockId(0);
    let mut saw_marker = false;
    for _ in 0..func.blocks.len() {
        let block = &func.blocks[next];
        for op in &block.plain_ops {
            if is_no_memo_marker_op(func, op, interns) {
                saw_marker = true;
                continue;
            }
            match &op.kind {
                OpKind::Const(ConstTree::Unit)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. } => {}
                OpKind::Aggregate { fields, .. } if fields.is_empty() => {}
                _ => return false,
            }
        }
        match &block.term {
            RTerm::Return(_) => return saw_marker,
            RTerm::Goto(target) => next = target.block,
            _ => return false,
        }
    }
    false
}

/// Returns `true` if `op` is a direct call to a pure `no_memo` marker wrapper function.
pub(super) fn is_no_memo_marker_wrapper_call(
    func: &Func,
    op: &Op,
    interns: &Interns,
    wrappers: &BTreeSet<JsName>,
) -> bool {
    if wrappers.is_empty() {
        return false;
    }
    matches!(
        &op.kind,
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary,
            args,
            ..
        } if args.is_empty()
            && interns.str(*link_name).is_some_and(|s| wrappers.contains(s))
            && op.result.is_none_or(|v| is_unit(func.values[v].ty, interns))
    )
}

fn extern_raw_text<'a>(op: &Op, interns: &'a Interns) -> Option<&'a str> {
    let OpKind::Call { semantic, .. } = &op.kind else {
        return None;
    };
    let HostPayload::Extern(bytes_id) = semantic.host_payload()? else {
        return None;
    };
    std::str::from_utf8(interns.bytes(*bytes_id)?).ok()
}

pub(super) fn decode_extern_desc(op: &Op, interns: &Interns) -> Option<Descriptor> {
    Descriptor::decode(extern_raw_text(op, interns)?).ok()
}

pub(super) fn is_react_hook_name(name: &str) -> bool {
    name.starts_with("use") && name.as_bytes().get(3).is_some_and(u8::is_ascii_uppercase)
}

/// Returns `true` if `op` directly calls a `module = "react"` hook (`useState`, `useEffect`, etc.).
pub(super) fn is_direct_react_hook_call(op: &Op, interns: &Interns) -> bool {
    let Some(text) = extern_raw_text(op, interns) else {
        return false;
    };
    if !text.contains("react") || !text.contains("use") {
        return false;
    }
    let Ok(desc) = Descriptor::decode(text) else {
        return false;
    };
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return false;
    };
    spec.as_str() == "react" && is_react_hook_name(&desc.name)
}

/// Returns `true` if `op` creates a React JSX element (`react/jsx-runtime::{jsx,jsxs,jsxDEV}` or
/// `react::createElement`).
pub(super) fn is_jsx_element_creation_call(op: &Op, interns: &Interns) -> bool {
    let Some(text) = extern_raw_text(op, interns) else {
        return false;
    };
    if !text.contains("react") || (!text.contains("jsx") && !text.contains("createElement")) {
        return false;
    }
    let Ok(desc) = Descriptor::decode(text) else {
        return false;
    };
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return false;
    };
    match spec.as_str() {
        "react/jsx-runtime" | "react/jsx-dev-runtime" => {
            matches!(desc.name.as_str(), "jsx" | "jsxs" | "jsxDEV")
        }
        "react" => desc.name == "createElement",
        _ => false,
    }
}

/// Whether `desc` is a read-only JS extern operation that never mutates any of its arguments or
/// external global state.
pub(super) fn is_read_only_extern_desc(desc: &Descriptor) -> bool {
    match &desc.op {
        JsOp::Get { root, .. } => match root {
            MemberRoot::Argument | MemberRoot::Module(_) => true,
            MemberRoot::Global => matches!(
                desc.name.as_str(),
                "Symbol"
                    | "Uint8Array"
                    | "ArrayBuffer"
                    | "DataView"
                    | "Promise.prototype"
                    | "TypeError.prototype"
            ),
        },
        JsOp::Index {
            root: IndexedRoot::Argument,
            ..
        }
        | JsOp::Has {
            root: IndexedRoot::Argument,
            ..
        } => true,
        JsOp::Call {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            ..
        } => {
            matches!(
                desc.name.as_str(),
                "Object.is"
                    | "String"
                    | "String.fromCodePoint"
                    | "Symbol.for"
                    | "Number"
                    | "Boolean"
                    | "Array.isArray"
                    | "ArrayBuffer.isView"
                    | "Object.keys"
                    | "Object.values"
                    | "Object.entries"
                    | "Object.getPrototypeOf"
                    | "Object.getOwnPropertyDescriptor"
                    | "Object.prototype.hasOwnProperty.call"
                    | "Object.prototype.toString.call"
                    | "Reflect.get"
                    | "Reflect.has"
                    | "JSON.parse"
                    | "JSON.stringify"
            ) || (desc.name.starts_with("Math.") && desc.name != "Math.random")
        }
        JsOp::Method {
            root: MemberRoot::Argument,
            ..
        } => matches!(
            desc.name.as_str(),
            "charCodeAt"
                | "codePointAt"
                | "slice"
                | "concat"
                | "join"
                | "subarray"
                | "isPrototypeOf"
        ),
        JsOp::Call {
            root: BindingRoot::Module(_),
            ..
        }
        | JsOp::New { .. }
        | JsOp::Method {
            root: MemberRoot::Global | MemberRoot::Module(_),
            ..
        }
        | JsOp::Set { .. }
        | JsOp::Index {
            root: IndexedRoot::Global,
            ..
        }
        | JsOp::IndexSet { .. }
        | JsOp::Has {
            root: IndexedRoot::Global,
            ..
        }
        | JsOp::ComputedMethod { .. } => false,
    }
}

/// Whether `desc` allocates a fresh host object/array/collection without mutating any argument.
/// (`new Object(x)` returns `x` in JS, so `"Object"` is fresh only when `n_args == 0`.)
pub(super) fn is_fresh_local_host_ctor_desc(desc: &Descriptor, n_args: usize) -> bool {
    let JsOp::New {
        root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
        ..
    } = &desc.op
    else {
        return false;
    };
    match desc.name.as_str() {
        "Array" | "Map" | "Set" | "WeakMap" | "WeakSet" | "Error" | "TypeError" => true,
        "Object" => n_args == 0,
        _ => false,
    }
}

/// Whether `desc` is a JS extern call whose in-place mutation targets ONLY `args[0]` (leaving
/// `args[1..]` unmutated): `Object.assign`, `Reflect.set`, `Reflect.deleteProperty`, `a.prop = v`,
/// `a[k] = v`, or standard mutating collection methods on `MemberRoot::Argument`.
pub(super) fn is_first_arg_only_mutating_extern_desc(desc: &Descriptor) -> bool {
    match &desc.op {
        JsOp::Set {
            root: MemberRoot::Argument,
        }
        | JsOp::IndexSet {
            root: IndexedRoot::Argument,
        } => true,
        JsOp::Call {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            ..
        } => matches!(
            desc.name.as_str(),
            "Object.assign" | "Reflect.set" | "Reflect.deleteProperty"
        ),
        JsOp::Method {
            root: MemberRoot::Argument,
            ..
        } => matches!(
            desc.name.as_str(),
            "push"
                | "pop"
                | "shift"
                | "unshift"
                | "splice"
                | "set"
                | "delete"
                | "clear"
                | "add"
                | "fill"
                | "reverse"
                | "sort"
                | "copyWithin"
        ),
        JsOp::Call {
            root: BindingRoot::Module(_),
            ..
        }
        | JsOp::New { .. }
        | JsOp::Method {
            root: MemberRoot::Global | MemberRoot::Module(_),
            ..
        }
        | JsOp::Get { .. }
        | JsOp::Set {
            root: MemberRoot::Global | MemberRoot::Module(_),
        }
        | JsOp::Index { .. }
        | JsOp::IndexSet {
            root: IndexedRoot::Global,
        }
        | JsOp::Has { .. }
        | JsOp::ComputedMethod { .. } => false,
    }
}

/// Conservative ("fail-closed") predicate answering whether a value of `ty` is or may contain
/// (directly, inside an aggregate/collection/closure, or behind a ref/raw pointer) a JS host
/// handle (`JsValue`, `JsObject`, `JsArray`, `HostHandle`, `HostBox`, `Element`, etc.).
pub(super) fn type_may_contain_host_handle(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if is_host_handle_like(table, ty) {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return true;
    };
    if desc.layout.is_zst() {
        return false;
    }
    if depth == 0 {
        return true;
    }
    if let Some(tf) = desc.js.transparent {
        if tf.ty != ty {
            return type_may_contain_host_handle(table, tf.ty, depth - 1);
        }
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. } => false,
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            type_may_contain_host_handle(table, *pointee, depth - 1)
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            type_may_contain_host_handle(table, *element, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| type_may_contain_host_handle(table, e, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| type_may_contain_host_handle(table, u, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String
                || is_fieldless_comparable_enum(table, ty)
            {
                return false;
            }
            if (matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) || desc.well_known() == Some(WellKnownAdt::RawVec))
                && !args.is_empty()
            {
                return args
                    .iter()
                    .any(|&a| type_may_contain_host_handle(table, a, depth - 1));
            }
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => fields
                    .iter()
                    .any(|f| type_may_contain_host_handle(table, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| type_may_contain_host_handle(table, f.ty, depth - 1))
                }),
                AdtKind::Opaque => true,
            }
        }
        TypeKind::Pattern(inner) => type_may_contain_host_handle(table, *inner, depth - 1),
        TypeKind::Dynamic { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => true,
    }
}

pub(super) fn func_has_memo_cache(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops()
            .any(|op| is_memo_cache_alloc(op, interns).is_some())
    })
}

pub(super) fn is_plain_primitive_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.needs_clone
        || desc.js.is_indirect
        || desc.js.pointer_form().is_some()
    {
        return false;
    }
    matches!(
        desc.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Float(_)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                ..
            }
    )
}

pub(super) fn is_fieldless_comparable_enum(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.needs_clone
    {
        return false;
    }
    matches!(
        table.enum_repr(ty),
        Some(
            EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
        )
    )
}

/// Whether `ty` is a JS host handle newtype (`JsValue`, `HostHandle`, `HostBox<T>`, `Callback<T>`,
/// `State<T>`, `Element`, `JsString`, etc.) — transparent (possibly over ZST `PhantomData`) over a
/// `u32` handle slot, `!needs_drop`, `!needs_clone`.
pub(super) fn is_host_handle_like(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.needs_clone
        || desc.js.is_indirect
        || desc.js.pointer_form().is_some()
    {
        return false;
    }
    // Must be a wrapper struct (not a plain primitive integer!) whose peeled representation is
    // `u32` (`HostHandle(u32)`).
    if matches!(
        desc.kind,
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_)
    ) {
        return false;
    }
    let peeled = table.peeled(ty);
    peeled != ty
        && matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            })
        )
}

/// Returns `true` iff `ty` is a JS host handle carrying an explicit host [`BoundaryKind`]
/// (`HostAny`, `HostBox`, `JsObject`, `JsArray`, `JsFn`, `JsString`, `JsUint8Array`, `Promise`,
/// `TypedPromise`, `Opaque`, `DisposableCallback`, `JsCallback`), directly or through transparent
/// single-field wrappers (e.g. `State<T>`, `Ref<T>`, `Memo<T>`, `ReactNode`, `NodeRef`).
///
/// Unlike [`is_host_handle_like`], this never matches plain Rust `u32`-peeling newtypes such as
/// `struct UserId(u32)`, `NonZeroU32`, `Duration`'s `Nanoseconds`, or `Cell<u32>`.
pub(super) fn is_js_host_boundary_handle(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if matches!(
            desc.boundary_kind(),
            BoundaryKind::HostAny
                | BoundaryKind::JsString
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::Opaque
                | BoundaryKind::JsObject
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        ) {
            return true;
        }
        let next = desc
            .js
            .transparent
            .map(|tf| tf.ty)
            .or_else(|| single_non_zst_field(table, cur).map(|(_, fty)| fty));
        let Some(next) = next else {
            return false;
        };
        if next == cur {
            return false;
        }
        cur = next;
    }
    false
}

/// Returns `true` iff a JS host-handle type `ty` may hold a JS floating-point `number` at runtime
/// (where `===` unsoundly equates `-0.0` with `+0.0` and fails `NaN === NaN`):
/// - Untyped `JsValue` / `HostHandle` (`BoundaryKind::HostAny`, e.g. raw `react::useState` slot
///   reads after `unbox_scalar` unboxes `HostBox<f64>` to a bare JS `number`), and unparameterized
///   wrappers around them (`ReactNode`).
/// - Parameterized `HostBox<T>` / `State<T>` / `Memo<T>` / etc. whose type argument peels to
///   `f32`/`f64` or a float-capable host handle.
///
/// Typed non-float host handles (`JsObject`, `JsArray`, `JsUint8Array`, `JsFn`, `Promise`,
/// `TypedPromise`, `Opaque` such as `Element`, `DisposableCallback`, `JsCallback`, `JsString`,
/// `StateSetter<T>`, `Callback<T>`, and `HostBox<NonFloat>` / `State<NonFloat>`) are never JS
/// floats and keep fast `===`.
pub(super) fn host_handle_may_be_js_float(table: &TypeTable, ty: TypeId) -> bool {
    host_handle_may_be_js_float_rec(table, ty, 8)
}

fn is_non_float_typed_host_boundary(kind: BoundaryKind) -> bool {
    matches!(
        kind,
        BoundaryKind::JsObject
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback
            | BoundaryKind::JsString
    )
}

fn type_peels_to_float_or_float_handle(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth == 0 {
        return true;
    }
    let peeled = table.peeled(ty);
    if matches!(table.get(peeled).map(|d| &d.kind), Some(TypeKind::Float(_))) {
        return true;
    }
    is_host_handle_like(table, ty) && host_handle_may_be_js_float_rec(table, ty, depth - 1)
}

fn host_handle_may_be_js_float_rec(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if !is_host_handle_like(table, ty) {
        return false;
    }
    if depth == 0 {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return true;
    };
    let bk = desc.boundary_kind();
    if is_non_float_typed_host_boundary(bk) {
        return false;
    }
    if bk == BoundaryKind::HostAny {
        return true;
    }
    if bk == BoundaryKind::HostBox {
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return true;
        };
        if args.is_empty() {
            return true;
        }
        return args
            .iter()
            .any(|&a| type_peels_to_float_or_float_handle(table, a, depth - 1));
    }
    // `BoundaryKind::None` wrapper (`State<T>`, `Memo<T>`, `StateSetter<T>`, `Callback<T>`,
    // `ReactNode`, etc.): check whether the wrapped field is a typed non-float handle first.
    let inner_ty = desc
        .js
        .transparent
        .map(|tf| tf.ty)
        .or_else(|| single_non_zst_field(table, ty).map(|(_, fty)| fty));
    if let Some(inner) = inner_ty {
        if inner != ty
            && table
                .get(inner)
                .is_some_and(|d| is_non_float_typed_host_boundary(d.boundary_kind()))
        {
            return false;
        }
    }
    if let TypeKind::Adt { args, .. } = &desc.kind {
        if !args.is_empty() {
            return args
                .iter()
                .any(|&a| type_peels_to_float_or_float_handle(table, a, depth - 1));
        }
    }
    inner_ty.is_some_and(|inner| {
        inner != ty && host_handle_may_be_js_float_rec(table, inner, depth - 1)
    })
}

/// Whether values of `ty` can be compared directly by JS `===` (`StrictEq`).
pub(super) fn is_strict_eq_dep_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_host_handle_like(table, ty)
        || is_plain_primitive_scalar(table, ty)
        || is_fieldless_comparable_enum(table, ty)
}

/// Whether values of `ty` can be cached directly in a React `c(N)` slot and returned on cache
/// hits without cloning or double-freeing.
pub(super) fn is_cacheable_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_strict_eq_dep_ty(table, ty)
}

/// Fixed-capacity stack of aggregate field indices tracking a value packed inside structs,
/// tuples, `Option::Some`, or closure environments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct SmallFieldPath {
    pub(super) fields: [u32; 8],
    pub(super) len: u8,
}

impl SmallFieldPath {
    pub(super) const fn empty() -> Self {
        Self {
            fields: [0; 8],
            len: 0,
        }
    }

    pub(super) const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub(super) fn push(mut self, field: u32) -> Option<Self> {
        let idx = usize::from(self.len);
        if idx >= self.fields.len() {
            return None;
        }
        self.fields[idx] = field;
        self.len += 1;
        Some(self)
    }

    pub(super) fn pop(mut self) -> Option<(Self, u32)> {
        let idx = usize::from(self.len).checked_sub(1)?;
        let f = self.fields[idx];
        self.fields[idx] = 0;
        self.len -= 1;
        Some((self, f))
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct CallFrame {
    pub(super) caller_fn: JsName,
    pub(super) call_bi: RBlockId,
    pub(super) call_oi: usize,
    pub(super) call_res: Option<ValueId>,
}

/// Interned call-stack trie (bounded depth 12) for context-sensitive return routing through
/// shared helper functions (e.g., `KeyedCache::begin_list`, `ActiveKeyedList::get_prev`,
/// `ActiveKeyedList::put_next`, `mem::replace`, `IntoEventHandler::into_event_handler`).
pub(super) struct CallStackPool {
    pub(super) nodes: Vec<Option<(CallFrame, u32, u8)>>,
    pub(super) intern: BTreeMap<(CallFrame, u32), u32>,
}

impl CallStackPool {
    pub(super) const EMPTY: u32 = 0;
    pub(super) const MAX_DEPTH: u8 = 12;

    pub(super) fn new() -> Self {
        Self {
            nodes: vec![None],
            intern: BTreeMap::new(),
        }
    }

    pub(super) fn push(&mut self, parent: u32, frame: CallFrame) -> Option<u32> {
        let parent_depth = self
            .nodes
            .get(parent as usize)
            .and_then(|n| n.as_ref().map(|(_, _, d)| *d))
            .unwrap_or(0);
        let next_depth = parent_depth + 1;
        if next_depth > Self::MAX_DEPTH {
            return None;
        }
        let key = (frame.clone(), parent);
        if let Some(&id) = self.intern.get(&key) {
            return Some(id);
        }
        let id = u32::try_from(self.nodes.len()).ok()?;
        self.nodes.push(Some((frame, parent, next_depth)));
        self.intern.insert(key, id);
        Some(id)
    }

    pub(super) fn pop(&self, id: u32) -> Option<(&CallFrame, u32)> {
        self.nodes
            .get(id as usize)?
            .as_ref()
            .map(|(f, parent, _)| (f, *parent))
    }

    pub(super) fn top(&self, id: u32) -> Option<&CallFrame> {
        self.pop(id).map(|(f, _)| f)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProjStepResult {
    /// Projection leads to our tracked value/field with updated `SmallFieldPath`.
    Matched(SmallFieldPath),
    /// Projection descends strictly inside the tracked value itself (after `path` became empty).
    /// Sound ONLY for immutable borrows (`mutable: false`); mutable borrows fail closed.
    SubFieldOfTarget,
    /// Projection selects a sibling field of a tracked aggregate (unrelated to our value).
    SiblingField,
    /// Unrecognized or unsafe projection -> fail closed.
    Unsupported,
}

pub(super) fn step_field_path_proj(
    types: &TypeTable,
    mut cur_ty: TypeId,
    proj: &[Proj],
    mut path: SmallFieldPath,
) -> ProjStepResult {
    let mut inside_target = false;
    for step in proj {
        match *step {
            Proj::Deref => {
                let Some(pt) = types.pointee(cur_ty) else {
                    return ProjStepResult::Unsupported;
                };
                cur_ty = pt;
            }
            Proj::Downcast { .. } => {}
            Proj::Field { field, ty } => {
                if inside_target {
                    cur_ty = ty;
                    continue;
                }
                if let Some((sf, _)) = single_non_zst_field(types, cur_ty) {
                    if sf != field {
                        return ProjStepResult::SiblingField;
                    }
                } else if let Some((popped, expected)) = path.pop() {
                    if expected != field {
                        return ProjStepResult::SiblingField;
                    }
                    path = popped;
                } else {
                    inside_target = true;
                }
                cur_ty = ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if !path.is_empty() {
                    return ProjStepResult::Unsupported;
                }
                inside_target = true;
                match types.get(types.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                        cur_ty = *element;
                    }
                    _ => return ProjStepResult::Unsupported,
                }
            }
            Proj::Subslice { .. } => {
                if !path.is_empty() {
                    return ProjStepResult::Unsupported;
                }
                inside_target = true;
            }
        }
    }
    if inside_target {
        ProjStepResult::SubFieldOfTarget
    } else {
        ProjStepResult::Matched(path)
    }
}

/// Exact backward dual of [`step_field_path_proj`]: walks `proj` forward over `cur_ty` to skip
/// `single_non_zst_field` transparent wrappers and pushes the remaining field indices in reverse
/// order onto `path`.
pub(super) fn push_proj_fields_backward(
    types: &TypeTable,
    mut cur_ty: TypeId,
    proj: &[Proj],
    mut path: SmallFieldPath,
) -> Option<SmallFieldPath> {
    let mut pushed = [0u32; 8];
    let mut n_pushed = 0usize;
    for step in proj {
        match *step {
            Proj::Deref => {
                cur_ty = types.pointee(cur_ty)?;
            }
            Proj::Downcast { .. } => {}
            Proj::Field { field, ty } => {
                if let Some((sf, _)) = single_non_zst_field(types, cur_ty) {
                    if sf != field {
                        return None;
                    }
                } else {
                    if n_pushed >= pushed.len() {
                        return None;
                    }
                    pushed[n_pushed] = field;
                    n_pushed += 1;
                }
                cur_ty = ty;
            }
            _ => return None,
        }
    }
    for &field in pushed[..n_pushed].iter().rev() {
        path = path.push(field)?;
    }
    Some(path)
}

pub(super) fn is_single_field_proj_path(
    types: &TypeTable,
    mut cur_ty: TypeId,
    path: &[Proj],
) -> bool {
    for step in path {
        match *step {
            Proj::Field { field, ty } => {
                if !single_non_zst_field(types, cur_ty).is_some_and(|(f, _)| f == field) {
                    return false;
                }
                cur_ty = ty;
            }
            Proj::Downcast { .. } => {}
            _ => return false,
        }
    }
    true
}

/// Returns the sole non-ZST field `(field_idx, field_ty)` of a transparent wrapper or a
/// single-non-ZST-field struct/tuple (e.g., `Callback<T>(HostHandle, PhantomData)`,
/// `MemoCache(JsValue)`, `State<T>(HostHandle, PhantomData)`).
pub(super) fn single_non_zst_field(table: &TypeTable, ty: TypeId) -> Option<(u32, TypeId)> {
    if let Some(tf) = table.transparent_field(ty) {
        if tf.ty != ty {
            return Some((tf.field.0, tf.ty));
        }
        return None;
    }
    let desc = table.get(ty)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut single: Option<(u32, TypeId)> = None;
            for (idx, f) in fields.iter().enumerate() {
                if table.is_zst(f.ty) {
                    continue;
                }
                if single.is_some() {
                    return None;
                }
                single = Some((idx as u32, f.ty));
            }
            single.filter(|&(_, fty)| fty != ty)
        }
        TypeKind::Tuple(elems) => {
            let mut single: Option<(u32, TypeId)> = None;
            for (idx, &ety) in elems.iter().enumerate() {
                if table.is_zst(ety) {
                    continue;
                }
                if single.is_some() {
                    return None;
                }
                single = Some((idx as u32, ety));
            }
            single.filter(|&(_, fty)| fty != ty)
        }
        _ => None,
    }
}

pub(super) fn is_mut_ref_or_mut_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

pub(super) fn is_any_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    )
}

pub(super) fn contains_mut_ref_or_mut_ptr(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if is_mut_ref_or_mut_ptr(table, ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| contains_mut_ref_or_mut_ptr(table, u, depth - 1)),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| contains_mut_ref_or_mut_ptr(table, e, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .any(|f| contains_mut_ref_or_mut_ptr(table, f.ty, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| contains_mut_ref_or_mut_ptr(table, f.ty, depth - 1))
        }),
        _ => false,
    }
}

/// Whether `ty` is or transitively contains a Rust interior-mutability wrapper (`UnsafeCell` /
/// `SyncUnsafeCell` / `RefCell` / `Mutex` / `RwLock`).
pub(super) fn contains_rust_interior_mutability(interns: &Interns, ty: TypeId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let table = &interns.types;
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns) {
        return true;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::RefCell
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::RwLock
    ) {
        return true;
    }
    if let Some(tf) = desc.js.transparent {
        if tf.ty != ty && contains_rust_interior_mutability(interns, tf.ty, depth - 1) {
            return true;
        }
    }
    match &desc.kind {
        TypeKind::Pattern(inner)
        | TypeKind::Array { element: inner, .. }
        | TypeKind::Slice(inner)
        | TypeKind::Reference {
            pointee: inner,
            mutable: false,
        } => contains_rust_interior_mutability(interns, *inner, depth - 1),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| contains_rust_interior_mutability(interns, e, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| contains_rust_interior_mutability(interns, u, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if (matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) || desc.well_known() == Some(WellKnownAdt::RawVec))
                && !args.is_empty()
            {
                return args
                    .iter()
                    .any(|&a| contains_rust_interior_mutability(interns, a, depth - 1));
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields
                    .iter()
                    .any(|f| contains_rust_interior_mutability(interns, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| contains_rust_interior_mutability(interns, f.ty, depth - 1))
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        _ => false,
    }
}

/// Whether `ty` is or transitively contains a `&mut` / `*mut` pointer OR a shared `&` / `*const`
/// reference to a type with Rust interior mutability (`UnsafeCell` / `Cell` / `RefCell` / etc.).
pub(super) fn contains_mut_or_interior_mut_ref(interns: &Interns, ty: TypeId, depth: u8) -> bool {
    let table = &interns.types;
    if is_mut_ref_or_mut_ptr(table, ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        }
        | TypeKind::RawPointer {
            pointee,
            mutable: false,
        } => contains_rust_interior_mutability(interns, *pointee, 6),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| contains_mut_or_interior_mut_ref(interns, u, depth - 1)),
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| contains_mut_or_interior_mut_ref(interns, e, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .any(|f| contains_mut_or_interior_mut_ref(interns, f.ty, depth - 1)),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => variants.iter().any(|v| {
            v.fields
                .iter()
                .any(|f| contains_mut_or_interior_mut_ref(interns, f.ty, depth - 1))
        }),
        _ => false,
    }
}

pub(super) fn contains_reference(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return true;
    };
    match &desc.kind {
        TypeKind::Reference { .. } => true,
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str => false,
        _ if depth == 0 => true,
        TypeKind::RawPointer { .. } => false,
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            contains_reference(table, *element, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| !table.is_zst(e) && contains_reference(table, e, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| !table.is_zst(u) && contains_reference(table, u, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return false;
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) && !args.is_empty()
            {
                return args
                    .iter()
                    .any(|&a| !table.is_zst(a) && contains_reference(table, a, depth - 1));
            }
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => fields
                    .iter()
                    .any(|f| !table.is_zst(f.ty) && contains_reference(table, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| !table.is_zst(f.ty) && contains_reference(table, f.ty, depth - 1))
                }),
                AdtKind::Opaque => true,
            }
        }
        TypeKind::Pattern(inner) => contains_reference(table, *inner, depth - 1),
        TypeKind::Dynamic { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => true,
    }
}

pub(super) fn is_enum_adt(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        })
    )
}

fn is_arg_checked_container(desc: &TypeDescriptor) -> bool {
    matches!(
        desc.candidate(),
        RepresentationCandidate::Vec
            | RepresentationCandidate::Box
            | RepresentationCandidate::Rc
            | RepresentationCandidate::Arc
            | RepresentationCandidate::BTreeMap
    ) || matches!(
        desc.boundary_kind(),
        BoundaryKind::Vec
            | BoundaryKind::Box
            | BoundaryKind::BTreeMap
            | BoundaryKind::BTreeSet
            | BoundaryKind::StdHashMap
            | BoundaryKind::StdHashSet
    ) || desc.well_known() == Some(WellKnownAdt::RawVec)
}

/// Whether `ty` is deeply immutable (`Freeze`) when stored inside a `HostBox<T>` (`State<T>` /
/// `Memo<T>` / `Context<T>`), so caching a `BoxRef` / `BoxVal` read keyed on handle identity is
/// sound.
///
/// Rejects Rust interior mutability (`UnsafeCell`/`SyncUnsafeCell`/`Cell`/`RefCell`/`Mutex`/
/// `RwLock`/atomics/opaque transparent wrappers) and all JS host handles (`HostBox`, `Ref`,
/// `JsValue`, `JsObject`, `JsArray`, etc.), while recursing through single-field transparent
/// newtypes (`struct UserId(u32)`, `NonZero<u32>`, `Duration`), `Rc<U>`, `Arc<U>`, `Box<U>`,
/// `Vec<U>`, `VecDeque<U>` (`RawVec<U>`), `BTreeMap`/`BTreeSet`/`HashMap`/`HashSet`, shared
/// immutable `&U`, structs, enums, tuples, arrays, and slices.
pub(super) fn is_freeze_box_payload(interns: &Interns, ty: TypeId, depth: u8) -> bool {
    let table = &interns.types;
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if is_unsafe_cell_descriptor(desc, interns) {
        return false;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::RefCell
            | RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLock
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard
    ) || desc.js.crosses_transparent_union
    {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    if is_js_host_boundary_handle(table, ty) {
        return false;
    }
    if depth == 0 {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str => true,
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            is_freeze_box_payload(interns, *element, depth - 1)
        }
        TypeKind::Reference {
            mutable: false,
            pointee,
        } => is_freeze_box_payload(interns, *pointee, depth - 1),
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| is_freeze_box_payload(interns, e, depth - 1)),
        TypeKind::Pattern(inner) => is_freeze_box_payload(interns, *inner, depth - 1),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return true;
            }
            if is_arg_checked_container(desc) {
                if !args.is_empty() {
                    return args
                        .iter()
                        .all(|&a| is_freeze_box_payload(interns, a, depth - 1));
                }
                if let AdtKind::Struct { fields, .. } = kind {
                    return fields
                        .iter()
                        .all(|f| is_freeze_box_payload(interns, f.ty, depth - 1));
                }
                return false;
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields
                    .iter()
                    .all(|f| is_freeze_box_payload(interns, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields
                        .iter()
                        .all(|f| is_freeze_box_payload(interns, f.ty, depth - 1))
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        TypeKind::Reference { mutable: true, .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Returns `true` iff a value of `ty` transitively contains Rust interior mutability
/// (`UnsafeCell`, `SyncUnsafeCell`, `Cell`, `RefCell`, `Mutex`, `RwLock`, or atomics), reachable
/// through references, raw pointers, arrays, slices, tuples, closures, structs, enums, unions, or
/// standard containers (`Rc<T>` / `Arc<T>` / `Box<T>` / `Vec<T>` / `RawVec<T>` / maps / sets).
///
/// `Rc<Freeze>` / `Arc<Freeze>` return `false` because refcount cells are internal bookkeeping and
/// not observable payload interior mutability; JS host handles return `false` because they are
/// tracked separately by [`super::mutable_box::MutableBoxAnalysis`] and [`is_freeze_box_payload`].
pub(super) fn type_contains_interior_mutability(interns: &Interns, ty: TypeId, depth: u8) -> bool {
    let table = &interns.types;
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if is_unsafe_cell_descriptor(desc, interns) {
        return true;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::RefCell
            | RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLock
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard
    ) {
        return true;
    }
    if desc.layout.is_zst() || is_js_host_boundary_handle(table, ty) || depth == 0 {
        return false;
    }
    match &desc.kind {
        TypeKind::Reference { pointee, .. }
        | TypeKind::RawPointer { pointee, .. }
        | TypeKind::Array {
            element: pointee, ..
        }
        | TypeKind::Slice(pointee)
        | TypeKind::Pattern(pointee) => {
            type_contains_interior_mutability(interns, *pointee, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| type_contains_interior_mutability(interns, e, depth - 1)),
        TypeKind::Closure { upvars, .. } => upvars
            .iter()
            .any(|&u| type_contains_interior_mutability(interns, u, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return false;
            }
            if is_arg_checked_container(desc) && !args.is_empty() {
                return args
                    .iter()
                    .any(|&a| type_contains_interior_mutability(interns, a, depth - 1));
            }
            match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => fields
                    .iter()
                    .any(|f| type_contains_interior_mutability(interns, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| type_contains_interior_mutability(interns, f.ty, depth - 1))
                }),
                AdtKind::Opaque => false,
            }
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Whether `ty` is a deeply immutable (`Freeze`), owned, sized, non-ZST type containing no
/// borrowed references, no transparent interior-mutability wrappers (`UnsafeCell`/`Cell`/`Atomic`),
/// and no mutable JS host handles (`HostBox`).
pub(super) fn is_deeply_freeze_gc_ty(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.is_zst() || is_host_handle_like(table, ty) {
        return false;
    }
    if depth == 0 {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str => true,
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            table.is_zst(*element) || is_deeply_freeze_gc_ty(table, *element, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| table.is_zst(e) || is_deeply_freeze_gc_ty(table, e, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return true;
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                if !args.is_empty() {
                    return args
                        .iter()
                        .all(|&a| table.is_zst(a) || is_deeply_freeze_gc_ty(table, a, depth - 1));
                }
                // Synthetic test `Vec` ADTs without generic args: verify declared fields.
                if let AdtKind::Struct { fields, .. } = kind {
                    return fields.iter().all(|f| {
                        table.is_zst(f.ty) || is_deeply_freeze_gc_ty(table, f.ty, depth - 1)
                    });
                }
                return false;
            }
            // Reject transparent wrappers (which include `UnsafeCell<T>`) unless explicitly
            // classified as `Vec`/`Box`/`String` above.
            if desc.js.transparent.is_some() {
                return false;
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields
                    .iter()
                    .all(|f| table.is_zst(f.ty) || is_deeply_freeze_gc_ty(table, f.ty, depth - 1)),
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields.iter().all(|f| {
                        table.is_zst(f.ty) || is_deeply_freeze_gc_ty(table, f.ty, depth - 1)
                    })
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        TypeKind::Pattern(inner) => is_deeply_freeze_gc_ty(table, *inner, depth - 1),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Like [`is_deeply_freeze_gc_ty`], except it also accepts shallow-copied JS host handles
/// (`Element`, `ReactNode`, `JsString`, `Callback`, etc., which are `!needs_drop && !needs_clone`)
/// while continuing to reject `UnsafeCell`/arbitrary transparent wrappers, references, raw
/// pointers, closures, trait objects, unions, opaques, and coroutines.
pub(super) fn is_deeply_freeze_for_memo_elision(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return false;
    }
    if is_host_handle_like(table, ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str => true,
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            table.is_zst(*element) || is_deeply_freeze_for_memo_elision(table, *element, depth - 1)
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .all(|&e| table.is_zst(e) || is_deeply_freeze_for_memo_elision(table, e, depth - 1)),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return true;
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                if !args.is_empty() {
                    return args.iter().all(|&a| {
                        table.is_zst(a) || is_deeply_freeze_for_memo_elision(table, a, depth - 1)
                    });
                }
                if let AdtKind::Struct { fields, .. } = kind {
                    return fields.iter().all(|f| {
                        table.is_zst(f.ty)
                            || is_deeply_freeze_for_memo_elision(table, f.ty, depth - 1)
                    });
                }
                return false;
            }
            if desc.js.transparent.is_some() {
                return false;
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields.iter().all(|f| {
                    table.is_zst(f.ty) || is_deeply_freeze_for_memo_elision(table, f.ty, depth - 1)
                }),
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields.iter().all(|f| {
                        table.is_zst(f.ty)
                            || is_deeply_freeze_for_memo_elision(table, f.ty, depth - 1)
                    })
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        TypeKind::Pattern(inner) => is_deeply_freeze_for_memo_elision(table, *inner, depth - 1),
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Returns `true` when `ty` is a shared immutable `&str` represented as a bare JS string primitive
/// (both `StrWireRepr::Bytes` and `StrWireRepr::HostUtf16`), never a `{ $b, $o, $l }` fat slice
/// (`!heap.fat_str()`, never `&mut str` or raw `*const/mut str`).
pub(super) fn is_thin_str_ref(table: &TypeTable, heap: &HeapPlan, ty: TypeId) -> bool {
    if heap.fat_str() {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized() || !matches!(desc.js.pointer_form(), None | Some(PointerForm::Str)) {
        return false;
    }
    matches!(
        desc.kind,
        TypeKind::Reference {
            mutable: false,
            pointee,
        } if matches!(
            table.get(table.peeled(pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        )
    )
}

pub(super) fn is_deeply_freeze_with_rcfree(
    interns: &Interns,
    heap: &HeapPlan,
    ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
    depth: u8,
) -> bool {
    let table = &interns.types;
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if is_unsafe_cell_descriptor(desc, interns) {
        return false;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::RefCell
            | RepresentationCandidate::RefCellRef
            | RepresentationCandidate::RefCellRefMut
            | RepresentationCandidate::Mutex
            | RepresentationCandidate::MutexGuard
            | RepresentationCandidate::RwLock
            | RepresentationCandidate::RwLockReadGuard
            | RepresentationCandidate::RwLockWriteGuard
    ) || desc.js.crosses_transparent_union
    {
        return false;
    }
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return false;
    }
    if is_host_handle_like(table, ty) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    if is_thin_str_ref(table, heap, ty) {
        return true;
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) && (committed_rcfree.contains(&ty) || committed_rcfree.contains(&table.peeled(ty)))
    {
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return false;
        };
        let Some(&payload_ty) = args.first() else {
            return false;
        };
        if table.is_zst(payload_ty) {
            return true;
        }
        return match table.get(payload_ty).map(|d| &d.kind) {
            Some(TypeKind::Str) => true,
            Some(TypeKind::Slice(elem)) => {
                table.is_zst(*elem)
                    || is_deeply_freeze_with_rcfree(
                        interns,
                        heap,
                        *elem,
                        committed_rcfree,
                        depth - 1,
                    )
            }
            _ => {
                is_deeply_freeze_with_rcfree(interns, heap, payload_ty, committed_rcfree, depth - 1)
            }
        };
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never
        | TypeKind::Str => true,
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            table.is_zst(*element)
                || is_deeply_freeze_with_rcfree(
                    interns,
                    heap,
                    *element,
                    committed_rcfree,
                    depth - 1,
                )
        }
        TypeKind::Tuple(elems) => elems.iter().all(|&e| {
            table.is_zst(e)
                || is_deeply_freeze_with_rcfree(interns, heap, e, committed_rcfree, depth - 1)
        }),
        TypeKind::Adt { args, kind, .. } => {
            if desc.candidate() == RepresentationCandidate::String {
                return true;
            }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                if !args.is_empty() {
                    return args.iter().all(|&a| {
                        table.is_zst(a)
                            || is_deeply_freeze_with_rcfree(
                                interns,
                                heap,
                                a,
                                committed_rcfree,
                                depth - 1,
                            )
                    });
                }
                if let AdtKind::Struct { fields, .. } = kind {
                    return fields.iter().all(|f| {
                        table.is_zst(f.ty)
                            || is_deeply_freeze_with_rcfree(
                                interns,
                                heap,
                                f.ty,
                                committed_rcfree,
                                depth - 1,
                            )
                    });
                }
                return false;
            }
            // Fail closed on unannotated transparent wrappers whose `needs_clone` exceeds their
            // peeled inner type (synthetic `UnsafeCell` test descriptors). Ordinary single-field
            // structs erased to `js.transparent` by `enum_repr` (e.g. `struct Wrapper(String)` or
            // `struct Shared<T>(Rc<Record<T>>)`) have already been checked against
            // `is_unsafe_cell_descriptor`, `RefCell`/`Mutex`/`RwLock`, and
            // `crosses_transparent_union` above and are recursively validated via their fields.
            if let Some(tf) = desc.js.transparent {
                if desc.js.needs_clone && !table.get(tf.ty).is_some_and(|d| d.js.needs_clone) {
                    return false;
                }
            }
            match kind {
                AdtKind::Struct { fields, .. } => fields.iter().all(|f| {
                    table.is_zst(f.ty)
                        || is_deeply_freeze_with_rcfree(
                            interns,
                            heap,
                            f.ty,
                            committed_rcfree,
                            depth - 1,
                        )
                }),
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields.iter().all(|f| {
                        table.is_zst(f.ty)
                            || is_deeply_freeze_with_rcfree(
                                interns,
                                heap,
                                f.ty,
                                committed_rcfree,
                                depth - 1,
                            )
                    })
                }),
                AdtKind::Union { .. } | AdtKind::Opaque => false,
            }
        }
        TypeKind::Pattern(inner) => {
            is_deeply_freeze_with_rcfree(interns, heap, *inner, committed_rcfree, depth - 1)
        }
        TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Opaque
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

pub(super) fn is_empty_noop_fn(func: &Func) -> bool {
    if func.blocks.len() != 1 {
        return false;
    }
    let blk = &func.blocks[RBlockId(0)];
    if !matches!(blk.term, RTerm::Return(None)) {
        return false;
    }
    blk.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Const(ConstTree::Unit)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    })
}

pub(super) fn is_noop_drop_glue(
    glue: &DropGlue,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    interns: &Interns,
) -> bool {
    match glue {
        DropGlue::None => true,
        DropGlue::Direct(r) => interns
            .str(r.link_name)
            .and_then(|s| funcs.get(s))
            .is_some_and(|res| res.as_ref().is_ok_and(|f| is_empty_noop_fn(f))),
        DropGlue::Dynamic => false,
    }
}

/// Computes which blocks can reach at least one `RTerm::Return(_)` in `func`.
pub(super) fn can_reach_return(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut work: Vec<RBlockId> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if matches!(blk.term, RTerm::Return(_)) {
            reach[bi.0 as usize] = true;
            work.push(bi);
        }
        blk.term.for_each_succ(|s| {
            preds[s.0 as usize].push(bi);
        });
    }
    while let Some(cur) = work.pop() {
        for &p in &preds[cur.0 as usize] {
            if !reach[p.0 as usize] {
                reach[p.0 as usize] = true;
                work.push(p);
            }
        }
    }
    reach
}

/// Returns `true` iff `func` can return normally AND every normal return path from entry executes
/// at least one direct React hook call or a callee in `must_call_react_hook`, guaranteeing it is
/// safe to prepend `react/compiler-runtime::c(N)` at entry block `RBlockId(0)`.
/// Returns `true` iff every path from entry executes a React hook (directly or via
/// `must_call_react_hook`) before returning normally OR throwing a catchable JS host value
/// (`HostIntrinsic::Throw` / `may_throw_host`, such as `mires_react::ssr::bailout_to_react_ssr()`).
///
/// Functions with an early SSR bailout (`if is_ssr_active() { throw_value(sentinel) }`) before
/// their hook call MUST return `false` so `custom_hooks` never hoists `react/compiler-runtime::c(N)`
/// ahead of the bailout and crashes with `Cannot read properties of null (reading 'useMemoCache')`.
pub(super) fn calls_hook_unconditionally(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    must_call_react_hook: &BTreeSet<JsName>,
    may_throw_host: &BTreeSet<JsName>,
) -> bool {
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return false;
    }
    let op_is_hook = |op: &Op| -> bool {
        if is_direct_react_hook_call(op, interns) {
            return true;
        }
        if matches!(
            call_host_intrinsic(op, interns),
            Some(
                HostIntrinsic::CallbackScoped
                    | HostIntrinsic::CallbackScopedMut
                    | HostIntrinsic::CallbackScopedOnce
            )
        ) {
            if let OpKind::Call { args, .. } = &op.kind {
                if let Some(&scope_arg) = args.get(1) {
                    if let Some(scope_fn) =
                        resolve_closure_fn_name(func.values[scope_arg].ty, interns, items)
                    {
                        return must_call_react_hook.contains(&scope_fn);
                    }
                }
            }
            return false;
        }
        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if let Some(cname) = interns.str(*link_name) {
                return must_call_react_hook.contains(cname);
            }
        }
        false
    };
    let op_throws_host = |op: &Op| -> bool {
        if let Some(intr) = call_host_intrinsic(op, interns) {
            if intr == HostIntrinsic::Throw {
                return true;
            }
            if matches!(
                intr,
                HostIntrinsic::CallbackScoped
                    | HostIntrinsic::CallbackScopedMut
                    | HostIntrinsic::CallbackScopedOnce
            ) {
                // Fail closed if either closure is unresolved or may throw a host value before the
                // hook is entered.
                if let OpKind::Call { args, .. } = &op.kind {
                    if args.len() < 2 {
                        return true;
                    }
                    for &arg in args.iter().take(2) {
                        let Some(cfn) =
                            resolve_closure_fn_name(func.values[arg].ty, interns, items)
                        else {
                            return true;
                        };
                        if may_throw_host.contains(&cfn) {
                            return true;
                        }
                    }
                }
                return false;
            }
            if matches!(intr, HostIntrinsic::BoxRef | HostIntrinsic::BoxMut) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            return may_throw_host.contains(&cfn);
                        }
                    }
                }
            }
            return false;
        }
        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic,
            ..
        } = &op.kind
        {
            if !semantic.is_host() {
                if let Some(cname) = interns.str(*link_name) {
                    return may_throw_host.contains(cname);
                }
            }
        }
        false
    };
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(bi) = stack.pop() {
        let blk = &func.blocks[bi];
        let mut saw_hook = false;
        for op in blk.all_ops() {
            if op_throws_host(op) {
                return false;
            }
            if op_is_hook(op) {
                saw_hook = true;
                break;
            }
        }
        if saw_hook {
            continue;
        }
        if matches!(blk.term, RTerm::Return(_)) {
            return false;
        }
        blk.term.for_each_succ(|s| {
            let si = s.0 as usize;
            if !visited[si] {
                visited[si] = true;
                stack.push(s);
            }
        });
    }
    true
}

/// Computes which blocks of `func` belong to any loop (cycle in the CFG).
pub(super) fn blocks_in_loops(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut in_loop = vec![false; n];
    // For every block `b`, check if `b` can reach `b` in >= 1 CFG step (O(B * (B + E)), fast
    // because function block counts are small and bounded).
    let mut visited = vec![false; n];
    let mut stack: Vec<RBlockId> = Vec::new();
    for (start, slot) in in_loop.iter_mut().enumerate() {
        visited.fill(false);
        stack.clear();
        func.blocks[RBlockId(start as u32)].term.for_each_succ(|s| {
            let si = s.0 as usize;
            if !visited[si] {
                visited[si] = true;
                stack.push(s);
            }
        });
        while let Some(cur) = stack.pop() {
            if cur.0 as usize == start {
                *slot = true;
                break;
            }
            func.blocks[cur].term.for_each_succ(|s| {
                let si = s.0 as usize;
                if !visited[si] {
                    visited[si] = true;
                    stack.push(s);
                }
            });
        }
    }
    in_loop
}

/// Returns `true` if any in-place mutation of SSA value `v` in `mut_locs` can execute at or after
/// `(bi, anchor_oi)` on the same dynamic instance of `v`.
///
/// When `v` is freshly allocated by `Aggregate`/`Const`/`Repeat`/`Call` at `def_bi`, crossing
/// `def_bi` creates a fresh storage instance, so CFG reachability from `bi`'s successors stops at
/// `def_bi`. Otherwise (params, `Copy`/`Move`, projections), `def_block` is `None` so any mutation
/// reachable across a backedge conservatively returns `true`.
pub(super) fn val_mutated_after_anchor(
    func: &Func,
    du: &DefsAndUses,
    v: ValueId,
    mut_locs: &[(RBlockId, usize)],
    bi: RBlockId,
    anchor_oi: usize,
) -> bool {
    if mut_locs.is_empty() {
        return false;
    }
    if mut_locs.iter().any(|&(mb, mo)| mb == bi && mo >= anchor_oi) {
        return true;
    }
    let fresh_def_block = du.defs[v].and_then(|(db, do_)| {
        matches!(
            func.blocks[db].op(do_).map(|o| &o.kind),
            Some(
                OpKind::Aggregate { .. }
                    | OpKind::Const(_)
                    | OpKind::Repeat { .. }
                    | OpKind::Call { .. }
            )
        )
        .then_some(db)
    });
    let mut visited = vec![false; func.blocks.len()];
    let mut work: Vec<RBlockId> = Vec::new();
    func.blocks[bi].term.for_each_succ(|s| {
        if Some(s) != fresh_def_block && !visited[s.0 as usize] {
            visited[s.0 as usize] = true;
            work.push(s);
        }
    });
    while let Some(cur) = work.pop() {
        func.blocks[cur].term.for_each_succ(|s| {
            if Some(s) != fresh_def_block && !visited[s.0 as usize] {
                visited[s.0 as usize] = true;
                work.push(s);
            }
        });
    }
    mut_locs.iter().any(|&(mb, _)| visited[mb.0 as usize])
}

#[derive(Clone)]
pub(super) struct DefsAndUses {
    pub(super) defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    pub(super) uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    pub(super) term_uses: IndexVec<ValueId, bool>,
}

pub(super) fn build_defs_and_uses(func: &Func) -> DefsAndUses {
    let n = func.values.len();
    let mut defs = IndexVec::from_elem(None, n);
    let mut uses = IndexVec::from_elem(Vec::new(), n);
    let mut term_uses = IndexVec::from_elem(false, n);
    for (bi, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi, oi));
            }
            op.kind.for_each_use(|v| {
                let list = &mut uses[v];
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            let inv_oi = block.plain_ops.len();
            if let Some(res) = inv.result {
                defs[res] = Some((bi, inv_oi));
            }
            inv.kind.for_each_use(|v| {
                let list = &mut uses[v];
                if list.last().copied() != Some((bi, inv_oi)) {
                    list.push((bi, inv_oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_uses[v] = true;
        });
    }
    DefsAndUses {
        defs,
        uses,
        term_uses,
    }
}

pub(super) fn const_u32_val(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<usize> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                if matches!(
                    table.get(table.peeled(func.values[v].ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer { .. })
                ) {
                    return usize::try_from(*bits).ok();
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(table, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(table, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn synthetic_type_id(tag: &[u8]) -> TypeId {
    let mut h = mires_object::jir::hash::Hasher128::new();
    h.write(b"mires.react_memo.synth_type_id.v1\0");
    h.write(tag);
    let d = h.finish();
    TypeId(u128::from(d.lo) | (u128::from(d.hi) << 64))
}

pub(super) fn ensure_memo_interns(interns: &mut Interns) -> MemoInternIds {
    let c_desc = Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Module(
                ModuleSpecifier::new("react/compiler-runtime").expect("non-empty module"),
            ),
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "c".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let c_body = c_desc
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix");
    let c_extern_bytes = interns.intern_bytes(c_body.as_bytes());
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_read = interns.intern_str("mires.host.read");
    let s_rawtojs = interns.intern_str("mires.host.rawtojs");
    let s_rawfromjs = interns.intern_str("mires.host.rawfromjs");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_memo_synth = interns.intern_str("__mires_react_memo");

    let mut max_ty_id = 0u128;
    let mut bool_ty: Option<TypeId> = None;
    let mut u32_ty: Option<TypeId> = None;
    let mut js_val_ty: Option<TypeId> = None;
    for d in interns.types.iter() {
        max_ty_id = max_ty_id.max(d.id.0);
        if matches!(d.kind, TypeKind::Bool)
            && d.js.transparent.is_none()
            && bool_ty.is_none_or(|cur| d.id < cur)
        {
            bool_ty = Some(d.id);
        }
        if matches!(
            d.kind,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            }
        ) && d.js.transparent.is_none()
            && u32_ty.is_none_or(|cur| d.id < cur)
        {
            u32_ty = Some(d.id);
        }
        if d.boundary_kind() == BoundaryKind::HostAny
            && is_host_handle_like(&interns.types, d.id)
            && js_val_ty.is_none_or(|cur| d.id < cur)
        {
            js_val_ty = Some(d.id);
        }
    }
    let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };
    let mut alloc_synth_id = |tag: &[u8], types: &TypeTable| -> TypeId {
        let preferred = synthetic_type_id(tag);
        if types.get(preferred).is_none() {
            preferred
        } else {
            max_ty_id = max_ty_id.saturating_add(1);
            TypeId(max_ty_id)
        }
    };
    let bool_ty = bool_ty.unwrap_or_else(|| {
        let id = alloc_synth_id(b"bool", &interns.types);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: plain_js(id, None),
        });
        id
    });
    let u32_ty = u32_ty.unwrap_or_else(|| {
        let id = alloc_synth_id(b"u32", &interns.types);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(
                id,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        id
    });
    let js_val_ty = js_val_ty.unwrap_or_else(|| {
        let id = alloc_synth_id(b"js_val", &interns.types);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 0x5245_4143_544d_454d,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_memo_synth,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: u32_ty,
                }),
                peeled: u32_ty,
                ..plain_js(u32_ty, None)
            },
        });
        id
    });

    MemoInternIds {
        c_extern_bytes,
        s_slotget,
        s_slotset,
        s_stricteq,
        s_read,
        s_rawtojs,
        s_rawfromjs,
        s_boxnew,
        s_memo_synth,
        bool_ty,
        u32_ty,
        js_val_ty,
    }
}

#[derive(Clone, Copy)]
pub(super) struct MemoInternIds {
    pub(super) c_extern_bytes: BytesId,
    pub(super) s_slotget: StrId,
    pub(super) s_slotset: StrId,
    pub(super) s_stricteq: StrId,
    pub(super) s_read: StrId,
    pub(super) s_rawtojs: StrId,
    pub(super) s_rawfromjs: StrId,
    pub(super) s_boxnew: StrId,
    pub(super) s_memo_synth: StrId,
    pub(super) bool_ty: TypeId,
    pub(super) u32_ty: TypeId,
    pub(super) js_val_ty: TypeId,
}

impl MemoInternIds {
    pub(super) fn hash_into(&self, h: &mut mires_object::jir::hash::Hasher128) {
        h.write(&self.c_extern_bytes.0.to_le_bytes());
        h.write(&self.s_slotget.0.to_le_bytes());
        h.write(&self.s_slotset.0.to_le_bytes());
        h.write(&self.s_stricteq.0.to_le_bytes());
        h.write(&self.s_read.0.to_le_bytes());
        h.write(&self.s_rawtojs.0.to_le_bytes());
        h.write(&self.s_rawfromjs.0.to_le_bytes());
        h.write(&self.s_boxnew.0.to_le_bytes());
        h.write(&self.s_memo_synth.0.to_le_bytes());
        h.write(&self.bool_ty.0.to_le_bytes());
        h.write(&self.u32_ty.0.to_le_bytes());
        h.write(&self.js_val_ty.0.to_le_bytes());
    }

    pub(super) fn content_digest(&self) -> mires_object::jir::hash::Hash128 {
        let mut h = mires_object::jir::hash::Hasher128::new();
        h.write(b"mires.react.memo_ids.v1\0");
        self.hash_into(&mut h);
        h.finish()
    }
}

pub(super) fn synthetic_def(salt: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 0,
        local_hash: 0x4d45_4d4f_0000_0000 ^ salt,
    }
}

pub(super) fn host_marker_op(
    result: Option<ValueId>,
    origin: OriginId,
    section: StrId,
    link_name: StrId,
    args: Vec<ValueId>,
    salt: u64,
) -> Op {
    let def = synthetic_def(salt);
    Op {
        result,
        origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: def,
                    instantiation: 0,
                },
                link_name,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def,
                helpers: Vec::new(),
            }),
        },
    }
}

// =================================================================================================
// Pass 5.2: Whole-Program Custom-Hook Memoization
// =================================================================================================

pub(super) fn resolve_closure_fn_name(
    closure_ty: TypeId,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    let mut cur = interns.types.peeled(closure_ty);
    for _ in 0..4 {
        let desc = interns.types.get(cur)?;
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => {
                cur = interns.types.peeled(*pointee);
            }
            TypeKind::Closure { def, .. } => {
                let item = ItemId {
                    definition: *def,
                    instantiation: cur.0,
                };
                return items.get(&item).map(|e| JsName::new(e.name.clone()));
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item = instance.map(|d| d.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: cur.0,
                });
                return items
                    .get(&item)
                    .map(|e| JsName::new(e.name.clone()))
                    .or_else(|| {
                        instance
                            .and_then(|d| interns.str(d.link_name))
                            .map(|s| JsName::new(s.to_owned()))
                    });
            }
            _ => return None,
        }
    }
    None
}

/// Resolves the body function name of a value-carrying `TypeKind::Closure` (taking its captured
/// environment as parameter 0), excluding `FnDef` function items and references.
pub(super) fn resolve_env_closure_fn_name(
    closure_ty: TypeId,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    let peeled = interns.types.peeled(closure_ty);
    let TypeKind::Closure { def, .. } = &interns.types.get(peeled)?.kind else {
        return None;
    };
    let item = ItemId {
        definition: *def,
        instantiation: peeled.0,
    };
    items.get(&item).map(|e| JsName::new(e.name.clone()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HostClosureReturn {
    /// Return value flows directly back to Rust as `op.result`.
    ToCallResult,
    /// Return value crosses the JS boundary (or is wrapped by runtime helpers) so returning a
    /// tracked cache or read-only value from the closure must fail closed.
    EscapesToJs,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct HostClosureArgSpec {
    pub(super) arg_idx: usize,
    pub(super) ret_mode: HostClosureReturn,
    /// Intrinsics lowered via `closure_thunk_and_drop` attach a drop callback whenever the closure
    /// type has `layout.needs_drop()`; fail closed unless the closure has no raw layout drop.
    pub(super) needs_no_drop_glue: bool,
}

pub(super) fn host_closure_arg_specs(
    intrinsic: HostIntrinsic,
    n_args: usize,
) -> &'static [HostClosureArgSpec] {
    pub(super) const SINGLE_JS: &[HostClosureArgSpec] = &[HostClosureArgSpec {
        arg_idx: 0,
        ret_mode: HostClosureReturn::EscapesToJs,
        needs_no_drop_glue: false,
    }];
    pub(super) const SINGLE_JS_DROP: &[HostClosureArgSpec] = &[HostClosureArgSpec {
        arg_idx: 0,
        ret_mode: HostClosureReturn::EscapesToJs,
        needs_no_drop_glue: true,
    }];
    pub(super) const SECOND_JS: &[HostClosureArgSpec] = &[HostClosureArgSpec {
        arg_idx: 1,
        ret_mode: HostClosureReturn::EscapesToJs,
        needs_no_drop_glue: false,
    }];
    pub(super) const SECOND_RUST: &[HostClosureArgSpec] = &[HostClosureArgSpec {
        arg_idx: 1,
        ret_mode: HostClosureReturn::ToCallResult,
        needs_no_drop_glue: false,
    }];
    pub(super) const SCOPED_TWO: &[HostClosureArgSpec] = &[
        HostClosureArgSpec {
            arg_idx: 0,
            ret_mode: HostClosureReturn::EscapesToJs,
            needs_no_drop_glue: false,
        },
        HostClosureArgSpec {
            arg_idx: 1,
            ret_mode: HostClosureReturn::ToCallResult,
            needs_no_drop_glue: false,
        },
    ];
    match intrinsic {
        HostIntrinsic::CallbackMut | HostIntrinsic::Task if n_args == 1 => SINGLE_JS,
        HostIntrinsic::Callback0
        | HostIntrinsic::Callback1
        | HostIntrinsic::Callback2
        | HostIntrinsic::Callback3
        | HostIntrinsic::Callback4
            if matches!(n_args, 1 | 2) =>
        {
            SINGLE_JS_DROP
        }
        HostIntrinsic::CallbackOnce | HostIntrinsic::CallbackDisposable | HostIntrinsic::Try
            if n_args == 1 =>
        {
            SINGLE_JS_DROP
        }
        HostIntrinsic::Settled if n_args == 2 => SECOND_JS,
        HostIntrinsic::BoxRef | HostIntrinsic::BoxMut if n_args == 2 => SECOND_RUST,
        HostIntrinsic::CallbackScoped
        | HostIntrinsic::CallbackScopedMut
        | HostIntrinsic::CallbackScopedOnce
            if n_args == 2 =>
        {
            SCOPED_TWO
        }
        _ => &[],
    }
}

pub(super) fn ty_needs_raw_layout_drop(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    types
        .get(peeled)
        .is_none_or(|desc| desc.layout.needs_drop())
}

/// Returns `true` if `val` is a zero-payload enum variant constant (e.g., `Option::None` written
/// by `Option::take` when clearing a `HostBox::with_ref` closure cell).
pub(super) fn is_empty_enum_variant_val(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut val: ValueId,
) -> bool {
    for _ in 0..8 {
        let Some((bi, oi)) = defs[val] else {
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => val = *s,
            OpKind::Const(ConstTree::Variant { fields, .. }) => return fields.is_empty(),
            OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. }) => return true,
            OpKind::Aggregate { fields, .. } => return fields.is_empty(),
            _ => return false,
        }
    }
    false
}

// =================================================================================================
// Shared Host-Handle Mutation & Alias Analysis (fail-closed)
// =================================================================================================

/// Host-handle in-place mutation locations `(block, op_idx)` per SSA value, stack cell, and
/// multi-field aggregate field index, derived strictly from SSA, host-intrinsic, extern-descriptor,
/// and whole-program read-only semantics.
pub(super) struct HostMutationFacts {
    pub(super) val_mut_locs: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    pub(super) cell_mut_locs: IndexVec<CellId, Vec<(RBlockId, usize)>>,
    pub(super) val_mut_fields: BTreeMap<ValueId, BTreeSet<u32>>,
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum HostAliasNode {
    Val(ValueId),
    Cell(CellId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HostMutationTarget {
    None,
    Arg(usize),
    AllHostArgs,
}

pub(super) fn classify_call_host_mutation(
    op: &Op,
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    host_args_readonly: &BTreeSet<JsName>,
) -> HostMutationTarget {
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return HostMutationTarget::None;
    };
    if let Some(intr) = call_host_intrinsic(op, interns) {
        return match intr {
            HostIntrinsic::PropSet
            | HostIntrinsic::SlotSet
            | HostIntrinsic::BoxMut
            | HostIntrinsic::BoxTake
            | HostIntrinsic::BoxDrop
            | HostIntrinsic::Map(
                MapIntrinsic::Clear
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::TryGetMut,
            ) => HostMutationTarget::Arg(0),
            HostIntrinsic::BoxNew
            | HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4 => {
                if args.len() >= 2 {
                    HostMutationTarget::Arg(1)
                } else {
                    HostMutationTarget::None
                }
            }
            HostIntrinsic::BoxRef => {
                let pure_clos = args
                    .get(1)
                    .and_then(|&c| resolve_closure_fn_name(func.values[c].ty, interns, items))
                    .is_some_and(|cfn| host_args_readonly.contains(&cfn));
                if pure_clos {
                    HostMutationTarget::None
                } else {
                    HostMutationTarget::AllHostArgs
                }
            }
            HostIntrinsic::Undefined
            | HostIntrinsic::Null
            | HostIntrinsic::IsUndefined
            | HostIntrinsic::IsNull
            | HostIntrinsic::Truthy
            | HostIntrinsic::StrictEq
            | HostIntrinsic::SameCaptureIdentity
            | HostIntrinsic::Add
            | HostIntrinsic::IsBoolean
            | HostIntrinsic::IsNumber
            | HostIntrinsic::IsBigInt
            | HostIntrinsic::IsString
            | HostIntrinsic::IsFunction
            | HostIntrinsic::IsObject
            | HostIntrinsic::IsError
            | HostIntrinsic::IsInteger
            | HostIntrinsic::BigIntRange
            | HostIntrinsic::Erase
            | HostIntrinsic::Read
            | HostIntrinsic::BadRead
            | HostIntrinsic::Uint8ArrayFromBytes
            | HostIntrinsic::Uint8ArrayLength
            | HostIntrinsic::ObjLit
            | HostIntrinsic::ArrLit
            | HostIntrinsic::SlotGet
            | HostIntrinsic::PropGet
            | HostIntrinsic::VecArr
            | HostIntrinsic::BoxVal
            | HostIntrinsic::BoxAlive
            | HostIntrinsic::RawToJs
            | HostIntrinsic::RawFromJs
            | HostIntrinsic::OpaqueToJs
            | HostIntrinsic::OpaqueFromJs
            | HostIntrinsic::Init
            | HostIntrinsic::Once
            | HostIntrinsic::NoMemo
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackDisposable
            | HostIntrinsic::Map(
                MapIntrinsic::New
                | MapIntrinsic::Len
                | MapIntrinsic::Has
                | MapIntrinsic::TryGet
                | MapIntrinsic::Keys
                | MapIntrinsic::Values,
            ) => HostMutationTarget::None,
            HostIntrinsic::Spawn
            | HostIntrinsic::FuturePromise
            | HostIntrinsic::Settled
            | HostIntrinsic::Task
            | HostIntrinsic::ImportChunk
            | HostIntrinsic::Throw
            | HostIntrinsic::Abort
            | HostIntrinsic::Invoke
            | HostIntrinsic::Construct
            | HostIntrinsic::Try
            | HostIntrinsic::CallbackScoped
            | HostIntrinsic::CallbackScopedMut
            | HostIntrinsic::CallbackScopedOnce
            | HostIntrinsic::Uint8ArrayIntoBytes => HostMutationTarget::AllHostArgs,
        };
    }
    if let Some(payload) = semantic.host_payload() {
        return match payload {
            HostPayload::Extern(_) => {
                if is_jsx_element_creation_call(op, interns)
                    || is_memo_cache_alloc(op, interns).is_some()
                    || is_direct_react_hook_call(op, interns)
                {
                    return HostMutationTarget::None;
                }
                let Some(desc) = decode_extern_desc(op, interns) else {
                    return HostMutationTarget::AllHostArgs;
                };
                if is_read_only_extern_desc(&desc)
                    || is_fresh_local_host_ctor_desc(&desc, args.len())
                {
                    HostMutationTarget::None
                } else if is_first_arg_only_mutating_extern_desc(&desc) {
                    HostMutationTarget::Arg(0)
                } else {
                    HostMutationTarget::AllHostArgs
                }
            }
            HostPayload::Block(_) | HostPayload::Marker { .. } | HostPayload::Map { .. } => {
                HostMutationTarget::AllHostArgs
            }
        };
    }
    match semantic {
        CallSemantic::GlobalAllocator | CallSemantic::Standard(_) => HostMutationTarget::None,
        CallSemantic::Ordinary | CallSemantic::RawParts => match callee {
            RCallee::Nop => HostMutationTarget::None,
            RCallee::Runtime {
                sysroot: true,
                member,
            } if matches!(semantic, CallSemantic::RawParts)
                && interns.str(*member).is_some_and(|m| {
                    matches!(m, "slice_from_parts" | "str_from_parts" | "byte_slice_ref")
                }) =>
            {
                HostMutationTarget::None
            }
            RCallee::Runtime {
                sysroot: false,
                member,
            } if interns.str(*member)
                == Some(mires_runtime::rt_helper::ShimHelper::BoxVal.js_name()) =>
            {
                HostMutationTarget::None
            }
            RCallee::Runtime {
                sysroot: false,
                member,
            } if interns.str(*member)
                == Some(mires_runtime::rt_helper::ShimHelper::BoxMut.js_name()) =>
            {
                HostMutationTarget::Arg(0)
            }
            RCallee::Direct { link_name, .. } => {
                let is_ro = interns
                    .str(*link_name)
                    .is_some_and(|s| host_args_readonly.contains(s));
                if is_ro {
                    HostMutationTarget::None
                } else {
                    HostMutationTarget::AllHostArgs
                }
            }
            RCallee::Indirect { .. }
            | RCallee::Virtual { .. }
            | RCallee::Foreign { .. }
            | RCallee::Runtime { .. } => HostMutationTarget::AllHostArgs,
        },
        CallSemantic::Host(_) => HostMutationTarget::AllHostArgs,
    }
}

fn reachable_blocks_from_entry(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut reach = vec![false; n];
    if n == 0 {
        return reach;
    }
    reach[0] = true;
    let mut stack = vec![RBlockId(0)];
    while let Some(bi) = stack.pop() {
        func.blocks[bi].term.for_each_target(|t| {
            let idx = t.block.0 as usize;
            if !reach[idx] {
                reach[idx] = true;
                stack.push(t.block);
            }
        });
    }
    reach
}

struct HostMutCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    items: &'a ItemIndex,
    host_args_readonly: &'a BTreeSet<JsName>,
    produces_jsx: &'a BTreeSet<JsName>,
}

struct HostMutationGraph {
    fwd_edges: BTreeMap<HostAliasNode, Vec<HostAliasNode>>,
    bwd_edges: BTreeMap<HostAliasNode, Vec<HostAliasNode>>,
    field_bwd: BTreeMap<ValueId, Vec<(ValueId, u32)>>,
    field_fwd: BTreeMap<(ValueId, u32), Vec<ValueId>>,
    agg_field_src: BTreeMap<(ValueId, u32), ValueId>,
    copy_bwd: BTreeMap<ValueId, Vec<ValueId>>,
    copy_fwd: BTreeMap<ValueId, Vec<ValueId>>,
    seeds: Vec<(HostAliasNode, (RBlockId, usize))>,
}

impl HostMutationGraph {
    fn new() -> Self {
        Self {
            fwd_edges: BTreeMap::new(),
            bwd_edges: BTreeMap::new(),
            field_bwd: BTreeMap::new(),
            field_fwd: BTreeMap::new(),
            agg_field_src: BTreeMap::new(),
            copy_bwd: BTreeMap::new(),
            copy_fwd: BTreeMap::new(),
            seeds: Vec::new(),
        }
    }

    fn add_dir(&mut self, src: HostAliasNode, dst: HostAliasNode) {
        self.fwd_edges.entry(src).or_default().push(dst);
        self.bwd_edges.entry(dst).or_default().push(src);
    }

    fn record_op(&mut self, ctx: &HostMutCtx<'_>, op: &Op, loc: (RBlockId, usize)) {
        let func = ctx.func;
        let interns = ctx.interns;
        let types = &interns.types;
        let may_hold_host = |ty: TypeId| type_may_contain_host_handle(types, ty, 6);
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                if let Some(r) = op.result {
                    if may_hold_host(func.values[*s].ty) || may_hold_host(func.values[r].ty) {
                        self.add_dir(HostAliasNode::Val(*s), HostAliasNode::Val(r));
                        self.copy_bwd.entry(r).or_default().push(*s);
                        self.copy_fwd.entry(*s).or_default().push(r);
                    }
                }
            }
            OpKind::Deref(s) => {
                if let Some(r) = op.result {
                    if may_hold_host(func.values[r].ty) || may_hold_host(func.values[*s].ty) {
                        self.add_dir(HostAliasNode::Val(*s), HostAliasNode::Val(r));
                    }
                }
            }
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if let Some(r) = op.result {
                    if let Some((fi, _)) = single_non_zst_field(types, func.values[r].ty) {
                        if let Some(&fv) = fields.get(fi as usize) {
                            if may_hold_host(func.values[fv].ty) || may_hold_host(func.values[r].ty)
                            {
                                self.add_dir(HostAliasNode::Val(fv), HostAliasNode::Val(r));
                            }
                        }
                    } else {
                        for (i, &fv) in fields.iter().enumerate() {
                            if types.is_zst(func.values[fv].ty)
                                || !may_hold_host(func.values[fv].ty)
                            {
                                continue;
                            }
                            if *variant == 0 && !is_enum_adt(types, func.values[r].ty) {
                                let fi = i as u32;
                                self.fwd_edges
                                    .entry(HostAliasNode::Val(r))
                                    .or_default()
                                    .push(HostAliasNode::Val(fv));
                                self.agg_field_src.insert((r, fi), fv);
                                self.field_bwd.entry(fv).or_default().push((r, fi));
                            } else {
                                self.add_dir(HostAliasNode::Val(fv), HostAliasNode::Val(r));
                            }
                        }
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if let Some(r) = op.result {
                    if variant.is_none()
                        && single_non_zst_field(types, func.values[*base].ty).map(|(f, _)| f)
                            == Some(*field)
                    {
                        if may_hold_host(func.values[*base].ty) || may_hold_host(func.values[r].ty)
                        {
                            self.add_dir(HostAliasNode::Val(*base), HostAliasNode::Val(r));
                        }
                    } else if may_hold_host(func.values[r].ty) {
                        self.fwd_edges
                            .entry(HostAliasNode::Val(*base))
                            .or_default()
                            .push(HostAliasNode::Val(r));
                        if variant.is_none() {
                            self.field_bwd.entry(r).or_default().push((*base, *field));
                            self.field_fwd.entry((*base, *field)).or_default().push(r);
                        } else {
                            self.bwd_edges
                                .entry(HostAliasNode::Val(r))
                                .or_default()
                                .push(HostAliasNode::Val(*base));
                        }
                    }
                }
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if let Some(r) = op.result {
                    match root {
                        Root::Value(v) => {
                            if may_hold_host(func.values[*v].ty) || may_hold_host(func.values[r].ty)
                            {
                                if is_single_field_proj_path(types, func.values[*v].ty, path) {
                                    self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Val(r));
                                } else if path.len() == 1 {
                                    if let Proj::Field { field, .. } = path[0] {
                                        self.fwd_edges
                                            .entry(HostAliasNode::Val(*v))
                                            .or_default()
                                            .push(HostAliasNode::Val(r));
                                        self.field_bwd.entry(r).or_default().push((*v, field));
                                        self.field_fwd.entry((*v, field)).or_default().push(r);
                                    } else {
                                        self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Val(r));
                                    }
                                } else {
                                    self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Val(r));
                                }
                            }
                        }
                        Root::Cell(c) => {
                            if may_hold_host(func.cells[*c].ty) || may_hold_host(func.values[r].ty)
                            {
                                self.add_dir(HostAliasNode::Cell(*c), HostAliasNode::Val(r));
                            }
                        }
                    }
                }
            }
            OpKind::CellStore { cell, v } => {
                if may_hold_host(func.values[*v].ty) || may_hold_host(func.cells[*cell].ty) {
                    self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Cell(*cell));
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(r) = op.result {
                    if may_hold_host(func.cells[*cell].ty) || may_hold_host(func.values[r].ty) {
                        self.add_dir(HostAliasNode::Cell(*cell), HostAliasNode::Val(r));
                    }
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if may_hold_host(func.values[*v].ty) || may_hold_host(func.values[*ptr].ty) {
                    self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Val(*ptr));
                }
            }
            OpKind::SetField { base, v, .. } => {
                if may_hold_host(func.values[*v].ty) {
                    self.add_dir(HostAliasNode::Val(*v), HostAliasNode::Val(*base));
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                self.record_intrinsic(ctx, op, *name, args);
            }
            OpKind::SoaVec(soa) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::PtrCopy { src, dst, .. }
                    if may_hold_host(func.values[src].ty) =>
                {
                    self.add_dir(HostAliasNode::Val(src), HostAliasNode::Val(dst));
                }
                mires_jir_ssa::repr::SoaVecAction::TypedSwapNonoverlapping { a, b }
                | mires_jir_ssa::repr::SoaVecAction::SliceRevSwap { a, b, .. }
                    if may_hold_host(func.values[a].ty) =>
                {
                    self.add_dir(HostAliasNode::Val(a), HostAliasNode::Val(b));
                    self.add_dir(HostAliasNode::Val(b), HostAliasNode::Val(a));
                }
                _ => {}
            },
            OpKind::Host { .. } => {
                op.kind.for_each_use(|u| {
                    if may_hold_host(func.values[u].ty) {
                        self.seeds.push((HostAliasNode::Val(u), loc));
                    }
                });
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                self.record_call(ctx, op, loc, callee, args, semantic);
            }
            _ => {}
        }
    }

    fn record_intrinsic(&mut self, ctx: &HostMutCtx<'_>, op: &Op, name: StrId, args: &[ValueId]) {
        let func = ctx.func;
        let interns = ctx.interns;
        let may_hold_host = |ty: TypeId| type_may_contain_host_handle(&interns.types, ty, 6);
        let Some(iname) = interns.str(name) else {
            return;
        };
        match iname {
            "transmute" | "transmute_unchecked" | "read_via_copy" => {
                if let (Some(&a0), Some(r)) = (args.first(), op.result) {
                    if may_hold_host(func.values[a0].ty) || may_hold_host(func.values[r].ty) {
                        self.add_dir(HostAliasNode::Val(a0), HostAliasNode::Val(r));
                    }
                }
            }
            "copy" | "copy_nonoverlapping" => {
                if let (Some(&src), Some(&dst)) = (args.first(), args.get(1)) {
                    if may_hold_host(func.values[src].ty) {
                        self.add_dir(HostAliasNode::Val(src), HostAliasNode::Val(dst));
                    }
                }
            }
            "write_via_move" => {
                if let (Some(&dst), Some(&val)) = (args.first(), args.get(1)) {
                    if may_hold_host(func.values[val].ty) {
                        self.add_dir(HostAliasNode::Val(val), HostAliasNode::Val(dst));
                    }
                }
            }
            "typed_swap_nonoverlapping" => {
                if let (Some(&a), Some(&b)) = (args.first(), args.get(1)) {
                    if may_hold_host(func.values[a].ty) {
                        self.add_dir(HostAliasNode::Val(a), HostAliasNode::Val(b));
                        self.add_dir(HostAliasNode::Val(b), HostAliasNode::Val(a));
                    }
                }
            }
            _ => {}
        }
    }

    fn record_call(
        &mut self,
        ctx: &HostMutCtx<'_>,
        op: &Op,
        loc: (RBlockId, usize),
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) {
        let HostMutCtx {
            func,
            interns,
            du,
            items,
            host_args_readonly,
            produces_jsx,
        } = *ctx;
        let types = &interns.types;
        let may_hold_host = |ty: TypeId| type_may_contain_host_handle(types, ty, 6);
        match classify_call_host_mutation(op, func, interns, items, host_args_readonly) {
            HostMutationTarget::None => {}
            HostMutationTarget::Arg(idx) => {
                if let Some(&target) = args.get(idx) {
                    self.seeds.push((HostAliasNode::Val(target), loc));
                }
            }
            HostMutationTarget::AllHostArgs => {
                for &a in args {
                    if may_hold_host(func.values[a].ty) {
                        self.seeds.push((HostAliasNode::Val(a), loc));
                    }
                }
            }
        }
        let Some(r) = op.result else { return };
        if let Some(intr) = call_host_intrinsic(op, interns) {
            match intr {
                HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::OpaqueFromJs
                    if args.len() == 1 =>
                {
                    self.add_dir(HostAliasNode::Val(args[0]), HostAliasNode::Val(r));
                }
                HostIntrinsic::PropGet if args.len() == 2 => {
                    self.bwd_edges
                        .entry(HostAliasNode::Val(r))
                        .or_default()
                        .push(HostAliasNode::Val(args[0]));
                }
                HostIntrinsic::SlotGet if args.len() == 2 => {
                    if let Some(idx) = const_u32_val(func, types, &du.defs, args[1])
                        .and_then(|u| u32::try_from(u).ok())
                    {
                        self.field_bwd.entry(r).or_default().push((args[0], idx));
                        self.field_fwd.entry((args[0], idx)).or_default().push(r);
                        self.fwd_edges
                            .entry(HostAliasNode::Val(args[0]))
                            .or_default()
                            .push(HostAliasNode::Val(r));
                    } else {
                        self.bwd_edges
                            .entry(HostAliasNode::Val(r))
                            .or_default()
                            .push(HostAliasNode::Val(args[0]));
                    }
                }
                _ => {}
            }
        } else if let Some(desc) = decode_extern_desc(op, interns) {
            if matches!(
                desc.op,
                JsOp::Get {
                    root: MemberRoot::Argument,
                    ..
                } | JsOp::Index {
                    root: IndexedRoot::Argument,
                    ..
                }
            ) {
                if let Some(&a0) = args.first() {
                    self.bwd_edges
                        .entry(HostAliasNode::Val(r))
                        .or_default()
                        .push(HostAliasNode::Val(a0));
                }
            }
        } else if matches!(semantic, CallSemantic::Standard(_))
            || (matches!(semantic, CallSemantic::RawParts)
                && matches!(callee, RCallee::Runtime { sysroot: true, .. }))
        {
            if may_hold_host(func.values[r].ty) {
                if let Some(&a0) = args.first() {
                    if may_hold_host(func.values[a0].ty) {
                        self.add_dir(HostAliasNode::Val(a0), HostAliasNode::Val(r));
                    }
                }
            }
        } else if let (
            CallSemantic::Ordinary | CallSemantic::RawParts,
            RCallee::Direct { link_name, .. },
        ) = (semantic, callee)
        {
            if may_hold_host(func.values[r].ty)
                && interns
                    .str(*link_name)
                    .is_some_and(|s| host_args_readonly.contains(s) && !produces_jsx.contains(s))
            {
                for &a in args {
                    if may_hold_host(func.values[a].ty) {
                        self.add_dir(HostAliasNode::Val(a), HostAliasNode::Val(r));
                    }
                }
            }
        }
    }

    fn solve(self, n_vals: usize, n_cells: usize) -> HostMutationFacts {
        if self.seeds.is_empty() {
            return HostMutationFacts {
                val_mut_locs: IndexVec::from_elem(Vec::new(), n_vals),
                cell_mut_locs: IndexVec::from_elem(Vec::new(), n_cells),
                val_mut_fields: BTreeMap::new(),
            };
        }

        let mut val_sets: IndexVec<ValueId, BTreeSet<(RBlockId, usize)>> =
            IndexVec::from_elem(BTreeSet::new(), n_vals);
        let mut cell_sets: IndexVec<CellId, BTreeSet<(RBlockId, usize)>> =
            IndexVec::from_elem(BTreeSet::new(), n_cells);
        let mut field_sets: BTreeMap<(ValueId, u32), BTreeSet<(RBlockId, usize)>> = BTreeMap::new();

        // Phase A: Backward from each mutation target to aliased origins and aggregate field slots.
        let mut bwd_work: Vec<(HostAliasNode, (RBlockId, usize))> = Vec::new();
        let mut field_bwd_work: Vec<(ValueId, u32, (RBlockId, usize))> = Vec::new();
        for (node, loc) in self.seeds {
            let inserted = match node {
                HostAliasNode::Val(v) => val_sets[v].insert(loc),
                HostAliasNode::Cell(c) => cell_sets[c].insert(loc),
            };
            if inserted {
                bwd_work.push((node, loc));
            }
        }
        while !bwd_work.is_empty() || !field_bwd_work.is_empty() {
            while let Some((node, loc)) = bwd_work.pop() {
                if let Some(prevs) = self.bwd_edges.get(&node) {
                    for &prev in prevs {
                        let inserted = match prev {
                            HostAliasNode::Val(v) => val_sets[v].insert(loc),
                            HostAliasNode::Cell(c) => cell_sets[c].insert(loc),
                        };
                        if inserted {
                            bwd_work.push((prev, loc));
                        }
                    }
                }
                if let HostAliasNode::Val(v) = node {
                    if let Some(parents) = self.field_bwd.get(&v) {
                        for &(base, fi) in parents {
                            if field_sets.entry((base, fi)).or_default().insert(loc) {
                                field_bwd_work.push((base, fi, loc));
                            }
                        }
                    }
                }
            }
            while let Some((base, fi, loc)) = field_bwd_work.pop() {
                if let Some(&fv) = self.agg_field_src.get(&(base, fi)) {
                    if val_sets[fv].insert(loc) {
                        bwd_work.push((HostAliasNode::Val(fv), loc));
                    }
                }
                if let Some(prevs) = self.copy_bwd.get(&base) {
                    for &prev in prevs {
                        if field_sets.entry((prev, fi)).or_default().insert(loc) {
                            field_bwd_work.push((prev, fi, loc));
                        }
                    }
                }
            }
        }

        // Phase B: Forward from mutated origins/cells/fields to derived aliases, loads, and fields.
        let mut fwd_work: Vec<(HostAliasNode, (RBlockId, usize))> = Vec::new();
        for (v, locs) in val_sets.iter_enumerated() {
            for &loc in locs {
                fwd_work.push((HostAliasNode::Val(v), loc));
            }
        }
        for (c, locs) in cell_sets.iter_enumerated() {
            for &loc in locs {
                fwd_work.push((HostAliasNode::Cell(c), loc));
            }
        }
        let mut field_fwd_work: Vec<(ValueId, u32, (RBlockId, usize))> = Vec::new();
        for (&(base, fi), locs) in &field_sets {
            for &loc in locs {
                field_fwd_work.push((base, fi, loc));
            }
        }
        while !fwd_work.is_empty() || !field_fwd_work.is_empty() {
            while let Some((node, loc)) = fwd_work.pop() {
                if let Some(nexts) = self.fwd_edges.get(&node) {
                    for &next in nexts {
                        let inserted = match next {
                            HostAliasNode::Val(v) => val_sets[v].insert(loc),
                            HostAliasNode::Cell(c) => cell_sets[c].insert(loc),
                        };
                        if inserted {
                            fwd_work.push((next, loc));
                        }
                    }
                }
            }
            while let Some((base, fi, loc)) = field_fwd_work.pop() {
                if let Some(extracts) = self.field_fwd.get(&(base, fi)) {
                    for &r in extracts {
                        if val_sets[r].insert(loc) {
                            fwd_work.push((HostAliasNode::Val(r), loc));
                        }
                    }
                }
                if let Some(nexts) = self.copy_fwd.get(&base) {
                    for &next in nexts {
                        if field_sets.entry((next, fi)).or_default().insert(loc) {
                            field_fwd_work.push((next, fi, loc));
                        }
                    }
                }
            }
        }

        let mut val_mut_fields: BTreeMap<ValueId, BTreeSet<u32>> = BTreeMap::new();
        for ((base, fi), locs) in field_sets {
            if !locs.is_empty() {
                val_mut_fields.entry(base).or_default().insert(fi);
            }
        }

        HostMutationFacts {
            val_mut_locs: val_sets
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect(),
            cell_mut_locs: cell_sets
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect(),
            val_mut_fields,
        }
    }
}

/// Collects all in-place JS host-handle mutations in `func` (fail-closed) and propagates them
/// backward through SSA aliasing to origins/cells/fields and forward to derived aliases/loads.
pub(super) fn collect_host_mutations(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    host_args_readonly: &BTreeSet<JsName>,
    produces_jsx: &BTreeSet<JsName>,
) -> HostMutationFacts {
    let types = &interns.types;
    let reach = reachable_blocks_from_entry(func);
    let du = build_defs_and_uses(func);
    let may_hold_host = |ty: TypeId| type_may_contain_host_handle(types, ty, 6);

    let ctx = HostMutCtx {
        func,
        interns,
        du: &du,
        items,
        host_args_readonly,
        produces_jsx,
    };
    let mut graph = HostMutationGraph::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !reach[bi.0 as usize] {
            continue;
        }
        let max_oi = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        for oi in 0..max_oi {
            if let Some(op) = blk.op(oi) {
                graph.record_op(&ctx, op, (bi, oi));
            }
        }
        blk.term.for_each_target(|t| {
            let params = &func.blocks[t.block].params;
            for (&arg, &param) in t.args.iter().zip(params.iter()) {
                if may_hold_host(func.values[arg].ty) || may_hold_host(func.values[param].ty) {
                    graph.add_dir(HostAliasNode::Val(arg), HostAliasNode::Val(param));
                    graph.copy_bwd.entry(param).or_default().push(arg);
                    graph.copy_fwd.entry(arg).or_default().push(param);
                }
            }
        });
    }

    graph.solve(func.values.len(), func.cells.len())
}

/// Returns `true` when a mutation or move at `(mb, mo)` may execute along any path from `(sb, so)`
/// to the downstream anchor `(bi, anchor_oi)` to which `(sb, so)` is being sunk.
///
/// - Intra-block (`sb == bi && so <= anchor_oi`): only locations in the same block with
///   `so <= mo < anchor_oi` can intervene.
/// - Cross-block (`sb != bi`): a location can intervene iff it lies in `sb` at/after `so`, in `bi`
///   before `anchor_oi`, or in a block `mb` that is forward-reachable from `sb`'s successors
///   without crossing `bi` AND from which `bi` is reachable (excluding unwind, panic, and exit
///   blocks that cannot flow into `bi`).
pub(super) fn mut_may_lie_between(
    func: &Func,
    sb: RBlockId,
    so: usize,
    bi: RBlockId,
    anchor_oi: usize,
    mb: RBlockId,
    mo: usize,
) -> bool {
    if sb == bi {
        if so > anchor_oi {
            return true;
        }
        return mb == sb && mo >= so && mo < anchor_oi;
    }
    if mb == sb && mo >= so {
        return true;
    }
    if mb == bi && mo < anchor_oi {
        return true;
    }
    let mut visited = BTreeSet::new();
    let mut work = Vec::new();
    func.blocks[sb].term.for_each_target(|t| {
        if t.block != bi && visited.insert(t.block) {
            work.push(t.block);
        }
    });
    let mut reached_mb = false;
    while let Some(cur) = work.pop() {
        if cur == mb {
            reached_mb = true;
            break;
        }
        func.blocks[cur].term.for_each_target(|t| {
            if t.block != bi && visited.insert(t.block) {
                work.push(t.block);
            }
        });
    }
    if !reached_mb {
        return false;
    }
    let mut reach_bi_visited = BTreeSet::new();
    let mut reach_bi_work = Vec::new();
    reach_bi_visited.insert(mb);
    reach_bi_work.push(mb);
    while let Some(cur) = reach_bi_work.pop() {
        let mut hit_bi = false;
        func.blocks[cur].term.for_each_target(|t| {
            if t.block == bi {
                hit_bi = true;
            } else if reach_bi_visited.insert(t.block) {
                reach_bi_work.push(t.block);
            }
        });
        if hit_bi {
            return true;
        }
    }
    false
}

/// Checks whether sinking `(sb, so)` to `(bi, anchor_oi)` would move any read of an SSA value or
/// non-local `Cell` past an intervening move or in-place mutation (`val_mut_locs`, `cell_mut_locs`,
/// or `cell_stores`) outside `exempt_ops`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared sinking safety check across scope and keyed memo planners"
)]
pub(super) fn op_sinks_past_move_or_mut(
    func: &Func,
    du: &DefsAndUses,
    exempt_ops: &BTreeSet<(RBlockId, usize)>,
    local_cells: &BTreeSet<CellId>,
    (sb, so): (RBlockId, usize),
    (bi, anchor_oi): (RBlockId, usize),
    move_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    val_mut_locs: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    cell_stores: &IndexVec<CellId, Vec<(RBlockId, usize, ValueId)>>,
    cell_mut_locs: &IndexVec<CellId, Vec<(RBlockId, usize)>>,
) -> bool {
    let Some(sop) = func.blocks[sb].op(so) else {
        return false;
    };
    let mut bad = false;
    let check_cell_muts = |c: CellId, bad: &mut bool| {
        if *bad || local_cells.contains(&c) {
            return;
        }
        for &(mb, mo) in &cell_mut_locs[c] {
            if !exempt_ops.contains(&(mb, mo))
                && mut_may_lie_between(func, sb, so, bi, anchor_oi, mb, mo)
            {
                *bad = true;
                return;
            }
        }
    };
    let check_cell_stores_and_muts = |c: CellId, bad: &mut bool| {
        if *bad || local_cells.contains(&c) {
            return;
        }
        for &(mb, mo, _) in &cell_stores[c] {
            if !exempt_ops.contains(&(mb, mo))
                && mut_may_lie_between(func, sb, so, bi, anchor_oi, mb, mo)
            {
                *bad = true;
                return;
            }
        }
        check_cell_muts(c, bad);
    };
    match &sop.kind {
        OpKind::CellLoad(c)
        | OpKind::BorrowView {
            root: Root::Cell(c),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            ..
        } => check_cell_stores_and_muts(*c, &mut bad),
        _ => {}
    }
    if bad {
        return true;
    }
    sop.kind.for_each_use(|u| {
        if bad {
            return;
        }
        let mut cur = u;
        for _ in 0..8 {
            for &(mb, mo) in &move_locs[cur] {
                if !exempt_ops.contains(&(mb, mo))
                    && mut_may_lie_between(func, sb, so, bi, anchor_oi, mb, mo)
                {
                    bad = true;
                    return;
                }
            }
            for &(mb, mo) in &val_mut_locs[cur] {
                if !exempt_ops.contains(&(mb, mo))
                    && mut_may_lie_between(func, sb, so, bi, anchor_oi, mb, mo)
                {
                    bad = true;
                    return;
                }
            }
            let Some((db, do_)) = du.defs[cur] else {
                break;
            };
            let Some(dop) = func.blocks[db].op(do_) else {
                break;
            };
            match &dop.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Field { base: s, .. }
                | OpKind::Deref(s)
                | OpKind::BorrowView {
                    root: Root::Value(s),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    ..
                } => cur = *s,
                OpKind::CellLoad(c) => {
                    // If the `CellLoad` itself is NOT sunk, it already ran before the slice and
                    // subsequent `CellStore`s to `c` cannot change the already-loaded JS value;
                    // only in-place mutations (`cell_mut_locs[c]`) can alias it.
                    if exempt_ops.contains(&(db, do_)) {
                        check_cell_stores_and_muts(*c, &mut bad);
                    } else {
                        check_cell_muts(*c, &mut bad);
                    }
                    break;
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    check_cell_stores_and_muts(*c, &mut bad);
                    break;
                }
                _ => break,
            }
        }
    });
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intern_u32(interns: &mut Interns, id: TypeId) {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(id)
            },
        });
    }

    fn intern_handle(
        interns: &mut Interns,
        id: TypeId,
        name: &str,
        u32_ty: TypeId,
        boundary_kind: StructBoundaryKind,
    ) {
        let name_id = interns.intern_str(name);
        interns.intern_type(TypeDescriptor {
            id,
            name: Some(name_id),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id.0 as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: name_id,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: u32_ty,
                }),
                peeled: u32_ty,
                ..JsFacts::plain(u32_ty)
            },
        });
    }

    #[test]
    fn ensure_memo_interns_never_picks_js_string_as_js_val_ty() {
        let mut interns = Interns::default();
        let u32_ty = TypeId(10);
        let js_string_ty = TypeId(1);
        let js_value_ty = TypeId(20);
        intern_u32(&mut interns, u32_ty);
        intern_handle(
            &mut interns,
            js_string_ty,
            "JsString",
            u32_ty,
            StructBoundaryKind::JsString,
        );
        intern_handle(
            &mut interns,
            js_value_ty,
            "JsValue",
            u32_ty,
            StructBoundaryKind::HostAny,
        );

        let ids = ensure_memo_interns(&mut interns);
        assert_eq!(ids.js_val_ty, js_value_ty);
        assert_ne!(ids.js_val_ty, js_string_ty);
    }

    #[test]
    fn ensure_memo_interns_falls_back_to_synthetic_when_only_js_string_exists() {
        let mut interns = Interns::default();
        let u32_ty = TypeId(10);
        let js_string_ty = TypeId(1);
        intern_u32(&mut interns, u32_ty);
        intern_handle(
            &mut interns,
            js_string_ty,
            "JsString",
            u32_ty,
            StructBoundaryKind::JsString,
        );

        let ids = ensure_memo_interns(&mut interns);
        assert_ne!(ids.js_val_ty, js_string_ty);
        assert_eq!(
            interns.types.get(ids.js_val_ty).map(|d| d.boundary_kind()),
            Some(BoundaryKind::HostAny)
        );
        let types_len = interns.types.len();
        let ids2 = ensure_memo_interns(&mut interns);
        assert_eq!(ids2.js_val_ty, ids.js_val_ty);
        assert_eq!(interns.types.len(), types_len);
    }
}
