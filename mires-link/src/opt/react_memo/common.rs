//! Shared React descriptor, type, CFG, and IR-builder helpers.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, ModuleSpecifier, ReturnKind};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::{BytesId, StrId};

use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Func, Op, OpKind, PreAbi, Proj, RBlock, RBlockId, RCallee, RTerm, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    CallSemantic, ConstTree, DefinitionId, DropGlue, HostPayload, ItemId, TypeId,
};
use crate::jir::types::{
    AdtKind, AdtMeta, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
    LayoutFacts, RepresentationCandidate, TransparentField, TypeDescriptor, TypeKind, TypeTable,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::is_memo_cache_alloc;

// =================================================================================================
// Shared React descriptor & type classifiers
// =================================================================================================

pub(super) fn decode_extern_desc(op: &Op, interns: &Interns) -> Option<Descriptor> {
    let OpKind::Call { semantic, .. } = &op.kind else {
        return None;
    };
    let HostPayload::Extern(bytes_id) = semantic.host_payload()? else {
        return None;
    };
    let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
    Descriptor::decode(text).ok()
}

pub(super) fn is_react_hook_name(name: &str) -> bool {
    name.starts_with("use") && name.as_bytes().get(3).is_some_and(u8::is_ascii_uppercase)
}

/// Returns `true` if `op` directly calls a `module = "react"` hook (`useState`, `useEffect`, etc.).
pub(super) fn is_direct_react_hook_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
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
    let Some(desc) = decode_extern_desc(op, interns) else {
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
        || desc.js.pointer_form.is_some()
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
            EnumRepr::Number { .. }
                | EnumRepr::IntTag { fieldless: true }
                | EnumRepr::Tag { fieldless: true }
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
        || desc.js.pointer_form.is_some()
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
            return Some((tf.field, tf.ty));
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
        TypeKind::Adt {
            args, kind, meta, ..
        } => {
            if meta.candidate == RepresentationCandidate::String {
                return false;
            }
            if matches!(
                meta.candidate,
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
        TypeKind::Adt {
            args, kind, meta, ..
        } => {
            if meta.candidate == RepresentationCandidate::String {
                return true;
            }
            if matches!(
                meta.candidate,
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
        TypeKind::Adt {
            args, kind, meta, ..
        } => {
            if meta.candidate == RepresentationCandidate::String {
                return true;
            }
            if matches!(
                meta.candidate,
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
            // Reject transparent wrappers (including `UnsafeCell<T>` / `Cell<T>` / atomics) unless
            // classified as a host handle or `Vec`/`Box`/`String` above.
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
pub(super) fn calls_hook_unconditionally(
    func: &Func,
    interns: &Interns,
    must_call_react_hook: &BTreeSet<JsName>,
) -> bool {
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return false;
    }
    let block_calls_hook = |blk: &RBlock| -> bool {
        blk.all_ops().any(|op| {
            if is_direct_react_hook_call(op, interns) {
                return true;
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
        })
    };
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(bi) = stack.pop() {
        let blk = &func.blocks[bi];
        if block_calls_hook(blk) {
            continue;
        }
        if matches!(blk.term, RTerm::Return(_)) {
            return false;
        }
        blk.term.for_each_succ(|s| {
            let si = s.0 as usize;
            if reach_ret[si] && !visited[si] {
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
    let mut bool_ty = None;
    let mut u32_ty = None;
    let mut js_val_ty = None;
    for d in interns.types.iter() {
        max_ty_id = max_ty_id.max(d.id.0);
        if bool_ty.is_none() && matches!(d.kind, TypeKind::Bool) && d.js.transparent.is_none() {
            bool_ty = Some(d.id);
        }
        if u32_ty.is_none()
            && matches!(
                d.kind,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                }
            )
            && d.js.transparent.is_none()
        {
            u32_ty = Some(d.id);
        }
        if js_val_ty.is_none() && is_host_handle_like(&interns.types, d.id) {
            js_val_ty = Some(d.id);
        }
    }
    let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        int,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };
    let bool_ty = bool_ty.unwrap_or_else(|| {
        max_ty_id += 1;
        let id = TypeId(max_ty_id);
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
        max_ty_id += 1;
        let id = TypeId(max_ty_id);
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
        max_ty_id += 1;
        let id = TypeId(max_ty_id);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 0x5245_4143_544d_454d,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_memo_synth,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: 0,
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
        HostIntrinsic::Callback0
        | HostIntrinsic::Callback1
        | HostIntrinsic::Callback2
        | HostIntrinsic::Callback3
        | HostIntrinsic::Callback4
        | HostIntrinsic::CallbackMut
        | HostIntrinsic::Task
            if n_args == 1 =>
        {
            SINGLE_JS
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
