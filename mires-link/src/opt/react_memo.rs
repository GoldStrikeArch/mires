//! Whole-program React SSA memoization passes (Stage 2, before `plan_abi_phase_b2`):
//!
//! 1. **Custom-hook memoization:** discovers unconditional React hook-calling functions bottom-up
//!    on the `Callgraph` SCCs (starting from `module = "react"` `use*` hooks) that do not yet
//!    allocate a `react/compiler-runtime::c(N)` cache, identifies render-memoizable pure calls
//!    (including `HostBox::with_ref` / `mires.host.boxref` closures whose O(1) dep key is the
//!    `HostBox` handle plus captured deps), and wraps them in a `c(N)` cache check/store.
//! 2. **Verified event-only `Callback` stabilization:** identifies `c(N)` cache slots storing a
//!    callable `HostBox` (`Callback::new`), runs a fail-closed interprocedural escape audit
//!    proving the handle never reaches any React hook (`useEffect`, `useMemo`, etc.) or
//!    synchronous render invocation (flowing only into JSX props / JS event-handler callbacks),
//!    and rewrites `BoxNew(val)` to 2-arg `BoxNew(val, $[slot])` (`__rt.box_replace`), preserving
//!    exact JS `===` identity across re-renders while safely running drop glue on the prior closure.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{
    BindingRoot, Descriptor, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::{BytesId, StrId};

use crate::analysis::callgraph;
use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Dominators, Func, Op, OpKind, PreAbi, Proj, RBlock, RBlockId,
    RCallee, RTerm, Root, SwitchCase, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, GlobalReference,
    HostPayload, ItemId, StandardOperation, TypeId,
};
use crate::jir::types::{
    AdtKind, AdtMeta, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
    LayoutFacts, PointerForm, RepresentationCandidate, TransparentField, TypeDescriptor, TypeKind,
    TypeTable,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

const MAX_INTERPROC_CALLBACK_STATES: usize = 1024;
const MAX_CUSTOM_HOOK_DEPS: usize = 8;
const MAX_RO_AUDIT_STATES: usize = 512;

/// Runs whole-program custom-hook memoization (5.2) followed by verified event-only `Callback`
/// stabilization (5.3) over `live` functions. Returns the set of modified function names.
pub(crate) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    let mut touched = memoize_custom_hooks(table, funcs, live, items);
    touched.extend(stabilize_event_only_callbacks(table, funcs, live, items));
    touched
}

// =================================================================================================
// Shared React descriptor & type classifiers
// =================================================================================================

fn decode_extern_desc(op: &Op, interns: &Interns) -> Option<Descriptor> {
    let OpKind::Call { semantic, .. } = &op.kind else {
        return None;
    };
    let HostPayload::Extern(bytes_id) = semantic.host_payload()? else {
        return None;
    };
    let text = std::str::from_utf8(interns.bytes(*bytes_id)?).ok()?;
    Descriptor::decode(text).ok()
}

fn is_react_hook_name(name: &str) -> bool {
    name.starts_with("use") && name.as_bytes().get(3).is_some_and(u8::is_ascii_uppercase)
}

/// Returns `true` if `op` directly calls a `module = "react"` hook (`useState`, `useEffect`, etc.).
fn is_direct_react_hook_call(op: &Op, interns: &Interns) -> bool {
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
fn is_jsx_element_creation_call(op: &Op, interns: &Interns) -> bool {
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

fn func_has_memo_cache(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops()
            .any(|op| is_memo_cache_alloc(op, interns).is_some())
    })
}

fn is_plain_primitive_scalar(table: &TypeTable, ty: TypeId) -> bool {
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

fn is_fieldless_comparable_enum(table: &TypeTable, ty: TypeId) -> bool {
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
fn is_host_handle_like(table: &TypeTable, ty: TypeId) -> bool {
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
fn is_strict_eq_dep_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_host_handle_like(table, ty)
        || is_plain_primitive_scalar(table, ty)
        || is_fieldless_comparable_enum(table, ty)
}

/// Whether values of `ty` can be cached directly in a React `c(N)` slot and returned on cache
/// hits without cloning or double-freeing.
fn is_cacheable_result_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_strict_eq_dep_ty(table, ty)
}

/// Fixed-capacity stack of aggregate field indices tracking a value packed inside structs,
/// tuples, `Option::Some`, or closure environments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
struct SmallFieldPath {
    fields: [u32; 8],
    len: u8,
}

impl SmallFieldPath {
    const fn empty() -> Self {
        Self {
            fields: [0; 8],
            len: 0,
        }
    }

    const fn is_empty(self) -> bool {
        self.len == 0
    }

    fn push(mut self, field: u32) -> Option<Self> {
        let idx = usize::from(self.len);
        if idx >= self.fields.len() {
            return None;
        }
        self.fields[idx] = field;
        self.len += 1;
        Some(self)
    }

    fn pop(mut self) -> Option<(Self, u32)> {
        let idx = usize::from(self.len).checked_sub(1)?;
        let f = self.fields[idx];
        self.fields[idx] = 0;
        self.len -= 1;
        Some((self, f))
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct CallFrame {
    caller_fn: JsName,
    call_bi: RBlockId,
    call_oi: usize,
    call_res: Option<ValueId>,
}

/// Interned call-stack trie (bounded depth 12) for context-sensitive return routing through
/// shared helper functions (e.g., `KeyedCache::begin_list`, `ActiveKeyedList::get_prev`,
/// `ActiveKeyedList::put_next`, `mem::replace`, `IntoEventHandler::into_event_handler`).
struct CallStackPool {
    nodes: Vec<Option<(CallFrame, u32, u8)>>,
    intern: BTreeMap<(CallFrame, u32), u32>,
}

impl CallStackPool {
    const EMPTY: u32 = 0;
    const MAX_DEPTH: u8 = 12;

    fn new() -> Self {
        Self {
            nodes: vec![None],
            intern: BTreeMap::new(),
        }
    }

    fn push(&mut self, parent: u32, frame: CallFrame) -> Option<u32> {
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

    fn pop(&self, id: u32) -> Option<(&CallFrame, u32)> {
        self.nodes
            .get(id as usize)?
            .as_ref()
            .map(|(f, parent, _)| (f, *parent))
    }

    fn top(&self, id: u32) -> Option<&CallFrame> {
        self.pop(id).map(|(f, _)| f)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProjStepResult {
    /// Projection leads to our tracked value/field with updated `SmallFieldPath`.
    Matched(SmallFieldPath),
    /// Projection selects a sibling field of a tracked aggregate (unrelated to our value).
    SiblingField,
    /// Unrecognized or unsafe projection -> fail closed.
    Unsupported,
}

fn step_field_path_proj(
    types: &TypeTable,
    mut cur_ty: TypeId,
    proj: &[Proj],
    mut path: SmallFieldPath,
) -> ProjStepResult {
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
                    return ProjStepResult::Unsupported;
                }
                cur_ty = ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                return ProjStepResult::Unsupported;
            }
        }
    }
    ProjStepResult::Matched(path)
}

fn is_single_field_proj_path(types: &TypeTable, mut cur_ty: TypeId, path: &[Proj]) -> bool {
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
fn single_non_zst_field(table: &TypeTable, ty: TypeId) -> Option<(u32, TypeId)> {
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

fn is_mut_ref_or_mut_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

fn is_any_ref_or_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    )
}

fn contains_mut_ref_or_mut_ptr(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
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

fn contains_reference(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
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
fn is_deeply_freeze_gc_ty(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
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

fn is_empty_noop_fn(func: &Func) -> bool {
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

fn is_noop_drop_glue(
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
fn can_reach_return(func: &Func) -> Vec<bool> {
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
/// at least one React hook call (directly or via a callee in `calls_react_hook`), guaranteeing it
/// is safe to prepend `react/compiler-runtime::c(N)` at entry block `RBlockId(0)`.
fn calls_hook_unconditionally(
    func: &Func,
    interns: &Interns,
    calls_react_hook: &BTreeSet<JsName>,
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
                    return calls_react_hook.contains(cname);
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
fn blocks_in_loops(func: &Func) -> Vec<bool> {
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

struct DefsAndUses {
    defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: IndexVec<ValueId, bool>,
}

fn build_defs_and_uses(func: &Func) -> DefsAndUses {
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

fn const_u32_val(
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

fn ensure_memo_interns(interns: &mut Interns) -> MemoInternIds {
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
struct MemoInternIds {
    c_extern_bytes: BytesId,
    s_slotget: StrId,
    s_slotset: StrId,
    s_stricteq: StrId,
    s_read: StrId,
    s_rawtojs: StrId,
    s_rawfromjs: StrId,
    s_boxnew: StrId,
    s_memo_synth: StrId,
    bool_ty: TypeId,
    u32_ty: TypeId,
    js_val_ty: TypeId,
}

fn synthetic_def(salt: u64) -> DefinitionId {
    DefinitionId {
        crate_id: 0,
        local_hash: 0x4d45_4d4f_0000_0000 ^ salt,
    }
}

fn host_marker_op(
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

fn resolve_closure_fn_name(
    closure_ty: TypeId,
    interns: &Interns,
    items: &ItemIndex,
) -> Option<JsName> {
    let peeled = interns.types.peeled(closure_ty);
    let desc = interns.types.get(peeled)?;
    match &desc.kind {
        TypeKind::Closure { def, .. } => {
            let item = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            items.get(&item).map(|e| JsName::new(e.name.clone()))
        }
        TypeKind::FnDef { def, instance, .. } => {
            let item = instance.map(|d| d.item).unwrap_or(ItemId {
                definition: *def,
                instantiation: peeled.0,
            });
            items
                .get(&item)
                .map(|e| JsName::new(e.name.clone()))
                .or_else(|| {
                    instance
                        .and_then(|d| interns.str(d.link_name))
                        .map(|s| JsName::new(s.to_owned()))
                })
        }
        _ => None,
    }
}

struct LocalPurityInfo {
    callees: Vec<JsName>,
    nontrivial: bool,
    takes_mut_input: bool,
}

fn is_mut_std_return(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecAsMutSlice
            | StandardOperation::NativeVecAsMutSlice
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::VecIndexMut
            | StandardOperation::VecRangeIndexMut
            | StandardOperation::VecPushMut
            | StandardOperation::NativeVecPushMut
            | StandardOperation::VecIterMut
            | StandardOperation::BTreeMapGetMut
    )
}

/// Checks whether a single function body satisfies render-purity / arg-local-mutability locally
/// (no hooks, no static writes, no `HostBox` mutations, no writes outside frame-local storage or
/// the function's own `&mut`/`*mut` parameters, no mutating JS host ops on non-local objects).
///
/// Diverging cold paths (blocks that cannot reach any `RTerm::Return`, such as panic/expect/OOM
/// arms) are skipped: if a call diverges on invalid input it never caches a result, and on valid
/// inputs deterministic returning executions never enter those blocks.
#[expect(
    clippy::too_many_lines,
    reason = "local provenance propagation and exhaustive fail-closed purity audit over JIR-R ops"
)]
fn check_local_render_pure(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) -> Option<LocalPurityInfo> {
    let types = &interns.types;
    let reach_ret = can_reach_return(func);
    if !reach_ret[0] {
        return None;
    }

    let takes_mut_input = func
        .params()
        .iter()
        .any(|&p| contains_mut_ref_or_mut_ptr(types, func.values[p].ty, 3));

    // Track frame-local objects/pointers, `&mut`/`*mut` parameter-derived pointers, and static
    // pointers across ops, cells, and block-param edges.
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut is_local_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_local_obj: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_mut_param_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut is_static_ptr: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
    let mut cell_local_ptr: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_mut_param: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);
    let mut cell_static: IndexVec<CellId, bool> = IndexVec::from_elem(false, n_cells);

    for &p in func.params() {
        if contains_mut_ref_or_mut_ptr(types, func.values[p].ty, 3) {
            is_mut_param_ptr[p] = true;
        }
    }

    for _ in 0..8 {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v: value } = &op.kind {
                    if is_local_ptr[*value] && !cell_local_ptr[*cell] {
                        cell_local_ptr[*cell] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[*value] && !cell_mut_param[*cell] {
                        cell_mut_param[*cell] = true;
                        changed = true;
                    }
                    if is_static_ptr[*value] && !cell_static[*cell] {
                        cell_static[*cell] = true;
                        changed = true;
                    }
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Const(
                        ConstTree::Global {
                            target: GlobalReference::Static(_),
                            ..
                        }
                        | ConstTree::StaticField { .. }
                        | ConstTree::StaticSlice { .. },
                    ) => {
                        if !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_mut_param_ptr[f]) && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_static_ptr[f]) && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if fields.iter().any(|&f| is_local_ptr[f]) && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Const(_) => {
                        if !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if !is_local_obj[res] && !is_any_ref_or_ptr(types, func.values[res].ty) {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if cell_local_ptr[*cell] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if cell_mut_param[*cell] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if cell_static[*cell] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(_),
                        ..
                    } => {
                        if !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => {
                        if is_static_ptr[*v] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*v] || is_local_ptr[*v]) && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*v] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                        if is_static_ptr[*s] && !is_static_ptr[res] {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_ptr[*s] && !is_local_ptr[res] {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*s] && !is_mut_param_ptr[res] {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if is_local_obj[*s] && !is_local_obj[res] {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Field { base, .. } | OpKind::Deref(base) => {
                        let res_ty = func.values[res].ty;
                        if is_static_ptr[*base]
                            && is_any_ref_or_ptr(types, res_ty)
                            && !is_static_ptr[res]
                        {
                            is_static_ptr[res] = true;
                            changed = true;
                        }
                        if is_mut_param_ptr[*base]
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_mut_param_ptr[res]
                        {
                            is_mut_param_ptr[res] = true;
                            changed = true;
                        }
                        if (is_local_obj[*base] || is_local_ptr[*base])
                            && (contains_mut_ref_or_mut_ptr(types, res_ty, 2)
                                || is_any_ref_or_ptr(types, res_ty))
                            && !is_local_ptr[res]
                        {
                            is_local_ptr[res] = true;
                            changed = true;
                        }
                    }
                    OpKind::Call { args, semantic, .. } => {
                        if !is_local_obj[res]
                            && (matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::ObjLit | HostIntrinsic::ArrLit)
                            ) || !is_any_ref_or_ptr(types, func.values[res].ty))
                        {
                            is_local_obj[res] = true;
                            changed = true;
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if is_mut_std_return(*std_op) {
                                if let Some(&recv) = args.first() {
                                    if is_local_ptr[recv] && !is_local_ptr[res] {
                                        is_local_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_mut_param_ptr[recv] && !is_mut_param_ptr[res] {
                                        is_mut_param_ptr[res] = true;
                                        changed = true;
                                    }
                                    if is_static_ptr[recv] && !is_static_ptr[res] {
                                        is_static_ptr[res] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            block.term.for_each_target(|target| {
                let target_params = &func.blocks[target.block].params;
                for (&arg, &param) in target.args.iter().zip(target_params.iter()) {
                    if is_local_ptr[arg] && !is_local_ptr[param] {
                        is_local_ptr[param] = true;
                        changed = true;
                    }
                    if is_local_obj[arg] && !is_local_obj[param] {
                        is_local_obj[param] = true;
                        changed = true;
                    }
                    if is_mut_param_ptr[arg] && !is_mut_param_ptr[param] {
                        is_mut_param_ptr[param] = true;
                        changed = true;
                    }
                    if is_static_ptr[arg] && !is_static_ptr[param] {
                        is_static_ptr[param] = true;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }

    let mut direct_callees: Vec<JsName> = Vec::new();
    let mut nontrivial = func.blocks.len() > 1;

    for (bi, block) in func.blocks.iter_enumerated() {
        if !reach_ret[bi.0 as usize] {
            continue;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if is_static_ptr[*ptr] || (!is_local_ptr[*ptr] && !is_mut_param_ptr[*ptr]) {
                        return None;
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if !is_local_obj[*base] && !is_mut_param_ptr[*base] {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name)?;
                    if iname.starts_with("atomic_store")
                        || iname.starts_with("atomic_xchg")
                        || iname.starts_with("atomic_cxchg")
                        || iname.starts_with("atomic_xadd")
                        || iname.starts_with("atomic_xsub")
                        || iname.starts_with("atomic_and")
                        || iname.starts_with("atomic_or")
                        || iname.starts_with("atomic_xor")
                        || iname.starts_with("atomic_max")
                        || iname.starts_with("atomic_min")
                        || iname.starts_with("volatile_store")
                    {
                        return None;
                    }
                    if args.iter().any(|&a| is_static_ptr[a]) && !iname.starts_with("atomic_load") {
                        return None;
                    }
                }
                OpKind::Host { .. } => return None,
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        if intrinsic.is_async_driver() {
                            return None;
                        }
                        match intrinsic {
                            HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop
                            | HostIntrinsic::Throw
                            | HostIntrinsic::Invoke
                            | HostIntrinsic::Construct => return None,
                            HostIntrinsic::PropSet | HostIntrinsic::SlotSet => {
                                if !args.first().is_some_and(|&a| is_local_obj[a]) {
                                    return None;
                                }
                            }
                            HostIntrinsic::BoxRef => {
                                nontrivial = true;
                                let clos_arg = *args.get(1)?;
                                if contains_mut_ref_or_mut_ptr(types, func.values[clos_arg].ty, 3)
                                    && (is_static_ptr[clos_arg]
                                        || (!is_local_ptr[clos_arg]
                                            && !is_mut_param_ptr[clos_arg]
                                            && !is_local_obj[clos_arg]))
                                {
                                    return None;
                                }
                                let clos_fn = resolve_closure_fn_name(
                                    func.values[clos_arg].ty,
                                    interns,
                                    items,
                                )?;
                                direct_callees.push(clos_fn);
                            }
                            _ => {}
                        }
                        continue;
                    }
                    if let Some(HostPayload::Extern(_)) = semantic.host_payload() {
                        let desc = decode_extern_desc(op, interns)?;
                        if is_direct_react_hook_call(op, interns)
                            || is_memo_cache_alloc(op, interns).is_some()
                        {
                            return None;
                        }
                        if matches!(desc.op, JsOp::Set { .. } | JsOp::IndexSet { .. }) {
                            return None;
                        }
                        nontrivial = true;
                        continue;
                    }
                    if matches!(semantic.host_payload(), Some(HostPayload::Block(_))) {
                        return None;
                    }
                    if matches!(semantic, CallSemantic::GlobalAllocator) {
                        nontrivial = true;
                        continue;
                    }
                    // Verify every `&mut`/`*mut` argument passed to any Rust or stdlib call is
                    // strictly frame-local or derived from our own `&mut` parameter (never a
                    // static or unknown pointer).
                    for &arg in args {
                        if contains_mut_ref_or_mut_ptr(types, func.values[arg].ty, 3)
                            && (is_static_ptr[arg]
                                || (!is_local_ptr[arg] && !is_mut_param_ptr[arg]))
                        {
                            return None;
                        }
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        nontrivial = true;
                        // All `StandardOperation`s operate purely on their arguments / allocator
                        // (never mutating statics or external JS state), except arbitrary
                        // formatting (`FormatArgsToString`/`StringFmtWriteFmt`) which may invoke
                        // user `Display` impls. Every `&mut`/`*mut` argument has already been
                        // proven frame-local or `&mut`-param-derived above.
                        if !matches!(
                            std_op,
                            StandardOperation::FormatArgsToString
                                | StandardOperation::StringFmtWriteFmt
                        ) {
                            continue;
                        }
                        if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(cname) = interns.str(*link_name) {
                                if funcs.contains_key(cname) {
                                    direct_callees.push(JsName::new(cname.to_owned()));
                                }
                                continue;
                            }
                        }
                        continue;
                    }
                    match callee {
                        RCallee::Nop => {}
                        RCallee::Direct { link_name, .. } => {
                            let cname = interns.str(*link_name)?;
                            direct_callees.push(JsName::new(cname.to_owned()));
                            nontrivial = true;
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. }
                        | RCallee::Runtime { .. } => return None,
                    }
                }
                _ => {}
            }
        }
    }

    Some(LocalPurityInfo {
        callees: direct_callees,
        nontrivial,
        takes_mut_input,
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DepSource {
    Value(ValueId),
    CellLoad(CellId),
}

struct CustomHookMemoSite {
    block: RBlockId,
    start_oi: usize,
    end_oi: usize,
    deps: Vec<DepSource>,
    out_val: ValueId,
    out_ty: TypeId,
    use_raw_js: bool,
}

fn push_dep_unique(deps: &mut Vec<DepSource>, dep: DepSource) -> bool {
    if !deps.contains(&dep) {
        if deps.len() >= MAX_CUSTOM_HOOK_DEPS {
            return false;
        }
        deps.push(dep);
    }
    true
}

/// Checks whether a frame-local `cell` is initialized by a single `CellStore` dominating
/// `(site_block, site_oi)`, borrowed ONLY by `(borrow_bi, borrow_oi)`, never loaded directly,
/// and dropped only with no-op drop glue — returning that unique initializer `ValueId`.
///
/// Handles `HostBox::with_ref`'s `let mut slot = Some(f)` / `Cell<Option<F>>` wrapper pattern
/// fail-closed: any read or extra borrow of `cell` after `BoxRef` immediately rejects.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies single-init dead-after-site local cell invariant for closure capture peeling"
)]
fn unique_consumed_local_cell_init(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    doms: &Dominators,
    in_loop: &[bool],
    uses: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: &IndexVec<ValueId, bool>,
    cell: CellId,
    borrow_bi: RBlockId,
    borrow_oi: usize,
    site_block: RBlockId,
    site_oi: usize,
) -> Option<ValueId> {
    let mut init_val: Option<(RBlockId, usize, ValueId)> = None;
    let mut borrow_res: Option<ValueId> = None;

    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::CellStore { cell: c, v: value } if *c == cell => {
                    if init_val.is_some() || in_loop[bi.0 as usize] {
                        return None;
                    }
                    let dominates = (bi == site_block && oi < site_oi)
                        || (bi != site_block && doms.dominates(bi, site_block));
                    if !dominates {
                        return None;
                    }
                    init_val = Some((bi, oi, *value));
                }
                OpKind::CellLoad(c) if *c == cell => return None,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == cell => {
                    if !is_single_field_proj_path(&interns.types, func.cells[*c].ty, path)
                        || bi != borrow_bi
                        || oi != borrow_oi
                    {
                        return None;
                    }
                    borrow_res = op.result;
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if *c == cell => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
                _ => {
                    // Any other op mentioning `cell` (e.g., `SpillRead` / nested cell root) fails
                    // closed.
                    let touches = match &op.kind {
                        OpKind::CellAlloc(c)
                        | OpKind::CellLoad(c)
                        | OpKind::CellStore { cell: c, .. } => *c == cell,
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::Drop {
                            root: Root::Cell(c),
                            ..
                        } => *c == cell,
                        _ => false,
                    };
                    if touches {
                        return None;
                    }
                }
            }
        }
        if let Some(inv) = blk.invoke_op() {
            let touches = matches!(
                inv.kind,
                OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if c == cell
            );
            if touches {
                if let OpKind::Drop { glue, .. } = &inv.kind {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
            }
        }
    }

    let (_, _, val) = init_val?;
    let bres = borrow_res?;

    // Verify `bres` flows ONLY through pure construction ops (`Copy`/`Move`/`Aggregate`) straight
    // into `(site_block, site_oi)` and never escapes elsewhere.
    let mut visited: BTreeSet<ValueId> = BTreeSet::from([bres]);
    let mut stack: Vec<ValueId> = vec![bres];
    let mut reached_site = false;
    while let Some(v) = stack.pop() {
        if term_uses[v] {
            return None;
        }
        for &(ubi, uoi) in &uses[v] {
            if ubi == site_block && uoi == site_oi {
                reached_site = true;
                continue;
            }
            let uop = func.blocks[ubi].op(uoi)?;
            match &uop.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    ..
                } => {
                    let res = uop.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns) => {}
                _ => return None,
            }
        }
    }
    reached_site.then_some(val)
}

/// Recursively peels transparent wrappers, `Aggregate` structs/tuples/`Option::Some`/`Closure`
/// environments, and frame-local `Cell` borrows from an argument value `v`, extracting all
/// `strict_eq_dep_ty` dependency keys needed to soundly key a `c(N)` cache entry.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive fail-closed dependency extractor over JIR-R values and local cells"
)]
fn extract_arg_deps(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    doms: &Dominators,
    in_loop: &[bool],
    du: &DefsAndUses,
    site_block: RBlockId,
    site_oi: usize,
    mut v: ValueId,
    allow_consumed_mut_cell: bool,
    deps: &mut Vec<DepSource>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let types = &interns.types;
    let ty = func.values[v].ty;
    if types.is_zst(ty) {
        return true;
    }
    if is_strict_eq_dep_ty(types, ty) {
        return push_dep_unique(deps, DepSource::Value(v));
    }

    for _ in 0..8 {
        let Some((dbi, doi)) = du.defs[v] else {
            return false;
        };
        let Some(dop) = func.blocks[dbi].op(doi) else {
            return false;
        };
        match &dop.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            _ => break,
        }
    }

    let Some((dbi, doi)) = du.defs[v] else {
        return false;
    };
    let Some(op) = func.blocks[dbi].op(doi) else {
        return false;
    };
    match &op.kind {
        OpKind::Const(
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Variant { .. },
        ) => {
            if let OpKind::Const(ConstTree::Variant { fields, .. }) = &op.kind {
                fields.is_empty()
            } else {
                true
            }
        }
        OpKind::Aggregate { fields, .. } => {
            for &fv in fields {
                if !extract_arg_deps(
                    func,
                    interns,
                    funcs,
                    doms,
                    in_loop,
                    du,
                    site_block,
                    site_oi,
                    fv,
                    allow_consumed_mut_cell,
                    deps,
                    depth - 1,
                ) {
                    return false;
                }
            }
            true
        }
        OpKind::BorrowView {
            root: Root::Value(base),
            path,
            mutable,
        }
        | OpKind::RawView {
            root: Root::Value(base),
            path,
            mutable,
        } if path.is_empty() => {
            if *mutable {
                if !allow_consumed_mut_cell {
                    return false;
                }
                // Verify `base` is an unshared SSA value used only by this borrow (and noop drops)
                // and `v` flows solely into `(site_block, site_oi)`.
                if du.term_uses[*base] || du.term_uses[v] {
                    return false;
                }
                for &(bbi, boi) in &du.uses[*base] {
                    if bbi == dbi && boi == doi {
                        continue;
                    }
                    let Some(bop) = func.blocks[bbi].op(boi) else {
                        return false;
                    };
                    if !matches!(&bop.kind, OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, interns))
                    {
                        return false;
                    }
                }
                let mut bvis: BTreeSet<ValueId> = BTreeSet::from([v]);
                let mut bstack: Vec<ValueId> = vec![v];
                let mut reached = false;
                while let Some(bv) = bstack.pop() {
                    if du.term_uses[bv] {
                        return false;
                    }
                    for &(ubi, uoi) in &du.uses[bv] {
                        if ubi == site_block && uoi == site_oi {
                            reached = true;
                            continue;
                        }
                        let Some(uop) = func.blocks[ubi].op(uoi) else {
                            return false;
                        };
                        match &uop.kind {
                            OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Aggregate { .. }
                            | OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                                ..
                            } => {
                                let Some(res) = uop.result else { return false };
                                if bvis.insert(res) {
                                    bstack.push(res);
                                }
                            }
                            OpKind::Drop { glue, .. }
                                if is_noop_drop_glue(glue, funcs, interns) => {}
                            _ => return false,
                        }
                    }
                }
                if !reached {
                    return false;
                }
            }
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                *base,
                *mutable && allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path,
            mutable,
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            path,
            mutable,
        } if is_single_field_proj_path(types, func.cells[*cell].ty, path) => {
            let cell_ty = func.cells[*cell].ty;
            if path.is_empty() && !mutable && is_strict_eq_dep_ty(types, cell_ty) {
                return push_dep_unique(deps, DepSource::CellLoad(*cell));
            }
            if *mutable && !allow_consumed_mut_cell {
                return false;
            }
            let Some(init_val) = unique_consumed_local_cell_init(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                &du.uses,
                &du.term_uses,
                *cell,
                dbi,
                doi,
                site_block,
                site_oi,
            ) else {
                return false;
            };
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                init_val,
                allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        OpKind::Call { args, .. }
            if matches!(
                call_host_intrinsic(op, interns),
                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
            ) && args.len() == 1 =>
        {
            extract_arg_deps(
                func,
                interns,
                funcs,
                doms,
                in_loop,
                du,
                site_block,
                site_oi,
                args[0],
                allow_consumed_mut_cell,
                deps,
                depth - 1,
            )
        }
        _ => false,
    }
}

fn is_read_only_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecLen
            | StandardOperation::VecCapacity
            | StandardOperation::VecIsEmpty
            | StandardOperation::VecAsSlice
            | StandardOperation::VecIndex
            | StandardOperation::VecRangeIndex
            | StandardOperation::VecIter
            | StandardOperation::VecClone
            | StandardOperation::SliceToVec
            | StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::StringLen
            | StandardOperation::StringCapacity
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity
            | StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrLen
            | StandardOperation::StrIsCharBoundary
            | StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrFind
            | StandardOperation::StrRFind
            | StandardOperation::StrContains
            | StandardOperation::StrIndex
            | StandardOperation::StrEq
            | StandardOperation::StrCmp
            | StandardOperation::StrStripPrefix
            | StandardOperation::StrStripSuffix
            | StandardOperation::StrTrim
            | StandardOperation::StrTrimStart
            | StandardOperation::StrTrimEnd
            | StandardOperation::StrGet
            | StandardOperation::StrPartialCmp
            | StandardOperation::StrIsAscii
            | StandardOperation::SliceIsAscii
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase
            | StandardOperation::StrByteAt
            | StandardOperation::StrSliceUnchecked
            | StandardOperation::BstrEq
            | StandardOperation::BstrCmp
            | StandardOperation::BstrStartsWith
            | StandardOperation::BstrEndsWith
            | StandardOperation::BstrContains
            | StandardOperation::BstrFindChar
            | StandardOperation::BstrRfindChar
            | StandardOperation::BstrFindStr
            | StandardOperation::BstrRfindStr
            | StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::BTreeMapContainsKey
            | StandardOperation::BTreeMapGet
            | StandardOperation::BTreeMapIter
            | StandardOperation::BTreeMapKeys
            | StandardOperation::BTreeMapValues
            | StandardOperation::BTreeMapClone
            | StandardOperation::TypeIdEq
            | StandardOperation::TypeIdPartialEq
            | StandardOperation::TypeIdPartialNe
            | StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
            | StandardOperation::IntToString
            | StandardOperation::F64SpecToString
            | StandardOperation::BoolToString
            | StandardOperation::CharToString
    )
}

fn is_only_passed_to_noop_fn(
    func: &Func,
    interns: &Interns,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    if du.term_uses[root] || du.uses[root].is_empty() {
        return false;
    }
    for &(bi, oi) in &du.uses[root] {
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary | CallSemantic::Standard(_),
            ..
        } = &op.kind
        else {
            return false;
        };
        let Some(cname) = interns.str(*link_name) else {
            return false;
        };
        if !funcs
            .get(cname)
            .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
        {
            return false;
        }
    }
    true
}

/// Fail-closed interprocedural read-only & no-observable-drop audit proving a deeply-`Freeze` GC
/// aggregate/collection `out_val` (e.g., `Vec<Item>`) returned from a custom-hook memo site is
/// never mutably borrowed, never mutated, never dropped with observable glue, and never escapes
/// to an unanalyzed or exported boundary — making zero-copy `RawToJs`/`RawFromJs` caching sound.
#[expect(
    clippy::too_many_lines,
    reason = "interprocedural read-only use, cell, return-to-caller, and drop audit for GC memo values"
)]
fn is_read_only_gc_result(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    render_pure: &BTreeSet<JsName>,
    hook_name: &JsName,
    out_val: ValueId,
) -> bool {
    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut stacks = CallStackPool::new();
    // State: `(fn_name, val, field_path, is_shared_ref, stack_id)`.
    // `is_shared_ref == true` means the value at `field_path` has already crossed an immutable
    // `&T` borrow of the deeply-`Freeze` root value; mutating a *wrapper* around `&T` (such as
    // `Cell<Option<Closure(&T)>>::take` in `memo_eval_probe`) cannot mutate `*(&T)`.
    let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath, bool, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, SmallFieldPath, bool, u32)> = Vec::new();
    let seed = (
        hook_name.clone(),
        out_val,
        SmallFieldPath::empty(),
        false,
        CallStackPool::EMPTY,
    );
    visited.insert(seed.clone());
    work.push(seed);

    while let Some((fname, val, path, is_shared_ref, stack)) = work.pop() {
        if visited.len() > MAX_RO_AUDIT_STATES {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        let du = du_cache
            .entry(fname.clone())
            .or_insert_with(|| build_defs_and_uses(func));

        if du.term_uses[val] {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        if let Some((frame, parent_stack)) = stacks.pop(stack) {
                            if let Some(call_res) = frame.call_res {
                                let st = (
                                    frame.caller_fn.clone(),
                                    call_res,
                                    path,
                                    is_shared_ref,
                                    parent_stack,
                                );
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            continue;
                        }
                        if fname != *hook_name {
                            return false;
                        }
                        let Some(item) = table.get(&fname) else {
                            return false;
                        };
                        if !matches!(item.linkage, Linkage::Internal) {
                            return false;
                        }
                        for other_name in live {
                            let Some(other_item) = table.get(other_name) else {
                                continue;
                            };
                            if other_item.kind != ItemKind::Fn {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            }
                            let (Some(Ok(other_fn)), Some(other_interns)) =
                                (funcs.get(other_name), other_item.jir.interns())
                            else {
                                if other_item.refs.contains(&fname) {
                                    return false;
                                }
                                continue;
                            };
                            for ob in &other_fn.blocks {
                                for oop in ob.all_ops() {
                                    if let OpKind::Const(ConstTree::Global {
                                        target: GlobalReference::Function(f),
                                        ..
                                    }) = &oop.kind
                                    {
                                        if other_interns.str(f.link_name) == Some(fname.as_str()) {
                                            return false;
                                        }
                                    }
                                    if let OpKind::Call {
                                        callee: RCallee::Direct { link_name, .. },
                                        semantic: CallSemantic::Ordinary,
                                        ..
                                    } = &oop.kind
                                    {
                                        if other_interns.str(*link_name) == Some(fname.as_str()) {
                                            if let Some(call_res) = oop.result {
                                                let st = (
                                                    other_name.clone(),
                                                    call_res,
                                                    path,
                                                    is_shared_ref,
                                                    CallStackPool::EMPTY,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                let st = (fname.clone(), param, path, is_shared_ref, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return false;
                }
            }
        }

        let uses_copy: Vec<(RBlockId, usize)> = du.uses[val].clone();
        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } if *l == val && is_shared_ref && path.is_empty() => {
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, true, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    ..
                } if is_shared_ref && path.is_empty() => {}
                OpKind::StoreThrough { ptr, v }
                    if is_shared_ref && !path.is_empty() && *ptr == val && *v != val => {}
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, path, is_shared_ref, stack)) {
                        continue;
                    }
                    let wrapper_only_mut_ok = is_shared_ref && !path.is_empty();
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, v: cv } if *c == *cell => {
                                    if *cv != val && !wrapper_only_mut_ok {
                                        return false;
                                    }
                                }
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                                    if visited.insert(st.clone()) {
                                        work.push(st);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: false,
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if path.is_empty() {
                                        let st = (
                                            fname.clone(),
                                            res,
                                            SmallFieldPath::empty(),
                                            true,
                                            stack,
                                        );
                                        if visited.insert(st.clone()) {
                                            work.push(st);
                                        }
                                    } else {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_path) => {
                                                let next_shared =
                                                    is_shared_ref || next_path.is_empty();
                                                let st = (
                                                    fname.clone(),
                                                    res,
                                                    next_path,
                                                    next_shared,
                                                    stack,
                                                );
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::Unsupported => return false,
                                        }
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: true,
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    mutable: true,
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if wrapper_only_mut_ok {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_path) => {
                                                let st =
                                                    (fname.clone(), res, next_path, true, stack);
                                                if visited.insert(st.clone()) {
                                                    work.push(st);
                                                }
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::Unsupported => return false,
                                        }
                                    } else if !is_only_passed_to_noop_fn(
                                        func, interns, funcs, du, res,
                                    ) {
                                        return false;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if *c == *cell && !is_noop_drop_glue(glue, funcs, interns) => {
                                    return false;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if single_non_zst_field(types, res_ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        let st = (fname.clone(), res, path, is_shared_ref, stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                        continue;
                    }
                    for (fi, &fv) in fields.iter().enumerate() {
                        if fv == val {
                            let Some(next_path) = path.push(fi as u32) else {
                                return false;
                            };
                            let st = (fname.clone(), res, next_path, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            let st = (fname.clone(), res, path, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if let Some((popped, expected)) = path.pop() {
                        if expected == *field {
                            let st = (fname.clone(), res, popped, is_shared_ref, stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else if !is_strict_eq_dep_ty(types, func.values[res].ty) {
                        let st = (
                            fname.clone(),
                            res,
                            SmallFieldPath::empty(),
                            is_shared_ref,
                            stack,
                        );
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: false,
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    if path.is_empty() {
                        let st = (fname.clone(), res, SmallFieldPath::empty(), true, stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    } else {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_path) => {
                                let next_shared = is_shared_ref || next_path.is_empty();
                                let st = (fname.clone(), res, next_path, next_shared, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::Unsupported => return false,
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: true,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    mutable: true,
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    if is_shared_ref && !path.is_empty() {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_path) => {
                                let st = (fname.clone(), res, next_path, true, stack);
                                if visited.insert(st.clone()) {
                                    work.push(st);
                                }
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::Unsupported => return false,
                        }
                    } else if !is_only_passed_to_noop_fn(func, interns, funcs, du, res) {
                        return false;
                    }
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return false };
                    if path.is_empty() {
                        if !is_strict_eq_dep_ty(types, func.values[res].ty) {
                            let st = (
                                fname.clone(),
                                res,
                                SmallFieldPath::empty(),
                                is_shared_ref,
                                stack,
                            );
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    } else {
                        let st = (fname.clone(), res, path, is_shared_ref, stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    to,
                    ..
                } if *s == val => {
                    if is_mut_ref_or_mut_ptr(types, *to) && !(is_shared_ref && !path.is_empty()) {
                        return false;
                    }
                    let Some(res) = op.result else { return false };
                    let st = (fname.clone(), res, path, is_shared_ref, stack);
                    if visited.insert(st.clone()) {
                        work.push(st);
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
                    }
                }
                OpKind::Discriminant(_) if path.is_empty() || is_shared_ref => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef)
                        && args.len() == 2
                        && args[1] == val
                    {
                        let Some(clos_fn) =
                            resolve_closure_fn_name(func.values[val].ty, interns, items)
                        else {
                            return false;
                        };
                        let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                            return false;
                        };
                        let Some(&p0) = cf.params().first() else {
                            return false;
                        };
                        let Some(next_stack) = stacks.push(
                            stack,
                            CallFrame {
                                caller_fn: fname.clone(),
                                call_bi: bi,
                                call_oi: oi,
                                call_res: op.result,
                            },
                        ) else {
                            return false;
                        };
                        let st = (clos_fn, p0, path, is_shared_ref, next_stack);
                        if visited.insert(st.clone()) {
                            work.push(st);
                        }
                        continue;
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if path.is_empty()
                            && is_read_only_std_op(*std_op)
                            && !is_mut_ref_or_mut_ptr(types, func.values[val].ty)
                        {
                            continue;
                        }
                        if matches!(
                            std_op,
                            StandardOperation::VecDrop
                                | StandardOperation::StringDrop
                                | StandardOperation::BTreeMapDrop
                                | StandardOperation::BoxDrop
                        ) {
                            if let RCallee::Direct { link_name, .. } = callee {
                                if interns
                                    .str(*link_name)
                                    .and_then(|s| funcs.get(s))
                                    .is_some_and(|r| r.as_ref().is_ok_and(|f| is_empty_noop_fn(f)))
                                {
                                    continue;
                                }
                            }
                        }
                        return false;
                    }
                    if !matches!(semantic, CallSemantic::Ordinary) {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(callee_s) = interns.str(*link_name) else {
                        return false;
                    };
                    let callee_name = JsName::new(callee_s.to_owned());
                    let (Some(Ok(callee_fn)), Some(callee_interns)) = (
                        funcs.get(&callee_name),
                        table.get(&callee_name).and_then(|it| it.jir.interns()),
                    ) else {
                        return false;
                    };
                    if is_empty_noop_fn(callee_fn) {
                        continue;
                    }
                    if path.is_empty()
                        && render_pure.contains(&callee_name)
                        && !contains_reference(&callee_interns.types, callee_fn.sig.result, 3)
                        && args.iter().enumerate().all(|(pos, &a)| {
                            a != val
                                || callee_fn.params().get(pos).is_some_and(|&p| {
                                    !contains_mut_ref_or_mut_ptr(
                                        &callee_interns.types,
                                        callee_fn.values[p].ty,
                                        3,
                                    )
                                })
                        })
                    {
                        continue;
                    }
                    let Some(next_stack) = stacks.push(
                        stack,
                        CallFrame {
                            caller_fn: fname.clone(),
                            call_bi: bi,
                            call_oi: oi,
                            call_res: op.result,
                        },
                    ) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = callee_fn.params().get(pos) else {
                                return false;
                            };
                            let st = (callee_name.clone(), param, path, is_shared_ref, next_stack);
                            if visited.insert(st.clone()) {
                                work.push(st);
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    true
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program SCC hook discovery, render-purity classification, and transactional memo insertion"
)]
fn memoize_custom_hooks(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    // Fail closed unless `react/compiler-runtime`'s `c` import is already prepared in `live`;
    // synthesizing an unprepared module import violates the linker's prepared-refs invariant.
    let c_import = JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    ));
    if !live.contains(&c_import) {
        return BTreeSet::new();
    }

    let interns_map: BTreeMap<JsName, &Interns> = live
        .iter()
        .filter_map(|name| {
            let interns = table.get(name)?.jir.interns()?;
            Some((name.clone(), interns))
        })
        .collect();
    let graph = callgraph::build(funcs, &interns_map);

    // 1. Discover React hook callers bottom-up on `Callgraph::sccs`.
    let mut direct_hook: BTreeSet<JsName> = BTreeSet::new();
    let mut has_cache: BTreeSet<JsName> = BTreeSet::new();
    for name in live {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if func_has_memo_cache(func, interns) {
            has_cache.insert(name.clone());
        }
        let calls_hook = func
            .blocks
            .iter()
            .any(|b| b.all_ops().any(|op| is_direct_react_hook_call(op, interns)));
        if calls_hook {
            direct_hook.insert(name.clone());
        }
    }

    let mut calls_react_hook: BTreeSet<JsName> = direct_hook;
    for scc in &graph.sccs {
        if scc.len() > 1 {
            continue;
        }
        let name = &scc[0];
        if graph.recursive(name) || calls_react_hook.contains(name) {
            continue;
        }
        if graph
            .callees
            .get(name)
            .is_some_and(|cs| cs.iter().any(|c| calls_react_hook.contains(c)))
        {
            calls_react_hook.insert(name.clone());
        }
    }

    let custom_hooks: Vec<JsName> = live
        .iter()
        .filter(|name| {
            calls_react_hook.contains(*name)
                && !has_cache.contains(*name)
                && !graph.recursive(name)
                && table.get(*name).is_some_and(|it| it.kind == ItemKind::Fn)
                && matches!(
                    (funcs.get(*name), interns_map.get(*name)),
                    (Some(Ok(f)), Some(&ins))
                        if calls_hook_unconditionally(f, ins, &calls_react_hook)
                )
        })
        .cloned()
        .collect();
    if custom_hooks.is_empty() {
        return BTreeSet::new();
    }

    // 2. Classify render-memoizable pure / arg-local-mutating functions bottom-up across
    //    `Callgraph::sccs`.
    let mut local_pure: BTreeMap<JsName, LocalPurityInfo> = BTreeMap::new();
    for name in live {
        if calls_react_hook.contains(name) || has_cache.contains(name) {
            continue;
        }
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(name), interns_map.get(name)) else {
            continue;
        };
        if let Some(info) = check_local_render_pure(func, interns, items, funcs) {
            local_pure.insert(name.clone(), info);
        }
    }

    let mut arg_mut_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut render_pure: BTreeSet<JsName> = BTreeSet::new();
    let mut nontrivial_fn: BTreeSet<JsName> = BTreeSet::new();
    // Iterate to fixpoint over `graph.sccs` so implicit closure edges (such as `BoxRef` closures
    // not present in direct call-graph edges) converge regardless of SCC order.
    for _ in 0..8 {
        let mut progress = false;
        for scc in &graph.sccs {
            if scc.iter().all(|m| arg_mut_pure.contains(m)) {
                continue;
            }
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            let all_local_ok = scc.iter().all(|m| local_pure.contains_key(m));
            if !all_local_ok {
                continue;
            }
            let all_callees_ok = scc.iter().all(|m| {
                let info = &local_pure[m];
                info.callees
                    .iter()
                    .all(|c| scc_set.contains(c) || arg_mut_pure.contains(c))
            });
            if all_callees_ok {
                let any_nontrivial = scc.len() > 1
                    || scc.iter().any(|m| {
                        let info = &local_pure[m];
                        info.nontrivial || info.callees.iter().any(|c| nontrivial_fn.contains(c))
                    });
                for m in scc {
                    if arg_mut_pure.insert(m.clone()) {
                        progress = true;
                    }
                    if !local_pure[m].takes_mut_input {
                        render_pure.insert(m.clone());
                    }
                    if any_nontrivial {
                        nontrivial_fn.insert(m.clone());
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // 3. Plan memoizable call sites inside each custom hook.
    let mut planned: BTreeMap<JsName, Vec<CustomHookMemoSite>> = BTreeMap::new();
    for hook_name in custom_hooks {
        let (Some(Ok(func)), Some(&interns)) = (funcs.get(&hook_name), interns_map.get(&hook_name))
        else {
            continue;
        };
        let types = &interns.types;
        let in_loop = blocks_in_loops(func);
        let doms = Dominators::of(func);
        let du = build_defs_and_uses(func);

        let mut sites: Vec<CustomHookMemoSite> = Vec::new();
        for (bi, block) in func.blocks.iter_enumerated() {
            if in_loop[bi.0 as usize] {
                continue;
            }
            let mut oi = 0usize;
            while oi < block.plain_ops.len() {
                let op = &block.plain_ops[oi];
                let Some(call_res) = op.result else {
                    oi += 1;
                    continue;
                };
                // Pattern A: direct call to render-pure non-trivial callee (including uninlined
                // `HostBox::with_ref(&box_handle, closure)`).
                // Pattern B: `HostIntrinsic::BoxRef(box_handle, closure_agg)` where closure body
                // is arg-local-mutating non-trivial (`arg_mut_pure && nontrivial_fn`) and every
                // captured `&mut` cell is strictly local and consumed only by this `BoxRef`.
                let candidate_deps: Option<Vec<DepSource>> = match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        let cname = interns.str(*link_name).map(|s| JsName::new(s.to_owned()));
                        if cname
                            .as_ref()
                            .is_some_and(|c| render_pure.contains(c) && nontrivial_fn.contains(c))
                        {
                            let mut deps = Vec::new();
                            let mut ok = true;
                            for &arg in args {
                                if !extract_arg_deps(
                                    func, interns, funcs, &doms, &in_loop, &du, bi, oi, arg, false,
                                    &mut deps, 6,
                                ) {
                                    ok = false;
                                    break;
                                }
                            }
                            (ok && !deps.is_empty() && deps.len() <= MAX_CUSTOM_HOOK_DEPS)
                                .then_some(deps)
                        } else {
                            None
                        }
                    }
                    OpKind::Call { args, .. }
                        if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef)
                            && args.len() == 2 =>
                    {
                        let box_handle = args[0];
                        let clos_arg = args[1];
                        let clos_fn =
                            resolve_closure_fn_name(func.values[clos_arg].ty, interns, items);
                        let pure_clos = clos_fn
                            .as_ref()
                            .is_some_and(|c| arg_mut_pure.contains(c) && nontrivial_fn.contains(c));
                        if pure_clos && is_host_handle_like(types, func.values[box_handle].ty) {
                            let mut deps = vec![DepSource::Value(box_handle)];
                            let ok = extract_arg_deps(
                                func, interns, funcs, &doms, &in_loop, &du, bi, oi, clos_arg, true,
                                &mut deps, 8,
                            );
                            (ok && deps.len() <= MAX_CUSTOM_HOOK_DEPS).then_some(deps)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                let Some(deps) = candidate_deps else {
                    oi += 1;
                    continue;
                };

                // Determine memoized span `[oi..=end_oi]`:
                // 1. `call_res` is directly `StrictEq`-cacheable (`scalar` / `HostHandle`),
                // 2. `call_res` is immediately wrapped in `HostIntrinsic::BoxNew`, OR
                // 3. `call_res` is a deeply-`Freeze` owned GC aggregate/collection (e.g.,
                //    `Vec<Item>`) proven read-only with no observable drop across all callers,
                //    cached zero-copy via `RawToJs` / `RawFromJs`.
                let call_ty = func.values[call_res].ty;
                let (end_oi, out_val, out_ty, use_raw_js) = if is_cacheable_result_ty(
                    types, call_ty,
                ) {
                    (oi, call_res, call_ty, false)
                } else if oi + 1 < block.plain_ops.len()
                    && !du.term_uses[call_res]
                    && du.uses[call_res].as_slice() == [(bi, oi + 1)]
                {
                    let next_op = &block.plain_ops[oi + 1];
                    let is_box_new = call_host_intrinsic(next_op, interns)
                        == Some(HostIntrinsic::BoxNew)
                        && matches!(&next_op.kind, OpKind::Call { args, .. } if args.as_slice() == [call_res]);
                    if let (true, Some(box_res)) = (is_box_new, next_op.result) {
                        let box_ty = func.values[box_res].ty;
                        if is_cacheable_result_ty(types, box_ty) {
                            (oi + 1, box_res, box_ty, false)
                        } else {
                            oi += 1;
                            continue;
                        }
                    } else if is_deeply_freeze_gc_ty(types, call_ty, 6)
                        && is_read_only_gc_result(
                            table,
                            funcs,
                            live,
                            items,
                            &render_pure,
                            &hook_name,
                            call_res,
                        )
                    {
                        (oi, call_res, call_ty, true)
                    } else {
                        oi += 1;
                        continue;
                    }
                } else if is_deeply_freeze_gc_ty(types, call_ty, 6)
                    && is_read_only_gc_result(
                        table,
                        funcs,
                        live,
                        items,
                        &render_pure,
                        &hook_name,
                        call_res,
                    )
                {
                    (oi, call_res, call_ty, true)
                } else {
                    oi += 1;
                    continue;
                };

                sites.push(CustomHookMemoSite {
                    block: bi,
                    start_oi: oi,
                    end_oi,
                    deps,
                    out_val,
                    out_ty,
                    use_raw_js,
                });
                oi = end_oi + 1;
            }
        }
        if !sites.is_empty() {
            planned.insert(hook_name, sites);
        }
    }

    if planned.is_empty() {
        return BTreeSet::new();
    }

    // 4. Commit transactional rewrites for each planned custom hook.
    let mut touched = BTreeSet::new();
    for (hook_name, sites) in planned {
        let Some(orig_interns) = table.get(&hook_name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);
        let Some(Ok(func)) = funcs.get_mut(&hook_name) else {
            continue;
        };

        let total_slots: usize = sites.iter().map(|s| s.deps.len() + 1).sum();
        if total_slots == 0 || total_slots > 4096 {
            continue;
        }
        let mut base_slots = Vec::with_capacity(sites.len());
        let mut cur_slot = 0usize;
        for s in &sites {
            base_slots.push(cur_slot);
            cur_slot += s.deps.len() + 1;
        }

        let outcome = try_rewrite_func(
            func,
            &next_interns.types,
            |candidate| {
                // 1. Prepend `let $ = c(total_slots);` at the entry block start.
                let entry_origin = candidate.blocks[RBlockId(0)]
                    .plain_ops
                    .first()
                    .map_or(OriginId(0), |op| op.origin);
                let n_val = candidate.push_value(ids.u32_ty, Carrier::Baseline, entry_origin);
                let cache_arr =
                    candidate.push_value(ids.js_val_ty, Carrier::Baseline, entry_origin);
                let c_def = synthetic_def(1);
                let prepend = [
                    Op {
                        result: Some(n_val),
                        origin: entry_origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: total_slots as u128,
                            bytes: 4,
                        }),
                    },
                    Op {
                        result: Some(cache_arr),
                        origin: entry_origin,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: c_def,
                                    instantiation: 0,
                                },
                                link_name: ids.s_memo_synth,
                            },
                            args: vec![n_val],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ids.c_extern_bytes)),
                        },
                    },
                ];
                let entry_shift = prepend.len();
                let old_entry = std::mem::take(&mut candidate.blocks[RBlockId(0)].plain_ops);
                candidate.blocks[RBlockId(0)].plain_ops =
                    prepend.into_iter().chain(old_entry).collect();

                // 2. Wrap each site in reverse order so block splits never shift earlier indices.
                for (site_idx, site) in sites.iter().enumerate().rev() {
                    let shift = if site.block == RBlockId(0) {
                        entry_shift
                    } else {
                        0
                    };
                    let bi = site.block;
                    let start_oi = site.start_oi + shift;
                    let end_oi = site.end_oi + shift;
                    let base_slot = base_slots[site_idx];
                    let origin = candidate.blocks[bi].plain_ops[start_oi].origin;

                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let old_term =
                        std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                    let mut pre_ops = Vec::with_capacity(start_oi + site.deps.len() * 4);
                    let mut memo_ops = Vec::with_capacity(end_oi - start_oi + 1);
                    let mut post_ops = Vec::with_capacity(old_ops.len().saturating_sub(end_oi + 1));
                    for (idx, op) in old_ops.into_iter().enumerate() {
                        if idx < start_oi {
                            pre_ops.push(op);
                        } else if idx <= end_oi {
                            memo_ops.push(op);
                        } else {
                            post_ops.push(op);
                        }
                    }

                    // Materialize dep values before the dep comparison chain.
                    let mut dep_vals = Vec::with_capacity(site.deps.len());
                    for dep in &site.deps {
                        match *dep {
                            DepSource::Value(v) => dep_vals.push(v),
                            DepSource::CellLoad(cell) => {
                                let ty = candidate.cells[cell].ty;
                                let loaded = candidate.push_value(ty, Carrier::Baseline, origin);
                                pre_ops.push(Op {
                                    result: Some(loaded),
                                    origin,
                                    kind: OpKind::CellLoad(cell),
                                });
                                dep_vals.push(loaded);
                            }
                        }
                    }
                    candidate.blocks[bi].plain_ops = pre_ops;

                    let miss_bb = candidate.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: Vec::new(),
                        term: RTerm::Unreachable,
                    });
                    let hit_bb = candidate.blocks.push(RBlock {
                        params: Vec::new(),
                        plain_ops: Vec::new(),
                        term: RTerm::Unreachable,
                    });
                    let join_param = candidate.push_value(site.out_ty, Carrier::Baseline, origin);
                    let join_bb = candidate.blocks.push(RBlock {
                        params: vec![join_param],
                        plain_ops: post_ops,
                        term: old_term,
                    });

                    // Build short-circuiting dep-check chain: `c[s0] === d0 && c[s1] === d1 ...`.
                    let mut cur_chk_bb = bi;
                    for (j, &dep_v) in dep_vals.iter().enumerate() {
                        let slot_idx_v =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                        let prev_dep =
                            candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                        let eq_v = candidate.push_value(ids.bool_ty, Carrier::Baseline, origin);
                        candidate.blocks[cur_chk_bb].plain_ops.push(Op {
                            result: Some(slot_idx_v),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + j) as u128,
                                bytes: 4,
                            }),
                        });
                        candidate.blocks[cur_chk_bb].plain_ops.push(host_marker_op(
                            Some(prev_dep),
                            origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![cache_arr, slot_idx_v],
                            2,
                        ));
                        candidate.blocks[cur_chk_bb].plain_ops.push(host_marker_op(
                            Some(eq_v),
                            origin,
                            ids.s_stricteq,
                            ids.s_memo_synth,
                            vec![prev_dep, dep_v],
                            3,
                        ));
                        let next_on_match = if j + 1 < dep_vals.len() {
                            candidate.blocks.push(RBlock {
                                params: Vec::new(),
                                plain_ops: Vec::new(),
                                term: RTerm::Unreachable,
                            })
                        } else {
                            hit_bb
                        };
                        candidate.blocks[cur_chk_bb].term = RTerm::Switch {
                            scrut: eq_v,
                            scrut_ty: ids.bool_ty,
                            cases: vec![SwitchCase {
                                value: 1,
                                target: BlockTarget {
                                    block: next_on_match,
                                    args: Vec::new(),
                                },
                            }],
                            default: BlockTarget {
                                block: miss_bb,
                                args: Vec::new(),
                            },
                        };
                        cur_chk_bb = next_on_match;
                    }

                    // Populate `miss_bb`: execute memoized ops, write deps + result slots, jump
                    // to `join_bb(out_val)`.
                    let mut miss_ops = memo_ops;
                    for (j, &dep_v) in dep_vals.iter().enumerate() {
                        let slot_idx_v =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                        miss_ops.push(Op {
                            result: Some(slot_idx_v),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + j) as u128,
                                bytes: 4,
                            }),
                        });
                        miss_ops.push(host_marker_op(
                            None,
                            origin,
                            ids.s_slotset,
                            ids.s_memo_synth,
                            vec![cache_arr, slot_idx_v, dep_v],
                            4,
                        ));
                    }
                    let val_slot_idx = candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                    miss_ops.push(Op {
                        result: Some(val_slot_idx),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: (base_slot + dep_vals.len()) as u128,
                            bytes: 4,
                        }),
                    });
                    let stored_val = if site.use_raw_js {
                        let packed = candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                        miss_ops.push(host_marker_op(
                            Some(packed),
                            origin,
                            ids.s_rawtojs,
                            ids.s_memo_synth,
                            vec![site.out_val],
                            9,
                        ));
                        packed
                    } else {
                        site.out_val
                    };
                    miss_ops.push(host_marker_op(
                        None,
                        origin,
                        ids.s_slotset,
                        ids.s_memo_synth,
                        vec![cache_arr, val_slot_idx, stored_val],
                        5,
                    ));
                    candidate.blocks[miss_bb].plain_ops = miss_ops;
                    candidate.blocks[miss_bb].term = RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![site.out_val],
                    });

                    // Populate `hit_bb`: load `$[val_slot]`, recover via `mires.host.rawfromjs`
                    // (for GC aggregates) or `mires.host.read` (for scalars/handles), jump to
                    // `join_bb(cached)`.
                    let hit_idx = candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                    let raw_cached = candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                    let cached_val = candidate.push_value(site.out_ty, Carrier::Baseline, origin);
                    let recover_section = if site.use_raw_js {
                        ids.s_rawfromjs
                    } else {
                        ids.s_read
                    };
                    let recover_salt = if site.use_raw_js { 10 } else { 7 };
                    candidate.blocks[hit_bb].plain_ops = vec![
                        Op {
                            result: Some(hit_idx),
                            origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: (base_slot + dep_vals.len()) as u128,
                                bytes: 4,
                            }),
                        },
                        host_marker_op(
                            Some(raw_cached),
                            origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![cache_arr, hit_idx],
                            6,
                        ),
                        host_marker_op(
                            Some(cached_val),
                            origin,
                            recover_section,
                            ids.s_memo_synth,
                            vec![raw_cached],
                            recover_salt,
                        ),
                    ];
                    candidate.blocks[hit_bb].term = RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![cached_val],
                    });

                    // Substitute every downstream use of `site.out_val` (outside `miss_bb`) with
                    // `join_param`.
                    for (other_bi, other_blk) in candidate.blocks.iter_enumerated_mut() {
                        if other_bi == miss_bb {
                            continue;
                        }
                        other_blk.visit_values_mut(|v| {
                            if *v == site.out_val {
                                *v = join_param;
                            }
                        });
                    }
                }
                Some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&hook_name) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            touched.insert(hook_name);
        }
    }
    touched
}

// =================================================================================================
// Pass 5.3: Whole-Program Verified Event-Only `Callback` Stabilization
// =================================================================================================

/// Returns `true` iff `ty` is a callable `HostBox` payload (`Closure`, `FnPtr`, or `Box<dyn Fn*>` /
/// `FatDyn` trait object wrapper). Never matches plain data structs/collections like `Vec<T>`.
fn is_callable_box_payload(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.pointer_form == Some(PointerForm::FatDyn) {
            return true;
        }
        match &desc.kind {
            TypeKind::Closure { .. } | TypeKind::FnPtr { .. } | TypeKind::Dynamic { .. } => {
                return true;
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = *pointee;
            }
            TypeKind::Adt {
                args, kind, meta, ..
            } => {
                if meta.candidate == RepresentationCandidate::Box {
                    if let Some(&inner) = args.first() {
                        if inner != cur {
                            cur = inner;
                            continue;
                        }
                    }
                }
                if let Some(tf) = desc.js.transparent {
                    cur = tf.ty;
                    continue;
                }
                let fields_slice = if !desc.js.fields.is_empty() {
                    desc.js.fields.as_slice()
                } else if let AdtKind::Struct { fields, .. } = kind {
                    fields.as_slice()
                } else {
                    &[]
                };
                // `alloc::boxed::Box<dyn Fn(...)>` / `Unique<dyn ...>` has 1 non-ZST pointer field.
                let non_zst: Vec<TypeId> = fields_slice
                    .iter()
                    .map(|f| f.ty)
                    .filter(|&ft| !table.is_zst(ft))
                    .collect();
                if non_zst.len() == 1 && non_zst[0] != cur {
                    cur = non_zst[0];
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn is_js_callback_wrapper(intrinsic: HostIntrinsic) -> bool {
    matches!(
        intrinsic,
        HostIntrinsic::Callback0
            | HostIntrinsic::Callback1
            | HostIntrinsic::Callback2
            | HostIntrinsic::Callback3
            | HostIntrinsic::Callback4
            | HostIntrinsic::CallbackMut
            | HostIntrinsic::CallbackOnce
            | HostIntrinsic::CallbackDisposable
    )
}

fn static_str_of(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<String> {
    for _ in 0..8 {
        let (bi, oi) = defs[v]?;
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Str(id)) => return interns.str(*id).map(str::to_owned),
            OpKind::Const(ConstTree::Reference(inner)) => {
                if let ConstTree::Str(id) = inner.as_ref() {
                    return interns.str(*id).map(str::to_owned);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `op` constructs a React 19 direct element literal
/// (`{ $$typeof: ..., type: ..., key: ..., ref: ..., props: val }`) via `HostIntrinsic::ObjLit`
/// and `val` appears ONLY in the `"props"` value slot.
fn is_direct_react_element_objlit(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::ObjLit) {
        return false;
    }
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if args.len() != 10 {
        return false;
    }
    let mut has_typeof = false;
    let mut has_type = false;
    let mut has_key = false;
    let mut has_ref = false;
    let mut has_props = false;
    let mut val_in_props = false;
    for pair in args.as_chunks::<2>().0 {
        let Some(k) = static_str_of(func, interns, defs, pair[0]) else {
            return false;
        };
        if pair[0] == val {
            return false;
        }
        match k.as_str() {
            "$$typeof" => {
                has_typeof = true;
                if pair[1] == val {
                    return false;
                }
            }
            "type" => {
                has_type = true;
                if pair[1] == val {
                    return false;
                }
            }
            "key" => {
                has_key = true;
                if pair[1] == val {
                    return false;
                }
            }
            "ref" => {
                has_ref = true;
                if pair[1] == val {
                    return false;
                }
            }
            "props" => {
                has_props = true;
                if pair[1] == val {
                    val_in_props = true;
                }
            }
            _ => return false,
        }
    }
    has_typeof && has_type && has_key && has_ref && has_props && val_in_props
}

#[derive(Default)]
struct PrivateCacheIndex {
    array_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    map_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    boxed_entry_stores: BTreeMap<(JsName, ValueId), BTreeSet<(usize, u32)>>,
    retrieved_entries: BTreeMap<(usize, u32), BTreeSet<(JsName, ValueId)>>,
    call_site_kc_slots: BTreeMap<(JsName, RBlockId, usize), BTreeSet<usize>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum CacheObjRole {
    /// The cache object itself (possibly packed inside a Rust wrapper struct at `path`).
    Obj(SmallFieldPath),
    /// An array property `prop_id` extracted from the cache object, possibly packed at `path`.
    ArrProp(u32, SmallFieldPath),
    /// A JS `Map` property `prop_id` extracted from the cache object (or fresh `new Map()` stored
    /// into it), possibly packed at `path`.
    MapProp(u32, SmallFieldPath),
    /// A `[gen, entry]` wrapper returned by `Map.get(map, key)` on `prop_id`.
    MapBoxed(u32, SmallFieldPath),
}

fn is_new_js_global_call(op: &Op, interns: &Interns, ctor: &str) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::New {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            return_kind: ReturnKind::Plain,
            variadic: false,
        } if desc.name == ctor
    )
}

fn is_new_js_map_call(op: &Op, interns: &Interns) -> bool {
    is_new_js_global_call(op, interns, "Map")
}

fn js_arg_method_name(op: &Op, interns: &Interns) -> Option<String> {
    let desc = decode_extern_desc(op, interns)?;
    match desc.op {
        JsOp::Method {
            root: MemberRoot::Argument,
            variadic: false,
            ..
        } => Some(desc.name),
        _ => None,
    }
}

fn is_js_arg_prop_get(op: &Op, interns: &Interns, prop: &str) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Get {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
        } if desc.name == prop
    )
}

/// If `v` is a non-entry block parameter fed by a single unique incoming argument across all
/// predecessor edges (e.g., normal return edge of `RTerm::Invoke`), returns that argument.
fn unique_block_param_arg(func: &Func, v: ValueId) -> Option<ValueId> {
    for (bbi, bblk) in func.blocks.iter_enumerated() {
        if let Some(pos) = bblk.params.iter().position(|&p| p == v) {
            if bbi == RBlockId(0) {
                return None;
            }
            let mut unique: Option<ValueId> = None;
            let mut multi = false;
            for pblk in &func.blocks {
                pblk.term.for_each_target(|t| {
                    if t.block == bbi {
                        if let Some(&arg) = t.args.get(pos) {
                            if unique.is_some_and(|u| u != arg) {
                                multi = true;
                            } else {
                                unique = Some(arg);
                            }
                        }
                    }
                });
            }
            return (!multi).then_some(unique).flatten();
        }
    }
    None
}

fn is_fresh_detached_array_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((f, _)) = single_non_zst_field(&interns.types, func.values[v].ty) else {
                    return false;
                };
                let Some(&inner) = fields.get(f as usize) else {
                    return false;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if single_non_zst_field(&interns.types, func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field)
                {
                    v = *base;
                } else {
                    return false;
                }
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ArrLit) => return true,
                _ if is_new_js_global_call(op, interns, "Array") => return true,
                _ if js_arg_method_name(op, interns).as_deref() == Some("fill")
                    && !args.is_empty() =>
                {
                    v = args[0];
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

fn is_pure_cache_init_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<CacheInitPropKind> {
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Const(ConstTree::Scalar { .. } | ConstTree::Unit) => {
                return Some(CacheInitPropKind::Scalar);
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(&interns.types, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ArrLit) if args.is_empty() => {
                    return Some(CacheInitPropKind::Arr);
                }
                Some(HostIntrinsic::Null | HostIntrinsic::Undefined) => {
                    return Some(CacheInitPropKind::NullableMap);
                }
                _ if is_new_js_map_call(op, interns) => {
                    return Some(CacheInitPropKind::NullableMap);
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CacheInitPropKind {
    Scalar,
    Arr,
    NullableMap,
}

fn unique_cell_store_val(func: &Func, cell: CellId) -> Option<ValueId> {
    let mut found: Option<ValueId> = None;
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                } if *c == cell => return None,
                _ => {}
            }
        }
    }
    found
}

fn is_purely_returned_in_fn(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    let types = &interns.types;
    let mut visited: BTreeSet<ValueId> = BTreeSet::from([root]);
    let mut work: Vec<ValueId> = vec![root];
    let mut saw_return = false;
    while let Some(v) = work.pop() {
        if visited.len() > 32 {
            return false;
        }
        if du.term_uses[v] {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == v => {
                        saw_return = true;
                    }
                    RTerm::Throw(Some(rv)) if *rv == v => return false,
                    RTerm::Switch { scrut, .. } if *scrut == v => return false,
                    _ => {}
                }
                let mut ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                if visited.insert(param) {
                                    work.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if visited.insert(res) {
                            work.push(res);
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.as_slice() == [v] =>
                {
                    let Some(res) = op.result else { return false };
                    if visited.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return false,
            }
        }
    }
    saw_return
}

fn collect_cache_obj_prop_schema(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
    allow_ctor_hop: bool,
) -> Option<BTreeMap<String, CacheInitPropKind>> {
    let types = &interns.types;
    for _ in 0..12 {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                v: s,
                ..
            } => v = *s,
            OpKind::CellLoad(c) => v = unique_cell_store_val(func, *c)?,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                path,
                ..
            } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                v = unique_cell_store_val(func, *c)?;
            }
            OpKind::BorrowView {
                root: Root::Value(s),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(s),
                path,
                ..
            } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                v = *s;
            }
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(types, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let (f, _) = single_non_zst_field(types, func.values[*base].ty)?;
                if f != *field {
                    return None;
                }
                v = *base;
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    v = args[0];
                }
                Some(HostIntrinsic::ObjLit) if args.len().is_multiple_of(2) && !args.is_empty() => {
                    let mut schema = BTreeMap::new();
                    for pair in args.as_chunks::<2>().0 {
                        let key = static_str_of(func, interns, defs, pair[0])?;
                        let kind = is_pure_cache_init_val(func, interns, defs, pair[1])?;
                        schema.insert(key, kind);
                    }
                    return Some(schema);
                }
                None if allow_ctor_hop
                    && matches!(semantic, CallSemantic::Ordinary)
                    && args.is_empty() =>
                {
                    let RCallee::Direct { link_name, .. } = callee else {
                        return None;
                    };
                    let cname = JsName::new(interns.str(*link_name)?.to_owned());
                    let (Some(Ok(cf)), Some(ci)) = (
                        funcs.get(&cname),
                        table.get(&cname).and_then(|it| it.jir.interns()),
                    ) else {
                        return None;
                    };
                    let cdu = build_defs_and_uses(cf);
                    let mut ctor_schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
                    for blk in &cf.blocks {
                        match &blk.term {
                            RTerm::Return(Some(rv)) => {
                                let s = collect_cache_obj_prop_schema(
                                    table, funcs, cf, ci, &cdu.defs, *rv, false,
                                )?;
                                // Verify the fresh `ObjLit` inside the 0-arg constructor does not
                                // escape anywhere inside `cf` before being returned.
                                let mut obj_v = *rv;
                                for _ in 0..12 {
                                    let Some((obi, ooi)) = cdu.defs[obj_v] else {
                                        obj_v = unique_block_param_arg(cf, obj_v)?;
                                        continue;
                                    };
                                    let oop = cf.blocks[obi].op(ooi)?;
                                    match &oop.kind {
                                        OpKind::Copy(s) | OpKind::Move(s) => obj_v = *s,
                                        OpKind::Field {
                                            base,
                                            variant: None,
                                            field,
                                        } => {
                                            let (f, _) = single_non_zst_field(
                                                &ci.types,
                                                cf.values[*base].ty,
                                            )?;
                                            if f != *field {
                                                return None;
                                            }
                                            obj_v = *base;
                                        }
                                        OpKind::Aggregate { fields, .. } => {
                                            let (f, _) = single_non_zst_field(
                                                &ci.types,
                                                cf.values[obj_v].ty,
                                            )?;
                                            obj_v = *fields.get(f as usize)?;
                                        }
                                        OpKind::Call { args: oargs, .. }
                                            if matches!(
                                                call_host_intrinsic(oop, ci),
                                                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                                            ) && oargs.len() == 1 =>
                                        {
                                            obj_v = oargs[0];
                                        }
                                        OpKind::Call { .. }
                                            if call_host_intrinsic(oop, ci)
                                                == Some(HostIntrinsic::ObjLit) =>
                                        {
                                            break;
                                        }
                                        _ => return None,
                                    }
                                }
                                if !is_purely_returned_in_fn(cf, ci, &cdu, obj_v) {
                                    return None;
                                }
                                if let Some(prev) = &ctor_schema {
                                    if prev != &s {
                                        return None;
                                    }
                                } else {
                                    ctor_schema = Some(s);
                                }
                            }
                            RTerm::Return(None) => return None,
                            _ => {}
                        }
                    }
                    return ctor_schema;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

fn unwrap_trivial_value(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
    stop_when: impl Fn(ValueId) -> bool,
) -> ValueId {
    let types = &interns.types;
    for _ in 0..12 {
        if stop_when(v) {
            return v;
        }
        let Some((bi, oi)) = defs[v] else {
            if let Some(arg) = unique_block_param_arg(func, v) {
                v = arg;
                continue;
            }
            break;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Aggregate { fields, .. } => {
                if let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) {
                    if let Some(&inner) = fields.get(f as usize) {
                        v = inner;
                        continue;
                    }
                }
                break;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                if single_non_zst_field(types, func.values[*base].ty)
                    .is_some_and(|(f, _)| f == *field)
                {
                    v = *base;
                    continue;
                }
                break;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

/// Audits a `c(N)` cache slot storing a fresh `ObjLit` container (such as a parent-owned
/// `KeyedCache`), proving fail-closed that the container, its array properties, and its `Map`
/// properties never escape `owner_fn` (or its verified direct helpers), and collecting all
/// storage sites and all retrieved entry values per `(kc_slot, prop_id)`.
#[expect(
    clippy::too_many_arguments,
    reason = "context-sensitive interprocedural escape audit over private c(N)-owned keyed cache containers"
)]
fn analyze_private_cache_slot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    kc_slot: usize,
    writes: &[(RBlockId, usize, ValueId)],
    reads: &[ValueId],
    index: &mut PrivateCacheIndex,
) {
    let (Some(Ok(owner_f)), Some(owner_interns)) = (
        funcs.get(owner_fn),
        table.get(owner_fn).and_then(|it| it.jir.interns()),
    ) else {
        return;
    };
    let owner_du = build_defs_and_uses(owner_f);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    for &(_, _, wv) in writes {
        let Some(s) = collect_cache_obj_prop_schema(
            table,
            funcs,
            owner_f,
            owner_interns,
            &owner_du.defs,
            wv,
            true,
        ) else {
            return;
        };
        if let Some(prev) = &schema {
            if prev != &s {
                return;
            }
        } else {
            schema = Some(s);
        }
    }
    let Some(schema) = schema else {
        return;
    };
    let mut seeds: Vec<(JsName, ValueId)> = Vec::with_capacity(writes.len() + reads.len());
    for &(_, _, wv) in writes {
        seeds.push((owner_fn.clone(), wv));
    }
    for &rv in reads {
        seeds.push((owner_fn.clone(), rv));
    }
    analyze_private_cache_seeds(
        table,
        funcs,
        items,
        owner_fn,
        owner_cache_aliases,
        kc_slot,
        schema,
        &seeds,
        index,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "context-sensitive interprocedural escape audit over private c(N)-owned keyed cache containers"
)]
fn analyze_private_cache_seeds(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    kc_slot: usize,
    schema: BTreeMap<String, CacheInitPropKind>,
    seeds: &[(JsName, ValueId)],
    index: &mut PrivateCacheIndex,
) {
    if !schema.values().any(|k| matches!(k, CacheInitPropKind::Arr)) || seeds.is_empty() {
        return;
    }
    let prop_ids: BTreeMap<String, u32> = schema
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as u32))
        .collect();

    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();

    let mut stacks = CallStackPool::new();
    let mut visited: BTreeSet<(JsName, ValueId, CacheObjRole, u32)> = BTreeSet::new();
    let mut visited_roles: BTreeSet<(JsName, ValueId, CacheObjRole)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, CacheObjRole, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, CacheObjRole, u32)> = Vec::new();
    // Tracks scoped-callback `scope` parameter values (`CallbackScoped` arg 1's first JS param)
    // whose callback body has already been audited with `MapBoxed(pid)` on its first JS argument.
    let mut verified_scoped_cbs: BTreeSet<(JsName, ValueId)> = BTreeSet::new();

    let push_state = |visited: &mut BTreeSet<(JsName, ValueId, CacheObjRole, u32)>,
                      visited_roles: &mut BTreeSet<(JsName, ValueId, CacheObjRole)>,
                      work: &mut Vec<(JsName, ValueId, CacheObjRole, u32)>,
                      fname: JsName,
                      v: ValueId,
                      role: CacheObjRole,
                      stack: u32| {
        visited_roles.insert((fname.clone(), v, role));
        let st = (fname, v, role, stack);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    for (seed_fn, seed_v) in seeds {
        push_state(
            &mut visited,
            &mut visited_roles,
            &mut work,
            seed_fn.clone(),
            *seed_v,
            CacheObjRole::Obj(SmallFieldPath::empty()),
            CallStackPool::EMPTY,
        );
    }

    let mut local_arr_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_map_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_boxed_stores: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut local_retrieved: Vec<(u32, JsName, ValueId)> = Vec::new();
    let mut local_call_sites: BTreeSet<(JsName, RBlockId, usize)> = BTreeSet::new();
    let mut pending_map_prop_sets: Vec<(JsName, ValueId)> = Vec::new();
    let mut pending_map_cell_ptrs: Vec<(JsName, ValueId, u32)> = Vec::new();
    let mut pending_map_cell_vals: Vec<(JsName, ValueId, u32)> = Vec::new();

    let push_field_role = |role: CacheObjRole, f: u32| -> Option<CacheObjRole> {
        match role {
            CacheObjRole::Obj(p) => p.push(f).map(CacheObjRole::Obj),
            CacheObjRole::ArrProp(pid, p) => p.push(f).map(|np| CacheObjRole::ArrProp(pid, np)),
            CacheObjRole::MapProp(pid, p) => p.push(f).map(|np| CacheObjRole::MapProp(pid, np)),
            CacheObjRole::MapBoxed(pid, p) => p.push(f).map(|np| CacheObjRole::MapBoxed(pid, np)),
        }
    };

    let pop_field_role = |role: CacheObjRole, f: u32| -> Option<Option<CacheObjRole>> {
        match role {
            CacheObjRole::Obj(p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::Obj(popped)))
            }
            CacheObjRole::ArrProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::ArrProp(pid, popped)))
            }
            CacheObjRole::MapProp(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::MapProp(pid, popped)))
            }
            CacheObjRole::MapBoxed(pid, p) if !p.is_empty() => {
                let (popped, exp) = p.pop()?;
                Some((exp == f).then_some(CacheObjRole::MapBoxed(pid, popped)))
            }
            _ => None,
        }
    };

    let role_path = |role: CacheObjRole| -> Option<SmallFieldPath> {
        match role {
            CacheObjRole::Obj(p)
            | CacheObjRole::ArrProp(_, p)
            | CacheObjRole::MapProp(_, p)
            | CacheObjRole::MapBoxed(_, p) => Some(p),
        }
    };

    let with_role_path = |role: CacheObjRole, p: SmallFieldPath| -> CacheObjRole {
        match role {
            CacheObjRole::Obj(_) => CacheObjRole::Obj(p),
            CacheObjRole::ArrProp(pid, _) => CacheObjRole::ArrProp(pid, p),
            CacheObjRole::MapProp(pid, _) => CacheObjRole::MapProp(pid, p),
            CacheObjRole::MapBoxed(pid, _) => CacheObjRole::MapBoxed(pid, p),
        }
    };

    let is_direct_role = |role: CacheObjRole| -> bool {
        matches!(
            role,
            CacheObjRole::Obj(p)
                | CacheObjRole::ArrProp(_, p)
                | CacheObjRole::MapProp(_, p)
                | CacheObjRole::MapBoxed(_, p)
                if p.is_empty()
        )
    };

    while let Some((fname, val, role, stack)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES * 2 {
            return;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return;
        };
        let types = &interns.types;
        if !du_cache.contains_key(&fname) {
            du_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let du_ref = &du_cache[&fname];
        let defs_ref = &du_ref.defs;
        let uses_copy: Vec<(RBlockId, usize)> = du_ref.uses[val].clone();
        let has_term_use = du_ref.term_uses[val];
        let is_owner = fname == *owner_fn;

        match role {
            CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                local_arr_stores.push((fname.clone(), val, pid));
            }
            CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                local_map_stores.push((fname.clone(), val, pid));
            }
            CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                local_boxed_stores.push((fname.clone(), val, pid));
            }
            _ => {}
        }

        if has_term_use {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        let Some((frame, parent_stack)) = stacks.pop(stack) else {
                            return;
                        };
                        if let Some(res) = frame.call_res {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                frame.caller_fn.clone(),
                                res,
                                role,
                                parent_stack,
                            );
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return,
                    RTerm::Switch { scrut, .. } if *scrut == val => return,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    param,
                                    role,
                                    stack,
                                );
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return;
                }
            }
        }

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::Subtype
                        | CastKind::PointerCoercion
                        | CastKind::Transmute,
                    v: s,
                    ..
                } if *s == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return };
                    push_state(
                        &mut visited,
                        &mut visited_roles,
                        &mut work,
                        fname.clone(),
                        res,
                        role,
                        stack,
                    );
                }
                OpKind::Discriminant(_) if !is_direct_role(role) => {}
                OpKind::SetDiscriminant { base, .. } if *base == val && !is_direct_role(role) => {}
                OpKind::SetField { base, v, .. }
                    if *base == val && *v != val && !is_direct_role(role) => {}
                OpKind::StoreThrough { ptr, v } => match role {
                    CacheObjRole::MapProp(pid, p) if p.is_empty() => {
                        if *ptr == val {
                            if is_pure_cache_init_val(func, interns, defs_ref, *v)
                                == Some(CacheInitPropKind::NullableMap)
                            {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    *v,
                                    CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                                    stack,
                                );
                            } else {
                                pending_map_cell_vals.push((fname.clone(), *v, pid));
                            }
                        } else if *v == val {
                            pending_map_cell_ptrs.push((fname.clone(), *ptr, pid));
                        } else {
                            return;
                        }
                    }
                    _ if !is_direct_role(role) && *ptr == val && *v != val => {}
                    _ => return,
                },
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, role, stack)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, .. } if *c == *cell => {}
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        role,
                                        stack,
                                    );
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return };
                                    if proj.is_empty() {
                                        push_state(
                                            &mut visited,
                                            &mut visited_roles,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            role,
                                            stack,
                                        );
                                    } else if let Some(cur_p) = role_path(role) {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            cur_p,
                                        ) {
                                            ProjStepResult::Matched(next_p) => {
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    with_role_path(role, next_p),
                                                    stack,
                                                );
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::Unsupported => return,
                                        }
                                    } else {
                                        return;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if *c == *cell => match glue {
                                    DropGlue::None => {}
                                    DropGlue::Direct(r) => {
                                        let Some(ds) = interns.str(r.link_name) else {
                                            return;
                                        };
                                        let dname = JsName::new(ds.to_owned());
                                        let Some(Ok(df)) = funcs.get(&dname) else {
                                            return;
                                        };
                                        if !is_empty_noop_fn(df) {
                                            let Some(&p0) = df.params().first() else {
                                                return;
                                            };
                                            let Some(next_stack) = stacks.push(
                                                stack,
                                                CallFrame {
                                                    caller_fn: fname.clone(),
                                                    call_bi: bi,
                                                    call_oi: oi,
                                                    call_res: None,
                                                },
                                            ) else {
                                                return;
                                            };
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                dname,
                                                p0,
                                                role,
                                                next_stack,
                                            );
                                        }
                                    }
                                    DropGlue::Dynamic => return,
                                },
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { return };
                    if proj.is_empty() {
                        push_state(
                            &mut visited,
                            &mut visited_roles,
                            &mut work,
                            fname.clone(),
                            res,
                            role,
                            stack,
                        );
                    } else if let Some(cur_p) = role_path(role) {
                        match step_field_path_proj(types, func.values[*v].ty, proj, cur_p) {
                            ProjStepResult::Matched(next_p) => {
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    with_role_path(role, next_p),
                                    stack,
                                );
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::Unsupported => return,
                        }
                    } else {
                        return;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(r) => {
                        let Some(ds) = interns.str(r.link_name) else {
                            return;
                        };
                        let dname = JsName::new(ds.to_owned());
                        let Some(Ok(df)) = funcs.get(&dname) else {
                            return;
                        };
                        if !is_empty_noop_fn(df) {
                            let Some(&p0) = df.params().first() else {
                                return;
                            };
                            let Some(next_stack) = stacks.push(
                                stack,
                                CallFrame {
                                    caller_fn: fname.clone(),
                                    call_bi: bi,
                                    call_oi: oi,
                                    call_res: None,
                                },
                            ) else {
                                return;
                            };
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                dname,
                                p0,
                                role,
                                next_stack,
                            );
                        }
                    }
                    DropGlue::Dynamic => return,
                },
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                fname.clone(),
                                res,
                                role,
                                stack,
                            );
                        }
                    } else if let Some(maybe_next) = pop_field_role(role, *field) {
                        if let Some(next_role) = maybe_next {
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                fname.clone(),
                                res,
                                next_role,
                                stack,
                            );
                        }
                    } else {
                        return;
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        push_state(
                            &mut visited,
                            &mut visited_roles,
                            &mut work,
                            fname.clone(),
                            res,
                            role,
                            stack,
                        );
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                let Some(next_role) = push_field_role(role, fi as u32) else {
                                    return;
                                };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    next_role,
                                    stack,
                                );
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        match intrinsic {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] && is_direct_role(role) =>
                            {
                                let Some(res) = op.result else { return };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    role,
                                    stack,
                                );
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                                if is_direct_role(role) => {}
                            HostIntrinsic::SlotSet if args.len() == 3 => match role {
                                CacheObjRole::Obj(p) if p.is_empty() && args[2] == val => {
                                    let same = is_owner
                                        && owner_cache_aliases.contains(&args[0])
                                        && const_u32_val(func, types, defs_ref, args[1])
                                            == Some(kc_slot);
                                    if !same {
                                        return;
                                    }
                                }
                                CacheObjRole::ArrProp(_, p) if p.is_empty() && args[0] == val => {}
                                CacheObjRole::MapBoxed(_, p) if p.is_empty() && args[0] == val => {
                                    if !matches!(
                                        const_u32_val(func, types, defs_ref, args[1]),
                                        Some(0 | 1)
                                    ) {
                                        return;
                                    }
                                }
                                _ => return,
                            },
                            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == val => {
                                match role {
                                    CacheObjRole::ArrProp(pid, p) if p.is_empty() => {
                                        if let Some(res) = op.result {
                                            if let Some(frame) = stacks.top(stack).filter(|_| {
                                                is_purely_returned_in_fn(func, interns, du_ref, res)
                                            }) {
                                                if let Some(cres) = frame.call_res {
                                                    local_retrieved.push((
                                                        pid,
                                                        frame.caller_fn.clone(),
                                                        cres,
                                                    ));
                                                }
                                            } else {
                                                local_retrieved.push((pid, fname.clone(), res));
                                            }
                                        }
                                    }
                                    CacheObjRole::MapBoxed(pid, p) if p.is_empty() => {
                                        match const_u32_val(func, types, defs_ref, args[1]) {
                                            Some(0) => {}
                                            Some(1) => {
                                                if let Some(res) = op.result {
                                                    if let Some(frame) =
                                                        stacks.top(stack).filter(|_| {
                                                            is_purely_returned_in_fn(
                                                                func, interns, du_ref, res,
                                                            )
                                                        })
                                                    {
                                                        if let Some(cres) = frame.call_res {
                                                            local_retrieved.push((
                                                                pid,
                                                                frame.caller_fn.clone(),
                                                                cres,
                                                            ));
                                                        }
                                                    } else {
                                                        local_retrieved.push((
                                                            pid,
                                                            fname.clone(),
                                                            res,
                                                        ));
                                                    }
                                                }
                                            }
                                            _ => return,
                                        }
                                    }
                                    _ => return,
                                }
                            }
                            HostIntrinsic::PropGet if args.len() == 2 && args[0] == val => {
                                let Some(key) = static_str_of(func, interns, defs_ref, args[1])
                                else {
                                    return;
                                };
                                match role {
                                    CacheObjRole::Obj(p) if p.is_empty() => {
                                        let Some(&kind) = schema.get(&key) else {
                                            return;
                                        };
                                        let Some(&pid) = prop_ids.get(&key) else {
                                            return;
                                        };
                                        match kind {
                                            CacheInitPropKind::Scalar => {}
                                            CacheInitPropKind::Arr => {
                                                let Some(res) = op.result else { return };
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CacheObjRole::ArrProp(
                                                        pid,
                                                        SmallFieldPath::empty(),
                                                    ),
                                                    stack,
                                                );
                                            }
                                            CacheInitPropKind::NullableMap => {
                                                let Some(res) = op.result else { return };
                                                push_state(
                                                    &mut visited,
                                                    &mut visited_roles,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CacheObjRole::MapProp(
                                                        pid,
                                                        SmallFieldPath::empty(),
                                                    ),
                                                    stack,
                                                );
                                            }
                                        }
                                    }
                                    CacheObjRole::ArrProp(_, p)
                                        if p.is_empty() && key == "length" => {}
                                    _ => return,
                                }
                            }
                            HostIntrinsic::PropSet if args.len() == 3 => match role {
                                CacheObjRole::Obj(p) if p.is_empty() && args[0] == val => {
                                    let Some(key) = static_str_of(func, interns, defs_ref, args[1])
                                    else {
                                        return;
                                    };
                                    let Some(&kind) = schema.get(&key) else {
                                        return;
                                    };
                                    let Some(&pid) = prop_ids.get(&key) else {
                                        return;
                                    };
                                    match kind {
                                        CacheInitPropKind::Scalar => {}
                                        CacheInitPropKind::Arr => {
                                            if is_pure_cache_init_val(
                                                func, interns, defs_ref, args[2],
                                            ) != Some(CacheInitPropKind::Arr)
                                            {
                                                return;
                                            }
                                        }
                                        CacheInitPropKind::NullableMap => {
                                            if is_pure_cache_init_val(
                                                func, interns, defs_ref, args[2],
                                            ) != Some(CacheInitPropKind::NullableMap)
                                            {
                                                return;
                                            }
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                fname.clone(),
                                                args[2],
                                                CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
                                                stack,
                                            );
                                        }
                                    }
                                }
                                CacheObjRole::MapProp(_, p) if p.is_empty() && args[2] == val => {
                                    // Defer verifying `args[0]` is a tracked `Obj([])` alias until
                                    // the fixpoint finishes (eliminating LIFO visit-order bias).
                                    pending_map_prop_sets.push((fname.clone(), args[0]));
                                }
                                CacheObjRole::ArrProp(_, p)
                                    if p.is_empty()
                                        && args[0] == val
                                        && static_str_of(func, interns, defs_ref, args[1])
                                            .as_deref()
                                            == Some("length") => {}
                                _ => return,
                            },
                            HostIntrinsic::BoxRef
                                if args.len() == 2 && args[1] == val && args[0] != val =>
                            {
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                else {
                                    return;
                                };
                                let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                                    return;
                                };
                                let Some(&p0) = cf.params().first() else {
                                    return;
                                };
                                let Some(next_stack) = stacks.push(
                                    stack,
                                    CallFrame {
                                        caller_fn: fname.clone(),
                                        call_bi: bi,
                                        call_oi: oi,
                                        call_res: op.result,
                                    },
                                ) else {
                                    return;
                                };
                                push_state(
                                    &mut visited,
                                    &mut visited_roles,
                                    &mut work,
                                    clos_fn,
                                    p0,
                                    role,
                                    next_stack,
                                );
                            }
                            HostIntrinsic::CallbackScoped
                            | HostIntrinsic::CallbackScopedMut
                            | HostIntrinsic::CallbackScopedOnce
                                if args.len() == 2 =>
                            {
                                let Some(f_fn) = resolve_closure_fn_name(
                                    func.values[args[0]].ty,
                                    interns,
                                    items,
                                ) else {
                                    return;
                                };
                                let Some(s_fn) = resolve_closure_fn_name(
                                    func.values[args[1]].ty,
                                    interns,
                                    items,
                                ) else {
                                    return;
                                };
                                let (Some(Ok(ff)), Some(Ok(sf))) =
                                    (funcs.get(&f_fn), funcs.get(&s_fn))
                                else {
                                    return;
                                };
                                let Some(next_stack) = stacks.push(
                                    stack,
                                    CallFrame {
                                        caller_fn: fname.clone(),
                                        call_bi: bi,
                                        call_oi: oi,
                                        call_res: op.result,
                                    },
                                ) else {
                                    return;
                                };
                                let f_a0_idx = usize::from(!types.is_zst(func.values[args[0]].ty));
                                let s_a0_idx = usize::from(!types.is_zst(func.values[args[1]].ty));
                                if args[0] == val {
                                    let Some(&fp0) = ff.params().first() else {
                                        return;
                                    };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        f_fn.clone(),
                                        fp0,
                                        role,
                                        next_stack,
                                    );
                                }
                                if args[1] == val {
                                    let Some(&sp0) = sf.params().first() else {
                                        return;
                                    };
                                    push_state(
                                        &mut visited,
                                        &mut visited_roles,
                                        &mut work,
                                        s_fn.clone(),
                                        sp0,
                                        role,
                                        next_stack,
                                    );
                                    if let CacheObjRole::MapProp(pid, _) = role {
                                        if let Some(&fp1) = ff.params().get(f_a0_idx) {
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                f_fn,
                                                fp1,
                                                CacheObjRole::MapBoxed(
                                                    pid,
                                                    SmallFieldPath::empty(),
                                                ),
                                                next_stack,
                                            );
                                        }
                                    }
                                    if let Some(&sp1) = sf.params().get(s_a0_idx) {
                                        verified_scoped_cbs.insert((s_fn, sp1));
                                    }
                                }
                            }
                            _ => return,
                        }
                        continue;
                    }
                    if semantic.is_host() {
                        match role {
                            CacheObjRole::ArrProp(_, p)
                                if p.is_empty()
                                    && args.as_slice() == [val]
                                    && is_js_arg_prop_get(op, interns, "length") => {}
                            CacheObjRole::MapProp(pid, p)
                                if p.is_empty() && args.first() == Some(&val) =>
                            {
                                if is_js_arg_prop_get(op, interns, "size") {
                                    continue;
                                }
                                let Some(mname) = js_arg_method_name(op, interns) else {
                                    return;
                                };
                                match mname.as_str() {
                                    "clear" | "delete" | "has" | "set" => {}
                                    "get" => {
                                        if let Some(res) = op.result {
                                            push_state(
                                                &mut visited,
                                                &mut visited_roles,
                                                &mut work,
                                                fname.clone(),
                                                res,
                                                CacheObjRole::MapBoxed(
                                                    pid,
                                                    SmallFieldPath::empty(),
                                                ),
                                                stack,
                                            );
                                        }
                                    }
                                    "forEach" if args.len() == 2 => {
                                        let cb_v = unwrap_trivial_value(
                                            func,
                                            interns,
                                            defs_ref,
                                            args[1],
                                            |u| verified_scoped_cbs.contains(&(fname.clone(), u)),
                                        );
                                        if !verified_scoped_cbs.contains(&(fname.clone(), cb_v)) {
                                            return;
                                        }
                                    }
                                    _ => return,
                                }
                            }
                            _ => return,
                        }
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        return;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let Some(Ok(cf)) = funcs.get(&cname) else {
                        return;
                    };
                    if is_empty_noop_fn(cf) {
                        continue;
                    }
                    let Some(next_stack) = stacks.push(
                        stack,
                        CallFrame {
                            caller_fn: fname.clone(),
                            call_bi: bi,
                            call_oi: oi,
                            call_res: op.result,
                        },
                    ) else {
                        return;
                    };
                    local_call_sites.insert((fname.clone(), bi, oi));
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = cf.params().get(pos) else {
                                return;
                            };
                            push_state(
                                &mut visited,
                                &mut visited_roles,
                                &mut work,
                                cname.clone(),
                                param,
                                role,
                                next_stack,
                            );
                        }
                    }
                    // Propagate `verified_scoped_cbs` through direct calls (e.g., `scope_slot`
                    // adapter wrapping `raw` in `JsFn(raw)` before calling `scope`).
                    for (pos, &arg) in args.iter().enumerate() {
                        let unwrapped = unwrap_trivial_value(func, interns, defs_ref, arg, |u| {
                            verified_scoped_cbs.contains(&(fname.clone(), u))
                        });
                        if verified_scoped_cbs.contains(&(fname.clone(), unwrapped)) {
                            if let Some(&param) = cf.params().get(pos) {
                                verified_scoped_cbs.insert((cname.clone(), param));
                            }
                        }
                    }
                }
                _ => return,
            }
        }
    }

    // Verify all deferred `Map` property & cell-store obligations against the complete fixpoint.
    for (f, obj_v) in pending_map_prop_sets {
        if !visited_roles.contains(&(f, obj_v, CacheObjRole::Obj(SmallFieldPath::empty()))) {
            return;
        }
    }
    for (f, ptr_v, pid) in pending_map_cell_ptrs {
        if !visited_roles.contains(&(
            f,
            ptr_v,
            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
        )) {
            return;
        }
    }
    for (f, val_v, pid) in pending_map_cell_vals {
        if !visited_roles.contains(&(
            f,
            val_v,
            CacheObjRole::MapProp(pid, SmallFieldPath::empty()),
        )) {
            return;
        }
    }

    // Slot passed fail-closed non-escape verification: install all storage sites, call sites, and
    // retrieved entry values into `index`.
    for (f, v, pid) in local_arr_stores {
        index
            .array_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (f, v, pid) in local_map_stores {
        index
            .map_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (f, v, pid) in local_boxed_stores {
        index
            .boxed_entry_stores
            .entry((f, v))
            .or_default()
            .insert((kc_slot, pid));
    }
    for (pid, rf, rv) in local_retrieved {
        index
            .retrieved_entries
            .entry((kc_slot, pid))
            .or_default()
            .insert((rf, rv));
    }
    for site in local_call_sites {
        index
            .call_site_kc_slots
            .entry(site)
            .or_default()
            .insert(kc_slot);
    }
}

/// Recognizes a lazy-init `KeyedCache::from_slot(cache, slot) -> KeyedCache` helper that reads
/// `cache[slot]`, lazily initializes it with a fresh `ObjLit` cache container on sentinel, and
/// returns the container without escaping `cache` or the container.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed audit of lazy-init KeyedCache::from_slot helper"
)]
fn detect_private_cache_from_slot(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    cf: &Func,
    ci: &Interns,
) -> Option<BTreeMap<String, CacheInitPropKind>> {
    if cf.params().len() != 2 {
        return None;
    }
    let types = &ci.types;
    let du = build_defs_and_uses(cf);
    let collect_param_aliases = |seed: ValueId| -> BTreeSet<ValueId> {
        let mut set = BTreeSet::from([seed]);
        let mut q = vec![seed];
        while let Some(v) = q.pop() {
            if set.len() > 32 {
                break;
            }
            for &(bi, oi) in &du.uses[v] {
                let Some(op) = cf.blocks[bi].op(oi) else {
                    continue;
                };
                let Some(res) = op.result else { continue };
                let inherits = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => *s == v,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                        v: s,
                        ..
                    } => *s == v,
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        path,
                        ..
                    } => *s == v && is_single_field_proj_path(types, cf.values[*s].ty, path),
                    OpKind::Aggregate { fields, .. } => {
                        single_non_zst_field(types, cf.values[res].ty)
                            .and_then(|(f, _)| fields.get(f as usize))
                            .is_some_and(|&fv| fv == v)
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        *base == v
                            && single_non_zst_field(types, cf.values[*base].ty)
                                .is_some_and(|(f, _)| f == *field)
                    }
                    OpKind::Call { args, .. } => {
                        matches!(
                            call_host_intrinsic(op, ci),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) && args.as_slice() == [v]
                    }
                    _ => false,
                };
                if inherits && set.insert(res) {
                    q.push(res);
                }
            }
        }
        set
    };

    let cache_aliases = collect_param_aliases(cf.params()[0]);
    let slot_aliases = collect_param_aliases(cf.params()[1]);
    let mut schema: Option<BTreeMap<String, CacheInitPropKind>> = None;
    let mut obj_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut obj_q: Vec<ValueId> = Vec::new();

    for &ca in &cache_aliases {
        if du.term_uses[ca] {
            return None;
        }
        for &(bi, oi) in &du.uses[ca] {
            let op = cf.blocks[bi].op(oi)?;
            if op.result.is_some_and(|r| cache_aliases.contains(&r)) {
                continue;
            }
            match &op.kind {
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::SlotGet)
                        if args.len() == 2 && args[0] == ca && slot_aliases.contains(&args[1]) =>
                    {
                        let res = op.result?;
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[0] == ca
                            && slot_aliases.contains(&args[1])
                            && args[2] != ca =>
                    {
                        let s = collect_cache_obj_prop_schema(
                            table, funcs, cf, ci, &du.defs, args[2], true,
                        )?;
                        if !s.values().any(|k| matches!(k, CacheInitPropKind::Arr)) {
                            return None;
                        }
                        if let Some(prev) = &schema {
                            if prev != &s {
                                return None;
                            }
                        } else {
                            schema = Some(s);
                        }
                        if obj_vals.insert(args[2]) {
                            obj_q.push(args[2]);
                        }
                        // Also seed the pre-projection wrapper (e.g., `fresh: KeyedCache` whose
                        // `.0` field was passed to `SlotSet`, and which `from_slot` returns).
                        let mut back = args[2];
                        for _ in 0..12 {
                            let Some((dbi, doi)) = du.defs[back] else {
                                let Some(arg) = unique_block_param_arg(cf, back) else {
                                    break;
                                };
                                if obj_vals.insert(arg) {
                                    obj_q.push(arg);
                                }
                                back = arg;
                                continue;
                            };
                            let Some(dop) = cf.blocks[dbi].op(doi) else {
                                break;
                            };
                            let prev = match &dop.kind {
                                OpKind::Copy(s) | OpKind::Move(s) => Some(*s),
                                OpKind::Field {
                                    base,
                                    variant: None,
                                    field,
                                } if single_non_zst_field(types, cf.values[*base].ty)
                                    .is_some_and(|(f, _)| f == *field) =>
                                {
                                    Some(*base)
                                }
                                OpKind::Aggregate { fields, .. } => {
                                    single_non_zst_field(types, cf.values[back].ty)
                                        .and_then(|(f, _)| fields.get(f as usize).copied())
                                }
                                OpKind::Call { args: cargs, .. }
                                    if matches!(
                                        call_host_intrinsic(dop, ci),
                                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                                    ) && cargs.len() == 1 =>
                                {
                                    Some(cargs[0])
                                }
                                _ => None,
                            };
                            let Some(p) = prev else { break };
                            if obj_vals.insert(p) {
                                obj_q.push(p);
                            }
                            back = p;
                        }
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }
    let schema = schema?;

    while let Some(v) = obj_q.pop() {
        if obj_vals.len() > 64 {
            return None;
        }
        if du.term_uses[v] {
            for blk in &cf.blocks {
                match &blk.term {
                    RTerm::Return(Some(_)) => {}
                    RTerm::Throw(Some(rv)) if *rv == v => return None,
                    RTerm::Switch { scrut, .. } if *scrut == v => return None,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = cf.blocks[t.block].params.get(pos) {
                                if obj_vals.insert(param) {
                                    obj_q.push(param);
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let op = cf.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == v => {
                    let res = op.result?;
                    if obj_vals.insert(res) {
                        obj_q.push(res);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let res = op.result?;
                    if single_non_zst_field(types, cf.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return None;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let res = op.result?;
                    if single_non_zst_field(types, cf.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    } else {
                        return None;
                    }
                }
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, ci) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [v] => {
                        let res = op.result?;
                        if obj_vals.insert(res) {
                            obj_q.push(res);
                        }
                    }
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && cache_aliases.contains(&args[0])
                            && slot_aliases.contains(&args[1])
                            && args[2] == v => {}
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if !obj_vals.contains(&rv) {
                return None;
            }
        }
    }
    saw_ret.then_some(schema)
}

/// Discovers `KeyedCache` slots belonging to `owner_fn`'s `c(N)` that are lazily initialized via
/// a nested closure or helper (e.g. `KeyedCache::from_slot(&__mires_cache, slot)` inside
/// `items.with(|list| ...)`), and indexes them into `private_caches` using the same fail-closed
/// `analyze_private_cache_seeds` audit.
#[expect(
    clippy::too_many_lines,
    reason = "bounded interprocedural discovery of nested c(N)-owned KeyedCache::from_slot sites"
)]
fn discover_indirect_private_caches(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    direct_kc_slots: &BTreeSet<usize>,
    private_caches: &mut PrivateCacheIndex,
) {
    let mut du_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut visited: BTreeSet<(JsName, ValueId, SmallFieldPath)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, SmallFieldPath)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, SmallFieldPath)> = Vec::new();
    type CacheObjSchema = BTreeMap<String, CacheInitPropKind>;
    let mut found: BTreeMap<usize, (CacheObjSchema, Vec<(JsName, ValueId)>)> = BTreeMap::new();
    let mut invalid_slots: BTreeSet<usize> = BTreeSet::new();

    for &av in owner_cache_aliases {
        let st = (owner_fn.clone(), av, SmallFieldPath::empty());
        if visited.insert(st.clone()) {
            work.push(st);
        }
    }

    let push = |visited: &mut BTreeSet<(JsName, ValueId, SmallFieldPath)>,
                work: &mut Vec<(JsName, ValueId, SmallFieldPath)>,
                f: JsName,
                v: ValueId,
                p: SmallFieldPath| {
        let st = (f, v, p);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    while let Some((fname, val, path)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES {
            break;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let types = &interns.types;
        if !du_cache.contains_key(&fname) {
            du_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let uses_copy = du_cache[&fname].uses[val].clone();
        let has_term_use = du_cache[&fname].term_uses[val];

        if has_term_use {
            for blk in &func.blocks {
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                push(&mut visited, &mut work, fname.clone(), param, path);
                            }
                        }
                    }
                });
            }
        }

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == val => {
                    if let Some(res) = op.result {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == val => {
                    if let Some(res) = op.result {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    }
                }
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, path)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == *cell => {
                                    if let Some(res) = cop.result {
                                        push(&mut visited, &mut work, fname.clone(), res, path);
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { continue };
                                    if proj.is_empty() {
                                        push(&mut visited, &mut work, fname.clone(), res, path);
                                    } else if let ProjStepResult::Matched(np) =
                                        step_field_path_proj(types, func.cells[*c].ty, proj, path)
                                    {
                                        push(&mut visited, &mut work, fname.clone(), res, np);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { continue };
                    if proj.is_empty() {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    } else if let ProjStepResult::Matched(np) =
                        step_field_path_proj(types, func.values[*v].ty, proj, path)
                    {
                        push(&mut visited, &mut work, fname.clone(), res, np);
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { continue };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push(&mut visited, &mut work, fname.clone(), res, path);
                        }
                    } else if let Some((popped, exp)) = path.pop() {
                        if exp == *field {
                            push(&mut visited, &mut work, fname.clone(), res, popped);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { continue };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        push(&mut visited, &mut work, fname.clone(), res, path);
                    } else {
                        for (fi, &fv) in fields.iter().enumerate() {
                            if fv == val {
                                if let Some(np) = path.push(fi as u32) {
                                    push(&mut visited, &mut work, fname.clone(), res, np);
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if path.is_empty() && args.as_slice() == [val] =>
                            {
                                if let Some(res) = op.result {
                                    push(&mut visited, &mut work, fname.clone(), res, path);
                                }
                            }
                            HostIntrinsic::BoxRef
                                if args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && !path.is_empty() =>
                            {
                                if let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                {
                                    if let Some(Ok(cf)) = funcs.get(&clos_fn) {
                                        if let Some(&p0) = cf.params().first() {
                                            push(&mut visited, &mut work, clos_fn, p0, path);
                                        }
                                    }
                                }
                            }
                            HostIntrinsic::SlotSet
                                if path.is_empty()
                                    && fname != *owner_fn
                                    && args.len() == 3
                                    && args[0] == val
                                    && args[2] != val =>
                            {
                                let defs_ref = &du_cache[&fname].defs;
                                if let Some(kc_slot) = const_u32_val(func, types, defs_ref, args[1])
                                {
                                    if !direct_kc_slots.contains(&kc_slot) {
                                        if let Some(s) = collect_cache_obj_prop_schema(
                                            table, funcs, func, interns, defs_ref, args[2], true,
                                        ) {
                                            match found.get_mut(&kc_slot) {
                                                Some((prev_s, seeds)) => {
                                                    if prev_s != &s {
                                                        invalid_slots.insert(kc_slot);
                                                    } else {
                                                        seeds.push((fname.clone(), args[2]));
                                                    }
                                                }
                                                None => {
                                                    found.insert(
                                                        kc_slot,
                                                        (s, vec![(fname.clone(), args[2])]),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    if !matches!(semantic, CallSemantic::Ordinary) {
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        continue;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        continue;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let (Some(Ok(cf)), Some(ci)) = (
                        funcs.get(&cname),
                        table.get(&cname).and_then(|it| it.jir.interns()),
                    ) else {
                        continue;
                    };
                    if path.is_empty() && args.len() == 2 && args[0] == val {
                        let defs_ref = &du_cache[&fname].defs;
                        if let Some(kc_slot) = const_u32_val(func, types, defs_ref, args[1]) {
                            if !direct_kc_slots.contains(&kc_slot) {
                                if let (Some(res), Some(s)) = (
                                    op.result,
                                    detect_private_cache_from_slot(table, funcs, cf, ci),
                                ) {
                                    match found.get_mut(&kc_slot) {
                                        Some((prev_s, seeds)) => {
                                            if prev_s != &s {
                                                invalid_slots.insert(kc_slot);
                                            } else {
                                                seeds.push((fname.clone(), res));
                                            }
                                        }
                                        None => {
                                            found.insert(kc_slot, (s, vec![(fname.clone(), res)]));
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = cf.params().get(pos) {
                                push(&mut visited, &mut work, cname.clone(), param, path);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for (kc_slot, (schema, seeds)) in found {
        if invalid_slots.contains(&kc_slot) {
            continue;
        }
        analyze_private_cache_seeds(
            table,
            funcs,
            items,
            owner_fn,
            owner_cache_aliases,
            kc_slot,
            schema,
            &seeds,
            private_caches,
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum CallbackTrack {
    /// Tracking the callback handle itself (`path.is_empty()`), or packed inside a Rust `Aggregate`
    /// (struct, props, tuple, `Option::Some`, `Closure` env) at `path`.
    Direct(SmallFieldPath),
    /// Tracking a JS array literal (`entry_arr`) storing the callback handle ONLY at constant
    /// element index `idx`.
    ArrSlot(usize),
    /// Tracking a JS event-handler `JsFn` (created by `Callback0..4 | CallbackMut | CallbackOnce |
    /// CallbackDisposable`) or a JSX props object/array wrapping it: safe once it reaches JSX
    /// element creation (`jsx`/`jsxs`/`createElement` or React 19 direct element `ObjLit`) or a
    /// verified private cache slot.
    EventJsVal,
}

fn is_retrieved_sub_cache_slot(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    private_caches: &PrivateCacheIndex,
    fname: &JsName,
    v: ValueId,
) -> bool {
    let types = &interns.types;
    let u = unwrap_trivial_value(func, interns, defs, v, |_| false);
    let Some((bi, oi)) = defs[u] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if call_host_intrinsic(op, interns) != Some(HostIntrinsic::SlotGet) || args.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, args[1]).is_none() {
        return false;
    }
    // `subs = SlotGet(prev_entry, 1)` where `(fname, prev_entry)` is in `private_caches.retrieved_entries`.
    let subs_u = unwrap_trivial_value(func, interns, defs, args[0], |_| false);
    let Some((sbi, soi)) = defs[subs_u] else {
        return false;
    };
    let Some(sop) = func.blocks[sbi].op(soi) else {
        return false;
    };
    let OpKind::Call { args: sargs, .. } = &sop.kind else {
        return false;
    };
    if call_host_intrinsic(sop, interns) != Some(HostIntrinsic::SlotGet) || sargs.len() != 2 {
        return false;
    }
    if const_u32_val(func, types, defs, sargs[1]) != Some(1) {
        return false;
    }
    let prev_u = unwrap_trivial_value(func, interns, defs, sargs[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(fname.clone(), cand)))
    });
    private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(fname.clone(), prev_u)))
}

/// Recognizes an uninlined `KeyedCache::entry_inner_cache(prev_entry, sub_idx, size) -> MemoCache`
/// helper call whose `prev_entry` is a verified retrieved entry from `private_caches` and whose
/// body returns ONLY `prev_entry[1][sub_idx]` or a freshly allocated detached `new Array(size)`.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed interprocedural audit of KeyedCache::entry_inner_cache helper calls"
)]
fn is_entry_inner_cache_helper_call(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    caller_f: &Func,
    caller_interns: &Interns,
    caller_defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    private_caches: &PrivateCacheIndex,
    caller_fn: &JsName,
    v: ValueId,
) -> bool {
    let u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, v, |_| false);
    let Some((bi, oi)) = caller_defs[u] else {
        return false;
    };
    let Some(op) = caller_f.blocks[bi].op(oi) else {
        return false;
    };
    let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return false;
    };
    if args.len() != 3
        || const_u32_val(caller_f, &caller_interns.types, caller_defs, args[1]).is_none()
    {
        return false;
    }
    let prev_u = unwrap_trivial_value(caller_f, caller_interns, caller_defs, args[0], |cand| {
        private_caches
            .retrieved_entries
            .values()
            .any(|set| set.contains(&(caller_fn.clone(), cand)))
    });
    if !private_caches
        .retrieved_entries
        .values()
        .any(|set| set.contains(&(caller_fn.clone(), prev_u)))
    {
        return false;
    }
    let Some(cs) = caller_interns.str(*link_name) else {
        return false;
    };
    let cname = JsName::new(cs.to_owned());
    let (Some(Ok(cf)), Some(ci)) = (
        funcs.get(&cname),
        table.get(&cname).and_then(|it| it.jir.interns()),
    ) else {
        return false;
    };
    if cf.params().len() != 3 {
        return false;
    }
    let types = &ci.types;
    let du = build_defs_and_uses(cf);
    let p0 = cf.params()[0];
    let p1 = cf.params()[1];

    // Verify no side-effecting / escaping ops exist in the helper body.
    for blk in &cf.blocks {
        for cop in blk.all_ops() {
            match &cop.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. }
                | OpKind::Cast { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::Deref(_)
                | OpKind::Discriminant(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. } => {}
                OpKind::Drop { glue, .. } if is_noop_drop_glue(glue, funcs, ci) => {}
                OpKind::Call {
                    callee,
                    args: cargs,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(cop, ci) {
                        if !matches!(
                            intr,
                            HostIntrinsic::SlotGet
                                | HostIntrinsic::Erase
                                | HostIntrinsic::Read
                                | HostIntrinsic::IsUndefined
                                | HostIntrinsic::IsNull
                                | HostIntrinsic::StrictEq
                                | HostIntrinsic::Once
                                | HostIntrinsic::ArrLit
                                | HostIntrinsic::Undefined
                                | HostIntrinsic::Null
                        ) {
                            return false;
                        }
                    } else if is_new_js_global_call(cop, ci, "Array")
                        || js_arg_method_name(cop, ci).as_deref() == Some("fill")
                    {
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && cargs.iter().all(|&a| types.is_zst(cf.values[a].ty))
                    {
                        // Allow zero-arg/ZST-arg sentinel helper calls (`memo_sentinel()`).
                        if !matches!(callee, RCallee::Direct { .. }) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }

    // Collect every value that is `SlotGet(SlotGet(p0, 1), p1)`.
    let is_p0 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p0) == p0;
    let is_p1 = |val: ValueId| unwrap_trivial_value(cf, ci, &du.defs, val, |x| x == p1) == p1;
    let is_subs_slot = |val: ValueId| -> bool {
        let su = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((sbi, soi)) = du.defs[su] else {
            return false;
        };
        let Some(sop) = cf.blocks[sbi].op(soi) else {
            return false;
        };
        let OpKind::Call { args: sargs, .. } = &sop.kind else {
            return false;
        };
        call_host_intrinsic(sop, ci) == Some(HostIntrinsic::SlotGet)
            && sargs.len() == 2
            && is_p0(sargs[0])
            && const_u32_val(cf, types, &du.defs, sargs[1]) == Some(1)
    };
    let is_existing_inner = |val: ValueId| -> bool {
        let eu = unwrap_trivial_value(cf, ci, &du.defs, val, |_| false);
        let Some((ebi, eoi)) = du.defs[eu] else {
            return false;
        };
        let Some(eop) = cf.blocks[ebi].op(eoi) else {
            return false;
        };
        let OpKind::Call { args: eargs, .. } = &eop.kind else {
            return false;
        };
        call_host_intrinsic(eop, ci) == Some(HostIntrinsic::SlotGet)
            && eargs.len() == 2
            && is_subs_slot(eargs[0])
            && is_p1(eargs[1])
    };

    // Walk backwards from every `Return(Some(rv))` through trivial ops & block params, proving
    // every root is either `existing_inner` (`p0[1][p1]`) or `is_fresh_detached_array_val`.
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut saw_ret = false;
    for blk in &cf.blocks {
        if let RTerm::Return(Some(rv)) = blk.term {
            saw_ret = true;
            if visited.insert(rv) {
                work.push(rv);
            }
        }
    }
    if !saw_ret {
        return false;
    }
    while let Some(cur) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let ucur = unwrap_trivial_value(cf, ci, &du.defs, cur, |_| false);
        if is_fresh_detached_array_val(cf, ci, &du.defs, ucur) || is_existing_inner(ucur) {
            continue;
        }
        // Check if `ucur` is a block parameter: follow all incoming edge args.
        let mut found_bp = false;
        for (bbi, bblk) in cf.blocks.iter_enumerated() {
            if let Some(pos) = bblk.params.iter().position(|&p| p == ucur) {
                found_bp = true;
                if bbi == RBlockId(0) {
                    return false;
                }
                let mut any_edge = false;
                for pblk in &cf.blocks {
                    pblk.term.for_each_target(|t| {
                        if t.block == bbi {
                            if let Some(&arg) = t.args.get(pos) {
                                any_edge = true;
                                if visited.insert(arg) {
                                    work.push(arg);
                                }
                            }
                        }
                    });
                }
                if !any_edge {
                    return false;
                }
                break;
            }
        }
        if !found_bp {
            return false;
        }
    }
    true
}

#[expect(
    clippy::too_many_lines,
    reason = "bidirectional local alias and cell provenance walk for detached MemoCache slot arrays"
)]
fn collect_local_slot_array_aliases(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    seed: ValueId,
) -> Option<(BTreeSet<ValueId>, BTreeSet<usize>, BTreeSet<ValueId>)> {
    let types = &interns.types;
    let mut aliases: BTreeSet<ValueId> = BTreeSet::from([seed]);
    let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut q: Vec<ValueId> = vec![seed];
    let mut param_roots: BTreeSet<usize> = BTreeSet::new();
    let mut non_param_roots: BTreeSet<ValueId> = BTreeSet::new();

    while let Some(v) = q.pop() {
        if aliases.len() > 64 {
            return None;
        }
        // Walk backwards to discover every source feeding `v`.
        if let Some((bi, oi)) = du.defs[v] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } => {
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if let Some((f, _)) = single_non_zst_field(types, func.values[v].ty) {
                        if let Some(&inner) = fields.get(f as usize) {
                            if aliases.insert(inner) {
                                q.push(inner);
                            }
                        } else {
                            return None;
                        }
                    } else {
                        non_param_roots.insert(v);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if aliases.insert(*base) {
                            q.push(*base);
                        }
                    } else {
                        non_param_roots.insert(v);
                    }
                }
                OpKind::CellLoad(c) => {
                    let sv = unique_cell_store_val(func, *c)?;
                    if aliases.insert(sv) {
                        q.push(sv);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                    let sv = unique_cell_store_val(func, *c)?;
                    if aliases.insert(sv) {
                        q.push(sv);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    ..
                } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                    if aliases.insert(*s) {
                        q.push(*s);
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1 =>
                {
                    if aliases.insert(args[0]) {
                        q.push(args[0]);
                    }
                }
                _ => {
                    non_param_roots.insert(v);
                }
            }
        } else if let Some(pos) = func.params().iter().position(|&p| p == v) {
            param_roots.insert(pos);
        } else {
            // Non-entry block param: pull in every predecessor edge argument.
            let mut found_bp = false;
            for (bi, blk) in func.blocks.iter_enumerated() {
                if let Some(pidx) = blk.params.iter().position(|&p| p == v) {
                    found_bp = true;
                    for pred in &func.blocks {
                        pred.term.for_each_target(|t| {
                            if t.block == bi {
                                if let Some(&arg) = t.args.get(pidx) {
                                    if aliases.insert(arg) {
                                        q.push(arg);
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !found_bp {
                return None;
            }
        }

        // Walk forwards through trivial aliases and block-param edges.
        if du.term_uses[v] {
            for blk in &func.blocks {
                blk.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                if aliases.insert(param) {
                                    q.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                continue;
            };
            match &op.kind {
                OpKind::CellStore { cell, v: value } if *value == v => {
                    if !visited_cells.insert(*cell) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellLoad(c) if *c == *cell => {
                                    if let Some(res) = cop.result {
                                        if aliases.insert(res) {
                                            q.push(res);
                                        }
                                    }
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path,
                                    ..
                                } if *c == *cell
                                    && is_single_field_proj_path(
                                        types,
                                        func.cells[*c].ty,
                                        path,
                                    ) =>
                                {
                                    if let Some(res) = cop.result {
                                        if aliases.insert(res) {
                                            q.push(res);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) if *s == v => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == v => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(s),
                    path,
                    ..
                } if *s == v && is_single_field_proj_path(types, func.values[*s].ty, path) => {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    if let Some(res) = op.result {
                        if single_non_zst_field(types, func.values[res].ty)
                            .is_some_and(|(f, _)| fields.get(f as usize) == Some(&v))
                            && aliases.insert(res)
                        {
                            q.push(res);
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    if let Some(res) = op.result {
                        if single_non_zst_field(types, func.values[*base].ty)
                            .is_some_and(|(f, _)| f == *field)
                            && aliases.insert(res)
                        {
                            q.push(res);
                        }
                    }
                }
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.as_slice() == [v] =>
                {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            q.push(res);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Some((aliases, param_roots, non_param_roots))
}

fn verify_entry_stored_only_in_private_cache(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func_cache: &mut BTreeMap<JsName, DefsAndUses>,
    private_caches: &PrivateCacheIndex,
    start_fn: &JsName,
    entry_val: ValueId,
) -> bool {
    let mut visited: BTreeSet<(JsName, ValueId)> = BTreeSet::from([(start_fn.clone(), entry_val)]);
    let mut work: Vec<(JsName, ValueId)> = vec![(start_fn.clone(), entry_val)];
    while let Some((fname, val)) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !func_cache.contains_key(&fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let du = &func_cache[&fname];
        if du.term_uses[val] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut ok = true;
                blk.term.for_each_target(|t| {
                    for (pos, &arg) in t.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[t.block].params.get(pos) {
                                if visited.insert((fname.clone(), param)) {
                                    work.push((fname.clone(), param));
                                }
                            } else {
                                ok = false;
                            }
                        }
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
        let uses_copy: Vec<(RBlockId, usize)> = du.uses[val].clone();
        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    if visited.insert((fname.clone(), res)) {
                        work.push((fname.clone(), res));
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[res].ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if single_non_zst_field(types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field)
                    {
                        if visited.insert((fname.clone(), res)) {
                            work.push((fname.clone(), res));
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] =>
                            {
                                let Some(res) = op.result else { return false };
                                if visited.insert((fname.clone(), res)) {
                                    work.push((fname.clone(), res));
                                }
                            }
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == val => {
                                let ok = private_caches
                                    .array_stores
                                    .contains_key(&(fname.clone(), args[0]))
                                    || (private_caches
                                        .boxed_entry_stores
                                        .contains_key(&(fname.clone(), args[0]))
                                        && const_u32_val(
                                            func,
                                            types,
                                            &func_cache[&fname].defs,
                                            args[1],
                                        ) == Some(1));
                                if !ok {
                                    return false;
                                }
                            }
                            HostIntrinsic::ArrLit
                                if args.len() == 2 && args[1] == val && args[0] != val =>
                            {
                                let Some(res) = op.result else { return false };
                                let du_now = &func_cache[&fname];
                                if du_now.term_uses[res] || du_now.uses[res].is_empty() {
                                    return false;
                                }
                                let ok = du_now.uses[res].iter().all(|&(mbi, moi)| {
                                    func.blocks[mbi].op(moi).is_some_and(|mop| {
                                        let OpKind::Call { args: margs, .. } = &mop.kind else {
                                            return false;
                                        };
                                        margs.len() == 3
                                            && margs[2] == res
                                            && js_arg_method_name(mop, interns).as_deref()
                                                == Some("set")
                                            && private_caches
                                                .map_stores
                                                .contains_key(&(fname.clone(), margs[0]))
                                    })
                                });
                                if !ok {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                        continue;
                    }
                    if semantic.is_host() {
                        return false;
                    }
                    if !private_caches
                        .call_site_kc_slots
                        .contains_key(&(fname.clone(), bi, oi))
                    {
                        return false;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(cs) = interns.str(*link_name) else {
                        return false;
                    };
                    let cname = JsName::new(cs.to_owned());
                    let Some(Ok(cf)) = funcs.get(&cname) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&param) = cf.params().get(pos) else {
                                return false;
                            };
                            if visited.insert((cname.clone(), param)) {
                                work.push((cname.clone(), param));
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

type InnerSlotGets = BTreeMap<usize, Vec<(JsName, ValueId)>>;
type InnerCacheMemo = BTreeMap<(JsName, ValueId, u32), Option<InnerSlotGets>>;

/// Fail-closed audit proving that a JS slot-array `arr_val` used in `fname` (such as a flattened
/// component's per-key detached `MemoCache` stored inside `owner_fn`'s `KeyedCache` `entry[1]`)
/// never escapes, is only read inside `fname`, and returns every `(fname, SlotGet_result)` per
/// constant slot index.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "fail-closed provenance and non-escape audit over detached per-key MemoCache slot arrays"
)]
fn audit_private_inner_slot_array(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    func_cache: &mut BTreeMap<JsName, DefsAndUses>,
    private_caches: &PrivateCacheIndex,
    stacks: &CallStackPool,
    stack: u32,
    fname: &JsName,
    arr_val: ValueId,
    memo: &mut InnerCacheMemo,
) -> Option<InnerSlotGets> {
    let key = (fname.clone(), arr_val, stack);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    // Insert `None` eagerly to prevent cycles.
    memo.insert(key.clone(), None);

    let (Some(Ok(func)), Some(interns)) = (
        funcs.get(fname),
        table.get(fname).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let types = &interns.types;
    if !func_cache.contains_key(fname) {
        func_cache.insert(fname.clone(), build_defs_and_uses(func));
    }
    let (aliases, param_roots, non_param_roots) = {
        let du = &func_cache[fname];
        collect_local_slot_array_aliases(func, interns, du, arr_val)?
    };
    {
        let du = &func_cache[fname];
        for &r in &non_param_roots {
            if !is_fresh_detached_array_val(func, interns, &du.defs, r)
                && !is_retrieved_sub_cache_slot(func, interns, &du.defs, private_caches, fname, r)
                && !is_entry_inner_cache_helper_call(
                    table,
                    funcs,
                    func,
                    interns,
                    &du.defs,
                    private_caches,
                    fname,
                    r,
                )
            {
                return None;
            }
        }
    }

    // Verify every forward use of every alias in `fname` is strictly private slot access or alias
    // forwarding, and collect all `SlotGet(a, const_idx)` results.
    let mut slot_gets: BTreeMap<usize, Vec<(JsName, ValueId)>> = BTreeMap::new();
    let du = &func_cache[fname];
    for &a in &aliases {
        if du.term_uses[a] {
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == a => return None,
                    RTerm::Switch { scrut, .. } if *scrut == a => return None,
                    _ => {}
                }
            }
        }
        for &(bi, oi) in &du.uses[a] {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Deref(_) | OpKind::CellStore { .. } => {
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    ..
                } => {}
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    if !is_single_field_proj_path(types, func.values[a].ty, path) {
                        return None;
                    }
                }
                OpKind::Aggregate { .. } | OpKind::Field { .. } => {
                    if !op.result.is_some_and(|r| aliases.contains(&r)) {
                        return None;
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return None;
                    }
                }
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.as_slice() == [a] => {}
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == a => {
                        let idx = const_u32_val(func, types, &du.defs, args[1])?;
                        if let Some(res) = op.result {
                            slot_gets.entry(idx).or_default().push((fname.clone(), res));
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3 && args[0] == a && args[2] != a =>
                    {
                        const_u32_val(func, types, &du.defs, args[1])?;
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    // For every parameter root of `fname`, verify at the caller frame (`stacks.top(stack)`) that
    // the argument is a fresh detached cache array or retrieved from `KeyedCache` `entry[1]`, and
    // is ONLY passed to `fname` at `param_pos` or saved back into `KeyedCache` `entry[1]`.
    if !param_roots.is_empty() {
        let frame = stacks.top(stack)?.clone();
        let (Some(Ok(caller_f)), Some(caller_interns)) = (
            funcs.get(&frame.caller_fn),
            table.get(&frame.caller_fn).and_then(|it| it.jir.interns()),
        ) else {
            return None;
        };
        let caller_types = &caller_interns.types;
        if !func_cache.contains_key(&frame.caller_fn) {
            func_cache.insert(frame.caller_fn.clone(), build_defs_and_uses(caller_f));
        }
        let call_op = caller_f.blocks[frame.call_bi].op(frame.call_oi)?;
        let OpKind::Call {
            args: call_args, ..
        } = &call_op.kind
        else {
            return None;
        };

        for param_pos in param_roots {
            let &arg_val = call_args.get(param_pos)?;
            let (c_aliases, c_param_roots, c_non_param_roots) = {
                let cdu = &func_cache[&frame.caller_fn];
                collect_local_slot_array_aliases(caller_f, caller_interns, cdu, arg_val)?
            };
            if !c_param_roots.is_empty() {
                return None;
            }
            let mut entries_to_verify: Vec<ValueId> = Vec::new();
            {
                let cdu = &func_cache[&frame.caller_fn];
                for &r in &c_non_param_roots {
                    if !is_fresh_detached_array_val(caller_f, caller_interns, &cdu.defs, r)
                        && !is_retrieved_sub_cache_slot(
                            caller_f,
                            caller_interns,
                            &cdu.defs,
                            private_caches,
                            &frame.caller_fn,
                            r,
                        )
                        && !is_entry_inner_cache_helper_call(
                            table,
                            funcs,
                            caller_f,
                            caller_interns,
                            &cdu.defs,
                            private_caches,
                            &frame.caller_fn,
                            r,
                        )
                    {
                        return None;
                    }
                }
                for &ca in &c_aliases {
                    if cdu.term_uses[ca] {
                        for blk in &caller_f.blocks {
                            match &blk.term {
                                RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == ca => {
                                    return None;
                                }
                                RTerm::Switch { scrut, .. } if *scrut == ca => return None,
                                _ => {}
                            }
                        }
                    }
                    for &(cbi, coi) in &cdu.uses[ca] {
                        let cop = caller_f.blocks[cbi].op(coi)?;
                        match &cop.kind {
                            OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Deref(_)
                            | OpKind::CellStore { .. } => {}
                            OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                                ..
                            } => {}
                            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                                if !is_single_field_proj_path(
                                    caller_types,
                                    caller_f.values[ca].ty,
                                    path,
                                ) {
                                    return None;
                                }
                            }
                            OpKind::Aggregate { .. } | OpKind::Field { .. } => {
                                if !cop.result.is_some_and(|r| c_aliases.contains(&r)) {
                                    return None;
                                }
                            }
                            OpKind::Drop { glue, .. } => {
                                if !is_noop_drop_glue(glue, funcs, caller_interns) {
                                    return None;
                                }
                            }
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                if let Some(intr) = call_host_intrinsic(cop, caller_interns) {
                                    match intr {
                                        HostIntrinsic::Erase | HostIntrinsic::Read
                                            if args.as_slice() == [ca] => {}
                                        HostIntrinsic::StrictEq
                                        | HostIntrinsic::IsUndefined
                                        | HostIntrinsic::IsNull => {}
                                        HostIntrinsic::ArrLit => {
                                            // `subs = ArrLit([..., inner_c, ...])` -> used ONLY in
                                            // `entry = ArrLit([el, subs, ...])` stored into
                                            // `private_caches`!
                                            let subs_res = cop.result?;
                                            if cdu.term_uses[subs_res]
                                                || cdu.uses[subs_res].is_empty()
                                            {
                                                return None;
                                            }
                                            for &(sbi, soi) in &cdu.uses[subs_res] {
                                                let sop = caller_f.blocks[sbi].op(soi)?;
                                                match &sop.kind {
                                                    OpKind::Drop { glue, .. } => {
                                                        if !is_noop_drop_glue(
                                                            glue,
                                                            funcs,
                                                            caller_interns,
                                                        ) {
                                                            return None;
                                                        }
                                                    }
                                                    OpKind::Call { args: sargs, .. }
                                                        if call_host_intrinsic(
                                                            sop,
                                                            caller_interns,
                                                        ) == Some(HostIntrinsic::ArrLit)
                                                            && sargs.get(1) == Some(&subs_res) =>
                                                    {
                                                        entries_to_verify.push(sop.result?);
                                                    }
                                                    _ => return None,
                                                }
                                            }
                                        }
                                        _ => return None,
                                    }
                                    continue;
                                }
                                if semantic.is_host() {
                                    return None;
                                }
                                let RCallee::Direct { link_name, .. } = callee else {
                                    return None;
                                };
                                if caller_interns.str(*link_name) != Some(fname.as_str()) {
                                    return None;
                                }
                                if args
                                    .iter()
                                    .enumerate()
                                    .any(|(p, &a)| a == ca && p != param_pos)
                                {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                    }
                }
            }
            for entry_v in entries_to_verify {
                if !verify_entry_stored_only_in_private_cache(
                    table,
                    funcs,
                    func_cache,
                    private_caches,
                    &frame.caller_fn,
                    entry_v,
                ) {
                    return None;
                }
            }
        }
    }

    memo.insert(key, Some(slot_gets.clone()));
    Some(slot_gets)
}

/// Fail-closed interprocedural escape audit proving that a `Callback` `HostBox` stored in
/// `(owner_fn, cache_aliases, slot)` is strictly event-only (never passed to any React hook, never
/// invoked synchronously during render, never stored into statics or unknown externals).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "context-sensitive interprocedural field-path and KeyedCache escape audit for event-only Callback stabilization"
)]
fn is_strictly_event_only_callback(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    owner_fn: &JsName,
    owner_cache_aliases: &BTreeSet<ValueId>,
    owner_slot_gets: &BTreeMap<usize, Vec<ValueId>>,
    private_caches: &PrivateCacheIndex,
    owner_slot: usize,
    seeds: &[ValueId],
) -> bool {
    let mut func_cache: BTreeMap<JsName, DefsAndUses> = BTreeMap::new();
    let mut inner_cache_memo: InnerCacheMemo = BTreeMap::new();
    let mut stacks = CallStackPool::new();
    let mut visited: BTreeSet<(JsName, ValueId, CallbackTrack, u32)> = BTreeSet::new();
    let mut visited_cells: BTreeSet<(JsName, CellId, CallbackTrack, u32)> = BTreeSet::new();
    let mut work: Vec<(JsName, ValueId, CallbackTrack, u32)> = Vec::new();

    let push_st = |visited: &mut BTreeSet<(JsName, ValueId, CallbackTrack, u32)>,
                   work: &mut Vec<(JsName, ValueId, CallbackTrack, u32)>,
                   fname: JsName,
                   v: ValueId,
                   track: CallbackTrack,
                   stack: u32| {
        let st = (fname, v, track, stack);
        if visited.insert(st.clone()) {
            work.push(st);
        }
    };

    for &seed in seeds {
        push_st(
            &mut visited,
            &mut work,
            owner_fn.clone(),
            seed,
            CallbackTrack::Direct(SmallFieldPath::empty()),
            CallStackPool::EMPTY,
        );
    }

    while let Some((fname, val, track, stack)) = work.pop() {
        if visited.len() > MAX_INTERPROC_CALLBACK_STATES {
            return false;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&fname),
            table.get(&fname).and_then(|it| it.jir.interns()),
        ) else {
            return false;
        };
        let types = &interns.types;
        if !func_cache.contains_key(&fname) {
            func_cache.insert(fname.clone(), build_defs_and_uses(func));
        }
        let uses_copy: Vec<(RBlockId, usize)> = func_cache[&fname].uses[val].clone();
        let has_term_use = func_cache[&fname].term_uses[val];
        let local_cache_aliases = (fname == *owner_fn).then_some(owner_cache_aliases);

        if has_term_use {
            for block in &func.blocks {
                match &block.term {
                    RTerm::Return(Some(rv)) if *rv == val => {
                        let Some((frame, parent_stack)) = stacks.pop(stack) else {
                            return false;
                        };
                        if let Some(call_res) = frame.call_res {
                            push_st(
                                &mut visited,
                                &mut work,
                                frame.caller_fn.clone(),
                                call_res,
                                track,
                                parent_stack,
                            );
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == val => return false,
                    RTerm::Switch { scrut, .. } if *scrut == val => return false,
                    _ => {}
                }
                let mut edge_ok = true;
                block.term.for_each_target(|target| {
                    for (pos, &arg) in target.args.iter().enumerate() {
                        if arg == val {
                            if let Some(&param) = func.blocks[target.block].params.get(pos) {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    param,
                                    track,
                                    stack,
                                );
                            } else {
                                edge_ok = false;
                            }
                        }
                    }
                });
                if !edge_ok {
                    return false;
                }
            }
        }

        for (bi, oi) in uses_copy {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) if *s == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Deref(p) if *p == val => {
                    let Some(res) = op.result else { return false };
                    push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                }
                OpKind::Discriminant(_) if matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
                    {}
                OpKind::SetDiscriminant { base, .. }
                    if *base == val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::StoreThrough { ptr, v }
                    if *ptr == val
                        && *v != val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::SetField { base, v, .. }
                    if *base == val
                        && *v != val
                        && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) => {}
                OpKind::Drop { glue, .. } => {
                    if !is_noop_drop_glue(glue, funcs, interns) {
                        return false;
                    }
                }
                OpKind::CellStore { cell, v: value } if *value == val => {
                    if !visited_cells.insert((fname.clone(), *cell, track, stack)) {
                        continue;
                    }
                    for cblk in &func.blocks {
                        for cop in cblk.all_ops() {
                            match &cop.kind {
                                OpKind::CellAlloc(c) if *c == *cell => {}
                                OpKind::CellStore { cell: c, .. } if *c == *cell => {}
                                OpKind::CellLoad(c) if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        track,
                                        stack,
                                    );
                                }
                                OpKind::BorrowView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                }
                                | OpKind::RawView {
                                    root: Root::Cell(c),
                                    path: proj,
                                    ..
                                } if *c == *cell => {
                                    let Some(res) = cop.result else { return false };
                                    if proj.is_empty() {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            track,
                                            stack,
                                        );
                                    } else if let CallbackTrack::Direct(path) = track {
                                        match step_field_path_proj(
                                            types,
                                            func.cells[*c].ty,
                                            proj,
                                            path,
                                        ) {
                                            ProjStepResult::Matched(next_p) => {
                                                push_st(
                                                    &mut visited,
                                                    &mut work,
                                                    fname.clone(),
                                                    res,
                                                    CallbackTrack::Direct(next_p),
                                                    stack,
                                                );
                                            }
                                            ProjStepResult::SiblingField => {}
                                            ProjStepResult::Unsupported => return false,
                                        }
                                    } else if is_single_field_proj_path(
                                        types,
                                        func.cells[*c].ty,
                                        proj,
                                    ) {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            track,
                                            stack,
                                        );
                                    } else {
                                        return false;
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Cell(c),
                                    glue,
                                    ..
                                } if *c == *cell && !is_noop_drop_glue(glue, funcs, interns) => {
                                    return false;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: proj,
                    ..
                } if *v == val => {
                    let Some(res) = op.result else { return false };
                    if proj.is_empty() {
                        push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                    } else if let CallbackTrack::Direct(path) = track {
                        match step_field_path_proj(types, func.values[*v].ty, proj, path) {
                            ProjStepResult::Matched(next_p) => {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    CallbackTrack::Direct(next_p),
                                    stack,
                                );
                            }
                            ProjStepResult::SiblingField => {}
                            ProjStepResult::Unsupported => return false,
                        }
                    } else if is_single_field_proj_path(types, func.values[*v].ty, proj) {
                        push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                    } else {
                        return false;
                    }
                }
                OpKind::Field { base, field, .. } if *base == val => {
                    let Some(res) = op.result else { return false };
                    if let Some((sf, _)) = single_non_zst_field(types, func.values[*base].ty) {
                        if sf == *field {
                            push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                        }
                    } else if let CallbackTrack::Direct(path) = track {
                        let Some((popped, exp)) = path.pop() else {
                            return false;
                        };
                        if exp == *field {
                            push_st(
                                &mut visited,
                                &mut work,
                                fname.clone(),
                                res,
                                CallbackTrack::Direct(popped),
                                stack,
                            );
                        }
                    } else {
                        return false;
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(res) = op.result else { return false };
                    let res_ty = func.values[res].ty;
                    if single_non_zst_field(types, res_ty)
                        .is_some_and(|(f, _)| fields.get(f as usize) == Some(&val))
                    {
                        push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                        continue;
                    }
                    match track {
                        CallbackTrack::Direct(path) => {
                            for (fi, &fv) in fields.iter().enumerate() {
                                if fv == val {
                                    let Some(next_path) = path.push(fi as u32) else {
                                        return false;
                                    };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        CallbackTrack::Direct(next_path),
                                        stack,
                                    );
                                }
                            }
                        }
                        CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal => return false,
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intrinsic) = call_host_intrinsic(op, interns) {
                        let is_direct_empty =
                            matches!(track, CallbackTrack::Direct(p) if p.is_empty());
                        let is_flat_js = is_direct_empty
                            || matches!(
                                track,
                                CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal
                            );
                        match intrinsic {
                            HostIntrinsic::Erase | HostIntrinsic::Read
                                if args.as_slice() == [val] && is_flat_js =>
                            {
                                let Some(res) = op.result else { return false };
                                push_st(&mut visited, &mut work, fname.clone(), res, track, stack);
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull
                                if is_flat_js => {}
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == val => {
                                let defs_ref = &func_cache[&fname].defs;
                                match track {
                                    CallbackTrack::Direct(p) if p.is_empty() => {
                                        let Some(slot_idx) =
                                            const_u32_val(func, types, defs_ref, args[1])
                                        else {
                                            return false;
                                        };
                                        if local_cache_aliases
                                            .is_some_and(|ca| ca.contains(&args[0]))
                                        {
                                            if slot_idx != owner_slot {
                                                if let Some(other_reads) =
                                                    owner_slot_gets.get(&slot_idx)
                                                {
                                                    for &rv in other_reads {
                                                        push_st(
                                                            &mut visited,
                                                            &mut work,
                                                            owner_fn.clone(),
                                                            rv,
                                                            CallbackTrack::Direct(
                                                                SmallFieldPath::empty(),
                                                            ),
                                                            CallStackPool::EMPTY,
                                                        );
                                                    }
                                                }
                                            }
                                        } else if let Some(inner_gets) =
                                            audit_private_inner_slot_array(
                                                table,
                                                funcs,
                                                &mut func_cache,
                                                private_caches,
                                                &stacks,
                                                stack,
                                                &fname,
                                                args[0],
                                                &mut inner_cache_memo,
                                            )
                                        {
                                            if let Some(reads) = inner_gets.get(&slot_idx) {
                                                for (rfn, rv) in reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        rfn.clone(),
                                                        *rv,
                                                        CallbackTrack::Direct(
                                                            SmallFieldPath::empty(),
                                                        ),
                                                        stack,
                                                    );
                                                }
                                            }
                                        } else {
                                            return false;
                                        }
                                    }
                                    CallbackTrack::EventJsVal => {
                                        let Some(slot_idx) =
                                            const_u32_val(func, types, defs_ref, args[1])
                                        else {
                                            return false;
                                        };
                                        if local_cache_aliases
                                            .is_some_and(|ca| ca.contains(&args[0]))
                                        {
                                            if let Some(other_reads) =
                                                owner_slot_gets.get(&slot_idx)
                                            {
                                                for &rv in other_reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        owner_fn.clone(),
                                                        rv,
                                                        CallbackTrack::EventJsVal,
                                                        CallStackPool::EMPTY,
                                                    );
                                                }
                                            }
                                        } else if let Some(inner_gets) =
                                            audit_private_inner_slot_array(
                                                table,
                                                funcs,
                                                &mut func_cache,
                                                private_caches,
                                                &stacks,
                                                stack,
                                                &fname,
                                                args[0],
                                                &mut inner_cache_memo,
                                            )
                                        {
                                            if let Some(reads) = inner_gets.get(&slot_idx) {
                                                for (rfn, rv) in reads {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        rfn.clone(),
                                                        *rv,
                                                        CallbackTrack::EventJsVal,
                                                        stack,
                                                    );
                                                }
                                            }
                                        } else {
                                            return false;
                                        }
                                    }
                                    CallbackTrack::ArrSlot(k) => {
                                        let keys = if let Some(set) = private_caches
                                            .array_stores
                                            .get(&(fname.clone(), args[0]))
                                        {
                                            Some(set)
                                        } else if let Some(set) = private_caches
                                            .boxed_entry_stores
                                            .get(&(fname.clone(), args[0]))
                                        {
                                            (const_u32_val(func, types, defs_ref, args[1])
                                                == Some(1))
                                            .then_some(set)
                                        } else {
                                            None
                                        };
                                        let Some(keys) = keys else {
                                            return false;
                                        };
                                        let site_filter = stacks.top(stack).and_then(|f| {
                                            private_caches.call_site_kc_slots.get(&(
                                                f.caller_fn.clone(),
                                                f.call_bi,
                                                f.call_oi,
                                            ))
                                        });
                                        let mut matched_any = false;
                                        for &(kc_slot, pid) in keys {
                                            if site_filter
                                                .is_some_and(|allowed| !allowed.contains(&kc_slot))
                                            {
                                                continue;
                                            }
                                            matched_any = true;
                                            if let Some(entries) = private_caches
                                                .retrieved_entries
                                                .get(&(kc_slot, pid))
                                            {
                                                for (r_fn, r_val) in entries {
                                                    push_st(
                                                        &mut visited,
                                                        &mut work,
                                                        r_fn.clone(),
                                                        *r_val,
                                                        CallbackTrack::ArrSlot(k),
                                                        CallStackPool::EMPTY,
                                                    );
                                                }
                                            }
                                        }
                                        if !matched_any {
                                            return false;
                                        }
                                    }
                                    _ => return false,
                                }
                            }
                            HostIntrinsic::SlotGet if args.len() == 2 && args[0] == val => {
                                let CallbackTrack::ArrSlot(k) = track else {
                                    return false;
                                };
                                let defs_ref = &func_cache[&fname].defs;
                                let Some(read_idx) = const_u32_val(func, types, defs_ref, args[1])
                                else {
                                    return false;
                                };
                                if read_idx == k {
                                    if let Some(res) = op.result {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::Direct(SmallFieldPath::empty()),
                                            stack,
                                        );
                                    }
                                }
                            }
                            HostIntrinsic::ArrLit => match track {
                                CallbackTrack::Direct(p) if p.is_empty() => {
                                    let Some(res) = op.result else { return false };
                                    let matches_indices: Vec<usize> = args
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(i, &a)| (a == val).then_some(i))
                                        .collect();
                                    if let [k] = matches_indices.as_slice() {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::ArrSlot(*k),
                                            stack,
                                        );
                                    } else {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::EventJsVal,
                                            stack,
                                        );
                                    }
                                }
                                CallbackTrack::ArrSlot(k) => {
                                    let Some(res) = op.result else { return false };
                                    let du_now = &func_cache[&fname];
                                    let stored_only_in_private_map = args.len() == 2
                                        && args[1] == val
                                        && args[0] != val
                                        && !du_now.term_uses[res]
                                        && !du_now.uses[res].is_empty()
                                        && du_now.uses[res].iter().all(|&(mbi, moi)| {
                                            func.blocks[mbi].op(moi).is_some_and(|mop| {
                                                let OpKind::Call { args: margs, .. } = &mop.kind
                                                else {
                                                    return false;
                                                };
                                                margs.len() == 3
                                                    && margs[2] == res
                                                    && js_arg_method_name(mop, interns).as_deref()
                                                        == Some("set")
                                                    && private_caches
                                                        .map_stores
                                                        .contains_key(&(fname.clone(), margs[0]))
                                            })
                                        });
                                    if stored_only_in_private_map {
                                        let site_filter = stacks.top(stack).and_then(|f| {
                                            private_caches.call_site_kc_slots.get(&(
                                                f.caller_fn.clone(),
                                                f.call_bi,
                                                f.call_oi,
                                            ))
                                        });
                                        let map_uses: Vec<(RBlockId, usize)> =
                                            du_now.uses[res].clone();
                                        let mut matched_any = false;
                                        for (mbi, moi) in map_uses {
                                            if let Some(mop) = func.blocks[mbi].op(moi) {
                                                if let OpKind::Call { args: margs, .. } = &mop.kind
                                                {
                                                    if let Some(keys) = private_caches
                                                        .map_stores
                                                        .get(&(fname.clone(), margs[0]))
                                                    {
                                                        for &(kc_slot, pid) in keys {
                                                            if site_filter.is_some_and(|allowed| {
                                                                !allowed.contains(&kc_slot)
                                                            }) {
                                                                continue;
                                                            }
                                                            matched_any = true;
                                                            if let Some(entries) = private_caches
                                                                .retrieved_entries
                                                                .get(&(kc_slot, pid))
                                                            {
                                                                for (r_fn, r_val) in entries {
                                                                    push_st(
                                                                        &mut visited,
                                                                        &mut work,
                                                                        r_fn.clone(),
                                                                        *r_val,
                                                                        CallbackTrack::ArrSlot(k),
                                                                        CallStackPool::EMPTY,
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if !matched_any {
                                            return false;
                                        }
                                    } else {
                                        push_st(
                                            &mut visited,
                                            &mut work,
                                            fname.clone(),
                                            res,
                                            CallbackTrack::EventJsVal,
                                            stack,
                                        );
                                    }
                                }
                                CallbackTrack::EventJsVal => {
                                    let Some(res) = op.result else { return false };
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        res,
                                        CallbackTrack::EventJsVal,
                                        stack,
                                    );
                                }
                                _ => return false,
                            },
                            HostIntrinsic::ObjLit if is_flat_js => {
                                if is_direct_react_element_objlit(
                                    op,
                                    func,
                                    interns,
                                    &func_cache[&fname].defs,
                                    val,
                                ) {
                                    continue;
                                }
                                let Some(res) = op.result else { return false };
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    res,
                                    CallbackTrack::EventJsVal,
                                    stack,
                                );
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3 && args[2] == val && is_flat_js =>
                            {
                                push_st(
                                    &mut visited,
                                    &mut work,
                                    fname.clone(),
                                    args[0],
                                    CallbackTrack::EventJsVal,
                                    stack,
                                );
                            }
                            intr if is_js_callback_wrapper(intr)
                                && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
                            {
                                if let Some(jsfn_res) = op.result {
                                    push_st(
                                        &mut visited,
                                        &mut work,
                                        fname.clone(),
                                        jsfn_res,
                                        CallbackTrack::EventJsVal,
                                        stack,
                                    );
                                }
                            }
                            // Synchronous `BoxRef` on a DIFFERENT `HostBox` (e.g., `items.with`)
                            // whose closure captures `on_bump` at non-empty `path`: trace into the
                            // closure body! Calling `BoxRef` on `on_bump`'s own handle (`args[0]`)
                            // is ALWAYS rejected below.
                            HostIntrinsic::BoxRef
                                if args.len() == 2
                                    && args[1] == val
                                    && args[0] != val
                                    && matches!(track, CallbackTrack::Direct(p) if !p.is_empty()) =>
                            {
                                let Some(clos_fn) =
                                    resolve_closure_fn_name(func.values[val].ty, interns, items)
                                else {
                                    return false;
                                };
                                let Some(Ok(cf)) = funcs.get(&clos_fn) else {
                                    return false;
                                };
                                let Some(&p0) = cf.params().first() else {
                                    return false;
                                };
                                let Some(next_stack) = stacks.push(
                                    stack,
                                    CallFrame {
                                        caller_fn: fname.clone(),
                                        call_bi: bi,
                                        call_oi: oi,
                                        call_res: op.result,
                                    },
                                ) else {
                                    return false;
                                };
                                push_st(&mut visited, &mut work, clos_fn, p0, track, next_stack);
                            }
                            // Synchronous `BoxRef`/`BoxMut`/`BoxVal`/`BoxTake`/`BoxDrop` on the
                            // callback itself or any other host intrinsic -> REJECT!
                            _ => return false,
                        }
                        continue;
                    }
                    if is_jsx_element_creation_call(op, interns)
                        && (matches!(track, CallbackTrack::Direct(p) if p.is_empty())
                            || matches!(
                                track,
                                CallbackTrack::ArrSlot(_) | CallbackTrack::EventJsVal
                            ))
                    {
                        continue;
                    }
                    // Any React hook or other `HostPayload::Extern` / `Block` -> REJECT!
                    if semantic.is_host() {
                        return false;
                    }
                    // Direct Rust callee (e.g., `ActionRow::__mires_render_keyed_cached`,
                    // `ActionRow__cached`, `ActiveKeyedList::put_next`, `IntoEventHandler`,
                    // `Iterator::map`, `from_iter`): follow context-sensitively!
                    let RCallee::Direct { link_name, .. } = callee else {
                        return false;
                    };
                    let Some(callee_s) = interns.str(*link_name) else {
                        return false;
                    };
                    let callee_name = JsName::new(callee_s.to_owned());
                    let Some(Ok(callee_func)) = funcs.get(&callee_name) else {
                        return false;
                    };
                    if is_empty_noop_fn(callee_func) {
                        continue;
                    }
                    let Some(next_stack) = stacks.push(
                        stack,
                        CallFrame {
                            caller_fn: fname.clone(),
                            call_bi: bi,
                            call_oi: oi,
                            call_res: op.result,
                        },
                    ) else {
                        return false;
                    };
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == val {
                            let Some(&callee_param) = callee_func.params().get(pos) else {
                                return false;
                            };
                            push_st(
                                &mut visited,
                                &mut work,
                                callee_name.clone(),
                                callee_param,
                                track,
                                next_stack,
                            );
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    true
}

struct CallbackStabilizeEdit {
    cache_arr: ValueId,
    slot: usize,
    box_block: RBlockId,
    box_oi: usize,
    replace_wrapper_payload: Option<ValueId>,
}

/// Checks whether `cf` is a pure 1-block, 1-arg wrapper around `HostIntrinsic::BoxNew([param0])`
/// (e.g., uninlined `HostBox::<Box<dyn Fn(T)>>::new`), returning `true` iff replacing a call
/// `cf(payload)` with `BoxNew([payload, prev])` preserves exact semantics and result type.
fn is_pure_box_new_wrapper(cf: &Func, ci: &Interns) -> bool {
    if cf.blocks.len() != 1 || cf.params().len() != 1 {
        return false;
    }
    let blk = &cf.blocks[RBlockId(0)];
    let RTerm::Return(Some(rv)) = blk.term else {
        return false;
    };
    let p0 = cf.params()[0];
    let mut alias_of_p0: BTreeSet<ValueId> = BTreeSet::from([p0]);
    let mut box_res: Option<ValueId> = None;
    for op in &blk.plain_ops {
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => {
                if let Some(res) = op.result {
                    if alias_of_p0.contains(s) {
                        alias_of_p0.insert(res);
                    } else if box_res == Some(*s) {
                        box_res = Some(res);
                    } else {
                        return false;
                    }
                }
            }
            OpKind::Call { args, .. }
                if call_host_intrinsic(op, ci) == Some(HostIntrinsic::BoxNew)
                    && args.len() == 1
                    && alias_of_p0.contains(&args[0])
                    && box_res.is_none() =>
            {
                let Some(res) = op.result else { return false };
                if cf.values[res].ty != cf.sig.result {
                    return false;
                }
                box_res = Some(res);
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return false,
        }
    }
    box_res == Some(rv)
}

#[expect(
    clippy::too_many_lines,
    reason = "whole-program c(N) alias discovery, private cache indexing, and transactional BoxReplace rewrite"
)]
fn stabilize_event_only_callbacks(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> BTreeSet<JsName> {
    let mut planned: BTreeMap<JsName, Vec<CallbackStabilizeEdit>> = BTreeMap::new();

    for fname in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fname),
            table.get(fname).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let types = &interns.types;
        let DefsAndUses {
            defs,
            uses,
            term_uses,
        } = build_defs_and_uses(func);

        // Locate all `c(N)` cache allocations in `func`.
        let mut cache_roots: Vec<ValueId> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                if is_memo_cache_alloc(op, interns).is_some() {
                    if let Some(res) = op.result {
                        cache_roots.push(res);
                    }
                }
            }
        }
        if cache_roots.is_empty() {
            continue;
        }

        let mut fn_edits: Vec<CallbackStabilizeEdit> = Vec::new();
        for arr_root in cache_roots {
            // Collect aliases of `arr_root` across `Copy`, `Move`, single-non-ZST wrappers
            // (`MemoCache(JsValue)`), cells/borrows/derefs (`&MemoCache`), `Erase`/`Read`, and
            // block params.
            let mut arr_aliases: BTreeSet<ValueId> = BTreeSet::from([arr_root]);
            let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
            let mut q = vec![arr_root];
            while let Some(v) = q.pop() {
                if term_uses[v] {
                    for blk in &func.blocks {
                        blk.term.for_each_target(|target| {
                            for (pos, &arg) in target.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&param) = func.blocks[target.block].params.get(pos)
                                    {
                                        if arr_aliases.insert(param) {
                                            q.push(param);
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
                for &(bi, oi) in &uses[v] {
                    let Some(op) = func.blocks[bi].op(oi) else {
                        continue;
                    };
                    if let OpKind::CellStore { cell, v: value } = &op.kind {
                        if *value == v && visited_cells.insert(*cell) {
                            for cblk in &func.blocks {
                                for cop in cblk.all_ops() {
                                    match &cop.kind {
                                        OpKind::CellLoad(c) if *c == *cell => {
                                            if let Some(res) = cop.result {
                                                if arr_aliases.insert(res) {
                                                    q.push(res);
                                                }
                                            }
                                        }
                                        OpKind::BorrowView {
                                            root: Root::Cell(c),
                                            path,
                                            ..
                                        }
                                        | OpKind::RawView {
                                            root: Root::Cell(c),
                                            path,
                                            ..
                                        } if *c == *cell
                                            && is_single_field_proj_path(
                                                types,
                                                func.cells[*c].ty,
                                                path,
                                            ) =>
                                        {
                                            if let Some(res) = cop.result {
                                                if arr_aliases.insert(res) {
                                                    q.push(res);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let Some(res) = op.result else { continue };
                    let inherits = match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => *s == v,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                            v: s,
                            ..
                        } => *s == v,
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(s),
                            path,
                            ..
                        } => *s == v && is_single_field_proj_path(types, func.values[*s].ty, path),
                        OpKind::Aggregate { fields, .. } => {
                            single_non_zst_field(types, func.values[res].ty)
                                .and_then(|(f, _)| fields.get(f as usize))
                                .is_some_and(|&fv| fv == v)
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            *base == v
                                && single_non_zst_field(types, func.values[*base].ty)
                                    .is_some_and(|(f, _)| f == *field)
                        }
                        OpKind::Call { args, .. }
                            if matches!(
                                call_host_intrinsic(op, interns),
                                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                            ) && args.as_slice() == [v] =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if inherits && arr_aliases.insert(res) {
                        q.push(res);
                    }
                }
            }

            // Collect `SlotSet` writes and `SlotGet` reads per constant slot index.
            let mut slot_sets: BTreeMap<usize, Vec<(RBlockId, usize, ValueId)>> = BTreeMap::new();
            let mut slot_gets: BTreeMap<usize, Vec<ValueId>> = BTreeMap::new();
            for &av in &arr_aliases {
                for &(bi, oi) in &uses[av] {
                    let Some(op) = func.blocks[bi].op(oi) else {
                        continue;
                    };
                    let OpKind::Call { args, .. } = &op.kind else {
                        continue;
                    };
                    match call_host_intrinsic(op, interns) {
                        Some(HostIntrinsic::SlotSet) if args.len() == 3 && args[0] == av => {
                            if let Some(idx) = const_u32_val(func, types, &defs, args[1]) {
                                slot_sets.entry(idx).or_default().push((bi, oi, args[2]));
                            }
                        }
                        Some(HostIntrinsic::SlotGet) if args.len() == 2 && args[0] == av => {
                            if let (Some(idx), Some(res)) =
                                (const_u32_val(func, types, &defs, args[1]), op.result)
                            {
                                slot_gets.entry(idx).or_default().push(res);
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Index any private `c(N)`-owned keyed cache containers (e.g., `KeyedCache`) before
            // auditing callback slots — both direct `owner_fn` slots and indirect `from_slot`
            // initializations reached through nested closures (such as `items.with(...)`).
            let mut private_caches = PrivateCacheIndex::default();
            let mut direct_kc_slots: BTreeSet<usize> = BTreeSet::new();
            for (&kc_slot, writes) in &slot_sets {
                let reads_slice = slot_gets.get(&kc_slot).map_or(&[][..], Vec::as_slice);
                let prev_count = private_caches.array_stores.len();
                analyze_private_cache_slot(
                    table,
                    funcs,
                    items,
                    fname,
                    &arr_aliases,
                    kc_slot,
                    writes,
                    reads_slice,
                    &mut private_caches,
                );
                if private_caches.array_stores.len() > prev_count {
                    direct_kc_slots.insert(kc_slot);
                }
            }
            discover_indirect_private_caches(
                table,
                funcs,
                items,
                fname,
                &arr_aliases,
                &direct_kc_slots,
                &mut private_caches,
            );

            for (slot, writes) in slot_sets {
                // Require exactly 1 `SlotSet` writing a freshly created callable `BoxNew` (1-arg,
                // not already stabilized!) and at least 1 `SlotGet` reading `slot`.
                if writes.len() != 1 {
                    continue;
                }
                let Some(reads) = slot_gets.get(&slot) else {
                    continue;
                };
                if reads.is_empty() {
                    continue;
                }
                let (_, _, written_val) = writes[0];

                // Trace `written_val` back through `Copy`/`Move`/cells/borrows/single-non-ZST
                // wrappers (`Callback(HostHandle, PhantomData)`)/`Erase`/`Read` to a single 1-arg
                // `HostIntrinsic::BoxNew([payload])` (or a pure 1-op `HostBox::new` wrapper call).
                let mut cur = written_val;
                let mut box_site: Option<(RBlockId, usize, ValueId, Option<ValueId>)> = None;
                for _ in 0..20 {
                    let Some((bi, oi)) = defs[cur] else {
                        if let Some(arg) = unique_block_param_arg(func, cur) {
                            cur = arg;
                            continue;
                        }
                        break;
                    };
                    let Some(op) = func.blocks[bi].op(oi) else {
                        break;
                    };
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => cur = *s,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                            v: s,
                            ..
                        } => cur = *s,
                        OpKind::CellLoad(c) => {
                            let Some(sv) = unique_cell_store_val(func, *c) else {
                                break;
                            };
                            cur = sv;
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if is_single_field_proj_path(types, func.cells[*c].ty, path) => {
                            let Some(sv) = unique_cell_store_val(func, *c) else {
                                break;
                            };
                            cur = sv;
                        }
                        OpKind::BorrowView {
                            root: Root::Value(s),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(s),
                            path,
                            ..
                        } if is_single_field_proj_path(types, func.values[*s].ty, path) => {
                            cur = *s;
                        }
                        OpKind::Aggregate { fields, .. } => {
                            let Some((f, _)) = single_non_zst_field(types, func.values[cur].ty)
                            else {
                                break;
                            };
                            let Some(&inner) = fields.get(f as usize) else {
                                break;
                            };
                            cur = inner;
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            if single_non_zst_field(types, func.values[*base].ty)
                                .is_some_and(|(f, _)| f == *field)
                            {
                                cur = *base;
                            } else {
                                break;
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => match call_host_intrinsic(op, interns) {
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                                cur = args[0];
                            }
                            Some(HostIntrinsic::BoxNew) if args.len() == 1 => {
                                if is_callable_box_payload(types, func.values[args[0]].ty) {
                                    box_site = Some((bi, oi, cur, None));
                                }
                                break;
                            }
                            None if matches!(semantic, CallSemantic::Ordinary)
                                && args.len() == 1
                                && is_callable_box_payload(types, func.values[args[0]].ty) =>
                            {
                                if let RCallee::Direct { link_name, .. } = callee {
                                    if let Some(cs) = interns.str(*link_name) {
                                        let cname = JsName::new(cs.to_owned());
                                        if let (Some(Ok(cf)), Some(ci)) = (
                                            funcs.get(&cname),
                                            table.get(&cname).and_then(|it| it.jir.interns()),
                                        ) {
                                            if is_pure_box_new_wrapper(cf, ci) {
                                                box_site = Some((bi, oi, cur, Some(args[0])));
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                            _ => break,
                        },
                        _ => break,
                    }
                }
                let Some((box_block, box_oi, box_val, replace_wrapper_payload)) = box_site else {
                    continue;
                };

                let mut seeds = Vec::with_capacity(1 + reads.len());
                seeds.push(box_val);
                seeds.extend_from_slice(reads);
                if is_strictly_event_only_callback(
                    table,
                    funcs,
                    items,
                    fname,
                    &arr_aliases,
                    &slot_gets,
                    &private_caches,
                    slot,
                    &seeds,
                ) {
                    fn_edits.push(CallbackStabilizeEdit {
                        cache_arr: arr_root,
                        slot,
                        box_block,
                        box_oi,
                        replace_wrapper_payload,
                    });
                }
            }
        }

        if !fn_edits.is_empty() {
            planned.insert(fname.clone(), fn_edits);
        }
    }

    let mut touched = BTreeSet::new();
    for (fname, edits) in planned {
        let Some(orig_interns) = table.get(&fname).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_memo_interns(&mut next_interns);
        let Some(Ok(func)) = funcs.get_mut(&fname) else {
            continue;
        };

        let outcome = try_rewrite_func(
            func,
            &next_interns.types,
            |candidate| {
                let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, &CallbackStabilizeEdit>> =
                    BTreeMap::new();
                for edit in &edits {
                    by_block
                        .entry(edit.box_block)
                        .or_default()
                        .insert(edit.box_oi, edit);
                }
                for (bi, block_edits) in by_block {
                    let old_ops = std::mem::take(&mut candidate.blocks[bi].plain_ops);
                    let inv_oi = old_ops.len();
                    let mut new_ops = Vec::with_capacity(old_ops.len() + block_edits.len() * 2);
                    for (oi, mut op) in old_ops.into_iter().enumerate() {
                        if let Some(&edit) = block_edits.get(&oi) {
                            let origin = op.origin;
                            let idx_val =
                                candidate.push_value(ids.u32_ty, Carrier::Baseline, origin);
                            let prev_val =
                                candidate.push_value(ids.js_val_ty, Carrier::Baseline, origin);
                            new_ops.push(Op {
                                result: Some(idx_val),
                                origin,
                                kind: OpKind::Const(ConstTree::Scalar {
                                    bits: edit.slot as u128,
                                    bytes: 4,
                                }),
                            });
                            new_ops.push(host_marker_op(
                                Some(prev_val),
                                origin,
                                ids.s_slotget,
                                ids.s_memo_synth,
                                vec![edit.cache_arr, idx_val],
                                8,
                            ));
                            if let Some(payload) = edit.replace_wrapper_payload {
                                op = host_marker_op(
                                    op.result,
                                    origin,
                                    ids.s_boxnew,
                                    ids.s_memo_synth,
                                    vec![payload, prev_val],
                                    9,
                                );
                            } else if let OpKind::Call { args, .. } = &mut op.kind {
                                args.push(prev_val);
                            }
                        }
                        new_ops.push(op);
                    }
                    if let Some(&edit) = block_edits.get(&inv_oi) {
                        let inv_origin = candidate.blocks[bi]
                            .invoke_op()
                            .map_or(OriginId(0), |inv| inv.origin);
                        let idx_val =
                            candidate.push_value(ids.u32_ty, Carrier::Baseline, inv_origin);
                        let prev_val =
                            candidate.push_value(ids.js_val_ty, Carrier::Baseline, inv_origin);
                        new_ops.push(Op {
                            result: Some(idx_val),
                            origin: inv_origin,
                            kind: OpKind::Const(ConstTree::Scalar {
                                bits: edit.slot as u128,
                                bytes: 4,
                            }),
                        });
                        new_ops.push(host_marker_op(
                            Some(prev_val),
                            inv_origin,
                            ids.s_slotget,
                            ids.s_memo_synth,
                            vec![edit.cache_arr, idx_val],
                            8,
                        ));
                        if let RTerm::Invoke { op: inv, .. } = &mut candidate.blocks[bi].term {
                            let mut inner_op = inv.clone().into_op();
                            if let Some(payload) = edit.replace_wrapper_payload {
                                inner_op = host_marker_op(
                                    inner_op.result,
                                    inv_origin,
                                    ids.s_boxnew,
                                    ids.s_memo_synth,
                                    vec![payload, prev_val],
                                    9,
                                );
                            } else if let OpKind::Call { args, .. } = &mut inner_op.kind {
                                args.push(prev_val);
                            }
                            if let Ok(next_inv) = crate::jir::repr::InvokeOp::try_from_op(inner_op)
                            {
                                **inv = next_inv;
                            }
                        }
                    }
                    candidate.blocks[bi].plain_ops = new_ops;
                }
                Some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );
        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&fname) {
                item.jir.use_interns(next_interns);
            }
            *func = updated;
            touched.insert(fname);
        }
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::item::{AllocatorProvider, ItemMap, LinkJir, Linkage, OptimizationInfo};
    use crate::jir::origin::OriginTable;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, BinaryOp, Body, BodySemantic, FnBody, Signature, Terminator,
    };
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use crate::lower::js::host::ItemEntry;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const JS_VAL: TypeId = TypeId(4);
    const CB_CLOSURE: TypeId = TypeId(5);
    const EVENT_WRAPPER_CLOS: TypeId = TypeId(6);
    const BOX_REF_CLOS: TypeId = TypeId(7);

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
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
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(UNIT, None),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: plain_js(BOOL, None),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: CB_CLOSURE,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 60,
                },
                upvars: vec![U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }],
                ..plain_js(CB_CLOSURE, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: EVENT_WRAPPER_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 61,
                },
                upvars: vec![JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                }],
                ..plain_js(EVENT_WRAPPER_CLOS, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOX_REF_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 62,
                },
                upvars: vec![U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }],
                ..plain_js(BOX_REF_CLOS, None)
            },
        });
        interns
    }

    fn encode_extern(module: &str, name: &str) -> Vec<u8> {
        let encoded = Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new(module).unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: name.to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        encoded
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap()
            .as_bytes()
            .to_vec()
    }

    fn mk_item(name: &str, id: ItemId, interns: &Interns, refs: &[&str]) -> LinkItem {
        let mut it_interns = interns.clone();
        let path_id = it_interns.intern_str("test.rs");
        let shared = Arc::new(it_interns);
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: UNIT,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(Linkage::internal())
            .with_class(ItemClass::AGGREGATE);
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::from(*r)).collect(),
            linkage: Linkage::internal(),
            zombies: Vec::new(),
            debug_path: name.to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), shared),
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Unknown,
        }
    }

    fn mk_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive and negative custom-hook memoization IR fixture"
    )]
    fn custom_hook_memoizes_render_pure_boxref_and_skips_mutating_callee() {
        let mut interns = base_interns();
        let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxmut = interns.intern_str("mires.host.boxmut");
        let s_dummy = interns.intern_str("dummy");
        let s_rank = interns.intern_str("rank");
        let s_mut_helper = interns.intern_str("mut_helper");

        // 1. Render-pure non-trivial helper `rank(x: u32) -> u32` (has a branch).
        let rank_id = mk_id(101);
        let mut rb = FuncBuilder::new(
            rank_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: U32,
            },
        );
        let re = FuncBuilder::ENTRY;
        let rx = rb.param(U32, O);
        let r_then = rb.block();
        let r_else = rb.block();
        rb.terminate(
            re,
            RTerm::Switch {
                scrut: rx,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: r_then,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: r_else,
                    args: Vec::new(),
                },
            },
        );
        let c1 = rb.op(
            r_then,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        rb.terminate(r_then, RTerm::Return(Some(c1)));
        let sum = rb.op(
            r_else,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: rx,
                r: rx,
                ty: U32,
            },
            U32,
            O,
        );
        rb.terminate(r_else, RTerm::Return(Some(sum)));
        let rank_fn = rb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("rank verifies");

        // 2. Closure body for `items.with(|_list| rank(desk))`.
        let clos_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 62,
            },
            instantiation: BOX_REF_CLOS.0,
        };
        let mut cb = FuncBuilder::new(
            clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![BOX_REF_CLOS, U32],
                result: U32,
            },
        );
        let ce = FuncBuilder::ENTRY;
        let c_env = cb.param(BOX_REF_CLOS, O);
        let _c_list = cb.param(U32, O);
        let c_desk = cb.op(
            ce,
            OpKind::Field {
                base: c_env,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let c_out = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rank_id,
                    link_name: s_rank,
                },
                args: vec![c_desk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        cb.terminate(ce, RTerm::Return(Some(c_out)));
        let clos_fn = cb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("clos verifies");

        // 3. Custom hook `use_ranked(items: HostBox, desk: u32) -> u32` calling `useState` +
        //    `items.with(|_| rank(desk))` (NO `c(N)` yet!).
        let hook_id = mk_id(102);
        let mut hb = FuncBuilder::new(
            hook_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: U32,
            },
        );
        let he = FuncBuilder::ENTRY;
        let h_items = hb.param(JS_VAL, O);
        let h_desk = hb.param(U32, O);
        let _st = hb.op(
            he,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(200),
                    link_name: s_dummy,
                },
                args: vec![h_desk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
            },
            JS_VAL,
            O,
        );
        let clos_agg = hb.op(
            he,
            OpKind::Aggregate {
                ty: BOX_REF_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![h_desk],
            },
            BOX_REF_CLOS,
            O,
        );
        let ranked = hb.op(
            he,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(201),
                    link_name: s_dummy,
                },
                args: vec![h_items, clos_agg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 201,
                    },
                    helpers: Vec::new(),
                }),
            },
            U32,
            O,
        );
        hb.terminate(he, RTerm::Return(Some(ranked)));
        let hook_fn = hb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("hook verifies");

        // 4. Negative: mutating helper `mut_helper(b: HostBox) -> u32` calls `BoxMut` -> MUST NOT
        //    be memoized inside `use_mutating`!
        let mut_id = mk_id(103);
        let mut mb = FuncBuilder::new(
            mut_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: U32,
            },
        );
        let me = FuncBuilder::ENTRY;
        let mb_box = mb.param(JS_VAL, O);
        let mc0 = mb.op(
            me,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let m_out = mb.op(
            me,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(202),
                    link_name: s_dummy,
                },
                args: vec![mb_box, mc0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxmut,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 202,
                    },
                    helpers: Vec::new(),
                }),
            },
            U32,
            O,
        );
        mb.terminate(me, RTerm::Return(Some(m_out)));
        let mut_fn = mb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("mut verifies");

        let bad_hook_id = mk_id(104);
        let mut bhb = FuncBuilder::new(
            bad_hook_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: U32,
            },
        );
        let bhe = FuncBuilder::ENTRY;
        let bh_box = bhb.param(JS_VAL, O);
        let _bh_st = bhb.op(
            bhe,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(200),
                    link_name: s_dummy,
                },
                args: vec![bh_box],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
            },
            JS_VAL,
            O,
        );
        let bh_res = bhb.op(
            bhe,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mut_id,
                    link_name: s_mut_helper,
                },
                args: vec![bh_box],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        bhb.terminate(bhe, RTerm::Return(Some(bh_res)));
        let bad_hook_fn = bhb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("bad_hook verifies");

        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clos_id,
            ItemEntry {
                name: "boxref_clos".to_owned(),
                params: Some(2),
                result: Some(U32),
                arguments: vec![BOX_REF_CLOS, U32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("rank"),
            mk_item("rank", rank_id, &interns, &[]),
        );
        table.insert(
            JsName::from("boxref_clos"),
            mk_item("boxref_clos", clos_id, &interns, &["rank"]),
        );
        table.insert(
            JsName::from("use_ranked"),
            mk_item("use_ranked", hook_id, &interns, &["boxref_clos"]),
        );
        table.insert(
            JsName::from("mut_helper"),
            mk_item("mut_helper", mut_id, &interns, &[]),
        );
        table.insert(
            JsName::from("use_mutating"),
            mk_item("use_mutating", bad_hook_id, &interns, &["mut_helper"]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("rank"), Ok(rank_fn));
        funcs.insert(JsName::from("boxref_clos"), Ok(clos_fn));
        funcs.insert(JsName::from("use_ranked"), Ok(hook_fn));
        funcs.insert(JsName::from("mut_helper"), Ok(mut_fn));
        funcs.insert(JsName::from("use_mutating"), Ok(bad_hook_fn));
        let mut live: BTreeSet<JsName> = table.keys().cloned().collect();
        assert!(
            run(&mut table, &mut funcs, &live, &items_idx).is_empty(),
            "custom hook memoization must fail closed when react/compiler-runtime::c is unprepared"
        );
        live.insert(JsName::new(mires_jsast::host::extern_import_name(
            "react/compiler-runtime",
            "c",
        )));

        let touched = run(&mut table, &mut funcs, &live, &items_idx);
        assert!(
            touched.contains(&JsName::from("use_ranked")),
            "custom hook calling render-pure BoxRef must be memoized"
        );
        assert!(
            !touched.contains(&JsName::from("use_mutating")),
            "custom hook calling BoxMut helper must NOT be memoized"
        );
        let opt_hook = funcs
            .get(&JsName::from("use_ranked"))
            .unwrap()
            .as_ref()
            .unwrap();
        let opt_interns = table
            .get(&JsName::from("use_ranked"))
            .unwrap()
            .jir
            .interns()
            .unwrap();
        assert!(
            func_has_memo_cache(opt_hook, opt_interns),
            "memoized custom hook must allocate react/compiler-runtime::c(N)"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end positive and negative event-only Callback stabilization IR fixture"
    )]
    fn stabilizes_event_only_callback_and_refuses_when_passed_to_use_effect() {
        let mut interns = base_interns();
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
        let use_effect_bytes = interns.intern_bytes(&encode_extern("react", "useEffect"));
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_arrlit = interns.intern_str("mires.host.arrlit");
        let s_dummy = interns.intern_str("dummy");

        let build_component = |pass_to_effect: bool, id_num: u64| -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                mk_id(id_num),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let px = b.param(U32, O);
            let n2 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                U32,
                O,
            );
            let arr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(1),
                        link_name: s_dummy,
                    },
                    args: vec![n2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let dirty_bb = b.block();
            let clean_bb = b.block();
            let join_bb = b.block();
            let cb_join = b.block_param(join_bb, JS_VAL, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: px,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: clean_bb,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: dirty_bb,
                        args: Vec::new(),
                    },
                },
            );
            // Dirty branch: `cb = BoxNew(Closure(px)); $[1] = cb; goto join(cb)`.
            let clos = b.op(
                dirty_bb,
                OpKind::Aggregate {
                    ty: CB_CLOSURE,
                    variant: 0,
                    active_field: None,
                    fields: vec![px],
                },
                CB_CLOSURE,
                O,
            );
            let cb_new = b.op(
                dirty_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(2),
                        link_name: s_dummy,
                    },
                    args: vec![clos],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_boxnew,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 2,
                        },
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            let s1_d = b.op(
                dirty_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            b.effect(
                dirty_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(3),
                        link_name: s_dummy,
                    },
                    args: vec![arr, s1_d, cb_new],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_slotset,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 3,
                        },
                        helpers: Vec::new(),
                    }),
                },
                O,
            );
            b.terminate(
                dirty_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_new],
                }),
            );
            // Clean branch: `cb = $[1]; goto join(cb)`.
            let s1_c = b.op(
                clean_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let cb_old = b.op(
                clean_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(4),
                        link_name: s_dummy,
                    },
                    args: vec![arr, s1_c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_slotget,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 4,
                        },
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            b.terminate(
                clean_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_old],
                }),
            );
            // Join branch: either event-only `onClick: callback0(|| cb.emit)` in `jsx(...)`, or
            // ALSO passed into `useEffect(fn, [cb])` (negative!).
            if pass_to_effect {
                let deps_arr = b.op(
                    join_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(5),
                            link_name: s_dummy,
                        },
                        args: vec![cb_join],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section: s_arrlit,
                            def: DefinitionId {
                                crate_id: 0,
                                local_hash: 5,
                            },
                            helpers: Vec::new(),
                        }),
                    },
                    JS_VAL,
                    O,
                );
                b.effect(
                    join_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(6),
                            link_name: s_dummy,
                        },
                        args: vec![deps_arr],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(use_effect_bytes)),
                    },
                    O,
                );
            }
            let ev_clos = b.op(
                join_bb,
                OpKind::Aggregate {
                    ty: EVENT_WRAPPER_CLOS,
                    variant: 0,
                    active_field: None,
                    fields: vec![cb_join],
                },
                EVENT_WRAPPER_CLOS,
                O,
            );
            let js_fn = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(7),
                        link_name: s_dummy,
                    },
                    args: vec![ev_clos],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_cb0,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 7,
                        },
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            let props = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(8),
                        link_name: s_dummy,
                    },
                    args: vec![js_fn],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_objlit,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 8,
                        },
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            let el = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(9),
                        link_name: s_dummy,
                    },
                    args: vec![props],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
                },
                JS_VAL,
                O,
            );
            b.terminate(join_bb, RTerm::Return(Some(el)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("component verifies")
        };

        let ok_comp = build_component(false, 301);
        let bad_comp = build_component(true, 302);
        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("event_only_comp"),
            mk_item("event_only_comp", mk_id(301), &interns, &[]),
        );
        table.insert(
            JsName::from("effect_dep_comp"),
            mk_item("effect_dep_comp", mk_id(302), &interns, &[]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("event_only_comp"), Ok(ok_comp));
        funcs.insert(JsName::from("effect_dep_comp"), Ok(bad_comp));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();

        let touched = run(&mut table, &mut funcs, &live, &ItemIndex::new());
        assert!(
            touched.contains(&JsName::from("event_only_comp")),
            "event-only Callback must stabilize to 2-arg BoxNew(val, $[slot])"
        );
        assert!(
            !touched.contains(&JsName::from("effect_dep_comp")),
            "Callback passed into useEffect deps MUST NOT be stabilized"
        );

        let stabilized = funcs
            .get(&JsName::from("event_only_comp"))
            .unwrap()
            .as_ref()
            .unwrap();
        let stab_interns = table
            .get(&JsName::from("event_only_comp"))
            .unwrap()
            .jir
            .interns()
            .unwrap();
        let has_2arg_boxnew = stabilized.blocks.iter().any(|blk| {
            blk.plain_ops.iter().any(|op| {
                call_host_intrinsic(op, stab_interns) == Some(HostIntrinsic::BoxNew)
                    && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
            })
        });
        assert!(
            has_2arg_boxnew,
            "stabilized component must rewrite BoxNew([clos]) -> BoxNew([clos, prev])"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end custom-hook BoxRef Option/Cell peeling and GC Vec RawToJs/RawFromJs memoization fixture"
    )]
    fn custom_hook_memoizes_boxref_option_cell_and_gc_vec_return_via_rawjs() {
        use crate::jir::types::VariantDescriptor;

        let mut interns = base_interns();
        let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_dummy = interns.intern_str("dummy");
        let s_rank = interns.intern_str("rank_vec");
        let s_vec_as_slice = interns.intern_str("native_vec_as_slice");
        let s_use_ranked = interns.intern_str("use_ranked_gc");
        let s_use_ranked_mut = interns.intern_str("use_ranked_gc_mut");
        let s_name = interns.intern_str("ItemVec");

        const ITEM_VEC: TypeId = TypeId(20);
        const REF_ITEM_VEC: TypeId = TypeId(21);
        const MUT_REF_ITEM_VEC: TypeId = TypeId(22);
        const HOOK_PAIR: TypeId = TypeId(23);
        const REF_U32: TypeId = TypeId(24);
        const USER_CLOS: TypeId = TypeId(25);
        const OPT_USER_CLOS: TypeId = TypeId(26);
        const MUT_REF_OPT_CLOS: TypeId = TypeId(27);
        const ADAPTER_CLOS: TypeId = TypeId(28);
        const MUT_REF_ADAPTER_CLOS: TypeId = TypeId(29);
        const SLICE_U32: TypeId = TypeId(30);
        const REF_SLICE_U32: TypeId = TypeId(31);

        let plain_js = |id: TypeId| JsFacts {
            int: None,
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
        interns.intern_type(TypeDescriptor {
            id: ITEM_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 200,
                },
                args: vec![U32],
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Vec,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }],
                ..plain_js(ITEM_VEC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_ITEM_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: ITEM_VEC,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(REF_ITEM_VEC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_ITEM_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: ITEM_VEC,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(MUT_REF_ITEM_VEC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: HOOK_PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![ITEM_VEC, JS_VAL]),
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: ITEM_VEC,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: JS_VAL,
                        offset: 12,
                    },
                ],
                ..plain_js(HOOK_PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(REF_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: USER_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 205,
                },
                upvars: vec![REF_U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: REF_U32,
                    offset: 0,
                }],
                ..plain_js(USER_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_USER_CLOS,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 206,
                },
                args: vec![USER_CLOS],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_name,
                            logical_discr: 0,
                            fields: Vec::new(),
                        },
                        VariantDescriptor {
                            name: s_name,
                            logical_discr: 1,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: USER_CLOS,
                                offset: 0,
                            }],
                        },
                    ],
                    tag_layout: crate::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..plain_js(OPT_USER_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_OPT_CLOS,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPT_USER_CLOS,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(MUT_REF_OPT_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ADAPTER_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 208,
                },
                upvars: vec![MUT_REF_OPT_CLOS],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: MUT_REF_OPT_CLOS,
                    offset: 0,
                }],
                ..plain_js(ADAPTER_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_ADAPTER_CLOS,
            name: None,
            kind: TypeKind::Reference {
                pointee: ADAPTER_CLOS,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
                ..plain_js(MUT_REF_ADAPTER_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(SLICE_U32),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(REF_SLICE_U32),
        });

        // 1. Render-pure non-trivial `rank_vec(desk: u32) -> ItemVec` (with a branch).
        let rank_id = mk_id(401);
        let mut rb = FuncBuilder::new(
            rank_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: ITEM_VEC,
            },
        );
        let re = FuncBuilder::ENTRY;
        let rx = rb.param(U32, O);
        let r_then = rb.block();
        let r_else = rb.block();
        rb.terminate(
            re,
            RTerm::Switch {
                scrut: rx,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(r_then),
                }],
                default: BlockTarget::bare(r_else),
            },
        );
        let v1 = rb.op(
            r_then,
            OpKind::Aggregate {
                ty: ITEM_VEC,
                variant: 0,
                active_field: None,
                fields: vec![rx],
            },
            ITEM_VEC,
            O,
        );
        rb.terminate(r_then, RTerm::Return(Some(v1)));
        let sum = rb.op(
            r_else,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: rx,
                r: rx,
                ty: U32,
            },
            U32,
            O,
        );
        let v2 = rb.op(
            r_else,
            OpKind::Aggregate {
                ty: ITEM_VEC,
                variant: 0,
                active_field: None,
                fields: vec![sum],
            },
            ITEM_VEC,
            O,
        );
        rb.terminate(r_else, RTerm::Return(Some(v2)));
        let rank_fn = rb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("rank_vec verifies");

        // 2. `HostBox::with_ref` `FnMut` adapter closure taking `&mut AdapterClos` with a diverging
        //    panic arm (`None` branch -> `Throw`) and a returning `Some` arm reading `&desk`.
        let adapter_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 208,
            },
            instantiation: ADAPTER_CLOS.0,
        };
        let mut ab = FuncBuilder::new(
            adapter_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_REF_ADAPTER_CLOS, U32],
                result: ITEM_VEC,
            },
        );
        let ae = FuncBuilder::ENTRY;
        let a_self = ab.param(MUT_REF_ADAPTER_CLOS, O);
        let _a_list = ab.param(U32, O);
        let a_env = ab.op(ae, OpKind::Deref(a_self), ADAPTER_CLOS, O);
        let a_slot_ptr = ab.op(
            ae,
            OpKind::Field {
                base: a_env,
                variant: None,
                field: 0,
            },
            MUT_REF_OPT_CLOS,
            O,
        );
        let a_opt = ab.op(ae, OpKind::Deref(a_slot_ptr), OPT_USER_CLOS, O);
        let a_none = ab.op(
            ae,
            OpKind::Aggregate {
                ty: OPT_USER_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            OPT_USER_CLOS,
            O,
        );
        ab.effect(
            ae,
            OpKind::StoreThrough {
                ptr: a_slot_ptr,
                v: a_none,
            },
            O,
        );
        let a_discr = ab.op(ae, OpKind::Discriminant(a_opt), U32, O);
        let a_some_bb = ab.block();
        let a_panic_bb = ab.block();
        ab.terminate(
            ae,
            RTerm::Switch {
                scrut: a_discr,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(a_some_bb),
                }],
                default: BlockTarget::bare(a_panic_bb),
            },
        );
        ab.terminate(a_panic_bb, RTerm::Throw(None));
        let a_user_clos = ab.op(
            a_some_bb,
            OpKind::Field {
                base: a_opt,
                variant: Some(1),
                field: 0,
            },
            USER_CLOS,
            O,
        );
        let a_desk_ref = ab.op(
            a_some_bb,
            OpKind::Field {
                base: a_user_clos,
                variant: None,
                field: 0,
            },
            REF_U32,
            O,
        );
        let a_desk = ab.op(a_some_bb, OpKind::Deref(a_desk_ref), U32, O);
        let a_res = ab.op(
            a_some_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rank_id,
                    link_name: s_rank,
                },
                args: vec![a_desk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ITEM_VEC,
            O,
        );
        ab.terminate(a_some_bb, RTerm::Return(Some(a_res)));
        let adapter_fn = ab
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("adapter verifies");

        // 3. Custom hook `use_ranked_gc(items, desk) -> (ItemVec, JsValue)` with
        //    `desk_cell -> &desk -> UserClos -> Option::Some -> slot_cell -> &mut slot_cell -> AdapterClos -> BoxRef`.
        let build_hook = |id_num: u64| -> VerifiedFunc<PreAbi> {
            let mut hb = FuncBuilder::new(
                mk_id(id_num),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32],
                    result: HOOK_PAIR,
                },
            );
            let he = FuncBuilder::ENTRY;
            let h_items = hb.param(JS_VAL, O);
            let h_desk = hb.param(U32, O);
            let setter = hb.op(
                he,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(410),
                        link_name: s_dummy,
                    },
                    args: vec![h_desk],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
                },
                JS_VAL,
                O,
            );
            let desk_cell = hb.cell(U32, true, O);
            hb.effect(he, OpKind::CellAlloc(desk_cell), O);
            hb.effect(
                he,
                OpKind::CellStore {
                    cell: desk_cell,
                    v: h_desk,
                },
                O,
            );
            let desk_ref = hb.op(
                he,
                OpKind::BorrowView {
                    root: Root::Cell(desk_cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let uclos = hb.op(
                he,
                OpKind::Aggregate {
                    ty: USER_CLOS,
                    variant: 0,
                    active_field: None,
                    fields: vec![desk_ref],
                },
                USER_CLOS,
                O,
            );
            let opt_clos = hb.op(
                he,
                OpKind::Aggregate {
                    ty: OPT_USER_CLOS,
                    variant: 1,
                    active_field: None,
                    fields: vec![uclos],
                },
                OPT_USER_CLOS,
                O,
            );
            let slot_cell = hb.cell(OPT_USER_CLOS, false, O);
            hb.effect(he, OpKind::CellAlloc(slot_cell), O);
            hb.effect(
                he,
                OpKind::CellStore {
                    cell: slot_cell,
                    v: opt_clos,
                },
                O,
            );
            let slot_mut = hb.op(
                he,
                OpKind::BorrowView {
                    root: Root::Cell(slot_cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_OPT_CLOS,
                O,
            );
            let adapter = hb.op(
                he,
                OpKind::Aggregate {
                    ty: ADAPTER_CLOS,
                    variant: 0,
                    active_field: None,
                    fields: vec![slot_mut],
                },
                ADAPTER_CLOS,
                O,
            );
            let top = hb.op(
                he,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(411),
                        link_name: s_dummy,
                    },
                    args: vec![h_items, adapter],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_boxref,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 411,
                        },
                        helpers: Vec::new(),
                    }),
                },
                ITEM_VEC,
                O,
            );
            let pair = hb.op(
                he,
                OpKind::Aggregate {
                    ty: HOOK_PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![top, setter],
                },
                HOOK_PAIR,
                O,
            );
            hb.terminate(he, RTerm::Return(Some(pair)));
            hb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("hook verifies")
        };

        // 4. Read-only caller vs mutating caller of the custom hook.
        let build_caller = |hook_sym: StrId, hook_id: ItemId, mutates_vec: bool, id_num: u64| {
            let mut cb = FuncBuilder::new(
                mk_id(id_num),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32],
                    result: JS_VAL,
                },
            );
            let ce = FuncBuilder::ENTRY;
            let p_items = cb.param(JS_VAL, O);
            let p_desk = cb.param(U32, O);
            let pair = cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: hook_id,
                        link_name: hook_sym,
                    },
                    args: vec![p_items, p_desk],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                HOOK_PAIR,
                O,
            );
            let top = cb.op(
                ce,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                ITEM_VEC,
                O,
            );
            let setter = cb.op(
                ce,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 1,
                },
                JS_VAL,
                O,
            );
            let top_cell = cb.cell(ITEM_VEC, false, O);
            cb.effect(ce, OpKind::CellAlloc(top_cell), O);
            cb.effect(
                ce,
                OpKind::CellStore {
                    cell: top_cell,
                    v: top,
                },
                O,
            );
            if mutates_vec {
                let _mut_ref = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Cell(top_cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    MUT_REF_ITEM_VEC,
                    O,
                );
            } else {
                let ro_ref = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Cell(top_cell),
                        path: Vec::new(),
                        mutable: false,
                    },
                    REF_ITEM_VEC,
                    O,
                );
                let _sl = cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(420),
                            link_name: s_vec_as_slice,
                        },
                        args: vec![ro_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    },
                    REF_SLICE_U32,
                    O,
                );
            }
            cb.effect(
                ce,
                OpKind::Drop {
                    root: Root::Cell(top_cell),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                O,
            );
            cb.terminate(ce, RTerm::Return(Some(setter)));
            cb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("caller verifies")
        };

        let hook_ok = build_hook(402);
        let hook_mut = build_hook(403);
        let caller_ok = build_caller(s_use_ranked, mk_id(402), false, 404);
        let caller_mut = build_caller(s_use_ranked_mut, mk_id(403), true, 405);

        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            adapter_id,
            ItemEntry {
                name: "adapter_clos".to_owned(),
                params: Some(2),
                result: Some(ITEM_VEC),
                arguments: vec![MUT_REF_ADAPTER_CLOS, U32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("rank_vec"),
            mk_item("rank_vec", rank_id, &interns, &[]),
        );
        table.insert(
            JsName::from("adapter_clos"),
            mk_item("adapter_clos", adapter_id, &interns, &["rank_vec"]),
        );
        table.insert(
            JsName::from("use_ranked_gc"),
            mk_item("use_ranked_gc", mk_id(402), &interns, &["adapter_clos"]),
        );
        table.insert(
            JsName::from("use_ranked_gc_mut"),
            mk_item("use_ranked_gc_mut", mk_id(403), &interns, &["adapter_clos"]),
        );
        table.insert(
            JsName::from("ro_comp"),
            mk_item("ro_comp", mk_id(404), &interns, &["use_ranked_gc"]),
        );
        table.insert(
            JsName::from("mut_comp"),
            mk_item("mut_comp", mk_id(405), &interns, &["use_ranked_gc_mut"]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("rank_vec"), Ok(rank_fn));
        funcs.insert(JsName::from("adapter_clos"), Ok(adapter_fn));
        funcs.insert(JsName::from("use_ranked_gc"), Ok(hook_ok));
        funcs.insert(JsName::from("use_ranked_gc_mut"), Ok(hook_mut));
        funcs.insert(JsName::from("ro_comp"), Ok(caller_ok));
        funcs.insert(JsName::from("mut_comp"), Ok(caller_mut));
        let mut live: BTreeSet<JsName> = table.keys().cloned().collect();
        live.insert(JsName::new(mires_jsast::host::extern_import_name(
            "react/compiler-runtime",
            "c",
        )));

        let touched = run(&mut table, &mut funcs, &live, &items_idx);
        assert!(
            touched.contains(&JsName::from("use_ranked_gc")),
            "custom hook returning read-only GC Vec via Option/Cell BoxRef must be memoized"
        );
        assert!(
            !touched.contains(&JsName::from("use_ranked_gc_mut")),
            "custom hook whose GC Vec return is mutably borrowed by caller MUST NOT be memoized"
        );

        let opt_hook = funcs
            .get(&JsName::from("use_ranked_gc"))
            .unwrap()
            .as_ref()
            .unwrap();
        let opt_interns = table
            .get(&JsName::from("use_ranked_gc"))
            .unwrap()
            .jir
            .interns()
            .unwrap();
        let has_rawtojs = opt_hook.blocks.iter().any(|b| {
            b.plain_ops
                .iter()
                .any(|op| call_host_intrinsic(op, opt_interns) == Some(HostIntrinsic::RawToJs))
        });
        let has_rawfromjs = opt_hook.blocks.iter().any(|b| {
            b.plain_ops
                .iter()
                .any(|op| call_host_intrinsic(op, opt_interns) == Some(HostIntrinsic::RawFromJs))
        });
        assert!(
            has_rawtojs && has_rawfromjs,
            "GC Vec memoization must use zero-copy RawToJs and RawFromJs"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "positive (Props+BoxRef+KeyedCache+direct element) and negative (Props->useEffect, sync BoxRef) Callback stabilization fixture"
    )]
    fn stabilizes_callback_through_props_boxref_keyed_cache_and_rejects_unsafe() {
        let mut interns = base_interns();
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let use_effect_bytes = interns.intern_bytes(&encode_extern("react", "useEffect"));
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_stricteq = interns.intern_str("mires.host.stricteq");
        let s_isundef = interns.intern_str("mires.host.isundefined");
        let s_null = interns.intern_str("mires.host.null");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_cb1 = interns.intern_str("mires.host.callback1");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_arrlit = interns.intern_str("mires.host.arrlit");
        let s_dummy = interns.intern_str("dummy");
        let s_action_cached = interns.intern_str("action_row_keyed_cached");
        let s_action_row = interns.intern_str("action_row");
        let s_effect_child = interns.intern_str("effect_child");
        let s_k_g = interns.intern_str("g");
        let s_k_a = interns.intern_str("a");
        let s_k_ag = interns.intern_str("ag");
        let s_k_dc = interns.intern_str("dc");
        let s_k_m = interns.intern_str("m");
        let s_k_onclick = interns.intern_str("onClick");
        let s_k_typeof = interns.intern_str("$$typeof");
        let s_k_type = interns.intern_str("type");
        let s_k_key = interns.intern_str("key");
        let s_k_ref = interns.intern_str("ref");
        let s_k_props = interns.intern_str("props");

        const STR_TY: TypeId = TypeId(40);
        const REF_STR: TypeId = TypeId(41);
        const CB_WRAP: TypeId = TypeId(42);
        const PROPS_ROW: TypeId = TypeId(43);
        const LIST_CLOS: TypeId = TypeId(44);
        const ACTION_EV_CLOS: TypeId = TypeId(45);
        const SYNC_CLOS: TypeId = TypeId(46);

        let plain_js = |id: TypeId| JsFacts {
            int: None,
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
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: plain_js(STR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(REF_STR),
        });
        // Non-transparent `struct Callback(HostHandle, PhantomData)` (matches real `mires-react`).
        interns.intern_type(TypeDescriptor {
            id: CB_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 440,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_dummy,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: JS_VAL,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: UNIT,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: UNIT,
                        offset: 4,
                    },
                ],
                ..plain_js(CB_WRAP)
            },
        });
        // Multi-field `__MiresProps_ActionRow { id: u32, on_bump: Callback }`.
        interns.intern_type(TypeDescriptor {
            id: PROPS_ROW,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 441,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_dummy,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: CB_WRAP,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: CB_WRAP,
                        offset: 4,
                    },
                ],
                ..plain_js(PROPS_ROW)
            },
        });
        // `items.with` list closure capturing `(kc_arr: JsValue, on_bump: Callback)`.
        interns.intern_type(TypeDescriptor {
            id: LIST_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 442,
                },
                upvars: vec![JS_VAL, CB_WRAP],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: CB_WRAP,
                        offset: 4,
                    },
                ],
                ..plain_js(LIST_CLOS)
            },
        });
        // `ActionRow` button `on_click` closure capturing `(id: u32, on_bump: Callback)`.
        interns.intern_type(TypeDescriptor {
            id: ACTION_EV_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 443,
                },
                upvars: vec![U32, CB_WRAP],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: CB_WRAP,
                        offset: 4,
                    },
                ],
                ..plain_js(ACTION_EV_CLOS)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SYNC_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 444,
                },
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(SYNC_CLOS),
        });

        let marker = |sec: StrId, args: Vec<ValueId>, salt: u64| OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(salt),
                link_name: s_dummy,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: sec,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: salt,
                },
                helpers: Vec::new(),
            }),
        };

        // 1. `action_row(id: u32, on_bump: Callback) -> Element` building a direct React 19
        //    element literal `{ $$typeof, type, key, ref, props: { onClick: Callback1(clos) } }`.
        let action_row_id = mk_id(501);
        let mut arb = FuncBuilder::new(
            action_row_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![U32, CB_WRAP],
                result: JS_VAL,
            },
        );
        let are = FuncBuilder::ENTRY;
        let ar_id = arb.param(U32, O);
        let ar_cb = arb.param(CB_WRAP, O);
        let ev_clos = arb.op(
            are,
            OpKind::Aggregate {
                ty: ACTION_EV_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![ar_id, ar_cb],
            },
            ACTION_EV_CLOS,
            O,
        );
        let jsfn = arb.op(are, marker(s_cb1, vec![ev_clos], 510), JS_VAL, O);
        let k_onclick = arb.op(are, OpKind::Const(ConstTree::Str(s_k_onclick)), REF_STR, O);
        let btn_props = arb.op(are, marker(s_objlit, vec![k_onclick, jsfn], 511), JS_VAL, O);
        let k_typeof = arb.op(are, OpKind::Const(ConstTree::Str(s_k_typeof)), REF_STR, O);
        let k_type = arb.op(are, OpKind::Const(ConstTree::Str(s_k_type)), REF_STR, O);
        let k_key = arb.op(are, OpKind::Const(ConstTree::Str(s_k_key)), REF_STR, O);
        let k_ref = arb.op(are, OpKind::Const(ConstTree::Str(s_k_ref)), REF_STR, O);
        let k_props = arb.op(are, OpKind::Const(ConstTree::Str(s_k_props)), REF_STR, O);
        let v_null = arb.op(are, marker(s_null, Vec::new(), 512), JS_VAL, O);
        let el = arb.op(
            are,
            marker(
                s_objlit,
                vec![
                    k_typeof, v_null, k_type, v_null, k_key, v_null, k_ref, v_null, k_props,
                    btn_props,
                ],
                513,
            ),
            JS_VAL,
            O,
        );
        arb.terminate(are, RTerm::Return(Some(el)));
        let action_row_fn = arb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("action_row verifies");

        // 2. `action_row_keyed_cached(kc_arr: JsValue, props: PropsRow) -> Element`:
        //    reads `prev = kc_arr[0]`, checks `prev[2] === props.on_bump.0`, renders `action_row`,
        //    stores `kc_arr[0] = [el, props.id, props.on_bump.0]`.
        let cached_id = mk_id(502);
        let mut acb = FuncBuilder::new(
            cached_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, PROPS_ROW],
                result: JS_VAL,
            },
        );
        let ace = FuncBuilder::ENTRY;
        let ac_arr = acb.param(JS_VAL, O);
        let ac_props = acb.param(PROPS_ROW, O);
        let c0 = acb.op(
            ace,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        let c2 = acb.op(
            ace,
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
            U32,
            O,
        );
        let prev = acb.op(ace, marker(s_slotget, vec![ac_arr, c0], 520), JS_VAL, O);
        let _u = acb.op(ace, marker(s_isundef, vec![prev], 521), BOOL, O);
        let prev_el = acb.op(ace, marker(s_slotget, vec![prev, c0], 522), JS_VAL, O);
        let prev_cb = acb.op(ace, marker(s_slotget, vec![prev, c2], 523), JS_VAL, O);
        let prop_id = acb.op(
            ace,
            OpKind::Field {
                base: ac_props,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let prop_cb = acb.op(
            ace,
            OpKind::Field {
                base: ac_props,
                variant: None,
                field: 1,
            },
            CB_WRAP,
            O,
        );
        let prop_cb_raw = acb.op(
            ace,
            OpKind::Field {
                base: prop_cb,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let _eq = acb.op(
            ace,
            marker(s_stricteq, vec![prev_cb, prop_cb_raw], 524),
            BOOL,
            O,
        );
        let new_el = acb.op(
            ace,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: action_row_id,
                    link_name: s_action_row,
                },
                args: vec![prop_id, prop_cb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let entry = acb.op(
            ace,
            marker(s_arrlit, vec![new_el, prev_el, prop_cb_raw], 525),
            JS_VAL,
            O,
        );
        acb.effect(ace, marker(s_slotset, vec![ac_arr, c0, entry], 526), O);
        acb.terminate(ace, RTerm::Return(Some(new_el)));
        let action_cached_fn = acb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("action_cached verifies");

        // 3. `list_clos(env: ListClos, item_id: u32) -> Element` invoked via `BoxRef(items, clos)`.
        let list_clos_id = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 442,
            },
            instantiation: LIST_CLOS.0,
        };
        let mut lcb = FuncBuilder::new(
            list_clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![LIST_CLOS, U32],
                result: JS_VAL,
            },
        );
        let lce = FuncBuilder::ENTRY;
        let lc_env = lcb.param(LIST_CLOS, O);
        let lc_id = lcb.param(U32, O);
        let lc_arr = lcb.op(
            lce,
            OpKind::Field {
                base: lc_env,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let lc_cb = lcb.op(
            lce,
            OpKind::Field {
                base: lc_env,
                variant: None,
                field: 1,
            },
            CB_WRAP,
            O,
        );
        let props = lcb.op(
            lce,
            OpKind::Aggregate {
                ty: PROPS_ROW,
                variant: 0,
                active_field: None,
                fields: vec![lc_id, lc_cb],
            },
            PROPS_ROW,
            O,
        );
        let out_el = lcb.op(
            lce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: cached_id,
                    link_name: s_action_cached,
                },
                args: vec![lc_arr, props],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        lcb.terminate(lce, RTerm::Return(Some(out_el)));
        let list_clos_fn = lcb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("list_clos verifies");

        // 4. Negative helper `effect_child(props: PropsRow) -> JsValue` passing `props.on_bump`
        //    into `useEffect([props.on_bump.0])`.
        let eff_child_id = mk_id(503);
        let mut ecb = FuncBuilder::new(
            eff_child_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![PROPS_ROW],
                result: JS_VAL,
            },
        );
        let ece = FuncBuilder::ENTRY;
        let ec_props = ecb.param(PROPS_ROW, O);
        let ec_cb = ecb.op(
            ece,
            OpKind::Field {
                base: ec_props,
                variant: None,
                field: 1,
            },
            CB_WRAP,
            O,
        );
        let ec_raw = ecb.op(
            ece,
            OpKind::Field {
                base: ec_cb,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let deps = ecb.op(ece, marker(s_arrlit, vec![ec_raw], 530), JS_VAL, O);
        ecb.effect(
            ece,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(531),
                    link_name: s_dummy,
                },
                args: vec![deps],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_effect_bytes)),
            },
            O,
        );
        let z_null = ecb.op(ece, marker(s_null, Vec::new(), 532), JS_VAL, O);
        ecb.terminate(ece, RTerm::Return(Some(z_null)));
        let eff_child_fn = ecb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("effect_child verifies");

        #[derive(Clone, Copy)]
        enum CompMode {
            PositiveHandlerReadsLatest,
            NegativePropsToEffect,
            NegativeSyncBoxRef,
        }

        let build_owner = |mode: CompMode, id_num: u64| -> VerifiedFunc<PreAbi> {
            let mut b = FuncBuilder::new(
                mk_id(id_num),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_items = b.param(JS_VAL, O);
            let px = b.param(U32, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                U32,
                O,
            );
            let arr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(540),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let dirty_bb = b.block();
            let clean_bb = b.block();
            let join_bb = b.block();
            let cb_join = b.block_param(join_bb, CB_WRAP, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: px,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(clean_bb),
                    }],
                    default: BlockTarget::bare(dirty_bb),
                },
            );
            // Dirty: wrap `BoxNew` in non-transparent `Callback(handle, ())` and store `.0` in `$[1]`.
            let clos = b.op(
                dirty_bb,
                OpKind::Aggregate {
                    ty: CB_CLOSURE,
                    variant: 0,
                    active_field: None,
                    fields: vec![px],
                },
                CB_CLOSURE,
                O,
            );
            let box_h = b.op(dirty_bb, marker(s_boxnew, vec![clos], 541), JS_VAL, O);
            let unit_v = b.op(dirty_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
            let cb_new = b.op(
                dirty_bb,
                OpKind::Aggregate {
                    ty: CB_WRAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![box_h, unit_v],
                },
                CB_WRAP,
                O,
            );
            let cb_new_raw = b.op(
                dirty_bb,
                OpKind::Field {
                    base: cb_new,
                    variant: None,
                    field: 0,
                },
                JS_VAL,
                O,
            );
            let s1_d = b.op(
                dirty_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            b.effect(
                dirty_bb,
                marker(s_slotset, vec![arr, s1_d, cb_new_raw], 542),
                O,
            );
            b.terminate(
                dirty_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_new],
                }),
            );
            // Clean: read `$[1]`, wrap in `Callback`.
            let s1_c = b.op(
                clean_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let cb_old_raw = b.op(clean_bb, marker(s_slotget, vec![arr, s1_c], 543), JS_VAL, O);
            let unit_c = b.op(clean_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
            let cb_old = b.op(
                clean_bb,
                OpKind::Aggregate {
                    ty: CB_WRAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![cb_old_raw, unit_c],
                },
                CB_WRAP,
                O,
            );
            b.terminate(
                clean_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_old],
                }),
            );

            // Join: store dep copy into `$[2]` and compare `$[2] === cb.0` (just like `rows` dep!).
            let s2 = b.op(
                join_bb,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                U32,
                O,
            );
            let cb_dep_raw = b.op(
                join_bb,
                OpKind::Field {
                    base: cb_join,
                    variant: None,
                    field: 0,
                },
                JS_VAL,
                O,
            );
            let prev_dep = b.op(join_bb, marker(s_slotget, vec![arr, s2], 544), JS_VAL, O);
            let _dep_eq = b.op(
                join_bb,
                marker(s_stricteq, vec![prev_dep, cb_dep_raw], 545),
                BOOL,
                O,
            );
            b.effect(
                join_bb,
                marker(s_slotset, vec![arr, s2, cb_dep_raw], 546),
                O,
            );

            match mode {
                CompMode::PositiveHandlerReadsLatest => {
                    // Build KeyedCache `{ g: 0, a: [], ag: [], dc: 0, m: null }` in `$[3]`.
                    let s3 = b.op(
                        join_bb,
                        OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
                        U32,
                        O,
                    );
                    let kg = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_g)), REF_STR, O);
                    let ka = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
                    let kag = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_ag)), REF_STR, O);
                    let kdc = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_dc)), REF_STR, O);
                    let km = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_m)), REF_STR, O);
                    let z0 = b.op(
                        join_bb,
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                        U32,
                        O,
                    );
                    let a0 = b.op(join_bb, marker(s_arrlit, Vec::new(), 547), JS_VAL, O);
                    let ag0 = b.op(join_bb, marker(s_arrlit, Vec::new(), 548), JS_VAL, O);
                    let m0 = b.op(join_bb, marker(s_null, Vec::new(), 549), JS_VAL, O);
                    let kc = b.op(
                        join_bb,
                        marker(
                            s_objlit,
                            vec![kg, z0, ka, a0, kag, ag0, kdc, z0, km, m0],
                            550,
                        ),
                        JS_VAL,
                        O,
                    );
                    b.effect(join_bb, marker(s_slotset, vec![arr, s3, kc], 551), O);
                    let kc_got = b.op(join_bb, marker(s_slotget, vec![arr, s3], 552), JS_VAL, O);
                    let ka2 = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
                    let kc_arr = b.op(
                        join_bb,
                        marker(s_propget, vec![kc_got, ka2], 553),
                        JS_VAL,
                        O,
                    );
                    let lclos = b.op(
                        join_bb,
                        OpKind::Aggregate {
                            ty: LIST_CLOS,
                            variant: 0,
                            active_field: None,
                            fields: vec![kc_arr, cb_join],
                        },
                        LIST_CLOS,
                        O,
                    );
                    let out = b.op(
                        join_bb,
                        marker(s_boxref, vec![p_items, lclos], 554),
                        JS_VAL,
                        O,
                    );
                    b.terminate(join_bb, RTerm::Return(Some(out)));
                }
                CompMode::NegativePropsToEffect => {
                    let props = b.op(
                        join_bb,
                        OpKind::Aggregate {
                            ty: PROPS_ROW,
                            variant: 0,
                            active_field: None,
                            fields: vec![px, cb_join],
                        },
                        PROPS_ROW,
                        O,
                    );
                    let out = b.op(
                        join_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: eff_child_id,
                                link_name: s_effect_child,
                            },
                            args: vec![props],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        JS_VAL,
                        O,
                    );
                    b.terminate(join_bb, RTerm::Return(Some(out)));
                }
                CompMode::NegativeSyncBoxRef => {
                    let sclos = b.op(join_bb, OpKind::Const(ConstTree::Unit), SYNC_CLOS, O);
                    let out = b.op(
                        join_bb,
                        marker(s_boxref, vec![cb_dep_raw, sclos], 555),
                        JS_VAL,
                        O,
                    );
                    b.terminate(join_bb, RTerm::Return(Some(out)));
                }
            }
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("owner verifies")
        };

        let ok_owner = build_owner(CompMode::PositiveHandlerReadsLatest, 560);
        let bad_effect_owner = build_owner(CompMode::NegativePropsToEffect, 561);
        let bad_sync_owner = build_owner(CompMode::NegativeSyncBoxRef, 562);

        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            list_clos_id,
            ItemEntry {
                name: "list_clos".to_owned(),
                params: Some(2),
                result: Some(JS_VAL),
                arguments: vec![LIST_CLOS, U32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("action_row"),
            mk_item("action_row", action_row_id, &interns, &[]),
        );
        table.insert(
            JsName::from("action_row_keyed_cached"),
            mk_item(
                "action_row_keyed_cached",
                cached_id,
                &interns,
                &["action_row"],
            ),
        );
        table.insert(
            JsName::from("list_clos"),
            mk_item(
                "list_clos",
                list_clos_id,
                &interns,
                &["action_row_keyed_cached"],
            ),
        );
        table.insert(
            JsName::from("effect_child"),
            mk_item("effect_child", eff_child_id, &interns, &[]),
        );
        table.insert(
            JsName::from("handler_latest"),
            mk_item("handler_latest", mk_id(560), &interns, &["list_clos"]),
        );
        table.insert(
            JsName::from("props_effect_comp"),
            mk_item("props_effect_comp", mk_id(561), &interns, &["effect_child"]),
        );
        table.insert(
            JsName::from("sync_boxref_comp"),
            mk_item("sync_boxref_comp", mk_id(562), &interns, &[]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("action_row"), Ok(action_row_fn));
        funcs.insert(
            JsName::from("action_row_keyed_cached"),
            Ok(action_cached_fn),
        );
        funcs.insert(JsName::from("list_clos"), Ok(list_clos_fn));
        funcs.insert(JsName::from("effect_child"), Ok(eff_child_fn));
        funcs.insert(JsName::from("handler_latest"), Ok(ok_owner));
        funcs.insert(JsName::from("props_effect_comp"), Ok(bad_effect_owner));
        funcs.insert(JsName::from("sync_boxref_comp"), Ok(bad_sync_owner));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();

        let touched = run(&mut table, &mut funcs, &live, &items_idx);
        assert!(
            touched.contains(&JsName::from("handler_latest")),
            "Callback flowing through Props + BoxRef + KeyedCache + direct React element must stabilize"
        );
        assert!(
            !touched.contains(&JsName::from("props_effect_comp")),
            "Callback flowing through Props struct into useEffect MUST NOT stabilize"
        );
        assert!(
            !touched.contains(&JsName::from("sync_boxref_comp")),
            "Callback synchronously invoked via BoxRef during render MUST NOT stabilize"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-function JIR-R test fixture covering shared KeyedCache helpers, detached inner MemoCache, and BoxNew wrapper"
    )]
    fn stabilizes_callback_through_shared_keyed_cache_helpers_inner_memo_and_box_wrapper() {
        let mut interns = Interns::default();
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
        const UNIT: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const U32: TypeId = TypeId(3);
        const JS_VAL: TypeId = TypeId(4);
        const CB_CLOSURE: TypeId = TypeId(5);
        const ACTION_EV_CLOS: TypeId = TypeId(6);
        const REF_STR: TypeId = TypeId(7);

        let s_jsval = interns.intern_str("JsValue");
        let s_dummy = interns.intern_str("dummy");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_stricteq = interns.intern_str("mires.host.stricteq");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_arrlit = interns.intern_str("mires.host.arrlit");
        let s_null = interns.intern_str("mires.host.null");
        let s_cb1 = interns.intern_str("mires.host.callback1");
        let s_k_g = interns.intern_str("g");
        let s_k_a = interns.intern_str("a");
        let s_k_typeof = interns.intern_str("$$typeof");
        let s_k_type = interns.intern_str("type");
        let s_k_key = interns.intern_str("key");
        let s_k_ref = interns.intern_str("ref");
        let s_k_props = interns.intern_str("props");
        let s_k_onclick = interns.intern_str("onClick");

        let s_new_detached = interns.intern_str("kc_new_detached");
        let s_get_prev = interns.intern_str("kc_get_prev");
        let s_put_next = interns.intern_str("kc_put_next");
        let s_into_ev = interns.intern_str("into_event_handler");
        let s_action_cached = interns.intern_str("action_row_cached");
        let s_action_keyed = interns.intern_str("action_row_keyed_cached");
        let s_box_wrap = interns.intern_str("host_box_new_wrap");

        let c_desc = Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new("react/compiler-runtime").unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "c".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let c_bytes = interns.intern_bytes(
            c_desc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );
        let eff_desc = Descriptor {
            op: JsOp::Call {
                root: BindingRoot::Module(ModuleSpecifier::new("react").unwrap()),
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "useEffect".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let eff_bytes = interns.intern_bytes(
            eff_desc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );
        let arr_new_desc = Descriptor {
            op: JsOp::New {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "Array".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let arr_new_bytes = interns.intern_bytes(
            arr_new_desc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );
        let arr_fill_desc = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "fill".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let arr_fill_bytes = interns.intern_bytes(
            arr_fill_desc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );

        let def_of = |h: u64| DefinitionId {
            crate_id: 0,
            local_hash: h,
        };
        let mk_id = |h: u64| ItemId {
            definition: def_of(h),
            instantiation: 0,
        };

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: plain_js(UNIT, None),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: plain_js(BOOL, None),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: def_of(600),
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: CB_CLOSURE,
            name: None,
            kind: TypeKind::Closure {
                def: def_of(601),
                upvars: vec![U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(CB_CLOSURE, None),
        });
        interns.intern_type(TypeDescriptor {
            id: ACTION_EV_CLOS,
            name: None,
            kind: TypeKind::Closure {
                def: def_of(602),
                upvars: vec![U32, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(ACTION_EV_CLOS, None),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: U32,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(REF_STR, None),
        });

        let marker = |sec: StrId, args: Vec<ValueId>, h: u64| OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(h),
                link_name: s_dummy,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: sec,
                def: def_of(h),
                helpers: Vec::new(),
            }),
        };
        const O: OriginId = OriginId(0);

        let new_detached_id = mk_id(610);
        let get_prev_id = mk_id(611);
        let put_next_id = mk_id(612);
        let into_ev_id = mk_id(613);
        let action_cached_id = mk_id(614);
        let action_keyed_id = mk_id(615);
        let box_wrap_id = mk_id(616);

        // 1. `kc_new_detached() -> JsValue`: 0-arg helper returning `{ g: 0, a: [] }`.
        let new_detached_fn = {
            let mut b = FuncBuilder::new(
                new_detached_id,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let kg = b.op(e, OpKind::Const(ConstTree::Str(s_k_g)), REF_STR, O);
            let ka = b.op(e, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
            let z0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let a0 = b.op(e, marker(s_arrlit, Vec::new(), 620), JS_VAL, O);
            let obj = b.op(e, marker(s_objlit, vec![kg, z0, ka, a0], 621), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(obj)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("new_detached verifies")
        };

        // 2. Shared `kc_get_prev(arr, key) -> JsValue` returning `SlotGet(arr, key)`.
        let get_prev_fn = {
            let mut b = FuncBuilder::new(
                get_prev_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let arr = b.param(JS_VAL, O);
            let key = b.param(U32, O);
            let got = b.op(e, marker(s_slotget, vec![arr, key], 622), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(got)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("get_prev verifies")
        };

        // 3. Shared `kc_put_next(arr, key, entry) -> ()` executing `SlotSet(arr, key, entry)`.
        let put_next_fn = {
            let mut b = FuncBuilder::new(
                put_next_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32, JS_VAL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let arr = b.param(JS_VAL, O);
            let key = b.param(U32, O);
            let entry = b.param(JS_VAL, O);
            b.effect(e, marker(s_slotset, vec![arr, key, entry], 623), O);
            b.terminate(e, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("put_next verifies")
        };

        // 4. Uninlined `into_event_handler(clos) -> JsValue` calling `Callback1(clos)` and returning it.
        let into_ev_fn = {
            let mut b = FuncBuilder::new(
                into_ev_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ACTION_EV_CLOS],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let clos = b.param(ACTION_EV_CLOS, O);
            let jsfn = b.op(e, marker(s_cb1, vec![clos], 624), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(jsfn)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("into_ev verifies")
        };

        // 5. `action_row_cached(id, cb, inner_c) -> JsValue`:
        //    caches `cb` in `inner_c[0]` (dep check via StrictEq) and `jsfn` from `into_ev` in
        //    `inner_c[1]`, then builds React 19 direct element `ObjLit`.
        let action_cached_fn = {
            let mut b = FuncBuilder::new(
                action_cached_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, JS_VAL, JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let id = b.param(U32, O);
            let cb = b.param(JS_VAL, O);
            let inner_c = b.param(JS_VAL, O);
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let prev_dep = b.op(e, marker(s_slotget, vec![inner_c, c0], 625), JS_VAL, O);
            let _eq = b.op(e, marker(s_stricteq, vec![prev_dep, cb], 626), BOOL, O);
            b.effect(e, marker(s_slotset, vec![inner_c, c0, cb], 627), O);
            let ev_clos = b.op(
                e,
                OpKind::Aggregate {
                    ty: ACTION_EV_CLOS,
                    variant: 0,
                    active_field: None,
                    fields: vec![id, cb],
                },
                ACTION_EV_CLOS,
                O,
            );
            let jsfn = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: into_ev_id,
                        link_name: s_into_ev,
                    },
                    args: vec![ev_clos],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            b.effect(e, marker(s_slotset, vec![inner_c, c1, jsfn], 628), O);
            let jsfn_cached = b.op(e, marker(s_slotget, vec![inner_c, c1], 629), JS_VAL, O);
            let k_onclick = b.op(e, OpKind::Const(ConstTree::Str(s_k_onclick)), REF_STR, O);
            let btn_props = b.op(
                e,
                marker(s_objlit, vec![k_onclick, jsfn_cached], 630),
                JS_VAL,
                O,
            );
            let k_typeof = b.op(e, OpKind::Const(ConstTree::Str(s_k_typeof)), REF_STR, O);
            let k_type = b.op(e, OpKind::Const(ConstTree::Str(s_k_type)), REF_STR, O);
            let k_key = b.op(e, OpKind::Const(ConstTree::Str(s_k_key)), REF_STR, O);
            let k_ref = b.op(e, OpKind::Const(ConstTree::Str(s_k_ref)), REF_STR, O);
            let k_props = b.op(e, OpKind::Const(ConstTree::Str(s_k_props)), REF_STR, O);
            let v_null = b.op(e, marker(s_null, Vec::new(), 631), JS_VAL, O);
            let el = b.op(
                e,
                marker(
                    s_objlit,
                    vec![
                        k_typeof, v_null, k_type, v_null, k_key, v_null, k_ref, v_null, k_props,
                        btn_props,
                    ],
                    632,
                ),
                JS_VAL,
                O,
            );
            b.terminate(e, RTerm::Return(Some(el)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("action_cached verifies")
        };

        // 6. `action_row_keyed_cached(kc_arr, id, cb) -> JsValue`:
        //    calls `kc_get_prev(kc_arr, id)`, checks `prev[2] === cb`, gets/allocates `inner_c`
        //    (`prev[1][0]` or `new Array(2).fill(null)`), calls `action_row_cached(id, cb, inner_c)`,
        //    and stores `[el, [inner_c], cb]` via `kc_put_next(kc_arr, id, entry)`.
        let action_keyed_fn = {
            let mut b = FuncBuilder::new(
                action_keyed_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32, JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let kc_arr = b.param(JS_VAL, O);
            let id = b.param(U32, O);
            let cb = b.param(JS_VAL, O);
            let prev = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: get_prev_id,
                        link_name: s_get_prev,
                    },
                    args: vec![kc_arr, id],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            let c2 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                U32,
                O,
            );
            let prev_cb = b.op(e, marker(s_slotget, vec![prev, c2], 633), JS_VAL, O);
            let _eq = b.op(e, marker(s_stricteq, vec![prev_cb, cb], 634), BOOL, O);
            let reuse_bb = b.block();
            let fresh_bb = b.block();
            let render_bb = b.block();
            let inner_c = b.block_param(render_bb, JS_VAL, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: id,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(reuse_bb),
                    }],
                    default: BlockTarget::bare(fresh_bb),
                },
            );
            let c1_r = b.op(
                reuse_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let c0_r = b.op(
                reuse_bb,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let prev_subs = b.op(
                reuse_bb,
                marker(s_slotget, vec![prev, c1_r], 635),
                JS_VAL,
                O,
            );
            let old_inner = b.op(
                reuse_bb,
                marker(s_slotget, vec![prev_subs, c0_r], 636),
                JS_VAL,
                O,
            );
            b.terminate(
                reuse_bb,
                RTerm::Goto(BlockTarget {
                    block: render_bb,
                    args: vec![old_inner],
                }),
            );
            let n2 = b.op(
                fresh_bb,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                U32,
                O,
            );
            let raw_arr = b.op(
                fresh_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(637),
                        link_name: s_dummy,
                    },
                    args: vec![n2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(arr_new_bytes)),
                },
                JS_VAL,
                O,
            );
            let sent = b.op(fresh_bb, marker(s_null, Vec::new(), 638), JS_VAL, O);
            let filled = b.op(
                fresh_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(639),
                        link_name: s_dummy,
                    },
                    args: vec![raw_arr, sent],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(arr_fill_bytes)),
                },
                JS_VAL,
                O,
            );
            b.terminate(
                fresh_bb,
                RTerm::Goto(BlockTarget {
                    block: render_bb,
                    args: vec![filled],
                }),
            );
            let el = b.op(
                render_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: action_cached_id,
                        link_name: s_action_cached,
                    },
                    args: vec![id, cb, inner_c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            let subs = b.op(render_bb, marker(s_arrlit, vec![inner_c], 640), JS_VAL, O);
            let entry = b.op(
                render_bb,
                marker(s_arrlit, vec![el, subs, cb], 641),
                JS_VAL,
                O,
            );
            b.effect(
                render_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: put_next_id,
                        link_name: s_put_next,
                    },
                    args: vec![kc_arr, id, entry],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(render_bb, RTerm::Return(Some(el)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("action_keyed verifies")
        };

        // 7. Uninlined 1-op `host_box_new_wrap(clos) -> JsValue`.
        let box_wrap_fn = {
            let mut b = FuncBuilder::new(
                box_wrap_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![CB_CLOSURE],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(CB_CLOSURE, O);
            let res = b.op(e, marker(s_boxnew, vec![p], 642), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("box_wrap verifies")
        };

        // 8. Unrelated component calling the SAME shared `kc_get_prev` and passing the result into
        //    `useEffect`: proves context-sensitive return routing isolates `handler_latest`!
        let unrelated_id = mk_id(650);
        let unrelated_fn = {
            let mut b = FuncBuilder::new(
                unrelated_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let arr = b.param(JS_VAL, O);
            let k = b.param(U32, O);
            let prev = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: get_prev_id,
                        link_name: s_get_prev,
                    },
                    args: vec![arr, k],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(651),
                        link_name: s_dummy,
                    },
                    args: vec![prev],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(eff_bytes)),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("unrelated verifies")
        };

        // 9. `handler_latest(x)`: uses `host_box_new_wrap`, `kc_new_detached`, `action_row_keyed_cached`.
        let owner_id = mk_id(660);
        let owner_fn = {
            let mut b = FuncBuilder::new(
                owner_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let px = b.param(U32, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
                U32,
                O,
            );
            let arr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(661),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let dirty_bb = b.block();
            let clean_bb = b.block();
            let join_bb = b.block();
            let cb_join = b.block_param(join_bb, JS_VAL, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: px,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(clean_bb),
                    }],
                    default: BlockTarget::bare(dirty_bb),
                },
            );
            let clos = b.op(
                dirty_bb,
                OpKind::Aggregate {
                    ty: CB_CLOSURE,
                    variant: 0,
                    active_field: None,
                    fields: vec![px],
                },
                CB_CLOSURE,
                O,
            );
            let box_h = b.op(
                dirty_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: box_wrap_id,
                        link_name: s_box_wrap,
                    },
                    args: vec![clos],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            let s1_d = b.op(
                dirty_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            b.effect(dirty_bb, marker(s_slotset, vec![arr, s1_d, box_h], 662), O);
            b.terminate(
                dirty_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![box_h],
                }),
            );
            let s1_c = b.op(
                clean_bb,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let old_h = b.op(clean_bb, marker(s_slotget, vec![arr, s1_c], 663), JS_VAL, O);
            b.terminate(
                clean_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![old_h],
                }),
            );
            let s2 = b.op(
                join_bb,
                OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                U32,
                O,
            );
            let kc = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: new_detached_id,
                        link_name: s_new_detached,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            b.effect(join_bb, marker(s_slotset, vec![arr, s2, kc], 664), O);
            let kc_got = b.op(join_bb, marker(s_slotget, vec![arr, s2], 665), JS_VAL, O);
            let ka = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
            let kc_arr = b.op(join_bb, marker(s_propget, vec![kc_got, ka], 666), JS_VAL, O);
            let out = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: action_keyed_id,
                        link_name: s_action_keyed,
                    },
                    args: vec![kc_arr, px, cb_join],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            );
            b.terminate(join_bb, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("owner verifies")
        };

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("kc_new_detached"),
            mk_item("kc_new_detached", new_detached_id, &interns, &[]),
        );
        table.insert(
            JsName::from("kc_get_prev"),
            mk_item("kc_get_prev", get_prev_id, &interns, &[]),
        );
        table.insert(
            JsName::from("kc_put_next"),
            mk_item("kc_put_next", put_next_id, &interns, &[]),
        );
        table.insert(
            JsName::from("into_event_handler"),
            mk_item("into_event_handler", into_ev_id, &interns, &[]),
        );
        table.insert(
            JsName::from("action_row_cached"),
            mk_item(
                "action_row_cached",
                action_cached_id,
                &interns,
                &["into_event_handler"],
            ),
        );
        table.insert(
            JsName::from("action_row_keyed_cached"),
            mk_item(
                "action_row_keyed_cached",
                action_keyed_id,
                &interns,
                &["kc_get_prev", "kc_put_next", "action_row_cached"],
            ),
        );
        table.insert(
            JsName::from("host_box_new_wrap"),
            mk_item("host_box_new_wrap", box_wrap_id, &interns, &[]),
        );
        table.insert(
            JsName::from("unrelated_comp"),
            mk_item("unrelated_comp", unrelated_id, &interns, &["kc_get_prev"]),
        );
        table.insert(
            JsName::from("handler_latest"),
            mk_item(
                "handler_latest",
                owner_id,
                &interns,
                &[
                    "host_box_new_wrap",
                    "kc_new_detached",
                    "action_row_keyed_cached",
                ],
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("kc_new_detached"), Ok(new_detached_fn));
        funcs.insert(JsName::from("kc_get_prev"), Ok(get_prev_fn));
        funcs.insert(JsName::from("kc_put_next"), Ok(put_next_fn));
        funcs.insert(JsName::from("into_event_handler"), Ok(into_ev_fn));
        funcs.insert(JsName::from("action_row_cached"), Ok(action_cached_fn));
        funcs.insert(JsName::from("action_row_keyed_cached"), Ok(action_keyed_fn));
        funcs.insert(JsName::from("host_box_new_wrap"), Ok(box_wrap_fn));
        funcs.insert(JsName::from("unrelated_comp"), Ok(unrelated_fn));
        funcs.insert(JsName::from("handler_latest"), Ok(owner_fn));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let items_idx = ItemIndex::new();

        let touched = run(&mut table, &mut funcs, &live, &items_idx);
        assert!(
            touched.contains(&JsName::from("handler_latest")),
            "Callback through shared KeyedCache helpers + inner detached MemoCache + uninlined IntoEventHandler + HostBox::new wrapper must stabilize"
        );
        let updated = funcs
            .get(&JsName::from("handler_latest"))
            .unwrap()
            .as_ref()
            .unwrap();
        let upd_interns = table
            .get(&JsName::from("handler_latest"))
            .unwrap()
            .jir
            .interns()
            .unwrap();
        let has_2arg_boxnew = updated.blocks.iter().any(|blk| {
            blk.plain_ops.iter().any(|op| {
                call_host_intrinsic(op, upd_interns) == Some(HostIntrinsic::BoxNew)
                    && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
            })
        });
        assert!(
            has_2arg_boxnew,
            "host_box_new_wrap call must be rewritten into 2-arg BoxNew([payload, prev])"
        );
    }
}
