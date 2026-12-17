//! Whole-program and partitioned `HostUtf16` string region solver.
//!
//! When `fat_str` is inactive and universal `NativeString` (`{ s, cap }`) is enabled without
//! observed `String::capacity`, functions that never observe UTF-8 byte lengths, byte offsets,
//! byte slices, or raw UTF-8 encodings can hold `&str` and `NativeString.s` directly as
//! well-formed JavaScript UTF-16 strings (`StrWireRepr::HostUtf16`).
//!
//! Cold UTF-8 byte-requiring items (such as `core::fmt`, panic formatting, or byte-slicing
//! helpers) remain in `StrWireRepr::Bytes`, with one-way `$h2b` boundary adapters bridging
//! direct `HostUtf16 -> Bytes` calls that pass bare `&str` / `String` / `&String`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{Carrier, Func, OpKind, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::Idx;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference,
    ItemId, StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::item::LinkItem;
use crate::jir::decline::Decline;
use crate::lower::js::host::ItemIndex;
use crate::lower::js::unsize::VtableIndex;
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// How a direct `HostUtf16 -> Bytes` argument or return value is bridged by a `$h2b` adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBridgeKind {
    /// Non-string value: passed through unchanged.
    Pass,
    /// Shared `&str`: `HostUtf16 -> Bytes` via `__rt.bstr_in`, `Bytes -> HostUtf16` via `__rt.bstr_out`.
    StrRef,
    /// Owned `String` (`{ s, cap }`): converts `.s` into a fresh `{ s, cap: s.length }`.
    OwnedString,
    /// Shared `&String`: converts `.s` into a fresh `{ s, cap: s.length }` view for read-only callee.
    SharedStringRef,
}

/// Signature bridge specification for one direct `HostUtf16 -> Bytes` callee.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HostToBytesAdapter {
    pub(crate) params: Vec<HostBridgeKind>,
    pub(crate) result: HostBridgeKind,
    pub(crate) caller_location: bool,
}

/// Partitioned `HostUtf16` plan: `host_items` lower with `StrWireRepr::HostUtf16`, while remaining
/// items lower with `StrWireRepr::Bytes` and direct `H -> B` edges route through `$h2b` adapters.
#[derive(Clone, Debug, Default)]
pub(crate) struct ActiveHostStrRegion {
    pub(crate) host_items: BTreeSet<JsName>,
    pub(crate) h2b_adapters: BTreeMap<JsName, HostToBytesAdapter>,
}

/// Result of whole-program / partitioned `HostUtf16` string representation planning.
#[derive(Clone, Debug, Default)]
pub(crate) enum HostStrRegion {
    #[default]
    Disabled,
    /// Every reachable item lowers with `StrWireRepr::HostUtf16` (no `$h2b` adapters needed).
    WholeProgram,
    /// `host_items` lower with `StrWireRepr::HostUtf16`; remaining items lower with `Bytes`.
    Partitioned(Box<ActiveHostStrRegion>),
}

/// Whether `HostUtf16` string region planning is enabled (`MIRES_HOST_STR` not explicitly off).
pub(crate) fn env_enabled() -> bool {
    !std::env::var("MIRES_HOST_STR").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    })
}

fn host_str_debug_enabled() -> bool {
    std::env::var("MIRES_HOST_STR_DEBUG")
        .ok()
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "false")
}

/// Whether `ty` is owned `alloc::string::String`.
fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table
        .get(peeled)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

/// Whether `ty` is `&String` (shared reference to owned `String`).
fn is_shared_string_ref(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false
        }) if is_owned_string(table, *pointee)
    )
}

/// Whether `ty` is `core::str::iter::EncodeUtf16<'_>` (or a reference to it).
fn is_encode_utf16_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    match table.get(cur).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { name, fields },
            ..
        }) => {
            interns.str(*name) == Some("EncodeUtf16")
                && fields
                    .iter()
                    .any(|f| value::key_name(interns, f.key).as_deref() == Some("chars"))
                && fields
                    .iter()
                    .any(|f| value::key_name(interns, f.key).as_deref() == Some("extra"))
        }
        _ => false,
    }
}

/// Whether `ty` transitively carries `&str` or `String` (anything whose representation changes
/// between `StrWireRepr::Bytes` and `StrWireRepr::HostUtf16`).
pub(crate) fn ty_carries_js_str(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if value::is_const_str_ptr(table, peeled)
            || value::is_mut_str_ptr(table, peeled)
            || is_owned_string(table, peeled)
        {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } => true,
            TypeKind::Str => true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

fn bridge_kind_for_ty(table: &TypeTable, ty: TypeId) -> Option<HostBridgeKind> {
    if !ty_carries_js_str(table, ty) {
        return Some(HostBridgeKind::Pass);
    }
    if value::is_const_str_ptr(table, ty) {
        return Some(HostBridgeKind::StrRef);
    }
    if is_owned_string(table, ty) {
        return Some(HostBridgeKind::OwnedString);
    }
    if is_shared_string_ref(table, ty) {
        return Some(HostBridgeKind::SharedStringRef);
    }
    None
}

fn static_item_ty(item: &LinkItem) -> Option<TypeId> {
    match item.jir.body()? {
        Body::Static(s) => Some(s.ty),
        _ => None,
    }
}

fn find_def_op(func: &Func, v: ValueId) -> Option<&mires_jir_ssa::repr::Op> {
    for block in func.blocks.iter() {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn is_const_zero(func: &Func, v: ValueId) -> bool {
    let mut cur = v;
    for _ in 0..6 {
        let Some(op) = find_def_op(func, cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
            _ => return false,
        }
    }
    false
}

/// True when `len_val` (result of `StrLen`/`StringLen`/`NativeStrLen`/`PtrMetadata`) is ONLY ever
/// observed for emptiness (`== 0`, `!= 0`, `> 0`, `<= 0`, or single-arm `Switch` on `0`).
fn len_used_only_for_empty_check(func: &Func, len_val: ValueId) -> bool {
    let mut worklist = vec![len_val];
    let mut seen = BTreeSet::new();
    seen.insert(len_val);

    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: bin_op, l, r, ..
                    } => {
                        let ok = match bin_op {
                            BinaryOp::Eq | BinaryOp::Ne => {
                                (*l == v && is_const_zero(func, *r))
                                    || (*r == v && is_const_zero(func, *l))
                            }
                            BinaryOp::Gt | BinaryOp::Le => *l == v && is_const_zero(func, *r),
                            BinaryOp::Lt | BinaryOp::Ge => *r == v && is_const_zero(func, *l),
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v && cases.len() == 1 && cases[0].value == 0 => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Computes blocks that lie inside at least one natural loop (conservative back-edge reachability
/// via iterative DFS).
fn blocks_in_loops(func: &Func) -> BTreeSet<RBlockId> {
    let mut in_loop = BTreeSet::new();
    let n = func.blocks.len();
    if n == 0 {
        return in_loop;
    }
    let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); n];
    for (idx, block) in func.blocks.iter().enumerate() {
        let bid = RBlockId::new(idx);
        block.term.for_each_target(|t| {
            preds[t.block.index()].push(bid);
        });
    }
    let mut state = vec![0u8; n]; // 0=unvisited, 1=on-stack, 2=done
    let mut stack: Vec<(RBlockId, Vec<RBlockId>, usize)> = Vec::new();
    let push_node =
        |bid: RBlockId, state: &mut [u8], stack: &mut Vec<(RBlockId, Vec<RBlockId>, usize)>| {
            state[bid.index()] = 1;
            let mut succs = Vec::new();
            func.blocks[bid]
                .term
                .for_each_target(|t| succs.push(t.block));
            stack.push((bid, succs, 0));
        };
    push_node(RBlockId::new(0), &mut state, &mut stack);
    let mut back_edges: Vec<(RBlockId, RBlockId)> = Vec::new();
    while let Some((bid, succs, next_i)) = stack.last_mut() {
        let cur_bid = *bid;
        if *next_i < succs.len() {
            let succ = succs[*next_i];
            *next_i += 1;
            match state[succ.index()] {
                0 => push_node(succ, &mut state, &mut stack),
                1 => back_edges.push((cur_bid, succ)),
                _ => {}
            }
        } else {
            state[cur_bid.index()] = 2;
            stack.pop();
        }
    }
    for (latch, header) in back_edges {
        in_loop.insert(header);
        if in_loop.insert(latch) {
            let mut wl = vec![latch];
            while let Some(b) = wl.pop() {
                if b == header {
                    continue;
                }
                for &p in &preds[b.index()] {
                    if in_loop.insert(p) {
                        wl.push(p);
                    }
                }
            }
        }
    }
    in_loop
}

/// Computes blocks that unconditionally diverge (`Throw` / `Unreachable` / all successors diverge).
fn diverging_blocks(func: &Func) -> BTreeSet<RBlockId> {
    let mut div = BTreeSet::new();
    for (idx, block) in func.blocks.iter().enumerate() {
        if matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable) {
            div.insert(RBlockId::new(idx));
        }
    }
    loop {
        let mut changed = false;
        for (idx, block) in func.blocks.iter().enumerate() {
            let bid = RBlockId::new(idx);
            if div.contains(&bid) {
                continue;
            }
            let mut has_succ = false;
            let mut all_div = true;
            block.term.for_each_target(|t| {
                has_succ = true;
                if !div.contains(&t.block) {
                    all_div = false;
                }
            });
            if has_succ && all_div && !matches!(block.term, RTerm::Return(_)) {
                div.insert(bid);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    div
}

/// Whether `std_op` unconditionally requires `StrWireRepr::Bytes`.
fn std_op_requires_bytes(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
) -> bool {
    use StandardOperation as S;
    match op {
        S::StrByteAt
        | S::StrSliceUnchecked
        | S::StrIndex
        | S::StrGet
        | S::StrIsCharBoundary
        | S::StrFind
        | S::StrRFind
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeStrTruncate
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrCapacity
        | S::NativeStrRepeat
        | S::StringCapacity => true,

        S::StrLen | S::StringLen | S::NativeStrLen => {
            !result.is_some_and(|res| len_used_only_for_empty_check(func, res))
        }

        // `slice::sort` on `&str`/`String` currently compares using JS `<` (UTF-8 byte order).
        S::SliceSort => args
            .first()
            .is_some_and(|&a| ty_carries_js_str(table, func.values[a].ty)),

        // `BTreeMap` ordered operations on `&str`/`String` rely on UTF-8 code-unit `<`.
        S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::BTreeMapIter
        | S::BTreeMapKeys
        | S::BTreeMapValues
        | S::BTreeMapIntoIter
        | S::BTreeMapClone
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault => {
            args.iter()
                .any(|&a| ty_carries_js_str(table, func.values[a].ty))
                || result.is_some_and(|r| ty_carries_js_str(table, func.values[r].ty))
        }

        // `core::fmt` ops not claimed by `Carrier::FmtKernel` execute byte-oriented formatting.
        S::FormatArgsNew
        | S::FormatArgsToString
        | S::StringFmtWriteFmt
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar => {
            let is_fmt_kernel = result
                .is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel);
            !is_fmt_kernel
        }

        _ => false,
    }
}

/// Standard operations intercepted completely at the call site in `HostUtf16` mode (their Rust
/// fallback bodies are never entered when lowered in `HostUtf16`).
fn is_host_native_intercepted_op(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
) -> bool {
    use StandardOperation as S;
    match op {
        S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::StringAsStr
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::StrEq
        | S::StrCmp
        | S::StrPartialCmp
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrIsAscii
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrContains
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrLen => true,
        S::FormatArgsNew | S::FormatArgsToString => {
            result.is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel)
        }
        _ => false,
    }
}

fn is_encode_utf16_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::StrEncodeUtf16
            | StandardOperation::EncodeUtf16Next
            | StandardOperation::EncodeUtf16SizeHint
            | StandardOperation::EncodeUtf16Count
            | StandardOperation::VecFromEncodeUtf16
            | StandardOperation::VecExtendEncodeUtf16
    )
}

struct FuncScan {
    requires_bytes: bool,
    has_host_win: bool,
    touches_str: bool,
    /// Direct calls `(callee_name, in_loop_non_diverging)`.
    direct_calls: Vec<(JsName, bool)>,
    /// Functions invoked indirectly through `HostPayload::helpers()`, `OpKind::Host` closures /
    /// coroutines (`try_catch`, `JsFn`, `future_to_promise`, `host_spawn`), or non-direct
    /// `item.refs` that share closure/coroutine representations and cannot be bridged by `$h2b`.
    coupled_items: BTreeSet<JsName>,
    /// String-carrying `repr_bodies` (`NativeBody`) callees called by this function.
    str_repr_callees: BTreeSet<JsName>,
    /// String-carrying nominal ADT `TypeId`s appearing in `repr_bodies` signatures (e.g.
    /// `HashMap<String, V>`), so callers of different methods on the same native collection share
    /// one consistent string wire representation.
    str_repr_types: BTreeSet<TypeId>,
    /// Function-pointer targets with string-carrying signatures referenced in constants/casts.
    str_fn_ptrs: BTreeSet<JsName>,
    /// Referenced statics that carry `str`/`String`.
    str_statics: BTreeSet<JsName>,
}

fn sig_carries_js_str(item: &LinkItem) -> bool {
    item.jir
        .fn_signature()
        .zip(item.jir.interns())
        .is_some_and(|(sig, ci)| {
            ty_carries_js_str(&ci.types, sig.result)
                || sig
                    .arguments
                    .iter()
                    .any(|&a| ty_carries_js_str(&ci.types, a))
        })
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass scan over all SSA op kinds for HostUtf16 region safety and boundary calls"
)]
fn scan_func(
    item: &LinkItem,
    func: &Func,
    table_map: &BTreeMap<JsName, LinkItem>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    item_index: &ItemIndex,
) -> FuncScan {
    let mut scan = FuncScan {
        requires_bytes: false,
        has_host_win: false,
        touches_str: false,
        direct_calls: Vec::new(),
        coupled_items: BTreeSet::new(),
        str_repr_callees: BTreeSet::new(),
        str_repr_types: BTreeSet::new(),
        str_fn_ptrs: BTreeSet::new(),
        str_statics: BTreeSet::new(),
    };
    let mut direct_or_intercepted_names: BTreeSet<JsName> = BTreeSet::new();
    let Some(interns) = item.jir.interns() else {
        scan.requires_bytes = true;
        return scan;
    };
    let types = &interns.types;

    // Exported JS functions with string params/returns directly benefit from HostUtf16.
    if item.linkage.is_exported() {
        let sig_has_str = ty_carries_js_str(types, func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|&t| ty_carries_js_str(types, t));
        if sig_has_str {
            scan.touches_str = true;
            scan.has_host_win = true;
        }
    }
    // Functions taking or returning `EncodeUtf16` cannot use HostUtf16's custom iterator layout
    // across arbitrary boundaries.
    if is_encode_utf16_ty(types, interns, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| is_encode_utf16_ty(types, interns, t))
    {
        scan.requires_bytes = true;
    }

    for v in func.values.iter() {
        if ty_carries_js_str(types, v.ty) {
            scan.touches_str = true;
            break;
        }
    }

    let in_loop = blocks_in_loops(func);
    let div_blocks = diverging_blocks(func);

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = RBlockId::new(b_idx);
        let hot_non_div = in_loop.contains(&bid) && !div_blocks.contains(&bid);

        for op in block.all_ops() {
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let ty = func.values[*v].ty;
                    if value::is_const_str_ptr(types, ty) || value::is_mut_str_ptr(types, ty) {
                        let empty_only = op
                            .result
                            .is_some_and(|r| len_used_only_for_empty_check(func, r));
                        if !empty_only {
                            scan.requires_bytes = true;
                        }
                    }
                }
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    let touches = ty_carries_js_str(types, *from) || ty_carries_js_str(types, *to);
                    if touches {
                        let same_str_kind = (value::is_const_str_ptr(types, *from)
                            && value::is_const_str_ptr(types, *to))
                            || (is_owned_string(types, *from) && is_owned_string(types, *to));
                        if !matches!(kind, CastKind::Subtype) && !same_str_kind {
                            scan.requires_bytes = true;
                        }
                    }
                    if matches!(kind, CastKind::PointerCoercion) {
                        let peeled_src = types.peeled(func.values[*v].ty);
                        let shim = match types.get(peeled_src).map(|d| &d.kind) {
                            Some(TypeKind::FnDef { instance, .. }) => *instance,
                            Some(TypeKind::Closure {
                                fn_pointer_shim, ..
                            }) => *fn_pointer_shim,
                            _ => None,
                        };
                        if let Some(d) = shim {
                            if let Some(fname) = interns.str(d.link_name) {
                                let jn = JsName::new(fname.to_owned());
                                if table_map.get(&jn).is_some_and(sig_carries_js_str) {
                                    scan.str_fn_ptrs.insert(jn);
                                }
                            }
                        }
                    }
                }
                OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                    let base_ty = func.values[*base].ty;
                    if is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty)
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(base),
                    path,
                    ..
                } => {
                    let base_ty = func.values[*base].ty;
                    if (is_owned_string(types, base_ty)
                        || is_encode_utf16_ty(types, interns, base_ty))
                        && !path.is_empty()
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } => {
                    let cell_ty = func.cells[*cell].ty;
                    if (is_owned_string(types, cell_ty)
                        || is_encode_utf16_ty(types, interns, cell_ty))
                        && !path.is_empty()
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::Const(tree) => {
                    let _ = visit_const_tree_refs(tree, &mut |r| {
                        match r {
                            ConstTreeRef::Global(GlobalReference::Static(stat))
                            | ConstTreeRef::StaticAccess(stat) => {
                                if let Some(s) = interns.str(stat.link_name) {
                                    let sname = JsName::new(s.to_owned());
                                    if table_map
                                        .get(&sname)
                                        .and_then(|si| static_item_ty(si).zip(si.jir.interns()))
                                        .is_some_and(|(sty, si)| ty_carries_js_str(&si.types, sty))
                                    {
                                        scan.str_statics.insert(sname);
                                    }
                                }
                            }
                            ConstTreeRef::Global(GlobalReference::Function(target)) => {
                                if let Some(f) = interns.str(target.link_name) {
                                    let fname = JsName::new(f.to_owned());
                                    if table_map.get(&fname).is_some_and(sig_carries_js_str) {
                                        scan.str_fn_ptrs.insert(fname);
                                    }
                                }
                            }
                            _ => {}
                        }
                        ControlFlow::<()>::Continue(())
                    });
                }
                OpKind::Host { payload, args, .. } => {
                    for (_, helper) in payload.helpers() {
                        if let Some(hname) = interns.str(helper.link_name) {
                            scan.coupled_items.insert(JsName::new(hname.to_owned()));
                        }
                    }
                    for &a in args {
                        let peeled = types.peeled(func.values[a].ty);
                        let def = match value::kind(types, peeled) {
                            Some(TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. }) => {
                                Some(*def)
                            }
                            _ => None,
                        };
                        if let Some(definition) = def {
                            let cid = ItemId {
                                definition,
                                instantiation: peeled.0,
                            };
                            if let Some(entry) = item_index.get(&cid) {
                                scan.coupled_items.insert(JsName::new(entry.name.clone()));
                            }
                        }
                    }
                    if args
                        .iter()
                        .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                    {
                        scan.touches_str = true;
                        scan.has_host_win = true;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    let touches_encode_u16 = args
                        .iter()
                        .any(|&a| is_encode_utf16_ty(types, interns, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| is_encode_utf16_ty(types, interns, func.values[r].ty));
                    let is_known_encode_op = matches!(
                        semantic,
                        CallSemantic::Standard(std_op) if is_encode_utf16_op(*std_op)
                    );
                    if touches_encode_u16 && !is_known_encode_op {
                        scan.requires_bytes = true;
                    }

                    match callee {
                        RCallee::Direct {
                            item: cid,
                            link_name,
                        } => {
                            let cname = item_index
                                .get(cid)
                                .map(|e| JsName::new(e.name.clone()))
                                .or_else(|| {
                                    interns.str(*link_name).map(|s| JsName::new(s.to_owned()))
                                });
                            let Some(cname) = cname else {
                                scan.requires_bytes = true;
                                continue;
                            };
                            if let CallSemantic::Standard(std_op) = semantic {
                                if std_op_requires_bytes(*std_op, args, op.result, func, types) {
                                    scan.requires_bytes = true;
                                    continue;
                                }
                                if matches!(
                                    std_op,
                                    StandardOperation::StrToLowercase
                                        | StandardOperation::StrToUppercase
                                        | StandardOperation::StrFromUtf16
                                        | StandardOperation::VecFromEncodeUtf16
                                        | StandardOperation::VecExtendEncodeUtf16
                                ) {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                if is_host_native_intercepted_op(*std_op, args, op.result, func) {
                                    direct_or_intercepted_names.insert(cname);
                                    continue;
                                }
                            }
                            if let CallSemantic::Host(payload) = semantic {
                                direct_or_intercepted_names.insert(cname);
                                for (_, helper) in payload.helpers() {
                                    if let Some(hname) = interns.str(helper.link_name) {
                                        scan.coupled_items.insert(JsName::new(hname.to_owned()));
                                    }
                                }
                                for &a in args {
                                    let peeled = types.peeled(func.values[a].ty);
                                    let def = match value::kind(types, peeled) {
                                        Some(
                                            TypeKind::Closure { def, .. }
                                            | TypeKind::FnDef { def, .. },
                                        ) => Some(*def),
                                        _ => None,
                                    };
                                    if let Some(definition) = def {
                                        let cid = ItemId {
                                            definition,
                                            instantiation: peeled.0,
                                        };
                                        if let Some(entry) = item_index.get(&cid) {
                                            scan.coupled_items
                                                .insert(JsName::new(entry.name.clone()));
                                        }
                                    }
                                }
                                if args
                                    .iter()
                                    .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                    || op.result.is_some_and(|r| {
                                        ty_carries_js_str(types, func.values[r].ty)
                                    })
                                {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                continue;
                            }
                            if let Some(target_item) = table_map.get(&cname) {
                                if matches!(
                                    target_item.jir.semantic(),
                                    Some(
                                        BodySemantic::JsExportOut
                                            | BodySemantic::JsMarshalToJs
                                            | BodySemantic::JsMarshalFromJs
                                            | BodySemantic::JsCodecToJs
                                            | BodySemantic::JsCodecFromJs
                                    )
                                ) && (args
                                    .iter()
                                    .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                    || op.result.is_some_and(|r| {
                                        ty_carries_js_str(types, func.values[r].ty)
                                    }))
                                {
                                    scan.has_host_win = true;
                                    scan.touches_str = true;
                                }
                                if repr_bodies.contains_key(&cname) {
                                    let deref_peel =
                                        |ci: &crate::jir::interns::Interns, t: TypeId| {
                                            let p = ci.types.peeled(t);
                                            match ci.types.get(p).map(|d| &d.kind) {
                                                Some(
                                                    TypeKind::Reference { pointee, .. }
                                                    | TypeKind::RawPointer { pointee, .. },
                                                ) => ci.types.peeled(*pointee),
                                                _ => p,
                                            }
                                        };
                                    let mut is_btree_str = false;
                                    let mut repr_str_adts = Vec::new();
                                    if let Some((sig, ci)) = target_item
                                        .jir
                                        .fn_signature()
                                        .zip(target_item.jir.interns())
                                    {
                                        for &t in
                                            sig.arguments.iter().chain(std::iter::once(&sig.result))
                                        {
                                            let p = deref_peel(ci, t);
                                            if !ty_carries_js_str(&ci.types, p) {
                                                continue;
                                            }
                                            if let Some(d) = ci.types.get(p) {
                                                if d.candidate()
                                                    == RepresentationCandidate::BTreeMap
                                                    || matches!(
                                                        d.boundary_kind(),
                                                        BoundaryKind::BTreeMap
                                                            | BoundaryKind::BTreeSet
                                                    )
                                                {
                                                    is_btree_str = true;
                                                }
                                                if matches!(d.kind, TypeKind::Adt { .. }) {
                                                    repr_str_adts.push(p);
                                                }
                                            }
                                        }
                                    }
                                    if is_btree_str {
                                        scan.requires_bytes = true;
                                    } else if sig_carries_js_str(target_item) {
                                        scan.str_repr_callees.insert(cname.clone());
                                        scan.str_repr_types.extend(repr_str_adts);
                                    }
                                    direct_or_intercepted_names.insert(cname);
                                    continue;
                                }
                            }
                            direct_or_intercepted_names.insert(cname.clone());
                            scan.direct_calls.push((cname, hot_non_div));
                        }
                        RCallee::Virtual { .. } | RCallee::Indirect { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.requires_bytes = true;
                            }
                        }
                        RCallee::Foreign { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.has_host_win = true;
                                scan.touches_str = true;
                            }
                        }
                        RCallee::Runtime { .. } => {
                            if args
                                .iter()
                                .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                                || op
                                    .result
                                    .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
                            {
                                scan.requires_bytes = true;
                            }
                        }
                        RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name: sym, args, ..
                } => {
                    let iname = interns.str(*sym).unwrap_or("");
                    let harmless = matches!(
                        iname,
                        "needs_drop" | "size_of" | "align_of" | "min_align_of"
                    );
                    if !harmless
                        && (args
                            .iter()
                            .any(|&a| ty_carries_js_str(types, func.values[a].ty))
                            || op
                                .result
                                .is_some_and(|r| ty_carries_js_str(types, func.values[r].ty)))
                    {
                        scan.requires_bytes = true;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::Direct(target) => {
                        if let Some(dn) = interns.str(target.link_name) {
                            let dname = JsName::new(dn.to_owned());
                            direct_or_intercepted_names.insert(dname.clone());
                            if !repr_bodies.contains_key(&dname) {
                                scan.direct_calls.push((dname, hot_non_div));
                            }
                        }
                    }
                    DropGlue::Dynamic => {
                        scan.requires_bytes = true;
                    }
                    DropGlue::None => {}
                },
                _ => {}
            }
        }
    }

    // Any function in `item.refs` that is NOT invoked through `RCallee::Direct` / `DropGlue::Direct`
    // (e.g. a closure body passed to `OpKind::Host(TryCatch)` or `JsFn::from_fn`, a coroutine poll
    // or drop glue passed to `future_to_promise`/`host_spawn`, or a non-direct callback) shares
    // closure/coroutine representations directly with `item` and cannot be bridged by `$h2b`.
    for ref_name in &item.refs {
        if direct_or_intercepted_names.contains(ref_name) || repr_bodies.contains_key(ref_name) {
            continue;
        }
        if table_map
            .get(ref_name)
            .is_some_and(|ti| ti.jir.fn_signature().is_some())
        {
            scan.coupled_items.insert(ref_name.clone());
        }
    }

    scan
}

/// Computes whether the program (or a cleanly partitioned region of it) can lower `&str` and
/// `NativeString.s` as well-formed JS UTF-16 strings (`StrWireRepr::HostUtf16`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "matches compute_fat_region signature and runs whole-program HostUtf16 fixpoint"
)]
pub(crate) fn compute_host_str_region<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    item_index: &ItemIndex,
    _vtables: &VtableIndex,
    _extra_roots: &[String],
    native_string_enabled: bool,
    string_capacity_observed: bool,
) -> HostStrRegion {
    if !native_string_enabled || string_capacity_observed || !env_enabled() {
        return HostStrRegion::Disabled;
    }

    let mut scans: BTreeMap<JsName, FuncScan> = BTreeMap::new();
    let mut bytes_items: BTreeSet<JsName> = BTreeSet::new();

    for (name, res) in funcs {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        match res {
            Ok(f) => {
                let scan = scan_func(item, f.borrow(), table, repr_bodies, item_index);
                if scan.requires_bytes {
                    bytes_items.insert(name.clone());
                }
                scans.insert(name.clone(), scan);
            }
            Err(_) => {
                if sig_carries_js_str(item) {
                    bytes_items.insert(name.clone());
                }
            }
        }
    }

    // Collect string-carrying statics and vtable methods.
    let mut static_str_items: BTreeSet<JsName> = BTreeSet::new();
    let mut vtable_str_fns: BTreeSet<JsName> = BTreeSet::new();
    for (name, item) in table {
        if let Some(sty) = static_item_ty(item) {
            if item
                .jir
                .interns()
                .is_some_and(|si| ty_carries_js_str(&si.types, sty))
            {
                static_str_items.insert(name.clone());
                bytes_items.insert(name.clone());
            }
        }
        if let Some(Body::Vtable(vt)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                let concrete_has_str = ty_carries_js_str(&interns.types, vt.concrete);
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(mname) = interns.str(dg.link_name) {
                        let jn = JsName::new(mname.to_owned());
                        if concrete_has_str || table.get(&jn).is_some_and(sig_carries_js_str) {
                            vtable_str_fns.insert(jn);
                        }
                    }
                }
                for m in &vt.methods {
                    if let VtableMethod::Method(target) = m {
                        if let Some(mname) = interns.str(target.link_name) {
                            let jn = JsName::new(mname.to_owned());
                            if concrete_has_str || table.get(&jn).is_some_and(sig_carries_js_str) {
                                vtable_str_fns.insert(jn);
                            }
                        }
                    }
                }
            }
        }
    }

    for scan in scans.values() {
        vtable_str_fns.extend(scan.str_fn_ptrs.iter().cloned());
    }

    let bridge_spec = |callee: &JsName| -> Option<HostToBytesAdapter> {
        let item = table.get(callee)?;
        let sig = item.jir.fn_signature()?;
        let interns = item.jir.interns()?;
        let types = &interns.types;
        if sig.abi.spread.is_some() {
            return None;
        }
        let mut params = Vec::with_capacity(sig.arguments.len());
        for &arg_ty in &sig.arguments {
            params.push(bridge_kind_for_ty(types, arg_ty)?);
        }
        let result = bridge_kind_for_ty(types, sig.result)?;
        Some(HostToBytesAdapter {
            params,
            result,
            caller_location: sig.abi.caller_location,
        })
    };

    let callee_carries_str = |callee: &JsName| -> bool {
        table
            .get(callee)
            .and_then(|item| item.jir.fn_signature().zip(item.jir.interns()))
            .is_some_and(|(sig, ci)| {
                sig.abi.caller_location
                    || ty_carries_js_str(&ci.types, sig.result)
                    || sig
                        .arguments
                        .iter()
                        .any(|&a| ty_carries_js_str(&ci.types, a))
            })
    };

    // Fixpoint closure enforcing one-way `H -> B`, uniform `JsExport`, static/repr sharing, and
    // non-hot bridgeability.
    loop {
        let mut changed = false;

        if !bytes_items.is_empty() {
            for vn in &vtable_str_fns {
                if bytes_items.insert(vn.clone()) {
                    changed = true;
                }
            }
        }

        let mut bytes_statics: BTreeSet<JsName> = static_str_items.clone();
        let mut bytes_repr_callees: BTreeSet<JsName> = BTreeSet::new();
        let mut bytes_repr_types: BTreeSet<TypeId> = BTreeSet::new();
        for b in &bytes_items {
            if let Some(s) = scans.get(b) {
                bytes_statics.extend(s.str_statics.iter().cloned());
                bytes_repr_callees.extend(s.str_repr_callees.iter().cloned());
                bytes_repr_types.extend(s.str_repr_types.iter().copied());
            }
        }

        for (caller, scan) in &scans {
            if !bytes_items.contains(caller) {
                if scan.str_statics.iter().any(|st| bytes_statics.contains(st))
                    || scan
                        .str_repr_callees
                        .iter()
                        .any(|rc| bytes_repr_callees.contains(rc))
                    || scan
                        .str_repr_types
                        .iter()
                        .any(|rt| bytes_repr_types.contains(rt))
                    || scan.coupled_items.iter().any(|ci| bytes_items.contains(ci))
                {
                    bytes_items.insert(caller.clone());
                    changed = true;
                    continue;
                }
                for (callee, hot_non_div) in &scan.direct_calls {
                    if !bytes_items.contains(callee) || !callee_carries_str(callee) {
                        continue;
                    }
                    if *hot_non_div || bridge_spec(callee).is_none() {
                        bytes_items.insert(caller.clone());
                        changed = true;
                        break;
                    }
                }
            } else {
                for coupled in &scan.coupled_items {
                    if !bytes_items.contains(coupled) && scans.contains_key(coupled) {
                        bytes_items.insert(coupled.clone());
                        changed = true;
                    }
                }
                for (callee, _) in &scan.direct_calls {
                    if !bytes_items.contains(callee)
                        && scans.contains_key(callee)
                        && callee_carries_str(callee)
                    {
                        bytes_items.insert(callee.clone());
                        changed = true;
                    }
                }
            }
        }

        // Keep all `#[js_export]` and marshal/codec items in one uniform `StrWireRepr` so
        // `MarshalRecorder` (which keys hoisted helpers on `(TypeId, ConvertMode)`) never mixes
        // `Bytes` and `HostUtf16` helpers across the same module.
        let is_marshal_or_export = |name: &JsName| {
            table.get(name).is_some_and(|i| {
                matches!(
                    i.jir.semantic(),
                    Some(
                        BodySemantic::JsExport
                            | BodySemantic::JsExportOut
                            | BodySemantic::JsMarshalToJs
                            | BodySemantic::JsMarshalFromJs
                            | BodySemantic::JsCodecToJs
                            | BodySemantic::JsCodecFromJs
                    )
                )
            })
        };
        let any_bytes_marshal = bytes_items.iter().any(&is_marshal_or_export);
        if any_bytes_marshal {
            for name in scans.keys() {
                if !bytes_items.contains(name) && is_marshal_or_export(name) {
                    bytes_items.insert(name.clone());
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    let mut host_items: BTreeSet<JsName> = BTreeSet::new();
    let mut has_any_win = false;
    for (name, scan) in &scans {
        if !bytes_items.contains(name) {
            host_items.insert(name.clone());
            if scan.has_host_win {
                has_any_win = true;
            }
        }
    }

    if !has_any_win || host_items.is_empty() {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] disabled: host_items={} bytes_items={} has_win={has_any_win}",
                host_items.len(),
                bytes_items.len()
            );
        }
        return HostStrRegion::Disabled;
    }

    let mut h2b_adapters: BTreeMap<JsName, HostToBytesAdapter> = BTreeMap::new();
    for name in &host_items {
        if let Some(scan) = scans.get(name) {
            for (callee, _) in &scan.direct_calls {
                if bytes_items.contains(callee) && callee_carries_str(callee) {
                    if let Some(spec) = bridge_spec(callee) {
                        let needs_conv = spec.caller_location
                            || spec.result != HostBridgeKind::Pass
                            || spec.params.iter().any(|&p| p != HostBridgeKind::Pass);
                        if needs_conv {
                            h2b_adapters.insert(callee.clone(), spec);
                        }
                    } else {
                        return HostStrRegion::Disabled;
                    }
                }
            }
        }
    }

    let any_bytes_str_item = bytes_items.iter().any(|b| {
        scans.get(b).is_some_and(|s| s.touches_str)
            || table
                .get(b)
                .and_then(|i| static_item_ty(i).zip(i.jir.interns()))
                .is_some_and(|(sty, si)| ty_carries_js_str(&si.types, sty))
    });

    if !any_bytes_str_item && h2b_adapters.is_empty() {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] whole-program HostUtf16 ({} funcs)",
                host_items.len()
            );
        }
        return HostStrRegion::WholeProgram;
    }

    if host_str_debug_enabled() {
        eprintln!(
            "[host-str] partitioned HostUtf16: host_items={} bytes_items={} adapters={}",
            host_items.len(),
            bytes_items.len(),
            h2b_adapters.len()
        );
    }

    HostStrRegion::Partitioned(Box::new(ActiveHostStrRegion {
        host_items,
        h2b_adapters,
    }))
}
