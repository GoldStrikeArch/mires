//! Direct `StandardOperation::F64SpecToString` lowering for unpadded `<f64 as Display>::fmt` into an empty `String`.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, Func, RCallee, VerifiedFunc};
use crate::lower::js::host::ItemIndex;

use super::{field_key_name, item_index_crate_is_core};

pub(super) struct FuncDefInfo<'a> {
    defs: Vec<Option<&'a mires_jir_ssa::repr::Op>>,
    mutated: Vec<bool>,
}

impl<'a> FuncDefInfo<'a> {
    pub(super) fn def(
        &self,
        v: mires_jir_ssa::repr::ValueId,
    ) -> Option<&'a mires_jir_ssa::repr::Op> {
        self.defs.get(v.0 as usize).copied().flatten()
    }

    pub(super) fn is_mutated(&self, v: mires_jir_ssa::repr::ValueId) -> bool {
        self.mutated.get(v.0 as usize).copied().unwrap_or(true)
    }
}

pub(super) fn build_func_def_info(func: &Func) -> FuncDefInfo<'_> {
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::DropGlue;

    let mut defs = vec![None; func.values.len()];
    let mut mutated = vec![false; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
            match &op.kind {
                OpKind::SetField { base: v, .. }
                | OpKind::SetDiscriminant { base: v, .. }
                | OpKind::BorrowView {
                    root: Root::Value(v),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    if let Some(slot) = mutated.get_mut(v.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if let Some(slot) = mutated.get_mut(v.0 as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }
    }
    FuncDefInfo { defs, mutated }
}

pub(super) fn func_const_scalar_u128(
    func: &Func,
    info: &FuncDefInfo<'_>,
    mut v: mires_jir_ssa::repr::ValueId,
) -> Option<(u128, mires_object::jir::types::IntWidth)> {
    use mires_jir_ssa::repr::{Carrier, OpKind};
    use mires_object::jir::semantic::ConstTree;

    for _ in 0..8 {
        // In-place writes (`SetField`/`SetDiscriminant`) or address-taking views invalidate
        // treating an SSA value (or any `Copy`/`Move` source it aliases) as its initial scalar.
        if info.is_mutated(v) || func.values[v].carrier != Carrier::Baseline {
            return None;
        }
        let op = info.def(v)?;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Const(ConstTree::Scalar { bits, width }) => return Some((*bits, *width)),
            _ => return None,
        }
    }
    None
}

fn is_formatter_struct_ty(interns: &crate::jir::Interns, ty: mires_object::jir::TypeId) -> bool {
    use mires_object::jir::types::{AdtKind, TypeKind};
    let peeled = interns.types.peeled(ty);
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    }) = interns.types.get(peeled).map(|d| &d.kind)
    else {
        return false;
    };
    if interns.str(*name) != Some("Formatter") {
        return false;
    }
    let mut has_options = false;
    let mut has_buf = false;
    for f in fields {
        if interns.types.is_zst(f.ty) {
            continue;
        }
        match field_key_name(interns, f.key) {
            Some("options") => has_options = true,
            Some("buf") => has_buf = true,
            _ => return false,
        }
    }
    has_options && has_buf
}

pub(super) fn has_f64_display_fmt_sig(func: &Func, interns: &crate::jir::Interns) -> bool {
    use mires_object::jir::types::{FloatWidth, TypeKind};

    if func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.sig.arguments.len() != 2
    {
        return false;
    }
    let types = &interns.types;
    let arg0_ok = matches!(
        types.get(types.peeled(func.sig.arguments[0])).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, mutable: false })
            if matches!(
                types.get(types.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Float(FloatWidth::F64))
            )
    );
    let arg1_ok = matches!(
        types.get(types.peeled(func.sig.arguments[1])).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, mutable: true })
            if is_formatter_struct_ty(interns, *pointee)
    );
    arg0_ok && arg1_ok
}

fn is_verified_f64_display_fmt_body(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
) -> bool {
    use mires_jir_ssa::repr::OpKind;

    if !has_f64_display_fmt_sig(func, interns) {
        return false;
    }
    let def_info = build_func_def_info(func);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                args,
                ..
            } = &op.kind
            {
                if args.len() == 5
                    && items.get(item).is_some_and(|e| {
                        e.is_core
                            && crate::lower::js::emit::names_lang_fn(&e.name, "mires_pad_float")
                    })
                    && func_const_scalar_u128(func, &def_info, args[2]).map(|(b, _)| b) == Some(0)
                    && func_const_scalar_u128(func, &def_info, args[3]).map(|(b, _)| b) == Some(1)
                    && func_const_scalar_u128(func, &def_info, args[4]).map(|(b, _)| b) == Some(0)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_default_fmt_options_val(
    func: &Func,
    interns: &crate::jir::Interns,
    info: &FuncDefInfo<'_>,
    mut v: mires_jir_ssa::repr::ValueId,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};
    const DEFAULT_FMT_FLAGS: u128 = ((' ' as u32) | (3 << 29)) as u128;

    let types = &interns.types;
    for _ in 0..8 {
        if info.is_mutated(v) {
            return false;
        }
        let Some(op) = info.def(v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
            OpKind::Const(ConstTree::Aggregate(cfields)) => {
                let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: ofields, ..
                        },
                    ..
                }) = types.get(types.peeled(func.values[v].ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                if ofields.len() != cfields.len() {
                    return false;
                }
                let mut flags_ok = false;
                for (of, cf) in ofields.iter().zip(cfields) {
                    if types.is_zst(of.ty) {
                        continue;
                    }
                    let ConstTree::Scalar { bits, .. } = cf else {
                        return false;
                    };
                    match field_key_name(interns, of.key) {
                        Some("flags") if *bits == DEFAULT_FMT_FLAGS => flags_ok = true,
                        Some("width" | "precision") if *bits == 0 => {}
                        _ => return false,
                    }
                }
                return flags_ok;
            }
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields: afields,
            } => {
                let Some(TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: ofields, ..
                        },
                    ..
                }) = types.get(types.peeled(*ty)).map(|d| &d.kind)
                else {
                    return false;
                };
                if ofields.len() != afields.len() {
                    return false;
                }
                let mut flags_ok = false;
                for (of, &af) in ofields.iter().zip(afields) {
                    if types.is_zst(of.ty) {
                        continue;
                    }
                    let Some((bits, _)) = func_const_scalar_u128(func, info, af) else {
                        return false;
                    };
                    match field_key_name(interns, of.key) {
                        Some("flags") if bits == DEFAULT_FMT_FLAGS => flags_ok = true,
                        Some("width" | "precision") if bits == 0 => {}
                        _ => return false,
                    }
                }
                return flags_ok;
            }
            _ => return false,
        }
    }
    false
}

fn is_empty_string_const_tree(
    types: &crate::jir::TypeTable,
    ty: mires_object::jir::TypeId,
    tree: &mires_object::jir::semantic::ConstTree,
) -> bool {
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::{AdtKind, TypeKind};

    let peeled = types.peeled(ty);
    if types.is_zst(peeled) {
        return true;
    }
    match tree {
        ConstTree::Unit | ConstTree::Address(_) => true,
        ConstTree::Scalar { bits, .. } => {
            // `NonNull::dangling()` inside empty `RawVec` is a raw pointer with alignment bits.
            matches!(
                types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) || *bits == 0
        }
        ConstTree::Aggregate(cfields) => match types.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) if fields.len() == cfields.len() => fields
                .iter()
                .zip(cfields)
                .all(|(f, cf)| is_empty_string_const_tree(types, f.ty, cf)),
            Some(TypeKind::Tuple(elems)) if elems.len() == cfields.len() => elems
                .iter()
                .zip(cfields)
                .all(|(&et, cf)| is_empty_string_const_tree(types, et, cf)),
            _ => false,
        },
        ConstTree::Variant { variant, fields } => {
            let variants = types.variants(peeled);
            variants.get(variant.as_usize()).is_some_and(|v| {
                v.fields.len() == fields.len()
                    && v.fields
                        .iter()
                        .zip(fields)
                        .all(|(f, cf)| is_empty_string_const_tree(types, f.ty, cf))
            })
        }
        _ => false,
    }
}

fn is_empty_string_init_val(
    func: &Func,
    interns: &crate::jir::Interns,
    items: &ItemIndex,
    def_info: &FuncDefInfo<'_>,
    v: mires_jir_ssa::repr::ValueId,
    depth: usize,
) -> bool {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
    use mires_object::jir::types::TypeKind;

    if depth > 8 {
        return false;
    }
    let types = &interns.types;
    let val_ty = func.values[v].ty;
    if types.is_zst(val_ty) {
        return true;
    }
    let Some(op) = def_info.def(v) else {
        return false;
    };
    match &op.kind {
        OpKind::Copy(inner) | OpKind::Move(inner) => {
            is_empty_string_init_val(func, interns, items, def_info, *inner, depth + 1)
        }
        OpKind::NativeVec(nv) if matches!(nv.action, mires_jir_ssa::repr::NativeVecAction::New) => {
            true
        }
        OpKind::Call {
            callee, semantic, ..
        } => {
            if matches!(
                semantic,
                CallSemantic::Standard(
                    StandardOperation::StringNew
                        | StandardOperation::NativeStrNew
                        | StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                )
            ) {
                return true;
            }
            matches!(
                callee,
                RCallee::Direct { item, .. }
                    if items.get(item).and_then(|e| e.standard).is_some_and(|s| matches!(
                        s,
                        StandardOperation::StringNew
                            | StandardOperation::NativeStrNew
                            | StandardOperation::VecNew
                            | StandardOperation::NativeVecNew
                    ))
            )
        }
        OpKind::Const(ConstTree::Scalar { bits, .. }) => {
            let ty = types.peeled(val_ty);
            matches!(
                types.get(ty).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) || *bits == 0
        }
        OpKind::Const(tree) => is_empty_string_const_tree(types, val_ty, tree),
        OpKind::Cast { to, .. }
            if matches!(
                types.get(types.peeled(*to)).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            ) =>
        {
            true
        }
        OpKind::Aggregate {
            variant: 0,
            active_field: None,
            fields,
            ..
        } => fields
            .iter()
            .all(|&f| is_empty_string_init_val(func, interns, items, def_info, f, depth + 1)),
        _ => false,
    }
}

enum StrDest {
    Cell(mires_jir_ssa::repr::CellId),
    Value {
        str_val: mires_jir_ssa::repr::ValueId,
        str_borrow_val: mires_jir_ssa::repr::ValueId,
    },
}

struct UnpaddedF64DisplaySite {
    bb: mires_jir_ssa::repr::RBlockId,
    /// `Some(oi)` for a `plain_ops[oi]` call, `None` for `RTerm::Invoke`.
    op_idx: Option<usize>,
    val_ref: mires_jir_ssa::repr::ValueId,
    str_dest: StrDest,
    ok_variant: Option<(
        mires_object::jir::TypeId,
        u32,
        Vec<mires_object::jir::TypeId>,
    )>,
}

pub(super) fn count_value_uses(func: &Func, target: mires_jir_ssa::repr::ValueId) -> usize {
    let mut uses = 0usize;
    for b in &func.blocks {
        for op in b.all_ops() {
            op.kind.for_each_use(|u| {
                if u == target {
                    uses += 1;
                }
            });
        }
        b.term.for_each_use(|u| {
            if u == target {
                uses += 1;
            }
        });
    }
    uses
}

fn resolve_single_use_formatter_init(
    func: &Func,
    def_info: &FuncDefInfo<'_>,
    fmt_ref: mires_jir_ssa::repr::ValueId,
) -> Option<(mires_jir_ssa::repr::ValueId, mires_jir_ssa::repr::ValueId)> {
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::CastKind;

    let mut cur_fmt = fmt_ref;
    for _ in 0..8 {
        if count_value_uses(func, cur_fmt) != 1 {
            return None;
        }
        let def = def_info.def(cur_fmt)?;
        match &def.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => cur_fmt = *inner,
            OpKind::BorrowView {
                root: Root::Cell(fmt_cell),
                path,
                mutable: true,
            } if path.is_empty() => {
                let mut fmt_init = None;
                let mut fmt_borrows = 0usize;
                for b in &func.blocks {
                    for bop in b.all_ops() {
                        match &bop.kind {
                            OpKind::CellAlloc(c) if *c == *fmt_cell => {}
                            OpKind::CellStore { cell, v } if *cell == *fmt_cell => {
                                if fmt_init.is_some() {
                                    return None;
                                }
                                fmt_init = Some(*v);
                            }
                            OpKind::CellLoad(c) if *c == *fmt_cell => return None,
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                ..
                            } if *c == *fmt_cell => {
                                if bop.result != Some(cur_fmt) {
                                    return None;
                                }
                                fmt_borrows += 1;
                            }
                            OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            }
                            | OpKind::Drop {
                                root: Root::Cell(c),
                                ..
                            } if *c == *fmt_cell => return None,
                            _ => {}
                        }
                    }
                }
                return (fmt_borrows == 1).then_some((fmt_init?, cur_fmt));
            }
            OpKind::BorrowView {
                root: Root::Value(fmt_val),
                path,
                mutable: true,
            } if path.is_empty() => {
                if count_value_uses(func, *fmt_val) != 1 {
                    return None;
                }
                return Some((*fmt_val, cur_fmt));
            }
            _ => return None,
        }
    }
    None
}

struct DisplayMatchCx<'a> {
    func: &'a Func,
    interns: &'a crate::jir::Interns,
    items: &'a ItemIndex,
    def_info: &'a FuncDefInfo<'a>,
    doms: &'a mires_jir_ssa::repr::Dominators,
    bb: mires_jir_ssa::repr::RBlockId,
    op_idx: Option<usize>,
}

fn resolve_dyn_write_string_target(
    cx: &DisplayMatchCx<'_>,
    buf_v: mires_jir_ssa::repr::ValueId,
    fmt_borrow_val: mires_jir_ssa::repr::ValueId,
) -> Option<StrDest> {
    let DisplayMatchCx {
        func,
        interns,
        items,
        def_info,
        doms,
        bb,
        op_idx,
    } = *cx;
    use mires_jir_ssa::repr::{OpKind, Root};
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::{AllocatorIdentity, RepresentationCandidate, TypeKind};

    let types = &interns.types;
    let mut cur_buf = buf_v;
    let mut sref_inner = None;
    for _ in 0..8 {
        if count_value_uses(func, cur_buf) != 1 {
            return None;
        }
        let def = def_info.def(cur_buf)?;
        match &def.kind {
            OpKind::Copy(inner)
            | OpKind::Move(inner)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: inner,
                ..
            } => cur_buf = *inner,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: inner,
                from,
                to,
            } => {
                let Some(TypeKind::Reference {
                    pointee: from_pt,
                    mutable: true,
                }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                else {
                    return None;
                };
                let Some(TypeKind::Reference {
                    pointee: to_pt,
                    mutable: true,
                }) = types.get(types.peeled(*to)).map(|d| &d.kind)
                else {
                    return None;
                };
                if !matches!(
                    types.get(types.peeled(*to_pt)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return None;
                }
                let sdesc = types.get(types.peeled(*from_pt))?;
                if sdesc.candidate() != RepresentationCandidate::String
                    || sdesc.allocator() != AllocatorIdentity::Global
                {
                    return None;
                }
                sref_inner = Some(*inner);
                break;
            }
            _ => return None,
        }
    }
    let mut sref = sref_inner?;
    let mut dest_raw: Option<(Root, mires_jir_ssa::repr::ValueId)> = None;
    for _ in 0..8 {
        if count_value_uses(func, sref) != 1 {
            return None;
        }
        let sdef = def_info.def(sref)?;
        match &sdef.kind {
            OpKind::Copy(x)
            | OpKind::Move(x)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: x,
                ..
            } => sref = *x,
            OpKind::BorrowView {
                root,
                path,
                mutable: true,
            } if path.is_empty() => {
                dest_raw = Some((*root, sref));
                break;
            }
            _ => return None,
        }
    }
    let (root, str_borrow_val) = dest_raw?;
    let block = &func.blocks[bb];
    let limit = op_idx.unwrap_or(block.plain_ops.len());
    match root {
        Root::Cell(str_cell) => {
            let mut init_store_idx = None;
            for (idx, prev) in block.plain_ops[..limit].iter().enumerate() {
                match &prev.kind {
                    OpKind::CellStore { cell, v } if *cell == str_cell => {
                        if is_empty_string_init_val(func, interns, items, def_info, *v, 0) {
                            init_store_idx = Some(idx);
                        } else {
                            init_store_idx = None;
                        }
                    }
                    OpKind::CellLoad(c) if *c == str_cell => init_store_idx = None,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    } if *c == str_cell => {
                        if prev.result != Some(str_borrow_val) {
                            init_store_idx = None;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if *c == str_cell => init_store_idx = None,
                    OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                        if init_store_idx.is_some() =>
                    {
                        let mut aliases_str = false;
                        prev.kind.for_each_use(|u| {
                            if u == str_borrow_val || u == fmt_borrow_val {
                                aliases_str = true;
                            }
                        });
                        if aliases_str {
                            init_store_idx = None;
                        }
                    }
                    _ => {}
                }
            }
            init_store_idx?;
            Some(StrDest::Cell(str_cell))
        }
        Root::Value(str_val) => {
            if !is_empty_string_init_val(func, interns, items, def_info, str_val, 0) {
                return None;
            }
            for (use_bb, use_block) in func.blocks.iter_enumerated() {
                for (uoi, uop) in use_block.plain_ops.iter().enumerate() {
                    if uop.result == Some(str_borrow_val) {
                        continue;
                    }
                    let mut used = false;
                    uop.kind.for_each_use(|u| {
                        if u == str_val {
                            used = true;
                        }
                    });
                    if used {
                        if use_bb == bb {
                            if uoi <= limit {
                                return None;
                            }
                        } else if !doms.dominates(bb, use_bb) {
                            return None;
                        }
                    }
                }
                if let Some(inv_op) = use_block.invoke_op() {
                    if inv_op.result != Some(str_borrow_val) {
                        let mut used = false;
                        inv_op.kind.for_each_use(|u| {
                            if u == str_val {
                                used = true;
                            }
                        });
                        if used
                            && ((use_bb == bb && op_idx.is_none()) || !doms.dominates(bb, use_bb))
                        {
                            return None;
                        }
                    }
                }
                let mut term_used = false;
                use_block.term.for_each_use(|u| {
                    if u == str_val {
                        term_used = true;
                    }
                });
                if term_used && use_bb != bb && !doms.dominates(bb, use_bb) {
                    return None;
                }
            }
            Some(StrDest::Value {
                str_val,
                str_borrow_val,
            })
        }
    }
}

fn match_unpadded_f64_display_site(
    cx: &DisplayMatchCx<'_>,
    op: &mires_jir_ssa::repr::Op,
    args: &[mires_jir_ssa::repr::ValueId],
) -> Option<UnpaddedF64DisplaySite> {
    let DisplayMatchCx {
        func,
        interns,
        def_info,
        bb,
        op_idx,
        ..
    } = *cx;
    use mires_jir_ssa::repr::{Carrier, OpKind};
    use mires_object::jir::types::{AdtKind, FloatWidth, TypeKind};

    let [val_ref, fmt_ref] = args else {
        return None;
    };
    let types = &interns.types;
    if func.values[*val_ref].carrier != Carrier::Baseline {
        return None;
    }
    let val_ok = matches!(
        types.get(types.peeled(func.values[*val_ref].ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. })
            if matches!(
                types.get(types.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Float(FloatWidth::F64))
            )
    );
    if !val_ok {
        return None;
    }
    let ok_variant = if let Some(res) = op.result {
        let rdef = func.values[res];
        if rdef.carrier != Carrier::Baseline {
            return None;
        }
        let peeled = types.peeled(rdef.ty);
        let variants = types.variants(peeled);
        let ok_idx = variants
            .iter()
            .position(|v| interns.str(v.name) == Some("Ok"))?;
        if variants[ok_idx].fields.iter().any(|f| !types.is_zst(f.ty)) {
            return None;
        }
        let zst_tys: Vec<_> = variants[ok_idx].fields.iter().map(|f| f.ty).collect();
        Some((rdef.ty, u32::try_from(ok_idx).ok()?, zst_tys))
    } else {
        None
    };

    let (mut fmt_init_v, fmt_borrow_val) =
        resolve_single_use_formatter_init(func, def_info, *fmt_ref)?;
    let (fmt_ty, fmt_fields) = loop {
        let def = def_info.def(fmt_init_v)?;
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => fmt_init_v = *inner,
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } => break (*ty, fields.as_slice()),
            _ => return None,
        }
    };
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct {
            fields: sfields, ..
        },
        ..
    }) = types.get(types.peeled(fmt_ty)).map(|d| &d.kind)
    else {
        return None;
    };
    if sfields.len() != fmt_fields.len() {
        return None;
    }
    let mut opt_v = None;
    let mut buf_v = None;
    for (sf, &fv) in sfields.iter().zip(fmt_fields) {
        if types.is_zst(sf.ty) {
            continue;
        }
        match field_key_name(interns, sf.key) {
            Some("options") => opt_v = Some(fv),
            Some("buf") => buf_v = Some(fv),
            _ => return None,
        }
    }
    if !is_default_fmt_options_val(func, interns, def_info, opt_v?) {
        return None;
    }
    let str_dest = resolve_dyn_write_string_target(cx, buf_v?, fmt_borrow_val)?;

    Some(UnpaddedF64DisplaySite {
        bb,
        op_idx,
        val_ref: *val_ref,
        str_dest,
        ok_variant,
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal post_dce f64_display pass consuming cached per-function scans"
)]
pub(super) fn lower_unpadded_f64_display_to_string<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    items: &ItemIndex,
    can_use_native_string: &dyn Fn(&JsName) -> bool,
    interns_meta: &super::scan::InternsMetaMap<'a>,
    scans: &mut BTreeMap<JsName, std::sync::Arc<super::scan::CachedPostDceFnScan>>,
    mutated_funcs: &mut BTreeSet<JsName>,
) -> BTreeSet<mires_object::jir::semantic::ItemId> {
    use mires_jir_ssa::repr::{Carrier, Dominators, Op, OpKind, RTerm, ValueDef};
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{CallSemantic, ConstTree, ItemId, StandardOperation};

    let mut f64_display_items: BTreeSet<ItemId> = BTreeSet::new();
    for (name, res) in funcs.iter() {
        if !live.contains(name) {
            continue;
        }
        let Ok(vf) = res else {
            continue;
        };
        if scans.get(name).is_some_and(|scan| {
            !scan
                .flags
                .has(super::scan::PostDceScanFlags::IS_F64_DISPLAY_SIG)
        }) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if !(item.crate_name == "core"
            || item_index_crate_is_core(items, vf.item.definition.crate_id))
        {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if is_verified_f64_display_fmt_body(vf.as_func(), interns, items) {
            f64_display_items.insert(vf.item);
        }
    }
    if f64_display_items.is_empty() {
        return f64_display_items;
    }

    // Only inspect callers whose direct call set intersects `f64_display_items` (skips ~99.8% of
    // functions without building `FuncDefInfo`).
    let caller_names: Vec<JsName> = funcs
        .keys()
        .filter(|name| {
            live.contains(*name)
                && scans.get(*name).is_none_or(|scan| {
                    scan.direct_callee_items
                        .iter()
                        .any(|id| f64_display_items.contains(id))
                })
        })
        .cloned()
        .collect();
    for name in caller_names {
        if !can_use_native_string(&name) {
            continue;
        }
        let Some(interns) = table.get(&name).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let modified = if let Some(Ok(vf)) = funcs.get_mut(&name) {
            let sites: Vec<UnpaddedF64DisplaySite> = {
                let f = vf.as_func();
                let def_info = build_func_def_info(f);
                let mut doms_cache: Option<Dominators> = None;
                let mut found = Vec::new();
                for (bb, block) in f.blocks.iter_enumerated() {
                    for (oi, op) in block.plain_ops.iter().enumerate() {
                        if let OpKind::Call {
                            callee: RCallee::Direct { item, .. },
                            args,
                            ..
                        } = &op.kind
                        {
                            if f64_display_items.contains(item) {
                                let doms = doms_cache.get_or_insert_with(|| Dominators::of(f));
                                let cx = DisplayMatchCx {
                                    func: f,
                                    interns,
                                    items,
                                    def_info: &def_info,
                                    doms,
                                    bb,
                                    op_idx: Some(oi),
                                };
                                if let Some(site) = match_unpadded_f64_display_site(&cx, op, args) {
                                    found.push(site);
                                }
                            }
                        }
                    }
                    if let Some(inv_op) = block.invoke_op() {
                        if let OpKind::Call {
                            callee: RCallee::Direct { item, .. },
                            args,
                            ..
                        } = &inv_op.kind
                        {
                            if f64_display_items.contains(item) {
                                let doms = doms_cache.get_or_insert_with(|| Dominators::of(f));
                                let cx = DisplayMatchCx {
                                    func: f,
                                    interns,
                                    items,
                                    def_info: &def_info,
                                    doms,
                                    bb,
                                    op_idx: None,
                                };
                                if let Some(site) =
                                    match_unpadded_f64_display_site(&cx, inv_op, args)
                                {
                                    found.push(site);
                                }
                            }
                        }
                    }
                }
                found
            };
            if sites.is_empty() {
                false
            } else {
                let mut sites_rev = sites;
                sites_rev.sort_by(|a, b| b.bb.cmp(&a.bb).then_with(|| b.op_idx.cmp(&a.op_idx)));
                if let Ok((verified, (), _)) =
                    vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                        {
                            let candidate = fm.raw_mut();
                            for site in sites_rev {
                                let origin = match site.op_idx {
                                    Some(oi) => candidate.blocks[site.bb].plain_ops[oi].origin,
                                    None => candidate.blocks[site.bb]
                                        .invoke_op()
                                        .map_or(mires_object::jir::OriginId(0), |op| op.origin),
                                };
                                let str_ty = match site.str_dest {
                                    StrDest::Cell(c) => candidate.cells[c].ty,
                                    StrDest::Value { str_val, .. } => candidate.values[str_val].ty,
                                };
                                let new_str = candidate.values.push(ValueDef {
                                    ty: str_ty,
                                    carrier: Carrier::Baseline,
                                    origin,
                                });
                                let mut inserted = Vec::new();
                                inserted.push(Op {
                                    result: Some(new_str),
                                    origin,
                                    kind: OpKind::Call {
                                        callee: RCallee::Nop,
                                        args: vec![site.val_ref],
                                        semantic: CallSemantic::Standard(
                                            StandardOperation::F64SpecToString,
                                        ),
                                        track_caller: CallerLocation::NotTracked,
                                    },
                                });
                                match site.str_dest {
                                    StrDest::Cell(str_cell) => {
                                        inserted.push(Op {
                                            result: None,
                                            origin,
                                            kind: OpKind::CellStore {
                                                cell: str_cell,
                                                v: new_str,
                                            },
                                        });
                                    }
                                    StrDest::Value {
                                        str_val,
                                        str_borrow_val,
                                    } => {
                                        for block in &mut candidate.blocks {
                                            for mut op in block.all_ops_mut() {
                                                if op.result() == Some(str_borrow_val) {
                                                    continue;
                                                }
                                                op.visit_values_mut(|v| {
                                                    if *v == str_val {
                                                        *v = new_str;
                                                    }
                                                });
                                            }
                                            block.term.visit_values_mut(|v| {
                                                if *v == str_val {
                                                    *v = new_str;
                                                }
                                            });
                                        }
                                    }
                                }
                                let mut ok_fields = Vec::new();
                                if let Some((_, _, ref zst_tys)) = site.ok_variant {
                                    for &zty in zst_tys {
                                        let zv = candidate.values.push(ValueDef {
                                            ty: zty,
                                            carrier: Carrier::Baseline,
                                            origin,
                                        });
                                        inserted.push(Op {
                                            result: Some(zv),
                                            origin,
                                            kind: OpKind::Const(ConstTree::Unit),
                                        });
                                        ok_fields.push(zv);
                                    }
                                }
                                match site.op_idx {
                                    Some(oi) => {
                                        if let Some((res_ty, ok_idx, _)) = site.ok_variant {
                                            candidate.blocks[site.bb].plain_ops[oi].kind =
                                                OpKind::Aggregate {
                                                    ty: res_ty,
                                                    variant: ok_idx,
                                                    active_field: None,
                                                    fields: ok_fields,
                                                };
                                            candidate.blocks[site.bb]
                                                .plain_ops
                                                .splice(oi..oi, inserted);
                                        } else {
                                            candidate.blocks[site.bb]
                                                .plain_ops
                                                .splice(oi..=oi, inserted);
                                        }
                                    }
                                    None => {
                                        let old_term = std::mem::replace(
                                            &mut candidate.blocks[site.bb].term,
                                            RTerm::Unreachable,
                                        );
                                        if let RTerm::Invoke { op, normal, .. } = old_term {
                                            candidate.blocks[site.bb].plain_ops.extend(inserted);
                                            if let (Some(res), Some((res_ty, ok_idx, _))) =
                                                (op.result, site.ok_variant)
                                            {
                                                candidate.blocks[site.bb].plain_ops.push(Op {
                                                    result: Some(res),
                                                    origin,
                                                    kind: OpKind::Aggregate {
                                                        ty: res_ty,
                                                        variant: ok_idx,
                                                        active_field: None,
                                                        fields: ok_fields,
                                                    },
                                                });
                                            }
                                            candidate.blocks[site.bb].term = RTerm::Goto(normal);
                                        }
                                    }
                                }
                            }
                        }
                        let mut witnesses = Vec::new();
                        let _ = crate::opt::dce::run_tracked_with_interns(
                            fm,
                            &interns.types,
                            interns,
                            &crate::opt::dce::Options::default(),
                            &mut witnesses,
                        );
                    })
                {
                    *vf = verified;
                    true
                } else {
                    false
                }
            }
        } else {
            false
        };
        if modified {
            mutated_funcs.insert(name.clone());
            super::scan::rescan_mutated_func(&name, table, funcs, interns_meta, false, scans);
        }
    }
    f64_display_items
}
