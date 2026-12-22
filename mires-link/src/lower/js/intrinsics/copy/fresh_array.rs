//! Fresh byte-array source classification, SSA byte unpacking, and direct-store fusion.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Dominators, Func, OpKind, Proj, RBlockId, Root, ValueId};
use mires_jsast::jsast::{self, ArgOrElem, ArrowBody, BinOp, Expr, Stmt};
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue};
use mires_object::jir::types::{IntRepr, IntWidth, TypeId, TypeKind, TypeTable};

use super::super::super::i64_pair::FusedBeBytesRole;
use super::super::super::{value, JsCx};
use super::super::Intrinsic;
use super::guarded_byte::{
    expr_mentions_ident, find_unique_prelude_temp, match_prelude_temp_assign,
};
use super::ta_copy::{add_const_off, is_ta_copy_atom, is_zero_expr};

impl Intrinsic<'_, '_> {
    pub(super) fn take_prelude_fresh_array_elems(
        &mut self,
        src: &Expr,
        dst_expr: &Expr,
        n_expr: &Expr,
        expected_len: u32,
        expected_byte_signed: Option<bool>,
    ) -> Option<Vec<Expr>> {
        let super::super::super::ptr::SlotParts {
            buf: Expr::Ident(buf_name),
            off,
        } = super::super::unwrap_safe_slot(src)?
        else {
            return None;
        };
        if !is_zero_expr(&off)
            || expr_mentions_ident(dst_expr, &buf_name)
            || expr_mentions_ident(n_expr, &buf_name)
        {
            return None;
        }
        let idx = find_unique_prelude_temp(&self.prelude, &buf_name)?;
        let rhs = match_prelude_temp_assign(&self.prelude[idx], &buf_name)?.clone();
        let has_trailing = idx + 1 < self.prelude.len();
        if let Some(items) = match_fresh_array_or_byte_ta_items(&rhs, expected_byte_signed) {
            if items.len() != expected_len as usize {
                return None;
            }
            let mut raw_elems = Vec::with_capacity(items.len());
            for item in items {
                let ArgOrElem::Value(expr) = item else {
                    return None;
                };
                raw_elems.push(expr.clone());
            }
            let mut replacement = Vec::new();
            let captured = raw_elems
                .into_iter()
                .map(|e| {
                    if is_ta_copy_atom(&e) || (!has_trailing && jsast::is_droppable(&e)) {
                        e
                    } else {
                        let (bind, id) = self.cx.temp(e);
                        replacement.push(bind);
                        id
                    }
                })
                .collect();
            self.prelude.splice(idx..=idx, replacement);
            return Some(captured);
        }
        // Also peel single-arg pure byte-unpacking arrow IIFEs `(a => [a & 255, ...])(arg)` emitted
        // by `unsize.rs::int_to_array` for scalar-int -> `[u8; N]` / `[i8; N]` transmutes.
        let Expr::Call(callee, call_args) = &rhs else {
            return None;
        };
        let Expr::Arrow(params, ArrowBody::Expr(arrow_body)) = callee.as_ref() else {
            return None;
        };
        let ([param], [ArgOrElem::Value(arg)]) = (params.as_slice(), call_args.as_slice()) else {
            return None;
        };
        let items = match_fresh_array_or_byte_ta_items(arrow_body, expected_byte_signed)?;
        if items.len() != expected_len as usize {
            return None;
        }
        let mut raw_elems = Vec::with_capacity(items.len());
        for item in items {
            let ArgOrElem::Value(expr) = item else {
                return None;
            };
            if !is_mem_free_pure(expr) {
                return None;
            }
            raw_elems.push(expr.clone());
        }
        let mut replacement = Vec::new();
        let arg_expr = if matches!(arg, Expr::Num(_) | Expr::Bool(_))
            || matches!(arg, Expr::Ident(id) if !prelude_writes_ident(&self.prelude[idx + 1..], id))
        {
            arg.clone()
        } else {
            let (bind, id) = self.cx.temp(arg.clone());
            replacement.push(bind);
            id
        };
        let elems = raw_elems
            .into_iter()
            .map(|e| subst_pure_ident(e, param, &arg_expr))
            .collect();
        self.prelude.splice(idx..=idx, replacement);
        Some(elems)
    }
}

fn match_fresh_array_or_byte_ta_items(
    expr: &Expr,
    expected_byte_signed: Option<bool>,
) -> Option<&[ArgOrElem]> {
    match expr {
        Expr::Array(items) => Some(items.as_slice()),
        Expr::New(callee, args) => {
            let signed = expected_byte_signed?;
            let expected_ctor = if signed { "Int8Array" } else { "Uint8Array" };
            if matches!(callee.as_ref(), Expr::Ident(name) if name == expected_ctor) {
                if let [ArgOrElem::Value(Expr::Array(items))] = args.as_slice() {
                    return Some(items.as_slice());
                }
            }
            None
        }
        _ => None,
    }
}

fn prelude_writes_ident(stmts: &[Stmt], target: &str) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::ExprStmt(Expr::Assign(jsast::AssignTarget::Ident(name), _))
        | Stmt::Let(name, _)
        | Stmt::Const(name, _) => name == target,
        _ => true,
    })
}

fn subst_pure_ident(expr: Expr, param: &str, replacement: &Expr) -> Expr {
    match expr {
        Expr::Ident(ref name) if name == param => replacement.clone(),
        Expr::Unary(op, inner) => {
            Expr::Unary(op, Box::new(subst_pure_ident(*inner, param, replacement)))
        }
        Expr::Binary(op, l, r) => Expr::Binary(
            op,
            Box::new(subst_pure_ident(*l, param, replacement)),
            Box::new(subst_pure_ident(*r, param, replacement)),
        ),
        Expr::Cond(c, t, f) => Expr::Cond(
            Box::new(subst_pure_ident(*c, param, replacement)),
            Box::new(subst_pure_ident(*t, param, replacement)),
            Box::new(subst_pure_ident(*f, param, replacement)),
        ),
        other => other,
    }
}

pub(super) fn extract_fresh_array_literal(
    src: &Expr,
    expected_len: u32,
    expected_byte_signed: Option<bool>,
) -> Option<Vec<Expr>> {
    let super::super::super::ptr::SlotParts { buf, off } = super::super::unwrap_safe_slot(src)?;
    if !is_zero_expr(&off) {
        return None;
    }
    let items = match_fresh_array_or_byte_ta_items(&buf, expected_byte_signed)?;
    if items.len() != expected_len as usize {
        return None;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let ArgOrElem::Value(expr) = item else {
            return None;
        };
        out.push(expr.clone());
    }
    Some(out)
}

pub(super) fn is_mem_free_pure(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(_)
        | Expr::Num(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Str(_)
        | Expr::BigInt(_) => true,
        Expr::Unary(_, inner) => is_mem_free_pure(inner),
        Expr::Binary(_, l, r) => is_mem_free_pure(l) && is_mem_free_pure(r),
        Expr::Cond(c, t, f) => is_mem_free_pure(c) && is_mem_free_pure(t) && is_mem_free_pure(f),
        _ => false,
    }
}

pub(super) fn capture_nondroppable_elems(
    cx: &mut JsCx<'_>,
    elems: Vec<Expr>,
    body: &mut Vec<Stmt>,
) -> Vec<Expr> {
    if elems.iter().all(jsast::is_droppable) {
        return elems;
    }
    elems
        .into_iter()
        .map(|e| {
            if is_ta_copy_atom(&e) {
                e
            } else {
                let (bind, id) = cx.temp(e);
                body.push(bind);
                id
            }
        })
        .collect()
}

pub(super) fn build_direct_array_stores(
    cx: &mut JsCx<'_>,
    db: &Expr,
    doff: &Expr,
    elems: &[Expr],
) -> Vec<Stmt> {
    let mut stmts = Vec::with_capacity(elems.len() * 2);
    let values: Vec<Expr> = if elems.iter().skip(1).all(is_mem_free_pure) {
        elems.to_vec()
    } else {
        elems
            .iter()
            .map(|e| {
                if is_mem_free_pure(e) {
                    e.clone()
                } else {
                    let (bind, id) = cx.temp(e.clone());
                    stmts.push(bind);
                    id
                }
            })
            .collect()
    };
    for (k, val) in values.into_iter().enumerate() {
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(db.clone(), add_const_off(doff, k as u32)),
            val,
        ));
    }
    stmts
}

fn is_exact_byte_int(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    signed: bool,
) -> bool {
    matches!(
        value::kind(table, ty),
        Some(TypeKind::Integer {
            signed: s,
            width: IntWidth::W8,
        }) if *s == signed
    )
}

fn is_exact_byte_arr(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    min_len: u32,
    signed: bool,
) -> bool {
    matches!(
        value::kind(table, ty),
        Some(TypeKind::Array { element, length })
            if *length >= u64::from(min_len) && is_exact_byte_int(table, *element, signed)
    )
}

fn is_byte_ptr_or_slice_or_arr_ref(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    min_len: u32,
    signed: bool,
) -> bool {
    let Some(pt) = value::pointee_of(table, table.peeled(ty)) else {
        return false;
    };
    is_exact_byte_int(table, pt, signed)
        || matches!(
            value::kind(table, table.peeled(pt)),
            Some(TypeKind::Slice(el)) if is_exact_byte_int(table, *el, signed)
        )
        || is_exact_byte_arr(table, pt, min_len, signed)
}

fn is_zero_offset_arr_path(path: &[Proj], min_len: u32) -> bool {
    match path {
        [] => true,
        [Proj::ConstantIndex {
            offset: 0,
            from_end: false,
            ..
        }] => true,
        [Proj::Subslice {
            from: 0,
            to,
            from_end: false,
        }] => *to >= u64::from(min_len),
        _ => false,
    }
}

fn is_zero_offset_deref_reborrow(path: &[Proj], min_len: u32) -> bool {
    matches!(path.first(), Some(Proj::Deref)) && is_zero_offset_arr_path(&path[1..], min_len)
}

fn trace_fresh_byte_array_root(
    cx: &JsCx<'_>,
    mut val: ValueId,
    expected_len: u32,
    signed: bool,
    mut chain: Option<&mut BTreeSet<ValueId>>,
) -> Option<(ValueId, Root)> {
    let table = cx.table;
    for _ in 0..16 {
        if let Some(set) = chain.as_deref_mut() {
            set.insert(val);
        }
        let op = cx.def_of(val)?;
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => val = *u,
            OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute
                    | CastKind::Subtype,
                v,
                from,
                to,
            } if is_byte_ptr_or_slice_or_arr_ref(table, *from, expected_len, signed)
                && is_byte_ptr_or_slice_or_arr_ref(table, *to, expected_len, signed) =>
            {
                val = *v;
            }
            OpKind::SliceView { ptr, .. }
                if is_byte_ptr_or_slice_or_arr_ref(
                    table,
                    cx.func.values[val].ty,
                    expected_len,
                    signed,
                ) =>
            {
                val = *ptr;
            }
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } if table.peeled(cx.func.values[val].ty) == table.peeled(cx.func.values[*base].ty) => {
                val = *base;
            }
            OpKind::Aggregate {
                variant: 0,
                active_field: None,
                fields,
                ..
            } if fields.len() == 1
                && table.peeled(cx.func.values[val].ty)
                    == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                val = fields[0];
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if cx.def_of(*r).is_some_and(|def| {
                matches!(def.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            }) =>
            {
                val = *l;
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if let Root::Value(inner) = root {
                    if is_zero_offset_deref_reborrow(path, expected_len)
                        && is_byte_ptr_or_slice_or_arr_ref(
                            table,
                            cx.func.values[*inner].ty,
                            expected_len,
                            signed,
                        )
                    {
                        val = *inner;
                        continue;
                    }
                }
                if is_zero_offset_arr_path(path, expected_len) {
                    return Some((val, *root));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Fail-closed typed-SSA check: returns `true` when `val` is statically guaranteed to point to
/// offset 0 of a fresh, unboxed, non-`MaybeUninit`, non-view, non-heap local `[u8; N]`
/// (or `[i8; N]` when `signed`) array with `N >= expected_len`.
pub(super) fn is_fresh_local_byte_array_val(
    cx: &JsCx<'_>,
    val: ValueId,
    expected_len: u32,
    signed: bool,
) -> bool {
    let table = cx.table;
    let Some((_, root)) = trace_fresh_byte_array_root(cx, val, expected_len, signed, None) else {
        return false;
    };
    match root {
        Root::Cell(cell) => {
            !cx.cell_boxed(cell)
                && is_exact_byte_arr(table, cx.func.cells[cell].ty, expected_len, signed)
        }
        Root::Value(mut inner) => {
            for _ in 0..4 {
                match cx.def_of(inner).map(|def| &def.kind) {
                    Some(OpKind::Copy(u) | OpKind::Move(u)) => inner = *u,
                    _ => break,
                }
            }
            is_exact_byte_arr(table, cx.func.values[inner].ty, expected_len, signed)
                && cx.def_of(inner).is_some_and(|def| match &def.kind {
                    OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Const(_)
                    | OpKind::Cast {
                        kind: CastKind::Transmute,
                        ..
                    } => true,
                    OpKind::Intrinsic { name, .. } => {
                        matches!(
                            cx.interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        )
                    }
                    OpKind::CellLoad(cell) => {
                        !cx.cell_boxed(*cell)
                            && is_exact_byte_arr(
                                table,
                                cx.func.cells[*cell].ty,
                                expected_len,
                                signed,
                            )
                    }
                    _ => false,
                })
        }
    }
}

fn locate_unique_intrinsic_op(func: &Func, target_args: &[ValueId]) -> Option<(RBlockId, usize)> {
    let mut found = None;
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for (idx, op) in block.all_ops().enumerate() {
            if matches!(&op.kind, OpKind::Intrinsic { args, .. } if args.as_slice() == target_args)
                && found.replace((blk_id, idx)).is_some()
            {
                return None;
            }
        }
    }
    found
}

fn locate_def_pos(func: &Func, target: ValueId) -> Option<(RBlockId, usize)> {
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if op.result == Some(target) {
                return Some((blk_id, idx));
            }
        }
    }
    None
}

fn is_side_effect_free_between_op(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::SpillRead(_)
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

fn count_value_uses(func: &Func, target: ValueId) -> u32 {
    let mut count = 0u32;
    for block in &func.blocks {
        block.for_each_use(|v| {
            if v == target {
                count = count.saturating_add(1);
            }
        });
    }
    count
}

enum FreshArraySource {
    Aggregate(Vec<ValueId>),
    TransmuteScalar {
        src_val: ValueId,
        bits: u32,
        big_endian: bool,
    },
}

fn is_exact_byte_arr_len(table: &TypeTable, ty: TypeId, expected_len: u32, signed: bool) -> bool {
    if table.crosses_transparent_union(ty) {
        return false;
    }
    let Some(TypeKind::Array { element, length }) = table.get(ty).map(|d| &d.kind) else {
        return false;
    };
    *length == u64::from(expected_len)
        && matches!(
            table.get(*element).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: s,
                width: IntWidth::W8,
            }) if *s == signed
        )
}

fn classify_fresh_byte_array_producer(
    cx: &JsCx<'_>,
    val: ValueId,
    expected_len: u32,
    signed: bool,
) -> Option<FreshArraySource> {
    if let Some(role) = cx.env.i64_analysis.fused_be_bytes.get(&val).copied() {
        match role {
            FusedBeBytesRole::ToBe32 { src_val, .. } if !signed && expected_len == 4 => {
                return Some(FreshArraySource::TransmuteScalar {
                    src_val,
                    bits: 32,
                    big_endian: true,
                });
            }
            FusedBeBytesRole::ToBe64 { src_val, .. }
                if !signed && expected_len == 8 && cx.is_i64_pair_value(src_val) =>
            {
                return Some(FreshArraySource::TransmuteScalar {
                    src_val,
                    bits: 64,
                    big_endian: true,
                });
            }
            _ => {}
        }
    }
    let table = cx.table;
    match &cx.def_of(val)?.kind {
        OpKind::Aggregate {
            variant: 0,
            active_field: None,
            fields,
            ..
        } if fields.len() == expected_len as usize
            && is_exact_byte_arr_len(table, cx.func.values[val].ty, expected_len, signed) =>
        {
            Some(FreshArraySource::Aggregate(fields.clone()))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            from,
            to,
            v,
        } if is_exact_byte_arr_len(table, *to, expected_len, signed) => {
            if table.is_indirect(*from) {
                return None;
            }
            let (_, bits) = table.int_info(*from)?;
            if bits != expected_len * 8 || !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            if bits == 64 && !cx.is_i64_pair_value(*v) {
                return None;
            }
            Some(FreshArraySource::TransmuteScalar {
                src_val: *v,
                bits,
                big_endian: false,
            })
        }
        OpKind::Intrinsic {
            name, types, args, ..
        } if args.len() == 1
            && types.len() == 2
            && matches!(
                cx.interns.str(*name),
                Some("transmute" | "transmute_unchecked")
            )
            && is_exact_byte_arr_len(table, types[1], expected_len, signed) =>
        {
            let from = types[0];
            if table.is_indirect(from) {
                return None;
            }
            let (_, bits) = table.int_info(from)?;
            if bits != expected_len * 8 || !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            if bits == 64 && !cx.is_i64_pair_value(args[0]) {
                return None;
            }
            Some(FreshArraySource::TransmuteScalar {
                src_val: args[0],
                bits,
                big_endian: false,
            })
        }
        _ => None,
    }
}

fn find_single_init_cell_producer(
    cx: &JsCx<'_>,
    cell: CellId,
    root_view_val: ValueId,
    expected_len: u32,
    signed: bool,
) -> Option<(RBlockId, usize, FreshArraySource)> {
    if cx.cell_boxed(cell)
        || !is_exact_byte_arr_len(cx.table, cx.func.cells[cell].ty, expected_len, signed)
    {
        return None;
    }
    let mut store_pos = None;
    let mut stored_val = None;
    let mut view_count = 0u32;
    for (blk_id, block) in cx.func.blocks.iter_enumerated() {
        for (idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    if idx >= block.plain_ops.len() || store_pos.replace((blk_id, idx)).is_some() {
                        return None;
                    }
                    stored_val = Some(*v);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == cell => {
                    if op.result != Some(root_view_val) {
                        return None;
                    }
                    view_count += 1;
                }
                OpKind::CellLoad(c) if *c == cell => return None,
                OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } if *c == cell => return None,
                _ => {}
            }
        }
    }
    if view_count != 1 {
        return None;
    }
    let (store_blk, store_idx) = store_pos?;
    let mut prod_val = stored_val?;
    for _ in 0..4 {
        match cx.def_of(prod_val).map(|def| &def.kind) {
            Some(OpKind::Copy(u) | OpKind::Move(u)) => prod_val = *u,
            _ => break,
        }
    }
    let producer = classify_fresh_byte_array_producer(cx, prod_val, expected_len, signed)?;
    Some((store_blk, store_idx, producer))
}

fn is_droppable_fresh_array_buf(buf: &Expr, signed: bool) -> bool {
    if let Some(items) = match_fresh_array_or_byte_ta_items(buf, Some(signed)) {
        return items
            .iter()
            .all(|item| matches!(item, ArgOrElem::Value(e) if jsast::is_droppable(e)));
    }
    let Expr::Call(callee, call_args) = buf else {
        return false;
    };
    let Expr::Arrow(params, ArrowBody::Expr(arrow_body)) = callee.as_ref() else {
        return false;
    };
    let ([_], [ArgOrElem::Value(arg)]) = (params.as_slice(), call_args.as_slice()) else {
        return false;
    };
    if !is_mem_free_pure(arg) {
        return false;
    }
    let Some(items) = match_fresh_array_or_byte_ta_items(arrow_body, Some(signed)) else {
        return false;
    };
    items
        .iter()
        .all(|item| matches!(item, ArgOrElem::Value(e) if is_mem_free_pure(e)))
}

fn is_droppable_copy_src_expr(src_expr: &Expr, signed: bool) -> bool {
    jsast::is_droppable(src_expr)
        || super::super::unwrap_safe_slot(src_expr).is_some_and(|slot| {
            is_zero_expr(&slot.off) && is_droppable_fresh_array_buf(&slot.buf, signed)
        })
}

fn is_safe_ssa_elem_expr(
    cx: &JsCx<'_>,
    val: ValueId,
    require_unique_ident: bool,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    if !cx.is_inline(val) {
        if cx.is_i64_pair_value(val) {
            return true;
        }
        return cx.name_of(val).is_some_and(|name| {
            !require_unique_ident || cx.unique_ssa_ident_value(name) == Some(val)
        });
    }
    if require_unique_ident && cx.is_i64_pair_value(val) {
        return false;
    }
    match cx.def_of(val).map(|def| &def.kind) {
        Some(OpKind::Const(ConstTree::Scalar { .. })) => true,
        Some(OpKind::Copy(u) | OpKind::Move(u) | OpKind::Unary { v: u, .. }) => {
            is_safe_ssa_elem_expr(cx, *u, require_unique_ident, depth + 1)
        }
        Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: u,
            ..
        }) => is_safe_ssa_elem_expr(cx, *u, require_unique_ident, depth + 1),
        Some(OpKind::Binary { op, l, r, .. })
            if !matches!(op, BinaryOp::Div | BinaryOp::Rem | BinaryOp::Offset) =>
        {
            is_safe_ssa_elem_expr(cx, *l, require_unique_ident, depth + 1)
                && is_safe_ssa_elem_expr(cx, *r, require_unique_ident, depth + 1)
        }
        _ => false,
    }
}

fn unpack_scalar_int_to_byte_elems(
    cx: &mut JsCx<'_>,
    src_val: ValueId,
    bits: u32,
    big_endian: bool,
    signed: bool,
    body: &mut Vec<Stmt>,
) -> Option<Vec<Expr>> {
    let src_ty = cx.ty_of(src_val).ok()?;
    if cx.table.is_indirect(src_ty) {
        return None;
    }
    let make_byte = |word: &Expr, byte_idx: u32, is_top_32: bool| -> Expr {
        let shifted = if byte_idx == 0 {
            word.clone()
        } else {
            jsast::binary(
                BinOp::UShr,
                word.clone(),
                jsast::num(f64::from(byte_idx * 8)),
            )
        };
        let raw = if is_top_32 && !signed {
            shifted
        } else {
            jsast::binary(BinOp::BitAnd, shifted, jsast::num(255.0))
        };
        if signed {
            value::mask(IntRepr::Number, true, 8, raw)
        } else {
            raw
        }
    };
    let mut prelude = Vec::new();
    let elems = if bits == 64 {
        if !cx.is_i64_pair_value(src_val) {
            return None;
        }
        let (lo_raw, hi_raw) = cx.pair_of(src_val).ok()?.into_pair();
        if !is_mem_free_pure(&lo_raw) || !is_mem_free_pure(&hi_raw) {
            return None;
        }
        let lo_s = value::strip_32bit_wrap(lo_raw);
        let hi_s = value::strip_32bit_wrap(hi_raw);
        let lo = if is_ta_copy_atom(&lo_s) {
            lo_s
        } else {
            let (bind, id) = cx.temp(lo_s);
            prelude.push(bind);
            id
        };
        let hi = if is_ta_copy_atom(&hi_s) {
            hi_s
        } else {
            let (bind, id) = cx.temp(hi_s);
            prelude.push(bind);
            id
        };
        if big_endian {
            vec![
                make_byte(&hi, 3, true),
                make_byte(&hi, 2, false),
                make_byte(&hi, 1, false),
                make_byte(&hi, 0, false),
                make_byte(&lo, 3, true),
                make_byte(&lo, 2, false),
                make_byte(&lo, 1, false),
                make_byte(&lo, 0, false),
            ]
        } else {
            vec![
                make_byte(&lo, 0, false),
                make_byte(&lo, 1, false),
                make_byte(&lo, 2, false),
                make_byte(&lo, 3, true),
                make_byte(&hi, 0, false),
                make_byte(&hi, 1, false),
                make_byte(&hi, 2, false),
                make_byte(&hi, 3, true),
            ]
        }
    } else {
        let raw = value::strip_32bit_wrap(cx.expr_of(src_val).ok()?);
        if !is_mem_free_pure(&raw) {
            return None;
        }
        let word = if bits > 8 && !is_ta_copy_atom(&raw) {
            let (bind, id) = cx.temp(raw);
            prelude.push(bind);
            id
        } else {
            raw
        };
        match (bits, big_endian) {
            (8, false) => vec![make_byte(&word, 0, false)],
            (16, false) => vec![make_byte(&word, 0, false), make_byte(&word, 1, false)],
            (32, false) => vec![
                make_byte(&word, 0, false),
                make_byte(&word, 1, false),
                make_byte(&word, 2, false),
                make_byte(&word, 3, true),
            ],
            (32, true) => vec![
                make_byte(&word, 3, true),
                make_byte(&word, 2, false),
                make_byte(&word, 1, false),
                make_byte(&word, 0, false),
            ],
            _ => return None,
        }
    };
    body.extend(prelude);
    Some(elems)
}

/// Extracts element expressions directly from a single-use `Aggregate([b0..bk])`, scalar-int ->
/// byte-array `Transmute`, or non-escaping single-init local `Cell` (same-block or dominating
/// cross-block) when `src_expr` is droppable and every extracted operand is memory-free pure.
pub(super) fn extract_ssa_fresh_array_elems(
    cx: &mut JsCx<'_>,
    copy_args: &[ValueId],
    src_val: ValueId,
    src_expr: &Expr,
    expected_len: u32,
    signed: bool,
    body: &mut Vec<Stmt>,
) -> Option<Vec<Expr>> {
    if !is_droppable_copy_src_expr(src_expr, signed) {
        return None;
    }
    let mut chain = BTreeSet::new();
    let (root_view_val, root) =
        trace_fresh_byte_array_root(cx, src_val, expected_len, signed, Some(&mut chain))?;
    for &v in &chain {
        if count_value_uses(cx.func, v) != 1 {
            return None;
        }
    }
    let (copy_blk, copy_idx) = locate_unique_intrinsic_op(cx.func, copy_args)?;
    let (def_blk, def_idx, producer) = match root {
        Root::Value(mut inner) => {
            for _ in 0..4 {
                if count_value_uses(cx.func, inner) != 1 {
                    return None;
                }
                match cx.def_of(inner).map(|def| &def.kind) {
                    Some(OpKind::Copy(u) | OpKind::Move(u)) => inner = *u,
                    _ => break,
                }
            }
            let producer = classify_fresh_byte_array_producer(cx, inner, expected_len, signed)?;
            let (blk, idx) = locate_def_pos(cx.func, inner)?;
            (blk, idx, producer)
        }
        Root::Cell(cell) => {
            find_single_init_cell_producer(cx, cell, root_view_val, expected_len, signed)?
        }
    };
    let cross_block = def_blk != copy_blk;
    if !cross_block {
        if def_idx >= copy_idx {
            return None;
        }
        let plain = &cx.func.blocks[copy_blk].plain_ops;
        if copy_idx > plain.len()
            || !plain[def_idx + 1..copy_idx]
                .iter()
                .all(|op| is_side_effect_free_between_op(&op.kind))
        {
            return None;
        }
    } else {
        // Every path from function entry to `copy_blk` executes `def_blk`, so no edge copy
        // writing a dominating block parameter can intervene without re-executing `def_blk`, and
        // single-use / single-init invariants guarantee the array itself is never mutated.
        let doms = Dominators::of(cx.func);
        if !doms.dominates(def_blk, copy_blk) {
            return None;
        }
    }
    let is_scalar_int = |cx: &JsCx<'_>, v: ValueId| -> bool {
        cx.ty_of(v)
            .ok()
            .is_some_and(|ty| !cx.table.is_indirect(ty) && cx.table.int_info(ty).is_some())
    };
    match producer {
        FreshArraySource::Aggregate(fields) => {
            if !fields.iter().all(|&f| {
                (!cross_block || is_scalar_int(cx, f))
                    && is_safe_ssa_elem_expr(cx, f, cross_block, 0)
            }) {
                return None;
            }
            let mut elems = Vec::with_capacity(fields.len());
            for f in fields {
                let expr = cx.expr_of(f).ok()?;
                if !is_mem_free_pure(&expr) {
                    return None;
                }
                elems.push(expr);
            }
            Some(elems)
        }
        FreshArraySource::TransmuteScalar {
            src_val,
            bits,
            big_endian,
        } => {
            if !is_scalar_int(cx, src_val) || !is_safe_ssa_elem_expr(cx, src_val, cross_block, 0) {
                return None;
            }
            unpack_scalar_int_to_byte_elems(cx, src_val, bits, big_endian, signed, body)
        }
    }
}
