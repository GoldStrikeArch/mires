//! Cheerp-style `BYTE_LAYOUT` lowering for pure-data POD multi-field unions (`Uint8Array(size)`).
//!
//! A non-transparent, sized, drop-free `AdtKind::Union` (`1 <= size <= 65_536`) whose non-ZST
//! fields all start at byte offset 0 and recursively contain only pure-data POD types (scalars,
//! `bool`, `char`, `WireEnumRepr::Number`, arrays, tuples, structs, `PodFlat`, and nested
//! `ByteLayoutUnion`s — rejecting references, raw pointers, function pointers, host/native
//! carriers, and non-`Number` enums) is lowered directly to a flat little-endian
//! `Uint8Array(size)`.
//!
//! Because classification depends strictly on Stage-1 [`TypeTable`] metadata (never on whole-program
//! link plans or `SpecializedEnumRepr`), every compilation mode (monolithic, ThinLTO, dev, release)
//! agrees deterministically without changing Stage-1 cache schemas.

use crate::jir::decline::OpClass;
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::ConstTree;
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldIdx, FieldKey, FloatWidth, IntWidth, PinnedBoundary, TypeId,
    TypeKind, TypeTable, WireEnumRepr,
};
use mires_runtime::rt_helper::ShimHelper;

use super::{decline, pod_codec, shim_call, value, JsCx, Res};

/// Maximum union byte size eligible for `Uint8Array(size)` `BYTE_LAYOUT` lowering.
pub(crate) const MAX_BYTE_LAYOUT_UNION_SIZE: u64 = 65_536;

/// Maximum recursion depth when classifying or packing/unpacking pure-data POD union types.
const MAX_POD_UNION_DEPTH: u8 = 24;

/// Maximum fixed-array length unrolled inline when reading/writing composite union fields.
const MAX_INLINE_ARRAY_UNROLL: u64 = 16;

/// Classifies `ty` as a Tier-1 `BYTE_LAYOUT` pure-data POD union, returning its byte size.
pub(crate) fn byte_layout_union_size(
    table: &TypeTable,
    _interns: &Interns,
    ty: TypeId,
) -> Option<u64> {
    byte_layout_union_size_table(table, ty)
}

/// Pure `TypeTable`-only classifier for Tier-1 `BYTE_LAYOUT` unions (zero dependency on link plans).
pub(crate) fn byte_layout_union_size_table(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    let TypeKind::Adt {
        kind:
            AdtKind::Union {
                fields,
                opaque: false,
                ..
            },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if desc.js.transparent.is_some()
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.candidate().is_special_repr()
        || !desc.layout.is_sized()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
    {
        return None;
    }
    let size = desc.layout.size()?;
    if size == 0 || size > MAX_BYTE_LAYOUT_UNION_SIZE {
        return None;
    }
    let mut non_zst_count = 0usize;
    for field in fields {
        if table.is_zst(field.ty) {
            continue;
        }
        non_zst_count += 1;
        if field.offset != 0 {
            return None;
        }
        let fsize = value::size_of(table, field.ty)?;
        if fsize == 0 || fsize > size {
            return None;
        }
        if !is_pure_data_pod_ty(table, field.ty, 0) {
            return None;
        }
    }
    (non_zst_count > 0).then_some(size)
}

/// Peels both transparent wrappers (`table.peeled`) and `TypeKind::Pattern` (`NonZero<T>`).
pub(crate) fn peel_pod_scalar(table: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..16 {
        ty = table.peeled(ty);
        match table.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Pattern(base)) => ty = *base,
            _ => return ty,
        }
    }
    ty
}

fn is_pure_data_pod_ty(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth >= MAX_POD_UNION_DEPTH || value::is_host_boundary(table, ty) {
        return false;
    }
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized() {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    if desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.candidate().is_special_repr()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
    {
        return false;
    }
    let Some(total_size) = desc.layout.size().filter(|&s| s > 0) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Bool => total_size == 1,
        TypeKind::Char => total_size == 4,
        TypeKind::Integer { width, .. } => u64::from(width.bytes()) == total_size,
        TypeKind::Float(width @ (FloatWidth::F32 | FloatWidth::F64)) => {
            u64::from(width.bytes()) == total_size
        }
        TypeKind::Pattern(base) => is_pure_data_pod_ty(table, *base, depth + 1),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => matches!(
            desc.js.enum_repr(),
            Some(WireEnumRepr::Number { width, .. }) if u64::from(width.bytes()) == total_size
        ),
        TypeKind::Array { element, length } => {
            let Some(es) = value::size_of(table, *element) else {
                return false;
            };
            es.checked_mul(*length) == Some(total_size)
                && is_pure_data_pod_ty(table, *element, depth + 1)
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. } => {
            let positional = desc.js.positional_fields();
            if positional.len() != elems.len() {
                return false;
            }
            positional.iter().all(|f| {
                if table.is_zst(f.ty) {
                    return true;
                }
                let Some(fsize) = value::size_of(table, f.ty) else {
                    return false;
                };
                f.offset
                    .checked_add(fsize)
                    .is_some_and(|end| end <= total_size)
                    && is_pure_data_pod_ty(table, f.ty, depth + 1)
            })
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if desc.js.unsized_tail().is_some() {
                return false;
            }
            fields.iter().all(|f| {
                if table.is_zst(f.ty) {
                    return true;
                }
                let Some(fsize) = value::size_of(table, f.ty) else {
                    return false;
                };
                f.offset
                    .checked_add(fsize)
                    .is_some_and(|end| end <= total_size)
                    && is_pure_data_pod_ty(table, f.ty, depth + 1)
            })
        }
        TypeKind::Adt {
            kind:
                AdtKind::Union {
                    fields,
                    opaque: false,
                    ..
                },
            ..
        } => {
            if desc.js.transparent.is_some() || total_size > MAX_BYTE_LAYOUT_UNION_SIZE {
                return false;
            }
            let mut non_zst = 0usize;
            for f in fields {
                if table.is_zst(f.ty) {
                    continue;
                }
                non_zst += 1;
                let Some(fsize) = value::size_of(table, f.ty) else {
                    return false;
                };
                if f.offset != 0
                    || fsize == 0
                    || fsize > total_size
                    || !is_pure_data_pod_ty(table, f.ty, depth + 1)
                {
                    return false;
                }
            }
            non_zst > 0
        }
        _ => false,
    }
}

/// Scalar view tag and byte width for `__rt._scalar_view` on a `ByteLayoutSub` leaf
/// (handles `bool`, `char`, 16..=128-bit integers, `f32`, `f64`, and multi-byte `Number` enums).
pub(in crate::lower::js) fn scalar_view_tag_for_union_leaf(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(&'static str, u64)> {
    let scalar = peel_pod_scalar(table, ty);
    let desc = table.get(scalar)?;
    match &desc.kind {
        TypeKind::Bool => Some(("bool", 1)),
        TypeKind::Char => Some(("u32", 4)),
        TypeKind::Float(FloatWidth::F32) => Some(("f32", 4)),
        TypeKind::Float(FloatWidth::F64) => Some(("f64", 8)),
        TypeKind::Integer { signed, width } => int_width_scalar_tag(*signed, *width),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => match desc.js.enum_repr() {
            Some(WireEnumRepr::Number { signed, width }) => int_width_scalar_tag(signed, width),
            _ => None,
        },
        _ => None,
    }
}

fn int_width_scalar_tag(signed: bool, width: IntWidth) -> Option<(&'static str, u64)> {
    match (signed, width) {
        (false, IntWidth::W16) => Some(("u16", 2)),
        (true, IntWidth::W16) => Some(("i16", 2)),
        (false, IntWidth::W32) => Some(("u32", 4)),
        (true, IntWidth::W32) => Some(("i32", 4)),
        (false, IntWidth::W64) => Some(("u64", 8)),
        (true, IntWidth::W64) => Some(("i64", 8)),
        (false, IntWidth::W128) => Some(("u128", 16)),
        (true, IntWidth::W128) => Some(("i128", 16)),
        (_, IntWidth::W8) => None,
    }
}

/// Returns `Some(signed)` when `ty` peels to a 1-byte integer (`u8`, `i8`, or 1-byte `Number` enum).
pub(in crate::lower::js) fn one_byte_int_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    let scalar = peel_pod_scalar(table, ty);
    let desc = table.get(scalar)?;
    match &desc.kind {
        TypeKind::Integer {
            signed,
            width: IntWidth::W8,
        } => Some(*signed),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => match desc.js.enum_repr() {
            Some(WireEnumRepr::Number {
                signed,
                width: IntWidth::W8,
            }) => Some(signed),
            _ => None,
        },
        _ => None,
    }
}

/// Adds a compile-time byte delta onto `base`, folding numeric literals.
pub(in crate::lower::js) fn add_byte_offset(base: Expr, delta: u64) -> Expr {
    if delta == 0 {
        return base;
    }
    match base {
        Expr::Num(n) if n.is_finite() && n >= 0.0 && n.fract() == 0.0 => {
            jsast::num(n + delta as f64)
        }
        other => jsast::binary(BinOp::Add, other, jsast::num(delta as f64)),
    }
}

/// Adds `idx * stride` onto `base`, folding constants cleanly.
pub(in crate::lower::js) fn add_scaled_byte_offset(base: Expr, idx: Expr, stride: u64) -> Expr {
    if stride == 0 {
        return base;
    }
    if let Expr::Num(n) = &idx {
        if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 {
            if let Some(delta) = (*n as u64).checked_mul(stride) {
                return add_byte_offset(base, delta);
            }
        }
    }
    let scaled = if stride == 1 {
        idx
    } else {
        jsast::binary(BinOp::Mul, idx, jsast::num(stride as f64))
    };
    if matches!(&base, Expr::Num(n) if *n == 0.0) {
        scaled
    } else {
        jsast::binary(BinOp::Add, base, scaled)
    }
}

/// Emits `new Uint8Array(len)` when all bytes are zero, or `new Uint8Array([b0, b1, ...])`.
pub(in crate::lower::js) fn new_uint8_array_const(bytes: &[u8]) -> Expr {
    if bytes.iter().all(|&b| b == 0) {
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::num(bytes.len() as f64)],
        )
    } else {
        let elems = bytes.iter().map(|&b| jsast::num(f64::from(b))).collect();
        jsast::new(jsast::id("Uint8Array"), vec![jsast::array(elems)])
    }
}

/// Emits a `Uint8Array(size)` constant initialized from little-endian scalar `bits`.
pub(in crate::lower::js) fn scalar_bits_to_uint8_array(bits: u128, size: u64) -> Res<Expr> {
    let len = usize::try_from(size)
        .map_err(|_| decline(OpClass::Constant, "ByteLayoutUnion size overflow"))?;
    let bytes: Vec<u8> = (0..len)
        .map(|i| {
            if i < 16 {
                ((bits >> (i * 8)) & 0xff) as u8
            } else {
                0
            }
        })
        .collect();
    Ok(new_uint8_array_const(&bytes))
}

/// Packs a `ConstTree` at `ty` into `out[base_off..]` in little-endian order, marking written
/// byte positions in `written`. Returns `Err(())` when the tree contains unsupported non-POD forms.
pub(in crate::lower::js) fn pack_const_tree_into_bytes(
    table: &TypeTable,
    tree: &ConstTree,
    ty: TypeId,
    out: &mut [u8],
    written: &mut [bool],
    base_off: usize,
    depth: u8,
) -> Result<(), ()> {
    if depth >= MAX_POD_UNION_DEPTH {
        return Err(());
    }
    if table.is_zst(ty) || matches!(tree, ConstTree::Unit) {
        return Ok(());
    }
    let desc = table.get(ty).ok_or(())?;
    if let Some(inner) = desc.js.transparent {
        if let ConstTree::Aggregate(fields) = tree {
            let inner_is_agg = table.get(table.peeled(inner.ty)).is_some_and(|d| {
                matches!(
                    d.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::CoroutineClosure { .. }
                )
            });
            if !inner_is_agg {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &desc.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field.as_usize()) {
                            return pack_const_tree_into_bytes(
                                table,
                                sub,
                                inner.ty,
                                out,
                                written,
                                base_off,
                                depth + 1,
                            );
                        }
                    }
                }
            }
        }
        return pack_const_tree_into_bytes(
            table,
            tree,
            inner.ty,
            out,
            written,
            base_off,
            depth + 1,
        );
    }
    if let TypeKind::Pattern(base) = desc.kind {
        return pack_const_tree_into_bytes(table, tree, base, out, written, base_off, depth + 1);
    }
    let total_size = desc.layout.size().ok_or(())? as usize;
    if base_off
        .checked_add(total_size)
        .is_none_or(|end| end > out.len())
    {
        return Err(());
    }
    match tree {
        ConstTree::Scalar { bits, .. } => {
            if total_size > 16 {
                return Err(());
            }
            for i in 0..total_size {
                let b = ((bits >> (i * 8)) & 0xff) as u8;
                if !written[base_off + i] {
                    out[base_off + i] = b;
                    written[base_off + i] = true;
                }
            }
            Ok(())
        }
        ConstTree::Aggregate(items) => match &desc.kind {
            TypeKind::Array { element, length } => {
                if items.len() != *length as usize {
                    return Err(());
                }
                let es = value::size_of(table, *element).ok_or(())? as usize;
                for (i, item) in items.iter().enumerate() {
                    pack_const_tree_into_bytes(
                        table,
                        item,
                        *element,
                        out,
                        written,
                        base_off + i * es,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                let positional = desc.js.positional_fields();
                if positional.len() != elems.len() || items.len() != elems.len() {
                    return Err(());
                }
                for (fdesc, item) in positional.iter().zip(items) {
                    pack_const_tree_into_bytes(
                        table,
                        item,
                        fdesc.ty,
                        out,
                        written,
                        base_off + fdesc.offset as usize,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if items.len() != fields.len() {
                    return Err(());
                }
                for (fdesc, item) in fields.iter().zip(items) {
                    pack_const_tree_into_bytes(
                        table,
                        item,
                        fdesc.ty,
                        out,
                        written,
                        base_off + fdesc.offset as usize,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Union { fields, .. },
                ..
            } => {
                if items.is_empty() {
                    return Ok(());
                }
                if items.len() != fields.len() {
                    return Err(());
                }
                let mut order: Vec<(usize, u64)> = fields
                    .iter()
                    .enumerate()
                    .filter(|(i, f)| !table.is_zst(f.ty) && !matches!(items[*i], ConstTree::Unit))
                    .map(|(i, f)| (i, value::size_of(table, f.ty).unwrap_or(0)))
                    .collect();
                order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut any_ok = false;
                for (idx, _) in order {
                    let fdesc = &fields[FieldIdx(idx as u32)];
                    let mut tmp_out = out[base_off..base_off + total_size].to_vec();
                    let mut tmp_written = written[base_off..base_off + total_size].to_vec();
                    if pack_const_tree_into_bytes(
                        table,
                        &items[idx],
                        fdesc.ty,
                        &mut tmp_out,
                        &mut tmp_written,
                        0,
                        depth + 1,
                    )
                    .is_ok()
                    {
                        for k in 0..total_size {
                            if tmp_written[k] && !written[base_off + k] {
                                out[base_off + k] = tmp_out[k];
                                written[base_off + k] = true;
                            }
                        }
                        any_ok = true;
                    }
                }
                if any_ok || fields.iter().all(|f| table.is_zst(f.ty)) {
                    Ok(())
                } else {
                    Err(())
                }
            }
            _ => Err(()),
        },
        _ => Err(()),
    }
}

/// Packs a `ConstTree::Aggregate` of a `ByteLayoutUnion` into its `size` little-endian bytes.
pub(in crate::lower::js) fn pack_union_const_bytes(
    table: &TypeTable,
    union_ty: TypeId,
    fields: &[ConstTree],
    size: u64,
) -> Option<Vec<u8>> {
    let len = usize::try_from(size).ok()?;
    let mut out = vec![0u8; len];
    if fields.is_empty() {
        return Some(out);
    }
    let mut written = vec![false; len];
    let tree = ConstTree::Aggregate(fields.to_vec());
    pack_const_tree_into_bytes(table, &tree, union_ty, &mut out, &mut written, 0, 0).ok()?;
    Some(out)
}

fn byte_expr(buf: Expr, off: Expr, delta: u64) -> Expr {
    jsast::binary(
        BinOp::BitAnd,
        jsast::index(buf, add_byte_offset(off, delta)),
        jsast::num(255.0),
    )
}

fn read_u32_le_raw(buf: &Expr, off: &Expr, delta: u64) -> Expr {
    let b0 = byte_expr(buf.clone(), off.clone(), delta);
    let b1 = jsast::binary(
        BinOp::Shl,
        byte_expr(buf.clone(), off.clone(), delta + 1),
        jsast::num(8.0),
    );
    let b2 = jsast::binary(
        BinOp::Shl,
        byte_expr(buf.clone(), off.clone(), delta + 2),
        jsast::num(16.0),
    );
    let b3 = jsast::binary(
        BinOp::Shl,
        byte_expr(buf.clone(), off.clone(), delta + 3),
        jsast::num(24.0),
    );
    jsast::binary(
        BinOp::BitOr,
        jsast::binary(BinOp::BitOr, jsast::binary(BinOp::BitOr, b0, b1), b2),
        b3,
    )
}

fn bigint_call(arg: Expr) -> Expr {
    jsast::call(jsast::id("BigInt"), vec![arg])
}

fn bigint_as_u32_number(v: Expr) -> Expr {
    jsast::call(
        jsast::id("Number"),
        vec![jsast::method_call(
            jsast::id("BigInt"),
            "asUintN",
            vec![jsast::num(32.0), v],
        )],
    )
}

fn pod_dv_expr() -> Expr {
    jsast::member(jsast::id("__rt"), ShimHelper::PodDv.name())
}

fn emit_write_u32_le(stmts: &mut Vec<Stmt>, buf: &Expr, off: &Expr, delta: u64, word: &Expr) {
    for i in 0..4u64 {
        let shifted = if i == 0 {
            word.clone()
        } else {
            jsast::binary(BinOp::UShr, word.clone(), jsast::num((i * 8) as f64))
        };
        let byte_val = jsast::binary(BinOp::BitAnd, shifted, jsast::num(255.0));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::index(buf.clone(), add_byte_offset(off.clone(), delta + i)),
            byte_val,
        ));
    }
}

impl<'a> JsCx<'a> {
    /// Returns `Some(size)` when `ty` classifies as a Tier-1 Cheerp `BYTE_LAYOUT` union.
    #[inline]
    pub(crate) fn byte_layout_union_size(&self, ty: TypeId) -> Option<u64> {
        byte_layout_union_size(self.table, self.interns, ty)
    }

    /// Unwraps a `PointerForm::Slot` pointing to a `ByteLayoutUnion(size)` into `(buf, off)`,
    /// lazily initializing `undefined` union slots to `new Uint8Array(size)` and bypassing
    /// `_flatten_view` when the slot directly holds a 1-byte TypedArray.
    pub(in crate::lower::js) fn unwrap_byte_layout_slot(
        &mut self,
        pointer: Expr,
        size: u64,
    ) -> (Expr, Expr) {
        let p_id = jsast::id("$p");
        let h_id = jsast::id("$h");
        let p_b = ptr::slot_buf(p_id.clone());
        let p_o = ptr::slot_off(p_id.clone());
        let p_w = ptr::slot_window(p_id.clone());
        let p_s = ptr::slot_scale(p_id.clone());

        let is_plain_slot = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictNe, p_id.clone(), Expr::Null),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_id.clone()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, p_w, jsast::undefined()),
                    jsast::binary(BinOp::StrictEq, p_s, jsast::undefined()),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, p_b.clone(), Expr::Null),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_b.clone()),
                        jsast::string("object"),
                    ),
                ),
            ),
        );

        let has_own = jsast::method_call(
            jsast::member(
                jsast::member(jsast::id("Object"), "prototype"),
                "hasOwnProperty",
            ),
            "call",
            vec![p_b.clone(), p_o.clone()],
        );
        let read_held = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, p_o.clone()),
                jsast::string("string"),
            ),
            jsast::cond(
                has_own,
                jsast::index(p_b.clone(), p_o.clone()),
                jsast::undefined(),
            ),
            jsast::index(p_b.clone(), p_o.clone()),
        );

        let init_if_undef = jsast::if_(
            jsast::binary(BinOp::StrictEq, h_id.clone(), jsast::undefined()),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$h"),
                    jsast::new(jsast::id("Uint8Array"), vec![jsast::num(size as f64)]),
                ),
                jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        p_o.clone(),
                        jsast::string(jsast::PROTO_KEY),
                    ),
                    vec![jsast::expr_stmt(value::define_proto_prop(
                        p_b.clone(),
                        h_id.clone(),
                    ))],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::index(p_b.clone(), p_o.clone()),
                        h_id.clone(),
                    )],
                ),
            ],
        );

        let is_byte_ta = jsast::binary(
            BinOp::And,
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![h_id.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(h_id.clone(), "BYTES_PER_ELEMENT"),
                jsast::num(1.0),
            ),
        );
        let fast_ret = jsast::if_(
            is_byte_ta,
            vec![jsast::ret(ptr::slot(h_id, jsast::num(0.0)))],
        );

        let pb_is_byte_ta = jsast::binary(
            BinOp::And,
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![p_b.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(p_b.clone(), "BYTES_PER_ELEMENT"),
                jsast::num(1.0),
            ),
        );
        let direct_byte_ret = jsast::if_(pb_is_byte_ta, vec![jsast::ret(ptr::slot(p_b, p_o))]);

        let body = vec![
            jsast::if_(
                is_plain_slot,
                vec![
                    direct_byte_ret,
                    jsast::let_("$h", read_held),
                    init_if_undef,
                    fast_ret,
                ],
            ),
            jsast::ret(shim_call(
                ShimHelper::Unwindow,
                vec![p_id, jsast::num(size as f64)],
            )),
        ];
        let unwrapped = jsast::call(
            jsast::arrow_block(vec!["$p".to_owned()], body),
            vec![pointer],
        );
        let (setup, slot) = self.reread(unwrapped, &[ptr::BUF, ptr::OFF]);
        (
            super::ptr::sequenced(setup, ptr::slot_buf(slot.clone())),
            ptr::slot_off(slot),
        )
    }

    /// Constructs a `ByteLayoutUnion` `new Uint8Array(size)` with its active field packed at 0.
    pub(in crate::lower::js) fn aggregate_byte_layout_union(
        &mut self,
        ty: TypeId,
        size: u64,
        active_field: Option<u32>,
        values: Vec<Expr>,
    ) -> Res<Expr> {
        let peeled = self.table.peeled(ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Union { fields, .. },
            ..
        }) = self.table.get(peeled).map(|d| &d.kind)
        else {
            return Err(decline(
                OpClass::Rvalue,
                "byte_layout_union aggregate on non-union type",
            ));
        };
        let active_pair = match active_field {
            Some(fi) => fields
                .get(FieldIdx(fi))
                .zip(values.into_iter().next())
                .map(|(f, v)| (f.ty, v)),
            None => fields
                .iter()
                .zip(values)
                .find(|(f, _)| !self.table.is_zst(f.ty))
                .map(|(f, v)| (f.ty, v)),
        };
        let fresh_u8 = || jsast::new(jsast::id("Uint8Array"), vec![jsast::num(size as f64)]);
        let Some((fty, val)) = active_pair else {
            return Ok(fresh_u8());
        };
        if self.table.is_zst(fty) || matches!(val, Expr::Undefined) {
            return Ok(if jsast::is_droppable(&val) {
                fresh_u8()
            } else {
                super::ptr::sequenced(Some(val), fresh_u8())
            });
        }
        let mut body = vec![jsast::let_("$u", fresh_u8())];
        let write_stmts = self.write_byte_layout_sub_stmts(
            jsast::id("$u"),
            jsast::num(0.0),
            fty,
            jsast::id("$v"),
        )?;
        body.extend(write_stmts);
        body.push(jsast::ret(jsast::id("$u")));
        Ok(jsast::call(
            jsast::arrow_block(vec!["$v".to_owned()], body),
            vec![val],
        ))
    }

    /// Reads a whole `ByteLayoutUnion(size)` from a `PointerForm::Slot` as a `Uint8Array(size)`.
    pub(in crate::lower::js) fn read_byte_layout_slot_whole(
        &mut self,
        pointer: Expr,
        size: u64,
    ) -> Expr {
        let raw_read = shim_call(
            ShimHelper::ReadArray,
            vec![pointer, jsast::num(size as f64)],
        );
        self.coerce_pod_flat_typed_array(raw_read, crate::plan::pod_flat::PodFlatElem::U8)
    }

    /// Writes a whole `ByteLayoutUnion` into a `PointerForm::Slot` via `__rt.write_array`,
    /// preserving backing buffer identity for both plain slots and window slots.
    pub(in crate::lower::js) fn write_byte_layout_slot_whole_stmts(
        &mut self,
        pointer: Expr,
        value: Expr,
    ) -> Vec<Stmt> {
        vec![jsast::expr_stmt(shim_call(
            ShimHelper::WriteArray,
            vec![pointer, value],
        ))]
    }

    /// Overwrites a whole `ByteLayoutUnion` in place (`if (ArrayBuffer.isView(t)) t.set(v) else
    /// __rt.overwrite(t, v)`), preserving backing `Uint8Array` identity for existing aliases.
    pub(in crate::lower::js) fn overwrite_byte_layout_union_stmts(
        &mut self,
        target: Expr,
        value: Expr,
    ) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        let t = self.bind_atom(&mut stmts, target);
        let v = self.bind_atom(&mut stmts, value);
        let is_view = jsast::call(
            jsast::member(jsast::id("ArrayBuffer"), "isView"),
            vec![t.to_expr()],
        );
        let fast = vec![jsast::expr_stmt(jsast::method_call(
            t.to_expr(),
            "set",
            vec![v.to_expr()],
        ))];
        let slow = vec![jsast::expr_stmt(shim_call(
            ShimHelper::Overwrite,
            vec![t.into_expr(), v.into_expr()],
        ))];
        stmts.push(jsast::if_else(is_view, fast, slow));
        stmts
    }

    /// Unpacks a pure-data POD value of type `ty` at `buf[off..]` using inline little-endian
    /// shifts (zero `DataView` allocation for scalars; shared `__rt._pod_dv` for `f32`/`f64`).
    pub(in crate::lower::js) fn read_byte_layout_sub(
        &mut self,
        buf: Expr,
        off: Expr,
        ty: TypeId,
    ) -> Expr {
        if self.table.is_zst(ty) {
            let mut seq = Vec::new();
            if !jsast::is_droppable(&buf) {
                seq.push(buf);
            }
            if !jsast::is_droppable(&off) {
                seq.push(off);
            }
            return super::ptr::sequenced_vec(seq, jsast::undefined());
        }
        let mut seq = Vec::new();
        let b = self.bind_atom_seq(&mut seq, buf);
        let o = self.bind_atom_seq(&mut seq, off);
        let expr = self.read_byte_layout_sub_bound(b.as_expr(), o.as_expr(), ty, 0);
        super::ptr::sequenced_vec(seq, expr)
    }

    fn read_byte_layout_sub_bound(
        &mut self,
        buf: &Expr,
        off: &Expr,
        ty: TypeId,
        depth: u8,
    ) -> Expr {
        if depth >= MAX_POD_UNION_DEPTH || self.table.is_zst(ty) {
            return jsast::undefined();
        }
        let peeled = self.table.peeled(ty);
        if let Some(size) = byte_layout_union_size_table(self.table, peeled) {
            return self.read_byte_slice_typed_array(buf, off, size, false);
        }
        if let Some(layout) = self.pod_flat_layout(peeled) {
            return self.read_byte_slice_typed_array(buf, off, layout.len, layout.elem.signed());
        }
        let scalar = peel_pod_scalar(self.table, peeled);
        let Some(desc) = self.table.get(scalar) else {
            return jsast::undefined();
        };
        match &desc.kind {
            TypeKind::Bool => jsast::binary(
                BinOp::StrictNe,
                byte_expr(buf.clone(), off.clone(), 0),
                jsast::num(0.0),
            ),
            TypeKind::Char => jsast::u32_wrap(read_u32_le_raw(buf, off, 0)),
            TypeKind::Integer { signed, width } => read_int_le_expr(buf, off, *signed, *width),
            TypeKind::Float(FloatWidth::F32) => {
                let dv = pod_dv_expr();
                let set = jsast::method_call(
                    dv.clone(),
                    "setInt32",
                    vec![
                        jsast::num(0.0),
                        read_u32_le_raw(buf, off, 0),
                        Expr::Bool(true),
                    ],
                );
                let get =
                    jsast::method_call(dv, "getFloat32", vec![jsast::num(0.0), Expr::Bool(true)]);
                jsast::seq(vec![set, get])
            }
            TypeKind::Float(FloatWidth::F64) => {
                let dv = pod_dv_expr();
                let set_lo = jsast::method_call(
                    dv.clone(),
                    "setInt32",
                    vec![
                        jsast::num(0.0),
                        read_u32_le_raw(buf, off, 0),
                        Expr::Bool(true),
                    ],
                );
                let set_hi = jsast::method_call(
                    dv.clone(),
                    "setInt32",
                    vec![
                        jsast::num(4.0),
                        read_u32_le_raw(buf, off, 4),
                        Expr::Bool(true),
                    ],
                );
                let get =
                    jsast::method_call(dv, "getFloat64", vec![jsast::num(0.0), Expr::Bool(true)]);
                jsast::seq(vec![set_lo, set_hi, get])
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            } => match desc.js.enum_repr() {
                Some(WireEnumRepr::Number { signed, width }) => {
                    read_int_le_expr(buf, off, signed, width)
                }
                _ => jsast::undefined(),
            },
            TypeKind::Array { element, length } => {
                self.read_byte_layout_array(buf, off, *element, *length, depth)
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                if elems.is_empty() {
                    return jsast::undefined();
                }
                let positional: Vec<(u64, TypeId)> = desc
                    .js
                    .positional_fields()
                    .iter()
                    .map(|f| (f.offset, f.ty))
                    .collect();
                let items = positional
                    .into_iter()
                    .map(|(foff, fty)| {
                        let f_off = add_byte_offset(off.clone(), foff);
                        self.read_byte_layout_sub_bound(buf, &f_off, fty, depth + 1)
                    })
                    .collect();
                jsast::array(items)
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let omit_zst = value::can_omit_zst_struct_fields(self.table, self.interns, scalar);
                let field_specs: Vec<(String, u64, TypeId)> = fields
                    .iter()
                    .filter_map(|f| {
                        if omit_zst && self.table.is_zst(f.ty) {
                            return None;
                        }
                        let key = value::key_name(self.interns, f.key)?;
                        Some((key, f.offset, f.ty))
                    })
                    .collect();
                let entries = field_specs
                    .into_iter()
                    .map(|(key, foff, fty)| {
                        let val = if self.table.is_zst(fty) {
                            jsast::undefined()
                        } else {
                            let f_off = add_byte_offset(off.clone(), foff);
                            self.read_byte_layout_sub_bound(buf, &f_off, fty, depth + 1)
                        };
                        (key, val)
                    })
                    .collect();
                jsast::object(entries)
            }
            _ => jsast::undefined(),
        }
    }

    fn read_byte_slice_typed_array(&self, buf: &Expr, off: &Expr, len: u64, signed: bool) -> Expr {
        let ctor = if signed { "Int8Array" } else { "Uint8Array" };
        let is_exact = jsast::binary(BinOp::Instanceof, buf.clone(), jsast::id(ctor));
        let end = add_byte_offset(off.clone(), len);
        let fast = jsast::method_call(buf.clone(), "slice", vec![off.clone(), end]);
        let slow = jsast::new(
            jsast::id(ctor),
            vec![shim_call(
                ShimHelper::ReadArray,
                vec![
                    ptr::window_slot(buf.clone(), off.clone(), len),
                    jsast::num(len as f64),
                ],
            )],
        );
        jsast::cond(is_exact, fast, slow)
    }

    fn read_byte_layout_array(
        &mut self,
        buf: &Expr,
        off: &Expr,
        element: TypeId,
        length: u64,
        depth: u8,
    ) -> Expr {
        if length == 0 {
            return jsast::array(Vec::new());
        }
        let Some(elem_size) = value::size_of(self.table, element) else {
            return jsast::array(Vec::new());
        };
        if length <= MAX_INLINE_ARRAY_UNROLL {
            let items = (0..length)
                .map(|i| {
                    let eoff = add_byte_offset(off.clone(), i * elem_size);
                    self.read_byte_layout_sub_bound(buf, &eoff, element, depth + 1)
                })
                .collect();
            return jsast::array(items);
        }
        let arr_ctor = super::rvalue::typed_array_ctor(self.table, element)
            .filter(|(c, _)| *c == "Float32Array")
            .map_or("Array", |(c, _)| c);
        let idx_name = format!("$bi{}", depth);
        let arr_name = format!("$ba{}", depth);
        let idx_id = jsast::id(idx_name.clone());
        let arr_id = jsast::id(arr_name.clone());
        let elem_off = add_scaled_byte_offset(off.clone(), idx_id.clone(), elem_size);
        let read_elem = self.read_byte_layout_sub_bound(buf, &elem_off, element, depth + 1);
        let loop_body = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::index(arr_id.clone(), idx_id.clone()),
                read_elem,
            ),
            jsast::expr_stmt(jsast::compound_assign(
                CompoundOp::Add,
                jsast::AssignTarget::ident(idx_name.clone()),
                jsast::num(1.0),
            )),
        ];
        let body = vec![
            jsast::let_(
                arr_name,
                jsast::new(jsast::id(arr_ctor), vec![jsast::num(length as f64)]),
            ),
            jsast::let_(idx_name, jsast::num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, idx_id, jsast::num(length as f64)),
                loop_body,
            ),
            jsast::ret(arr_id),
        ];
        jsast::call(jsast::arrow_block(Vec::new(), body), Vec::new())
    }

    /// Packs `value` of type `ty` into ONLY the live leaf bytes at `buf[off..]` (preserving
    /// padding bytes and any trailing bytes belonging to larger union variants). Evaluates `value`
    /// completely before writing any byte into `buf`.
    pub(in crate::lower::js) fn write_byte_layout_sub_stmts(
        &mut self,
        buf: Expr,
        off: Expr,
        ty: TypeId,
        value: Expr,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        if self.table.is_zst(ty) || matches!(value, Expr::Undefined) {
            if !jsast::is_droppable(&buf) {
                stmts.push(jsast::expr_stmt(buf));
            }
            if !jsast::is_droppable(&off) {
                stmts.push(jsast::expr_stmt(off));
            }
            if !jsast::is_droppable(&value) {
                stmts.push(jsast::expr_stmt(value));
            }
            return Ok(stmts);
        }
        // Evaluate `buf`, `off`, and `value` before any byte mutation so self-referential writes
        // (`u.a = u.b + 1`, `u.pair = Pair { a: u.pair.b, b: u.pair.a }`) observe old bytes first.
        let b = self.bind_atom(&mut stmts, buf);
        let o = self.bind_atom(&mut stmts, off);
        let v = self.bind_atom(&mut stmts, value);
        let needs_undef_guard = self.table.crosses_transparent_union(ty)
            && (self.table.is_indirect(self.table.peeled(ty))
                || byte_layout_union_size_table(self.table, self.table.peeled(ty)).is_some()
                || matches!(
                    self.table
                        .get(peel_pod_scalar(self.table, ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        width: IntWidth::W64 | IntWidth::W128,
                        ..
                    })
                ));
        if needs_undef_guard {
            let mut inner = Vec::new();
            self.write_byte_layout_sub_bound(
                &mut inner,
                b.as_expr(),
                o.as_expr(),
                ty,
                v.as_expr(),
                0,
            )?;
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, v.into_expr(), jsast::undefined()),
                inner,
            ));
        } else {
            self.write_byte_layout_sub_bound(
                &mut stmts,
                b.as_expr(),
                o.as_expr(),
                ty,
                v.as_expr(),
                0,
            )?;
        }
        Ok(stmts)
    }

    fn write_byte_layout_sub_bound(
        &mut self,
        stmts: &mut Vec<Stmt>,
        buf: &Expr,
        off: &Expr,
        ty: TypeId,
        val: &Expr,
        depth: u8,
    ) -> Res<()> {
        if depth >= MAX_POD_UNION_DEPTH {
            return Err(decline(
                OpClass::Place,
                "ByteLayoutUnion write nesting exceeded maximum depth",
            ));
        }
        if self.table.is_zst(ty) {
            return Ok(());
        }
        let peeled = self.table.peeled(ty);
        if let Some(size) = byte_layout_union_size_table(self.table, peeled) {
            emit_copy_byte_slice_into(stmts, buf, off, val, size, depth);
            return Ok(());
        }
        if let Some(layout) = self.pod_flat_layout(peeled) {
            emit_copy_byte_slice_into(stmts, buf, off, val, layout.len, depth);
            return Ok(());
        }
        let scalar = peel_pod_scalar(self.table, peeled);
        let Some(desc) = self.table.get(scalar) else {
            return Err(decline(
                OpClass::Place,
                "ByteLayoutUnion write at unknown type",
            ));
        };
        match &desc.kind {
            TypeKind::Bool => {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), off.clone()),
                    jsast::cond(val.clone(), jsast::num(1.0), jsast::num(0.0)),
                ));
                Ok(())
            }
            TypeKind::Char => {
                emit_write_u32_le(stmts, buf, off, 0, val);
                Ok(())
            }
            TypeKind::Integer { width, .. } => {
                self.emit_write_int_le(stmts, buf, off, *width, val);
                Ok(())
            }
            TypeKind::Float(FloatWidth::F32) => {
                let dv = pod_dv_expr();
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    dv.clone(),
                    "setFloat32",
                    vec![jsast::num(0.0), val.clone(), Expr::Bool(true)],
                )));
                let (bind_w, w_id) = self.temp(jsast::method_call(
                    dv,
                    "getInt32",
                    vec![jsast::num(0.0), Expr::Bool(true)],
                ));
                stmts.push(bind_w);
                emit_write_u32_le(stmts, buf, off, 0, &w_id);
                Ok(())
            }
            TypeKind::Float(FloatWidth::F64) => {
                let dv = pod_dv_expr();
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    dv.clone(),
                    "setFloat64",
                    vec![jsast::num(0.0), val.clone(), Expr::Bool(true)],
                )));
                let (bind_lo, lo_id) = self.temp(jsast::method_call(
                    dv.clone(),
                    "getInt32",
                    vec![jsast::num(0.0), Expr::Bool(true)],
                ));
                let (bind_hi, hi_id) = self.temp(jsast::method_call(
                    dv,
                    "getInt32",
                    vec![jsast::num(4.0), Expr::Bool(true)],
                ));
                stmts.push(bind_lo);
                stmts.push(bind_hi);
                emit_write_u32_le(stmts, buf, off, 0, &lo_id);
                emit_write_u32_le(stmts, buf, off, 4, &hi_id);
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            } => match desc.js.enum_repr() {
                Some(WireEnumRepr::Number { width, .. }) => {
                    self.emit_write_int_le(stmts, buf, off, width, val);
                    Ok(())
                }
                _ => Err(decline(
                    OpClass::Place,
                    "ByteLayoutUnion write of non-Number enum",
                )),
            },
            TypeKind::Array { element, length } => {
                let elem = *element;
                let len = *length;
                self.write_byte_layout_array(stmts, buf, off, elem, len, val, depth)
            }
            TypeKind::Tuple(elems)
            | TypeKind::Closure { upvars: elems, .. }
            | TypeKind::CoroutineClosure { upvars: elems, .. } => {
                if elems.is_empty() {
                    return Ok(());
                }
                let specs: Vec<(u64, u32, TypeId)> = desc
                    .js
                    .positional_fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| !self.table.is_zst(f.ty))
                    .map(|(i, f)| {
                        let idx = match f.key {
                            FieldKey::Index(idx) => idx,
                            _ => i as u32,
                        };
                        (f.offset, idx, f.ty)
                    })
                    .collect();
                for (foff, idx, fty) in specs {
                    let f_off = add_byte_offset(off.clone(), foff);
                    let f_val = jsast::index(val.clone(), jsast::num(f64::from(idx)));
                    let bound = self.bind_atom(stmts, f_val);
                    self.write_byte_layout_sub_bound(
                        stmts,
                        buf,
                        &f_off,
                        fty,
                        bound.as_expr(),
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let specs: Vec<(u64, FieldKey, TypeId)> = fields
                    .iter()
                    .filter(|f| !self.table.is_zst(f.ty))
                    .map(|f| (f.offset, f.key, f.ty))
                    .collect();
                for (foff, fkey, fty) in specs {
                    let f_off = add_byte_offset(off.clone(), foff);
                    let f_val = value::field_expr(self.interns, val.clone(), fkey);
                    let bound = self.bind_atom(stmts, f_val);
                    self.write_byte_layout_sub_bound(
                        stmts,
                        buf,
                        &f_off,
                        fty,
                        bound.as_expr(),
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            _ => Err(decline(
                OpClass::Place,
                "ByteLayoutUnion write of unsupported non-POD field type",
            )),
        }
    }

    fn emit_write_int_le(
        &mut self,
        stmts: &mut Vec<Stmt>,
        buf: &Expr,
        off: &Expr,
        width: IntWidth,
        val: &Expr,
    ) {
        match width {
            IntWidth::W8 => {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), off.clone()),
                    jsast::binary(BinOp::BitAnd, val.clone(), jsast::num(255.0)),
                ));
            }
            IntWidth::W16 => {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), off.clone()),
                    jsast::binary(BinOp::BitAnd, val.clone(), jsast::num(255.0)),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), add_byte_offset(off.clone(), 1)),
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::binary(BinOp::UShr, val.clone(), jsast::num(8.0)),
                        jsast::num(255.0),
                    ),
                ));
            }
            IntWidth::W32 => {
                emit_write_u32_le(stmts, buf, off, 0, val);
            }
            IntWidth::W64 => {
                let (bind_lo, lo_id) = self.temp(bigint_as_u32_number(val.clone()));
                let (bind_hi, hi_id) = self.temp(bigint_as_u32_number(jsast::binary(
                    BinOp::Shr,
                    val.clone(),
                    bigint_call(jsast::num(32.0)),
                )));
                stmts.push(bind_lo);
                stmts.push(bind_hi);
                emit_write_u32_le(stmts, buf, off, 0, &lo_id);
                emit_write_u32_le(stmts, buf, off, 4, &hi_id);
            }
            IntWidth::W128 => {
                for w in 0..4u64 {
                    let shifted = if w == 0 {
                        val.clone()
                    } else {
                        jsast::binary(
                            BinOp::Shr,
                            val.clone(),
                            bigint_call(jsast::num((w * 32) as f64)),
                        )
                    };
                    let (bind_w, w_id) = self.temp(bigint_as_u32_number(shifted));
                    stmts.push(bind_w);
                    emit_write_u32_le(stmts, buf, off, w * 4, &w_id);
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper mirroring write_byte_layout_sub_bound with array element and length"
    )]
    fn write_byte_layout_array(
        &mut self,
        stmts: &mut Vec<Stmt>,
        buf: &Expr,
        off: &Expr,
        element: TypeId,
        length: u64,
        val: &Expr,
        depth: u8,
    ) -> Res<()> {
        if length == 0 {
            return Ok(());
        }
        let Some(elem_size) = value::size_of(self.table, element) else {
            return Err(decline(
                OpClass::Place,
                "ByteLayoutUnion array write with unsized element",
            ));
        };
        if length <= MAX_INLINE_ARRAY_UNROLL {
            for i in 0..length {
                let eoff = add_byte_offset(off.clone(), i * elem_size);
                let eval = jsast::index(val.clone(), jsast::num(i as f64));
                let bound = self.bind_atom(stmts, eval);
                self.write_byte_layout_sub_bound(
                    stmts,
                    buf,
                    &eoff,
                    element,
                    bound.as_expr(),
                    depth + 1,
                )?;
            }
            return Ok(());
        }
        let idx_name = self.alloc_temp();
        let idx_id = jsast::id(idx_name.clone());
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(idx_name.clone()),
            jsast::num(0.0),
        ));
        let mut loop_body = Vec::new();
        let eoff = add_scaled_byte_offset(off.clone(), idx_id.clone(), elem_size);
        let eval = jsast::index(val.clone(), idx_id.clone());
        let bound = self.bind_atom(&mut loop_body, eval);
        self.write_byte_layout_sub_bound(
            &mut loop_body,
            buf,
            &eoff,
            element,
            bound.as_expr(),
            depth + 1,
        )?;
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            jsast::AssignTarget::ident(idx_name),
            jsast::num(1.0),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, idx_id, jsast::num(length as f64)),
            loop_body,
        ));
        Ok(())
    }

    /// Creates a live aliasing reference (`!is_raw`) or raw pointer (`is_raw`) to a sub-place
    /// inside a `ByteLayoutUnion`'s `Uint8Array` backing buffer.
    pub(in crate::lower::js) fn borrow_byte_layout_sub(
        &mut self,
        buf: Expr,
        off: Expr,
        ty: TypeId,
        is_raw: bool,
    ) -> Res<Expr> {
        let (pre, buf_tail) = super::ptr::peel_seq(buf);
        let mut seq = pre;
        if self.table.is_zst(ty) {
            return Ok(super::ptr::sequenced_vec(seq, ptr::slot(buf_tail, off)));
        }
        let peeled = self.table.peeled(ty);
        let want_thin_ref = !is_raw && self.table.is_indirect(ty);

        if let Some(size) = byte_layout_union_size_table(self.table, peeled) {
            return Ok(self.borrow_byte_sub_buffer(seq, buf_tail, off, size, false, want_thin_ref));
        }
        if let Some(layout) = self.pod_flat_layout(peeled) {
            return Ok(self.borrow_byte_sub_buffer(
                seq,
                buf_tail,
                off,
                layout.len,
                layout.elem.signed(),
                want_thin_ref,
            ));
        }
        if let Some(signed) = one_byte_int_signedness(self.table, peeled) {
            let slot = ptr::slot(buf_tail, off);
            let expr = if signed {
                shim_call(ShimHelper::ByteSign, vec![slot, Expr::Bool(true)])
            } else {
                slot
            };
            return Ok(super::ptr::sequenced_vec(seq, expr));
        }
        if let Some((tag, size)) = scalar_view_tag_for_union_leaf(self.table, peeled) {
            let slot = ptr::slot(buf_tail, off);
            let view = shim_call(
                ShimHelper::ScalarView,
                vec![slot, jsast::num(size as f64), jsast::string(tag)],
            );
            return Ok(super::ptr::sequenced_vec(seq, view));
        }
        if let Some(TypeKind::Array { element, length }) = self.table.get(peeled).map(|d| &d.kind) {
            if let Some(signed) = one_byte_int_signedness(self.table, *element) {
                return Ok(self.borrow_byte_sub_buffer(
                    seq,
                    buf_tail,
                    off,
                    *length,
                    signed,
                    want_thin_ref,
                ));
            }
        }
        if let Some((size, dag)) =
            pod_codec::classify_union_pod_dag(self.table, self.interns, peeled, self.plans.pod_flat)
        {
            let dag = self.hoist_ptr_const("$udag", dag);
            let expr = if want_thin_ref {
                shim_call(
                    ShimHelper::PodUnbyteRef,
                    vec![buf_tail, jsast::num(size as f64), dag, off],
                )
            } else {
                shim_call(
                    ShimHelper::PodUnbyteView,
                    vec![
                        ptr::slot(buf_tail, off),
                        jsast::num(size as f64),
                        dag,
                        Expr::Bool(true),
                    ],
                )
            };
            return Ok(super::ptr::sequenced_vec(seq, expr));
        }
        let _ = &mut seq;
        Err(decline(
            OpClass::Place,
            "escaping borrow of unsupported ByteLayoutUnion sub-place",
        ))
    }

    fn borrow_byte_sub_buffer(
        &mut self,
        mut seq: Vec<Expr>,
        buf: Expr,
        off: Expr,
        len: u64,
        signed: bool,
        want_thin_ref: bool,
    ) -> Expr {
        if !want_thin_ref {
            let window = if signed {
                let signed_slot = shim_call(
                    ShimHelper::ByteSign,
                    vec![ptr::slot(buf, off), Expr::Bool(true)],
                );
                let s = self.bind_atom_seq(&mut seq, signed_slot);
                ptr::window_slot(
                    ptr::slot_buf(s.to_expr()),
                    ptr::slot_off(s.into_expr()),
                    len,
                )
            } else {
                ptr::window_slot(buf, off, len)
            };
            return super::ptr::sequenced_vec(seq, window);
        }
        let b = self.bind_atom_seq(&mut seq, buf);
        let o = self.bind_atom_seq(&mut seq, off);
        let ctor = if signed { "Int8Array" } else { "Uint8Array" };
        let is_ta = jsast::binary(
            BinOp::And,
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![b.to_expr()],
            ),
            jsast::unary(
                UnOp::Not,
                jsast::binary(BinOp::Instanceof, b.to_expr(), jsast::id("DataView")),
            ),
        );
        let byte_off = jsast::binary(
            BinOp::Add,
            jsast::member(b.to_expr(), "byteOffset"),
            o.to_expr(),
        );
        let fast = jsast::cond(
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictEq, o.to_expr(), jsast::num(0.0)),
                    jsast::binary(BinOp::Instanceof, b.to_expr(), jsast::id(ctor)),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(b.to_expr(), "length"),
                    jsast::num(len as f64),
                ),
            ),
            b.to_expr(),
            jsast::new(
                jsast::id(ctor),
                vec![
                    jsast::member(b.to_expr(), "buffer"),
                    byte_off,
                    jsast::num(len as f64),
                ],
            ),
        );
        let fallback_window = if signed {
            let s_slot = shim_call(
                ShimHelper::ByteSign,
                vec![ptr::slot(b.into_expr(), o.into_expr()), Expr::Bool(true)],
            );
            let s_id = jsast::id("$sb");
            jsast::call(
                jsast::arrow(
                    vec!["$sb".to_owned()],
                    shim_call(
                        ShimHelper::ArrayRef,
                        vec![
                            ptr::window_slot(ptr::slot_buf(s_id.clone()), ptr::slot_off(s_id), len),
                            jsast::num(len as f64),
                            jsast::num(1.0),
                        ],
                    ),
                ),
                vec![s_slot],
            )
        } else {
            shim_call(
                ShimHelper::ArrayRef,
                vec![
                    ptr::window_slot(b.into_expr(), o.into_expr(), len),
                    jsast::num(len as f64),
                    jsast::num(1.0),
                ],
            )
        };
        super::ptr::sequenced_vec(seq, jsast::cond(is_ta, fast, fallback_window))
    }
}

fn read_int_le_expr(buf: &Expr, off: &Expr, signed: bool, width: IntWidth) -> Expr {
    match width {
        IntWidth::W8 => {
            if signed {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(
                        BinOp::Shl,
                        jsast::index(buf.clone(), off.clone()),
                        jsast::num(24.0),
                    ),
                    jsast::num(24.0),
                )
            } else {
                byte_expr(buf.clone(), off.clone(), 0)
            }
        }
        IntWidth::W16 => {
            let raw = jsast::binary(
                BinOp::BitOr,
                byte_expr(buf.clone(), off.clone(), 0),
                jsast::binary(
                    BinOp::Shl,
                    byte_expr(buf.clone(), off.clone(), 1),
                    jsast::num(8.0),
                ),
            );
            if signed {
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, raw, jsast::num(16.0)),
                    jsast::num(16.0),
                )
            } else {
                raw
            }
        }
        IntWidth::W32 => {
            let raw = read_u32_le_raw(buf, off, 0);
            if signed {
                raw
            } else {
                jsast::u32_wrap(raw)
            }
        }
        IntWidth::W64 => {
            let lo = jsast::u32_wrap(read_u32_le_raw(buf, off, 0));
            let hi_raw = read_u32_le_raw(buf, off, 4);
            let hi = if signed {
                hi_raw
            } else {
                jsast::u32_wrap(hi_raw)
            };
            jsast::binary(
                BinOp::BitOr,
                bigint_call(lo),
                jsast::binary(BinOp::Shl, bigint_call(hi), bigint_call(jsast::num(32.0))),
            )
        }
        IntWidth::W128 => {
            let mut acc = bigint_call(jsast::u32_wrap(read_u32_le_raw(buf, off, 0)));
            for w in 1..4u64 {
                let raw = read_u32_le_raw(buf, off, w * 4);
                let word = if signed && w == 3 {
                    raw
                } else {
                    jsast::u32_wrap(raw)
                };
                let shifted = jsast::binary(
                    BinOp::Shl,
                    bigint_call(word),
                    bigint_call(jsast::num((w * 32) as f64)),
                );
                acc = jsast::binary(BinOp::BitOr, acc, shifted);
            }
            acc
        }
    }
}

fn emit_copy_byte_slice_into(
    stmts: &mut Vec<Stmt>,
    buf: &Expr,
    off: &Expr,
    val: &Expr,
    len: u64,
    depth: u8,
) {
    if len == 0 {
        return;
    }
    let is_view = jsast::call(
        jsast::member(jsast::id("ArrayBuffer"), "isView"),
        vec![buf.clone()],
    );
    let fast = vec![jsast::expr_stmt(jsast::method_call(
        buf.clone(),
        "set",
        vec![val.clone(), off.clone()],
    ))];
    let slow = if len <= 4 {
        (0..len)
            .map(|i| {
                jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), add_byte_offset(off.clone(), i)),
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::index(val.clone(), jsast::num(i as f64)),
                        jsast::num(255.0),
                    ),
                )
            })
            .collect()
    } else {
        let idx_name = format!("$bk{}", depth);
        let idx_id = jsast::id(idx_name.clone());
        vec![
            jsast::let_(idx_name.clone(), jsast::num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, idx_id.clone(), jsast::num(len as f64)),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            buf.clone(),
                            add_scaled_byte_offset(off.clone(), idx_id.clone(), 1),
                        ),
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::index(val.clone(), idx_id),
                            jsast::num(255.0),
                        ),
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::AssignTarget::ident(idx_name),
                        jsast::num(1.0),
                    )),
                ],
            ),
        ]
    };
    stmts.push(jsast::if_else(is_view, fast, slow));
}
