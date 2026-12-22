//! `char::encode_utf8` constant/dynamic folding, dead scratch-buffer elision, and raw lowering.

use std::collections::{HashMap, HashSet};

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation,
};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::call::Lowered;
use crate::lower::js::{shim_call, value, JsCx, Res};

use super::has_16_hex_hash;

struct EncodeUtf8UseGraph<'a> {
    op_uses: HashMap<ValueId, Vec<&'a Op>>,
    term_uses: HashSet<ValueId>,
}

impl<'a> EncodeUtf8UseGraph<'a> {
    fn build(func: &'a Func) -> Self {
        let mut op_uses: HashMap<ValueId, Vec<&'a Op>> = HashMap::new();
        let mut term_uses = HashSet::new();
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    let list = op_uses.entry(u).or_default();
                    if !list.last().is_some_and(|prev| std::ptr::eq(*prev, op)) {
                        list.push(op);
                    }
                });
            }
            block.term.for_each_use(|u| {
                term_uses.insert(u);
            });
        }
        Self { op_uses, term_uses }
    }
}

impl JsCx<'_> {
    /// Statically guaranteed minimum byte length of a mutable byte slice `&mut [u8]`.
    fn static_slice_min_len(&self, mut v: ValueId) -> Option<usize> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                    if path.is_empty() =>
                {
                    let ty = match root {
                        Root::Cell(c) => self.cell_ty(*c).ok()?,
                        Root::Value(x) => self.ty_of(*x).ok()?,
                    };
                    let peeled = self.table.peeled(ty);
                    if let Some(TypeKind::Array { element, length }) =
                        value::kind(self.table, peeled)
                    {
                        if self.table.byte_element(*element) {
                            return usize::try_from(*length).ok();
                        }
                    }
                    return None;
                }
                OpKind::SliceView { len, .. } => {
                    let bits = self.const_scalar_u128(*len)?;
                    return usize::try_from(bits).ok();
                }
                _ => return None,
            }
        }
        None
    }

    /// Underlying `[u8; N]` scratch cell behind `dst: &mut [u8]`, if uniquely identifiable.
    fn cell_of_encode_utf8_dst(&self, mut v: ValueId) -> Option<CellId> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if path.is_empty() => return Some(*cell),
                _ => return None,
            }
        }
        None
    }

    fn is_core_encode_utf8_callee(&self, callee: &RCallee) -> bool {
        let RCallee::Direct { item, link_name } = callee else {
            return false;
        };
        if !self.plans.items.get(item).is_some_and(|e| e.is_core) {
            return false;
        }
        self.interns
            .str(*link_name)
            .is_some_and(is_core_encode_utf8_raw_link_name)
    }

    /// Recognizes a call to authenticated `core::char::methods::encode_utf8_raw*` / `encode_utf8`
    /// whose destination buffer is statically proven large enough for the encoded UTF-8 bytes
    /// (meaning the panic branch is unreachable and any `#[track_caller]` `$loc` is dead):
    /// - Constant `char`: `min_len >= ch.len_utf8()`;
    /// - Dynamic `char` / `u32` scalar on a stack `[u8; N]` cell: `min_len >= 4`.
    fn encode_utf8_call(&self, op: &Op) -> Option<(ValueId, ValueId, Option<char>)> {
        let OpKind::Call { callee, args, .. } = &op.kind else {
            return None;
        };
        if !self.is_core_encode_utf8_callee(callee) {
            return None;
        }
        let [ch_v, dst_v] = args.as_slice() else {
            return None;
        };
        let res = op.result?;
        let res_ty = self.table.peeled(self.ty_of(res).ok()?);
        let is_mut_byte_slice_or_str = match value::kind(self.table, res_ty) {
            Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) => match value::kind(self.table, self.table.peeled(*pointee)) {
                Some(TypeKind::Str) => true,
                Some(TypeKind::Slice(elem)) => self.table.byte_element(*elem),
                _ => false,
            },
            _ => false,
        };
        if !is_mut_byte_slice_or_str {
            return None;
        }
        let min_len = self.static_slice_min_len(*dst_v)?;
        if let Some(ch) = self.const_char_value(*ch_v) {
            if min_len < ch.len_utf8() {
                return None;
            }
            return Some((*ch_v, *dst_v, Some(ch)));
        }
        if min_len < 4 || self.cell_of_encode_utf8_dst(*dst_v).is_none() {
            return None;
        }
        let ch_ty = self.table.peeled(self.ty_of(*ch_v).ok()?);
        let is_char_or_u32 = matches!(
            value::kind(self.table, ch_ty),
            Some(
                TypeKind::Char
                    | TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    }
            )
        );
        if !is_char_or_u32 {
            return None;
        }
        Some((*ch_v, *dst_v, None))
    }

    /// Recognizes a constant-char call to authenticated `core::char::methods::encode_utf8_raw*` /
    /// `encode_utf8` whose destination buffer is statically proven large enough for the encoded
    /// UTF-8 bytes (meaning the panic branch is unreachable and any `#[track_caller]` `$loc` is
    /// dead).
    fn encode_utf8_const_call(&self, op: &Op) -> Option<(char, ValueId)> {
        let (_, dst_v, ch_opt) = self.encode_utf8_call(op)?;
        Some((ch_opt?, dst_v))
    }

    /// Resolves a `&str` / `&mut str` / `&[u8]` value produced by constant `char::encode_utf8`
    /// (either a direct `encode_utf8_raw` call or an inlined 1-byte ASCII `StoreThrough` +
    /// `SliceView` / raw-pointer slice construction) directly to its raw UTF-8 bytes.
    pub(super) fn const_utf8_bytes_from_encoded_str(&self, mut v: ValueId) -> Option<Vec<u8>> {
        if !self.opts.is_optimized() || self.is_fat_str() {
            return None;
        }
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                v = self.resolve_single_pred_block_param(v)?;
                continue;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => v = *src,
                OpKind::Call { .. } => {
                    let (ch, _) = self.encode_utf8_const_call(def)?;
                    let mut buf = [0u8; 4];
                    let utf8 = ch.encode_utf8(&mut buf);
                    return Some(utf8.as_bytes().to_vec());
                }
                OpKind::SliceView { ptr: base_ptr, len } => {
                    return self.const_utf8_byte_from_slice_store(v, *base_ptr, *len);
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if fields.len() == 2
                    && matches!(
                        value::kind(self.table, self.table.peeled(*ty)),
                        Some(TypeKind::RawPointer { .. })
                    ) =>
                {
                    return self.const_utf8_byte_from_slice_store(v, fields[0], fields[1]);
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2 && self.interns.str(*name) == Some("aggregate_raw_ptr") =>
                {
                    return self.const_utf8_byte_from_slice_store(v, args[0], args[1]);
                }
                _ => return None,
            }
        }
        None
    }

    fn single_pred_non_invoke(&self, target: RBlockId) -> Option<(RBlockId, &[ValueId])> {
        if target == RBlockId(0) {
            return None;
        }
        let mut found: Option<(RBlockId, &[ValueId])> = None;
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            match &block.term {
                RTerm::Goto(t) => {
                    if t.block == target {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((block_id, t.args.as_slice()));
                    }
                }
                RTerm::Switch { cases, default, .. } => {
                    for case in cases {
                        if case.target.block == target {
                            if found.is_some() {
                                return None;
                            }
                            found = Some((block_id, case.target.args.as_slice()));
                        }
                    }
                    if default.block == target {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((block_id, default.args.as_slice()));
                    }
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    if normal.block == target || unwind.block == target {
                        return None;
                    }
                }
                RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
            }
        }
        found.filter(|(pred, _)| *pred != target)
    }

    fn resolve_single_pred_block_param(&self, v: ValueId) -> Option<ValueId> {
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            if let Some(idx) = block.params.iter().position(|p| *p == v) {
                let (_, args) = self.single_pred_non_invoke(block_id)?;
                return args.get(idx).copied();
            }
        }
        None
    }

    fn const_utf8_byte_from_slice_store(
        &self,
        slice_val: ValueId,
        base_ptr: ValueId,
        len: ValueId,
    ) -> Option<Vec<u8>> {
        // Inlined `encode_utf8_raw` for 1-byte ASCII: `dst[0] = b; sfp(dst, 1)`.
        if self.const_scalar_u128(len) != Some(1) {
            return None;
        }
        let (bb_id, op_idx) = self.def_loc(slice_val)?;
        let mut cur_bb = RBlockId(bb_id);
        let mut target_base = self.strip_ptr_forwards(base_ptr);
        let mut limit = (op_idx as usize).min(self.func.blocks.get(cur_bb)?.plain_ops.len());
        for _ in 0..5 {
            let block = self.func.blocks.get(cur_bb)?;
            for prior in block.plain_ops[..limit].iter().rev() {
                match &prior.kind {
                    OpKind::StoreThrough {
                        ptr: store_ptr,
                        v: val,
                    } => {
                        if self.is_index_zero_of(*store_ptr, target_base) {
                            let byte = self.const_u8_byte(*val)?;
                            if byte < 128 {
                                return Some(vec![byte]);
                            }
                        }
                        return None;
                    }
                    OpKind::Intrinsic { name, .. }
                        if self
                            .interns
                            .str(*name)
                            .is_some_and(is_readonly_utf8_fold_intrinsic) => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::CellStore { .. }
                    | OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. } => return None,
                    _ => {}
                }
            }
            let (pred_bb, edge_args) = self.single_pred_non_invoke(cur_bb)?;
            if let Some(pi) = block.params.iter().position(|p| *p == target_base) {
                target_base = self.strip_ptr_forwards(*edge_args.get(pi)?);
            }
            cur_bb = pred_bb;
            limit = self.func.blocks.get(cur_bb)?.plain_ops.len();
        }
        None
    }

    /// Resolves a `&str` / `&mut str` value produced by constant `char::encode_utf8` (either a
    /// direct `encode_utf8_raw` call or an inlined 1-byte ASCII `StoreThrough` + `SliceView`)
    /// directly to its JS string literal.
    pub(super) fn const_utf8_from_encoded_str(&self, v: ValueId) -> Option<String> {
        let bytes = self.const_utf8_bytes_from_encoded_str(v)?;
        if self.bstr_enabled() {
            Some(bytes.into_iter().map(char::from).collect())
        } else {
            String::from_utf8(bytes).ok()
        }
    }

    fn strip_ptr_forwards(&self, mut v: ValueId) -> ValueId {
        for _ in 0..10 {
            let Some(def) = self.def_of(v) else {
                if let Some(src) = self.resolve_single_pred_block_param(v) {
                    v = src;
                    continue;
                }
                break;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => v = *src,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: src,
                    r: off,
                    ..
                } if self.const_scalar_u128(*off) == Some(0) => v = *src,
                _ => break,
            }
        }
        v
    }

    fn is_zero_index_proj(&self, path: &[Proj]) -> bool {
        match path {
            []
            | [Proj::Deref]
            | [Proj::ConstantIndex {
                offset: 0,
                from_end: false,
                ..
            }]
            | [Proj::Deref, Proj::ConstantIndex {
                offset: 0,
                from_end: false,
                ..
            }] => true,
            [Proj::Index(idx)] | [Proj::Deref, Proj::Index(idx)] => {
                self.const_scalar_u128(*idx) == Some(0)
            }
            _ => false,
        }
    }

    fn is_index_zero_of(&self, mut ptr_v: ValueId, target_base: ValueId) -> bool {
        for _ in 0..10 {
            if ptr_v == target_base {
                return true;
            }
            let Some(def) = self.def_of(ptr_v) else {
                if let Some(src) = self.resolve_single_pred_block_param(ptr_v) {
                    ptr_v = src;
                    continue;
                }
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                } => ptr_v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if self.is_zero_index_proj(path) => ptr_v = *src,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: src,
                    r: off,
                    ..
                } if self.const_scalar_u128(*off) == Some(0) => ptr_v = *src,
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && matches!(
                            self.interns.str(*name),
                            Some("offset" | "arith_offset" | "slice_get_unchecked")
                        )
                        && self.const_scalar_u128(args[1]) == Some(0) =>
                {
                    ptr_v = args[0];
                }
                _ => break,
            }
        }
        if ptr_v == target_base {
            return true;
        }
        match (
            self.def_of(ptr_v).map(|d| &d.kind),
            self.def_of(target_base).map(|d| &d.kind),
        ) {
            (Some(OpKind::CellLoad(a)), Some(OpKind::CellLoad(b))) => a == b,
            (
                Some(
                    OpKind::BorrowView {
                        root: Root::Cell(a),
                        path: pa,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(a),
                        path: pa,
                        ..
                    },
                ),
                Some(
                    OpKind::BorrowView {
                        root: Root::Cell(b),
                        path: pb,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(b),
                        path: pb,
                        ..
                    },
                ),
            ) => a == b && self.is_zero_index_proj(pa) && self.is_zero_index_proj(pb),
            _ => false,
        }
    }

    fn const_u8_byte(&self, mut v: ValueId) -> Option<u8> {
        for _ in 0..6 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    return Some((*bits & 0xFF) as u8);
                }
                _ => return None,
            }
        }
        None
    }

    fn is_pure_const_u8_array_init(&self, mut v: ValueId) -> bool {
        for _ in 0..4 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Const(_) => return true,
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Repeat { v: elem, .. } => {
                    return self.is_pure_const_u8_array_init(*elem);
                }
                OpKind::Aggregate { fields, .. } => {
                    return fields.iter().all(|f| self.is_pure_const_u8_array_init(*f));
                }
                _ => return false,
            }
        }
        false
    }

    /// True when `op` is a string search/strip call that folds `needle_val` to a constant string
    /// via `const_utf8_from_encoded_str` without evaluating `expr_of(needle_val)`.
    fn is_folded_encoded_str_consumer(&self, op: &Op, needle_val: ValueId) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if let CallSemantic::Standard(operation) = semantic {
            match operation {
                StandardOperation::BstrStartsWith
                | StandardOperation::BstrEndsWith
                | StandardOperation::BstrContains => {
                    return !self.is_fat_str()
                        && self.opts.is_optimized()
                        && args.len() == 2
                        && args[1] == needle_val
                        && args[0] != needle_val;
                }
                StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr => {
                    return self.bstr_enabled()
                        && self.opts.is_optimized()
                        && args.len() == 4
                        && args[3] == needle_val
                        && !args[..3].contains(&needle_val);
                }
                StandardOperation::StrStartsWith
                | StandardOperation::StrEndsWith
                | StandardOperation::StrContains
                | StandardOperation::StrFind
                | StandardOperation::StrRFind
                | StandardOperation::StrStripPrefix
                | StandardOperation::StrStripSuffix => {
                    if !self.bstr_enabled()
                        || args.len() != 2
                        || args[1] != needle_val
                        || args[0] == needle_val
                    {
                        return false;
                    }
                    let Some(res) = op.result else {
                        return false;
                    };
                    let RCallee::Direct { item, .. } = callee else {
                        return false;
                    };
                    if self.abi_plan().is_some_and(|abi| {
                        abi.call_signature(*item)
                            .is_some_and(|sig| sig.result.is_some())
                    }) {
                        return false;
                    }
                    if !self.is_str_val(args[0]).unwrap_or(false)
                        || !self.is_str_val(args[1]).unwrap_or(false)
                    {
                        return false;
                    }
                    if matches!(
                        operation,
                        StandardOperation::StrFind
                            | StandardOperation::StrRFind
                            | StandardOperation::StrStripPrefix
                            | StandardOperation::StrStripSuffix
                    ) && self.option_variants(res).ok().flatten().is_none()
                    {
                        return false;
                    }
                    return true;
                }
                _ => {}
            }
        }
        if let RCallee::Direct { item, .. } = callee {
            if !self.is_fat_str()
                && self.opts.is_optimized()
                && args.len() == 2
                && args[1] == needle_val
                && args[0] != needle_val
                && self
                    .ascii()
                    .is_some_and(|a| a.is_slice_starts_with(*item) || a.is_slice_ends_with(*item))
                && op.result.is_some_and(|res| {
                    self.ty_of(res).ok().is_some_and(|ty| {
                        matches!(
                            value::kind(self.table, self.table.peeled(ty)),
                            Some(TypeKind::Bool)
                        )
                    })
                })
                && self.byte_view(args[0]).is_some_and(|hbv| hbv.is_slice())
            {
                return true;
            }
        }
        false
    }

    fn forwards_encoded_str(op: &Op, src_val: ValueId) -> bool {
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Transmute
                    | CastKind::Subtype,
                v: src,
                ..
            } => *src == src_val,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(src),
                path,
                ..
            } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => *src == src_val,
            _ => false,
        }
    }

    fn forwards_scratch_ptr(op: &Op, src_val: ValueId, allow_mut_view: bool) -> bool {
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                ..
            } => *src == src_val,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(src),
                path,
                mutable: true,
            } if allow_mut_view && path.is_empty() => *src == src_val,
            _ => false,
        }
    }

    fn is_nonempty_byte_array_ty(&self, ty: TypeId) -> bool {
        matches!(
            value::kind(self.table, self.table.peeled(ty)),
            Some(TypeKind::Array { element, length })
                if *length > 0 && self.table.byte_element(*element)
        )
    }

    /// True when `op` converts a mutable `&mut [u8]` / `&mut str` result of constant
    /// `char::encode_utf8*` directly into an immutable `&str` (`BorrowView(&*m, mutable: false)`
    /// or `Cast` to `&str`), which `emit.rs` folds directly into a constant JS byte-string literal
    /// whenever the scratch buffer is otherwise dead.
    fn is_folded_immutable_str_conversion(&self, op: &Op, src_val: ValueId) -> bool {
        if !self.opts.is_optimized() || !self.bstr_enabled() || self.is_fat_str() {
            return false;
        }
        let Some(res) = op.result else {
            return false;
        };
        if !self.is_str_val(res).unwrap_or(false) {
            return false;
        }
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } => *src == src_val && matches!(path.as_slice(), [Proj::Deref]),
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => *src == src_val && !self.is_str_val(*src).unwrap_or(false),
            _ => false,
        }
    }

    /// Returns all `(block, op_idx)` sites that materialize `orig_src` into an immutable `&str`
    /// (`BorrowView([Deref], mutable: false)` or non-`&str` -> `&str` `Cast`).
    fn immutable_str_materialization_sites(&self, orig_src: ValueId) -> Vec<(RBlockId, usize)> {
        let mut sites = Vec::new();
        for (bi, block) in self.func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                if self.is_folded_immutable_str_conversion(op, orig_src) {
                    sites.push((bi, oi));
                }
            }
        }
        sites
    }

    /// True when every op between `enc_val` and every `&str` materialization of `orig_src` is
    /// provably non-mutating, guaranteeing the scratch buffer bytes written by `encode_utf8*` are
    /// intact when read (even if the scratch cell stays live afterward, e.g. `CharSearcher::new`).
    fn encode_utf8_unmutated_before_str_materialization(
        &self,
        enc_val: ValueId,
        orig_src: ValueId,
    ) -> bool {
        let Some((enc_blk_u32, enc_idx_u32)) = self.def_loc(enc_val) else {
            return false;
        };
        let enc_blk = RBlockId(enc_blk_u32);
        let enc_idx = enc_idx_u32 as usize;
        let sites = self.immutable_str_materialization_sites(orig_src);
        if sites.is_empty() {
            return false;
        }
        let is_non_mutating = |op: &Op| {
            crate::lower::fuse::op_purity(&op.kind) != crate::lower::fuse::Purity::Effect
                || matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                )
        };
        for (mat_blk, mat_idx) in sites {
            if mat_blk == enc_blk {
                if mat_idx <= enc_idx {
                    return false;
                }
                if !self.func.blocks[enc_blk]
                    .all_ops()
                    .skip(enc_idx + 1)
                    .take(mat_idx - enc_idx - 1)
                    .all(is_non_mutating)
                {
                    return false;
                }
            } else {
                let Some((pred_blk, _)) = self.single_pred_non_invoke(mat_blk) else {
                    return false;
                };
                if pred_blk != enc_blk {
                    return false;
                }
                if !self.func.blocks[enc_blk]
                    .all_ops()
                    .skip(enc_idx + 1)
                    .all(is_non_mutating)
                    || !self.func.blocks[mat_blk]
                        .all_ops()
                        .take(mat_idx)
                        .all(is_non_mutating)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Resolves a dynamic `char` / `u32` operand `ch_v` of `encode_utf8*` to a pure JS atom valid
    /// at every `&str` materialization site of `orig_src` (guarding against register-coalescing
    /// reuse of the variable name between `enc_val` and the materialization).
    pub(super) fn try_dynamic_char_expr_at(
        &self,
        mut ch_v: ValueId,
        enc_val: ValueId,
        orig_src: ValueId,
    ) -> Option<Expr> {
        for _ in 0..8 {
            if !self.is_inline(ch_v) {
                break;
            }
            let def = self.def_of(ch_v)?;
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => ch_v = *inner,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: inner,
                    from,
                    to,
                } if matches!(
                    value::kind(self.table, self.table.peeled(*from)),
                    Some(
                        TypeKind::Char
                            | TypeKind::Integer {
                                signed: false,
                                width: IntWidth::W32,
                            }
                    )
                ) && matches!(
                    value::kind(self.table, self.table.peeled(*to)),
                    Some(
                        TypeKind::Char
                            | TypeKind::Integer {
                                signed: false,
                                width: IntWidth::W32,
                            }
                    )
                ) =>
                {
                    ch_v = *inner;
                }
                _ => return None,
            }
        }
        if self.is_inline(ch_v) {
            return None;
        }
        let name = self.plan.names.get(&ch_v)?;
        let (enc_blk_u32, enc_idx_u32) = self.def_loc(enc_val)?;
        let enc_blk = RBlockId(enc_blk_u32);
        let enc_idx = enc_idx_u32 as usize;
        let sites = self.immutable_str_materialization_sites(orig_src);
        if sites.is_empty() {
            return None;
        }
        let overwrites_name = |op: &Op| {
            op.result
                .is_some_and(|r| r != ch_v && self.plan.names.get(&r).is_some_and(|n| n == name))
        };
        for (mat_blk, mat_idx) in sites {
            if mat_blk == enc_blk {
                if mat_idx <= enc_idx {
                    return None;
                }
                if self.func.blocks[enc_blk]
                    .all_ops()
                    .skip(enc_idx)
                    .take(mat_idx - enc_idx)
                    .any(overwrites_name)
                {
                    return None;
                }
            } else {
                let (pred_blk, _) = self.single_pred_non_invoke(mat_blk)?;
                if pred_blk != enc_blk {
                    return None;
                }
                if self.func.blocks[mat_blk]
                    .params
                    .iter()
                    .any(|p| *p != ch_v && self.plan.names.get(p).is_some_and(|n| n == name))
                    || self.func.blocks[enc_blk]
                        .all_ops()
                        .skip(enc_idx)
                        .any(overwrites_name)
                    || self.func.blocks[mat_blk]
                        .all_ops()
                        .take(mat_idx)
                        .any(overwrites_name)
                {
                    return None;
                }
            }
        }
        Some(jsast::id(name.clone()))
    }

    /// Folds an immutable `&str` conversion (`BorrowView(&*m, mutable: false)` or `Cast` to `&str`)
    /// from an authenticated `core::char::methods::encode_utf8*` call whenever the scratch buffer
    /// is dead or proven unmutated between `encode_utf8*` and the read:
    /// - a constant byte-string literal (e.g. `"/"`) when `ch` is constant, or
    /// - `__rt.bstr_char(c)` when `ch` is dynamic on a stack `[u8; N]` (`N >= 4`) scratch buffer.
    pub(in crate::lower::js) fn try_fold_const_encoded_str_materialization(
        &self,
        mut src: ValueId,
        result_ty: TypeId,
    ) -> Option<Expr> {
        if !self.opts.is_optimized()
            || !self.bstr_enabled()
            || self.is_fat_str()
            || !crate::lower::bstr::is_str_pointer(self.table, result_ty)
        {
            return None;
        }
        let orig_src = src;
        for _ in 0..16 {
            let def = self.def_of(src)?;
            match &def.kind {
                OpKind::Copy(prev)
                | OpKind::Move(prev)
                | OpKind::Cast {
                    kind:
                        CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: prev,
                    ..
                } => src = *prev,
                OpKind::BorrowView {
                    root: Root::Value(prev),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(prev),
                    path,
                    ..
                } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => src = *prev,
                OpKind::Call { .. } => {
                    let (ch_v, dst_v, ch_opt) = self.encode_utf8_call(def)?;
                    let enc_res = def.result?;
                    let unmutated = self
                        .encode_utf8_unmutated_before_str_materialization(enc_res, orig_src)
                        || self
                            .cell_of_encode_utf8_dst(dst_v)
                            .is_some_and(|cell| self.is_dead_encode_utf8_scratch_cell(cell))
                        || self.is_dead_encode_utf8_scratch_val(dst_v);
                    if !unmutated {
                        return None;
                    }
                    if let Some(ch) = ch_opt {
                        let mut buf = [0u8; 4];
                        return Some(jsast::string(crate::lower::bstr::byte_string(
                            ch.encode_utf8(&mut buf),
                        )));
                    }
                    let ch_expr = self.try_dynamic_char_expr_at(ch_v, enc_res, orig_src)?;
                    return Some(shim_call(ShimHelper::BstrChar, vec![ch_expr]));
                }
                _ => return None,
            }
        }
        None
    }

    /// True iff dynamic-char `encode_utf8*` result `root_val` is ONLY consumed by a single
    /// immutable `&str` materialization guaranteed to fold directly to `__rt.bstr_char(ch_v)`.
    fn all_uses_consumed_by_single_dynamic_str_mat_in(
        &self,
        graph: &EncodeUtf8UseGraph<'_>,
        ch_v: ValueId,
        root_val: ValueId,
    ) -> bool {
        let mut tracked = HashSet::from([root_val]);
        let mut worklist = vec![root_val];
        let mut mat_src: Option<ValueId> = None;
        while let Some(v) = worklist.pop() {
            if graph.term_uses.contains(&v) {
                return false;
            }
            for &op in graph.op_uses.get(&v).into_iter().flatten() {
                if self.is_folded_immutable_str_conversion(op, v) {
                    if mat_src.is_some() {
                        return false;
                    }
                    mat_src = Some(v);
                } else if Self::forwards_encoded_str(op, v) {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if !self.is_inline(res) {
                        return false;
                    }
                    if tracked.insert(res) {
                        worklist.push(res);
                    }
                } else if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    // No-op drop does not observe the buffer.
                } else {
                    return false;
                }
            }
        }
        let Some(orig_src) = mat_src else {
            return false;
        };
        self.encode_utf8_unmutated_before_str_materialization(root_val, orig_src)
            && self
                .try_dynamic_char_expr_at(ch_v, root_val, orig_src)
                .is_some()
    }

    /// True iff `root_val` (an `encode_utf8_raw` result) is ONLY consumed by folded string
    /// predicates or folded immutable `&str` conversions through inlined forwarding ops, so the
    /// `encode_utf8_raw` call itself can be completely elided without leaving any uninitialized
    /// local read.
    fn all_uses_consumed_by_folded_str_pred_in(
        &self,
        graph: &EncodeUtf8UseGraph<'_>,
        root_val: ValueId,
    ) -> bool {
        let mut tracked = HashSet::from([root_val]);
        let mut worklist = vec![root_val];
        let mut saw_consumer = false;
        while let Some(v) = worklist.pop() {
            if graph.term_uses.contains(&v) {
                return false;
            }
            for &op in graph.op_uses.get(&v).into_iter().flatten() {
                if self.is_folded_immutable_str_conversion(op, v)
                    || self.is_folded_encoded_str_consumer(op, v)
                {
                    saw_consumer = true;
                } else if Self::forwards_encoded_str(op, v) {
                    let Some(res) = op.result else {
                        return false;
                    };
                    // Every intermediate forwarding value must be inlined so lowering never
                    // emits a standalone statement reading the elided `root_val`.
                    if !self.is_inline(res) {
                        return false;
                    }
                    if tracked.insert(res) {
                        worklist.push(res);
                    }
                } else if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    // No-op drop does not observe the buffer.
                } else {
                    return false;
                }
            }
        }
        saw_consumer
    }

    fn verify_dead_encode_utf8_scratch_ptrs(
        &self,
        initial: Vec<ValueId>,
        allow_mut_view: bool,
    ) -> bool {
        let graph = EncodeUtf8UseGraph::build(self.func);
        let mut tracked: HashSet<ValueId> = initial.iter().copied().collect();
        let mut worklist = initial;
        let mut saw_folded_call = false;
        while let Some(v) = worklist.pop() {
            if graph.term_uses.contains(&v) {
                return false;
            }
            for &op in graph.op_uses.get(&v).into_iter().flatten() {
                if Self::forwards_scratch_ptr(op, v, allow_mut_view) {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if tracked.insert(res) {
                        worklist.push(res);
                    }
                } else if let Some((ch_v, call_dst, ch_opt)) = self.encode_utf8_call(op) {
                    if call_dst != v {
                        return false;
                    }
                    let consumed_ok = op.result.is_some_and(|r| match ch_opt {
                        Some(_) => self.all_uses_consumed_by_folded_str_pred_in(&graph, r),
                        None => {
                            self.all_uses_consumed_by_single_dynamic_str_mat_in(&graph, ch_v, r)
                        }
                    });
                    if !consumed_ok {
                        return false;
                    }
                    saw_folded_call = true;
                } else if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    // No-op drop does not observe the buffer.
                } else {
                    return false;
                }
            }
        }
        saw_folded_call
    }

    /// True iff `cell` is a `[u8; N]` scratch buffer whose only live uses are constant-char
    /// `encode_utf8_raw*` calls whose results are all folded away by string predicates or
    /// immutable `&str` conversions.
    pub(in crate::lower::js) fn is_dead_encode_utf8_scratch_cell(&self, cell: CellId) -> bool {
        if !self.opts.is_optimized()
            || !self.bstr_enabled()
            || self.plan.param_cells.contains_key(&cell)
        {
            return false;
        }
        if !self
            .cell_ty(cell)
            .ok()
            .is_some_and(|ty| self.is_nonempty_byte_array_ty(ty))
        {
            return false;
        }
        let mut ptr_vals = Vec::new();
        for block in self.func.blocks.iter() {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        if !self.is_pure_const_u8_array_init(*v) {
                            return false;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: true,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        mutable: true,
                    } if *c == cell => {
                        if !path.is_empty() {
                            return false;
                        }
                        let Some(res) = op.result else {
                            return false;
                        };
                        ptr_vals.push(res);
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if *c == cell => {}
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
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
                    } if *c == cell => return false,
                    _ => {}
                }
            }
        }
        !ptr_vals.is_empty() && self.verify_dead_encode_utf8_scratch_ptrs(ptr_vals, false)
    }

    /// True iff `dst_v` traces back to an SSA-value `[u8; N]` pure constant scratch array (such as
    /// `Repeat(0u8, 4)`) whose only live uses are constant-char `encode_utf8_raw*` calls whose
    /// results are all folded away by string predicates.
    fn is_dead_encode_utf8_scratch_val(&self, mut dst_v: ValueId) -> bool {
        if !self.opts.is_optimized() || !self.bstr_enabled() {
            return false;
        }
        let mut arr_val = None;
        for _ in 0..8 {
            let Some(def) = self.def_of(dst_v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } => dst_v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: true,
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable: true,
                } if path.is_empty() => {
                    arr_val = Some(*src);
                    break;
                }
                _ => return false,
            }
        }
        let Some(arr_v) = arr_val else {
            return false;
        };
        if !self
            .ty_of(arr_v)
            .ok()
            .is_some_and(|ty| self.is_nonempty_byte_array_ty(ty))
            || !self.is_pure_const_u8_array_init(arr_v)
        {
            return false;
        }
        self.verify_dead_encode_utf8_scratch_ptrs(vec![arr_v], true)
    }

    /// Lowers authenticated `core::char::methods::encode_utf8_raw*` / `encode_utf8`:
    /// - Elides the call completely when its result only feeds folded string predicates or a
    ///   folded immutable `&str` materialization and its scratch `[u8; N]` cell is otherwise dead;
    /// - Otherwise inlines the 1..=4 UTF-8 byte writes directly into the destination buffer
    ///   without a bounds check or helper call (both constant `char` and dynamic `char` on stack
    ///   `[u8; N]` with `N >= 4`).
    pub(in super::super) fn try_lower_encode_utf8_raw(
        &mut self,
        op: &Op,
        _callee: &RCallee,
        _args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some((ch_v, dst_v, ch_opt)) = self.encode_utf8_call(op) else {
            return Ok(None);
        };
        if self
            .cell_of_encode_utf8_dst(dst_v)
            .is_some_and(|cell| self.is_dead_encode_utf8_scratch_cell(cell))
            || self.is_dead_encode_utf8_scratch_val(dst_v)
        {
            return Ok(Some(Lowered::value(jsast::undefined())));
        }
        let mut prelude = Vec::new();
        let dst_expr = self.expr_of(dst_v)?;
        let (buf, off) = match dst_expr {
            Expr::Object(entries) => {
                let mut b_opt = None;
                let mut o_opt = None;
                let mut l_opt = None;
                for (k, v) in entries {
                    if k == ptr::BUF {
                        b_opt = Some(v);
                    } else if k == ptr::OFF {
                        o_opt = Some(v);
                    } else if k == ptr::LEN {
                        l_opt = Some(v);
                    } else {
                        return Ok(None);
                    }
                }
                let (Some(b), Some(o)) = (b_opt, o_opt) else {
                    return Ok(None);
                };
                if let Some(l) = l_opt {
                    if !jsast::is_droppable(&l) {
                        prelude.push(jsast::expr_stmt(l));
                    }
                }
                (
                    self.bind_atom(&mut prelude, b).into_expr(),
                    self.bind_atom(&mut prelude, o).into_expr(),
                )
            }
            other => {
                let d = self.bind_atom(&mut prelude, other);
                (
                    self.bind_atom(&mut prelude, ptr::slot_buf(d.to_expr()))
                        .into_expr(),
                    self.bind_atom(&mut prelude, ptr::slot_off(d.into_expr()))
                        .into_expr(),
                )
            }
        };
        let idx_at = |i: usize| -> Expr {
            if i == 0 {
                off.clone()
            } else if matches!(off, Expr::Num(v) if v == 0.0) {
                jsast::num(i as f64)
            } else {
                jsast::binary(jsast::BinOp::Add, off.clone(), jsast::num(i as f64))
            }
        };
        if let Some(ch) = ch_opt {
            let mut utf8_buf = [0u8; 4];
            let utf8 = ch.encode_utf8(&mut utf8_buf).as_bytes();
            for (i, &byte) in utf8.iter().enumerate() {
                prelude.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(buf.clone(), idx_at(i)),
                    jsast::num(f64::from(byte)),
                ));
            }
            return Ok(Some(Lowered::Value(
                prelude,
                ptr::fat_slice(buf, off, jsast::num(utf8.len() as f64)),
            )));
        }
        // Dynamic `char` / `u32` scalar on a stack `[u8; N]` (`N >= 4`) buffer: inline the 1..=4
        // byte UTF-8 write directly without calling `encode_utf8_raw` or `byte_slice_from_raw_parts`.
        let ch_expr = self.expr_of(ch_v)?;
        let c = self.bind_atom(&mut prelude, ch_expr).into_expr();
        let len_var = self.alloc_temp();
        let len_id = jsast::id(len_var.clone());
        let store = |i: usize, val: Expr| -> Stmt {
            jsast::assign_stmt(jsast::AssignTarget::index(buf.clone(), idx_at(i)), val)
        };
        let set_len = |n: f64| -> Stmt {
            jsast::assign_stmt(jsast::AssignTarget::ident(len_var.clone()), jsast::num(n))
        };
        let shr = |k: f64| jsast::binary(jsast::BinOp::Shr, c.clone(), jsast::num(k));
        let cont = |e: Expr| {
            jsast::binary(
                jsast::BinOp::BitOr,
                jsast::num(0x80_u32 as f64),
                jsast::binary(jsast::BinOp::BitAnd, e, jsast::num(0x3F_u32 as f64)),
            )
        };
        let b1 = vec![store(0, c.clone()), set_len(1.0)];
        let b2 = vec![
            store(
                0,
                jsast::binary(jsast::BinOp::BitOr, jsast::num(0xC0_u32 as f64), shr(6.0)),
            ),
            store(1, cont(c.clone())),
            set_len(2.0),
        ];
        let b3 = vec![
            store(
                0,
                jsast::binary(jsast::BinOp::BitOr, jsast::num(0xE0_u32 as f64), shr(12.0)),
            ),
            store(1, cont(shr(6.0))),
            store(2, cont(c.clone())),
            set_len(3.0),
        ];
        let b4 = vec![
            store(
                0,
                jsast::binary(jsast::BinOp::BitOr, jsast::num(0xF0_u32 as f64), shr(18.0)),
            ),
            store(1, cont(shr(12.0))),
            store(2, cont(shr(6.0))),
            store(3, cont(c.clone())),
            set_len(4.0),
        ];
        let if_3_4 = jsast::if_else(
            jsast::binary(jsast::BinOp::Lt, c.clone(), jsast::num(0x1_0000_u32 as f64)),
            b3,
            b4,
        );
        let if_2_34 = jsast::if_else(
            jsast::binary(jsast::BinOp::Lt, c.clone(), jsast::num(0x800_u32 as f64)),
            b2,
            vec![if_3_4],
        );
        let if_1_234 = jsast::if_else(
            jsast::binary(jsast::BinOp::Lt, c, jsast::num(0x80_u32 as f64)),
            b1,
            vec![if_2_34],
        );
        prelude.push(if_1_234);
        Ok(Some(Lowered::Value(
            prelude,
            ptr::fat_slice(buf, off, len_id),
        )))
    }
}

fn is_readonly_utf8_fold_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ub_checks"
            | "assume"
            | "likely"
            | "unlikely"
            | "cold_path"
            | "aggregate_raw_ptr"
            | "ptr_metadata"
            | "size_of"
            | "align_of"
            | "const_eval_select"
            | "slice_get_unchecked"
            | "offset"
            | "arith_offset"
    )
}

pub(super) fn is_core_encode_utf8_raw_link_name(name: &str) -> bool {
    for prefix in [
        "core$char$methods$encode_utf8_raw$h",
        "core$char$methods$encode_utf8_raw_unchecked$h",
        "core$char$encode_utf8_raw$h",
        "core$char$encode_utf8_raw_unchecked$h",
        "core$char$methods$encode_utf8$h",
    ] {
        if let Some(tail) = name.strip_prefix(prefix) {
            if has_16_hex_hash(tail) {
                return true;
            }
        }
    }
    if let Some(rest) = name.strip_prefix("core$char$methods$impl_") {
        if let Some(hash) = rest.strip_prefix("encode_utf8$h") {
            return has_16_hex_hash(hash);
        }
        if let Some((digits, hash)) = rest.split_once("_encode_utf8$h") {
            return !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && has_16_hex_hash(hash);
        }
    }
    false
}
