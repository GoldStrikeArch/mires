use mires_jir_ssa::repr::{CellId, Op, OpKind, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{CastKind, ConstTree, ItemId, StandardOperation};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::host_str_region::{
    classify_host_str_byte_at, is_core_panic_fmt_link_name, match_host_div_panic_fmt_for_call,
    HostStrByteAtKind,
};
use crate::jir::decline::OpClass;
use crate::lower::js::byte_view::{
    is_byte_slice_array_eq_args, is_immutable_byte_array_ptr, is_immutable_byte_slice_pub,
    is_immutable_byte_slice_ref_ref, ByteViewMode,
};
use crate::lower::js::call::Lowered;
use crate::lower::js::host::ItemIndex;
use crate::lower::js::{decline, shim_call, value, ByteView, JsCx, Res};

const INLINE_BYTE_CMP_MAX: usize = 12;

use super::{guarded_str_affix, has_16_hex_hash, match_bstr_char_arg};

/// Direction of an intercepted `core::str::<impl str>::trim{,_start,_end}_matches` call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TrimMatchesDir {
    Both,
    Start,
    End,
}

/// Predicate form supported for direct `HostUtf16` `str::trim{,_start,_end}_matches` lowering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TrimMatchesPred {
    /// `char` predicate (constant BMP, constant astral surrogate pair, or runtime `char`).
    Char,
    /// Zero-sized `FnDef` or non-capturing ZST `Closure` taking `(char) -> bool`.
    ZstFn {
        item_id: ItemId,
        name: String,
        has_env: bool,
    },
}

/// Recognizes authenticated `core::str::<impl str>::trim{,_start,_end}_matches` helper link names.
pub(crate) fn is_core_str_trim_matches_link_name(name: &str) -> Option<TrimMatchesDir> {
    let rest = name.strip_prefix("core$str$impl_")?;
    let digits_end = rest.bytes().position(|b| !b.is_ascii_digit())?;
    if digits_end == 0 {
        return None;
    }
    let after_digits = &rest[digits_end..];
    for (prefix, dir) in [
        ("_trim_matches$h", TrimMatchesDir::Both),
        ("_trim_start_matches$h", TrimMatchesDir::Start),
        ("_trim_end_matches$h", TrimMatchesDir::End),
    ] {
        if let Some(tail) = after_digits.strip_prefix(prefix) {
            if has_16_hex_hash(tail) {
                return Some(dir);
            }
        }
    }
    None
}

/// Classifies the predicate argument of `core::str::trim{,_start,_end}_matches` for direct
/// `HostUtf16` lowering, failing closed on capturing/mutable closures, slices, `&str` patterns,
/// tracked callers, or DCE'd predicates absent from `item_index`.
pub(crate) fn classify_trim_matches_pred(
    types: &TypeTable,
    pred_ty: TypeId,
    item_index: &ItemIndex,
) -> Option<TrimMatchesPred> {
    let peeled = types.peeled(pred_ty);
    match value::kind(types, peeled)? {
        TypeKind::Char => Some(TrimMatchesPred::Char),
        TypeKind::FnDef { def, .. } if types.is_zst(pred_ty) => {
            let item_id = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let entry = item_index.get(&item_id)?;
            if entry.caller_location || entry.params != Some(1) || entry.arguments.len() != 1 {
                return None;
            }
            let arg_is_char = matches!(
                value::kind(types, types.peeled(entry.arguments[0])),
                Some(TypeKind::Char)
            );
            let res_is_bool = entry.result.is_some_and(|r| {
                matches!(value::kind(types, types.peeled(r)), Some(TypeKind::Bool))
            });
            (arg_is_char && res_is_bool).then(|| TrimMatchesPred::ZstFn {
                item_id,
                name: entry.name.clone(),
                has_env: false,
            })
        }
        TypeKind::Closure { def, upvars, .. } if upvars.is_empty() && types.is_zst(pred_ty) => {
            let item_id = ItemId {
                definition: *def,
                instantiation: peeled.0,
            };
            let entry = item_index.get(&item_id)?;
            if entry.caller_location || entry.params != Some(2) || entry.arguments.len() != 2 {
                return None;
            }
            let user_arg_ty = entry.arguments[1];
            let arg_is_char = match value::kind(types, types.peeled(user_arg_ty)) {
                Some(TypeKind::Char) => true,
                Some(TypeKind::Tuple(elems)) if elems.len() == 1 => {
                    matches!(
                        value::kind(types, types.peeled(elems[0])),
                        Some(TypeKind::Char)
                    )
                }
                _ => false,
            };
            let res_is_bool = entry.result.is_some_and(|r| {
                matches!(value::kind(types, types.peeled(r)), Some(TypeKind::Bool))
            });
            (arg_is_char && res_is_bool).then(|| TrimMatchesPred::ZstFn {
                item_id,
                name: entry.name.clone(),
                has_env: true,
            })
        }
        _ => None,
    }
}

/// Recognizes authenticated `core::slice::ascii::is_ascii{,::runtime,_simple}` helper link names
/// emitted when `rustc` MIR-inlines `str::is_ascii` or `[u8]::is_ascii`.
pub(crate) fn is_core_slice_is_ascii_link_name(name: &str) -> bool {
    for prefix in [
        "core$slice$ascii$is_ascii$runtime$h",
        "core$slice$ascii$is_ascii$h",
        "core$slice$ascii$is_ascii_simple$h",
    ] {
        if let Some(tail) = name.strip_prefix(prefix) {
            if has_16_hex_hash(tail) {
                return true;
            }
        }
    }
    false
}

enum StrRange {
    Full,
    From { start: Expr, range: Expr },
    To { end: Expr, range: Expr },
    Bounds { start: Expr, end: Expr, range: Expr },
}

impl JsCx<'_> {
    /// JavaScript string operation it is on byte strings: a length is `length`, a `&str` or `char`
    /// pattern is a substring search (UTF-8 is self-synchronizing, so a byte-string match of
    /// well-formed text is a match at a char boundary, which is what Rust's searcher reports),
    /// equality is `===` and order is `<` (code-unit order of byte strings is UTF-8 byte order,
    /// which is Rust's). A slice is `substring` behind the char-boundary checks; when they fail
    /// the original call runs instead, so the panic, its message and its location are Rust's own.
    ///
    /// `None` (an ordinary call) for anything the lowering does not see exactly: a callee the
    /// flat ABI reshaped, an unused result, or argument types other than the producer's.
    pub(in super::super) fn lower_str_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
    ) -> Res<Option<Lowered>> {
        let RCallee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        if self.abi_plan().is_some_and(|abi| {
            abi.call_signature(*item)
                .is_some_and(|sig| sig.result.is_some())
        }) {
            return Ok(None);
        }
        let Some(result) = op.result else {
            if operation == StandardOperation::StrIsCharBoundary {
                if let [s, index] = args {
                    if self.is_str_val(*s)? && self.is_const_zero_val(*index) {
                        let s_expr = self.expr_of(*s)?;
                        let stmts = if jsast::is_droppable(&s_expr) {
                            Vec::new()
                        } else {
                            vec![jsast::expr_stmt(s_expr)]
                        };
                        return Ok(Some(Lowered::Done(stmts)));
                    }
                }
            }
            return Ok(None);
        };
        let is_bstr = self.bstr_enabled();
        let mut prelude = Vec::new();
        match operation {
            StandardOperation::StrLen
            | StandardOperation::StrEq
            | StandardOperation::StrEqIgnoreAsciiCase
            | StandardOperation::StrTrim
            | StandardOperation::StrTrimStart
            | StandardOperation::StrTrimEnd
            | StandardOperation::StrTrimAscii
            | StandardOperation::StrTrimAsciiStart
            | StandardOperation::StrTrimAsciiEnd => {
                self.lower_str_basic_call(operation, args, &mut prelude)
            }
            StandardOperation::StrByteAt
                if is_bstr
                    || (self.is_host_utf16()
                        && classify_host_str_byte_at(self.func, self.interns, args).is_some()) =>
            {
                self.lower_str_basic_call(operation, args, &mut prelude)
            }
            StandardOperation::StrSliceUnchecked if is_bstr => {
                self.lower_str_basic_call(operation, args, &mut prelude)
            }
            StandardOperation::StrIsAscii | StandardOperation::SliceIsAscii => {
                self.lower_str_ascii_call(operation, args, &mut prelude)
            }
            StandardOperation::SliceContainsU8
            | StandardOperation::SliceStartsWithU8
            | StandardOperation::SliceEndsWithU8 => {
                self.lower_byte_slice_query_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrIsCharBoundary
                if is_bstr || args.get(1).is_some_and(|&idx| self.is_const_zero_val(idx)) =>
            {
                self.lower_str_ascii_call(operation, args, &mut prelude)
            }
            StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrContains => {
                self.lower_str_search_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrFind | StandardOperation::StrRFind if is_bstr => {
                self.lower_str_search_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrCmp | StandardOperation::StrPartialCmp => {
                self.lower_str_cmp_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrStripPrefix | StandardOperation::StrStripSuffix => {
                self.lower_str_strip_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrSplitOnce | StandardOperation::StrRsplitOnce => {
                self.lower_str_split_once_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrGet if is_bstr => {
                self.lower_str_get_call(args, result, &mut prelude)
            }
            StandardOperation::StrIndex if is_bstr => self.lower_str_index_call(
                callee,
                *item,
                *link_name,
                args,
                track_caller,
                &mut prelude,
            ),
            _ => Ok(None),
        }
    }

    fn lower_str_basic_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let value = match (operation, args) {
            (StandardOperation::StrLen, [s]) if self.is_str_val(*s)? => {
                let s = self.hold_str_val(*s, prelude)?;
                self.str_len(s)
            }
            (StandardOperation::StrByteAt, [s, index]) if self.is_str_val(*s)? => {
                if self.is_host_utf16() {
                    let Some(kind) = classify_host_str_byte_at(self.func, self.interns, args)
                    else {
                        return Ok(None);
                    };
                    let s_expr = self.hold_str_val(*s, prelude)?;
                    match kind {
                        HostStrByteAtKind::ConstAscii => {
                            let idx_expr = self.hold_str_val(*index, prelude)?;
                            jsast::method_call(s_expr, "charCodeAt", vec![idx_expr])
                        }
                        HostStrByteAtKind::FirstByte => {
                            let first_cu =
                                jsast::method_call(s_expr, "charCodeAt", vec![jsast::num(0)]);
                            if self.is_known_ascii(*s) {
                                first_cu
                            } else {
                                // Exact O(1) first UTF-8 byte of well-formed UTF-16:
                                // u < 128 ? u
                                //   : u < 2048 ? (192 | (u >> 6))
                                //   : (u & 64512) === 55296 ? (240 | (((u & 1023) + 64) >> 8))
                                //   : (224 | (u >> 12))
                                let (bind_u, u) = self.temp(first_cu);
                                prelude.push(bind_u);
                                let b4 = jsast::binary(
                                    jsast::BinOp::BitOr,
                                    jsast::num(240),
                                    jsast::binary(
                                        jsast::BinOp::Shr,
                                        jsast::binary(
                                            jsast::BinOp::Add,
                                            jsast::binary(
                                                jsast::BinOp::BitAnd,
                                                u.clone(),
                                                jsast::num(1023),
                                            ),
                                            jsast::num(64),
                                        ),
                                        jsast::num(8),
                                    ),
                                );
                                let b3 = jsast::binary(
                                    jsast::BinOp::BitOr,
                                    jsast::num(224),
                                    jsast::binary(jsast::BinOp::Shr, u.clone(), jsast::num(12)),
                                );
                                let b2 = jsast::binary(
                                    jsast::BinOp::BitOr,
                                    jsast::num(192),
                                    jsast::binary(jsast::BinOp::Shr, u.clone(), jsast::num(6)),
                                );
                                let is_high_surr = jsast::binary(
                                    jsast::BinOp::StrictEq,
                                    jsast::binary(
                                        jsast::BinOp::BitAnd,
                                        u.clone(),
                                        jsast::num(64512),
                                    ),
                                    jsast::num(55296),
                                );
                                jsast::cond(
                                    jsast::binary(jsast::BinOp::Lt, u.clone(), jsast::num(128)),
                                    u.clone(),
                                    jsast::cond(
                                        jsast::binary(jsast::BinOp::Lt, u, jsast::num(2048)),
                                        b2,
                                        jsast::cond(is_high_surr, b4, b3),
                                    ),
                                )
                            }
                        }
                        HostStrByteAtKind::LastByte => {
                            let last_idx = jsast::binary(
                                jsast::BinOp::Sub,
                                jsast::member(s_expr.clone(), "length"),
                                jsast::num(1),
                            );
                            let last_cu = jsast::method_call(s_expr, "charCodeAt", vec![last_idx]);
                            if self.is_known_ascii(*s) {
                                last_cu
                            } else {
                                // Exact O(1) last UTF-8 byte of well-formed UTF-16 (including
                                // astral surrogate pairs, since `0xDC00 & 0x3F === 0`):
                                // `u < 128 ? u : (128 | (u & 63))`.
                                let (bind_u, u) = self.temp(last_cu);
                                prelude.push(bind_u);
                                jsast::cond(
                                    jsast::binary(jsast::BinOp::Lt, u.clone(), jsast::num(128)),
                                    u.clone(),
                                    jsast::binary(
                                        jsast::BinOp::BitOr,
                                        jsast::num(128),
                                        jsast::binary(jsast::BinOp::BitAnd, u, jsast::num(63)),
                                    ),
                                )
                            }
                        }
                    }
                } else {
                    let s = self.hold_str_val(*s, prelude)?;
                    let index = self.hold_str_val(*index, prelude)?;
                    jsast::method_call(s, "charCodeAt", vec![index])
                }
            }
            (StandardOperation::StrSliceUnchecked, [s, start, end]) if self.is_str_val(*s)? => {
                let s = self.hold_str_val(*s, prelude)?;
                let start = self.hold_str_val(*start, prelude)?;
                let end = self.hold_str_val(*end, prelude)?;
                if self.opts.is_optimized() && self.bstr_enabled() {
                    shim_call(ShimHelper::BstrSub, vec![s, start, end])
                } else {
                    jsast::method_call(s, "slice", vec![start, end])
                }
            }
            (StandardOperation::StrEq, [a, b])
                if self.is_str_val(*a)? && self.is_str_val(*b)? =>
            {
                let a = self.hold_str_val(*a, prelude)?;
                let b = self.hold_str_val(*b, prelude)?;
                jsast::binary(jsast::BinOp::StrictEq, a, b)
            }
            (StandardOperation::StrEqIgnoreAsciiCase, [a, b])
                if self.is_str_val(*a)? && self.is_str_val(*b)? =>
            {
                let a = self.hold_str_val(*a, prelude)?;
                let b = self.hold_str_val(*b, prelude)?;
                shim_call(ShimHelper::StrEqIgnoreAsciiCase, vec![a, b])
            }
            (
                StandardOperation::StrTrimAscii
                | StandardOperation::StrTrimAsciiStart
                | StandardOperation::StrTrimAsciiEnd,
                [s],
            ) if self.is_str_val(*s)? => {
                let helper = match operation {
                    StandardOperation::StrTrimAscii => ShimHelper::StrTrimAscii,
                    StandardOperation::StrTrimAsciiStart => ShimHelper::StrTrimAsciiStart,
                    _ => ShimHelper::StrTrimAsciiEnd,
                };
                shim_call(helper, vec![self.hold_str_val(*s, prelude)?])
            }
            (
                StandardOperation::StrTrim
                | StandardOperation::StrTrimStart
                | StandardOperation::StrTrimEnd,
                [s],
            ) if self.is_str_val(*s)? => {
                let helper = if self.is_host_utf16() {
                    match operation {
                        StandardOperation::StrTrim => ShimHelper::HstrTrim,
                        StandardOperation::StrTrimStart => ShimHelper::HstrTrimStart,
                        _ => ShimHelper::HstrTrimEnd,
                    }
                } else {
                    match operation {
                        StandardOperation::StrTrim => ShimHelper::BstrTrim,
                        StandardOperation::StrTrimStart => ShimHelper::BstrTrimStart,
                        _ => ShimHelper::BstrTrimEnd,
                    }
                };
                shim_call(helper, vec![self.hold_str_val(*s, prelude)?])
            }
            _ => return Ok(None),
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_str_ascii_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let table = self.table;
        let value = match (operation, args) {
            // A byte string or HostUtf16 JS string is ASCII iff every UTF-16 code unit is <= 0x7f;
            // `core`'s word-at-a-time scan would otherwise build a byte array and allocate a
            // pointer object per word.
            (StandardOperation::StrIsAscii, [s])
                if self.str_repr.is_js_string() && self.is_str_val(*s)? =>
            {
                let expr = self.expr_of(*s)?;
                if self.is_known_ascii(*s) {
                    if !jsast::is_droppable(&expr) {
                        prelude.push(jsast::expr_stmt(expr));
                    }
                    Expr::Bool(true)
                } else {
                    shim_call(
                        ShimHelper::BstrIsAscii,
                        vec![self.hold_str_atom(expr, prelude)],
                    )
                }
            }
            (StandardOperation::SliceIsAscii, [bytes]) => {
                let Some(expr) = self.lower_slice_is_ascii_expr(*bytes, prelude)? else {
                    return Ok(None);
                };
                expr
            }
            (StandardOperation::StrIsCharBoundary, [s, index]) if self.is_str_val(*s)? => {
                if self.is_const_zero_val(*index) {
                    let s_expr = self.expr_of(*s)?;
                    if !jsast::is_droppable(&s_expr) {
                        prelude.push(jsast::expr_stmt(s_expr));
                    }
                    Expr::Bool(true)
                } else if self.bstr_enabled() {
                    let s_expr = self.hold_str_val(*s, prelude)?;
                    let index_expr = self.hold_str_val(*index, prelude)?;
                    if self.is_known_ascii(*s) {
                        let is_u32 = matches!(
                            value::kind(table, table.peeled(self.ty_of(*index)?)),
                            Some(TypeKind::Integer {
                                signed: false,
                                width: mires_object::jir::types::IntWidth::W8
                                    | mires_object::jir::types::IntWidth::W16
                                    | mires_object::jir::types::IntWidth::W32,
                            })
                        );
                        let le_len = jsast::binary(
                            jsast::BinOp::Le,
                            index_expr.clone(),
                            jsast::member(s_expr, "length"),
                        );
                        if is_u32 {
                            le_len
                        } else {
                            jsast::binary(
                                jsast::BinOp::And,
                                jsast::binary(jsast::BinOp::Ge, index_expr, jsast::num(0)),
                                le_len,
                            )
                        }
                    } else {
                        shim_call(ShimHelper::BstrBoundary, vec![s_expr, index_expr])
                    }
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    /// Lowers an authenticated `core::slice::ascii::is_ascii{,::runtime,_simple}(bytes: &[u8]) -> bool`
    /// call (emitted when `rustc` MIR-inlines `str::is_ascii` or `[u8]::is_ascii`) directly to
    /// `_bstr_is_ascii` / `_bstr_is_ascii_range` / `bytes_is_ascii` without running `core`'s
    /// word-at-a-time pointer loop.
    pub(in super::super) fn try_lower_core_slice_is_ascii(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
    ) -> Res<Option<Lowered>> {
        if self.is_host_utf16() {
            if let Some(lowered) =
                self.try_lower_host_div_panic_fmt(op, callee, args, track_caller)?
            {
                return Ok(Some(lowered));
            }
        }
        if track_caller.is_tracked() {
            return Ok(None);
        }
        let RCallee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        if !self.plans.items.get(item).is_some_and(|e| e.is_core) {
            return Ok(None);
        }
        if self.abi_plan().is_some_and(|abi| {
            abi.call_signature(*item)
                .is_some_and(|sig| sig.result.is_some())
        }) {
            return Ok(None);
        }
        let Some(sym) = self.interns.str(*link_name) else {
            return Ok(None);
        };
        if self.is_host_utf16() {
            if let Some(dir) = is_core_str_trim_matches_link_name(sym) {
                return self.try_lower_host_str_trim_matches(op, *item, dir, args);
            }
        }
        if !is_core_slice_is_ascii_link_name(sym) {
            return Ok(None);
        }
        let ([bytes], Some(result)) = (args, op.result) else {
            return Ok(None);
        };
        if !matches!(
            value::kind(self.table, self.table.peeled(self.ty_of(result)?)),
            Some(TypeKind::Bool)
        ) {
            return Ok(None);
        }
        let mut prelude = Vec::new();
        let Some(expr) = self.lower_slice_is_ascii_expr(*bytes, &mut prelude)? else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(prelude, expr)))
    }

    /// Bridges strictly block-local boxed `&str` cells to UTF-8 byte-strings via `__rt.bstr_in`
    /// immediately before invoking a diverging formatted `core::panicking::panic_fmt` under
    /// `HostUtf16`, matching `host_str_region::match_host_div_panic_fmt_for_call`.
    fn try_lower_host_div_panic_fmt(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        track_caller: CallerLocation,
    ) -> Res<Option<Lowered>> {
        let RCallee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        if !self.plans.items.get(item).is_some_and(|e| e.is_core) {
            return Ok(None);
        }
        if !self
            .interns
            .str(*link_name)
            .is_some_and(is_core_panic_fmt_link_name)
        {
            return Ok(None);
        }
        let Some(str_cells) =
            match_host_div_panic_fmt_for_call(self.func, self.interns, Some(self.plans.items), op)
        else {
            return Ok(None);
        };
        let mut prelude = Vec::with_capacity(str_cells.len());
        for cell in str_cells {
            if !self.cell_boxed(cell) {
                return Err(decline(
                    OpClass::Call,
                    format!(
                        "diverging formatted panic_fmt &str cell {} is not boxed",
                        cell.0
                    ),
                ));
            }
            let target = self.cell_target(cell)?;
            let cur = self.cell_expr(cell)?;
            prelude.push(jsast::assign_stmt(
                target,
                shim_call(ShimHelper::BstrIn, vec![cur]),
            ));
        }
        let physical = self.abi_plan().and_then(|abi| abi.call_signature(*item));
        let (arguments, _) = self.lower_call_arguments(callee, args, track_caller, physical)?;
        let lowered = self.emit_direct_call(op, *item, *link_name, args, arguments, physical)?;
        Ok(Some(match lowered {
            Lowered::Done(stmts) => {
                prelude.extend(stmts);
                Lowered::Done(prelude)
            }
            Lowered::Value(stmts, expr) => {
                prelude.extend(stmts);
                Lowered::Value(prelude, expr)
            }
            Lowered::Virtual(stmts, expr) => {
                prelude.extend(stmts);
                Lowered::Virtual(prelude, expr)
            }
            Lowered::Pair(stmts, pair) => {
                prelude.extend(stmts);
                Lowered::Pair(prelude, pair)
            }
        }))
    }

    /// Lowers authenticated `core::str::<impl str>::trim{,_start,_end}_matches(s, pred)` directly
    /// on well-formed UTF-16 JS strings under `HostUtf16`, handling both BMP and astral surrogate
    /// pairs (`codePointAt`, advancing by `cp > 0xFFFF ? 2 : 1`) and preserving Rust's exact
    /// predicate evaluation order and call count (never re-testing the first rejected char).
    fn try_lower_host_str_trim_matches(
        &mut self,
        op: &Op,
        callee_item: ItemId,
        dir: TrimMatchesDir,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let ([s_v, pred_v], Some(result)) = (args, op.result) else {
            return Ok(None);
        };
        if self
            .abi_plan()
            .is_some_and(|abi| abi.call_signature(callee_item).is_some())
        {
            return Ok(None);
        }
        let s_ty = self.ty_of(*s_v)?;
        let res_ty = self.ty_of(result)?;
        if !self.is_str_val(*s_v)?
            || !self.is_str_val(result)?
            || self
                .table
                .get(s_ty)
                .is_some_and(|d| d.js.transparent.is_some())
            || self
                .table
                .get(res_ty)
                .is_some_and(|d| d.js.transparent.is_some())
        {
            return Ok(None);
        }
        let pred_ty = self.ty_of(*pred_v)?;
        let Some(pred) = classify_trim_matches_pred(self.table, pred_ty, self.plans.items) else {
            return Ok(None);
        };
        if let TrimMatchesPred::ZstFn { item_id, .. } = &pred {
            if self
                .abi_plan()
                .is_some_and(|abi| abi.call_signature(*item_id).is_some())
            {
                return Ok(None);
            }
        }

        let mut prelude = Vec::new();
        let s_expr = self.hold_str_val(*s_v, &mut prelude)?;
        let pred_const_char = match &pred {
            TrimMatchesPred::Char => self.const_char_value(*pred_v),
            TrimMatchesPred::ZstFn { .. } => None,
        };
        let pred_expr = match &pred {
            TrimMatchesPred::Char if pred_const_char.is_some() => {
                let raw = self.expr_of(*pred_v)?;
                if !jsast::is_droppable(&raw) {
                    prelude.push(jsast::expr_stmt(raw));
                }
                None
            }
            TrimMatchesPred::Char => Some(self.hold_str_val(*pred_v, &mut prelude)?),
            TrimMatchesPred::ZstFn { .. } => {
                let raw = self.expr_of(*pred_v)?;
                if !jsast::is_droppable(&raw) {
                    prelude.push(jsast::expr_stmt(raw));
                }
                None
            }
        };

        let s_len = jsast::member(s_expr.clone(), "length");

        // Fast path for constant `char` predicate (pure, zero calls, exact surrogate-pair match).
        if let Some(ch) = pred_const_char {
            let code = ch as u32;
            if code <= 0xFFFF {
                let cu = jsast::num(f64::from(code));
                return Ok(Some(
                    self.lower_trim_const_bmp_char(dir, s_expr, s_len, cu, prelude),
                ));
            }
            let mut units = [0u16; 2];
            ch.encode_utf16(&mut units);
            return Ok(Some(self.lower_trim_const_astral_char(
                dir,
                s_expr,
                s_len,
                jsast::num(f64::from(units[0])),
                jsast::num(f64::from(units[1])),
                prelude,
            )));
        }

        let make_match_expr = |cp: Expr| -> Expr {
            match &pred {
                TrimMatchesPred::Char => jsast::binary(
                    jsast::BinOp::StrictEq,
                    cp,
                    pred_expr
                        .clone()
                        .expect("runtime char predicate held above"),
                ),
                TrimMatchesPred::ZstFn { name, has_env, .. } => {
                    let call_args = if *has_env {
                        vec![jsast::undefined(), cp]
                    } else {
                        vec![cp]
                    };
                    jsast::call(jsast::id(name.clone()), call_args)
                }
            }
        };

        let (bind_hi, hi_name) = self.temp_var(s_len.clone());
        let hi_id = jsast::id(hi_name.clone());

        match dir {
            TrimMatchesDir::Start => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                let (bind_cp, cp_id) = self.temp(jsast::method_call(
                    s_expr.clone(),
                    "codePointAt",
                    vec![lo_id.clone()],
                ));
                let step = jsast::cond(
                    jsast::binary(jsast::BinOp::Gt, cp_id.clone(), jsast::num(65535)),
                    jsast::num(2),
                    jsast::num(1),
                );
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, lo_id.clone(), hi_id),
                    vec![
                        bind_cp,
                        jsast::if_(jsast::not(make_match_expr(cp_id)), vec![Stmt::Break(None)]),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(lo_name),
                            step,
                        )),
                    ],
                ));
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id]),
                );
                Ok(Some(Lowered::Value(prelude, res)))
            }
            TrimMatchesDir::End => {
                prelude.push(bind_hi);
                let back_loop =
                    self.build_trim_back_loop(&s_expr, &hi_name, jsast::num(0), &make_match_expr);
                prelude.push(back_loop);
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![jsast::num(0), hi_id]),
                );
                Ok(Some(Lowered::Value(prelude, res)))
            }
            TrimMatchesDir::Both => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                let (bind_fe, fe_name) = self.temp_var(jsast::num(0));
                let fe_id = jsast::id(fe_name.clone());
                let (bind_cp, cp_id) = self.temp(jsast::method_call(
                    s_expr.clone(),
                    "codePointAt",
                    vec![lo_id.clone()],
                ));
                let (bind_st, st_id) = self.temp(jsast::cond(
                    jsast::binary(jsast::BinOp::Gt, cp_id.clone(), jsast::num(65535)),
                    jsast::num(2),
                    jsast::num(1),
                ));
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(bind_fe);
                prelude.push(jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, lo_id.clone(), hi_id.clone()),
                    vec![
                        bind_cp,
                        bind_st,
                        jsast::if_(
                            jsast::not(make_match_expr(cp_id)),
                            vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident(fe_name),
                                    jsast::binary(jsast::BinOp::Add, lo_id.clone(), st_id.clone()),
                                ),
                                Stmt::Break(None),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(lo_name.clone()),
                            st_id,
                        )),
                    ],
                ));
                let back_loop =
                    self.build_trim_back_loop(&s_expr, &hi_name, fe_id.clone(), &make_match_expr);
                prelude.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, fe_id, jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(lo_name),
                        hi_id.clone(),
                    )],
                    vec![back_loop],
                ));
                let res = jsast::cond(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                        jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    ),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id, hi_id]),
                );
                Ok(Some(Lowered::Value(prelude, res)))
            }
        }
    }

    fn build_trim_back_loop(
        &mut self,
        s_expr: &Expr,
        hi_name: &str,
        bound: Expr,
        make_match_expr: &impl Fn(Expr) -> Expr,
    ) -> Stmt {
        let hi_id = jsast::id(hi_name.to_owned());
        let hi_m1 = jsast::binary(jsast::BinOp::Sub, hi_id.clone(), jsast::num(1));
        let hi_m2 = jsast::binary(jsast::BinOp::Sub, hi_id.clone(), jsast::num(2));
        let (bind_u, u_id) = self.temp(jsast::method_call(
            s_expr.clone(),
            "charCodeAt",
            vec![hi_m1],
        ));
        let is_low_surr = jsast::binary(
            jsast::BinOp::And,
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::binary(jsast::BinOp::BitAnd, u_id.clone(), jsast::num(64512)),
                jsast::num(56320),
            ),
            jsast::binary(jsast::BinOp::Ge, hi_m2.clone(), bound.clone()),
        );
        let (bind_step, step_id) =
            self.temp(jsast::cond(is_low_surr, jsast::num(2), jsast::num(1)));
        let (bind_cp, cp_id) = self.temp(jsast::cond(
            jsast::binary(jsast::BinOp::StrictEq, step_id.clone(), jsast::num(2)),
            jsast::method_call(s_expr.clone(), "codePointAt", vec![hi_m2]),
            u_id,
        ));
        jsast::while_(
            jsast::binary(jsast::BinOp::Gt, hi_id, bound),
            vec![
                bind_u,
                bind_step,
                bind_cp,
                jsast::if_(jsast::not(make_match_expr(cp_id)), vec![Stmt::Break(None)]),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Sub,
                    jsast::AssignTarget::ident(hi_name.to_owned()),
                    step_id,
                )),
            ],
        )
    }

    fn lower_trim_const_bmp_char(
        &mut self,
        dir: TrimMatchesDir,
        s_expr: Expr,
        s_len: Expr,
        cu: Expr,
        mut prelude: Vec<Stmt>,
    ) -> Lowered {
        let (bind_hi, hi_name) = self.temp_var(s_len.clone());
        let hi_id = jsast::id(hi_name.clone());
        match dir {
            TrimMatchesDir::Start => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Lt, lo_id.clone(), hi_id),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(s_expr.clone(), "charCodeAt", vec![lo_id.clone()]),
                            cu,
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(lo_name),
                        jsast::num(1),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id]),
                );
                Lowered::Value(prelude, res)
            }
            TrimMatchesDir::End => {
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Gt, hi_id.clone(), jsast::num(0)),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(
                                s_expr.clone(),
                                "charCodeAt",
                                vec![jsast::binary(
                                    jsast::BinOp::Sub,
                                    hi_id.clone(),
                                    jsast::num(1),
                                )],
                            ),
                            cu,
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(hi_name),
                        jsast::num(1),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![jsast::num(0), hi_id]),
                );
                Lowered::Value(prelude, res)
            }
            TrimMatchesDir::Both => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Lt, lo_id.clone(), hi_id.clone()),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(s_expr.clone(), "charCodeAt", vec![lo_id.clone()]),
                            cu.clone(),
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(lo_name),
                        jsast::num(1),
                    ))],
                ));
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Gt, hi_id.clone(), lo_id.clone()),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(
                                s_expr.clone(),
                                "charCodeAt",
                                vec![jsast::binary(
                                    jsast::BinOp::Sub,
                                    hi_id.clone(),
                                    jsast::num(1),
                                )],
                            ),
                            cu,
                        ),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(hi_name),
                        jsast::num(1),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                        jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    ),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id, hi_id]),
                );
                Lowered::Value(prelude, res)
            }
        }
    }

    fn lower_trim_const_astral_char(
        &mut self,
        dir: TrimMatchesDir,
        s_expr: Expr,
        s_len: Expr,
        hi_u: Expr,
        lo_u: Expr,
        mut prelude: Vec<Stmt>,
    ) -> Lowered {
        let (bind_hi, hi_name) = self.temp_var(s_len.clone());
        let hi_id = jsast::id(hi_name.clone());
        let pair_at = |idx: Expr, hu: Expr, lu: Expr| {
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::method_call(s_expr.clone(), "charCodeAt", vec![idx.clone()]),
                    hu,
                ),
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::method_call(
                        s_expr.clone(),
                        "charCodeAt",
                        vec![jsast::binary(jsast::BinOp::Add, idx, jsast::num(1))],
                    ),
                    lu,
                ),
            )
        };
        match dir {
            TrimMatchesDir::Start => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(
                            jsast::BinOp::Lt,
                            jsast::binary(jsast::BinOp::Add, lo_id.clone(), jsast::num(1)),
                            hi_id,
                        ),
                        pair_at(lo_id.clone(), hi_u, lo_u),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(lo_name),
                        jsast::num(2),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id]),
                );
                Lowered::Value(prelude, res)
            }
            TrimMatchesDir::End => {
                prelude.push(bind_hi);
                let hi_m2 = jsast::binary(jsast::BinOp::Sub, hi_id.clone(), jsast::num(2));
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, hi_m2.clone(), jsast::num(0)),
                        pair_at(hi_m2, hi_u, lo_u),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(hi_name),
                        jsast::num(2),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![jsast::num(0), hi_id]),
                );
                Lowered::Value(prelude, res)
            }
            TrimMatchesDir::Both => {
                let (bind_lo, lo_name) = self.temp_var(jsast::num(0));
                let lo_id = jsast::id(lo_name.clone());
                prelude.push(bind_lo);
                prelude.push(bind_hi);
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(
                            jsast::BinOp::Lt,
                            jsast::binary(jsast::BinOp::Add, lo_id.clone(), jsast::num(1)),
                            hi_id.clone(),
                        ),
                        pair_at(lo_id.clone(), hi_u.clone(), lo_u.clone()),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::ident(lo_name),
                        jsast::num(2),
                    ))],
                ));
                let hi_m2 = jsast::binary(jsast::BinOp::Sub, hi_id.clone(), jsast::num(2));
                prelude.push(jsast::while_(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, hi_m2.clone(), lo_id.clone()),
                        pair_at(hi_m2, hi_u, lo_u),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Sub,
                        jsast::AssignTarget::ident(hi_name),
                        jsast::num(2),
                    ))],
                ));
                let res = jsast::cond(
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::StrictEq, lo_id.clone(), jsast::num(0)),
                        jsast::binary(jsast::BinOp::StrictEq, hi_id.clone(), s_len),
                    ),
                    s_expr.clone(),
                    jsast::method_call(s_expr, "slice", vec![lo_id, hi_id]),
                );
                Lowered::Value(prelude, res)
            }
        }
    }

    /// Peels local `Copy`/`Move`/`Cast(Subtype)` hops and a `&str -> &[u8]` `Transmute`/`PtrToPtr`
    /// cast (from inlined `str::is_ascii` -> `self.as_bytes().is_ascii()`) when reading the
    /// underlying `&str` directly cannot duplicate side effects.
    fn peel_str_as_bytes_for_ascii(&self, bytes: ValueId) -> Option<ValueId> {
        if !self.str_repr.is_js_string() {
            return None;
        }
        let mut cur = bytes;
        let mut all_hops_inline = true;
        for _ in 0..8 {
            all_hops_inline &= self.is_inline(cur);
            let def = self.def_of(cur)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src != cur => {
                    cur = *src;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    v: src,
                    from,
                    ..
                } if value::is_const_str_ptr(self.table, *from) => {
                    if self.is_str_val(*src).ok()? && (all_hops_inline || !self.is_inline(*src)) {
                        return Some(*src);
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn lower_slice_is_ascii_expr(
        &mut self,
        bytes: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let is_byte_slice = matches!(
            table.get(table.peeled(self.ty_of(bytes)?)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
            )
        );
        if !is_byte_slice {
            return Ok(None);
        }
        if let Some(src_str) = self.peel_str_as_bytes_for_ascii(bytes) {
            let expr = self.expr_of(src_str)?;
            if self.is_known_ascii(src_str) {
                if !jsast::is_droppable(&expr) {
                    prelude.push(jsast::expr_stmt(expr));
                }
                return Ok(Some(Expr::Bool(true)));
            }
            return Ok(Some(shim_call(
                ShimHelper::BstrIsAscii,
                vec![self.hold_str_atom(expr, prelude)],
            )));
        }
        if self.str_repr.is_js_string() {
            if let Some(bv) = self.byte_view(bytes) {
                if bv.is_slice() && bv.base_str().is_some_and(|b| self.is_known_ascii(b)) {
                    let expr = self.expr_of(bytes)?;
                    if !jsast::is_droppable(&expr) {
                        prelude.push(jsast::expr_stmt(expr));
                    }
                    return Ok(Some(Expr::Bool(true)));
                }
                return Ok(Some(match bv {
                    ByteView::FullSlice { .. } => {
                        shim_call(ShimHelper::BstrIsAscii, vec![self.expr_of(bytes)?])
                    }
                    ByteView::VarSlice { .. } => {
                        let (base, off, len) =
                            self.extract_byte_view_var_slice(bv, bytes, prelude)?;
                        shim_call(ShimHelper::BstrIsAsciiRange, vec![base, off, len])
                    }
                    ByteView::ThinPtr { .. } => {
                        shim_call(ShimHelper::BytesIsAscii, vec![self.expr_of(bytes)?])
                    }
                }));
            }
        }
        Ok(Some(shim_call(
            ShimHelper::BytesIsAscii,
            vec![self.expr_of(bytes)?],
        )))
    }

    fn lower_str_search_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [s, pattern] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*s)? || !(self.is_str_val(*pattern)? || self.is_char_val(*pattern)?) {
            return Ok(None);
        }
        let find = matches!(
            operation,
            StandardOperation::StrFind | StandardOperation::StrRFind
        );
        let variants = if find {
            match self.option_variants(result)? {
                Some(variants) => Some(variants),
                None => return Ok(None),
            }
        } else {
            None
        };
        let const_haystack = if !find {
            self.const_str_value(*s)
        } else {
            None
        };
        let s = self.hold_str_val(*s, prelude)?;
        if self.opts.is_optimized()
            && self.bstr_enabled()
            && matches!(
                operation,
                StandardOperation::StrStartsWith | StandardOperation::StrEndsWith
            )
        {
            let is_starts = matches!(operation, StandardOperation::StrStartsWith);
            if self.is_char_val(*pattern)? && self.const_char_value(*pattern).is_none() {
                let ch_expr = self.expr_of(*pattern)?;
                if !matches!(
                    ch_expr,
                    Expr::Num(p) if p.fract() == 0.0 && (0.0..=0x10_FFFF as f64).contains(&p)
                ) {
                    let expr = self.lower_bstr_char_affix(is_starts, s, ch_expr, prelude);
                    return Ok(Some(Lowered::Value(std::mem::take(prelude), expr)));
                }
            } else if self.is_str_val(*pattern)?
                && self.const_utf8_from_encoded_str(*pattern).is_none()
            {
                let pat_expr = self.expr_of(*pattern)?;
                if let Some(ch_expr) = match_bstr_char_arg(&pat_expr) {
                    let expr = self.lower_bstr_char_affix(is_starts, s, ch_expr, prelude);
                    return Ok(Some(Lowered::Value(std::mem::take(prelude), expr)));
                }
                if !matches!(pat_expr, Expr::Str(_)) {
                    let pat = self.hold_str_atom(pat_expr, prelude);
                    let method = if is_starts { "startsWith" } else { "endsWith" };
                    return Ok(Some(Lowered::Value(
                        std::mem::take(prelude),
                        jsast::method_call(s, method, vec![pat]),
                    )));
                }
            }
        }
        let Some(pattern) = self.str_needle_expr(*pattern, prelude)? else {
            return Ok(None);
        };
        if matches!(
            operation,
            StandardOperation::StrStartsWith
                | StandardOperation::StrEndsWith
                | StandardOperation::StrContains
        ) {
            if let Expr::Str(ref lit) = pattern {
                if let Some(ref h_lit) = const_haystack {
                    if !jsast::is_droppable(&s) {
                        prelude.push(jsast::expr_stmt(s));
                    }
                    let matched = match operation {
                        StandardOperation::StrStartsWith => h_lit.starts_with(lit.as_str()),
                        StandardOperation::StrEndsWith => h_lit.ends_with(lit.as_str()),
                        StandardOperation::StrContains => h_lit.contains(lit.as_str()),
                        _ => unreachable!(),
                    };
                    return Ok(Some(Lowered::Value(
                        std::mem::take(prelude),
                        Expr::Bool(matched),
                    )));
                }
                if lit.is_empty() {
                    if !jsast::is_droppable(&s) {
                        prelude.push(jsast::expr_stmt(s));
                    }
                    return Ok(Some(Lowered::Value(
                        std::mem::take(prelude),
                        Expr::Bool(true),
                    )));
                }
                if matches!(
                    operation,
                    StandardOperation::StrStartsWith | StandardOperation::StrEndsWith
                ) {
                    let is_starts = matches!(operation, StandardOperation::StrStartsWith);
                    if lit.encode_utf16().count() == 1 {
                        let code = f64::from(lit.encode_utf16().next().unwrap());
                        let idx = if is_starts {
                            jsast::num(0)
                        } else {
                            jsast::binary(
                                jsast::BinOp::Sub,
                                jsast::member(s.clone(), "length"),
                                jsast::num(1),
                            )
                        };
                        return Ok(Some(Lowered::Value(
                            std::mem::take(prelude),
                            jsast::binary(
                                jsast::BinOp::StrictEq,
                                jsast::method_call(s, "charCodeAt", vec![idx]),
                                jsast::num(code),
                            ),
                        )));
                    }
                    return Ok(Some(Lowered::Value(
                        std::mem::take(prelude),
                        guarded_str_affix(is_starts, s, lit, None),
                    )));
                }
            }
        }
        let method = match operation {
            StandardOperation::StrStartsWith => "startsWith",
            StandardOperation::StrEndsWith => "endsWith",
            StandardOperation::StrContains => "includes",
            StandardOperation::StrFind => "indexOf",
            _ => "lastIndexOf",
        };
        let found = jsast::method_call(s, method, vec![pattern]);
        let value = match variants {
            Some((none, some)) => {
                let (bind, at) = self.temp(found);
                prelude.push(bind);
                let ty = self.ty_of(result)?;
                let (Some(none), Some(some)) = (
                    value::enum_value(self.table, self.interns, ty, none, Vec::new()),
                    value::enum_value(
                        self.table,
                        self.interns,
                        ty,
                        some.0,
                        vec![(some.1, at.clone())],
                    ),
                ) else {
                    return Ok(None);
                };
                jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, at, jsast::num(0)),
                    none,
                    some,
                )
            }
            None => found,
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_str_cmp_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [a, b] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*a)? || !self.is_str_val(*b)? {
            return Ok(None);
        }
        let value = match operation {
            StandardOperation::StrCmp => {
                let ordering_ty = self.ty_of(result)?;
                let a = self.hold_str_val(*a, prelude)?;
                let b = self.hold_str_val(*b, prelude)?;
                let Some(cmp) = self.str_cmp_expr(ordering_ty, a, b, prelude) else {
                    return Ok(None);
                };
                cmp
            }
            StandardOperation::StrPartialCmp => {
                let Some((_, some)) = self.option_variants(result)? else {
                    return Ok(None);
                };
                let result_ty = self.ty_of(result)?;
                let Some(ordering_field) = self.table.field(
                    result_ty,
                    Some(mires_object::jir::types::VariantIdx(some.0)),
                    mires_object::jir::types::FieldIdx(0),
                ) else {
                    return Ok(None);
                };
                let a = self.hold_str_val(*a, prelude)?;
                let b = self.hold_str_val(*b, prelude)?;
                let Some(cmp) = self.str_cmp_expr(ordering_field.ty, a, b, prelude) else {
                    return Ok(None);
                };
                let Some(wrapped) = value::enum_value(
                    self.table,
                    self.interns,
                    result_ty,
                    some.0,
                    vec![(some.1, cmp)],
                ) else {
                    return Ok(None);
                };
                wrapped
            }
            _ => unreachable!("matched in lower_str_call"),
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_str_strip_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [s, pattern] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*s)? || !(self.is_str_val(*pattern)? || self.is_char_val(*pattern)?) {
            return Ok(None);
        }
        let Some((none, some)) = self.option_variants(result)? else {
            return Ok(None);
        };
        let s = self.hold_str_val(*s, prelude)?;
        let Some(pattern) = self.str_needle_expr(*pattern, prelude)? else {
            return Ok(None);
        };
        let ty = self.ty_of(result)?;
        let is_prefix = matches!(operation, StandardOperation::StrStripPrefix);
        if let Expr::Str(ref lit) = pattern {
            let units = lit.encode_utf16().count();
            if units == 0 {
                let Some(some) =
                    value::enum_value(self.table, self.interns, ty, some.0, vec![(some.1, s)])
                else {
                    return Ok(None);
                };
                return Ok(Some(Lowered::Value(std::mem::take(prelude), some)));
            }
            let (cond, rest) = if units == 1 {
                let code = f64::from(lit.encode_utf16().next().unwrap());
                if is_prefix {
                    (
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(s.clone(), "charCodeAt", vec![jsast::num(0)]),
                            jsast::num(code),
                        ),
                        jsast::method_call(s, "slice", vec![jsast::num(1)]),
                    )
                } else {
                    let end = jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::member(s.clone(), "length"),
                        jsast::num(1),
                    );
                    (
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(s.clone(), "charCodeAt", vec![end.clone()]),
                            jsast::num(code),
                        ),
                        jsast::method_call(s, "slice", vec![jsast::num(0), end]),
                    )
                }
            } else if is_prefix {
                (
                    guarded_str_affix(true, s.clone(), lit, None),
                    jsast::method_call(s, "slice", vec![jsast::num(units as f64)]),
                )
            } else {
                let end = jsast::binary(
                    jsast::BinOp::Sub,
                    jsast::member(s.clone(), "length"),
                    jsast::num(units as f64),
                );
                (
                    guarded_str_affix(false, s.clone(), lit, None),
                    jsast::method_call(s, "slice", vec![jsast::num(0), end]),
                )
            };
            let (Some(none), Some(some)) = (
                value::enum_value(self.table, self.interns, ty, none, Vec::new()),
                value::enum_value(self.table, self.interns, ty, some.0, vec![(some.1, rest)]),
            ) else {
                return Ok(None);
            };
            return Ok(Some(Lowered::Value(
                std::mem::take(prelude),
                jsast::cond(cond, some, none),
            )));
        }
        let (method, rest) = if is_prefix {
            (
                "startsWith",
                jsast::method_call(
                    s.clone(),
                    "slice",
                    vec![jsast::member(pattern.clone(), "length")],
                ),
            )
        } else {
            let end = jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(s.clone(), "length"),
                jsast::member(pattern.clone(), "length"),
            );
            (
                "endsWith",
                jsast::method_call(s.clone(), "slice", vec![jsast::num(0), end]),
            )
        };
        let (Some(none), Some(some)) = (
            value::enum_value(self.table, self.interns, ty, none, Vec::new()),
            value::enum_value(self.table, self.interns, ty, some.0, vec![(some.1, rest)]),
        ) else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(
            std::mem::take(prelude),
            jsast::cond(jsast::method_call(s, method, vec![pattern]), some, none),
        )))
    }

    fn lower_str_split_once_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [s, pattern] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*s)? || !(self.is_str_val(*pattern)? || self.is_char_val(*pattern)?) {
            return Ok(None);
        }
        let Some((none, some)) = self.option_variants(result)? else {
            return Ok(None);
        };
        let ty = self.ty_of(result)?;
        let Some(pair_field) = self.table.field(
            ty,
            Some(mires_object::jir::types::VariantIdx(some.0)),
            mires_object::jir::types::FieldIdx(0),
        ) else {
            return Ok(None);
        };
        if !matches!(
            self.table.get(self.table.peeled(pair_field.ty)).map(|d| &d.kind),
            Some(TypeKind::Tuple(elems)) if elems.len() == 2
        ) {
            return Ok(None);
        }
        let s = self.hold_str_val(*s, prelude)?;
        let Some(pat) = self.str_needle_expr(*pattern, prelude)? else {
            return Ok(None);
        };
        let pat = self.hold_str_atom(pat, prelude);
        let method = if operation == StandardOperation::StrSplitOnce {
            "indexOf"
        } else {
            "lastIndexOf"
        };
        let (bind_idx, idx_id) =
            self.temp(jsast::method_call(s.clone(), method, vec![pat.clone()]));
        prelude.push(bind_idx);
        let left = jsast::method_call(s.clone(), "slice", vec![jsast::num(0), idx_id.clone()]);
        let right_start = jsast::binary(
            jsast::BinOp::Add,
            idx_id.clone(),
            jsast::member(pat, "length"),
        );
        let right = jsast::method_call(s, "slice", vec![right_start]);
        let pair = jsast::array(vec![left, right]);
        let (Some(none_val), Some(some_val)) = (
            value::enum_value(self.table, self.interns, ty, none, Vec::new()),
            value::enum_value(self.table, self.interns, ty, some.0, vec![(some.1, pair)]),
        ) else {
            return Ok(None);
        };
        let cond = jsast::cond(
            jsast::binary(jsast::BinOp::Lt, idx_id, jsast::num(0)),
            none_val,
            some_val,
        );
        Ok(Some(Lowered::Value(std::mem::take(prelude), cond)))
    }

    fn const_byte_slice_or_array(&self, mut v: ValueId) -> Option<Vec<u8>> {
        fn decode(
            interns: &mires_object::jir::interns::Interns,
            tree: &ConstTree,
        ) -> Option<Vec<u8>> {
            match tree {
                ConstTree::Reference(inner) => decode(interns, inner),
                ConstTree::Slice(items) | ConstTree::Aggregate(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        let ConstTree::Scalar {
                            bits,
                            width: mires_object::jir::types::IntWidth::W8,
                        } = item
                        else {
                            return None;
                        };
                        out.push(u8::try_from(*bits).ok()?);
                    }
                    Some(out)
                }
                ConstTree::SliceAddress { length: 0, .. } => Some(Vec::new()),
                ConstTree::Str(id) => Some(interns.str(*id)?.as_bytes().to_vec()),
                _ => None,
            }
        }
        for _ in 0..8 {
            let def = self.def_of(v)?;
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
                } if path.is_empty() => v = *src,
                OpKind::Const(tree) => return decode(self.interns, tree),
                _ => return None,
            }
        }
        None
    }

    fn const_u8_byte_or_ref(&self, mut v: ValueId) -> Option<u8> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.is_empty() => v = *src,
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: mires_object::jir::types::IntWidth::W8,
                }) => {
                    return u8::try_from(*bits).ok();
                }
                OpKind::Const(ConstTree::Reference(inner)) => {
                    if let ConstTree::Scalar {
                        bits,
                        width: mires_object::jir::types::IntWidth::W8,
                    } = inner.as_ref()
                    {
                        return u8::try_from(*bits).ok();
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn cell_byte_view_mode(&self, cell: CellId) -> Option<ByteViewMode> {
        let mut mode: Option<ByteViewMode> = None;
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell: c, v } = &op.kind {
                    if *c == cell {
                        let bv = self.byte_view(*v)?;
                        let m = bv.mode();
                        if !matches!(m, ByteViewMode::FullSlice | ByteViewMode::VarSlice) {
                            return None;
                        }
                        if let Some(prev) = mode {
                            if prev != m {
                                return None;
                            }
                        } else {
                            mode = Some(m);
                        }
                    }
                }
            }
        }
        mode
    }

    fn match_fat_slice_literal(expr: &Expr) -> Option<(&Expr, &Expr, &Expr)> {
        let Expr::Object(props) = expr else {
            return None;
        };
        if props.len() != 3 {
            return None;
        }
        let (mut buf, mut off, mut len) = (None, None, None);
        for (k, v) in props {
            match k.as_str() {
                "$b" => buf = Some(v),
                "$o" => off = Some(v),
                "$l" => len = Some(v),
                _ => return None,
            }
        }
        Some((buf?, off?, len?))
    }

    fn extract_flat_slice_parts(
        &mut self,
        expr: Expr,
        hold_parts: bool,
        prelude: &mut Vec<Stmt>,
    ) -> (Expr, Expr, Expr) {
        let (buf, off, len) = if let Some((b, o, l)) = Self::match_fat_slice_literal(&expr) {
            (b.clone(), o.clone(), l.clone())
        } else {
            let id = self.bind_atom(prelude, expr).into_expr();
            (
                mires_jsast::ptr::slot_buf(id.clone()),
                mires_jsast::ptr::slot_off(id.clone()),
                mires_jsast::ptr::slot_len(id),
            )
        };
        if hold_parts {
            let buf = self.bind_atom(prelude, buf).into_expr();
            let off = self.bind_atom(prelude, off).into_expr();
            let len = self.bind_atom(prelude, len).into_expr();
            (buf, off, len)
        } else {
            (buf, off, len)
        }
    }

    fn emit_inline_byte_cmp(
        is_bstr_str: bool,
        buf_or_s: &Expr,
        base_off: &Expr,
        bytes: &[u8],
    ) -> Expr {
        let mut cond: Option<Expr> = None;
        let off_is_zero = matches!(base_off, Expr::Num(n) if *n == 0.0);
        for (i, &b) in bytes.iter().enumerate() {
            let pos = if i == 0 {
                base_off.clone()
            } else if off_is_zero {
                jsast::num(i as u32)
            } else {
                jsast::binary(jsast::BinOp::Add, base_off.clone(), jsast::num(i as u32))
            };
            let elem = if is_bstr_str {
                jsast::method_call(buf_or_s.clone(), "charCodeAt", vec![pos])
            } else {
                jsast::index(buf_or_s.clone(), pos)
            };
            let eq = jsast::binary(jsast::BinOp::StrictEq, elem, jsast::num(b));
            cond = Some(match cond {
                None => eq,
                Some(prev) => jsast::binary(jsast::BinOp::And, prev, eq),
            });
        }
        cond.unwrap_or(Expr::Bool(true))
    }

    fn emit_inline_byte_suffix_cmp(
        is_bstr_str: bool,
        buf_or_s: &Expr,
        off: &Expr,
        len: &Expr,
        bytes: &[u8],
    ) -> Expr {
        let mut cond: Option<Expr> = None;
        let off_is_zero = matches!(off, Expr::Num(n) if *n == 0.0);
        let n = bytes.len();
        for (i, &b) in bytes.iter().enumerate() {
            let back = (n - i) as u32;
            let end = if off_is_zero {
                len.clone()
            } else {
                jsast::binary(jsast::BinOp::Add, off.clone(), len.clone())
            };
            let pos = jsast::binary(jsast::BinOp::Sub, end, jsast::num(back));
            let elem = if is_bstr_str {
                jsast::method_call(buf_or_s.clone(), "charCodeAt", vec![pos])
            } else {
                jsast::index(buf_or_s.clone(), pos)
            };
            let eq = jsast::binary(jsast::BinOp::StrictEq, elem, jsast::num(b));
            cond = Some(match cond {
                None => eq,
                Some(prev) => jsast::binary(jsast::BinOp::And, prev, eq),
            });
        }
        cond.unwrap_or(Expr::Bool(true))
    }

    fn lower_byte_slice_query_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [arg0, arg1] = args else {
            return Ok(None);
        };
        let extract_bv = |cx: &mut Self,
                          val: ValueId,
                          bv: ByteView,
                          prelude: &mut Vec<Stmt>|
         -> Res<Option<(Expr, Expr, Expr)>> {
            match bv {
                ByteView::FullSlice { .. } => {
                    let s = cx.hold_str_val(val, prelude)?;
                    let len = jsast::member(s.clone(), "length");
                    Ok(Some((s, jsast::num(0), len)))
                }
                ByteView::VarSlice { .. } => {
                    Ok(Some(cx.extract_byte_view_var_slice(bv, val, prelude)?))
                }
                ByteView::ThinPtr { .. } => Ok(None),
            }
        };

        if operation == StandardOperation::SliceContainsU8 {
            return self.lower_slice_contains_u8_call(*arg0, *arg1, result, prelude);
        }

        if operation == StandardOperation::SliceStartsWithU8
            && is_byte_slice_array_eq_args(self.func, self.table, args)
        {
            return self.lower_byte_slice_array_eq_call(*arg0, *arg1, prelude);
        }

        let (haystack, needle) = (*arg0, *arg1);
        let is_bstr = self.bstr_enabled();
        let h_bv = is_bstr.then(|| self.byte_view(haystack)).flatten();
        let n_bv = is_bstr.then(|| self.byte_view(needle)).flatten();
        let is_starts = operation == StandardOperation::SliceStartsWithU8;

        // Short constant byte-slice prefix/suffix comparison: inline short-circuit checks
        // instead of a 6-argument runtime helper call (works on both ByteView and flat &[u8]).
        if let Some(bytes) = self.const_byte_slice_or_array(needle) {
            if bytes.is_empty() {
                let h_expr = self.expr_of(haystack)?;
                if !jsast::is_droppable(&h_expr) {
                    prelude.push(jsast::expr_stmt(h_expr));
                }
                return Ok(Some(Lowered::Value(
                    std::mem::take(prelude),
                    Expr::Bool(true),
                )));
            }
            if bytes.len() <= INLINE_BYTE_CMP_MAX {
                if let Some(hbv) = h_bv {
                    let Some((h_s, h_off, h_len)) = extract_bv(self, haystack, hbv, prelude)?
                    else {
                        return Ok(None);
                    };
                    let hold = bytes.len() >= 2;
                    let h_off = if hold {
                        self.bind_atom(prelude, h_off).into_expr()
                    } else {
                        h_off
                    };
                    let h_len = self.bind_atom(prelude, h_len).into_expr();
                    let cmp = if is_starts {
                        Self::emit_inline_byte_cmp(true, &h_s, &h_off, &bytes)
                    } else {
                        Self::emit_inline_byte_suffix_cmp(true, &h_s, &h_off, &h_len, &bytes)
                    };
                    let check = jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, h_len, jsast::num(bytes.len() as u32)),
                        cmp,
                    );
                    return Ok(Some(Lowered::Value(std::mem::take(prelude), check)));
                } else if self.plans.byte_views.proxy_free() {
                    let h_expr = self.expr_of(haystack)?;
                    let (h_buf, h_off, h_len) =
                        self.extract_flat_slice_parts(h_expr, bytes.len() >= 2, prelude);
                    let h_len = self.bind_atom(prelude, h_len).into_expr();
                    let cmp = if is_starts {
                        Self::emit_inline_byte_cmp(false, &h_buf, &h_off, &bytes)
                    } else {
                        Self::emit_inline_byte_suffix_cmp(false, &h_buf, &h_off, &h_len, &bytes)
                    };
                    let check = jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, h_len, jsast::num(bytes.len() as u32)),
                        cmp,
                    );
                    return Ok(Some(Lowered::Value(std::mem::take(prelude), check)));
                }
            } else if let Some(hbv) = h_bv {
                let Some((h_s, h_off, h_len)) = extract_bv(self, haystack, hbv, prelude)? else {
                    return Ok(None);
                };
                let lit: String = bytes.iter().map(|&b| char::from(b)).collect();
                let n_len = jsast::num(bytes.len() as u32);
                let h_len = self.bind_atom(prelude, h_len).into_expr();
                let check_pos = if is_starts {
                    h_off
                } else {
                    jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::binary(jsast::BinOp::Add, h_off, h_len.clone()),
                        n_len.clone(),
                    )
                };
                let check = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, h_len, n_len),
                    jsast::method_call(h_s, "startsWith", vec![Expr::Str(lit), check_pos]),
                );
                return Ok(Some(Lowered::Value(std::mem::take(prelude), check)));
            }
        }

        if !is_bstr || (h_bv.is_none() && n_bv.is_none()) {
            return Ok(None);
        }

        let value = match (h_bv, n_bv) {
            (Some(hbv), Some(nbv)) => {
                let Some((h_s, h_off, h_len)) = extract_bv(self, haystack, hbv, prelude)? else {
                    return Ok(None);
                };
                let (n_sub, n_len) = match nbv {
                    ByteView::FullSlice { .. } => {
                        let ns = self.hold_str_val(needle, prelude)?;
                        let nl = jsast::member(ns.clone(), "length");
                        (ns, nl)
                    }
                    ByteView::VarSlice { .. } => {
                        let (ns, no, nl) =
                            self.extract_byte_view_var_slice(nbv, needle, prelude)?;
                        let end = jsast::binary(jsast::BinOp::Add, no.clone(), nl.clone());
                        let (bind_sub, sub_id) =
                            self.temp(jsast::method_call(ns, "slice", vec![no, end]));
                        prelude.push(bind_sub);
                        (sub_id, nl)
                    }
                    ByteView::ThinPtr { .. } => return Ok(None),
                };
                let check_pos = if is_starts {
                    h_off
                } else {
                    jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::binary(jsast::BinOp::Add, h_off, h_len.clone()),
                        n_len.clone(),
                    )
                };
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Le, n_len, h_len),
                    jsast::method_call(h_s, "startsWith", vec![n_sub, check_pos]),
                )
            }
            (Some(hbv), None) => {
                let Some((h_s, h_off, h_len)) = extract_bv(self, haystack, hbv, prelude)? else {
                    return Ok(None);
                };
                let n_expr = self.expr_of(needle)?;
                let n_id = self.bind_atom(prelude, n_expr).into_expr();
                let helper = if is_starts {
                    ShimHelper::BstrSliceStartsWith
                } else {
                    ShimHelper::BstrSliceEndsWith
                };
                shim_call(
                    helper,
                    vec![
                        h_s,
                        h_off,
                        h_len,
                        mires_jsast::ptr::slot_buf(n_id.clone()),
                        mires_jsast::ptr::slot_off(n_id.clone()),
                        mires_jsast::ptr::slot_len(n_id),
                    ],
                )
            }
            (None, Some(nbv)) => {
                let Some((n_s, n_off, n_len)) = extract_bv(self, needle, nbv, prelude)? else {
                    return Ok(None);
                };
                let h_expr = self.expr_of(haystack)?;
                let h_id = self.bind_atom(prelude, h_expr).into_expr();
                let h_buf = mires_jsast::ptr::slot_buf(h_id.clone());
                let h_off = mires_jsast::ptr::slot_off(h_id.clone());
                let h_len = mires_jsast::ptr::slot_len(h_id);
                let (bind_nl, nl_id) = self.temp(n_len);
                prelude.push(bind_nl);
                let cmp_off = if is_starts {
                    h_off
                } else {
                    jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::binary(jsast::BinOp::Add, h_off, h_len.clone()),
                        nl_id.clone(),
                    )
                };
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Le, nl_id.clone(), h_len),
                    shim_call(
                        ShimHelper::BstrSliceStartsWith,
                        vec![n_s, n_off, nl_id.clone(), h_buf, cmp_off, nl_id],
                    ),
                )
            }
            (None, None) => return Ok(None),
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_slice_contains_u8_call(
        &mut self,
        arg0: ValueId,
        arg1: ValueId,
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let ty0 = self.ty_of(arg0)?;
        let ty1 = self.ty_of(arg1)?;
        let (haystack, needle, needle_is_scalar) = if is_immutable_byte_slice_pub(self.table, ty0) {
            (arg0, arg1, value::is_u8(self.table, ty1))
        } else if is_immutable_byte_slice_pub(self.table, ty1) {
            (arg1, arg0, value::is_u8(self.table, ty0))
        } else {
            return Ok(None);
        };

        let res_ty = self.ty_of(result)?;
        let option_ret = if matches!(
            self.table.get(self.table.peeled(res_ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) {
            None
        } else {
            let Some((none, some)) = self.option_variants(result)? else {
                return Ok(None);
            };
            let Some(none_val) =
                value::enum_value(self.table, self.interns, res_ty, none, Vec::new())
            else {
                return Ok(None);
            };
            Some((res_ty, none_val, some))
        };

        let is_bstr = self.bstr_enabled();
        let h_bv = is_bstr.then(|| self.byte_view(haystack)).flatten();
        if h_bv.is_none() && !self.plans.byte_views.proxy_free() {
            return Ok(None);
        }

        let const_byte = self.const_u8_byte_or_ref(needle);
        let needle_byte = if let Some(b) = const_byte {
            jsast::num(b)
        } else if needle_is_scalar {
            self.expr_of(needle)?
        } else if let Some(nbv) = is_bstr.then(|| self.byte_view(needle)).flatten() {
            let base = self.byte_view_base_expr(nbv, needle)?;
            let off = self.byte_view_off_expr(needle)?;
            jsast::method_call(base, "charCodeAt", vec![off])
        } else {
            let n_expr = self.expr_of(needle)?;
            let n_id = self.bind_atom(prelude, n_expr).into_expr();
            jsast::index(
                mires_jsast::ptr::slot_buf(n_id.clone()),
                mires_jsast::ptr::slot_off(n_id),
            )
        };

        let wrap_option = |cx: &Self,
                           miss_cond: Expr,
                           found_idx: Expr,
                           ret: (mires_object::jir::types::TypeId, Expr, (u32, String))|
         -> Option<Expr> {
            let (ty, none_val, (some_var, some_field)) = ret;
            let some_val = value::enum_value(
                cx.table,
                cx.interns,
                ty,
                some_var,
                vec![(some_field, found_idx)],
            )?;
            Some(jsast::cond(miss_cond, none_val, some_val))
        };

        let value = if let Some(hbv) = h_bv {
            match hbv {
                ByteView::FullSlice { .. } => {
                    let pat_str = match const_byte {
                        Some(b) => Expr::Str(char::from(b).to_string()),
                        None => jsast::method_call(
                            jsast::id("String"),
                            "fromCharCode",
                            vec![needle_byte],
                        ),
                    };
                    let h_s = self.hold_str_val(haystack, prelude)?;
                    let search = jsast::method_call(h_s, "indexOf", vec![pat_str]);
                    if let Some(opt) = option_ret {
                        let (bind_idx, idx_id) = self.temp(search);
                        prelude.push(bind_idx);
                        let miss =
                            jsast::binary(jsast::BinOp::StrictEq, idx_id.clone(), jsast::num(-1));
                        let Some(res_expr) = wrap_option(self, miss, idx_id, opt) else {
                            return Ok(None);
                        };
                        res_expr
                    } else {
                        jsast::binary(jsast::BinOp::StrictNe, search, jsast::num(-1))
                    }
                }
                ByteView::VarSlice { .. } => {
                    let (h_s, h_off, h_len) =
                        self.extract_byte_view_var_slice(hbv, haystack, prelude)?;
                    let search = shim_call(
                        ShimHelper::BstrSliceIndexOf,
                        vec![h_s, h_off, h_len, needle_byte],
                    );
                    if let Some(opt) = option_ret {
                        let (bind_idx, idx_id) = self.temp(search);
                        prelude.push(bind_idx);
                        let miss =
                            jsast::binary(jsast::BinOp::StrictEq, idx_id.clone(), jsast::num(-1));
                        let Some(res_expr) = wrap_option(self, miss, idx_id, opt) else {
                            return Ok(None);
                        };
                        res_expr
                    } else {
                        jsast::binary(jsast::BinOp::StrictNe, search, jsast::num(-1))
                    }
                }
                ByteView::ThinPtr { .. } => return Ok(None),
            }
        } else {
            // Flat Uint8Array / array byte slice under `proxy_free()`. Guard `h_len > 0` before
            // touching `h_buf` because empty slices may carry a dangling numeric buffer.
            let h_expr = self.expr_of(haystack)?;
            let (h_buf, h_off, h_len) = self.extract_flat_slice_parts(h_expr, false, prelude);
            let full_buf = matches!(&h_off, Expr::Num(n) if *n == 0.0)
                && matches!(
                    &h_len,
                    Expr::Member(object, property)
                        if property == "length" && object.as_ref() == &h_buf
                );
            if full_buf {
                let h_buf = self.bind_atom(prelude, h_buf).into_expr();
                let len_pos = jsast::binary(
                    jsast::BinOp::Gt,
                    jsast::member(h_buf.clone(), "length"),
                    jsast::num(0),
                );
                if let Some(opt) = option_ret {
                    let search = jsast::cond(
                        len_pos,
                        jsast::method_call(h_buf, "indexOf", vec![needle_byte]),
                        jsast::num(-1),
                    );
                    let (bind_idx, idx_id) = self.temp(search);
                    prelude.push(bind_idx);
                    let miss =
                        jsast::binary(jsast::BinOp::StrictEq, idx_id.clone(), jsast::num(-1));
                    let Some(res_expr) = wrap_option(self, miss, idx_id, opt) else {
                        return Ok(None);
                    };
                    res_expr
                } else {
                    jsast::binary(
                        jsast::BinOp::And,
                        len_pos,
                        jsast::binary(
                            jsast::BinOp::StrictNe,
                            jsast::method_call(h_buf, "indexOf", vec![needle_byte]),
                            jsast::num(-1),
                        ),
                    )
                }
            } else {
                let search = shim_call(
                    ShimHelper::SliceIndexOfU8,
                    vec![h_buf, h_off, h_len, needle_byte],
                );
                if let Some(opt) = option_ret {
                    let (bind_idx, idx_id) = self.temp(search);
                    prelude.push(bind_idx);
                    let miss =
                        jsast::binary(jsast::BinOp::StrictEq, idx_id.clone(), jsast::num(-1));
                    let Some(res_expr) = wrap_option(self, miss, idx_id, opt) else {
                        return Ok(None);
                    };
                    res_expr
                } else {
                    jsast::binary(jsast::BinOp::StrictNe, search, jsast::num(-1))
                }
            }
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_byte_slice_array_eq_call(
        &mut self,
        arg0: ValueId,
        arg1: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let ty0 = self.ty_of(arg0)?;
        let ty1 = self.ty_of(arg1)?;
        let (slice_arg, slice_is_ref_ref, arr_arg, arr_len) =
            if let Some(n) = is_immutable_byte_array_ptr(self.table, ty1) {
                (
                    arg0,
                    is_immutable_byte_slice_ref_ref(self.table, ty0),
                    arg1,
                    n,
                )
            } else if let Some(n) = is_immutable_byte_array_ptr(self.table, ty0) {
                (
                    arg1,
                    is_immutable_byte_slice_ref_ref(self.table, ty1),
                    arg0,
                    n,
                )
            } else {
                return Ok(None);
            };
        let Ok(arr_len_u32) = u32::try_from(arr_len) else {
            return Ok(None);
        };

        let is_bstr = self.bstr_enabled();
        let const_arr = self
            .const_byte_slice_or_array(arr_arg)
            .filter(|b| b.len() as u64 == arr_len);

        // Resolve the slice side into `(is_bv_str, is_full_str, buf_or_s, off, len)`.
        let mut resolved_bv: Option<(bool, Expr, Expr, Expr)> = None;
        if is_bstr {
            if !slice_is_ref_ref {
                if let Some(bv) = self.byte_view(slice_arg) {
                    match bv {
                        ByteView::FullSlice { .. } => {
                            let s = self.hold_str_val(slice_arg, prelude)?;
                            let len = jsast::member(s.clone(), "length");
                            resolved_bv = Some((true, s, jsast::num(0), len));
                        }
                        ByteView::VarSlice { .. } => {
                            let (s, off, len) =
                                self.extract_byte_view_var_slice(bv, slice_arg, prelude)?;
                            resolved_bv = Some((false, s, off, len));
                        }
                        ByteView::ThinPtr { .. } => return Ok(None),
                    }
                }
            } else {
                let mut cur = slice_arg;
                for _ in 0..8 {
                    let Some(def) = self.def_of(cur) else {
                        break;
                    };
                    match &def.kind {
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: s,
                            ..
                        } => cur = *s,
                        OpKind::BorrowView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
                        } if path.is_empty() => {
                            if let Some(bv) = self.byte_view(*inner) {
                                match bv {
                                    ByteView::FullSlice { .. } => {
                                        let s = self.hold_str_val(*inner, prelude)?;
                                        let len = jsast::member(s.clone(), "length");
                                        resolved_bv = Some((true, s, jsast::num(0), len));
                                    }
                                    ByteView::VarSlice { .. } => {
                                        let (s, off, len) =
                                            self.extract_byte_view_var_slice(bv, *inner, prelude)?;
                                        resolved_bv = Some((false, s, off, len));
                                    }
                                    ByteView::ThinPtr { .. } => return Ok(None),
                                }
                            }
                            break;
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            path,
                            mutable: false,
                        } if path.is_empty() => {
                            if let Some(mode) = self.cell_byte_view_mode(*cell) {
                                let walk = self.pointee_place(slice_arg)?;
                                let val = self.read_place(&walk.place);
                                match mode {
                                    ByteViewMode::FullSlice => {
                                        let s = self.bind_atom(prelude, val).into_expr();
                                        let len = jsast::member(s.clone(), "length");
                                        resolved_bv = Some((true, s, jsast::num(0), len));
                                    }
                                    ByteViewMode::VarSlice => {
                                        let (s, off, len) =
                                            self.extract_flat_slice_parts(val, false, prelude);
                                        resolved_bv = Some((false, s, off, len));
                                    }
                                    ByteViewMode::ThinPtr => return Ok(None),
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
        }

        let (is_bv_str, is_full_str, buf_or_s, off, len) =
            if let Some((full, s, o, l)) = resolved_bv {
                (true, full, s, o, l)
            } else if self.plans.byte_views.proxy_free()
                && const_arr
                    .as_ref()
                    .is_some_and(|b| b.len() <= INLINE_BYTE_CMP_MAX)
            {
                let slice_expr = if slice_is_ref_ref {
                    let walk = self.pointee_place(slice_arg)?;
                    self.read_place(&walk.place)
                } else {
                    self.expr_of(slice_arg)?
                };
                let hold = arr_len >= 2;
                let (b, o, l) = self.extract_flat_slice_parts(slice_expr, hold, prelude);
                (false, false, b, o, l)
            } else {
                return Ok(None);
            };

        let value = if let Some(bytes) = const_arr {
            if is_bv_str && is_full_str {
                let lit: String = bytes.iter().map(|&b| char::from(b)).collect();
                jsast::binary(jsast::BinOp::StrictEq, buf_or_s, Expr::Str(lit))
            } else if bytes.is_empty() {
                jsast::binary(jsast::BinOp::StrictEq, len, jsast::num(0))
            } else if bytes.len() <= INLINE_BYTE_CMP_MAX {
                let off = if bytes.len() >= 2 {
                    self.bind_atom(prelude, off).into_expr()
                } else {
                    off
                };
                let cmp = Self::emit_inline_byte_cmp(is_bv_str, &buf_or_s, &off, &bytes);
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::StrictEq, len, jsast::num(arr_len_u32)),
                    cmp,
                )
            } else {
                let lit: String = bytes.iter().map(|&b| char::from(b)).collect();
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::StrictEq, len, jsast::num(arr_len_u32)),
                    jsast::method_call(buf_or_s, "startsWith", vec![Expr::Str(lit), off]),
                )
            }
        } else if is_bv_str {
            let cmp = if let Some(abv) = self.byte_view(arr_arg) {
                let a_s = self.byte_view_base_expr(abv, arr_arg)?;
                let a_off = self.byte_view_off_expr(arr_arg)?;
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    shim_call(
                        ShimHelper::BstrCmpRange,
                        vec![buf_or_s, off, a_s, a_off, jsast::num(arr_len_u32)],
                    ),
                    jsast::num(0),
                )
            } else {
                let arr = self.expr_of(arr_arg)?;
                shim_call(
                    ShimHelper::BstrEqArr,
                    vec![buf_or_s, off, arr, jsast::num(arr_len_u32)],
                )
            };
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::StrictEq, len, jsast::num(arr_len_u32)),
                cmp,
            )
        } else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(std::mem::take(prelude), value)))
    }

    fn lower_str_get_call(
        &mut self,
        args: &[ValueId],
        result: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [s, range] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*s)? {
            return Ok(None);
        }
        let Some((none, some)) = self.option_variants(result)? else {
            return Ok(None);
        };
        let table = self.table;
        let ty = self.ty_of(result)?;
        let s_known_ascii = self.is_known_ascii(*s);
        let s = self.hold_str_val(*s, prelude)?;
        let Some(shape) = self.decompose_str_range(*range, prelude)? else {
            return Ok(None);
        };
        let Some(none_val) = value::enum_value(table, self.interns, ty, none, Vec::new()) else {
            return Ok(None);
        };
        if let StrRange::Full = shape {
            let Some(some_val) =
                value::enum_value(table, self.interns, ty, some.0, vec![(some.1, s)])
            else {
                return Ok(None);
            };
            return Ok(Some(Lowered::Value(std::mem::take(prelude), some_val)));
        }
        if s_known_ascii {
            let use_bstr_slice = self.opts.is_optimized();
            let make_slice = |base: Expr, args: Vec<Expr>, statically_short: bool| {
                if use_bstr_slice && !statically_short {
                    let mut call_args = Vec::with_capacity(args.len() + 1);
                    call_args.push(base);
                    call_args.extend(args);
                    shim_call(ShimHelper::BstrSlice, call_args)
                } else {
                    jsast::method_call(base, "slice", args)
                }
            };
            let (cond, sub) = match shape {
                StrRange::Full => unreachable!("handled above"),
                StrRange::From { start, .. } => (
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, start.clone(), jsast::num(0)),
                        jsast::binary(
                            jsast::BinOp::Le,
                            start.clone(),
                            jsast::member(s.clone(), "length"),
                        ),
                    ),
                    make_slice(s, vec![start], false),
                ),
                StrRange::To { end, .. } => {
                    let short =
                        matches!(&end, Expr::Num(n) if n.is_finite() && *n >= 0.0 && *n <= 64.0);
                    (
                        jsast::binary(
                            jsast::BinOp::And,
                            jsast::binary(jsast::BinOp::Ge, end.clone(), jsast::num(0)),
                            jsast::binary(
                                jsast::BinOp::Le,
                                end.clone(),
                                jsast::member(s.clone(), "length"),
                            ),
                        ),
                        make_slice(s, vec![jsast::num(0), end], short),
                    )
                }
                StrRange::Bounds { start, end, .. } => {
                    let short = matches!(
                        (&start, &end),
                        (Expr::Num(a), Expr::Num(b))
                            if a.is_finite() && b.is_finite() && *b >= *a && (*b - *a) <= 64.0
                    );
                    (
                        jsast::binary(
                            jsast::BinOp::And,
                            jsast::binary(
                                jsast::BinOp::And,
                                jsast::binary(jsast::BinOp::Ge, start.clone(), jsast::num(0)),
                                jsast::binary(jsast::BinOp::Le, start.clone(), end.clone()),
                            ),
                            jsast::binary(
                                jsast::BinOp::Le,
                                end.clone(),
                                jsast::member(s.clone(), "length"),
                            ),
                        ),
                        make_slice(s, vec![start, end], short),
                    )
                }
            };
            let Some(some_val) =
                value::enum_value(table, self.interns, ty, some.0, vec![(some.1, sub)])
            else {
                return Ok(None);
            };
            return Ok(Some(Lowered::Value(
                std::mem::take(prelude),
                jsast::cond(cond, some_val, none_val),
            )));
        }
        let got = match shape {
            StrRange::Full => unreachable!("handled above"),
            StrRange::From { start, .. } => shim_call(ShimHelper::BstrGetFrom, vec![s, start]),
            StrRange::To { end, .. } => shim_call(ShimHelper::BstrGetTo, vec![s, end]),
            StrRange::Bounds { start, end, .. } => {
                shim_call(ShimHelper::BstrGet, vec![s, start, end])
            }
        };
        let (bind, at) = self.temp(got);
        prelude.push(bind);
        let Some(some_val) =
            value::enum_value(table, self.interns, ty, some.0, vec![(some.1, at.clone())])
        else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(
            std::mem::take(prelude),
            jsast::cond(
                jsast::binary(jsast::BinOp::StrictEq, at, jsast::undefined()),
                none_val,
                some_val,
            ),
        )))
    }

    fn lower_str_index_call(
        &mut self,
        callee: &RCallee,
        item: ItemId,
        link_name: StrId,
        args: &[ValueId],
        track_caller: CallerLocation,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [s, range] = args else {
            return Ok(None);
        };
        if !self.is_str_val(*s)? {
            return Ok(None);
        }
        let s_val = *s;
        let s = self.hold_str_val(s_val, prelude)?;
        let Some(shape) = self.decompose_str_range(*range, prelude)? else {
            return Ok(None);
        };
        if let Some(raw_text) = self.const_utf8_str(s_val) {
            let const_idx = |n: f64| -> Option<usize> {
                if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n <= u32::MAX as f64 {
                    usize::try_from(n as u64).ok()
                } else {
                    None
                }
            };
            let folded = match &shape {
                StrRange::Full => Some(raw_text),
                StrRange::Bounds {
                    start: Expr::Num(a),
                    end: Expr::Num(b),
                    ..
                } => const_idx(*a)
                    .zip(const_idx(*b))
                    .and_then(|(a, b)| raw_text.get(a..b)),
                StrRange::From {
                    start: Expr::Num(a),
                    ..
                } => const_idx(*a).and_then(|a| raw_text.get(a..)),
                StrRange::To {
                    end: Expr::Num(b), ..
                } => const_idx(*b).and_then(|b| raw_text.get(..b)),
                _ => None,
            };
            if let Some(sub) = folded {
                let encoded = crate::lower::bstr::byte_string(sub);
                if !jsast::is_droppable(&s) {
                    prelude.push(jsast::expr_stmt(s));
                }
                return Ok(Some(Lowered::Value(
                    std::mem::take(prelude),
                    jsast::string(encoded),
                )));
            }
        }
        let (helper, mut sub_args, range_expr) = match shape {
            StrRange::Full => return Ok(Some(Lowered::Value(std::mem::take(prelude), s))),
            StrRange::Bounds { start, end, range } => {
                (ShimHelper::BstrSub, vec![s.clone(), start, end], range)
            }
            StrRange::From { start, range } => {
                (ShimHelper::BstrSubFrom, vec![s.clone(), start], range)
            }
            StrRange::To { end, range } => (ShimHelper::BstrSubTo, vec![s.clone(), end], range),
        };
        let location = self.caller_location_argument(callee, args.len(), track_caller)?;
        match (self.ascii().and_then(|a| a.slice_error_fail), location) {
            (Some(fail_fn), Some(loc)) => {
                sub_args.push(jsast::id(fail_fn));
                sub_args.push(loc);
            }
            (_, loc) => {
                if self
                    .abi_plan()
                    .is_some_and(|abi| abi.call_signature(item).is_some())
                {
                    return Ok(None);
                }
                let name = match self.call_retargets.get(&item) {
                    Some(name) => name.as_str().to_owned(),
                    None => self.link_name(link_name)?,
                };
                let mut orig_args = vec![s, range_expr];
                if let Some(loc) = loc {
                    orig_args.push(loc);
                }
                sub_args.push(jsast::arrow(
                    Vec::new(),
                    jsast::call(jsast::id(name), orig_args),
                ));
            }
        }
        Ok(Some(Lowered::Value(
            std::mem::take(prelude),
            shim_call(helper, sub_args),
        )))
    }

    /// Decomposes a `Range`, `RangeFrom`, `RangeTo`, or `RangeFull` value into held endpoints plus
    /// a lazy fallback range expression.
    fn decompose_str_range(
        &mut self,
        range: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<StrRange>> {
        let table = self.table;
        let range_ty = table.peeled(self.ty_of(range)?);
        let Some(range_fields) = table.struct_fields(range_ty) else {
            return Ok(None);
        };
        let mut keys = Vec::new();
        for field in range_fields {
            match value::key_name(self.interns, field.key) {
                Some(key) => keys.push(key),
                None => return Ok(None),
            }
        }
        let key_strs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let (fields, range_expr) = match self.expr_of(range)? {
            Expr::Object(entries)
                if entries
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .eq(key_strs.iter().copied()) =>
            {
                let held: Vec<(jsast::PropKey, Expr)> = entries
                    .into_iter()
                    .map(|(key, value)| (key, self.hold_str_atom(value, prelude)))
                    .collect();
                let fields: Vec<(String, Expr)> = held
                    .iter()
                    .map(|(k, v)| (k.as_str().to_owned(), v.clone()))
                    .collect();
                (fields, Expr::Object(held))
            }
            other => {
                let held = self.hold_str_atom(other, prelude);
                let fields = key_strs
                    .iter()
                    .map(|key| ((*key).to_owned(), jsast::member(held.clone(), *key)))
                    .collect();
                (fields, held)
            }
        };
        let field = |key: &str| {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(jsast::undefined)
        };
        Ok(match key_strs.as_slice() {
            [] => Some(StrRange::Full),
            ["start", "end"] => Some(StrRange::Bounds {
                start: field("start"),
                end: field("end"),
                range: range_expr,
            }),
            ["start"] => Some(StrRange::From {
                start: field("start"),
                range: range_expr,
            }),
            ["end"] => Some(StrRange::To {
                end: field("end"),
                range: range_expr,
            }),
            _ => None,
        })
    }

    /// Fast ASCII `charCodeAt` guard for `s.startsWith(__rt.bstr_char(c))` /
    /// `s.endsWith(__rt.bstr_char(c))` (`charCodeAt` returns `NaN` on empty strings so `=== c` is
    /// safely `false`).
    pub(super) fn lower_bstr_char_affix(
        &mut self,
        is_starts: bool,
        s: Expr,
        ch: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        let s = self.hold_str_atom(s, prelude);
        let c = self.hold_str_atom(ch, prelude);
        let idx = if is_starts {
            jsast::num(0)
        } else {
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(s.clone(), "length"),
                jsast::num(1),
            )
        };
        let ascii_check = jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::method_call(s.clone(), "charCodeAt", vec![idx]),
            c.clone(),
        );
        let method = if is_starts { "startsWith" } else { "endsWith" };
        let non_ascii = jsast::method_call(
            s,
            method,
            vec![shim_call(ShimHelper::BstrChar, vec![c.clone()])],
        );
        jsast::cond(
            jsast::binary(jsast::BinOp::Lt, c, jsast::num(128.0)),
            ascii_check,
            non_ascii,
        )
    }
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, FnBody,
        ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, WireEnumRepr,
    };
    use mires_object::opts::Opts;

    use crate::lower::plan::NO_ORIGIN;

    const BOOL: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const STR: TypeId = TypeId(4);
    const STR_REF: TypeId = TypeId(5);
    const SLICE_U8: TypeId = TypeId(6);
    const REF_SLICE_U8: TypeId = TypeId(7);
    const ARR4_U8: TypeId = TypeId(8);
    const REF_ARR4_U8: TypeId = TypeId(9);
    const OPT_USIZE: TypeId = TypeId(10);

    fn mk_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        let sized = size > 0 || !matches!(kind, TypeKind::Str | TypeKind::Slice(_));
        let align = std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap();
        let layout = if sized {
            LayoutFacts::sized(size, align)
        } else {
            LayoutFacts::unsized_layout(0, align)
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        }
    }

    fn mk_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(mk_desc(BOOL, TypeKind::Bool, 1));
        let mut u8_d = mk_desc(
            U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        u8_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        u8_d.js.byte_element = true;
        interns.intern_type(u8_d);
        let mut usize_d = mk_desc(
            USIZE,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        usize_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(usize_d);
        interns.intern_type(mk_desc(STR, TypeKind::Str, 0));
        let mut str_ref = mk_desc(
            STR_REF,
            TypeKind::Reference {
                pointee: STR,
                mutable: false,
            },
            8,
        );
        str_ref.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(str_ref);
        interns.intern_type(mk_desc(SLICE_U8, TypeKind::Slice(U8), 0));
        let mut ref_slice = mk_desc(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            8,
        );
        ref_slice.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(ref_slice);
        interns.intern_type(mk_desc(
            ARR4_U8,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        ));
        let mut ref_arr4 = mk_desc(
            REF_ARR4_U8,
            TypeKind::Reference {
                pointee: ARR4_U8,
                mutable: false,
            },
            4,
        );
        ref_arr4.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ref_arr4);
        let none_sym = interns.intern_str("None");
        let some_sym = interns.intern_str("Some");
        let f0_sym = interns.intern_str("_0");
        let mut opt_usize = mk_desc(
            OPT_USIZE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_sym,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_sym,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_sym),
                                    ty: USIZE,
                                    offset: 4,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            8,
        );
        opt_usize.js.shape =
            mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_usize);
        interns
    }

    fn lower_fn(interns: &Interns, name: &str, func: &mires_jir_ssa::repr::Func) -> String {
        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, interns, &opts);
        let structured = crate::lower::structure::structure_raw(func, &plan, &interns.types)
            .expect("structure test func");
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: crate::lower::js::host::EMPTY_ITEMS,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let lowered = crate::lower::js::function::lower_raw(
            &input,
            func,
            &plan,
            structured.region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .expect("lower test func");
        mires_jsast::jsast::stmt_to_string(&lowered.decl)
    }

    fn const_bytes_tree(bytes: &[u8]) -> ConstTree {
        ConstTree::Reference(Box::new(ConstTree::Aggregate(
            bytes
                .iter()
                .map(|&b| ConstTree::Scalar {
                    bits: u128::from(b),
                    width: mires_object::jir::types::IntWidth::W8,
                })
                .collect(),
        )))
    }

    fn dummy_item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: n as u128,
        }
    }

    #[test]
    fn short_const_starts_ends_with_and_flat_slice_contains_execute_in_node() {
        let mut interns = mk_interns();
        let helper_sym = interns.intern_str("core$slice_query");

        // 1. Short constant `starts_with(b"mailto:")` on BOTH ByteView (`&str -> &[u8]`) and flat `&[u8]`.
        let build_affix = |from_str: bool, op: StandardOperation, lit: &[u8], id: u64| {
            let arg_ty = if from_str { STR_REF } else { REF_SLICE_U8 };
            let mut b = FuncBuilder::new(
                dummy_item(id),
                Signature {
                    arguments: vec![arg_ty],
                    result: BOOL,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(arg_ty, NO_ORIGIN);
            let hay = if from_str {
                b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: p0,
                        from: STR_REF,
                        to: REF_SLICE_U8,
                    },
                    REF_SLICE_U8,
                    NO_ORIGIN,
                )
            } else {
                p0
            };
            let needle = b.op(
                e,
                OpKind::Const(const_bytes_tree(lit)),
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(id + 100),
                        link_name: helper_sym,
                    },
                    args: vec![hay, needle],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(op),
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        };

        let bv_starts_js = lower_fn(
            &interns,
            "bv_starts",
            &build_affix(true, StandardOperation::SliceStartsWithU8, b"mailto:", 1),
        );
        assert!(
            bv_starts_js.contains(".charCodeAt(")
                && !bv_starts_js.contains("bstr_slice_starts_with"),
            "ByteView short starts_with must inline charCodeAt compares:\n{bv_starts_js}"
        );

        let flat_starts_js = lower_fn(
            &interns,
            "flat_starts",
            &build_affix(false, StandardOperation::SliceStartsWithU8, b"www.", 2),
        );
        assert!(
            flat_starts_js.contains("=== 119")
                && !flat_starts_js.contains("bstr_slice_starts_with"),
            "flat &[u8] short starts_with must inline byte compares:\n{flat_starts_js}"
        );

        let flat_ends_js = lower_fn(
            &interns,
            "flat_ends",
            &build_affix(false, StandardOperation::SliceEndsWithU8, b".rs", 3),
        );
        assert!(
            flat_ends_js.contains("=== 46") && !flat_ends_js.contains("bstr_slice_ends_with"),
            "flat &[u8] short ends_with must inline byte compares:\n{flat_ends_js}"
        );

        // 2. Flat `&[u8]` `memchr(u8, &[u8]) -> Option<usize>` (returns tagged Option, guards `len > 0`).
        let flat_memchr_js = {
            let mut b = FuncBuilder::new(
                dummy_item(4),
                Signature {
                    arguments: vec![U8, REF_SLICE_U8],
                    result: OPT_USIZE,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let needle = b.param(U8, NO_ORIGIN);
            let hay = b.param(REF_SLICE_U8, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(104),
                        link_name: helper_sym,
                    },
                    args: vec![needle, hay],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
                },
                OPT_USIZE,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            lower_fn(&interns, "flat_memchr", &b.finish())
        };
        assert!(
            flat_memchr_js.contains("__rt.slice_index_of_u8("),
            "flat &[u8] partial-slice memchr must route through bounded __rt.slice_index_of_u8:\n{flat_memchr_js}"
        );

        // 3. Flat `&[u8]` fixed-array equality `&bytes == b"<!--"`.
        let flat_eq4_js = {
            let mut b = FuncBuilder::new(
                dummy_item(5),
                Signature {
                    arguments: vec![REF_SLICE_U8],
                    result: BOOL,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let hay = b.param(REF_SLICE_U8, NO_ORIGIN);
            let arr = b.op(
                e,
                OpKind::Const(const_bytes_tree(b"<!--")),
                REF_ARR4_U8,
                NO_ORIGIN,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(105),
                        link_name: helper_sym,
                    },
                    args: vec![hay, arr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceStartsWithU8),
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            lower_fn(&interns, "flat_eq4", &b.finish())
        };
        assert!(
            flat_eq4_js.contains("=== 60") && !flat_eq4_js.contains("bstr_eq_arr"),
            "flat &[u8] short fixed-array eq must inline byte compares:\n{flat_eq4_js}"
        );

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "{shim}\n{bv_starts_js}\n{flat_starts_js}\n{flat_ends_js}\n{flat_memchr_js}\n{flat_eq4_js}\n\
             const enc = (s) => new Uint8Array([...s].map(c => c.charCodeAt(0)));\n\
             if (!bv_starts('mailto:a@b')) throw new Error('bv_starts hit');\n\
             if (bv_starts('mailto') || bv_starts('http://')) throw new Error('bv_starts miss');\n\
             if (!flat_starts({{ $b: enc('xxwww.rs'), $o: 2, $l: 6 }})) throw new Error('flat_starts hit');\n\
             if (flat_starts({{ $b: enc('xxwww'), $o: 2, $l: 3 }})) throw new Error('flat_starts short');\n\
             if (!flat_ends({{ $b: enc('foo.rs!!'), $o: 0, $l: 6 }})) throw new Error('flat_ends hit');\n\
             if (flat_ends({{ $b: enc('foo.rs'), $o: 0, $l: 5 }})) throw new Error('flat_ends miss');\n\
             const m1 = flat_memchr(120, {{ $b: enc('abxcd'), $o: 1, $l: 3 }});\n\
             if (m1.TAG !== 'Some' || m1._0 !== 1) throw new Error('memchr hit: ' + JSON.stringify(m1));\n\
             const m2 = flat_memchr(100, {{ $b: enc('abxcd'), $o: 1, $l: 3 }});\n\
             if (m2.TAG !== 'None') throw new Error('memchr out of slice: ' + JSON.stringify(m2));\n\
             const m3 = flat_memchr(120, {{ $b: 1, $o: 0, $l: 0 }});\n\
             if (m3.TAG !== 'None') throw new Error('memchr dangling empty: ' + JSON.stringify(m3));\n\
             if (!flat_eq4({{ $b: enc('x<!--y'), $o: 1, $l: 4 }})) throw new Error('flat_eq4 hit');\n\
             if (flat_eq4({{ $b: enc('x<!--y'), $o: 1, $l: 5 }})) throw new Error('flat_eq4 len mismatch');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn bounded_partial_slice_contains_u8_execute_in_node() {
        use mires_jir_ssa::repr::{Proj, Root};

        let mut interns = mk_interns();
        let helper_sym = interns.intern_str("core$slice_query");

        let build_flat = |ret_ty: TypeId, id: u64, name: &str| {
            let mut b = FuncBuilder::new(
                dummy_item(id),
                Signature {
                    arguments: vec![U8, REF_SLICE_U8],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let needle = b.param(U8, NO_ORIGIN);
            let hay = b.param(REF_SLICE_U8, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(id + 100),
                        link_name: helper_sym,
                    },
                    args: vec![needle, hay],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
                },
                ret_ty,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            lower_fn(&interns, name, &b.finish())
        };
        let flat_memchr_js = build_flat(OPT_USIZE, 20, "flat_memchr");
        let flat_contains_js = build_flat(BOOL, 21, "flat_contains");
        assert!(
            flat_memchr_js.contains("__rt.slice_index_of_u8("),
            "flat &[u8] memchr must use __rt.slice_index_of_u8:\n{flat_memchr_js}"
        );
        assert!(
            flat_contains_js.contains("__rt.slice_index_of_u8("),
            "flat &[u8] contains must use __rt.slice_index_of_u8:\n{flat_contains_js}"
        );

        let build_bv_varslice = |ret_ty: TypeId, id: u64, name: &str| {
            let mut b = FuncBuilder::new(
                dummy_item(id),
                Signature {
                    arguments: vec![STR_REF, U8],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(STR_REF, NO_ORIGIN);
            let needle = b.param(U8, NO_ORIGIN);
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: STR_REF,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let sub = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bytes),
                    path: vec![
                        Proj::Deref,
                        Proj::Subslice {
                            from: 2,
                            to: 3,
                            from_end: true,
                        },
                    ],
                    mutable: false,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(id + 100),
                        link_name: helper_sym,
                    },
                    args: vec![needle, sub],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceContainsU8),
                },
                ret_ty,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            lower_fn(&interns, name, &b.finish())
        };
        let bv_var_memchr_js = build_bv_varslice(OPT_USIZE, 22, "bv_var_memchr");
        let bv_var_contains_js = build_bv_varslice(BOOL, 23, "bv_var_contains");
        assert!(
            bv_var_memchr_js.contains("__rt.bstr_slice_index_of(")
                && !bv_var_memchr_js.contains(".indexOf("),
            "ByteView::VarSlice memchr must use __rt.bstr_slice_index_of:\n{bv_var_memchr_js}"
        );
        assert!(
            bv_var_contains_js.contains("__rt.bstr_slice_index_of(")
                && !bv_var_contains_js.contains(".indexOf("),
            "ByteView::VarSlice contains must use __rt.bstr_slice_index_of:\n{bv_var_contains_js}"
        );

        let shim = mires_runtime::runtime_shim::SHIM;
        let script = format!(
            "{shim}\n{flat_memchr_js}\n{flat_contains_js}\n{bv_var_memchr_js}\n{bv_var_contains_js}\n\
             const enc = (s) => new Uint8Array([...s].map(c => c.charCodeAt(0)));\n\
             const arr = (s) => [...s].map(c => c.charCodeAt(0));\n\
             for (const mk of [enc, arr]) {{\n\
               const big = mk('z'.repeat(10) + 'a'.repeat(80) + 'x' + 'a'.repeat(20) + 'q' + 'a'.repeat(100));\n\
               const mLongHit = flat_memchr(120, {{ $b: big, $o: 10, $l: 101 }});\n\
               if (mLongHit.TAG !== 'Some' || mLongHit._0 !== 80) throw new Error('long hit: ' + JSON.stringify(mLongHit));\n\
               if (flat_memchr(113, {{ $b: big, $o: 10, $l: 101 }}).TAG !== 'None') throw new Error('long miss');\n\
               if (flat_memchr(122, {{ $b: big, $o: 10, $l: 101 }}).TAG !== 'None') throw new Error('long pre');\n\
               const mSuffix = flat_memchr(113, {{ $b: big, $o: 10, $l: big.length - 10 }});\n\
               if (mSuffix.TAG !== 'Some' || mSuffix._0 !== 101) throw new Error('suffix hit');\n\
               if (!flat_contains(120, {{ $b: big, $o: 10, $l: 101 }})) throw new Error('flat_contains hit');\n\
               if (flat_contains(113, {{ $b: big, $o: 10, $l: 101 }})) throw new Error('flat_contains miss');\n\
             }}\n\
             if (flat_contains(120, {{ $b: 1, $o: 0, $l: 0 }})) throw new Error('dangling empty');\n\
             const bv1 = bv_var_memchr('q!abxcd!q?', 120);\n\
             if (bv1.TAG !== 'Some' || bv1._0 !== 2) throw new Error('bv_var hit: ' + JSON.stringify(bv1));\n\
             if (bv_var_memchr('q!abxcd!q?', 113).TAG !== 'None') throw new Error('bv_var outer q');\n\
             if (!bv_var_contains('q!abxcd!q?', 120)) throw new Error('bv_var_contains hit');\n\
             if (bv_var_contains('q!abxcd!q?', 113)) throw new Error('bv_var_contains outer');\n\
             if (bv_var_memchr('xx!yy', 120).TAG !== 'None') throw new Error('bv_var empty');\n\
             const longBv = 'q!' + 'a'.repeat(80) + 'x' + 'a'.repeat(20) + 'q?z';\n\
             const bvLong = bv_var_memchr(longBv, 120);\n\
             if (bvLong.TAG !== 'Some' || bvLong._0 !== 80) throw new Error('bv_var long hit: ' + JSON.stringify(bvLong));\n\
             if (bv_var_contains(longBv, 113)) throw new Error('bv_var long outer q');\n\
             console.log('OK');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
