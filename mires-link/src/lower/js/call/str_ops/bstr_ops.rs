//! Direct `js-str=bytes` `str` method lowerings (`len`, ASCII predicates, search, strip, slice).

use mires_jir_ssa::repr::{Op, RCallee, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{ItemId, StandardOperation};
use mires_object::jir::types::TypeKind;
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::call::Lowered;
use crate::lower::js::{shim_call, value, ByteView, JsCx, Res};

use super::{guarded_str_affix, match_bstr_char_arg};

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
            StandardOperation::StrByteAt | StandardOperation::StrSliceUnchecked if is_bstr => {
                self.lower_str_basic_call(operation, args, &mut prelude)
            }
            StandardOperation::StrIsAscii | StandardOperation::SliceIsAscii => {
                self.lower_str_ascii_call(operation, args, &mut prelude)
            }
            StandardOperation::SliceContainsU8
            | StandardOperation::SliceStartsWithU8
            | StandardOperation::SliceEndsWithU8
                if is_bstr =>
            {
                self.lower_byte_slice_query_call(operation, args, &mut prelude)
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
                jsast::member(self.hold_str_val(*s, prelude)?, "length")
            }
            (StandardOperation::StrByteAt, [s, index]) if self.is_str_val(*s)? => {
                let s = self.hold_str_val(*s, prelude)?;
                let index = self.hold_str_val(*index, prelude)?;
                jsast::method_call(s, "charCodeAt", vec![index])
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
            // A byte string is ASCII when every code unit is; `core`'s word-at-a-time scan would
            // first build the string's byte array and then read it through scalar views.
            (StandardOperation::StrIsAscii, [s]) if self.is_str_val(*s)? => {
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
            // The same answer one byte at a time over a `{ buf, off, len }` slice (or directly
            // over a `js-str=bytes` byte-string view).
            (StandardOperation::SliceIsAscii, [bytes])
                if matches!(
                    table.get(table.peeled(self.ty_of(*bytes)?)).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        pointee,
                        mutable: false,
                    }) if matches!(
                        table.get(table.peeled(*pointee)).map(|d| &d.kind),
                        Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
                    )
                ) =>
            {
                if let Some(bv) = self.byte_view(*bytes) {
                    if bv.is_slice() && bv.base_str().is_some_and(|b| self.is_known_ascii(b)) {
                        let expr = self.expr_of(*bytes)?;
                        if !jsast::is_droppable(&expr) {
                            prelude.push(jsast::expr_stmt(expr));
                        }
                        Expr::Bool(true)
                    } else {
                        match bv {
                            ByteView::FullSlice { .. } => {
                                shim_call(ShimHelper::BstrIsAscii, vec![self.expr_of(*bytes)?])
                            }
                            ByteView::VarSlice { .. } => {
                                let (base, off, len) =
                                    self.extract_byte_view_var_slice(bv, *bytes, prelude)?;
                                shim_call(ShimHelper::BstrIsAsciiRange, vec![base, off, len])
                            }
                            ByteView::ThinPtr { .. } => {
                                shim_call(ShimHelper::BytesIsAscii, vec![self.expr_of(*bytes)?])
                            }
                        }
                    }
                } else {
                    shim_call(ShimHelper::BytesIsAscii, vec![self.expr_of(*bytes)?])
                }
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
                let Some(ordering_field) = self.table.field(result_ty, Some(some.0), 0) else {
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
        let Some(pair_field) = self.table.field(ty, Some(some.0), 0) else {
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

    fn lower_byte_slice_query_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Lowered>> {
        let [haystack, needle] = args else {
            return Ok(None);
        };
        let h_bv = self.byte_view(*haystack);
        let n_bv = if matches!(
            operation,
            StandardOperation::SliceStartsWithU8 | StandardOperation::SliceEndsWithU8
        ) {
            self.byte_view(*needle)
        } else {
            None
        };
        if h_bv.is_none() && n_bv.is_none() {
            return Ok(None);
        }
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
        let value = match operation {
            StandardOperation::SliceContainsU8 => {
                let Some(hbv) = h_bv else {
                    return Ok(None);
                };
                let Some((h_s, h_off, h_len)) = extract_bv(self, *haystack, hbv, prelude)? else {
                    return Ok(None);
                };
                let n_expr = self.expr_of(*needle)?;
                let n_id = self.bind_atom(n_expr, prelude);
                let byte = jsast::index(
                    mires_jsast::ptr::slot_buf(n_id.clone()),
                    mires_jsast::ptr::slot_off(n_id),
                );
                shim_call(ShimHelper::BstrSliceContains, vec![h_s, h_off, h_len, byte])
            }
            StandardOperation::SliceStartsWithU8 | StandardOperation::SliceEndsWithU8 => {
                let is_starts = operation == StandardOperation::SliceStartsWithU8;
                match (h_bv, n_bv) {
                    (Some(hbv), Some(nbv)) => {
                        let Some((h_s, h_off, h_len)) = extract_bv(self, *haystack, hbv, prelude)?
                        else {
                            return Ok(None);
                        };
                        let (n_sub, n_len) = match nbv {
                            ByteView::FullSlice { .. } => {
                                let ns = self.hold_str_val(*needle, prelude)?;
                                let nl = jsast::member(ns.clone(), "length");
                                (ns, nl)
                            }
                            ByteView::VarSlice { .. } => {
                                let (ns, no, nl) =
                                    self.extract_byte_view_var_slice(nbv, *needle, prelude)?;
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
                        let Some((h_s, h_off, h_len)) = extract_bv(self, *haystack, hbv, prelude)?
                        else {
                            return Ok(None);
                        };
                        let n_expr = self.expr_of(*needle)?;
                        let n_id = self.bind_atom(n_expr, prelude);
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
                        let Some((n_s, n_off, n_len)) = extract_bv(self, *needle, nbv, prelude)?
                        else {
                            return Ok(None);
                        };
                        let h_expr = self.expr_of(*haystack)?;
                        let h_id = self.bind_atom(h_expr, prelude);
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
                }
            }
            _ => return Ok(None),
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
                let held: Vec<(String, Expr)> = entries
                    .into_iter()
                    .map(|(key, value)| (key, self.hold_str_atom(value, prelude)))
                    .collect();
                (held.clone(), Expr::Object(held))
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
