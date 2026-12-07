//! Byte-string (`js-str=bytes`) `str` operations, fast `core::str` comparison/search hooks,
//! and `[u8]` `starts_with`/`ends_with` byte-view search lowerings.

use std::collections::{HashMap, HashSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::jir::interns::StrId;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, ItemId, StandardOperation,
};
use rcgjs_object::jir::types::{IntWidth, TypeId, TypeKind};

use crate::plan::abi_flat::{ByteStrParam, FlatParamKind, FlatResultKind};

use super::super::{match_shim_member, shim_call, value, ByteView, JsCx, Res};
use super::Lowered;

enum StrRange {
    Full,
    From { start: Expr, range: Expr },
    To { end: Expr, range: Expr },
    Bounds { start: Expr, end: Expr, range: Expr },
}

#[derive(Clone, Copy)]
enum FromUtf8ParamMode {
    PlainSlice,
    FlatSlice { zero_offset: bool },
    ByteStrFull,
    ByteStrSub,
}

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
    fn is_str_val(&self, value: ValueId) -> Res<bool> {
        Ok(crate::lower::bstr::is_str_pointer(
            self.table,
            self.ty_of(value)?,
        ))
    }

    fn is_char_val(&self, value: ValueId) -> Res<bool> {
        Ok(matches!(
            value::kind(self.table, self.ty_of(value)?),
            Some(TypeKind::Char)
        ))
    }

    /// Holds an expression in a temp if it is not already an atomic literal/ident.
    fn hold_str_atom(&mut self, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
        if matches!(expr, Expr::Ident(_) | Expr::Str(_) | Expr::Num(_)) {
            expr
        } else {
            let (bind, held) = self.temp(expr);
            prelude.push(bind);
            held
        }
    }

    fn hold_str_val(&mut self, value: ValueId, prelude: &mut Vec<Stmt>) -> Res<Expr> {
        let expr = self.expr_of(value)?;
        Ok(self.hold_str_atom(expr, prelude))
    }

    fn str_needle_expr(&mut self, value: ValueId, prelude: &mut Vec<Stmt>) -> Res<Option<Expr>> {
        if self.is_str_val(value)? {
            if let Some(encoded) = self.const_utf8_from_encoded_str(value) {
                return Ok(Some(jsast::string(encoded)));
            }
            return Ok(Some(self.hold_str_val(value, prelude)?));
        }
        if self.is_char_val(value)? {
            if let Some(ch) = self.const_char_value(value) {
                let mut buf = [0u8; 4];
                return Ok(Some(jsast::string(crate::lower::bstr::byte_string(
                    ch.encode_utf8(&mut buf),
                ))));
            }
            return Ok(Some(match self.expr_of(value)? {
                Expr::Num(point)
                    if point.fract() == 0.0 && (0.0..=0x10_FFFF as f64).contains(&point) =>
                {
                    if let Some(ch) = char::from_u32(point as u32) {
                        let mut buf = [0u8; 4];
                        jsast::string(crate::lower::bstr::byte_string(ch.encode_utf8(&mut buf)))
                    } else {
                        self.hold_str_atom(
                            crate::lower::bstr::char_text_for(
                                Expr::Num(point),
                                self.bstr_enabled(),
                            ),
                            prelude,
                        )
                    }
                }
                point => self.hold_str_atom(
                    crate::lower::bstr::char_text_for(point, self.bstr_enabled()),
                    prelude,
                ),
            }));
        }
        Ok(None)
    }

    /// A call to one of the producer-tagged `str` identities under `js-str=bytes`, spelled as the
    /// JavaScript string operation it is on byte strings: a length is `length`, a `&str` or `char`
    /// pattern is a substring search (UTF-8 is self-synchronizing, so a byte-string match of
    /// well-formed text is a match at a char boundary, which is what Rust's searcher reports),
    /// equality is `===` and order is `<` (code-unit order of byte strings is UTF-8 byte order,
    /// which is Rust's). A slice is `substring` behind the char-boundary checks; when they fail
    /// the original call runs instead, so the panic, its message and its location are Rust's own.
    ///
    /// `None` (an ordinary call) for anything the lowering does not see exactly: a callee the
    /// flat ABI reshaped, an unused result, or argument types other than the producer's.
    pub(super) fn lower_str_call(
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
            return Ok(None);
        };
        let mut prelude = Vec::new();
        match operation {
            StandardOperation::StrLen
            | StandardOperation::StrByteAt
            | StandardOperation::StrSliceUnchecked
            | StandardOperation::StrEq
            | StandardOperation::StrTrim
            | StandardOperation::StrTrimStart
            | StandardOperation::StrTrimEnd => {
                self.lower_str_basic_call(operation, args, &mut prelude)
            }
            StandardOperation::StrIsAscii
            | StandardOperation::SliceIsAscii
            | StandardOperation::StrIsCharBoundary => {
                self.lower_str_ascii_call(operation, args, &mut prelude)
            }
            StandardOperation::StrStartsWith
            | StandardOperation::StrEndsWith
            | StandardOperation::StrContains
            | StandardOperation::StrFind
            | StandardOperation::StrRFind => {
                self.lower_str_search_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrCmp | StandardOperation::StrPartialCmp => {
                self.lower_str_cmp_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrStripPrefix | StandardOperation::StrStripSuffix => {
                self.lower_str_strip_call(operation, args, result, &mut prelude)
            }
            StandardOperation::StrGet => self.lower_str_get_call(args, result, &mut prelude),
            StandardOperation::StrIndex => self.lower_str_index_call(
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
            (
                StandardOperation::StrTrim
                | StandardOperation::StrTrimStart
                | StandardOperation::StrTrimEnd,
                [s],
            ) if self.is_str_val(*s)? => {
                let helper = match operation {
                    StandardOperation::StrTrim => ShimHelper::BstrTrim,
                    StandardOperation::StrTrimStart => ShimHelper::BstrTrimStart,
                    _ => ShimHelper::BstrTrimEnd,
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
                let s_expr = self.hold_str_val(*s, prelude)?;
                let index_expr = self.hold_str_val(*index, prelude)?;
                if self.is_known_ascii(*s) {
                    let is_u32 = matches!(
                        value::kind(table, table.peeled(self.ty_of(*index)?)),
                        Some(TypeKind::Integer {
                            signed: false,
                            width: rcgjs_object::jir::types::IntWidth::W8
                                | rcgjs_object::jir::types::IntWidth::W16
                                | rcgjs_object::jir::types::IntWidth::W32,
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
                let Some(cmp) = self.str_cmp_expr(ordering_ty, a, b) else {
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
                let Some(cmp) = self.str_cmp_expr(ordering_field.ty, a, b) else {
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
                    jsast::method_call(s, "slice", vec![start]),
                ),
                StrRange::To { end, .. } => (
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, end.clone(), jsast::num(0)),
                        jsast::binary(
                            jsast::BinOp::Le,
                            end.clone(),
                            jsast::member(s.clone(), "length"),
                        ),
                    ),
                    jsast::method_call(s, "slice", vec![jsast::num(0), end]),
                ),
                StrRange::Bounds { start, end, .. } => (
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
                    jsast::method_call(s, "slice", vec![start, end]),
                ),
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
                let encoded = if self.bstr_enabled() {
                    crate::lower::bstr::byte_string(sub)
                } else {
                    sub.to_owned()
                };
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

    /// Lowers Phase 5 `core::str` fast comparison/search hooks (`patches/0021-bstr-str-ops.patch`).
    pub(super) fn lower_fast_str_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let is_bstr = self.bstr_enabled();
        match operation {
            StandardOperation::BstrEq => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::binary(
                    jsast::BinOp::StrictEq,
                    a,
                    b,
                ))))
            }
            StandardOperation::BstrCmp if is_bstr => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let res_ty = self.ty_of(res)?;
                let a_expr = self.expr_of(*a_v)?;
                let b_expr = self.expr_of(*b_v)?;
                let mut prelude = Vec::new();
                let a = if matches!(a_expr, Expr::Ident(_) | Expr::Str(_)) {
                    a_expr
                } else {
                    let (bind, id) = self.temp(a_expr);
                    prelude.push(bind);
                    id
                };
                let b = if matches!(b_expr, Expr::Ident(_) | Expr::Str(_)) {
                    b_expr
                } else {
                    let (bind, id) = self.temp(b_expr);
                    prelude.push(bind);
                    id
                };
                let Some(cmp) = self.str_cmp_expr(res_ty, a, b) else {
                    return Ok(None);
                };
                Ok(Some(Lowered::Value(prelude, cmp)))
            }
            StandardOperation::BstrStartsWith
            | StandardOperation::BstrEndsWith
            | StandardOperation::BstrContains => self.lower_fast_str_pred(operation, args),
            StandardOperation::BstrFindChar
            | StandardOperation::BstrRfindChar
            | StandardOperation::BstrFindStr
            | StandardOperation::BstrRfindStr
                if is_bstr =>
            {
                self.lower_fast_str_find(operation, args)
            }
            _ => Ok(None),
        }
    }

    fn lower_fast_str_pred(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [h_v, n_v] = args else {
            return Ok(None);
        };
        let const_h = self.const_str_value(*h_v);
        let h = self.expr_of(*h_v)?;
        let n = match self.const_utf8_from_encoded_str(*n_v) {
            Some(encoded) => jsast::string(encoded),
            None => self.expr_of(*n_v)?,
        };
        if let Expr::Str(ref lit) = n {
            if let Some(ref h_lit) = const_h {
                let mut prelude = Vec::new();
                if !jsast::is_droppable(&h) {
                    prelude.push(jsast::expr_stmt(h));
                }
                let matched = match operation {
                    StandardOperation::BstrStartsWith => h_lit.starts_with(lit.as_str()),
                    StandardOperation::BstrEndsWith => h_lit.ends_with(lit.as_str()),
                    StandardOperation::BstrContains => h_lit.contains(lit.as_str()),
                    _ => unreachable!("matched in lower_fast_str_call"),
                };
                return Ok(Some(Lowered::Value(prelude, Expr::Bool(matched))));
            }
            if lit.is_empty() {
                let mut prelude = Vec::new();
                if !jsast::is_droppable(&h) {
                    prelude.push(jsast::expr_stmt(h));
                }
                return Ok(Some(Lowered::Value(prelude, Expr::Bool(true))));
            }
            if matches!(
                operation,
                StandardOperation::BstrStartsWith | StandardOperation::BstrEndsWith
            ) {
                let is_starts = operation == StandardOperation::BstrStartsWith;
                if lit.encode_utf16().count() == 1 {
                    let code = f64::from(lit.encode_utf16().next().unwrap());
                    if is_starts {
                        return Ok(Some(Lowered::value(jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(h, "charCodeAt", vec![jsast::num(0)]),
                            jsast::num(code),
                        ))));
                    }
                    let mut prelude = Vec::new();
                    let h = self.hold_str_atom(h, &mut prelude);
                    let last = jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::member(h.clone(), "length"),
                        jsast::num(1),
                    );
                    return Ok(Some(Lowered::Value(
                        prelude,
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(h, "charCodeAt", vec![last]),
                            jsast::num(code),
                        ),
                    )));
                }
                let mut prelude = Vec::new();
                let h = self.hold_str_atom(h, &mut prelude);
                return Ok(Some(Lowered::Value(
                    prelude,
                    guarded_str_affix(is_starts, h, lit, None),
                )));
            }
        }
        if self.opts.is_optimized()
            && self.bstr_enabled()
            && matches!(
                operation,
                StandardOperation::BstrStartsWith | StandardOperation::BstrEndsWith
            )
        {
            if let Some(ch_expr) = match_bstr_char_arg(&n) {
                let is_starts = operation == StandardOperation::BstrStartsWith;
                let mut prelude = Vec::new();
                let expr = self.lower_bstr_char_affix(is_starts, h, ch_expr, &mut prelude);
                return Ok(Some(Lowered::Value(prelude, expr)));
            }
        }
        let method = match operation {
            StandardOperation::BstrStartsWith => "startsWith",
            StandardOperation::BstrEndsWith => "endsWith",
            StandardOperation::BstrContains => "includes",
            _ => unreachable!("matched in lower_fast_str_call"),
        };
        Ok(Some(Lowered::value(jsast::method_call(h, method, vec![n]))))
    }

    fn lower_fast_str_find(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [h_v, s_v, e_v, n_v] = args else {
            return Ok(None);
        };
        let h = self.expr_of(*h_v)?;
        let s = self.expr_of(*s_v)?;
        let e = self.expr_of(*e_v)?;
        let encoded_str = if matches!(
            operation,
            StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr
        ) {
            self.const_utf8_from_encoded_str(*n_v)
        } else {
            None
        };
        let n = match encoded_str {
            Some(lit) => jsast::string(lit),
            None => self.expr_of(*n_v)?,
        };
        let const_pat: Option<(Expr, usize)> = match operation {
            StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar => self
                .const_char_value(*n_v)
                .or_else(|| match &n {
                    Expr::Num(point)
                        if point.fract() == 0.0 && (0.0..=0x10_FFFF as f64).contains(point) =>
                    {
                        char::from_u32(*point as u32)
                    }
                    _ => None,
                })
                .map(|ch| {
                    let mut buf = [0u8; 4];
                    let utf8 = ch.encode_utf8(&mut buf);
                    (
                        jsast::string(crate::lower::bstr::byte_string(utf8)),
                        utf8.len(),
                    )
                }),
            StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr => match &n {
                Expr::Str(lit) => Some((n.clone(), lit.chars().count())),
                _ => None,
            },
            _ => None,
        };
        if let Some((pat, plen)) = const_pat {
            let mut prelude = Vec::new();
            if plen == 0 {
                for expr in [h, s, e] {
                    if !jsast::is_droppable(&expr) {
                        prelude.push(jsast::expr_stmt(expr));
                    }
                }
                return Ok(Some(Lowered::Value(prelude, jsast::num(4_294_967_295.0))));
            }
            let h = self.hold_str_atom(h, &mut prelude);
            let s = self.hold_str_atom(s, &mut prelude);
            let e = self.hold_str_atom(e, &mut prelude);
            let is_forward = matches!(
                operation,
                StandardOperation::BstrFindChar | StandardOperation::BstrFindStr
            );
            if is_forward {
                let search_args = if matches!(s, Expr::Num(v) if v == 0.0) {
                    vec![pat]
                } else {
                    vec![pat, s]
                };
                let (bi, i) = self.temp(jsast::method_call(h, "indexOf", search_args));
                prelude.push(bi);
                let end_pos = jsast::binary(jsast::BinOp::Add, i.clone(), jsast::num(plen as f64));
                let cond = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::StrictNe, i.clone(), jsast::num(-1.0)),
                    jsast::binary(jsast::BinOp::Le, end_pos, e),
                );
                return Ok(Some(Lowered::Value(
                    prelude,
                    jsast::cond(cond, i, jsast::num(4_294_967_295.0)),
                )));
            }
            let (blim, lim) =
                self.temp(jsast::binary(jsast::BinOp::Sub, e, jsast::num(plen as f64)));
            prelude.push(blim);
            let (bi, i) = self.temp(jsast::cond(
                jsast::binary(jsast::BinOp::Lt, lim.clone(), s.clone()),
                jsast::num(-1.0),
                jsast::method_call(h, "lastIndexOf", vec![pat, lim]),
            ));
            prelude.push(bi);
            return Ok(Some(Lowered::Value(
                prelude,
                jsast::cond(
                    jsast::binary(jsast::BinOp::Ge, i.clone(), s),
                    i,
                    jsast::num(4_294_967_295.0),
                ),
            )));
        }
        let helper = match operation {
            StandardOperation::BstrFindChar => ShimHelper::BstrFindChar,
            StandardOperation::BstrRfindChar => ShimHelper::BstrRfindChar,
            StandardOperation::BstrFindStr => ShimHelper::BstrFindStr,
            StandardOperation::BstrRfindStr => ShimHelper::BstrRfindStr,
            _ => unreachable!(),
        };
        Ok(Some(Lowered::value(shim_call(helper, vec![h, s, e, n]))))
    }

    /// Extracts `(base, off, len)` for a `VarSlice` byte-view while evaluating non-atomic
    /// expressions at most once.
    fn extract_byte_view_var_slice(
        &mut self,
        bv: ByteView,
        v: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<(Expr, Expr, Expr)> {
        if bv.base().is_none() {
            let expr = self.expr_of(v)?;
            if let Expr::Object(ref entries) = expr {
                let field = |k: &str| {
                    entries
                        .iter()
                        .find(|(ek, _)| ek == k)
                        .map(|(_, ev)| ev.clone())
                };
                if let (Some(b), Some(o), Some(l)) = (
                    field(mires_jsast::ptr::BUF),
                    field(mires_jsast::ptr::OFF),
                    field(mires_jsast::ptr::LEN),
                ) {
                    let b = self.bind_atom(b, prelude);
                    let o = self.bind_atom(o, prelude);
                    let l = self.bind_atom(l, prelude);
                    return Ok((b, o, l));
                }
            }
            let held = self.bind_atom(expr, prelude);
            let b = self.bind_atom(jsast::member(held.clone(), mires_jsast::ptr::BUF), prelude);
            let o = self.bind_atom(jsast::member(held.clone(), mires_jsast::ptr::OFF), prelude);
            let l = self.bind_atom(jsast::member(held, mires_jsast::ptr::LEN), prelude);
            return Ok((b, o, l));
        }
        let base_expr = self.byte_view_base_expr(bv, v)?;
        let base = self.bind_atom(base_expr, prelude);
        let off_expr = self.byte_view_off_expr(v)?;
        let off = self.bind_atom(off_expr, prelude);
        let len_expr = self.byte_view_len_expr(v)?;
        let len = self.bind_atom(len_expr, prelude);
        Ok((base, off, len))
    }

    /// Extracts constant raw bytes when `v` is defined purely by a constant `&[u8]` / `&[u8; N]`
    /// / `&str` literal without side effects.
    fn const_byte_slice(&self, mut v: ValueId) -> Option<Vec<u8>> {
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
                OpKind::Const(tree) => {
                    fn decode(
                        interns: &rcgjs_object::jir::interns::Interns,
                        tree: &ConstTree,
                    ) -> Option<Vec<u8>> {
                        match tree {
                            ConstTree::Reference(inner) => decode(interns, inner),
                            ConstTree::Slice(items) | ConstTree::Aggregate(items) => {
                                let mut out = Vec::with_capacity(items.len());
                                for item in items {
                                    let ConstTree::Scalar { bits, bytes: 1 } = item else {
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
                    return decode(self.interns, tree);
                }
                _ => return None,
            }
        }
        None
    }

    /// Phase 2C + v6: Lowers authenticated `core::str::converts::from_utf8` /
    /// `run_utf8_validation`, and `core::slice::<impl [u8]>::{starts_with,ends_with}` over
    /// `ByteStr` (`js-str=bytes`) views.
    pub(super) fn lower_bstr_slice_search(
        &mut self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let RCallee::Direct { item, link_name } = callee else {
            return Ok(None);
        };
        if let Some(lowered) = self.try_lower_str_from_utf8(op, *item, *link_name, args)? {
            return Ok(Some(lowered));
        }
        let Some(ascii) = self.ascii() else {
            return Ok(None);
        };
        let is_starts = ascii.is_slice_starts_with(*item);
        let is_ends = !is_starts && ascii.is_slice_ends_with(*item);
        if !is_starts && !is_ends {
            return Ok(None);
        }
        let [h_v, n_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        if !matches!(
            value::kind(self.table, self.table.peeled(self.ty_of(res)?)),
            Some(TypeKind::Bool)
        ) {
            return Ok(None);
        }
        let Some(hbv) = self.byte_view(*h_v) else {
            return Ok(None);
        };
        let nbv = self.byte_view(*n_v);
        self.lower_bstr_slice_search_views(is_starts, *h_v, hbv, *n_v, nbv)
    }

    pub(super) fn lower_bstr_slice_search_views(
        &mut self,
        is_starts: bool,
        h_v: ValueId,
        hbv: ByteView,
        n_v: ValueId,
        nbv: Option<ByteView>,
    ) -> Res<Option<Lowered>> {
        if !hbv.is_slice() {
            return Ok(None);
        }
        let mut prelude = Vec::new();
        if let Some(bytes) = self
            .const_byte_slice(n_v)
            .or_else(|| self.const_utf8_bytes_from_encoded_str(n_v))
            .or_else(|| {
                nbv.and_then(|b| match b {
                    ByteView::FullSlice { base } => base.map(|base| base.value),
                    _ => None,
                })
                .and_then(|s| self.const_utf8_bytes_from_encoded_str(s))
            })
        {
            let expr =
                self.lower_bstr_slice_search_const(is_starts, h_v, hbv, &bytes, &mut prelude)?;
            return Ok(Some(Lowered::Value(prelude, expr)));
        }
        let Some(nbv) = nbv else {
            return Ok(None);
        };
        if !nbv.is_slice() {
            return Ok(None);
        }
        let expr =
            self.lower_bstr_slice_search_dynamic(is_starts, h_v, hbv, n_v, nbv, &mut prelude)?;
        Ok(Some(Lowered::Value(prelude, expr)))
    }

    fn lower_bstr_slice_search_const(
        &mut self,
        is_starts: bool,
        h_v: ValueId,
        hbv: ByteView,
        bytes: &[u8],
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        let nlen = bytes.len();
        if nlen == 0 {
            let h_expr = self.expr_of(h_v)?;
            if !jsast::is_droppable(&h_expr) {
                prelude.push(jsast::expr_stmt(h_expr));
            }
            return Ok(Expr::Bool(true));
        }
        let pat_str: String = bytes.iter().copied().map(char::from).collect();
        let pat = jsast::string(pat_str.clone());
        Ok(match hbv {
            ByteView::FullSlice { base } => {
                if let Some(h_bytes) = self
                    .const_byte_slice(h_v)
                    .or_else(|| base.and_then(|b| self.const_byte_slice(b.value)))
                {
                    let matched = if is_starts {
                        h_bytes.starts_with(bytes)
                    } else {
                        h_bytes.ends_with(bytes)
                    };
                    return Ok(Expr::Bool(matched));
                }
                let h = self.hold_str_val(h_v, prelude)?;
                if nlen == 1 {
                    let code = f64::from(bytes[0]);
                    let idx = if is_starts {
                        jsast::num(0)
                    } else {
                        jsast::binary(
                            jsast::BinOp::Sub,
                            jsast::member(h.clone(), "length"),
                            jsast::num(1),
                        )
                    };
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::method_call(h, "charCodeAt", vec![idx]),
                        jsast::num(code),
                    )
                } else {
                    guarded_str_affix(is_starts, h, &pat_str, None)
                }
            }
            ByteView::VarSlice { .. } => {
                let (base, off, len) = self.extract_byte_view_var_slice(hbv, h_v, prelude)?;
                if nlen == 1 {
                    let code = f64::from(bytes[0]);
                    let idx = if is_starts {
                        off
                    } else {
                        jsast::binary(
                            jsast::BinOp::Sub,
                            jsast::binary(jsast::BinOp::Add, off, len.clone()),
                            jsast::num(1),
                        )
                    };
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Gt, len, jsast::num(0)),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(base, "charCodeAt", vec![idx]),
                            jsast::num(code),
                        ),
                    )
                } else if is_starts {
                    let len_ok = jsast::binary(jsast::BinOp::Ge, len, jsast::num(nlen as f64));
                    let first_ok = jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::method_call(base.clone(), "charCodeAt", vec![off.clone()]),
                        jsast::num(f64::from(bytes[0])),
                    );
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::And, len_ok, first_ok),
                        jsast::method_call(base, "startsWith", vec![pat, off]),
                    )
                } else {
                    let end = jsast::binary(jsast::BinOp::Add, off, len.clone());
                    let last_idx = jsast::binary(jsast::BinOp::Sub, end.clone(), jsast::num(1));
                    let len_ok = jsast::binary(jsast::BinOp::Ge, len, jsast::num(nlen as f64));
                    let last_ok = jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::method_call(base.clone(), "charCodeAt", vec![last_idx]),
                        jsast::num(f64::from(bytes[nlen - 1])),
                    );
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::And, len_ok, last_ok),
                        jsast::method_call(base, "endsWith", vec![pat, end]),
                    )
                }
            }
            ByteView::ThinPtr { .. } => unreachable!(),
        })
    }

    fn lower_bstr_slice_search_dynamic(
        &mut self,
        is_starts: bool,
        h_v: ValueId,
        hbv: ByteView,
        n_v: ValueId,
        nbv: ByteView,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        Ok(match (hbv, nbv) {
            (ByteView::FullSlice { .. }, ByteView::FullSlice { .. }) => {
                let h = self.hold_str_val(h_v, prelude)?;
                let n = self.hold_str_val(n_v, prelude)?;
                let method = if is_starts { "startsWith" } else { "endsWith" };
                jsast::method_call(h, method, vec![n])
            }
            (ByteView::FullSlice { .. }, ByteView::VarSlice { .. }) => {
                let h = self.hold_str_val(h_v, prelude)?;
                let (nb, no, nl) = self.extract_byte_view_var_slice(nbv, n_v, prelude)?;
                let nsub = jsast::method_call(
                    nb,
                    "slice",
                    vec![no.clone(), jsast::binary(jsast::BinOp::Add, no, nl.clone())],
                );
                let method = if is_starts { "startsWith" } else { "endsWith" };
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, jsast::member(h.clone(), "length"), nl),
                    jsast::method_call(h, method, vec![nsub]),
                )
            }
            (ByteView::VarSlice { .. }, ByteView::FullSlice { .. }) => {
                let (hb, ho, hl) = self.extract_byte_view_var_slice(hbv, h_v, prelude)?;
                let n = self.hold_str_val(n_v, prelude)?;
                let check = if is_starts {
                    jsast::method_call(hb, "startsWith", vec![n.clone(), ho])
                } else {
                    jsast::method_call(
                        hb,
                        "endsWith",
                        vec![n.clone(), jsast::binary(jsast::BinOp::Add, ho, hl.clone())],
                    )
                };
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, hl, jsast::member(n, "length")),
                    check,
                )
            }
            (ByteView::VarSlice { .. }, ByteView::VarSlice { .. }) => {
                let (hb, ho, hl) = self.extract_byte_view_var_slice(hbv, h_v, prelude)?;
                let (nb, no, nl) = self.extract_byte_view_var_slice(nbv, n_v, prelude)?;
                let nsub = jsast::method_call(
                    nb,
                    "slice",
                    vec![no.clone(), jsast::binary(jsast::BinOp::Add, no, nl.clone())],
                );
                let check = if is_starts {
                    jsast::method_call(hb, "startsWith", vec![nsub, ho])
                } else {
                    jsast::method_call(
                        hb,
                        "endsWith",
                        vec![nsub, jsast::binary(jsast::BinOp::Add, ho, hl.clone())],
                    )
                };
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, hl, nl),
                    check,
                )
            }
            _ => unreachable!(),
        })
    }

    /// Three-way `Ordering` result expression `a < b ? Less : a === b ? Equal : Greater`.
    fn str_cmp_expr(&self, ordering_ty: TypeId, a: Expr, b: Expr) -> Option<Expr> {
        let table = self.table;
        let variant = |name: &str| -> Option<Expr> {
            let index = table
                .variants(table.peeled(ordering_ty))
                .iter()
                .position(|v| value::variant_name(self.interns, v) == name)?;
            value::enum_value(table, self.interns, ordering_ty, index as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) =
            (variant("Less"), variant("Equal"), variant("Greater"))
        else {
            return None;
        };
        Some(jsast::cond(
            jsast::binary(jsast::BinOp::Lt, a.clone(), b.clone()),
            less,
            jsast::cond(jsast::binary(jsast::BinOp::StrictEq, a, b), equal, greater),
        ))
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

    /// The `(None, (Some, field key))` variant indices of an `Option` result.
    fn option_variants(&self, result: ValueId) -> Res<Option<(u32, (u32, String))>> {
        let table = self.table;
        let peeled = table.peeled(self.ty_of(result)?);
        let variants = table.variants(peeled);
        let index = |name: &str| {
            variants
                .iter()
                .position(|variant| value::variant_name(self.interns, variant) == name)
        };
        let (Some(none), Some(some)) = (index("None"), index("Some")) else {
            return Ok(None);
        };
        let Some(key) = variants[some]
            .fields
            .first()
            .and_then(|field| value::key_name(self.interns, field.key))
        else {
            return Ok(None);
        };
        Ok(Some((none as u32, (some as u32, key))))
    }

    /// Resolves a constant `char` scalar value, following pure forwarding ops.
    fn const_char_value(&self, mut v: ValueId) -> Option<char> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::IntToInt,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.is_empty() => v = *src,
                OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }) => {
                    return char::from_u32(u32::try_from(*bits).ok()?);
                }
                _ => return None,
            }
        }
        None
    }

    /// Resolves a constant `&str` / `str` value to its original UTF-8 text.
    fn const_utf8_str(&self, mut v: ValueId) -> Option<&str> {
        for _ in 0..8 {
            let def = self.def_of(v)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PointerCoercion,
                    v: src,
                    ..
                } => v = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.is_empty() => v = *src,
                OpKind::Const(tree) => {
                    let mut cur = tree;
                    while let ConstTree::Reference(inner) = cur {
                        cur = inner;
                    }
                    let ConstTree::Str(id) = cur else {
                        return None;
                    };
                    return self.interns.str(*id);
                }
                _ => return None,
            }
        }
        None
    }

    /// Resolves a constant `&str` / `str` value to its JS string representation (`byte_string`
    /// under `js-str=bytes`, raw UTF-8 otherwise).
    fn const_str_value(&self, v: ValueId) -> Option<String> {
        let text = self.const_utf8_str(v)?;
        Some(if self.bstr_enabled() {
            crate::lower::bstr::byte_string(text)
        } else {
            text.to_owned()
        })
    }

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
        if !self.items.get(item).is_some_and(|e| e.is_core) {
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

    /// Fast ASCII `charCodeAt` guard for `s.startsWith(__rt.bstr_char(c))` /
    /// `s.endsWith(__rt.bstr_char(c))` (`charCodeAt` returns `NaN` on empty strings so `=== c` is
    /// safely `false`).
    fn lower_bstr_char_affix(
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

    /// Resolves a `&str` / `&mut str` / `&[u8]` value produced by constant `char::encode_utf8`
    /// (either a direct `encode_utf8_raw` call or an inlined 1-byte ASCII `StoreThrough` +
    /// `SliceView` / raw-pointer slice construction) directly to its raw UTF-8 bytes.
    fn const_utf8_bytes_from_encoded_str(&self, mut v: ValueId) -> Option<Vec<u8>> {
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
    fn const_utf8_from_encoded_str(&self, v: ValueId) -> Option<String> {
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
    fn try_dynamic_char_expr_at(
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
    pub(in super::super) fn try_fold_const_encoded_str_materialization(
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
    pub(in super::super) fn is_dead_encode_utf8_scratch_cell(&self, cell: CellId) -> bool {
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
    pub(super) fn try_lower_encode_utf8_raw(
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
                    self.bind_atom(b, &mut prelude),
                    self.bind_atom(o, &mut prelude),
                )
            }
            other => {
                let d = self.bind_atom(other, &mut prelude);
                (
                    self.bind_atom(ptr::slot_buf(d.clone()), &mut prelude),
                    self.bind_atom(ptr::slot_off(d), &mut prelude),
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
        let c = self.bind_atom(ch_expr, &mut prelude);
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

    /// Fast ASCII-first path for authenticated `core::str::converts::from_utf8` and
    /// `core::str::validations::run_utf8_validation`.
    ///
    /// Scans bytes with a tight `byte < 128` loop; when every byte is ASCII, returns `Ok(...)`
    /// directly without invoking `core`'s `align_offset` / `unscale_scalar` word loop. Any byte
    /// `>= 128` falls back to the original Rust function so multi-byte UTF-8 and `Utf8Error`
    /// details remain bit-identical.
    fn try_lower_str_from_utf8(
        &mut self,
        op: &Op,
        item: ItemId,
        link_name: StrId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.items.get(&item).is_some_and(|e| e.is_core) {
            return Ok(None);
        }
        let Some(sym) = self.interns.str(link_name) else {
            return Ok(None);
        };
        let is_from_utf8 = is_core_str_from_utf8_link_name(sym);
        let is_validate = !is_from_utf8 && is_core_str_run_utf8_validation_link_name(sym);
        if !is_from_utf8 && !is_validate {
            return Ok(None);
        }
        let [slice_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        let table = self.table;
        let is_byte_slice = matches!(
            table.get(table.peeled(self.ty_of(*slice_v)?)).map(|d| &d.kind),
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

        let physical = self.abi_plan().and_then(|abi| abi.call_signature(item));
        enum OkBuilder {
            SentinelStr,
            SentinelUnit,
            CanonicalStr {
                res_ty: TypeId,
                ok_variant: u32,
                ok_key: String,
            },
            CanonicalUnit {
                res_ty: TypeId,
                ok_variant: u32,
            },
        }
        let ok_builder = match physical.and_then(|s| s.result.as_ref()) {
            None => {
                let res_ty = self.ty_of(res)?;
                let variants = table.variants(table.peeled(res_ty));
                let Some(ok_idx) = variants
                    .iter()
                    .position(|v| value::variant_name(self.interns, v) == "Ok")
                else {
                    return Ok(None);
                };
                if is_from_utf8 {
                    let Some(ok_field) = variants[ok_idx].fields.first() else {
                        return Ok(None);
                    };
                    if !crate::lower::bstr::is_str_pointer(table, ok_field.ty) {
                        return Ok(None);
                    }
                    let Some(ok_key) = value::key_name(self.interns, ok_field.key) else {
                        return Ok(None);
                    };
                    OkBuilder::CanonicalStr {
                        res_ty,
                        ok_variant: ok_idx as u32,
                        ok_key,
                    }
                } else {
                    if !variants[ok_idx].fields.iter().all(|f| table.is_zst(f.ty)) {
                        return Ok(None);
                    }
                    OkBuilder::CanonicalUnit {
                        res_ty,
                        ok_variant: ok_idx as u32,
                    }
                }
            }
            Some(flat_res) => match flat_res.kind {
                FlatResultKind::Sentinel(shape) => {
                    if is_from_utf8 {
                        let Some((_, ok_ty)) = shape.ok_field else {
                            return Ok(None);
                        };
                        if !crate::lower::bstr::is_str_pointer(table, ok_ty) {
                            return Ok(None);
                        }
                        OkBuilder::SentinelStr
                    } else {
                        if shape.ok_field.is_some() {
                            return Ok(None);
                        }
                        OkBuilder::SentinelUnit
                    }
                }
                _ => return Ok(None),
            },
        };

        let param_mode = match physical.map(|s| s.params.as_slice()) {
            None | Some([]) | Some([None]) => FromUtf8ParamMode::PlainSlice,
            Some([Some(fp)]) => match fp.kind {
                FlatParamKind::Slice { zero_offset, .. } => {
                    FromUtf8ParamMode::FlatSlice { zero_offset }
                }
                FlatParamKind::ByteStr {
                    mode: ByteStrParam::Full,
                    ..
                } => FromUtf8ParamMode::ByteStrFull,
                FlatParamKind::ByteStr {
                    mode: ByteStrParam::Sub,
                    ..
                } => FromUtf8ParamMode::ByteStrSub,
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };

        let interns = self.interns;
        let build_ok = |str_expr: Option<Expr>| -> Option<Expr> {
            match &ok_builder {
                OkBuilder::SentinelStr => str_expr,
                OkBuilder::SentinelUnit => Some(jsast::undefined()),
                OkBuilder::CanonicalStr {
                    res_ty,
                    ok_variant,
                    ok_key,
                } => value::enum_value(
                    table,
                    interns,
                    *res_ty,
                    *ok_variant,
                    vec![(ok_key.clone(), str_expr?)],
                ),
                OkBuilder::CanonicalUnit { res_ty, ok_variant } => {
                    value::enum_value(table, interns, *res_ty, *ok_variant, Vec::new())
                }
            }
        };

        let callee_name = match self.call_retargets.get(&item) {
            Some(name) => name.as_str().to_owned(),
            None => self.link_name(link_name)?,
        };

        if let Some(bv) = self.byte_view(*slice_v) {
            return self.lower_from_utf8_byte_view(
                bv,
                *slice_v,
                is_from_utf8,
                param_mode,
                &callee_name,
                &build_ok,
            );
        }

        let flat_zero_off = match param_mode {
            FromUtf8ParamMode::PlainSlice => None,
            FromUtf8ParamMode::FlatSlice { zero_offset } => Some(zero_offset),
            FromUtf8ParamMode::ByteStrFull | FromUtf8ParamMode::ByteStrSub => return Ok(None),
        };
        self.lower_from_utf8_slice(
            *slice_v,
            is_from_utf8,
            flat_zero_off,
            &callee_name,
            &build_ok,
        )
    }

    fn lower_from_utf8_byte_view(
        &mut self,
        bv: ByteView,
        slice_v: ValueId,
        is_from_utf8: bool,
        param_mode: FromUtf8ParamMode,
        callee_name: &str,
        build_ok: &dyn Fn(Option<Expr>) -> Option<Expr>,
    ) -> Res<Option<Lowered>> {
        let mut prelude = Vec::new();
        match (bv, param_mode) {
            (
                ByteView::FullSlice { base },
                FromUtf8ParamMode::PlainSlice | FromUtf8ParamMode::ByteStrFull,
            ) => {
                let is_bstr_full_param = matches!(param_mode, FromUtf8ParamMode::ByteStrFull);
                let s = self.hold_str_val(slice_v, &mut prelude)?;
                let Some(ok_expr) = build_ok(is_from_utf8.then(|| s.clone())) else {
                    return Ok(None);
                };
                if base.is_some_and(|b| self.is_known_ascii(b.value)) {
                    return Ok(Some(Lowered::Value(prelude, ok_expr)));
                }
                let (bind_l, len_id) = self.temp(jsast::member(s.clone(), "length"));
                let (bind_i, i_name) = self.temp_var(jsast::num(0));
                let i_id = jsast::id(i_name.clone());
                prelude.push(bind_l);
                prelude.push(bind_i);
                let cond = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Lt, i_id.clone(), len_id.clone()),
                    jsast::binary(
                        jsast::BinOp::Lt,
                        jsast::method_call(s.clone(), "charCodeAt", vec![i_id.clone()]),
                        jsast::num(128.0),
                    ),
                );
                prelude.push(jsast::while_(
                    cond,
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(i_name),
                        jsast::binary(jsast::BinOp::Add, i_id.clone(), jsast::num(1)),
                    )],
                ));
                let fb_arg = if is_bstr_full_param {
                    s
                } else {
                    shim_call(ShimHelper::BstrBytes, vec![s])
                };
                let fallback = jsast::call(jsast::id(callee_name), vec![fb_arg]);
                Ok(Some(Lowered::Value(
                    prelude,
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, i_id, len_id),
                        ok_expr,
                        fallback,
                    ),
                )))
            }
            (ByteView::VarSlice { base }, FromUtf8ParamMode::ByteStrSub) => {
                let (base_expr, off, len) =
                    self.extract_byte_view_var_slice(bv, slice_v, &mut prelude)?;
                let ok_str = is_from_utf8.then(|| {
                    let end = jsast::binary(jsast::BinOp::Add, off.clone(), len.clone());
                    jsast::method_call(base_expr.clone(), "slice", vec![off.clone(), end])
                });
                let Some(ok_expr) = build_ok(ok_str) else {
                    return Ok(None);
                };
                if base.is_some_and(|b| self.is_known_ascii(b.value)) {
                    return Ok(Some(Lowered::Value(prelude, ok_expr)));
                }
                let base = base_expr;
                let (bind_i, i_name) = self.temp_var(jsast::num(0));
                let i_id = jsast::id(i_name.clone());
                prelude.push(bind_i);
                let idx = if matches!(off, Expr::Num(v) if v == 0.0) {
                    i_id.clone()
                } else {
                    jsast::binary(jsast::BinOp::Add, off.clone(), i_id.clone())
                };
                let cond = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Lt, i_id.clone(), len.clone()),
                    jsast::binary(
                        jsast::BinOp::Lt,
                        jsast::method_call(base.clone(), "charCodeAt", vec![idx]),
                        jsast::num(128.0),
                    ),
                );
                prelude.push(jsast::while_(
                    cond,
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(i_name),
                        jsast::binary(jsast::BinOp::Add, i_id.clone(), jsast::num(1)),
                    )],
                ));
                let fallback = jsast::call(jsast::id(callee_name), vec![base, off, len.clone()]);
                Ok(Some(Lowered::Value(
                    prelude,
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, i_id, len),
                        ok_expr,
                        fallback,
                    ),
                )))
            }
            _ => Ok(None),
        }
    }

    fn lower_from_utf8_slice(
        &mut self,
        slice_v: ValueId,
        is_from_utf8: bool,
        flat_zero_off: Option<bool>,
        callee_name: &str,
        build_ok: &dyn Fn(Option<Expr>) -> Option<Expr>,
    ) -> Res<Option<Lowered>> {
        let mut prelude = Vec::new();
        let slice_expr = self.expr_of(slice_v)?;
        let (buf, off, len, plain_arg) = match slice_expr {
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
                let (Some(b), Some(o), Some(l)) = (b_opt, o_opt, l_opt) else {
                    return Ok(None);
                };
                let buf = self.bind_atom(b, &mut prelude);
                let off = self.bind_atom(o, &mut prelude);
                let len = self.bind_atom(l, &mut prelude);
                let rebuilt = ptr::fat_slice(buf.clone(), off.clone(), len.clone());
                (buf, off, len, rebuilt)
            }
            other => {
                let s = self.bind_atom(other, &mut prelude);
                let buf = self.bind_atom(ptr::slot_buf(s.clone()), &mut prelude);
                let off = self.bind_atom(ptr::slot_off(s.clone()), &mut prelude);
                let len = self.bind_atom(ptr::slot_len(s.clone()), &mut prelude);
                (buf, off, len, s)
            }
        };
        let fallback_args = match flat_zero_off {
            None => vec![plain_arg],
            Some(true) => vec![buf.clone(), len.clone()],
            Some(false) => vec![buf.clone(), off.clone(), len.clone()],
        };
        let (bind_i, i_name) = self.temp_var(jsast::num(0));
        let i_id = jsast::id(i_name.clone());
        prelude.push(bind_i);
        let idx = if matches!(off, Expr::Num(v) if v == 0.0) {
            i_id.clone()
        } else {
            jsast::binary(jsast::BinOp::Add, off.clone(), i_id.clone())
        };
        let cond = jsast::binary(
            jsast::BinOp::And,
            jsast::binary(jsast::BinOp::Lt, i_id.clone(), len.clone()),
            jsast::binary(
                jsast::BinOp::Lt,
                jsast::index(buf.clone(), idx),
                jsast::num(128.0),
            ),
        );
        prelude.push(jsast::while_(
            cond,
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(i_name),
                jsast::binary(jsast::BinOp::Add, i_id.clone(), jsast::num(1)),
            )],
        ));
        let ok_str =
            is_from_utf8.then(|| shim_call(ShimHelper::BstrOf, vec![buf, off, len.clone()]));
        let Some(ok_expr) = build_ok(ok_str) else {
            return Ok(None);
        };
        let fallback = jsast::call(jsast::id(callee_name), fallback_args);
        Ok(Some(Lowered::Value(
            prelude,
            jsast::cond(
                jsast::binary(jsast::BinOp::StrictEq, i_id, len),
                ok_expr,
                fallback,
            ),
        )))
    }
}

/// Emits a 1-code-unit guarded `startsWith` / `endsWith` check for a multi-unit literal `lit`
/// against an atomic string expression `s` (optionally at `pos`/`end`), allowing V8 to reject
/// non-matching inputs with one inline `charCodeAt` comparison instead of entering `startsWith` /
/// `endsWith`.
fn guarded_str_affix(is_starts: bool, s: Expr, lit: &str, pos: Option<Expr>) -> Expr {
    let pat = jsast::string(lit.to_owned());
    if is_starts {
        let first = f64::from(lit.encode_utf16().next().expect("non-empty literal"));
        let idx = pos.clone().unwrap_or_else(|| jsast::num(0));
        let args = match pos {
            Some(p) => vec![pat, p],
            None => vec![pat],
        };
        jsast::binary(
            jsast::BinOp::And,
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::method_call(s.clone(), "charCodeAt", vec![idx]),
                jsast::num(first),
            ),
            jsast::method_call(s, "startsWith", args),
        )
    } else {
        let last = f64::from(lit.encode_utf16().last().expect("non-empty literal"));
        let idx = match &pos {
            Some(end) => jsast::binary(jsast::BinOp::Sub, end.clone(), jsast::num(1)),
            None => jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(s.clone(), "length"),
                jsast::num(1),
            ),
        };
        let args = match pos {
            Some(end) => vec![pat, end],
            None => vec![pat],
        };
        jsast::binary(
            jsast::BinOp::And,
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::method_call(s.clone(), "charCodeAt", vec![idx]),
                jsast::num(last),
            ),
            jsast::method_call(s, "endsWith", args),
        )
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

fn has_16_hex_hash(s: &str) -> bool {
    if s.len() < 16 || !s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let tail = &s[16..];
    tail.is_empty()
        || tail == "$fstr"
        || tail
            .strip_prefix("$n")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Extracts `c` from `__rt.bstr_char(c)`.
fn match_bstr_char_arg(expr: &Expr) -> Option<Expr> {
    let Expr::Call(callee, args) = expr else {
        return None;
    };
    if match_shim_member(callee) != Some(ShimHelper::BstrChar) {
        return None;
    }
    match args.as_slice() {
        [jsast::ArgOrElem::Value(arg)] => Some(arg.clone()),
        _ => None,
    }
}

fn is_core_encode_utf8_raw_link_name(name: &str) -> bool {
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

fn is_core_str_from_utf8_link_name(name: &str) -> bool {
    name.strip_prefix("core$str$converts$from_utf8$h")
        .is_some_and(has_16_hex_hash)
}

fn is_core_str_run_utf8_validation_link_name(name: &str) -> bool {
    name.strip_prefix("core$str$validations$run_utf8_validation$h")
        .is_some_and(has_16_hex_hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, CellDef, Func, RBlock, RBlockId, RCallee, RTerm, ValueDef,
    };
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, DefinitionId, FnBody, Signature,
    };
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        VariantDescriptor,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{LinkOpts, OptimizerConfig, Opts, Profile};

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn mk_op(result: Option<ValueId>, kind: OpKind) -> Op {
        Op {
            result,
            kind,
            origin: OriginId(0),
        }
    }

    fn mk_item(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash,
            },
            instantiation: 1,
        }
    }

    fn mk_entry(name: &str, params: usize, is_core: bool) -> host::ItemEntry {
        host::ItemEntry {
            name: name.to_owned(),
            params: Some(params),
            result: None,
            arguments: Vec::new(),
            caller_location: false,
            caller_location_def: None,
            is_core,
            is_zst_closure_receiver: false,
            standard: None,
        }
    }

    fn lower_test_func(interns: &Interns, func: &Func, items: &host::ItemIndex) -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
        let js_name = JsName::new("test_fn".to_owned());
        let opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..LinkOpts::default()
        });
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: &body,
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::CostTrial { abi: None },
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: None,
            nested_clone: NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::from_opts(&opts),
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(func),
            )
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func(&input, &verified)
                .expect("lower")
                .decl,
        )
    }

    #[test]
    fn link_name_auth_accepts_core_and_rejects_spoofs() {
        assert!(is_core_encode_utf8_raw_link_name(
            "core$char$methods$encode_utf8_raw$h0123456789abcdef"
        ));
        assert!(is_core_encode_utf8_raw_link_name(
            "core$char$methods$encode_utf8_raw_unchecked$hfedcba9876543210"
        ));
        assert!(is_core_encode_utf8_raw_link_name(
            "core$char$methods$impl_encode_utf8$h0123456789abcdef"
        ));
        assert!(is_core_encode_utf8_raw_link_name(
            "core$char$methods$impl_0_encode_utf8$h0123456789abcdef$n1"
        ));
        assert!(!is_core_encode_utf8_raw_link_name(
            "core$char$methods$impl_0encode_utf8$h0123456789abcdef"
        ));
        assert!(!is_core_encode_utf8_raw_link_name(
            "user$char$methods$encode_utf8_raw$h0123456789abcdef"
        ));
        assert!(!is_core_encode_utf8_raw_link_name(
            "core$char$methods$encode_utf8_raw$h1234"
        ));
        assert!(is_core_str_from_utf8_link_name(
            "core$str$converts$from_utf8$h0123456789abcdef"
        ));
        assert!(!is_core_str_from_utf8_link_name(
            "mycrate$str$converts$from_utf8$h0123456789abcdef"
        ));
        assert!(is_core_str_run_utf8_validation_link_name(
            "core$str$validations$run_utf8_validation$h0123456789abcdef"
        ));
    }

    #[test]
    fn folds_const_encode_utf8_raw_ends_with_and_elides_dead_scratch_array() {
        let mut interns = Interns::new();
        let enc_sym = interns.intern_str("core$char$methods$encode_utf8_raw$h0123456789abcdef");
        let ew_sym = interns.intern_str("core$str$bstr_ends_with$h0123456789abcdef");

        let bool_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let char_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let arr4_ty = TypeId(6);
        let mut_arr4_ty = TypeId(7);
        let slice_u8_ty = TypeId(8);
        let mut_slice_u8_ty = TypeId(9);

        interns.types.insert(mk_desc(1, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Char, 4, false));
        let mut str_desc = mk_desc(4, TypeKind::Str, 0, false);
        str_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(str_desc);
        let mut ref_str_desc = mk_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_str_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ref_str_desc);
        interns.types.insert(mk_desc(
            6,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
            true,
        ));
        let mut mut_arr4_desc = mk_desc(
            7,
            TypeKind::Reference {
                pointee: arr4_ty,
                mutable: true,
            },
            4,
            false,
        );
        mut_arr4_desc.js.pointer_form = Some(PointerForm::Thin);
        interns.types.insert(mut_arr4_desc);
        let mut slice_u8_desc = mk_desc(8, TypeKind::Slice(u8_ty), 0, false);
        slice_u8_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(slice_u8_desc);
        let mut mut_slice_desc = mk_desc(
            9,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
            false,
        );
        mut_slice_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(mut_slice_desc);

        let v = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let cell = CellId(0);
        let enc_item = mk_item(1);
        let ew_item = mk_item(2);
        let func = Func {
            item: mk_item(10),
            sig: Signature {
                arguments: vec![ref_str_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: arr4_ty,
                boxed: false,
                origin: OriginId(0),
            }]),
            values: IndexVec::from(vec![
                v(ref_str_ty),      // v0: s: &str
                v(arr4_ty),         // v1: [0u8; 4]
                v(char_ty),         // v2: '\n'
                v(mut_arr4_ty),     // v3: &mut buf
                v(mut_slice_u8_ty), // v4: &mut [u8]
                v(mut_slice_u8_ty), // v5: encode_utf8_raw('\n', v4)
                v(ref_str_ty),      // v6: transmute to &str
                v(bool_ty),         // v7: s.ends_with(v6)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(cell)),
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Const(ConstTree::Slice(vec![
                            ConstTree::Scalar {
                                bits: 0,
                                bytes: 1
                            };
                            4
                        ])),
                    ),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell,
                            v: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Const(ConstTree::Scalar { bits: 10, bytes: 4 }),
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: mut_arr4_ty,
                            to: mut_slice_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: enc_item,
                                link_name: enc_sym,
                            },
                            args: vec![ValueId(2), ValueId(4)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(5),
                            from: mut_slice_u8_ty,
                            to: ref_str_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ew_item,
                                link_name: ew_sym,
                            },
                            args: vec![ValueId(0), ValueId(6)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        };

        let mut items = host::ItemIndex::new();
        items.insert(
            enc_item,
            mk_entry(
                "core$char$methods$encode_utf8_raw$h0123456789abcdef",
                2,
                true,
            ),
        );
        let js = lower_test_func(&interns, &func, &items);
        assert!(
            js.contains("charCodeAt(") && js.contains("=== 10"),
            "expected charCodeAt(len - 1) === 10:\n{js}"
        );
        assert!(
            !js.contains("encode_utf8_raw")
                && !js.contains("new Array(4)")
                && !js.contains("bstr_of"),
            "expected scratch array, encode_utf8_raw call, and bstr_of to be eliminated:\n{js}"
        );
    }

    #[test]
    fn from_utf8_emits_ascii_fast_path_for_core_and_rejects_spoof() {
        let mut interns = Interns::new();
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        let f0_name = interns.intern_str("_0");
        let core_sym = interns.intern_str("core$str$converts$from_utf8$h0123456789abcdef");

        let u8_ty = TypeId(1);
        let slice_u8_ty = TypeId(2);
        let ref_slice_u8_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let err_ty = TypeId(6);
        let res_ty = TypeId(7);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        let mut slice_desc = mk_desc(2, TypeKind::Slice(u8_ty), 0, false);
        slice_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(slice_desc);
        let mut ref_slice_desc = mk_desc(
            3,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_slice_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ref_slice_desc);
        let mut str_desc = mk_desc(4, TypeKind::Str, 0, false);
        str_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(str_desc);
        let mut ref_str_desc = mk_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_str_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ref_str_desc);
        interns.types.insert(mk_desc(6, TypeKind::Bool, 1, false));
        let mut res_desc = mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: ok_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: ref_str_ty,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: err_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: err_ty,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            16,
            false,
        );
        res_desc.js.enum_repr =
            Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_desc);

        let from_utf8_item = mk_item(3);
        let func = Func {
            item: mk_item(20),
            sig: Signature {
                arguments: vec![ref_slice_u8_ty],
                result: res_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ref_slice_u8_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: res_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![mk_op(
                    Some(ValueId(1)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: from_utf8_item,
                            link_name: core_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                )],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };

        // Core authenticated: emits ASCII fast-path loop + bstr_of + fallback.
        let mut items_core = host::ItemIndex::new();
        items_core.insert(
            from_utf8_item,
            mk_entry("core$str$converts$from_utf8$h0123456789abcdef", 1, true),
        );
        let js_core = lower_test_func(&interns, &func, &items_core);
        assert!(
            js_core.contains("< 128")
                && js_core.contains("__rt.bstr_of(")
                && js_core.contains("core$str$converts$from_utf8$h0123456789abcdef("),
            "expected ASCII fast-path + bstr_of + fallback:\n{js_core}"
        );

        // Non-core spoof: must NOT emit ASCII fast-path.
        let mut items_user = host::ItemIndex::new();
        items_user.insert(
            from_utf8_item,
            mk_entry("core$str$converts$from_utf8$h0123456789abcdef", 1, false),
        );
        let js_user = lower_test_func(&interns, &func, &items_user);
        assert!(
            !js_user.contains("< 128") && !js_user.contains("__rt.bstr_of("),
            "non-core spoof must not get from_utf8 fast path:\n{js_user}"
        );
    }

    #[test]
    fn guarded_starts_with_and_ends_with_emit_first_last_charcode_check() {
        let sw = guarded_str_affix(true, jsast::id("s"), "mailto:", None);
        assert_eq!(
            jsast::expr_to_string(&sw),
            "s.charCodeAt(0) === 109 && s.startsWith(\"mailto:\")"
        );
        let ew = guarded_str_affix(false, jsast::id("s"), "</p>\n", None);
        assert_eq!(
            jsast::expr_to_string(&ew),
            "s.charCodeAt(s.length - 1) === 10 && s.endsWith(\"</p>\\n\")"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture for RawView encode_utf8_raw folding and StrSliceUnchecked"
    )]
    fn v7_track_7a_encode_utf8_raw_view_folding_and_unchecked_bstr_sub() {
        use mires_jir_ssa::repr::{OpKind, Proj, Root};
        use rcgjs_object::jir::semantic::{CallSemantic, CastKind, ConstTree, StandardOperation};

        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let arr4_u8_ty = TypeId(2);
        let slice_u8_ty = TypeId(3);
        let ref_slice_u8_ty = TypeId(4);
        let raw_arr4_ty = TypeId(5);
        let raw_slice_u8_ty = TypeId(6);
        let char_ty = TypeId(7);
        let str_ty = TypeId(8);
        let ref_str_ty = TypeId(9);
        let bool_ty = TypeId(10);
        let usize_ty = TypeId(11);
        let mut_ref_str_ty = TypeId(12);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
            true,
        ));
        let mut slice_desc = mk_desc(3, TypeKind::Slice(u8_ty), 0, false);
        slice_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(slice_desc);
        let mut ref_slice_desc = mk_desc(
            4,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
            false,
        );
        ref_slice_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ref_slice_desc);
        interns.types.insert(mk_desc(
            5,
            TypeKind::RawPointer {
                pointee: arr4_u8_ty,
                mutable: true,
            },
            4,
            false,
        ));
        let mut raw_slice_desc = mk_desc(
            6,
            TypeKind::RawPointer {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
            false,
        );
        raw_slice_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(raw_slice_desc);
        interns.types.insert(mk_desc(7, TypeKind::Char, 4, false));
        let mut str_desc = mk_desc(8, TypeKind::Str, 0, false);
        str_desc.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(str_desc);
        let mut ref_str_desc = mk_desc(
            9,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        ref_str_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(ref_str_desc);
        let mut mut_ref_str_desc = mk_desc(
            12,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: true,
            },
            8,
            false,
        );
        mut_ref_str_desc.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(mut_ref_str_desc);
        interns.types.insert(mk_desc(10, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            11,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));

        let encode_sym = interns.intern_str("core$char$methods$encode_utf8_raw$h0123456789abcdef");
        let ends_sym = interns.intern_str("core$slice$ends_with$h0123456789abcdef");
        let sub_sym = interns.intern_str("core$str$get_unchecked$h0123456789abcdef");
        let encode_item = mk_item(101);
        let ends_item = mk_item(102);
        let sub_item = mk_item(103);

        // Build:
        // v0: &str param
        // v1 = Const(0u8), v2 = Repeat(v1, 4) [SSA scratch], v3 = RawView(Value(v2), []) -> *mut [u8; 4]
        // v4 = Cast(PointerCoercion, v3 -> *mut [u8]), v5 = BorrowView(Value(v4), [Deref]) -> &mut/[u8]
        // v6 = Const('\n'), v7 = encode_utf8_raw(v6, v5) -> &str
        // v8 = RawView(Value(v7), [Deref]), v9 = Cast(PtrToPtr, v8 -> *const [u8]), v10 = BorrowView(Value(v9), [Deref]) -> &[u8]
        // v11 = Cast(Transmute, v0 -> &[u8]) (str::as_bytes)
        // v12 = slice::ends_with(v11, v10) -> bool
        let mut values = Vec::new();
        let mut push_val = |ty: TypeId| {
            let id = ValueId(values.len() as u32);
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            id
        };
        let v0 = push_val(ref_str_ty);
        let v1 = push_val(u8_ty);
        let v2 = push_val(arr4_u8_ty);
        let v3 = push_val(raw_arr4_ty);
        let v4 = push_val(ref_slice_u8_ty);
        let v5 = push_val(ref_slice_u8_ty);
        let v6 = push_val(char_ty);
        let v7 = push_val(mut_ref_str_ty);
        let v8 = push_val(raw_slice_u8_ty);
        let v9 = push_val(raw_slice_u8_ty);
        let v10 = push_val(ref_str_ty);
        let v11 = push_val(bool_ty);

        let func = Func {
            item: mk_item(200),
            sig: Signature {
                arguments: vec![ref_str_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v0],
                plain_ops: vec![
                    mk_op(
                        Some(v1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    mk_op(Some(v2), OpKind::Repeat { v: v1, count: 4 }),
                    mk_op(
                        Some(v3),
                        OpKind::BorrowView {
                            root: Root::Value(v2),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(v4),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: v3,
                            from: raw_arr4_ty,
                            to: ref_slice_u8_ty,
                        },
                    ),
                    mk_op(Some(v5), OpKind::Copy(v4)),
                    mk_op(
                        Some(v6),
                        OpKind::Const(ConstTree::Scalar { bits: 10, bytes: 4 }),
                    ),
                    mk_op(
                        Some(v7),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: encode_item,
                                link_name: encode_sym,
                            },
                            args: vec![v6, v5],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(v8),
                        OpKind::RawView {
                            root: Root::Value(v7),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(v9),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: v8,
                            from: raw_slice_u8_ty,
                            to: raw_slice_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(v10),
                        OpKind::BorrowView {
                            root: Root::Value(v9),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(v11),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ends_item,
                                link_name: ends_sym,
                            },
                            args: vec![v0, v10],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                        },
                    ),
                ],
                term: RTerm::Return(Some(v11)),
            }]),
        };

        let lower_bstr_func = |f: &Func, items: &host::ItemIndex| -> String {
            let body = Body::Function(FnBody {
                item: f.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: f.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
            let js_name = JsName::new("test_fn".to_owned());
            let opts = Opts::from_link(LinkOpts {
                optimizer: OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                str_repr: crate::opts::StrRepr::Bytes,
                ..LinkOpts::default()
            });
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                phase: crate::lower::LoweringPhase::CostTrial { abi: None },
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::from_opts(&opts),
                track_panic_unwind: false,
            };
            let verified = f
                .clone()
                .into_verified_carriers::<crate::jir::repr::AnyStage>(
                    input.table,
                    crate::opt::observed_carriers(f),
                )
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let mut items = host::ItemIndex::new();
        items.insert(
            encode_item,
            mk_entry(
                "core$char$methods$encode_utf8_raw$h0123456789abcdef",
                2,
                true,
            ),
        );
        items.insert(
            ends_item,
            mk_entry("core$slice$ends_with$h0123456789abcdef", 2, true),
        );
        let js = lower_bstr_func(&func, &items);
        assert!(
            !js.contains("encode_utf8_raw")
                && !js.contains("__rt.bstr_of(")
                && js.contains("charCodeAt("),
            "expected encode_utf8_raw through RawView to fold to charCodeAt:\n{js}"
        );

        // Verify StrSliceUnchecked emits `__rt.bstr_sub(s, start, end)` under optimized bstr.
        let sub_func = Func {
            item: mk_item(201),
            sig: Signature {
                arguments: vec![ref_str_ty, usize_ty, usize_ty],
                result: ref_str_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ref_str_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ref_str_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![mk_op(
                    Some(ValueId(3)),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sub_item,
                            link_name: sub_sym,
                        },
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                    },
                )],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };
        let sub_js = lower_bstr_func(&sub_func, &items);
        assert!(
            sub_js.contains("__rt.bstr_sub("),
            "StrSliceUnchecked under optimized bstr should emit __rt.bstr_sub:\n{sub_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-block JIR fixture for cross-block inlined encode_utf8 slice view folding"
    )]
    fn v7_track_7a_cross_block_inlined_encode_utf8_slice_view_folds() {
        let mut interns = Interns::new();
        let (u8_ty, arr4_ty, slice_u8_ty, mut_slice_ty) =
            (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
        let (mut_arr4_ty, raw_mut_slice_ty, raw_mut_u8_ty) = (TypeId(5), TypeId(6), TypeId(7));
        let (str_ty, ref_str_ty, mut_str_ty, bool_ty, usize_ty) =
            (TypeId(8), TypeId(9), TypeId(10), TypeId(11), TypeId(12));
        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
            true,
        ));
        let mut sd = mk_desc(3, TypeKind::Slice(u8_ty), 0, false);
        sd.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(sd);
        let mut msd = mk_desc(
            4,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
            false,
        );
        msd.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(msd);
        let mut mad = mk_desc(
            5,
            TypeKind::Reference {
                pointee: arr4_ty,
                mutable: true,
            },
            4,
            false,
        );
        mad.js.pointer_form = Some(PointerForm::Thin);
        interns.types.insert(mad);
        let mut rmsd = mk_desc(
            6,
            TypeKind::RawPointer {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
            false,
        );
        rmsd.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(rmsd);
        let mut rmud = mk_desc(
            7,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
            false,
        );
        rmud.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(rmud);
        let mut strd = mk_desc(8, TypeKind::Str, 0, false);
        strd.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        interns.types.insert(strd);
        let mut rsd = mk_desc(
            9,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        );
        rsd.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(rsd);
        let mut mutsd = mk_desc(
            10,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: true,
            },
            8,
            false,
        );
        mutsd.js.pointer_form = Some(PointerForm::FatSlice);
        interns.types.insert(mutsd);
        interns.types.insert(mk_desc(11, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));

        let ends_item = mk_item(31);
        let ends_sym = interns.intern_str("core$str$ends_with_bstr$h0123456789abcdef");
        let assume_sym = interns.intern_str("assume");
        let v = |ty| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let func = Func {
            item: mk_item(300),
            sig: Signature {
                arguments: vec![ref_str_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: bool_ty,
                boxed: false,
                origin: OriginId(0),
            }]),
            values: IndexVec::from(vec![
                v(ref_str_ty),
                v(u8_ty),
                v(arr4_ty),
                v(mut_arr4_ty),
                v(mut_slice_ty),
                v(raw_mut_slice_ty),
                v(raw_mut_u8_ty),
                v(u8_ty),
                v(bool_ty),
                v(raw_mut_slice_ty),
                v(raw_mut_u8_ty),
                v(usize_ty),
                v(raw_mut_slice_ty),
                v(mut_str_ty),
                v(ref_str_ty),
                v(ref_str_ty),
                v(bool_ty),
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        mk_op(None, OpKind::CellAlloc(CellId(0))),
                        mk_op(
                            Some(ValueId(1)),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                        ),
                        mk_op(
                            Some(ValueId(2)),
                            OpKind::Repeat {
                                v: ValueId(1),
                                count: 4,
                            },
                        ),
                        mk_op(
                            Some(ValueId(3)),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(2)),
                                path: vec![],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            Some(ValueId(4)),
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v: ValueId(3),
                                from: mut_arr4_ty,
                                to: mut_slice_ty,
                            },
                        ),
                        mk_op(
                            Some(ValueId(5)),
                            OpKind::RawView {
                                root: Root::Value(ValueId(4)),
                                path: vec![Proj::Deref],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            Some(ValueId(6)),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(5),
                                from: raw_mut_slice_ty,
                                to: raw_mut_u8_ty,
                            },
                        ),
                        mk_op(
                            Some(ValueId(7)),
                            OpKind::Const(ConstTree::Scalar { bits: 10, bytes: 1 }),
                        ),
                        mk_op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(6),
                                v: ValueId(7),
                            },
                        ),
                    ],
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(1))),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![
                        mk_op(
                            Some(ValueId(8)),
                            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                        ),
                        mk_op(
                            None,
                            OpKind::Intrinsic {
                                name: assume_sym,
                                types: vec![],
                                args: vec![ValueId(8)],
                                fallback: None,
                                track_caller: CallerLocation::None,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::Drop {
                                root: Root::Cell(CellId(0)),
                                path: vec![],
                                glue: DropGlue::None,
                            },
                        ),
                        mk_op(
                            Some(ValueId(9)),
                            OpKind::RawView {
                                root: Root::Value(ValueId(4)),
                                path: vec![Proj::Deref],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            Some(ValueId(10)),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(9),
                                from: raw_mut_slice_ty,
                                to: raw_mut_u8_ty,
                            },
                        ),
                        mk_op(
                            Some(ValueId(11)),
                            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                        ),
                        mk_op(
                            Some(ValueId(12)),
                            OpKind::SliceView {
                                ptr: ValueId(10),
                                len: ValueId(11),
                            },
                        ),
                        mk_op(
                            Some(ValueId(13)),
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: ValueId(12),
                                from: raw_mut_slice_ty,
                                to: mut_str_ty,
                            },
                        ),
                        mk_op(
                            Some(ValueId(14)),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(13)),
                                path: vec![Proj::Deref],
                                mutable: false,
                            },
                        ),
                    ],
                    term: RTerm::Goto(BlockTarget::new(RBlockId(2), vec![ValueId(14)])),
                },
                RBlock {
                    params: vec![ValueId(15)],
                    plain_ops: vec![mk_op(
                        Some(ValueId(16)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ends_item,
                                link_name: ends_sym,
                            },
                            args: vec![ValueId(0), ValueId(15)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::BstrEndsWith),
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(16))),
                },
            ]),
        };
        let js = lower_test_func(&interns, &func, &host::ItemIndex::new());
        assert!(
            !js.contains(".endsWith(") && !js.contains("__rt.sfp(") && js.contains("charCodeAt("),
            "expected cross-block inlined encode_utf8 + single-pred block param to fold to charCodeAt:\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture testing constant char::encode_utf8 folding for opaque &str calls and mutation guard"
    )]
    fn folds_const_encode_utf8_immutable_str_reborrow_to_literal_for_opaque_call() {
        use rcgjs_object::jir::types::IntWidth;

        let mut interns = Interns::new();
        let enc_sym = interns.intern_str("core$char$methods$encode_utf8$h0123456789abcdef");
        let sink_sym = interns.intern_str("user$sink$h0123456789abcdef");
        let mut_sym = interns.intern_str("user$mutate$h0123456789abcdef");

        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let char_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let mut_str_ty = TypeId(6);
        let arr4_ty = TypeId(7);
        let mut_arr4_ty = TypeId(8);
        let slice_u8_ty = TypeId(9);
        let mut_slice_u8_ty = TypeId(10);

        let ins = |interns: &mut Interns, id: TypeId, kind: TypeKind, bytes: u64| {
            let is_indirect = matches!(kind, TypeKind::Array { .. });
            let mut d = mk_desc(id.0, kind, bytes, is_indirect);
            if is_indirect {
                d.js.needs_clone = true;
            }
            if matches!(
                d.kind,
                TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }
            ) {
                d.js.byte_element = true;
            }
            if matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                } if pointee == str_ty || pointee == slice_u8_ty
            ) {
                d.js.pointer_form = Some(PointerForm::FatSlice);
            } else if matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if pointee == str_ty
            ) || matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                } if pointee == arr4_ty
            ) {
                d.js.pointer_form = Some(PointerForm::Thin);
            }
            interns.types.insert(d);
        };
        ins(&mut interns, unit_ty, TypeKind::Tuple(Vec::new()), 0);
        ins(
            &mut interns,
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        ins(&mut interns, char_ty, TypeKind::Char, 4);
        ins(&mut interns, str_ty, TypeKind::Str, 0);
        ins(
            &mut interns,
            ref_str_ty,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
        );
        ins(
            &mut interns,
            mut_str_ty,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: true,
            },
            8,
        );
        ins(
            &mut interns,
            arr4_ty,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        ins(
            &mut interns,
            mut_arr4_ty,
            TypeKind::Reference {
                pointee: arr4_ty,
                mutable: true,
            },
            4,
        );
        ins(&mut interns, slice_u8_ty, TypeKind::Slice(u8_ty), 0);
        ins(
            &mut interns,
            mut_slice_u8_ty,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
        );

        let enc_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            instantiation: 0,
        };
        let sink_item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 12,
            },
            instantiation: 0,
        };
        let mut_item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 13,
            },
            instantiation: 0,
        };

        let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            origin: OriginId(0),
            kind,
        };
        let v = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };

        // Case 1: `let mut buf = [0u8; 4]; let m = '/'.encode_utf8(&mut buf); sink(&*m)` -> `sink("/")`.
        let func_ok = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::from(vec![CellDef {
                ty: arr4_ty,
                origin: OriginId(0),
                boxed: false,
            }]),
            values: IndexVec::from(vec![
                v(u8_ty),           // 0: 0u8
                v(arr4_ty),         // 1: [0u8; 4]
                v(char_ty),         // 2: '/'
                v(mut_arr4_ty),     // 3: &mut buf
                v(mut_slice_u8_ty), // 4: &mut buf[..]
                v(mut_str_ty),      // 5: encode_utf8('/', &mut buf)
                v(ref_str_ty),      // 6: &*v5
                v(unit_ty),         // 7: sink(v6)
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        Some(ValueId(0)),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                    ),
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Repeat {
                            v: ValueId(0),
                            count: 4,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(b'/'),
                            bytes: 4,
                        }),
                    ),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: mut_arr4_ty,
                            to: mut_slice_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(ValueId(5)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: enc_item,
                                link_name: enc_sym,
                            },
                            args: vec![ValueId(2), ValueId(4)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Deref],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(ValueId(7)),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: sink_item,
                                link_name: sink_sym,
                            },
                            args: vec![ValueId(6)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        let mut items = host::ItemIndex::new();
        items.insert(
            enc_item,
            mk_entry("core$char$methods$encode_utf8$h0123456789abcdef", 2, true),
        );
        items.insert(sink_item, mk_entry("user$sink$h0123456789abcdef", 1, false));
        items.insert(
            mut_item,
            mk_entry("user$mutate$h0123456789abcdef", 1, false),
        );

        let js_ok = lower_test_func(&interns, &func_ok, &items);
        assert!(
            js_ok.contains("\"/\"")
                && !js_ok.contains("encode_utf8")
                && !js_ok.contains("new Array(4)")
                && !js_ok.contains("bytes_str")
                && !js_ok.contains("bstr_of"),
            "expected dead scratch + encode_utf8 + bytes_str/bstr_of to fold directly to \"/\":\n{js_ok}"
        );

        // Case 2 (negative): mutating `v5` before `&*v5` MUST NOT fold to `"/"`.
        let mut func_mut = func_ok;
        func_mut.values.push(v(unit_ty)); // ValueId(8)
        func_mut.blocks[RBlockId(0)].plain_ops.insert(
            8,
            mk_op(
                Some(ValueId(8)),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mut_item,
                        link_name: mut_sym,
                    },
                    args: vec![ValueId(5)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        );
        let js_mut = lower_test_func(&interns, &func_mut, &items);
        assert!(
            !js_mut.contains("user$sink$h0123456789abcdef(\"/\")")
                && (js_mut.contains("bytes_str") || js_mut.contains("bstr_of")),
            "mutated encode_utf8 result MUST NOT fold to constant string literal:\n{js_mut}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture verifying #[track_caller] const char::encode_utf8 folding and too-small buffer fail-closed guard"
    )]
    fn folds_tracked_const_encode_utf8_and_fails_closed_when_buffer_too_small() {
        use rcgjs_object::jir::types::IntWidth;
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let arr4_ty = TypeId(2);
        let mut_arr4_ty = TypeId(3);
        let slice_u8_ty = TypeId(4);
        let mut_slice_u8_ty = TypeId(5);
        let str_ty = TypeId(6);
        let mut_str_ty = TypeId(7);
        let ref_str_ty = TypeId(8);
        let char_ty = TypeId(9);
        let unit_ty = TypeId(10);
        let arr2_ty = TypeId(11);
        let mut_arr2_ty = TypeId(12);

        let enc_sym = interns.intern_str("core$char$methods$encode_utf8$h0123456789abcdef");
        let sink_sym = interns.intern_str("user$sink$h0123456789abcdef");
        let src_file = interns.intern_str("src/url.rs");
        let site_fact = interns.intern_source_fact(rcgjs_object::jir::origin::SourceFact {
            file: src_file,
            line: 42,
            col: 13,
        });

        let ins = |interns: &mut Interns, id: TypeId, kind: TypeKind, bytes: u64| {
            let is_indirect = matches!(kind, TypeKind::Array { .. });
            let mut d = mk_desc(id.0, kind, bytes, is_indirect);
            if is_indirect {
                d.js.needs_clone = true;
            }
            if matches!(
                d.kind,
                TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }
            ) {
                d.js.byte_element = true;
            }
            if matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                } if pointee == str_ty || pointee == slice_u8_ty
            ) {
                d.js.pointer_form = Some(PointerForm::FatSlice);
            } else if matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if pointee == str_ty
            ) || matches!(
                d.kind,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                } if pointee == arr4_ty || pointee == arr2_ty
            ) {
                d.js.pointer_form = Some(PointerForm::Thin);
            }
            interns.types.insert(d);
        };
        ins(
            &mut interns,
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        ins(
            &mut interns,
            arr4_ty,
            TypeKind::Array {
                element: u8_ty,
                length: 4,
            },
            4,
        );
        ins(
            &mut interns,
            arr2_ty,
            TypeKind::Array {
                element: u8_ty,
                length: 2,
            },
            2,
        );
        ins(
            &mut interns,
            mut_arr4_ty,
            TypeKind::Reference {
                pointee: arr4_ty,
                mutable: true,
            },
            4,
        );
        ins(
            &mut interns,
            mut_arr2_ty,
            TypeKind::Reference {
                pointee: arr2_ty,
                mutable: true,
            },
            4,
        );
        ins(&mut interns, slice_u8_ty, TypeKind::Slice(u8_ty), 0);
        ins(
            &mut interns,
            mut_slice_u8_ty,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
            8,
        );
        ins(&mut interns, str_ty, TypeKind::Str, 0);
        ins(
            &mut interns,
            mut_str_ty,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: true,
            },
            8,
        );
        ins(
            &mut interns,
            ref_str_ty,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
        );
        ins(&mut interns, char_ty, TypeKind::Char, 4);
        ins(&mut interns, unit_ty, TypeKind::Tuple(Vec::new()), 0);
        let u32_ty = TypeId(13);
        let loc_ty = TypeId(14);
        let loc_def = DefinitionId {
            crate_id: 1,
            local_hash: 0x10C,
        };
        let loc_path = interns.intern_str("core::panic::location::Location");
        let loc_name = interns.intern_str("Location");
        let file_name = interns.intern_str("file");
        let line_name = interns.intern_str("line");
        let col_name = interns.intern_str("column");
        ins(
            &mut interns,
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let mut loc_desc = mk_desc(
            loc_ty.0,
            TypeKind::Adt {
                def: loc_def,
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: loc_name,
                    fields: vec![
                        rcgjs_object::jir::types::FieldDescriptor {
                            key: FieldKey::Name(file_name),
                            ty: ref_str_ty,
                            offset: 0,
                        },
                        rcgjs_object::jir::types::FieldDescriptor {
                            key: FieldKey::Name(line_name),
                            ty: u32_ty,
                            offset: 8,
                        },
                        rcgjs_object::jir::types::FieldDescriptor {
                            key: FieldKey::Name(col_name),
                            ty: u32_ty,
                            offset: 12,
                        },
                    ],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            16,
            true,
        );
        loc_desc.name = Some(loc_path);
        loc_desc.js.needs_clone = true;
        interns.types.insert(loc_desc);

        let enc_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 0xAA,
            },
            instantiation: 1,
        };
        let sink_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 0xBB,
            },
            instantiation: 1,
        };

        let mut items = host::ItemIndex::new();
        let mut enc_entry = mk_entry("core$char$methods$encode_utf8$h0123456789abcdef", 3, true);
        enc_entry.caller_location = true;
        enc_entry.caller_location_def = Some(loc_def);
        items.insert(enc_item, enc_entry);
        items.insert(sink_item, mk_entry("user$sink$h0123456789abcdef", 1, false));

        let v = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            origin: OriginId(0),
            kind,
        };

        let build_func = |ch: char,
                          buf_len: u64,
                          arr_ty: TypeId,
                          mut_arr_ty: TypeId,
                          track_caller: CallerLocation,
                          fn_is_track_caller: bool| {
            Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 77,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: Vec::new(),
                    result: unit_ty,
                    abi: AbiSignature {
                        caller_location: fn_is_track_caller,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::from(vec![CellDef {
                    ty: arr_ty,
                    origin: OriginId(0),
                    boxed: false,
                }]),
                values: IndexVec::from(vec![
                    v(u8_ty),           // 0: 0u8
                    v(arr_ty),          // 1: [0u8; buf_len]
                    v(char_ty),         // 2: const ch
                    v(mut_arr_ty),      // 3: &mut buf
                    v(mut_slice_u8_ty), // 4: &mut buf[..]
                    v(mut_str_ty),      // 5: encode_utf8(ch, &mut buf[..])
                    v(ref_str_ty),      // 6: &*m
                    v(unit_ty),         // 7: sink(&*m)
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        mk_op(None, OpKind::CellAlloc(CellId(0))),
                        mk_op(
                            Some(ValueId(0)),
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                        ),
                        mk_op(
                            Some(ValueId(1)),
                            OpKind::Repeat {
                                v: ValueId(0),
                                count: buf_len,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::CellStore {
                                cell: CellId(0),
                                v: ValueId(1),
                            },
                        ),
                        mk_op(
                            Some(ValueId(2)),
                            OpKind::Const(ConstTree::Scalar {
                                bits: u128::from(u32::from(ch)),
                                bytes: 4,
                            }),
                        ),
                        mk_op(
                            Some(ValueId(3)),
                            OpKind::BorrowView {
                                root: Root::Cell(CellId(0)),
                                path: Vec::new(),
                                mutable: true,
                            },
                        ),
                        mk_op(
                            Some(ValueId(4)),
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v: ValueId(3),
                                from: mut_arr_ty,
                                to: mut_slice_u8_ty,
                            },
                        ),
                        mk_op(
                            Some(ValueId(5)),
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: enc_item,
                                    link_name: enc_sym,
                                },
                                args: vec![ValueId(2), ValueId(4)],
                                track_caller,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        mk_op(
                            Some(ValueId(6)),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(5)),
                                path: vec![Proj::Deref],
                                mutable: false,
                            },
                        ),
                        mk_op(
                            Some(ValueId(7)),
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: sink_item,
                                    link_name: sink_sym,
                                },
                                args: vec![ValueId(6)],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                    ],
                    term: RTerm::Return(None),
                }]),
            }
        };

        // 1. Tracked `CallerLocation::Site` with `[u8; 4]` folds cleanly to `"/"`.
        let func_site = build_func(
            '/',
            4,
            arr4_ty,
            mut_arr4_ty,
            CallerLocation::Site(site_fact),
            false,
        );
        let js_site = lower_test_func(&interns, &func_site, &items);
        assert!(
            js_site.contains("\"/\"")
                && !js_site.contains("encode_utf8")
                && !js_site.contains("src/url.rs"),
            "tracked CallerLocation::Site encode_utf8 on [u8; 4] must fold to \"/\":\n{js_site}"
        );

        // 2. Tracked `CallerLocation::Forward` inside a `#[track_caller]` fn also folds cleanly.
        let func_fwd = build_func('/', 4, arr4_ty, mut_arr4_ty, CallerLocation::Forward, true);
        let js_fwd = lower_test_func(&interns, &func_fwd, &items);
        assert!(
            js_fwd.contains("\"/\"") && !js_fwd.contains("encode_utf8"),
            "tracked CallerLocation::Forward encode_utf8 on [u8; 4] must fold to \"/\":\n{js_fwd}"
        );

        // 3. Adversarial: `'€'` (3 UTF-8 bytes) into `[u8; 2]` MUST NOT fold so the runtime panic
        //    and its `#[track_caller]` location are preserved verbatim.
        let func_small = build_func(
            '€',
            2,
            arr2_ty,
            mut_arr2_ty,
            CallerLocation::Site(site_fact),
            false,
        );
        let js_small = lower_test_func(&interns, &func_small, &items);
        assert!(
            js_small.contains("encode_utf8") && js_small.contains("src/url.rs"),
            "undersized buffer MUST fail closed and preserve tracked encode_utf8 panic location:\n{js_small}"
        );
    }
}
