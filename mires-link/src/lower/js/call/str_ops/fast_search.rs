//! Fast `core::str` comparison/search hooks and `[u8]` byte-view prefix/suffix search lowering.

use mires_jir_ssa::repr::{Op, OpKind, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::jir::semantic::{CastKind, ConstTree, StandardOperation};
use mires_object::jir::types::TypeKind;
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::host_str_region::{classify_host_bstr_find_char, HostBstrFindCharKind};
use crate::lower::js::call::Lowered;
use crate::lower::js::{shim_call, value, ByteView, JsCx, Res};

use super::{guarded_str_affix, match_bstr_char_arg};

struct ConstFindPat {
    pat: Expr,
    plen: usize,
    single_code: Option<u32>,
}

impl JsCx<'_> {
    /// Lowers `core::str` fast comparison/search hooks.
    pub(in super::super) fn lower_fast_str_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let is_bstr = self.bstr_enabled();
        let is_js_str = self.str_repr.is_js_string();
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
            StandardOperation::BstrCmp if is_js_str => {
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
                let Some(cmp) = self.str_cmp_expr(res_ty, a, b, &mut prelude) else {
                    return Ok(None);
                };
                Ok(Some(Lowered::Value(prelude, cmp)))
            }
            StandardOperation::BstrStartsWith
            | StandardOperation::BstrEndsWith
            | StandardOperation::BstrContains => self.lower_fast_str_pred(operation, args),
            StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar
                if is_bstr || self.is_host_utf16() =>
            {
                self.lower_fast_str_find(operation, op.result, args)
            }
            StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr if is_bstr => {
                self.lower_fast_str_find(operation, op.result, args)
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
        let n = if self.bstr_enabled() {
            match self.const_utf8_from_encoded_str(*n_v) {
                Some(encoded) => jsast::string(encoded),
                None => self.expr_of(*n_v)?,
            }
        } else {
            self.expr_of(*n_v)?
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
        result: Option<ValueId>,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [h_v, s_v, e_v, n_v] = args else {
            return Ok(None);
        };
        let mut host_utf8_haystack = false;
        if self.is_host_utf16() {
            let Some(kind) = classify_host_bstr_find_char(self.func, self.interns, args, result)
            else {
                return Ok(None);
            };
            match kind {
                HostBstrFindCharKind::FullRangeExistsOnly => {
                    let mut prelude = Vec::new();
                    let h = self.hold_str_val(*h_v, &mut prelude)?;
                    let needle = if let Some(ch) = self.const_char_value(*n_v) {
                        let raw = self.expr_of(*n_v)?;
                        if !jsast::is_droppable(&raw) {
                            prelude.push(jsast::expr_stmt(raw));
                        }
                        jsast::string(ch.to_string())
                    } else {
                        let n = self.expr_of(*n_v)?;
                        jsast::method_call(jsast::id("String"), "fromCodePoint", vec![n])
                    };
                    let expr = jsast::cond(
                        jsast::method_call(h, "includes", vec![needle]),
                        jsast::num(0),
                        jsast::num(4_294_967_295.0),
                    );
                    return Ok(Some(Lowered::Value(prelude, expr)));
                }
                HostBstrFindCharKind::ConstAsciiHaystack { len } => {
                    let h = self.expr_of(*h_v)?;
                    let s = self.expr_of(*s_v)?;
                    let e = self.expr_of(*e_v)?;
                    let n = self.expr_of(*n_v)?;
                    if let Some(ch) = self.const_char_value(*n_v).or_else(|| match &n {
                        Expr::Num(point)
                            if point.fract() == 0.0 && (0.0..=0x10_FFFF as f64).contains(point) =>
                        {
                            char::from_u32(*point as u32)
                        }
                        _ => None,
                    }) {
                        if !ch.is_ascii() {
                            let mut prelude = Vec::new();
                            for expr in [h, s, e, n] {
                                if !jsast::is_droppable(&expr) {
                                    prelude.push(jsast::expr_stmt(expr));
                                }
                            }
                            return Ok(Some(Lowered::Value(prelude, jsast::num(4_294_967_295.0))));
                        }
                        // Pure ASCII haystack + pure ASCII constant char: fall through to exact
                        // bounded UTF-16/byte `indexOf` / `lastIndexOf` lowering below.
                    } else {
                        let mut prelude = Vec::new();
                        let h = self.hold_str_atom(h, &mut prelude);
                        let n = self.hold_str_atom(n, &mut prelude);
                        let is_full_range = matches!(s, Expr::Num(v) if v == 0.0)
                            && matches!(e, Expr::Num(v) if v == len as f64);
                        let found_ascii = if is_full_range {
                            let method = if operation == StandardOperation::BstrFindChar {
                                "indexOf"
                            } else {
                                "lastIndexOf"
                            };
                            jsast::binary(
                                jsast::BinOp::UShr,
                                jsast::method_call(
                                    h,
                                    method,
                                    vec![jsast::method_call(
                                        jsast::id("String"),
                                        "fromCharCode",
                                        vec![n.clone()],
                                    )],
                                ),
                                jsast::num(0),
                            )
                        } else {
                            let helper = if operation == StandardOperation::BstrFindChar {
                                ShimHelper::BstrFindChar
                            } else {
                                ShimHelper::BstrRfindChar
                            };
                            shim_call(helper, vec![h, s, e, n.clone()])
                        };
                        let expr = jsast::cond(
                            jsast::binary(jsast::BinOp::Lt, n, jsast::num(128)),
                            found_ascii,
                            jsast::num(4_294_967_295.0),
                        );
                        return Ok(Some(Lowered::Value(prelude, expr)));
                    }
                }
                HostBstrFindCharKind::InternalUtf8Search => {
                    // Convert the UTF-16 haystack to its exact UTF-8 byte-string via
                    // `__rt.bstr_in` (fast identity on ASCII; exact UTF-8 on BMP/astral) so the
                    // bounded search returns exact UTF-8 byte offsets for inlined `Split`/
                    // `CharSearcher` loops without forcing the enclosing function into `Bytes`.
                    host_utf8_haystack = true;
                }
            }
        }
        let raw_h = self.expr_of(*h_v)?;
        let h = if host_utf8_haystack {
            shim_call(ShimHelper::BstrIn, vec![raw_h])
        } else {
            raw_h
        };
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
            let single_code: Option<u32> = (plen == 1)
                .then(|| match &pat {
                    Expr::Str(lit) => lit
                        .chars()
                        .next()
                        .map(u32::from)
                        .filter(|&code| code <= 0xFFFF),
                    _ => None,
                })
                .flatten();
            let pat_spec = ConstFindPat {
                pat,
                plen,
                single_code,
            };
            let is_forward = matches!(
                operation,
                StandardOperation::BstrFindChar | StandardOperation::BstrFindStr
            );
            let result = if is_forward {
                self.emit_bounded_bstr_find_forward(h, s, e, pat_spec, &mut prelude)
            } else {
                self.emit_bounded_bstr_find_backward(h, s, e, pat_spec, &mut prelude)
            };
            return Ok(Some(Lowered::Value(prelude, result)));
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

    fn emit_bounded_bstr_find_forward(
        &mut self,
        h: Expr,
        s: Expr,
        e: Expr,
        spec: ConstFindPat,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        let ConstFindPat {
            pat,
            plen,
            single_code,
        } = spec;
        let s_is_zero = matches!(s, Expr::Num(v) if v == 0.0);
        let (bi, i_name) = self.temp_var(jsast::num(-1.0));
        prelude.push(bi);
        let i_id = jsast::id(i_name.clone());
        let h_len = jsast::member(h.clone(), "length");
        let win_len = if s_is_zero {
            e.clone()
        } else {
            jsast::binary(jsast::BinOp::Sub, e.clone(), s.clone())
        };
        let valid_range = {
            let end_ok = jsast::binary(jsast::BinOp::Le, e.clone(), h_len.clone());
            let len_ok = jsast::binary(jsast::BinOp::Ge, win_len.clone(), jsast::num(plen as f64));
            if s_is_zero {
                jsast::binary(jsast::BinOp::And, len_ok, end_ok)
            } else {
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::And,
                        jsast::binary(jsast::BinOp::Ge, s.clone(), jsast::num(0.0)),
                        end_ok,
                    ),
                    len_ok,
                )
            }
        };
        let suffix_args = if s_is_zero {
            vec![pat.clone()]
        } else {
            vec![pat.clone(), s.clone()]
        };
        let suffix_stmt = jsast::assign_stmt(
            jsast::AssignTarget::ident(i_name.clone()),
            jsast::method_call(h.clone(), "indexOf", suffix_args),
        );
        let mut sliced_stmts = vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(i_name.clone()),
            jsast::method_call(
                jsast::method_call(h.clone(), "slice", vec![s.clone(), e.clone()]),
                "indexOf",
                vec![pat],
            ),
        )];
        if !s_is_zero {
            sliced_stmts.push(jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, i_id.clone(), jsast::num(-1.0)),
                vec![jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name.clone()),
                    s.clone(),
                ))],
            ));
        }
        let partial_else = if let Some(code) = single_code {
            let (bk, k_name) = self.temp_var(s);
            let k_id = jsast::id(k_name.clone());
            let scan_stmts = vec![
                bk,
                jsast::while_(
                    jsast::binary(jsast::BinOp::Lt, k_id.clone(), e.clone()),
                    vec![
                        jsast::if_(
                            jsast::binary(
                                jsast::BinOp::StrictEq,
                                jsast::method_call(h, "charCodeAt", vec![k_id.clone()]),
                                jsast::num(f64::from(code)),
                            ),
                            vec![
                                jsast::assign_stmt(jsast::AssignTarget::ident(i_name), k_id),
                                Stmt::Break(None),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            jsast::AssignTarget::ident(k_name),
                            jsast::num(1.0),
                        )),
                    ],
                ),
            ];
            vec![jsast::if_else(
                jsast::binary(jsast::BinOp::Le, win_len, jsast::num(64.0)),
                scan_stmts,
                sliced_stmts,
            )]
        } else {
            sliced_stmts
        };
        prelude.push(jsast::if_(
            valid_range,
            vec![jsast::if_else(
                jsast::binary(jsast::BinOp::StrictEq, e, h_len),
                vec![suffix_stmt],
                partial_else,
            )],
        ));
        jsast::cond(
            jsast::binary(jsast::BinOp::StrictNe, i_id.clone(), jsast::num(-1.0)),
            i_id,
            jsast::num(4_294_967_295.0),
        )
    }

    fn emit_bounded_bstr_find_backward(
        &mut self,
        h: Expr,
        s: Expr,
        e: Expr,
        spec: ConstFindPat,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        let ConstFindPat {
            pat,
            plen,
            single_code,
        } = spec;
        let s_is_zero = matches!(s, Expr::Num(v) if v == 0.0);
        let (blim, lim) = self.temp(jsast::binary(
            jsast::BinOp::Sub,
            e.clone(),
            jsast::num(plen as f64),
        ));
        prelude.push(blim);
        let h_len = jsast::member(h.clone(), "length");
        if s_is_zero {
            let out_of_range = jsast::binary(
                jsast::BinOp::Or,
                jsast::binary(jsast::BinOp::Lt, lim.clone(), jsast::num(0.0)),
                jsast::binary(jsast::BinOp::Gt, e, h_len),
            );
            let (bi, i) = self.temp(jsast::cond(
                out_of_range,
                jsast::num(-1.0),
                jsast::method_call(h, "lastIndexOf", vec![pat, lim]),
            ));
            prelude.push(bi);
            return jsast::cond(
                jsast::binary(jsast::BinOp::StrictNe, i.clone(), jsast::num(-1.0)),
                i,
                jsast::num(4_294_967_295.0),
            );
        }
        let (bi, i_name) = self.temp_var(jsast::num(-1.0));
        prelude.push(bi);
        let i_id = jsast::id(i_name.clone());
        let valid_range = jsast::binary(
            jsast::BinOp::And,
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(jsast::BinOp::Ge, s.clone(), jsast::num(0.0)),
                jsast::binary(jsast::BinOp::Le, e.clone(), h_len),
            ),
            jsast::binary(jsast::BinOp::Ge, lim.clone(), s.clone()),
        );
        let prefix_stmt = jsast::assign_stmt(
            jsast::AssignTarget::ident(i_name.clone()),
            jsast::method_call(h.clone(), "lastIndexOf", vec![pat.clone(), lim]),
        );
        let sliced_stmts = vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident(i_name.clone()),
                jsast::method_call(
                    jsast::method_call(h.clone(), "slice", vec![s.clone(), e.clone()]),
                    "lastIndexOf",
                    vec![pat],
                ),
            ),
            jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, i_id.clone(), jsast::num(-1.0)),
                vec![jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name.clone()),
                    s.clone(),
                ))],
            ),
        ];
        let partial_else = if let Some(code) = single_code {
            let win_len = jsast::binary(jsast::BinOp::Sub, e.clone(), s.clone());
            let (bk, k_name) = self.temp_var(jsast::binary(jsast::BinOp::Sub, e, jsast::num(1.0)));
            let k_id = jsast::id(k_name.clone());
            let scan_stmts = vec![
                bk,
                jsast::while_(
                    jsast::binary(jsast::BinOp::Ge, k_id.clone(), s.clone()),
                    vec![
                        jsast::if_(
                            jsast::binary(
                                jsast::BinOp::StrictEq,
                                jsast::method_call(h, "charCodeAt", vec![k_id.clone()]),
                                jsast::num(f64::from(code)),
                            ),
                            vec![
                                jsast::assign_stmt(jsast::AssignTarget::ident(i_name), k_id),
                                Stmt::Break(None),
                            ],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Sub,
                            jsast::AssignTarget::ident(k_name),
                            jsast::num(1.0),
                        )),
                    ],
                ),
            ];
            vec![jsast::if_else(
                jsast::binary(jsast::BinOp::Le, win_len, jsast::num(64.0)),
                scan_stmts,
                sliced_stmts,
            )]
        } else {
            sliced_stmts
        };
        prelude.push(jsast::if_(
            valid_range,
            vec![jsast::if_else(
                jsast::binary(jsast::BinOp::StrictEq, s, jsast::num(0.0)),
                vec![prefix_stmt],
                partial_else,
            )],
        ));
        jsast::cond(
            jsast::binary(jsast::BinOp::StrictNe, i_id.clone(), jsast::num(-1.0)),
            i_id,
            jsast::num(4_294_967_295.0),
        )
    }

    /// Extracts `(base, off, len)` for a `VarSlice` byte-view while evaluating non-atomic
    /// expressions at most once.
    pub(in super::super) fn extract_byte_view_var_slice(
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
                    let b = self.bind_atom(prelude, b).into_expr();
                    let o = self.bind_atom(prelude, o).into_expr();
                    let l = self.bind_atom(prelude, l).into_expr();
                    return Ok((b, o, l));
                }
            }
            let held = self.bind_atom(prelude, expr);
            let b = self
                .bind_atom(
                    prelude,
                    jsast::member(held.to_expr(), mires_jsast::ptr::BUF),
                )
                .into_expr();
            let o = self
                .bind_atom(
                    prelude,
                    jsast::member(held.to_expr(), mires_jsast::ptr::OFF),
                )
                .into_expr();
            let l = self
                .bind_atom(
                    prelude,
                    jsast::member(held.into_expr(), mires_jsast::ptr::LEN),
                )
                .into_expr();
            return Ok((b, o, l));
        }
        let base_expr = self.byte_view_base_expr(bv, v)?;
        let base = self.bind_atom(prelude, base_expr).into_expr();
        let off_expr = self.byte_view_off_expr(v)?;
        let off = self.bind_atom(prelude, off_expr).into_expr();
        let len_expr = self.byte_view_len_expr(v)?;
        let len = self.bind_atom(prelude, len_expr).into_expr();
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
                    return decode(self.interns, tree);
                }
                _ => return None,
            }
        }
        None
    }

    pub(in super::super) fn lower_bstr_slice_search(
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

    pub(in super::super) fn lower_bstr_slice_search_views(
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
}
