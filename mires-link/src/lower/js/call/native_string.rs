//! Universal native `{ s: byteString, cap: number }` `String` hooks and
//! `str::to_{lower,upper}case` lowering.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast;
use mires_object::jir::semantic::StandardOperation;
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, value, JsCx, Res};
use super::Lowered;

/// Field names for intercepted `EncodeUtf16<'a>` JS lowering.
struct EncodeUtf16LayoutKeys {
    chars: String,
    extra: String,
    str_field: &'static str,
    start: &'static str,
    end: &'static str,
}

/// Separator operand source for `lower_str_slice_join_body`.
enum StrJoinSep {
    Empty,
    StrVal(ValueId),
    ByteSliceVal(ValueId),
}

/// Expected result handling for a native `String` call lowered by
/// [`JsCx::lower_native_string_call_with_result`].
#[derive(Clone, Copy, Debug)]
pub(super) enum NativeStrResult {
    /// Call result is discarded (side effect only).
    Unused,
    /// Call result is live with the given JIR type.
    Typed(mires_object::jir::semantic::TypeId),
}

impl JsCx<'_> {
    /// Lowers `alloc::string::mires_str_*` hooks and `str::to_{lower,upper}case` directly
    /// against the universal `{ s: byteString, cap: number }` `String` representation,
    /// with the call op's result info for enum-returning hooks (`NativeStrPop` -> `Option<char>`).
    pub(super) fn lower_native_string_call_with_result(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: NativeStrResult,
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrNew
            | StandardOperation::NativeStrWithCapacity
            | StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::NativeStrLen
            | StandardOperation::NativeStrCapacity => {
                self.lower_native_str_construct_and_query(operation, args)
            }
            StandardOperation::NativeStrPop => self.lower_native_str_pop(args, result),
            StandardOperation::NativeStrPushStr
            | StandardOperation::NativeStrPush
            | StandardOperation::NativeStrClear
            | StandardOperation::NativeStrTruncate
            | StandardOperation::NativeStrReplaceSlice
            | StandardOperation::NativeStrExtendWithin
            | StandardOperation::NativeStrCloneFrom => {
                self.lower_native_str_mutate(operation, args)
            }
            StandardOperation::NativeStrReserve
            | StandardOperation::NativeStrShrinkTo
            | StandardOperation::NativeStrFromVec
            | StandardOperation::NativeStrIntoBytes => {
                self.lower_native_str_capacity_and_convert(operation, args, result)
            }
            StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase => self.lower_native_str_transform(operation, args),
            _ => Ok(None),
        }
    }

    fn lower_native_str_pop(
        &mut self,
        args: &[ValueId],
        result: NativeStrResult,
    ) -> Res<Option<Lowered>> {
        let [s_v] = args else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let s_expr = self.expr_of(*s_v)?;
        let s_obj = self.bind_atom(&mut setup, s_expr).into_expr();
        let (bind_str, str_id) = self.temp(jsast::member(s_obj.clone(), "s"));
        setup.push(bind_str);
        let (bind_n, n_id) = self.temp(jsast::member(str_id.clone(), "length"));
        setup.push(bind_n);

        let last_code = jsast::method_call(
            str_id.clone(),
            "charCodeAt",
            vec![jsast::binary(
                jsast::BinOp::Sub,
                n_id.clone(),
                jsast::num(1),
            )],
        );
        let (bind_c, c_id) = self.temp(last_code);

        let NativeStrResult::Typed(res_ty) = result else {
            let pop_len = if self.is_host_utf16() {
                let is_low_surr = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::binary(jsast::BinOp::BitAnd, c_id, jsast::num(0xFC00)),
                        jsast::num(0xDC00),
                    ),
                    jsast::binary(jsast::BinOp::Ge, n_id.clone(), jsast::num(2)),
                );
                jsast::cond(is_low_surr, jsast::num(2), jsast::num(1))
            } else {
                let non_ascii_len = jsast::binary(
                    jsast::BinOp::BitAnd,
                    shim_call(ShimHelper::BstrPopNonAscii, vec![str_id.clone()]),
                    jsast::num(7),
                );
                jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, c_id, jsast::num(128)),
                    jsast::num(1),
                    non_ascii_len,
                )
            };
            let body = vec![
                bind_c,
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s_obj, "s"),
                    jsast::method_call(
                        str_id,
                        "slice",
                        vec![
                            jsast::num(0),
                            jsast::binary(jsast::BinOp::Sub, n_id.clone(), pop_len),
                        ],
                    ),
                ),
            ];
            setup.push(jsast::if_(
                jsast::binary(jsast::BinOp::StrictNe, n_id, jsast::num(0)),
                body,
            ));
            return Ok(Some(Lowered::Done(setup)));
        };

        let table = self.table;
        let interns = self.interns;
        let is_opt = self.opts.is_optimized();
        let peeled = table.peeled(res_ty);
        let variants = table.variants(peeled);
        let none_idx = variants
            .iter()
            .position(|v| value::variant_name(interns, v) == "None");
        let some_idx = variants
            .iter()
            .position(|v| value::variant_name(interns, v) == "Some");
        let (Some(none_i), Some(some_i)) = (none_idx, some_idx) else {
            return Ok(None);
        };
        let Some(some_key) = variants[some_i]
            .fields
            .first()
            .and_then(|f| value::key_name(interns, f.key))
        else {
            return Ok(None);
        };
        let pad = |expr: jsast::Expr| {
            if is_opt {
                value::pad_uniform_int_tag_expr(table, interns, peeled, expr)
            } else {
                expr
            }
        };
        let Some(none_val) =
            value::enum_value(table, interns, res_ty, none_i as u32, Vec::new()).map(pad)
        else {
            return Ok(None);
        };
        let build_some = |cp: jsast::Expr| {
            value::enum_value(
                table,
                interns,
                res_ty,
                some_i as u32,
                vec![(some_key.clone(), cp)],
            )
            .map(pad)
        };

        let (decl_r, r_name) = self.temp_var(none_val);
        setup.push(decl_r);
        let r_id = jsast::id(r_name.clone());

        let body = if self.is_host_utf16() {
            let is_low_surr = jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::binary(jsast::BinOp::BitAnd, c_id.clone(), jsast::num(0xFC00)),
                    jsast::num(0xDC00),
                ),
                jsast::binary(jsast::BinOp::Ge, n_id.clone(), jsast::num(2)),
            );
            let hi = jsast::method_call(
                str_id.clone(),
                "charCodeAt",
                vec![jsast::binary(
                    jsast::BinOp::Sub,
                    n_id.clone(),
                    jsast::num(2),
                )],
            );
            let cp = jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::num(0x10000),
                    jsast::binary(
                        jsast::BinOp::Shl,
                        jsast::binary(jsast::BinOp::Sub, hi, jsast::num(0xD800)),
                        jsast::num(10),
                    ),
                ),
                jsast::binary(jsast::BinOp::Sub, c_id.clone(), jsast::num(0xDC00)),
            );
            let Some(some_pair) = build_some(cp) else {
                return Ok(None);
            };
            let Some(some_bmp) = build_some(c_id) else {
                return Ok(None);
            };
            let then_stmts = vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s_obj.clone(), "s"),
                    jsast::method_call(
                        str_id.clone(),
                        "slice",
                        vec![
                            jsast::num(0),
                            jsast::binary(jsast::BinOp::Sub, n_id.clone(), jsast::num(2)),
                        ],
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident(r_name.clone()), some_pair),
            ];
            let else_stmts = vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s_obj, "s"),
                    jsast::method_call(
                        str_id,
                        "slice",
                        vec![
                            jsast::num(0),
                            jsast::binary(jsast::BinOp::Sub, n_id.clone(), jsast::num(1)),
                        ],
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident(r_name), some_bmp),
            ];
            vec![bind_c, jsast::if_else(is_low_surr, then_stmts, else_stmts)]
        } else {
            let (bind_packed, packed_id) =
                self.temp(shim_call(ShimHelper::BstrPopNonAscii, vec![str_id.clone()]));
            let byte_len = jsast::binary(jsast::BinOp::BitAnd, packed_id.clone(), jsast::num(7));
            let cp = jsast::binary(jsast::BinOp::UShr, packed_id, jsast::num(3));
            let Some(some_ascii) = build_some(c_id.clone()) else {
                return Ok(None);
            };
            let Some(some_utf8) = build_some(cp) else {
                return Ok(None);
            };
            let then_stmts = vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s_obj.clone(), "s"),
                    jsast::method_call(
                        str_id.clone(),
                        "slice",
                        vec![
                            jsast::num(0),
                            jsast::binary(jsast::BinOp::Sub, n_id.clone(), jsast::num(1)),
                        ],
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident(r_name.clone()), some_ascii),
            ];
            let else_stmts = vec![
                bind_packed,
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s_obj, "s"),
                    jsast::method_call(
                        str_id,
                        "slice",
                        vec![
                            jsast::num(0),
                            jsast::binary(jsast::BinOp::Sub, n_id.clone(), byte_len),
                        ],
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident(r_name), some_utf8),
            ];
            vec![
                bind_c,
                jsast::if_else(
                    jsast::binary(jsast::BinOp::Lt, c_id, jsast::num(128)),
                    then_stmts,
                    else_stmts,
                ),
            ]
        };

        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictNe, n_id, jsast::num(0)),
            body,
        ));
        Ok(Some(Lowered::Value(setup, r_id)))
    }

    fn native_str_obj(&self, s: jsast::Expr, cap: jsast::Expr) -> jsast::Expr {
        if self.heap().string_capacity_observed() {
            jsast::object_of(vec![("s", s), ("cap", cap)])
        } else {
            jsast::object_of(vec![("s", s)])
        }
    }

    fn native_str_obj_from_expr(
        &mut self,
        s: jsast::Expr,
        setup: &mut Vec<jsast::Stmt>,
    ) -> jsast::Expr {
        if self.heap().string_capacity_observed() {
            let s = self.bind_atom(setup, s).into_expr();
            jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))])
        } else {
            jsast::object_of(vec![("s", s)])
        }
    }

    fn is_known_ascii_nstr_ref(&self, mut s_v: ValueId) -> bool {
        if self.is_known_ascii(s_v) {
            return true;
        }
        for _ in 0..6 {
            let Some(def) = self.def_of(s_v) else {
                return false;
            };
            match &def.kind {
                mires_jir_ssa::repr::OpKind::Copy(src) | mires_jir_ssa::repr::OpKind::Move(src) => {
                    s_v = *src;
                    if self.is_known_ascii(s_v) {
                        return true;
                    }
                }
                mires_jir_ssa::repr::OpKind::BorrowView {
                    root: mires_jir_ssa::repr::Root::Value(owned),
                    path,
                    mutable: false,
                } if path.is_empty() => {
                    return self.is_known_ascii(*owned);
                }
                _ => return false,
            }
        }
        false
    }

    /// True when at least one `NativeStrLen(s_v)` call exists in `self.func` and EVERY such call
    /// only observes emptiness (`== 0` / `!= 0` / `> 0` / `<= 0` / unused), allowing `s.s.length`
    /// under `HostUtf16` with zero UTF-8 scan helper call.
    fn native_str_len_only_empty_checked(&self, s_v: ValueId) -> bool {
        let mut found = false;
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let mires_jir_ssa::repr::OpKind::Call {
                    args,
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::NativeStrLen,
                        ),
                    ..
                } = &op.kind
                {
                    if args.as_slice() == [s_v] {
                        found = true;
                        if let Some(res) = op.result {
                            if !crate::analysis::host_str_region::len_used_only_for_empty_check(
                                self.func, res,
                            ) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        found
    }

    fn lower_native_str_construct_and_query(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrNew => Ok(Some(Lowered::value(
                self.native_str_obj(jsast::string(""), jsast::num(0)),
            ))),
            StandardOperation::NativeStrWithCapacity => {
                let [cap_v] = args else {
                    return Ok(None);
                };
                if let Some(c) = self.const_scalar_u128(*cap_v) {
                    if c <= 2_147_483_647 {
                        return Ok(Some(Lowered::value(
                            self.native_str_obj(jsast::string(""), jsast::num(c as f64)),
                        )));
                    }
                }
                let cap = self.expr_of(*cap_v)?;
                if !self.heap().string_capacity_observed() {
                    let mut setup = Vec::new();
                    let cap = self.bind_atom(&mut setup, cap).into_expr();
                    setup.push(jsast::if_(
                        jsast::binary(jsast::BinOp::Gt, cap.clone(), jsast::num(2_147_483_647.0)),
                        vec![jsast::expr_stmt(shim_call(
                            ShimHelper::NstrWithCap,
                            vec![cap],
                        ))],
                    ));
                    return Ok(Some(Lowered::Value(
                        setup,
                        jsast::object_of(vec![("s", jsast::string(""))]),
                    )));
                }
                Ok(Some(Lowered::value(shim_call(
                    ShimHelper::NstrWithCap,
                    vec![cap],
                ))))
            }
            StandardOperation::NativeStrFromStr => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let obj = self.native_str_obj_from_expr(s_expr, &mut setup);
                Ok(Some(Lowered::Value(setup, obj)))
            }
            StandardOperation::NativeStrAsStr => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                Ok(Some(Lowered::value(jsast::member(s, "s"))))
            }
            StandardOperation::NativeStrLen => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let s_field = jsast::member(s, "s");
                let expr = if self.is_host_utf16()
                    && !self.is_known_ascii_nstr_ref(*s_v)
                    && !self.native_str_len_only_empty_checked(*s_v)
                {
                    self.str_len(s_field)
                } else {
                    jsast::member(s_field, "length")
                };
                Ok(Some(Lowered::value(expr)))
            }
            StandardOperation::NativeStrCapacity => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let cap = jsast::member(s.clone(), "cap");
                let len = jsast::member(jsast::member(s, "s"), "length");
                let expr = jsast::cond(
                    jsast::binary(jsast::BinOp::Gt, cap.clone(), len.clone()),
                    cap,
                    len,
                );
                Ok(Some(Lowered::Value(setup, expr)))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    fn lower_native_str_mutate(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrPushStr => {
                let [s_v, rhs_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let rhs_expr = self.expr_of(*rhs_v)?;
                // Evaluate `rhs` before `s.s += rhs` so JS does not snapshot `s.s` prior to an
                // effectful RHS mutating `s` (ECMA-262 §13.15.2).
                let rhs = self.bind_atom(&mut setup, rhs_expr).into_expr();
                let stmt = if self.heap().string_capacity_observed() {
                    jsast::expr_stmt(shim_call(ShimHelper::NstrPush, vec![s, rhs]))
                } else {
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(s, "s"),
                        rhs,
                    ))
                };
                setup.push(stmt);
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrPush => {
                let [s_v, ch_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let track_cap = self.heap().string_capacity_observed();
                let is_host = self.is_host_utf16();
                if let Some(c) = self.const_scalar_u128(*ch_v) {
                    if let Some(ch) = u32::try_from(c).ok().and_then(char::from_u32) {
                        let piece = if is_host {
                            jsast::string(ch.to_string())
                        } else {
                            let mut buf = [0u8; 4];
                            crate::lower::bstr::ByteStrExpr::literal(ch.encode_utf8(&mut buf))
                                .into_expr()
                        };
                        let stmt = if track_cap {
                            jsast::expr_stmt(shim_call(ShimHelper::NstrPush, vec![s, piece]))
                        } else {
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::member(s, "s"),
                                piece,
                            ))
                        };
                        return Ok(Some(Lowered::Done(vec![stmt])));
                    }
                }
                let mut setup = Vec::new();
                let s = self.bind_atom(&mut setup, s).into_expr();
                let ch_expr = self.expr_of(*ch_v)?;
                let ch = self.bind_atom(&mut setup, ch_expr).into_expr();
                let piece = if is_host {
                    jsast::cond(
                        jsast::binary(jsast::BinOp::Lt, ch.clone(), jsast::num(65536)),
                        jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                        jsast::method_call(jsast::id("String"), "fromCodePoint", vec![ch]),
                    )
                } else {
                    jsast::cond(
                        jsast::binary(jsast::BinOp::Lt, ch.clone(), jsast::num(128)),
                        jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                        shim_call(ShimHelper::BstrChar, vec![ch]),
                    )
                };
                let stmt = if track_cap {
                    jsast::expr_stmt(shim_call(ShimHelper::NstrPush, vec![s, piece]))
                } else {
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(s, "s"),
                        piece,
                    ))
                };
                setup.push(stmt);
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrClear => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                Ok(Some(Lowered::Done(vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(s, "s"),
                    jsast::string(""),
                )])))
            }
            StandardOperation::NativeStrTruncate => {
                let [s_v, len_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let new_len_expr = self.expr_of(*len_v)?;
                let new_len = self.bind_atom(&mut setup, new_len_expr).into_expr();
                let field = jsast::member(s.clone(), "s");
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Lt,
                        new_len.clone(),
                        jsast::member(field.clone(), "length"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(s, "s"),
                        jsast::method_call(field, "slice", vec![jsast::num(0), new_len]),
                    )],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrReplaceSlice => {
                let [s_v, start_v, end_v, rep_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let is_prepend = self.is_const_zero_val(*start_v) && self.is_const_zero_val(*end_v);
                let concat = if is_prepend {
                    let rep = self.expr_of(*rep_v)?;
                    jsast::binary(jsast::BinOp::Add, rep, jsast::member(s.clone(), "s"))
                } else {
                    let start_expr = self.expr_of(*start_v)?;
                    let start = self.bind_atom(&mut setup, start_expr).into_expr();
                    let end_expr = self.expr_of(*end_v)?;
                    let end = self.bind_atom(&mut setup, end_expr).into_expr();
                    let rep_expr = self.expr_of(*rep_v)?;
                    let rep = self.bind_atom(&mut setup, rep_expr).into_expr();
                    let field = jsast::member(s.clone(), "s");
                    let head =
                        jsast::method_call(field.clone(), "slice", vec![jsast::num(0), start]);
                    let tail = jsast::method_call(field, "slice", vec![end]);
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::binary(jsast::BinOp::Add, head, rep),
                        tail,
                    )
                };
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(s.clone(), "s"),
                    concat,
                ));
                if self.heap().string_capacity_observed() {
                    setup.push(jsast::expr_stmt(shim_call(ShimHelper::NstrGrow, vec![s])));
                }
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrExtendWithin => {
                let [s_v, start_v, end_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let start_expr = self.expr_of(*start_v)?;
                let start = self.bind_atom(&mut setup, start_expr).into_expr();
                let end_expr = self.expr_of(*end_v)?;
                let end = self.bind_atom(&mut setup, end_expr).into_expr();
                let sub =
                    jsast::method_call(jsast::member(s.clone(), "s"), "slice", vec![start, end]);
                let stmt = if self.heap().string_capacity_observed() {
                    jsast::expr_stmt(shim_call(ShimHelper::NstrPush, vec![s, sub]))
                } else {
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(s, "s"),
                        sub,
                    ))
                };
                setup.push(stmt);
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrCloneFrom => {
                let [dst_v, src_v] = args else {
                    return Ok(None);
                };
                let dst_expr = self.expr_of(*dst_v)?;
                let src_expr = self.expr_of(*src_v)?;
                if !self.heap().string_capacity_observed() {
                    return Ok(Some(Lowered::Done(vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(dst_expr, "s"),
                        jsast::member(src_expr, "s"),
                    )])));
                }
                let mut setup = Vec::new();
                let dst = self.bind_atom(&mut setup, dst_expr).into_expr();
                let src = self.bind_atom(&mut setup, src_expr).into_expr();
                let src_s = jsast::member(src, "s");
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(dst.clone(), "s"),
                    src_s,
                ));
                setup.push(jsast::expr_stmt(shim_call(ShimHelper::NstrGrow, vec![dst])));
                Ok(Some(Lowered::Done(setup)))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    fn lower_native_str_capacity_and_convert(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
        result: NativeStrResult,
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrReserve => {
                let [s_v, add_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                if !self.heap().string_capacity_observed() {
                    if self.is_const_zero_val(*add_v) {
                        let stmts = if jsast::is_droppable(&s) {
                            Vec::new()
                        } else {
                            vec![jsast::expr_stmt(s)]
                        };
                        return Ok(Some(Lowered::Done(stmts)));
                    }
                    let add = self.expr_of(*add_v)?;
                    let mut setup = Vec::new();
                    let s = self.bind_atom(&mut setup, s).into_expr();
                    let add = self.bind_atom(&mut setup, add).into_expr();
                    let s_field = jsast::member(s, "s");
                    let u16_len = jsast::member(s_field.clone(), "length");
                    let overflow_guard = if self.is_host_utf16() {
                        // Every UTF-16 code unit encodes to at most 3 UTF-8 bytes, so
                        // `s.s.length * 3 + add <= i32::MAX` rules out overflow in O(1) without
                        // scanning the string, falling back to exact `utf8_byte_len` only near 2GiB.
                        let upper = jsast::binary(
                            jsast::BinOp::Add,
                            jsast::binary(jsast::BinOp::Mul, u16_len, jsast::num(3)),
                            add.clone(),
                        );
                        let exact = jsast::binary(jsast::BinOp::Add, self.str_len(s_field), add);
                        jsast::binary(
                            jsast::BinOp::And,
                            jsast::binary(jsast::BinOp::Gt, upper, jsast::num(2_147_483_647.0)),
                            jsast::binary(jsast::BinOp::Gt, exact, jsast::num(2_147_483_647.0)),
                        )
                    } else {
                        jsast::binary(
                            jsast::BinOp::Gt,
                            jsast::binary(jsast::BinOp::Add, u16_len, add),
                            jsast::num(2_147_483_647.0),
                        )
                    };
                    setup.push(jsast::if_(
                        overflow_guard,
                        vec![jsast::expr_stmt(shim_call(
                            ShimHelper::NstrWithCap,
                            vec![jsast::num(2_147_483_648.0)],
                        ))],
                    ));
                    return Ok(Some(Lowered::Done(setup)));
                }
                let add = self.expr_of(*add_v)?;
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(shim_call(
                    ShimHelper::NstrReserve,
                    vec![s, add],
                ))])))
            }
            StandardOperation::NativeStrShrinkTo => {
                let [s_v, min_v] = args else {
                    return Ok(None);
                };
                let s_expr = self.expr_of(*s_v)?;
                let min_cap_expr = self.expr_of(*min_v)?;
                if !self.heap().string_capacity_observed() {
                    let mut stmts = Vec::new();
                    if !jsast::is_droppable(&s_expr) {
                        stmts.push(jsast::expr_stmt(s_expr));
                    }
                    if !jsast::is_droppable(&min_cap_expr) {
                        stmts.push(jsast::expr_stmt(min_cap_expr));
                    }
                    return Ok(Some(Lowered::Done(stmts)));
                }
                let mut setup = Vec::new();
                let s = self.bind_atom(&mut setup, s_expr).into_expr();
                let min_cap = self.bind_atom(&mut setup, min_cap_expr).into_expr();
                let (b_len, len) =
                    self.temp(jsast::member(jsast::member(s.clone(), "s"), "length"));
                setup.push(b_len);
                let (b_t, target) = self.temp(jsast::cond(
                    jsast::binary(jsast::BinOp::Gt, min_cap.clone(), len.clone()),
                    min_cap,
                    len,
                ));
                setup.push(b_t);
                let cap_field = jsast::member(s.clone(), "cap");
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, target.clone(), cap_field),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(s, "cap"),
                        target,
                    )],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::NativeStrFromVec => {
                let [vec_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*vec_v)?;
                let v = self.bind_atom(&mut setup, v_expr).into_expr();
                let len = jsast::member(v.clone(), "len");
                let vec_is_native = self
                    .ty_of(*vec_v)
                    .is_ok_and(|vt| self.heap().is_native_vec_ty(self.table, vt));
                if vec_is_native {
                    let buf = jsast::member(v, "buf");
                    let s_expr = jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, len.clone(), jsast::num(0)),
                        jsast::string(""),
                        shim_call(ShimHelper::BstrOf, vec![buf.clone(), jsast::num(0), len]),
                    );
                    let obj = self.native_str_obj(s_expr, jsast::member(buf, "length"));
                    return Ok(Some(Lowered::Value(setup, obj)));
                }
                let (b_inner, inner) =
                    self.temp(jsast::member(jsast::member(v.clone(), "buf"), "inner"));
                setup.push(b_inner);
                let (b_len, len) = self.temp(jsast::member(v, "len"));
                setup.push(b_len);
                let (b_s, s_name) = self.temp_var(jsast::string(""));
                let s_id = jsast::id(s_name.clone());
                setup.push(b_s);
                let (b_p, p_name) = self.temp_var(jsast::member(inner.clone(), "ptr"));
                let p_id = jsast::id(p_name.clone());
                let mut branch = vec![b_p];
                if self.ptr_has_int_to_ptr_of_val(Some(*vec_v)) {
                    let resolve_num = jsast::if_else(
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::type_of(p_id.clone()),
                            jsast::string("number"),
                        ),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(p_name.clone()),
                            shim_call(ShimHelper::ResolveAddr, vec![p_id.clone(), jsast::num(1)]),
                        )],
                        vec![jsast::if_(
                            jsast::binary(
                                jsast::BinOp::StrictEq,
                                jsast::type_of(jsast::member(p_id.clone(), mires_jsast::ptr::BUF)),
                                jsast::string("number"),
                            ),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::ident(p_name),
                                shim_call(
                                    ShimHelper::ResolveAddr,
                                    vec![
                                        jsast::binary(
                                            jsast::BinOp::UShr,
                                            jsast::binary(
                                                jsast::BinOp::Add,
                                                jsast::member(p_id.clone(), mires_jsast::ptr::BUF),
                                                jsast::member(p_id.clone(), mires_jsast::ptr::OFF),
                                            ),
                                            jsast::num(0),
                                        ),
                                        jsast::num(1),
                                    ],
                                ),
                            )],
                        )],
                    );
                    branch.push(resolve_num);
                }
                branch.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(s_name),
                    shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            jsast::member(p_id.clone(), mires_jsast::ptr::BUF),
                            jsast::member(p_id, mires_jsast::ptr::OFF),
                            len.clone(),
                        ],
                    ),
                ));
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::StrictNe, len, jsast::num(0)),
                    branch,
                ));
                let obj = self.native_str_obj(s_id, jsast::member(inner, "cap"));
                Ok(Some(Lowered::Value(setup, obj)))
            }
            StandardOperation::NativeStrIntoBytes => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let vec_is_native = match result {
                    NativeStrResult::Typed(res_ty) => {
                        self.heap().is_native_vec_ty(self.table, res_ty)
                    }
                    NativeStrResult::Unused => {
                        self.heap().native_vec_enabled() && !self.heap().has_disqualified_vecs()
                    }
                };
                let helper = if vec_is_native {
                    ShimHelper::NstrIntoNvec
                } else {
                    ShimHelper::NstrIntoVec
                };
                Ok(Some(Lowered::value(shim_call(helper, vec![s]))))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    fn is_known_ascii_str_val(&self, mut s_v: ValueId) -> bool {
        if self.is_known_ascii(s_v) {
            return true;
        }
        for _ in 0..6 {
            let Some(def) = self.def_of(s_v) else {
                return false;
            };
            match &def.kind {
                mires_jir_ssa::repr::OpKind::Copy(src)
                | mires_jir_ssa::repr::OpKind::Move(src)
                | mires_jir_ssa::repr::OpKind::Cast {
                    kind: mires_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    s_v = *src;
                    if self.is_known_ascii(s_v) {
                        return true;
                    }
                }
                mires_jir_ssa::repr::OpKind::BorrowView {
                    root: mires_jir_ssa::repr::Root::Value(src),
                    path,
                    mutable: false,
                } if path.is_empty() => {
                    s_v = *src;
                    if self.is_known_ascii(s_v) {
                        return true;
                    }
                }
                mires_jir_ssa::repr::OpKind::Call {
                    args,
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::NativeStrAsStr,
                        ),
                    ..
                } if args.len() == 1 => {
                    return self.is_known_ascii_nstr_ref(args[0]);
                }
                _ => return false,
            }
        }
        false
    }

    fn fold_const_native_str(&self, folded: String) -> Lowered {
        let encoded = if self.is_host_utf16() {
            folded
        } else {
            crate::lower::bstr::byte_string(&folded)
        };
        let cap_len = encoded.encode_utf16().count();
        Lowered::value(self.native_str_obj(jsast::string(encoded), jsast::num(cap_len as f64)))
    }

    fn lower_native_str_transform(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrToAsciiLowercase => {
                let [s_v] = args else {
                    return Ok(None);
                };
                if let Some(text) = self.const_utf8_str(*s_v) {
                    return Ok(Some(self.fold_const_native_str(text.to_ascii_lowercase())));
                }
                let s = self.expr_of(*s_v)?;
                if self.is_known_ascii_str_val(*s_v) {
                    let mut setup = Vec::new();
                    let converted = jsast::method_call(s, "toLowerCase", Vec::new());
                    let obj = self.native_str_obj_from_expr(converted, &mut setup);
                    return Ok(Some(Lowered::Value(setup, obj)));
                }
                Ok(Some(Lowered::value(shim_call(
                    ShimHelper::NstrAsciiLower,
                    vec![s],
                ))))
            }
            StandardOperation::NativeStrToAsciiUppercase => {
                let [s_v] = args else {
                    return Ok(None);
                };
                if let Some(text) = self.const_utf8_str(*s_v) {
                    return Ok(Some(self.fold_const_native_str(text.to_ascii_uppercase())));
                }
                let s = self.expr_of(*s_v)?;
                if self.is_known_ascii_str_val(*s_v) {
                    let mut setup = Vec::new();
                    let converted = jsast::method_call(s, "toUpperCase", Vec::new());
                    let obj = self.native_str_obj_from_expr(converted, &mut setup);
                    return Ok(Some(Lowered::Value(setup, obj)));
                }
                Ok(Some(Lowered::value(shim_call(
                    ShimHelper::NstrAsciiUpper,
                    vec![s],
                ))))
            }
            StandardOperation::NativeStrRepeat => {
                let [s_v, n_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let n = self.expr_of(*n_v)?;
                Ok(Some(Lowered::value(shim_call(
                    ShimHelper::NstrRepeat,
                    vec![s, n],
                ))))
            }
            StandardOperation::StrToLowercase | StandardOperation::StrToUppercase => {
                let [s_v] = args else {
                    return Ok(None);
                };
                if let Some(text) = self.const_utf8_str(*s_v) {
                    let folded = if operation == StandardOperation::StrToLowercase {
                        text.to_lowercase()
                    } else {
                        text.to_uppercase()
                    };
                    return Ok(Some(self.fold_const_native_str(folded)));
                }
                let s = self.expr_of(*s_v)?;
                let converted = if self.is_host_utf16() || self.is_known_ascii_str_val(*s_v) {
                    let method = if operation == StandardOperation::StrToLowercase {
                        "toLowerCase"
                    } else {
                        "toUpperCase"
                    };
                    jsast::method_call(s, method, Vec::new())
                } else {
                    let helper = if operation == StandardOperation::StrToLowercase {
                        ShimHelper::BstrToLowercase
                    } else {
                        ShimHelper::BstrToUppercase
                    };
                    shim_call(helper, vec![s])
                };
                let mut setup = Vec::new();
                let obj = self.native_str_obj_from_expr(converted, &mut setup);
                Ok(Some(Lowered::Value(setup, obj)))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    /// Lowers authenticated `alloc::slice::Join::join`, `alloc::slice::Concat::concat`
    /// (`&[String]` / `&[&str]`), and fused `NativeStrFromVec(alloc::str::join_generic_copy(slice,
    /// sep))` directly in JS under both `HostUtf16` and `Bytes` (`NativeString`) modes, avoiding
    /// intermediate UTF-8 `Vec<u8>` buffer copies and `TextEncoder`/`TextDecoder` churn.
    pub(super) fn try_lower_str_slice_join_call(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        callee: &mires_jir_ssa::repr::RCallee,
        args: &[ValueId],
        track_caller: mires_object::jir::origin::CallerLocation,
        semantic: &mires_object::jir::semantic::CallSemantic,
    ) -> Res<Option<Lowered>> {
        use crate::analysis::host_str_region::{
            classify_str_slice_join_call, find_fused_str_joins, StrJoinKind,
        };
        use mires_jir_ssa::repr::{OpKind, RCallee};
        use mires_object::jir::semantic::{CallSemantic, CastKind};

        if !self.heap().native_string_enabled() || self.is_fat_str() || track_caller.is_tracked() {
            return Ok(None);
        }
        // Case 1: Fused `NativeStrFromVec(join_generic_copy_result)` — the operand already holds
        // the joined UTF-16 JS string produced by Case 3 below; wrap it in `{ s }`.
        // Gate on the `join_generic_copy` callee's ABI status (not `NativeStrFromVec`'s), so
        // Cases 1 and 3 always agree on whether the fused pair is intercepted.
        if matches!(
            semantic,
            CallSemantic::Standard(StandardOperation::NativeStrFromVec)
        ) {
            let ([vec_v], Some(res_v)) = (args, op.result) else {
                return Ok(None);
            };
            // O(1) pre-filter: only scan the function if `vec_v` traces to `join_generic_copy`.
            let mut cur = *vec_v;
            let mut maybe_join = false;
            for _ in 0..8 {
                let Some(def) = self.def_of(cur) else {
                    break;
                };
                match &def.kind {
                    OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => cur = *src,
                    OpKind::Call {
                        callee: c,
                        args: a,
                        track_caller: tc,
                        ..
                    } if !tc.is_tracked()
                        && matches!(
                            classify_str_slice_join_call(c, a, def.result, self.func, self.interns),
                            Some(StrJoinKind::JoinGenericCopyBytes { .. })
                        ) =>
                    {
                        maybe_join = true;
                        break;
                    }
                    _ => break,
                }
            }
            if !maybe_join {
                return Ok(None);
            }
            let fused = find_fused_str_joins(self.func, self.interns);
            let Some(&join_item) = fused.from_vec_calls.get(&res_v) else {
                return Ok(None);
            };
            if self
                .abi_plan()
                .is_some_and(|abi| abi.call_signature(join_item).is_some())
            {
                return Ok(None);
            }
            let mut setup = Vec::new();
            let s_expr = self.expr_of(*vec_v)?;
            let obj = self.native_str_obj_from_expr(s_expr, &mut setup);
            return Ok(Some(Lowered::Value(setup, obj)));
        }

        // Case 2 & 3: Direct `Join::join` (`SliceJoinStr`) or fused `alloc::str::join_generic_copy`.
        let RCallee::Direct { item, .. } = callee else {
            return Ok(None);
        };
        if self
            .abi_plan()
            .is_some_and(|abi| abi.call_signature(*item).is_some())
        {
            return Ok(None);
        }
        let Some(kind) =
            classify_str_slice_join_call(callee, args, op.result, self.func, self.interns)
        else {
            return Ok(None);
        };
        match (kind, args) {
            (StrJoinKind::SliceConcatStr { elem }, [slice_v]) => {
                self.lower_str_slice_join_body(*slice_v, StrJoinSep::Empty, elem, true)
            }
            (StrJoinKind::SliceJoinStr { elem }, [slice_v, sep_v]) => {
                self.lower_str_slice_join_body(*slice_v, StrJoinSep::StrVal(*sep_v), elem, true)
            }
            (StrJoinKind::JoinGenericCopyBytes { elem }, [slice_v, sep_v]) => {
                let Some(res_v) = op.result else {
                    return Ok(None);
                };
                let fused = find_fused_str_joins(self.func, self.interns);
                let Some(&(fused_elem, sep_str_opt)) = fused.join_calls.get(&res_v) else {
                    return Ok(None);
                };
                debug_assert_eq!(fused_elem, elem);
                let sep = match sep_str_opt {
                    Some(sep_str) => StrJoinSep::StrVal(sep_str),
                    None => StrJoinSep::ByteSliceVal(*sep_v),
                };
                self.lower_str_slice_join_body(*slice_v, sep, elem, false)
            }
            _ => Ok(None),
        }
    }

    fn const_utf8_bytes(&self, mut v: ValueId) -> Option<String> {
        use mires_jir_ssa::repr::{OpKind, Root};
        use mires_object::jir::semantic::{CastKind, ConstTree};
        use mires_object::jir::types::IntWidth;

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
                    match cur {
                        ConstTree::Str(id) => return self.interns.str(*id).map(str::to_owned),
                        ConstTree::SliceAddress { length: 0, .. } => return Some(String::new()),
                        ConstTree::Slice(elems) | ConstTree::Aggregate(elems) => {
                            let mut bytes = Vec::with_capacity(elems.len());
                            for el in elems {
                                let ConstTree::Scalar {
                                    bits,
                                    width: IntWidth::W8,
                                } = el
                                else {
                                    return None;
                                };
                                bytes.push(*bits as u8);
                            }
                            return String::from_utf8(bytes).ok();
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn lower_str_slice_join_body(
        &mut self,
        slice_v: ValueId,
        sep: StrJoinSep,
        elem: crate::analysis::host_str_region::StrJoinElemKind,
        wrap_native_str: bool,
    ) -> Res<Option<Lowered>> {
        use crate::analysis::host_str_region::StrJoinElemKind;
        use mires_jsast::ptr;

        enum SepMode {
            ConstLit(String),
            StrExpr(jsast::Expr),
            ByteSliceExpr(jsast::Expr),
        }

        let mut setup = Vec::new();
        // Evaluate arguments eagerly in Rust left-to-right order before branching on slice length.
        let sl_expr = self.expr_of(slice_v)?;
        let sl = self.bind_atom(&mut setup, sl_expr).into_expr();
        let sep_mode = match sep {
            StrJoinSep::Empty => SepMode::ConstLit(String::new()),
            StrJoinSep::StrVal(sep_v) => {
                if let Some(lit) = self.const_utf8_str(sep_v) {
                    SepMode::ConstLit(lit.to_owned())
                } else {
                    let e = self.expr_of(sep_v)?;
                    SepMode::StrExpr(self.bind_atom(&mut setup, e).into_expr())
                }
            }
            StrJoinSep::ByteSliceVal(sep_v) => {
                if let Some(lit) = self.const_utf8_bytes(sep_v) {
                    SepMode::ConstLit(lit)
                } else {
                    let e = self.expr_of(sep_v)?;
                    SepMode::ByteSliceExpr(self.bind_atom(&mut setup, e).into_expr())
                }
            }
        };

        let (bind_n, n_id) = self.temp(ptr::slot_len(sl.clone()));
        setup.push(bind_n);
        let (decl_out, out_name) = self.temp_var(jsast::string(""));
        setup.push(decl_out);
        let out_id = jsast::id(out_name.clone());

        let elem_str = |raw: jsast::Expr| match elem {
            StrJoinElemKind::OwnedString => jsast::member(raw, "s"),
            StrJoinElemKind::StrRef => raw,
        };

        let (bind_b, b_id) = self.temp(ptr::slot_buf(sl.clone()));
        let (bind_o, o_id) = self.temp(ptr::slot_off(sl));
        let first_elem = elem_str(jsast::index(b_id.clone(), o_id.clone()));

        let mut multi_stmts = Vec::new();
        let is_host_utf16 = self.is_host_utf16();
        let sep_in_loop: Option<jsast::Expr> = match sep_mode {
            SepMode::ConstLit(s) if s.is_empty() => None,
            SepMode::ConstLit(s) => {
                if is_host_utf16 {
                    Some(jsast::string(s))
                } else {
                    Some(jsast::string(crate::lower::bstr::byte_string(&s)))
                }
            }
            SepMode::StrExpr(e) => Some(e),
            SepMode::ByteSliceExpr(raw) => {
                // Convert `&[u8]` separator only when `n > 1`, with a zero-allocation fast path
                // for empty and single-byte separators (`" "`, `","`, `"\n"`, ...).
                let sb = ptr::slot_buf(raw.clone());
                let so = ptr::slot_off(raw.clone());
                let slen = ptr::slot_len(raw);
                let (bind_sb, sb_id) = self.temp(sb);
                let (bind_so, so_id) = self.temp(so);
                let (bind_sl, sl_id) = self.temp(slen);
                multi_stmts.push(bind_sb);
                multi_stmts.push(bind_so);
                multi_stmts.push(bind_sl);
                let first_byte = jsast::index(sb_id.clone(), so_id.clone());
                let single_char = jsast::method_call(
                    jsast::id("String"),
                    "fromCharCode",
                    vec![first_byte.clone()],
                );
                let bstr_bytes = shim_call(ShimHelper::BstrOf, vec![sb_id, so_id, sl_id.clone()]);
                let (is_single_fast, full_sep) = if is_host_utf16 {
                    (
                        jsast::binary(
                            jsast::BinOp::And,
                            jsast::binary(jsast::BinOp::StrictEq, sl_id.clone(), jsast::num(1)),
                            jsast::binary(jsast::BinOp::Lt, first_byte, jsast::num(128)),
                        ),
                        shim_call(ShimHelper::BstrOut, vec![bstr_bytes]),
                    )
                } else {
                    (
                        jsast::binary(jsast::BinOp::StrictEq, sl_id.clone(), jsast::num(1)),
                        bstr_bytes,
                    )
                };
                let decoded = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, sl_id, jsast::num(0)),
                    jsast::string(""),
                    jsast::cond(is_single_fast, single_char, full_sep),
                );
                let (bind_sep, sep_id) = self.temp(decoded);
                multi_stmts.push(bind_sep);
                Some(sep_id)
            }
        };

        let (decl_i, i_name) = self.temp_var(jsast::num(1));
        let i_id = jsast::id(i_name.clone());
        multi_stmts.push(decl_i);
        let cur_elem = elem_str(jsast::index(
            b_id,
            jsast::binary(jsast::BinOp::Add, o_id, i_id.clone()),
        ));
        let appended = match sep_in_loop {
            Some(sep_expr) => jsast::binary(
                jsast::BinOp::Add,
                jsast::binary(jsast::BinOp::Add, out_id.clone(), sep_expr),
                cur_elem,
            ),
            None => jsast::binary(jsast::BinOp::Add, out_id.clone(), cur_elem),
        };
        multi_stmts.push(jsast::while_(
            jsast::binary(jsast::BinOp::Lt, i_id.clone(), n_id.clone()),
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident(out_name.clone()), appended),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(i_name),
                    jsast::binary(jsast::BinOp::Add, i_id, jsast::num(1)),
                ),
            ],
        ));

        let non_empty_body = vec![
            bind_b,
            bind_o,
            jsast::assign_stmt(jsast::AssignTarget::ident(out_name), first_elem),
            jsast::if_(
                jsast::binary(jsast::BinOp::Gt, n_id.clone(), jsast::num(1)),
                multi_stmts,
            ),
        ];
        setup.push(jsast::if_(
            jsast::binary(jsast::BinOp::StrictNe, n_id, jsast::num(0)),
            non_empty_body,
        ));

        let result_expr = if wrap_native_str {
            self.native_str_obj_from_expr(out_id, &mut setup)
        } else {
            out_id
        };
        Ok(Some(Lowered::Value(setup, result_expr)))
    }

    /// Lowers `String::from_utf16`, `String::from_utf16_lossy`, `str::encode_utf16`,
    /// `EncodeUtf16::{next, size_hint, count}`, `Vec<u16>::{from_iter, extend}(EncodeUtf16)`,
    /// `str::{replace, replacen}`, and `str::chars` / `Chars::{next, next_back, count, as_str, size_hint}`.
    pub(super) fn lower_utf16_str_call(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        operation: StandardOperation,
        callee: &mires_jir_ssa::repr::RCallee,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if let mires_jir_ssa::repr::RCallee::Direct { item, .. } = callee {
            if self.abi_plan().is_some_and(|abi| {
                abi.call_signature(*item)
                    .is_some_and(|sig| sig.result.is_some())
            }) {
                return Ok(None);
            }
        }
        match operation {
            StandardOperation::StrFromUtf16 => self.lower_str_from_utf16(op, args),
            StandardOperation::StrEncodeUtf16 => self.lower_str_encode_utf16(op, args),
            StandardOperation::EncodeUtf16Next => self.lower_encode_utf16_next(op, args),
            StandardOperation::EncodeUtf16SizeHint => self.lower_encode_utf16_size_hint(op, args),
            StandardOperation::EncodeUtf16Count => self.lower_encode_utf16_count(args),
            StandardOperation::VecFromEncodeUtf16 => self.lower_vec_from_encode_utf16(op, args),
            StandardOperation::VecExtendEncodeUtf16 => self.lower_vec_extend_encode_utf16(args),
            StandardOperation::StrFromUtf16Lossy => self.lower_str_from_utf16_lossy(args),
            StandardOperation::StrReplace | StandardOperation::StrReplacen => {
                self.lower_str_replace(operation, args)
            }
            StandardOperation::StrChars => self.lower_str_chars(op, args),
            StandardOperation::CharsNext | StandardOperation::CharsNextBack => {
                self.lower_chars_next(op, operation, args)
            }
            StandardOperation::CharsCount => self.lower_chars_count(args),
            StandardOperation::CharsAsStr => self.lower_chars_as_str(args),
            StandardOperation::CharsSizeHint => self.lower_chars_size_hint(op, args),
            _ => Ok(None),
        }
    }

    fn lower_str_from_utf16(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.heap().native_string_enabled() || self.is_fat_str() {
            return Ok(None);
        }
        let [slice_v] = args else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            return Ok(None);
        };
        let res_ty = self.ty_of(result)?;
        let peeled = self.table.peeled(res_ty);
        let variants = self.table.variants(peeled);
        let ok_idx = variants
            .iter()
            .position(|v| value::variant_name(self.interns, v) == "Ok");
        let err_idx = variants
            .iter()
            .position(|v| value::variant_name(self.interns, v) == "Err");
        let (Some(ok_i), Some(err_i)) = (ok_idx, err_idx) else {
            return Ok(None);
        };
        let Some(ok_field) = variants[ok_i].fields.first() else {
            return Ok(None);
        };
        let Some(ok_key) = value::key_name(self.interns, ok_field.key) else {
            return Ok(None);
        };
        let Some(err_field) = variants[err_i].fields.first() else {
            return Ok(None);
        };
        let Some(err_key) = value::key_name(self.interns, err_field.key) else {
            return Ok(None);
        };
        let Some(err_payload) = self.build_from_utf16_error_val(err_field.ty) else {
            return Ok(None);
        };
        if self.utf16_str_enabled() {
            if let Some(&vec_ref_v) = self.utf16_chains.typed_array_as_slice_vec_refs.get(slice_v) {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(vec_ref_v)?;
                let v = self.bind_atom(&mut setup, v_expr).into_expr();
                let helper = if self.is_host_utf16() {
                    ShimHelper::HstrFromUtf16
                } else {
                    ShimHelper::BstrFromUtf16
                };
                let call = shim_call(
                    helper,
                    vec![
                        jsast::member(v.clone(), "buf"),
                        jsast::num(0),
                        jsast::member(v, "len"),
                    ],
                );
                let (bind_s, s_id) = self.temp(call);
                setup.push(bind_s);
                let nstr = self.native_str_obj(s_id.clone(), jsast::member(s_id.clone(), "length"));
                let Some(ok_val) = value::enum_value(
                    self.table,
                    self.interns,
                    res_ty,
                    ok_i as u32,
                    vec![(ok_key, nstr)],
                ) else {
                    return Ok(None);
                };
                let Some(err_val) = value::enum_value(
                    self.table,
                    self.interns,
                    res_ty,
                    err_i as u32,
                    vec![(err_key, err_payload)],
                ) else {
                    return Ok(None);
                };
                let cond = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, s_id, jsast::null()),
                    err_val,
                    ok_val,
                );
                return Ok(Some(Lowered::Value(setup, cond)));
            }
            let mut setup = Vec::new();
            let slice_expr = self.expr_of(*slice_v)?;
            let sl = self.bind_atom(&mut setup, slice_expr).into_expr();
            let ok_val = if self.is_host_utf16() {
                let nstr = self.native_str_obj(sl.clone(), jsast::member(sl.clone(), "length"));
                let Some(v) = value::enum_value(
                    self.table,
                    self.interns,
                    res_ty,
                    ok_i as u32,
                    vec![(ok_key, nstr)],
                ) else {
                    return Ok(None);
                };
                v
            } else {
                let (bind_b, b_id) = self.temp(shim_call(ShimHelper::BstrIn, vec![sl.clone()]));
                let nstr = self.native_str_obj(b_id.clone(), jsast::member(b_id, "length"));
                let Some(ok_e) = value::enum_value(
                    self.table,
                    self.interns,
                    res_ty,
                    ok_i as u32,
                    vec![(ok_key, nstr)],
                ) else {
                    return Ok(None);
                };
                let Some(err_e) = value::enum_value(
                    self.table,
                    self.interns,
                    res_ty,
                    err_i as u32,
                    vec![(err_key, err_payload)],
                ) else {
                    return Ok(None);
                };
                let res_name = self.alloc_temp();
                let res_id = jsast::id(res_name.clone());
                setup.push(jsast::if_else(
                    shim_call(ShimHelper::HstrIsWellFormed, vec![sl]),
                    vec![
                        bind_b,
                        jsast::assign_stmt(jsast::AssignTarget::ident(res_name.clone()), ok_e),
                    ],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(res_name),
                        err_e,
                    )],
                ));
                return Ok(Some(Lowered::Value(setup, res_id)));
            };
            let Some(err_val) = value::enum_value(
                self.table,
                self.interns,
                res_ty,
                err_i as u32,
                vec![(err_key, err_payload)],
            ) else {
                return Ok(None);
            };
            let cond = jsast::cond(
                shim_call(ShimHelper::HstrIsWellFormed, vec![sl]),
                ok_val,
                err_val,
            );
            return Ok(Some(Lowered::Value(setup, cond)));
        }
        let mut setup = Vec::new();
        let slice_expr = self.expr_of(*slice_v)?;
        let sl = self.bind_atom(&mut setup, slice_expr).into_expr();
        let helper = if self.is_host_utf16() {
            ShimHelper::HstrFromUtf16
        } else {
            ShimHelper::BstrFromUtf16
        };
        let call = shim_call(
            helper,
            vec![
                mires_jsast::ptr::slot_buf(sl.clone()),
                mires_jsast::ptr::slot_off(sl.clone()),
                mires_jsast::ptr::slot_len(sl),
            ],
        );
        let (bind_s, s_id) = self.temp(call);
        setup.push(bind_s);
        let nstr = self.native_str_obj(s_id.clone(), jsast::member(s_id.clone(), "length"));
        let Some(ok_val) = value::enum_value(
            self.table,
            self.interns,
            res_ty,
            ok_i as u32,
            vec![(ok_key, nstr)],
        ) else {
            return Ok(None);
        };
        let Some(err_val) = value::enum_value(
            self.table,
            self.interns,
            res_ty,
            err_i as u32,
            vec![(err_key, err_payload)],
        ) else {
            return Ok(None);
        };
        let cond = jsast::cond(
            jsast::binary(jsast::BinOp::StrictEq, s_id, jsast::null()),
            err_val,
            ok_val,
        );
        Ok(Some(Lowered::Value(setup, cond)))
    }

    /// Lowers a verified `OpKind::Aggregate` constructing `EncodeUtf16<'_>` directly from `s_v`
    /// (`str::chars()` / patched 3-field `Chars { s, start: 0, end: len(s) }` + `extra == 0`) into
    /// the exact `{ chars: { s: s_host, start: 0, end: s_host.length }, extra: 0 }` object expected
    /// by intercepted `EncodeUtf16::{next, size_hint, count}` and `Vec::{from_iter, extend}`.
    pub(in crate::lower::js) fn lower_str_encode_utf16_aggregate_expr(
        &mut self,
        res_ty: mires_object::jir::semantic::TypeId,
        s_v: ValueId,
    ) -> Res<Option<jsast::Expr>> {
        let Some(keys) = self.encode_utf16_layout_keys(res_ty) else {
            return Ok(None);
        };
        let s_expr = self.expr_of(s_v)?;
        let s_host = if self.is_host_utf16()
            || self.is_known_ascii_str_val(s_v)
            || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
        {
            s_expr
        } else {
            shim_call(ShimHelper::BstrOut, vec![s_expr])
        };
        let (setup_expr, s_id) = match s_host {
            jsast::Expr::Ident(_) | jsast::Expr::Str(_) => (None, s_host),
            other => {
                let tmp = self.alloc_temp();
                (
                    Some(jsast::assign(
                        jsast::AssignTarget::ident(tmp.clone()),
                        other,
                    )),
                    jsast::id(tmp),
                )
            }
        };
        let chars_obj = jsast::object_of(vec![
            (keys.str_field, s_id.clone()),
            (keys.start, jsast::num(0)),
            (keys.end, jsast::member(s_id, "length")),
        ]);
        let iter_obj = jsast::object(vec![(keys.chars, chars_obj), (keys.extra, jsast::num(0))]);
        Ok(Some(match setup_expr {
            Some(bind) => jsast::seq(vec![bind, iter_obj]),
            None => iter_obj,
        }))
    }

    fn lower_str_encode_utf16(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [s_v] = args else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            if self.is_host_utf16() || (self.heap().native_string_enabled() && !self.is_fat_str()) {
                let s_expr = self.expr_of(*s_v)?;
                let mut setup = Vec::new();
                if !jsast::is_droppable(&s_expr) {
                    setup.push(jsast::expr_stmt(s_expr));
                }
                return Ok(Some(Lowered::Done(setup)));
            }
            return Ok(None);
        };
        // Fused fast path: when `s.encode_utf16()` is consumed solely by `VecFromEncodeUtf16`,
        // `VecExtendEncodeUtf16`, or `EncodeUtf16Count` (in either `Bytes` or `HostUtf16` mode),
        // elide iterator object allocation completely.
        if !self.is_fat_str()
            && ((self.heap().native_vec_enabled()
                && self.encode_utf16_consumed_only_by_vec_op(result))
                || self.encode_utf16_consumed_only_by_count(result))
        {
            return Ok(Some(Lowered::value(jsast::undefined())));
        }
        if !self.can_intercept_encode_utf16(result) {
            return Ok(None);
        }
        let res_ty = self.ty_of(result)?;
        let Some(keys) = self.encode_utf16_layout_keys(res_ty) else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let s_expr = self.expr_of(*s_v)?;
        let s_host = if self.is_host_utf16()
            || self.is_known_ascii_str_val(*s_v)
            || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
        {
            s_expr
        } else {
            shim_call(ShimHelper::BstrOut, vec![s_expr])
        };
        let s = self.bind_atom(&mut setup, s_host).into_expr();
        let chars_obj = jsast::object_of(vec![
            (keys.str_field, s.clone()),
            (keys.start, jsast::num(0)),
            (keys.end, jsast::member(s, "length")),
        ]);
        let iter_obj = jsast::object(vec![(keys.chars, chars_obj), (keys.extra, jsast::num(0))]);
        Ok(Some(Lowered::Value(setup, iter_obj)))
    }

    fn lower_encode_utf16_next(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [iter_ref_v] = args else {
            return Ok(None);
        };
        if !self.can_intercept_encode_utf16(*iter_ref_v) {
            return Ok(None);
        }
        let iter_ty = self.peel_ref_pointee(self.ty_of(*iter_ref_v)?)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            let mut setup = Vec::new();
            let iter_expr = self.expr_of(*iter_ref_v)?;
            let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
            let (bind_c, c_id) = self.temp(jsast::member(iter_id, keys.chars));
            setup.push(bind_c);
            let (bind_i, i_id) = self.temp(jsast::member(c_id.clone(), keys.start));
            setup.push(bind_i);
            setup.push(jsast::if_(
                jsast::binary(
                    jsast::BinOp::Lt,
                    i_id.clone(),
                    jsast::member(c_id.clone(), keys.end),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(c_id, keys.start),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(jsast::BinOp::Add, i_id, jsast::num(1)),
                        jsast::num(0),
                    ),
                )],
            ));
            return Ok(Some(Lowered::Done(setup)));
        };
        let Some((none_idx, (some_idx, some_key))) = self.option_variants(result)? else {
            return Ok(None);
        };
        let res_ty = self.ty_of(result)?;
        let Some(none_val) =
            value::enum_value(self.table, self.interns, res_ty, none_idx, Vec::new())
        else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_ref_v)?;
        let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id, keys.chars));
        setup.push(bind_c);
        let (bind_i, i_id) = self.temp(jsast::member(c_id.clone(), keys.start));
        setup.push(bind_i);
        let unit = jsast::method_call(
            jsast::member(c_id.clone(), keys.str_field),
            "charCodeAt",
            vec![i_id.clone()],
        );
        let Some(some_val) = value::enum_value(
            self.table,
            self.interns,
            res_ty,
            some_idx,
            vec![(some_key, unit)],
        ) else {
            return Ok(None);
        };
        let r_name = self.alloc_temp();
        let r_id = jsast::id(r_name.clone());
        setup.push(jsast::if_else(
            jsast::binary(
                jsast::BinOp::Lt,
                i_id.clone(),
                jsast::member(c_id.clone(), keys.end),
            ),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::member(c_id, keys.start),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(jsast::BinOp::Add, i_id, jsast::num(1)),
                        jsast::num(0),
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident(r_name.clone()), some_val),
            ],
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(r_name),
                none_val,
            )],
        ));
        Ok(Some(Lowered::Value(setup, r_id)))
    }

    fn lower_encode_utf16_size_hint(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [iter_ref_v] = args else {
            return Ok(None);
        };
        if !self.can_intercept_encode_utf16(*iter_ref_v) {
            return Ok(None);
        }
        let iter_ty = self.peel_ref_pointee(self.ty_of(*iter_ref_v)?)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            let iter_expr = self.expr_of(*iter_ref_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&iter_expr) {
                setup.push(jsast::expr_stmt(iter_expr));
            }
            return Ok(Some(Lowered::Done(setup)));
        };
        let Some((opt_ty, some_idx, some_key)) = self.size_hint_some_layout(result)? else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_ref_v)?;
        let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id, keys.chars));
        setup.push(bind_c);
        let rem_expr = jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(c_id.clone(), keys.end),
                jsast::member(c_id, keys.start),
            ),
            jsast::num(0),
        );
        let (bind_rem, rem_id) = self.temp(rem_expr);
        setup.push(bind_rem);
        let Some(some_rem) = value::enum_value(
            self.table,
            self.interns,
            opt_ty,
            some_idx,
            vec![(some_key, rem_id.clone())],
        ) else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(
            setup,
            jsast::array(vec![rem_id, some_rem]),
        )))
    }

    fn lower_encode_utf16_count(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [iter_v] = args else {
            return Ok(None);
        };
        if !self.is_fat_str() {
            if let Some(s_v) = self.direct_encode_utf16_str_arg_for_count(*iter_v) {
                let mut setup = Vec::new();
                let s_expr = self.expr_of(s_v)?;
                if self.is_host_utf16()
                    || self.is_known_ascii_str_val(s_v)
                    || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
                {
                    return Ok(Some(Lowered::Value(setup, jsast::member(s_expr, "length"))));
                }
                let s_id = self.bind_atom(&mut setup, s_expr).into_expr();
                let count = jsast::cond(
                    shim_call(ShimHelper::BstrIsAscii, vec![s_id.clone()]),
                    jsast::member(s_id.clone(), "length"),
                    jsast::member(shim_call(ShimHelper::BstrOut, vec![s_id]), "length"),
                );
                return Ok(Some(Lowered::Value(setup, count)));
            }
        }
        if !self.can_intercept_encode_utf16(*iter_v) {
            return Ok(None);
        }
        let iter_ty = self.ty_of(*iter_v)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_v)?;
        let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id, keys.chars));
        setup.push(bind_c);
        let count = jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(c_id.clone(), keys.end),
                jsast::member(c_id, keys.start),
            ),
            jsast::num(0),
        );
        Ok(Some(Lowered::Value(setup, count)))
    }

    fn lower_vec_from_encode_utf16(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let vec_is_native = op.result.is_some_and(|r| {
            self.ty_of(r)
                .is_ok_and(|vt| self.heap().is_native_vec_ty(self.table, vt))
        });
        if !vec_is_native || self.is_fat_str() {
            return Ok(None);
        }
        let [iter_v] = args else {
            return Ok(None);
        };
        let use_utf16_str_vec = self.utf16_str_enabled()
            && !op
                .result
                .is_some_and(|r| self.utf16_chains.typed_array_u16_values.contains(&r));
        if use_utf16_str_vec {
            let mut setup = Vec::new();
            let Some(s_id) = self.lower_encode_utf16_as_host_str(*iter_v, &mut setup)? else {
                return Ok(None);
            };
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![
                    ("buf", s_id.clone()),
                    ("len", jsast::member(s_id, "length")),
                ]),
            )));
        }
        if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
            let mut setup = Vec::new();
            let s_expr = self.expr_of(s_v)?;
            let helper = if self.is_host_utf16()
                || self.is_known_ascii_str_val(s_v)
                || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
            {
                ShimHelper::HstrToU16Vec
            } else {
                ShimHelper::BstrToU16Vec
            };
            let s_id = self.bind_atom(&mut setup, s_expr).into_expr();
            let call = shim_call(
                helper,
                vec![
                    s_id.clone(),
                    jsast::num(0),
                    jsast::member(s_id, "length"),
                    jsast::num(0),
                ],
            );
            return Ok(Some(Lowered::Value(setup, call)));
        }
        if !self.can_intercept_encode_utf16(*iter_v) {
            return Ok(None);
        }
        let iter_ty = self.ty_of(*iter_v)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_v)?;
        let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), keys.chars));
        setup.push(bind_c);
        // `c.<str_field>` is already a host UTF-16 JS string (even in `Bytes` mode, because
        // `lower_str_encode_utf16` already decoded it via `BstrOut`).
        let call = shim_call(
            ShimHelper::HstrToU16Vec,
            vec![
                jsast::member(c_id.clone(), keys.str_field),
                jsast::member(c_id.clone(), keys.start),
                jsast::member(c_id, keys.end),
                jsast::member(iter_id, keys.extra),
            ],
        );
        Ok(Some(Lowered::Value(setup, call)))
    }

    fn lower_vec_extend_encode_utf16(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [vec_ref_v, iter_v] = args else {
            return Ok(None);
        };
        let vec_is_native = self
            .ty_of(*vec_ref_v)
            .ok()
            .and_then(|t| value::pointee_of(self.table, t))
            .is_some_and(|vt| self.heap().is_native_vec_ty(self.table, vt));
        if !vec_is_native || self.is_fat_str() {
            return Ok(None);
        }
        let use_utf16_str_vec = self.utf16_str_enabled()
            && !self.utf16_chains.typed_array_u16_values.contains(vec_ref_v);
        if use_utf16_str_vec {
            // Validate eligibility before emitting vec_id setup so declined paths stay clean.
            if self.direct_encode_utf16_str_arg(*iter_v).is_none()
                && self
                    .encode_utf16_layout_keys(self.ty_of(*iter_v)?)
                    .is_none()
            {
                return Ok(None);
            }
            let mut setup = Vec::new();
            let vec_expr = self.expr_of(*vec_ref_v)?;
            let vec_id = self.bind_atom(&mut setup, vec_expr).into_expr();
            let Some(s_id) = self.lower_encode_utf16_as_host_str(*iter_v, &mut setup)? else {
                return Ok(None);
            };
            setup.push(jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::member(vec_id.clone(), "buf"),
                s_id.clone(),
            )));
            setup.push(jsast::assign_stmt(
                jsast::AssignTarget::member(vec_id.clone(), "len"),
                jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::member(vec_id, "len"),
                        jsast::member(s_id, "length"),
                    ),
                    jsast::num(0),
                ),
            ));
            return Ok(Some(Lowered::Done(setup)));
        }
        if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
            let mut setup = Vec::new();
            let vec_expr = self.expr_of(*vec_ref_v)?;
            let vec_id = self.bind_atom(&mut setup, vec_expr).into_expr();
            let s_expr = self.expr_of(s_v)?;
            let helper = if self.is_host_utf16()
                || self.is_known_ascii_str_val(s_v)
                || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
            {
                ShimHelper::HstrExtendU16Vec
            } else {
                ShimHelper::BstrExtendU16Vec
            };
            let s_id = self.bind_atom(&mut setup, s_expr).into_expr();
            setup.push(jsast::expr_stmt(shim_call(
                helper,
                vec![
                    vec_id,
                    s_id.clone(),
                    jsast::num(0),
                    jsast::member(s_id, "length"),
                    jsast::num(0),
                ],
            )));
            return Ok(Some(Lowered::Done(setup)));
        }
        if !self.can_intercept_encode_utf16(*iter_v) {
            return Ok(None);
        }
        let iter_ty = self.ty_of(*iter_v)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let vec_expr = self.expr_of(*vec_ref_v)?;
        let vec_id = self.bind_atom(&mut setup, vec_expr).into_expr();
        let iter_expr = self.expr_of(*iter_v)?;
        let iter_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), keys.chars));
        setup.push(bind_c);
        setup.push(jsast::expr_stmt(shim_call(
            ShimHelper::HstrExtendU16Vec,
            vec![
                vec_id,
                jsast::member(c_id.clone(), keys.str_field),
                jsast::member(c_id.clone(), keys.start),
                jsast::member(c_id, keys.end),
                jsast::member(iter_id, keys.extra),
            ],
        )));
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers an `EncodeUtf16` value (or fused `s.encode_utf16()` source) into a JS UTF-16 string
    /// expression bound in `setup` when `utf16_str_enabled()` is active.
    fn lower_encode_utf16_as_host_str(
        &mut self,
        iter_v: ValueId,
        setup: &mut Vec<jsast::Stmt>,
    ) -> Res<Option<jsast::Expr>> {
        if let Some(s_v) = self.direct_encode_utf16_str_arg(iter_v) {
            let s_expr = self.expr_of(s_v)?;
            let s_id = if self.is_host_utf16()
                || self.is_known_ascii_str_val(s_v)
                || matches!(&s_expr, jsast::Expr::Str(lit) if lit.is_ascii())
            {
                self.bind_atom(setup, s_expr).into_expr()
            } else {
                let (bind_s, id) = self.temp(shim_call(ShimHelper::BstrOut, vec![s_expr]));
                setup.push(bind_s);
                id
            };
            return Ok(Some(s_id));
        }
        if !self.can_intercept_encode_utf16(iter_v) {
            return Ok(None);
        }
        let iter_ty = self.ty_of(iter_v)?;
        let Some(keys) = self.encode_utf16_layout_keys(iter_ty) else {
            return Ok(None);
        };
        let iter_expr = self.expr_of(iter_v)?;
        let iter_id = self.bind_atom(setup, iter_expr).into_expr();
        let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), keys.chars));
        setup.push(bind_c);
        let (bind_x, x_id) = self.temp(jsast::member(iter_id, keys.extra));
        setup.push(bind_x);
        let slice = jsast::method_call(
            jsast::member(c_id.clone(), keys.str_field),
            "slice",
            vec![
                jsast::member(c_id.clone(), keys.start),
                jsast::member(c_id, keys.end),
            ],
        );
        let full = jsast::cond(
            x_id.clone(),
            jsast::binary(
                jsast::BinOp::Add,
                jsast::method_call(jsast::id("String"), "fromCharCode", vec![x_id]),
                slice.clone(),
            ),
            slice,
        );
        let (bind_s, s_id) = self.temp(full);
        setup.push(bind_s);
        Ok(Some(s_id))
    }

    fn lower_str_from_utf16_lossy(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        if !self.heap().native_string_enabled() || self.is_fat_str() {
            return Ok(None);
        }
        let [slice_v] = args else {
            return Ok(None);
        };
        if self.utf16_str_enabled() {
            if let Some(&vec_ref_v) = self.utf16_chains.typed_array_as_slice_vec_refs.get(slice_v) {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(vec_ref_v)?;
                let v = self.bind_atom(&mut setup, v_expr).into_expr();
                let helper = if self.is_host_utf16() {
                    ShimHelper::HstrFromUtf16Lossy
                } else {
                    ShimHelper::BstrFromUtf16Lossy
                };
                let call = shim_call(
                    helper,
                    vec![
                        jsast::member(v.clone(), "buf"),
                        jsast::num(0),
                        jsast::member(v, "len"),
                    ],
                );
                let nstr = self.native_str_obj_from_expr(call, &mut setup);
                return Ok(Some(Lowered::Value(setup, nstr)));
            }
            let mut setup = Vec::new();
            let slice_expr = self.expr_of(*slice_v)?;
            let sl = self.bind_atom(&mut setup, slice_expr).into_expr();
            let wf = shim_call(ShimHelper::HstrToWellFormed, vec![sl]);
            let call = if self.is_host_utf16() {
                wf
            } else {
                shim_call(ShimHelper::BstrIn, vec![wf])
            };
            let nstr = self.native_str_obj_from_expr(call, &mut setup);
            return Ok(Some(Lowered::Value(setup, nstr)));
        }
        let mut setup = Vec::new();
        let slice_expr = self.expr_of(*slice_v)?;
        let sl = self.bind_atom(&mut setup, slice_expr).into_expr();
        let helper = if self.is_host_utf16() {
            ShimHelper::HstrFromUtf16Lossy
        } else {
            ShimHelper::BstrFromUtf16Lossy
        };
        let call = shim_call(
            helper,
            vec![
                mires_jsast::ptr::slot_buf(sl.clone()),
                mires_jsast::ptr::slot_off(sl.clone()),
                mires_jsast::ptr::slot_len(sl),
            ],
        );
        let nstr = self.native_str_obj_from_expr(call, &mut setup);
        Ok(Some(Lowered::Value(setup, nstr)))
    }

    fn lower_str_replace(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.heap().native_string_enabled() || !self.is_host_utf16() {
            return Ok(None);
        }
        let (s_v, pat_v, to_v, limit_v) = match (operation, args) {
            (StandardOperation::StrReplace, [s, pat, to]) => (*s, *pat, *to, None),
            (StandardOperation::StrReplacen, [s, pat, to, count]) => (*s, *pat, *to, Some(*count)),
            _ => return Ok(None),
        };
        if !self.is_str_val(s_v)?
            || !self.is_str_val(to_v)?
            || !(self.is_str_val(pat_v)? || self.is_char_val(pat_v)?)
        {
            return Ok(None);
        }
        let mut setup = Vec::new();
        let s = self.hold_str_val(s_v, &mut setup)?;
        let Some(pat) = self.str_needle_expr(pat_v, &mut setup)? else {
            return Ok(None);
        };
        let to = self.hold_str_val(to_v, &mut setup)?;
        let limit = match limit_v {
            Some(cnt) => self.expr_of(cnt)?,
            None => jsast::num(-1),
        };
        let replaced = shim_call(ShimHelper::HstrReplace, vec![s, pat, to, limit]);
        let nstr = self.native_str_obj_from_expr(replaced, &mut setup);
        Ok(Some(Lowered::Value(setup, nstr)))
    }

    fn lower_str_chars(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.is_host_utf16() {
            return Ok(None);
        }
        let [s_v] = args else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            return Ok(None);
        };
        let res_ty = self.ty_of(result)?;
        if !self.table.is_indirect(res_ty) || !self.is_str_val(*s_v)? {
            return Ok(None);
        }
        let mut setup = Vec::new();
        let s = self.hold_str_val(*s_v, &mut setup)?;
        let chars_obj = jsast::object_of(vec![
            ("s", s.clone()),
            ("i", jsast::num(0)),
            ("e", jsast::member(s, "length")),
        ]);
        Ok(Some(Lowered::Value(setup, chars_obj)))
    }

    fn lower_chars_next(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.is_host_utf16() {
            return Ok(None);
        }
        let [iter_ref_v] = args else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            return Ok(None);
        };
        let iter_ty = self.peel_ref_pointee(self.ty_of(*iter_ref_v)?)?;
        if !self.table.is_indirect(iter_ty) {
            return Ok(None);
        }
        let Some((none_idx, (some_idx, some_key))) = self.option_variants(result)? else {
            return Ok(None);
        };
        let res_ty = self.ty_of(result)?;
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_ref_v)?;
        let helper = if operation == StandardOperation::CharsNext {
            ShimHelper::HstrCharsNext
        } else {
            ShimHelper::HstrCharsNextBack
        };
        let (bind_cp, cp_id) = self.temp(shim_call(helper, vec![iter_expr]));
        setup.push(bind_cp);
        let (Some(none_val), Some(some_val)) = (
            value::enum_value(self.table, self.interns, res_ty, none_idx, Vec::new()),
            value::enum_value(
                self.table,
                self.interns,
                res_ty,
                some_idx,
                vec![(some_key, cp_id.clone())],
            ),
        ) else {
            return Ok(None);
        };
        let cond = jsast::cond(
            jsast::binary(jsast::BinOp::Lt, cp_id, jsast::num(0)),
            none_val,
            some_val,
        );
        Ok(Some(Lowered::Value(setup, cond)))
    }

    fn lower_chars_count(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        if !self.is_host_utf16() {
            return Ok(None);
        }
        let [iter_v] = args else {
            return Ok(None);
        };
        let iter_ty = self.ty_of(*iter_v)?;
        if !self.table.is_indirect(iter_ty) {
            return Ok(None);
        }
        let iter_expr = self.expr_of(*iter_v)?;
        Ok(Some(Lowered::value(shim_call(
            ShimHelper::HstrCharsCount,
            vec![iter_expr],
        ))))
    }

    fn lower_chars_as_str(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        if !self.is_host_utf16() {
            return Ok(None);
        }
        let [iter_ref_v] = args else {
            return Ok(None);
        };
        let iter_ty = self.peel_ref_pointee(self.ty_of(*iter_ref_v)?)?;
        if !self.table.is_indirect(iter_ty) {
            return Ok(None);
        }
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_ref_v)?;
        let c_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let sliced = jsast::method_call(
            jsast::member(c_id.clone(), "s"),
            "slice",
            vec![jsast::member(c_id.clone(), "i"), jsast::member(c_id, "e")],
        );
        Ok(Some(Lowered::Value(setup, sliced)))
    }

    fn lower_chars_size_hint(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.is_host_utf16() {
            return Ok(None);
        }
        let [iter_ref_v] = args else {
            return Ok(None);
        };
        let Some(result) = op.result else {
            return Ok(None);
        };
        let iter_ty = self.peel_ref_pointee(self.ty_of(*iter_ref_v)?)?;
        if !self.table.is_indirect(iter_ty) {
            return Ok(None);
        }
        let Some((opt_ty, some_idx, some_key)) = self.size_hint_some_layout(result)? else {
            return Ok(None);
        };
        let mut setup = Vec::new();
        let iter_expr = self.expr_of(*iter_ref_v)?;
        let c_id = self.bind_atom(&mut setup, iter_expr).into_expr();
        let rem_expr = jsast::binary(
            jsast::BinOp::BitOr,
            jsast::binary(
                jsast::BinOp::Sub,
                jsast::member(c_id.clone(), "e"),
                jsast::member(c_id, "i"),
            ),
            jsast::num(0),
        );
        let (bind_rem, rem_id) = self.temp(rem_expr);
        setup.push(bind_rem);
        let lo = jsast::binary(
            jsast::BinOp::UShr,
            jsast::binary(jsast::BinOp::Add, rem_id.clone(), jsast::num(1)),
            jsast::num(1),
        );
        let Some(some_rem) = value::enum_value(
            self.table,
            self.interns,
            opt_ty,
            some_idx,
            vec![(some_key, rem_id)],
        ) else {
            return Ok(None);
        };
        Ok(Some(Lowered::Value(
            setup,
            jsast::array(vec![lo, some_rem]),
        )))
    }

    fn size_hint_some_layout(
        &self,
        result: ValueId,
    ) -> Res<Option<(mires_object::jir::types::TypeId, u32, String)>> {
        let res_ty = self.ty_of(result)?;
        let opt_ty = match self.table.get(self.table.peeled(res_ty)).map(|d| &d.kind) {
            Some(mires_object::jir::types::TypeKind::Tuple(elems)) if elems.len() == 2 => elems[1],
            _ => return Ok(None),
        };
        let opt_variants = self.table.variants(self.table.peeled(opt_ty));
        let Some(some_idx) = opt_variants
            .iter()
            .position(|v| value::variant_name(self.interns, v) == "Some")
        else {
            return Ok(None);
        };
        let Some(some_key) = opt_variants[some_idx]
            .fields
            .first()
            .and_then(|f| value::key_name(self.interns, f.key))
        else {
            return Ok(None);
        };
        Ok(Some((opt_ty, some_idx as u32, some_key)))
    }

    /// True when `EncodeUtf16` operations on `seed` may be lowered via the fast JS UTF-16
    /// `{ chars: { s, i, e }, extra: 0 }` representation (`HostUtf16` region, `Utf16StrPlan`, or
    /// any `native_string_enabled()` function where the `EncodeUtf16` equivalence class is strictly
    /// local and every producer/consumer is intercepted).
    pub(in crate::lower::js) fn can_intercept_encode_utf16(&self, seed: ValueId) -> bool {
        if self.is_host_utf16() || (self.utf16_str_enabled() && !self.is_fat_str()) {
            return true;
        }
        self.heap().native_string_enabled()
            && !self.is_fat_str()
            && self.encode_utf16_is_local_intercepted(seed)
    }

    fn direct_call_uses_flat_result(&self, callee: &mires_jir_ssa::repr::RCallee) -> bool {
        if let mires_jir_ssa::repr::RCallee::Direct { item, .. } = callee {
            self.abi_plan().is_some_and(|abi| {
                abi.call_signature(*item)
                    .is_some_and(|sig| sig.result.is_some())
            })
        } else {
            false
        }
    }

    /// Fail-closed per-function equivalence-class audit proving that every producer in `seed`'s
    /// `EncodeUtf16` value/cell component is an intercepted `StrEncodeUtf16` call and every
    /// consumer is one of the intercepted `EncodeUtf16*` / `Vec*EncodeUtf16` / no-op `Drop` ops
    /// (never crossing function boundaries, fields, raw pointers, or unintercepted calls).
    #[expect(
        clippy::too_many_lines,
        reason = "iterative value/cell equivalence-class audit for local EncodeUtf16 interception"
    )]
    fn encode_utf16_is_local_intercepted(&self, seed: ValueId) -> bool {
        use mires_jir_ssa::repr::{CellId, OpKind, RBlockId, RTerm, Root};
        use mires_object::jir::semantic::{CallSemantic, CastKind, DropGlue};
        use std::collections::BTreeSet;

        let num_vals = self.func.values.len();
        let num_cells = self.func.cells.len();
        let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; num_vals];
        let mut uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); num_vals];
        let mut cell_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); num_cells];
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    def_site[res.0 as usize] = Some((blk, oi));
                }
                op.kind.for_each_use(|v| uses[v.0 as usize].push((blk, oi)));
                match &op.kind {
                    OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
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
                    } => {
                        cell_uses[c.0 as usize].push((blk, oi));
                    }
                    _ => {}
                }
            }
        }

        let mut visited_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut visited_cells: BTreeSet<CellId> = BTreeSet::new();
        let mut val_queue: Vec<ValueId> = vec![seed];
        let mut cell_queue: Vec<CellId> = Vec::new();
        let mut saw_producer = false;

        while !val_queue.is_empty() || !cell_queue.is_empty() {
            while let Some(v) = val_queue.pop() {
                if !visited_vals.insert(v) {
                    continue;
                }
                let Ok(v_ty) = self.ty_of(v) else {
                    return false;
                };
                let Ok(iter_ty) = self.peel_ref_pointee(v_ty) else {
                    return false;
                };
                if self.encode_utf16_outer_keys(iter_ty).is_none() {
                    return false;
                }
                // 1. Audit definition of `v`.
                match def_site[v.0 as usize] {
                    None => {
                        if self.func.blocks[RBlockId(0)].params.contains(&v) {
                            return false;
                        }
                        let Some((owner_bb, param_idx)) =
                            self.func.blocks.iter().enumerate().find_map(|(bi, b)| {
                                b.params
                                    .iter()
                                    .position(|&p| p == v)
                                    .map(|idx| (RBlockId(bi as u32), idx))
                            })
                        else {
                            return false;
                        };
                        let mut saw_in = false;
                        for blk in &self.func.blocks {
                            blk.term.for_each_target(|t| {
                                if t.block == owner_bb {
                                    if let Some(&arg) = t.args.get(param_idx) {
                                        saw_in = true;
                                        val_queue.push(arg);
                                    }
                                }
                            });
                        }
                        if !saw_in {
                            return false;
                        }
                    }
                    Some((blk, oi)) => {
                        let Some(op) = self.func.blocks[blk].all_ops().nth(oi) else {
                            return false;
                        };
                        match &op.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => val_queue.push(*src),
                            OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: src,
                                ..
                            } => val_queue.push(*src),
                            OpKind::CellLoad(c) => cell_queue.push(*c),
                            OpKind::BorrowView { root, path, .. } => match root {
                                Root::Cell(c)
                                    if path.is_empty()
                                        || crate::analysis::utf16_str::is_safe_encode_utf16_borrow_path(
                                            self.table,
                                            self.interns,
                                            self.func.cells[*c].ty,
                                            path,
                                        ) =>
                                {
                                    cell_queue.push(*c);
                                }
                                Root::Value(src)
                                    if path.is_empty()
                                        || crate::analysis::utf16_str::is_safe_encode_utf16_borrow_path(
                                            self.table,
                                            self.interns,
                                            self.func.values[*src].ty,
                                            path,
                                        ) =>
                                {
                                    val_queue.push(*src);
                                }
                                _ => return false,
                            },
                            OpKind::Field {
                                base,
                                variant,
                                field,
                            } if matches!(
                                crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                                    self.table,
                                    self.interns,
                                    self.func.values[*base].ty,
                                    *variant,
                                    *field,
                                ),
                                Some(
                                    crate::analysis::utf16_str::EncodeUtf16WrapperFieldKind::TransparentInner(
                                        _
                                    )
                                )
                            ) =>
                            {
                                val_queue.push(*base);
                            }
                            OpKind::Call {
                                callee,
                                args,
                                semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                                ..
                            } if args.len() == 1 && !self.direct_call_uses_flat_result(callee) => {
                                saw_producer = true;
                            }
                            OpKind::Aggregate {
                                ty,
                                variant,
                                active_field,
                                fields,
                            } => {
                                if let Some(inner_v) =
                                    crate::analysis::utf16_str::match_encode_utf16_wrapper_aggregate(
                                        self.func,
                                        self.table,
                                        self.interns,
                                        *ty,
                                        *variant,
                                        *active_field,
                                        fields,
                                    )
                                {
                                    val_queue.push(inner_v);
                                } else if crate::analysis::utf16_str::match_func_str_encode_utf16_aggregate(
                                    self.func,
                                    self.interns,
                                    *ty,
                                    *variant,
                                    fields,
                                )
                                .is_some()
                                {
                                    saw_producer = true;
                                } else {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }

                // 2. Audit all terminator uses of `v`.
                for blk in &self.func.blocks {
                    match &blk.term {
                        RTerm::Return(Some(rv)) if *rv == v => return false,
                        RTerm::Throw(Some(tv)) if *tv == v => return false,
                        RTerm::Switch { scrut, .. } if *scrut == v => return false,
                        _ => {}
                    }
                    blk.term.for_each_target(|t| {
                        for (idx, &arg) in t.args.iter().enumerate() {
                            if arg == v {
                                if let Some(&param) = self.func.blocks[t.block].params.get(idx) {
                                    val_queue.push(param);
                                }
                            }
                        }
                    });
                }

                // 3. Audit all op uses of `v`.
                for &(blk, oi) in &uses[v.0 as usize] {
                    let Some(op) = self.func.blocks[blk].all_ops().nth(oi) else {
                        return false;
                    };
                    match &op.kind {
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            if let Some(res) = op.result {
                                val_queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, v: sv } if *sv == v => {
                            cell_queue.push(*cell);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == v
                            && (path.is_empty()
                                || crate::analysis::utf16_str::is_safe_encode_utf16_borrow_path(
                                    self.table,
                                    self.interns,
                                    self.func.values[*rv].ty,
                                    path,
                                )) =>
                        {
                            if let Some(res) = op.result {
                                let res_is_enc = self
                                    .ty_of(res)
                                    .ok()
                                    .and_then(|t| self.peel_ref_pointee(t).ok())
                                    .is_some_and(|pt| {
                                        crate::analysis::utf16_str::is_encode_utf16_struct_ty(
                                            self.table,
                                            self.interns,
                                            pt,
                                        )
                                    });
                                if res_is_enc {
                                    val_queue.push(res);
                                }
                            }
                        }
                        OpKind::Aggregate {
                            ty,
                            variant,
                            active_field,
                            fields,
                        } if crate::analysis::utf16_str::match_encode_utf16_wrapper_aggregate(
                            self.func,
                            self.table,
                            self.interns,
                            *ty,
                            *variant,
                            *active_field,
                            fields,
                        ) == Some(v) =>
                        {
                            if let Some(res) = op.result {
                                val_queue.push(res);
                            }
                        }
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        } if *base == v => {
                            match crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                                self.table,
                                self.interns,
                                self.func.values[*base].ty,
                                *variant,
                                *field,
                            ) {
                                Some(
                                    crate::analysis::utf16_str::EncodeUtf16WrapperFieldKind::TransparentInner(
                                        _,
                                    ),
                                ) => {
                                    if let Some(res) = op.result {
                                        val_queue.push(res);
                                    }
                                }
                                Some(
                                    crate::analysis::utf16_str::EncodeUtf16WrapperFieldKind::SiblingZst(
                                        _,
                                    ),
                                ) => {}
                                None => return false,
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Call {
                            callee,
                            args,
                            semantic: CallSemantic::Standard(std_op),
                            ..
                        } if !self.direct_call_uses_flat_result(callee) => match *std_op {
                            StandardOperation::EncodeUtf16Next if args.as_slice() == [v] => {
                                if let Some(res) = op.result {
                                    if self.option_variants(res).ok().flatten().is_none() {
                                        return false;
                                    }
                                }
                            }
                            StandardOperation::EncodeUtf16SizeHint if args.as_slice() == [v] => {
                                if let Some(res) = op.result {
                                    if self.size_hint_some_layout(res).ok().flatten().is_none() {
                                        return false;
                                    }
                                }
                            }
                            StandardOperation::EncodeUtf16Count if args.as_slice() == [v] => {}
                            StandardOperation::VecFromEncodeUtf16 if args.as_slice() == [v] => {
                                let ok = op.result.is_some_and(|r| {
                                    self.ty_of(r).is_ok_and(|vt| {
                                        self.heap().is_native_vec_ty(self.table, vt)
                                    })
                                });
                                if !ok {
                                    return false;
                                }
                            }
                            StandardOperation::VecExtendEncodeUtf16
                                if args.len() == 2 && args[1] == v && args[0] != v =>
                            {
                                let ok = self
                                    .ty_of(args[0])
                                    .ok()
                                    .and_then(|t| value::pointee_of(self.table, t))
                                    .is_some_and(|vt| self.heap().is_native_vec_ty(self.table, vt));
                                if !ok {
                                    return false;
                                }
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                }
            }

            while let Some(c) = cell_queue.pop() {
                if !visited_cells.insert(c) {
                    continue;
                }
                if self
                    .encode_utf16_outer_keys(self.func.cells[c].ty)
                    .is_none()
                {
                    return false;
                }
                for &(blk, oi) in &cell_uses[c.0 as usize] {
                    let Some(op) = self.func.blocks[blk].all_ops().nth(oi) else {
                        return false;
                    };
                    match &op.kind {
                        OpKind::CellAlloc(_) => {}
                        OpKind::CellLoad(_) => {
                            if let Some(res) = op.result {
                                val_queue.push(res);
                            }
                        }
                        OpKind::CellStore { v: sv, .. } => {
                            val_queue.push(*sv);
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(_),
                            path,
                            ..
                        } if path.is_empty()
                            || crate::analysis::utf16_str::is_safe_encode_utf16_borrow_path(
                                self.table,
                                self.interns,
                                self.func.cells[c].ty,
                                path,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                let res_is_enc = self
                                    .ty_of(res)
                                    .ok()
                                    .and_then(|t| self.peel_ref_pointee(t).ok())
                                    .is_some_and(|pt| {
                                        crate::analysis::utf16_str::is_encode_utf16_struct_ty(
                                            self.table,
                                            self.interns,
                                            pt,
                                        )
                                    });
                                if res_is_enc {
                                    val_queue.push(res);
                                }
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
        }
        saw_producer
    }

    /// True if `iter_val` (returned by `StrEncodeUtf16`) is consumed solely by a single
    /// `VecFromEncodeUtf16` or `VecExtendEncodeUtf16` (through optional single-use `Move`s).
    fn encode_utf16_consumed_only_by_vec_op(&self, iter_val: ValueId) -> bool {
        let mut cur = iter_val;
        for _ in 0..8 {
            let mut single_op: Option<&mires_jir_ssa::repr::Op> = None;
            let mut uses = 0usize;
            for block in self.func.blocks.iter() {
                for op in block.all_ops() {
                    let mut op_uses = 0usize;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            op_uses += 1;
                        }
                    });
                    if op_uses > 0 {
                        uses += op_uses;
                        single_op = Some(op);
                    }
                }
                let mut term_uses = 0usize;
                block.term.for_each_use(|u| {
                    if u == cur {
                        term_uses += 1;
                    }
                });
                uses += term_uses;
            }
            if uses != 1 {
                return false;
            }
            let Some(op) = single_op else {
                return false;
            };
            match &op.kind {
                mires_jir_ssa::repr::OpKind::Move(src) if *src == cur => {
                    let Some(next) = op.result else {
                        return false;
                    };
                    cur = next;
                }
                mires_jir_ssa::repr::OpKind::Call {
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::VecFromEncodeUtf16,
                        ),
                    args,
                    ..
                } => {
                    return args.last() == Some(&cur)
                        && op.result.is_some_and(|r| {
                            self.ty_of(r)
                                .is_ok_and(|vt| self.heap().is_native_vec_ty(self.table, vt))
                        });
                }
                mires_jir_ssa::repr::OpKind::Call {
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::VecExtendEncodeUtf16,
                        ),
                    args,
                    ..
                } => {
                    return args.last() == Some(&cur)
                        && args.first().is_some_and(|&rv| {
                            self.ty_of(rv)
                                .ok()
                                .and_then(|t| value::pointee_of(self.table, t))
                                .is_some_and(|vt| self.heap().is_native_vec_ty(self.table, vt))
                        });
                }
                _ => return false,
            }
        }
        false
    }

    fn encode_utf16_consumed_only_by_count(&self, iter_val: ValueId) -> bool {
        if !self.is_host_utf16() && !self.heap().native_string_enabled() {
            return false;
        }
        let mut cur = iter_val;
        for _ in 0..8 {
            let mut single_op: Option<&mires_jir_ssa::repr::Op> = None;
            let mut uses = 0usize;
            for block in self.func.blocks.iter() {
                for op in block.all_ops() {
                    let mut op_uses = 0usize;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            op_uses += 1;
                        }
                    });
                    if op_uses > 0 {
                        uses += op_uses;
                        single_op = Some(op);
                    }
                }
                let mut term_uses = 0usize;
                block.term.for_each_use(|u| {
                    if u == cur {
                        term_uses += 1;
                    }
                });
                uses += term_uses;
            }
            if uses != 1 {
                return false;
            }
            let Some(op) = single_op else {
                return false;
            };
            match &op.kind {
                mires_jir_ssa::repr::OpKind::Move(src) if *src == cur => {
                    let Some(next) = op.result else {
                        return false;
                    };
                    cur = next;
                }
                mires_jir_ssa::repr::OpKind::Call {
                    callee,
                    args,
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::EncodeUtf16Count,
                        ),
                    ..
                } => {
                    return args.as_slice() == [cur] && !self.direct_call_uses_flat_result(callee);
                }
                _ => return false,
            }
        }
        false
    }

    /// If `iter_v` originates directly from a `StrEncodeUtf16(s_v)` call whose result is consumed
    /// exclusively by `EncodeUtf16Count`, returns `Some(s_v)`.
    fn direct_encode_utf16_str_arg_for_count(&self, iter_v: ValueId) -> Option<ValueId> {
        let mut cur = iter_v;
        for _ in 0..8 {
            let def = self
                .func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .find(|op| op.result == Some(cur))?;
            match &def.kind {
                mires_jir_ssa::repr::OpKind::Move(src) => cur = *src,
                mires_jir_ssa::repr::OpKind::Call {
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::StrEncodeUtf16,
                        ),
                    args,
                    ..
                } if args.len() == 1 && self.encode_utf16_consumed_only_by_count(cur) => {
                    return Some(args[0]);
                }
                _ => return None,
            }
        }
        None
    }

    /// If `iter_v` originates directly from a `StrEncodeUtf16(s_v)` call whose result is consumed
    /// exclusively by this `VecFromEncodeUtf16`/`VecExtendEncodeUtf16`, returns `Some(s_v)`.
    fn direct_encode_utf16_str_arg(&self, iter_v: ValueId) -> Option<ValueId> {
        let mut cur = iter_v;
        for _ in 0..8 {
            let def = self
                .func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .find(|op| op.result == Some(cur))?;
            match &def.kind {
                mires_jir_ssa::repr::OpKind::Move(src) => cur = *src,
                mires_jir_ssa::repr::OpKind::Call {
                    semantic:
                        mires_object::jir::semantic::CallSemantic::Standard(
                            StandardOperation::StrEncodeUtf16,
                        ),
                    args,
                    ..
                } if args.len() == 1 && self.encode_utf16_consumed_only_by_vec_op(cur) => {
                    return Some(args[0]);
                }
                _ => return None,
            }
        }
        None
    }

    fn peel_ref_pointee(
        &self,
        ty: mires_object::jir::types::TypeId,
    ) -> Res<mires_object::jir::types::TypeId> {
        let peeled = self.table.peeled(ty);
        match self.table.get(peeled).map(|d| &d.kind) {
            Some(mires_object::jir::types::TypeKind::Reference { pointee, .. }) => Ok(*pointee),
            _ => Ok(peeled),
        }
    }

    fn encode_utf16_layout_keys(
        &self,
        ty: mires_object::jir::types::TypeId,
    ) -> Option<EncodeUtf16LayoutKeys> {
        let peeled = self.table.peeled(ty);
        let mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        } = &self.table.get(peeled)?.kind
        else {
            return None;
        };
        let find_field = |wanted: &str| {
            fields.iter().find_map(|f| {
                let name = value::key_name(self.interns, f.key)?;
                (name == wanted).then_some((name, f.ty))
            })
        };
        let (chars, chars_ty) = find_field("chars")?;
        let (extra, _extra_ty) = find_field("extra")?;
        // When `Chars` uses the patched 3-field `{ s: &str, start: usize, end: usize }` layout,
        // emit those exact Rust field keys so `abi_flat` recursive/niche unpacking and repacking
        // of by-value `EncodeUtf16` (or `Map<EncodeUtf16, F>`) is an exact identity.
        let use_patched_chars = self
            .table
            .get(self.table.peeled(chars_ty))
            .is_some_and(|d| {
                matches!(
                    &d.kind,
                    mires_object::jir::types::TypeKind::Adt {
                        kind: mires_object::jir::types::AdtKind::Struct { name, fields, .. },
                        ..
                    } if self.interns.str(*name) == Some("Chars")
                        && fields.len() == 3
                        && fields
                            .iter()
                            .any(|f| value::key_name(self.interns, f.key).as_deref() == Some("s"))
                        && fields.iter().any(
                            |f| value::key_name(self.interns, f.key).as_deref() == Some("start")
                        )
                        && fields
                            .iter()
                            .any(|f| value::key_name(self.interns, f.key).as_deref() == Some("end"))
                )
            });
        let (str_field, start, end) = if use_patched_chars {
            ("s", "start", "end")
        } else {
            ("s", "i", "e")
        };
        Some(EncodeUtf16LayoutKeys {
            chars,
            extra,
            str_field,
            start,
            end,
        })
    }

    fn encode_utf16_outer_keys(
        &self,
        ty: mires_object::jir::types::TypeId,
    ) -> Option<(String, String)> {
        let keys = self.encode_utf16_layout_keys(ty)?;
        Some((keys.chars, keys.extra))
    }

    fn build_from_utf16_error_val(
        &self,
        err_ty: mires_object::jir::types::TypeId,
    ) -> Option<jsast::Expr> {
        let peeled = self.table.peeled(err_ty);
        if self.table.is_zst(peeled) {
            return Some(jsast::undefined());
        }
        let desc = self.table.get(peeled)?;
        if let mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        {
            let idx = variants
                .iter()
                .position(|v| value::variant_name(self.interns, v) == "LoneSurrogate")?;
            return value::enum_value(self.table, self.interns, peeled, idx as u32, Vec::new());
        }
        let mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let [kind_field] = fields.as_slice() else {
            return None;
        };
        let kind_key = value::key_name(self.interns, kind_field.key)?;
        let kind_peeled = self.table.peeled(kind_field.ty);
        let variants = self.table.variants(kind_peeled);
        let idx = variants
            .iter()
            .position(|v| value::variant_name(self.interns, v) == "LoneSurrogate")?;
        let kind_val = value::enum_value(
            self.table,
            self.interns,
            kind_peeled,
            idx as u32,
            Vec::new(),
        )?;
        if desc.js.transparent.is_some() {
            Some(kind_val)
        } else {
            Some(jsast::object(vec![(kind_key, kind_val)]))
        }
    }
}

#[cfg(test)]
mod tests {
    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId, Signature,
        StandardOperation,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, LayoutFacts,
        StructCandidate, TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::LowerInput;
    use crate::opts::Profile;

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: match int {
                    Some(i) => mires_object::jir::types::JsShape::Int(i),
                    None => mires_object::jir::types::JsShape::Plain,
                },
                is_freeze: false,
            },
        }
    }

    fn lower_native_str_conv(
        op_kind: StandardOperation,
        native_vec_enabled: bool,
        non_rc_raw_alloc_reachable: bool,
    ) -> String {
        lower_native_str_conv_with_int_to_ptr(
            op_kind,
            native_vec_enabled,
            non_rc_raw_alloc_reachable,
            true,
        )
    }

    fn lower_native_str_conv_with_int_to_ptr(
        op_kind: StandardOperation,
        native_vec_enabled: bool,
        non_rc_raw_alloc_reachable: bool,
        has_int_to_ptr: bool,
    ) -> String {
        let mut interns = Interns::new();
        let sym = interns.intern_str("alloc$string$hook$h1");
        let len_key = interns.intern_str("len");
        let s_name = interns.intern_str("String");
        let v_name = interns.intern_str("Vec");

        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let vec_u8_ty = TypeId(3);
        let string_ty = TypeId(4);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut vec_desc = mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![u8_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: v_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
        );
        vec_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(vec_desc);

        let mut str_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: vec_u8_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
        );
        str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
        interns.types.insert(str_desc);

        let (arg_ty, ret_ty) = match op_kind {
            StandardOperation::NativeStrFromVec => (vec_u8_ty, string_ty),
            StandardOperation::NativeStrIntoBytes => (string_ty, vec_u8_ty),
            _ => unreachable!(),
        };

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![arg_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: arg_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ret_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 99,
                                },
                                instantiation: 1,
                            },
                            link_name: sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(op_kind),
                    },
                }],
                term: RTerm::Return(Some(ValueId(1))),
            }]),
        };

        let heap = HeapPlan::default()
            .with_typed_heap_mode(if !non_rc_raw_alloc_reachable {
                crate::analysis::heap::TypedHeapMode::Unregistered
            } else {
                crate::analysis::heap::TypedHeapMode::Off
            })
            .with_native_string(true)
            .with_native_vec(native_vec_enabled)
            .with_raw_alloc_reach(if non_rc_raw_alloc_reachable {
                crate::analysis::heap::RawAllocReach::General
            } else {
                crate::analysis::heap::RawAllocReach::None
            })
            .with_no_boxes()
            .with_observed_zst_fields(crate::analysis::heap::TrackedSet::empty());

        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_nstr"), None);
        let js_name = JsName::new("test_nstr".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            has_int_to_ptr,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    }

    #[test]
    fn native_str_from_vec_resolves_numeric_raw_ptrs_under_non_native_vec_and_uses_fast_path_under_native_vec(
    ) {
        let js_raw = lower_native_str_conv(StandardOperation::NativeStrFromVec, false, true);
        assert!(
            js_raw.contains("__rt.resolve_addr("),
            "NativeStrFromVec without native_vec must resolve numeric raw pointers via __rt.resolve_addr: {js_raw}"
        );
        assert!(
            js_raw.contains("typeof ") && js_raw.contains("\"number\""),
            "NativeStrFromVec must guard numeric pointer resolution with typeof === \"number\": {js_raw}"
        );
        assert!(
            js_raw.contains("__rt.bstr_of("),
            "NativeStrFromVec must decode Uint8Array/Array backing via __rt.bstr_of: {js_raw}"
        );

        let js_nvec = lower_native_str_conv(StandardOperation::NativeStrFromVec, true, false);
        assert!(
            !js_nvec.contains("__rt.resolve_addr("),
            "NativeStrFromVec under native_vec_enabled must stay on the flat v.buf fast path: {js_nvec}"
        );
        assert!(
            js_nvec.contains("__rt.bstr_of("),
            "NativeStrFromVec under native_vec_enabled must still use __rt.bstr_of: {js_nvec}"
        );

        let js_into_raw = lower_native_str_conv(StandardOperation::NativeStrIntoBytes, false, true);
        assert!(
            js_into_raw.contains("__rt.nstr_into_vec("),
            "NativeStrIntoBytes without native_vec must route through __rt.nstr_into_vec: {js_into_raw}"
        );
        let js_into_nvec =
            lower_native_str_conv(StandardOperation::NativeStrIntoBytes, true, false);
        assert!(
            js_into_nvec.contains("__rt.nstr_into_nvec("),
            "NativeStrIntoBytes with native_vec must route through __rt.nstr_into_nvec: {js_into_nvec}"
        );

        let js_raw_no_i2p = lower_native_str_conv_with_int_to_ptr(
            StandardOperation::NativeStrFromVec,
            false,
            true,
            false,
        );
        assert!(
            !js_raw_no_i2p.contains("__rt.resolve_addr("),
            "NativeStrFromVec without int-to-ptr must elide __rt.resolve_addr so _live_addrs stays prunable: {js_raw_no_i2p}"
        );
        assert!(
            js_raw_no_i2p.contains("__rt.bstr_of("),
            "NativeStrFromVec without int-to-ptr must still decode via __rt.bstr_of: {js_raw_no_i2p}"
        );
    }

    fn lower_native_str_mut(op_kind: StandardOperation, string_capacity_observed: bool) -> String {
        let mut interns = Interns::new();
        let sym = interns.intern_str("alloc$string$mut_hook$h1");
        let len_key = interns.intern_str("len");
        let s_name = interns.intern_str("String");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let char_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let string_ty = TypeId(6);
        let ref_mut_string_ty = TypeId(7);
        let ref_string_ty = TypeId(8);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(3, TypeKind::Char, 4, false));
        interns.types.insert(mk_desc(4, TypeKind::Str, 0, true));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        ));
        let mut str_desc = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
        );
        str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
        interns.types.insert(str_desc);
        interns.types.insert(mk_desc(
            7,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: false,
            },
            4,
            false,
        ));

        let arg_tys: Vec<TypeId> = match op_kind {
            StandardOperation::NativeStrPushStr => vec![ref_mut_string_ty, ref_str_ty],
            StandardOperation::NativeStrPush => vec![ref_mut_string_ty, char_ty],
            StandardOperation::NativeStrReplaceSlice => {
                vec![ref_mut_string_ty, usize_ty, usize_ty, ref_str_ty]
            }
            StandardOperation::NativeStrExtendWithin => {
                vec![ref_mut_string_ty, usize_ty, usize_ty]
            }
            StandardOperation::NativeStrCloneFrom => vec![ref_mut_string_ty, ref_string_ty],
            _ => unreachable!(),
        };
        let params: Vec<ValueId> = (0..arg_tys.len()).map(|i| ValueId(i as u32)).collect();
        let values: Vec<ValueDef> = arg_tys
            .iter()
            .map(|&ty| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            })
            .collect();

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: arg_tys.clone(),
                result: unit_ty,
                abi: AbiSignature {
                    parameters: arg_tys.len() as u16,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params: params.clone(),
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 100,
                                },
                                instantiation: 1,
                            },
                            link_name: sym,
                        },
                        args: params,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(op_kind),
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };

        let heap =
            HeapPlan::test_unregistered().with_string_capacity_observed(string_capacity_observed);

        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_nstr_mut"), None);
        let js_name = JsName::new("test_nstr_mut".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_2,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    }

    #[test]
    fn native_str_mutators_track_capacity_iff_observed() {
        for op in [
            StandardOperation::NativeStrPushStr,
            StandardOperation::NativeStrPush,
            StandardOperation::NativeStrExtendWithin,
        ] {
            let tracked = lower_native_str_mut(op, true);
            assert!(
                tracked.contains("__rt.nstr_push("),
                "{op:?} with string_capacity_observed=true must call __rt.nstr_push: {tracked}"
            );
            let fast = lower_native_str_mut(op, false);
            assert!(
                !fast.contains("__rt.nstr_push(") && fast.contains(".s +="),
                "{op:?} with string_capacity_observed=false must stay inline `.s +=`: {fast}"
            );
        }

        for op in [
            StandardOperation::NativeStrReplaceSlice,
            StandardOperation::NativeStrCloneFrom,
        ] {
            let tracked = lower_native_str_mut(op, true);
            assert!(
                tracked.contains("__rt.nstr_grow("),
                "{op:?} with string_capacity_observed=true must call __rt.nstr_grow: {tracked}"
            );
            let fast = lower_native_str_mut(op, false);
            assert!(
                !fast.contains("__rt.nstr_grow("),
                "{op:?} with string_capacity_observed=false must omit __rt.nstr_grow: {fast}"
            );
        }
    }

    #[test]
    fn native_str_replace_slice_const_zero_folds_to_prepend() {
        let mut interns = Interns::new();
        let sym = interns.intern_str("alloc$string$replace_slice$h1");
        let len_key = interns.intern_str("len");
        let s_name = interns.intern_str("String");

        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let string_ty = TypeId(6);
        let ref_mut_string_ty = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(4, TypeKind::Str, 0, true));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
        ));
        let mut str_desc = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
            true,
        );
        str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
        interns.types.insert(str_desc);
        interns.types.insert(mk_desc(
            7,
            TypeKind::Reference {
                pointee: string_ty,
                mutable: true,
            },
            4,
            false,
        ));

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 20,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ref_mut_string_ty, ref_str_ty],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ref_mut_string_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ref_str_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W32,
                        }),
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Copy(ValueId(2)),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 100,
                                    },
                                    instantiation: 1,
                                },
                                link_name: sym,
                            },
                            args: vec![ValueId(0), ValueId(2), ValueId(3), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(
                                StandardOperation::NativeStrReplaceSlice,
                            ),
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_native_string(true)
            .with_string_capacity_observed(false)
            .with_native_vec(true);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_prepend"), None);
        let js_name = JsName::new("test_prepend".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_3 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            origin_object: None,
            plans: &_plans_3,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            !js.contains(".slice("),
            "const-(0, 0) NativeStrReplaceSlice must fold without .slice(: {js}"
        );
        assert!(
            js.contains("+ ") && js.contains(".s"),
            "const-(0, 0) NativeStrReplaceSlice must prepend rep + s.s: {js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test builds HostUtf16/Bytes/unused-result fixtures for NativeStrPop lowering"
    )]
    fn native_str_pop_lowers_host_utf16_and_bytes_and_unused_result() {
        use super::{JsCx, Lowered, NativeStrResult};
        use mires_object::jir::types::{
            EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
        };

        let render_pop = |str_repr: crate::lower::StrWireRepr,
                          specialized: SpecializedEnumRepr,
                          result: NativeStrResult|
         -> String {
            let mut interns = Interns::new();
            let s_name = interns.intern_str("String");
            let len_key = interns.intern_str("len");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_f0 = interns.intern_str("_0");

            let unit_ty = TypeId(1);
            let usize_ty = TypeId(2);
            let char_ty = TypeId(3);
            let string_ty = TypeId(4);
            let ref_mut_string_ty = TypeId(5);
            let opt_char_ty = TypeId(6);

            interns
                .types
                .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
            interns.types.insert(mk_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ));
            interns.types.insert(mk_desc(3, TypeKind::Char, 4, false));
            let mut str_desc = mk_desc(
                4,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 11,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(len_key),
                            ty: usize_ty,
                            offset: 0,
                        }]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                12,
                true,
            );
            str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
            interns.types.insert(str_desc);
            interns.types.insert(mk_desc(
                5,
                TypeKind::Reference {
                    pointee: string_ty,
                    mutable: true,
                },
                4,
                false,
            ));
            let mut opt_desc = mk_desc(
                6,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 12,
                    },
                    args: vec![char_ty],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: mires_object::index_vec::IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: FieldKey::Name(s_f0),
                                        ty: char_ty,
                                        offset: 0,
                                    },
                                ]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                8,
                true,
            );
            opt_desc.js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(opt_desc);
            interns
                .types
                .set_specialized_enum_repr(opt_char_ty, specialized);

            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 30,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![ref_mut_string_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![ValueDef {
                    ty: ref_mut_string_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                }]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: Vec::new(),
                    term: RTerm::Return(None),
                }]),
            };
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
            let summary = ItemSummary::synthetic_available(JsName::from("pop_test"), None);
            let heap = HeapPlan::default()
                .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
                .with_native_string(true)
                .with_string_capacity_observed(false);
            let _plans_1 = crate::lower::WholeProgramPlans {
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &_plans_1,
                    str_repr,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let lowered = cx
                .lower_native_string_call_with_result(
                    StandardOperation::NativeStrPop,
                    &[ValueId(0)],
                    result,
                )
                .expect("lower pop")
                .expect("must intercept NativeStrPop");
            let stmts = match lowered {
                Lowered::Value(mut s, e) => {
                    s.push(jsast::Stmt::Return(Some(e)));
                    s
                }
                Lowered::Done(s) => s,
                Lowered::Virtual(_, _) | Lowered::Pair(_, _) => {
                    unreachable!("NativeStrPop returns Value or Done")
                }
            };
            stmts
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n")
        };

        let opt_char_ty = TypeId(6);
        let null_niche = SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        };
        let int_tag = SpecializedEnumRepr::IntTag { fieldless: false };

        // 1. HostUtf16 + NullNiche: inline surrogate decode, zero `__rt.bstr_pop_non_ascii`, `null` None.
        let host_null = render_pop(
            crate::lower::StrWireRepr::HostUtf16,
            null_niche,
            NativeStrResult::Typed(opt_char_ty),
        );
        assert!(
            host_null.contains("64512") && host_null.contains("56320") && host_null.contains("65536"),
            "HostUtf16 NativeStrPop must decode trailing UTF-16 surrogate pairs inline:\n{host_null}"
        );
        assert!(
            !host_null.contains("bstr_pop_non_ascii"),
            "HostUtf16 NativeStrPop must not call UTF-8 bstr_pop_non_ascii:\n{host_null}"
        );
        assert!(
            host_null.contains("null") && !host_null.contains("TAG"),
            "NullNiche Option<char> must use null / bare code point:\n{host_null}"
        );

        // 2. HostUtf16 + IntTag: emits tagged enum objects `{ TAG: 0 }` / `{ TAG: 1, _0: ... }`.
        let host_tag = render_pop(
            crate::lower::StrWireRepr::HostUtf16,
            int_tag,
            NativeStrResult::Typed(opt_char_ty),
        );
        assert!(
            host_tag.contains("TAG: 0") && host_tag.contains("TAG: 1"),
            "IntTag Option<char> must emit tagged variants:\n{host_tag}"
        );

        // 3. Bytes + NullNiche: inline ASCII `< 128` fast path + `__rt.bstr_pop_non_ascii` slow path.
        let bytes_null = render_pop(
            crate::lower::StrWireRepr::Bytes,
            null_niche,
            NativeStrResult::Typed(opt_char_ty),
        );
        assert!(
            bytes_null.contains("< 128")
                && bytes_null.contains("__rt.bstr_pop_non_ascii(")
                && bytes_null.contains(">>> 3")
                && bytes_null.contains("& 7"),
            "Bytes NativeStrPop must inline ASCII fast path and unpack __rt.bstr_pop_non_ascii:\n{bytes_null}"
        );

        // 4. Unused result: mutates `.s` in place without constructing Option<char>.
        let host_unused = render_pop(
            crate::lower::StrWireRepr::HostUtf16,
            null_niche,
            NativeStrResult::Unused,
        );
        assert!(
            !host_unused.contains("return ") && host_unused.contains(".slice(0,"),
            "Unused HostUtf16 NativeStrPop must mutate .s without returning Option:\n{host_unused}"
        );
        let bytes_unused = render_pop(
            crate::lower::StrWireRepr::Bytes,
            null_niche,
            NativeStrResult::Unused,
        );
        assert!(
            !bytes_unused.contains("return ")
                && bytes_unused.contains("< 128")
                && bytes_unused.contains("__rt.bstr_pop_non_ascii("),
            "Unused Bytes NativeStrPop must mutate .s with ASCII fast path:\n{bytes_unused}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies zero cap writes across NativeString constructors/mutators and HostUtf16 NativeStrLen"
    )]
    fn native_str_omits_cap_when_unobserved_and_lowers_host_utf16_len() {
        let build_interns = || {
            let mut interns = Interns::new();
            let s_name = interns.intern_str("String");
            let len_key = interns.intern_str("len");
            let unit_ty = TypeId(1);
            let usize_ty = TypeId(2);
            let bool_ty = TypeId(3);
            let str_ty = TypeId(4);
            let ref_str_ty = TypeId(5);
            let string_ty = TypeId(6);
            let ref_string_ty = TypeId(7);
            let ref_mut_string_ty = TypeId(8);

            interns
                .types
                .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
            interns.types.insert(mk_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ));
            interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
            interns.types.insert(mk_desc(4, TypeKind::Str, 0, true));
            interns.types.insert(mk_desc(
                5,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                8,
                false,
            ));
            let mut str_desc = mk_desc(
                6,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 11,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(len_key),
                            ty: usize_ty,
                            offset: 0,
                        }]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                12,
                true,
            );
            str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
            interns.types.insert(str_desc);
            interns.types.insert(mk_desc(
                7,
                TypeKind::Reference {
                    pointee: string_ty,
                    mutable: false,
                },
                4,
                false,
            ));
            interns.types.insert(mk_desc(
                8,
                TypeKind::Reference {
                    pointee: string_ty,
                    mutable: true,
                },
                4,
                false,
            ));
            (
                interns,
                unit_ty,
                usize_ty,
                bool_ty,
                ref_str_ty,
                string_ty,
                ref_string_ty,
                ref_mut_string_ty,
            )
        };

        let lower_single = |op: StandardOperation,
                            arg_tys: Vec<TypeId>,
                            res_ty: TypeId,
                            str_repr: crate::lower::StrWireRepr,
                            track_cap: bool|
         -> String {
            let (mut interns, unit_ty, ..) = build_interns();
            let sym = interns.intern_str("nstr_op");
            let params: Vec<ValueId> = (0..arg_tys.len()).map(|i| ValueId(i as u32)).collect();
            let mut values: Vec<ValueDef> = arg_tys
                .iter()
                .map(|&ty| ValueDef {
                    ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                })
                .collect();
            let res_val = (res_ty != unit_ty).then(|| {
                let id = ValueId(values.len() as u32);
                values.push(ValueDef {
                    ty: res_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
                id
            });
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 40,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: arg_tys,
                    result: res_ty,
                    abi: AbiSignature {
                        parameters: params.len() as u16,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(values),
                blocks: IndexVec::from(vec![RBlock {
                    params: params.clone(),
                    plain_ops: vec![Op {
                        result: res_val,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 41,
                                    },
                                    instantiation: 1,
                                },
                                link_name: sym,
                            },
                            args: params,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(op),
                        },
                    }],
                    term: RTerm::Return(res_val),
                }]),
            };
            let heap = HeapPlan::test_unregistered().with_string_capacity_observed(track_cap);
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from("test_cap"), None);
            let js_name = JsName::new("test_cap".to_owned());
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let (
            _,
            unit_ty,
            usize_ty,
            bool_ty,
            ref_str_ty,
            string_ty,
            ref_string_ty,
            ref_mut_string_ty,
        ) = build_interns();

        // 1. Constructors & mutators emit ZERO `cap` writes when `string_capacity_observed == false`.
        for (op, args, res) in [
            (StandardOperation::NativeStrNew, vec![], string_ty),
            (
                StandardOperation::NativeStrWithCapacity,
                vec![usize_ty],
                string_ty,
            ),
            (
                StandardOperation::NativeStrFromStr,
                vec![ref_str_ty],
                string_ty,
            ),
            (
                StandardOperation::NativeStrCloneFrom,
                vec![ref_mut_string_ty, ref_string_ty],
                unit_ty,
            ),
            (
                StandardOperation::NativeStrShrinkTo,
                vec![ref_mut_string_ty, usize_ty],
                unit_ty,
            ),
            (
                StandardOperation::StrToLowercase,
                vec![ref_str_ty],
                string_ty,
            ),
        ] {
            let host_fast = lower_single(
                op,
                args.clone(),
                res,
                crate::lower::StrWireRepr::HostUtf16,
                false,
            );
            assert!(
                !host_fast.contains("cap:") && !host_fast.contains(".cap"),
                "{op:?} (HostUtf16, track_cap=false) must emit zero cap properties:\n{host_fast}"
            );
            assert!(
                !host_fast.contains("bstr_in") && !host_fast.contains("_bstr_is_ascii"),
                "{op:?} (HostUtf16) must not call bstr_in/_bstr_is_ascii:\n{host_fast}"
            );

            let bytes_fast = lower_single(
                op,
                args.clone(),
                res,
                crate::lower::StrWireRepr::Bytes,
                false,
            );
            assert!(
                !bytes_fast.contains("cap:") && !bytes_fast.contains(".cap"),
                "{op:?} (Bytes, track_cap=false) must emit zero cap properties:\n{bytes_fast}"
            );

            let tracked = lower_single(op, args, res, crate::lower::StrWireRepr::Bytes, true);
            assert!(
                tracked.contains("cap")
                    || tracked.contains("nstr_with_cap")
                    || tracked.contains("nstr_grow")
                    || tracked.contains("nstr_shrink"),
                "{op:?} (track_cap=true) must still track capacity:\n{tracked}"
            );
        }

        // 2. `NativeStrLen`: HostUtf16 general -> `__rt.utf8_byte_len`, Bytes -> `.s.length`.
        let host_len = lower_single(
            StandardOperation::NativeStrLen,
            vec![ref_string_ty],
            usize_ty,
            crate::lower::StrWireRepr::HostUtf16,
            false,
        );
        assert!(
            host_len.contains("__rt.utf8_byte_len("),
            "HostUtf16 NativeStrLen must compute exact UTF-8 byte length:\n{host_len}"
        );
        let bytes_len = lower_single(
            StandardOperation::NativeStrLen,
            vec![ref_string_ty],
            usize_ty,
            crate::lower::StrWireRepr::Bytes,
            false,
        );
        assert!(
            bytes_len.contains(".s.length") && !bytes_len.contains("utf8_byte_len"),
            "Bytes NativeStrLen must read .s.length directly:\n{bytes_len}"
        );

        // 3. `NativeStrLen` used solely in `len == 0` empty check lowers directly to `.s.length` in HostUtf16.
        let (mut interns, ..) = build_interns();
        let sym = interns.intern_str("nstr_len");
        let empty_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 42,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ref_string_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: ref_string_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: bool_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 43,
                                    },
                                    instantiation: 1,
                                },
                                link_name: sym,
                            },
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeStrLen),
                        },
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Binary {
                            op: mires_object::jir::semantic::BinaryOp::Eq,
                            l: ValueId(1),
                            r: ValueId(2),
                            ty: usize_ty,
                        },
                    },
                ],
                term: RTerm::Return(Some(ValueId(3))),
            }]),
        };
        let heap = HeapPlan::test_unregistered().with_string_capacity_observed(false);
        let body = Body::Function(FnBody {
            item: empty_func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: empty_func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_empty"), None);
        let js_name = JsName::new("test_empty".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = empty_func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        let empty_js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            empty_js.contains(".s.length") && !empty_js.contains("utf8_byte_len"),
            "HostUtf16 NativeStrLen used only in == 0 must lower to .s.length without utf8_byte_len:\n{empty_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Unicode const-folding and ASCII fast-path Node test constructs Bytes and HostUtf16 fixtures"
    )]
    fn str_case_transforms_const_fold_unicode_and_accelerate_known_ascii() {
        use std::collections::BTreeSet;

        use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
            ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, StructCandidate,
            TypeDescriptor, TypeKind,
        };
        use mires_object::opts::Profile;

        use crate::analysis::ascii::FuncAsciiFacts;
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::item::JsName;
        use crate::lower::js::{host, unsize};
        use crate::lower::LowerInput;

        let mk_desc = |id: u128, kind: TypeKind, size: u64, is_indirect: bool| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect,
                ..JsFacts::plain(TypeId(id))
            },
        };
        let build_interns = || {
            let mut interns = Interns::new();
            let s_name = interns.intern_str("String");
            let len_key = interns.intern_str("len");
            let usize_ty = TypeId(1);
            let str_ty = TypeId(2);
            let ref_str_ty = TypeId(3);
            let string_ty = TypeId(4);
            let ref_string_ty = TypeId(5);
            interns.types.insert(mk_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ));
            interns.types.insert(mk_desc(2, TypeKind::Str, 0, true));
            interns.types.insert(mk_desc(
                3,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                8,
                false,
            ));
            let mut str_desc = mk_desc(
                4,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 71,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: s_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(len_key),
                            ty: usize_ty,
                            offset: 0,
                        }]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                12,
                true,
            );
            str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
            interns.types.insert(str_desc);
            interns.types.insert(mk_desc(
                5,
                TypeKind::Reference {
                    pointee: string_ty,
                    mutable: false,
                },
                4,
                false,
            ));
            (interns, ref_str_ty, string_ty, ref_string_ty)
        };

        let lower_const_op = |fn_name: &str,
                              op: StandardOperation,
                              lit: &str,
                              str_repr: crate::lower::StrWireRepr|
         -> String {
            let (mut interns, ref_str_ty, string_ty, _) = build_interns();
            let sym = interns.intern_str("str_case_op");
            let lit_id = interns.intern_str(lit);
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 72,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: Vec::new(),
                    result: string_ty,
                    abi: AbiSignature::default(),
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: ref_str_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: string_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        Op {
                            result: Some(ValueId(0)),
                            origin: OriginId(0),
                            kind: OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(
                                lit_id,
                            )))),
                        },
                        Op {
                            result: Some(ValueId(1)),
                            origin: OriginId(0),
                            kind: OpKind::Call {
                                callee: RCallee::Direct {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 2,
                                            local_hash: 73,
                                        },
                                        instantiation: 1,
                                    },
                                    link_name: sym,
                                },
                                args: vec![ValueId(0)],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Standard(op),
                            },
                        },
                    ],
                    term: RTerm::Return(Some(ValueId(1))),
                }]),
            };
            let heap = HeapPlan::test_unregistered().with_string_capacity_observed(false);
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = JsName::new(fn_name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        // 1. Unicode edge cases const-fold to exact Rust to_lowercase / to_uppercase / to_ascii_lowercase.
        let mut js_fns = Vec::new();
        for (idx, (op, input_s, expected_s)) in [
            (StandardOperation::StrToLowercase, "İ", "i\u{0307}"),
            (StandardOperation::StrToLowercase, "Σ", "σ"),
            (StandardOperation::StrToLowercase, "ΟΔΥΣΣΕΥΣ", "οδυσσευς"),
            (StandardOperation::StrToLowercase, "ẞ", "ß"),
            (StandardOperation::StrToUppercase, "ß", "SS"),
            (StandardOperation::StrToLowercase, "É", "é"),
            (StandardOperation::NativeStrToAsciiLowercase, "ÉAbC", "Éabc"),
            (StandardOperation::NativeStrToAsciiUppercase, "éaBc", "éABC"),
        ]
        .iter()
        .enumerate()
        {
            let host_fn = format!("cf_host_{idx}");
            let bytes_fn = format!("cf_bytes_{idx}");
            let host_js =
                lower_const_op(&host_fn, *op, input_s, crate::lower::StrWireRepr::HostUtf16);
            let bytes_js =
                lower_const_op(&bytes_fn, *op, input_s, crate::lower::StrWireRepr::Bytes);
            assert!(
                !host_js.contains("toLowerCase")
                    && !host_js.contains("toUpperCase")
                    && !host_js.contains("bstr_")
                    && !host_js.contains("nstr_ascii"),
                "const {op:?}({input_s:?}) in HostUtf16 must fold to literal:\n{host_js}"
            );
            assert!(
                !bytes_js.contains("toLowerCase")
                    && !bytes_js.contains("toUpperCase")
                    && !bytes_js.contains("bstr_")
                    && !bytes_js.contains("nstr_ascii"),
                "const {op:?}({input_s:?}) in Bytes must fold to literal:\n{bytes_js}"
            );
            let exp_bytes = crate::lower::bstr::byte_string(expected_s);
            js_fns.push(format!(
                "{host_js}\n{bytes_js}\n\
                 assert.strictEqual({host_fn}().s, {exp_host:?});\n\
                 assert.strictEqual({bytes_fn}().s, {exp_bytes:?});\n",
                exp_host = expected_s,
            ));
        }

        // 2. Dynamic `Bytes` mode: known ASCII via `NativeStrAsStr` uses direct `.toLowerCase()`,
        //    unknown ASCII calls `__rt.bstr_to_lowercase`, and `NativeStrToAsciiLowercase` in
        //    `HostUtf16` with unknown ASCII MUST still call `__rt.nstr_ascii_lower` (never `.toLowerCase()`!).
        let lower_dyn_via_as_str = |op: StandardOperation,
                                    str_repr: crate::lower::StrWireRepr,
                                    mark_ascii: bool|
         -> String {
            let (mut interns, ref_str_ty, string_ty, ref_string_ty) = build_interns();
            let sym_as = interns.intern_str("as_str");
            let sym_op = interns.intern_str("case_op");
            let func = Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 74,
                    },
                    instantiation: 1,
                },
                sig: Signature {
                    arguments: vec![ref_string_ty],
                    result: string_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                cells: IndexVec::new(),
                values: IndexVec::from(vec![
                    ValueDef {
                        ty: ref_string_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: ref_str_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: ref_str_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: string_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op {
                            result: Some(ValueId(1)),
                            origin: OriginId(0),
                            kind: OpKind::Call {
                                callee: RCallee::Direct {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 2,
                                            local_hash: 75,
                                        },
                                        instantiation: 1,
                                    },
                                    link_name: sym_as,
                                },
                                args: vec![ValueId(0)],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                            },
                        },
                        Op {
                            result: Some(ValueId(2)),
                            origin: OriginId(0),
                            kind: OpKind::Copy(ValueId(1)),
                        },
                        Op {
                            result: Some(ValueId(3)),
                            origin: OriginId(0),
                            kind: OpKind::Call {
                                callee: RCallee::Direct {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 2,
                                            local_hash: 76,
                                        },
                                        instantiation: 1,
                                    },
                                    link_name: sym_op,
                                },
                                args: vec![ValueId(2)],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Standard(op),
                            },
                        },
                    ],
                    term: RTerm::Return(Some(ValueId(3))),
                }]),
            };
            let heap = HeapPlan::test_unregistered().with_string_capacity_observed(false);
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = JsName::new("dyn_case".to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let known_set = BTreeSet::from([ValueId(0)]);
            let func_ascii = FuncAsciiFacts {
                known: mark_ascii.then_some(&known_set),
                ..FuncAsciiFacts::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: Some(func_ascii),
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid test func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let bytes_known_ascii = lower_dyn_via_as_str(
            StandardOperation::StrToLowercase,
            crate::lower::StrWireRepr::Bytes,
            true,
        );
        assert!(
            bytes_known_ascii.contains(".toLowerCase()")
                && !bytes_known_ascii.contains("bstr_to_lowercase"),
            "Bytes StrToLowercase on Copy(NativeStrAsStr(known_ascii)) must emit direct .toLowerCase():\n{bytes_known_ascii}"
        );
        let bytes_unknown = lower_dyn_via_as_str(
            StandardOperation::StrToLowercase,
            crate::lower::StrWireRepr::Bytes,
            false,
        );
        assert!(
            bytes_unknown.contains("bstr_to_lowercase"),
            "Bytes StrToLowercase on unknown string MUST keep bstr_to_lowercase:\n{bytes_unknown}"
        );
        let host_ascii_unknown = lower_dyn_via_as_str(
            StandardOperation::NativeStrToAsciiLowercase,
            crate::lower::StrWireRepr::HostUtf16,
            false,
        );
        assert!(
            host_ascii_unknown.contains("nstr_ascii_lower")
                && !host_ascii_unknown.contains(".toLowerCase()"),
            "HostUtf16 NativeStrToAsciiLowercase on unknown string MUST keep nstr_ascii_lower (cannot lowercase non-ASCII):\n{host_ascii_unknown}"
        );
        let host_ascii_known = lower_dyn_via_as_str(
            StandardOperation::NativeStrToAsciiLowercase,
            crate::lower::StrWireRepr::HostUtf16,
            true,
        );
        assert!(
            host_ascii_known.contains(".toLowerCase()")
                && !host_ascii_known.contains("nstr_ascii_lower"),
            "NativeStrToAsciiLowercase on proven ASCII must emit direct .toLowerCase():\n{host_ascii_known}"
        );

        let script = format!(
            "'use strict';\nconst assert = require('node:assert/strict');\n{}",
            js_fns.join("\n")
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "Node Unicode case const-folding test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic Bytes-mode EncodeUtf16 local and escaping functions to verify unlock and fail-closed fallback"
    )]
    fn bytes_mode_local_encode_utf16_unlocks_and_escaping_fails_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm, Root};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DropGlue, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
            NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeId, TypeKind,
            VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::default();
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_enc = interns.intern_str("core::str::iter::EncodeUtf16");
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("$0");
        let sym_str_enc = interns.intern_str("std_str_encode_utf16");
        let sym_enc_next = interns.intern_str("std_encode_utf16_next");

        let sized =
            |sz: u64, al: u64| LayoutFacts::sized(sz, std::num::NonZeroU64::new(al).unwrap());
        let t_u16 = TypeId(10);
        let t_str = TypeId(11);
        let t_ref_str = TypeId(12);
        let t_enc = TypeId(13);
        let t_mut_enc = TypeId(14);
        let t_opt_u16 = TypeId(15);

        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_str),
        });
        interns.intern_type(TypeDescriptor {
            id: t_enc,
            name: Some(sym_enc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_enc)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_mut_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_enc,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_enc),
        });
        let mut opt_u16_desc = TypeDescriptor {
            id: t_opt_u16,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 15,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: sym_none,
                            logical_discr: 0,
                            fields: mires_object::index_vec::IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: sym_some,
                            logical_discr: 1,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(sym_f0),
                                    ty: t_u16,
                                    offset: 0,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: sized(4, 2),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_opt_u16)
            },
        };
        opt_u16_desc.js.shape =
            mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_u16_desc);

        let mk_call = |h: u64,
                       sym: mires_object::jir::StrId,
                       op: StandardOperation,
                       args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: h,
                    },
                    instantiation: 0,
                },
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(op),
            track_caller: CallerLocation::None,
        };

        let lower_fn = |name: &str, escape_iter: bool| -> String {
            let ret_ty = if escape_iter { t_enc } else { t_opt_u16 };
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: if escape_iter { 2 } else { 1 },
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: mires_object::jir::semantic::InlineHint::None,
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let it = b.op(
                e,
                mk_call(10, sym_str_enc, StandardOperation::StrEncodeUtf16, vec![s]),
                t_enc,
                OriginId(0),
            );
            let c_it = b.cell(t_enc, false, OriginId(0));
            b.effect(e, OpKind::CellAlloc(c_it), OriginId(0));
            b.effect(e, OpKind::CellStore { cell: c_it, v: it }, OriginId(0));
            let r_it = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_it),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            let next_v = b.op(
                e,
                mk_call(
                    11,
                    sym_enc_next,
                    StandardOperation::EncodeUtf16Next,
                    vec![r_it],
                ),
                t_opt_u16,
                OriginId(0),
            );
            if escape_iter {
                let loaded = b.op(e, OpKind::CellLoad(c_it), t_enc, OriginId(0));
                b.terminate(e, RTerm::Return(Some(loaded)));
            } else {
                b.effect(
                    e,
                    OpKind::Drop {
                        root: Root::Cell(c_it),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                    OriginId(0),
                );
                b.terminate(e, RTerm::Return(Some(next_v)));
            }
            let func = b.finish();
            let body = Body::Function(FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = crate::item::JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
            let items = crate::lower::js::host::ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let mut heap = crate::analysis::heap::HeapPlan::default()
                .with_native_string(true)
                .with_native_vec(true);
            heap.set_utf16_str_enabled(false);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_local = lower_fn("local_enc", false);
        assert!(
            js_local.contains("charCodeAt")
                && !js_local.contains("std_str_encode_utf16")
                && !js_local.contains("std_encode_utf16_next"),
            "Bytes mode local EncodeUtf16 must unlock charCodeAt lowering:\n{js_local}"
        );
        let js_escape = lower_fn("escape_enc", true);
        assert!(
            js_escape.contains("std_str_encode_utf16")
                && js_escape.contains("std_encode_utf16_next"),
            "Bytes mode escaping EncodeUtf16 MUST fail closed to Rust fallback:\n{js_escape}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds HostUtf16 lowercase + encode_utf16 + size_hint + next function with patched 3-field Chars and verifies exact UTF-16 output in Node"
    )]
    fn host_utf16_lowercase_encode_utf16_patched_chars_matches_rust_in_node() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm, Root};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, DropGlue, FnBody, ItemId,
            Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor,
            TypeId, TypeKind, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::default();
        let sym_str_low = interns.intern_str("std_str_to_lowercase");
        let sym_str_as_str = interns.intern_str("std_string_as_str");
        let sym_str_enc = interns.intern_str("std_str_encode_utf16");
        let sym_enc_next = interns.intern_str("std_encode_utf16_next");
        let sym_enc_hint = interns.intern_str("std_encode_utf16_size_hint");
        let sym_chars_name = interns.intern_str("Chars");
        let sym_enc_name = interns.intern_str("EncodeUtf16");
        let sym_string_name = interns.intern_str("String");
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_s = interns.intern_str("s");
        let sym_start = interns.intern_str("start");
        let sym_end = interns.intern_str("end");
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("0");

        let sized = |size: u64, align: u64| {
            LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap())
        };
        let t_u16 = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        let t_usize = TypeId(11);
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_usize),
        });
        let t_str = TypeId(12);
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        let t_ref_str = TypeId(13);
        let mut ref_str_desc = TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_str),
        };
        ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(ref_str_desc);

        let t_string = TypeId(14);
        interns.intern_type(TypeDescriptor {
            id: t_string,
            name: Some(sym_string_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 14,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_string_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        let t_ref_string = TypeId(15);
        interns.intern_type(TypeDescriptor {
            id: t_ref_string,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_string,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_string),
        });

        let t_chars = TypeId(16);
        interns.intern_type(TypeDescriptor {
            id: t_chars,
            name: Some(sym_chars_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 16,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_s),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_start),
                            ty: t_usize,
                            offset: 16,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_end),
                            ty: t_usize,
                            offset: 20,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_chars)
            },
        });
        let t_enc = TypeId(17);
        interns.intern_type(TypeDescriptor {
            id: t_enc,
            name: Some(sym_enc_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 17,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 24,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(32, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_enc)
            },
        });
        let t_ref_enc = TypeId(18);
        interns.intern_type(TypeDescriptor {
            id: t_ref_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_enc,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_enc),
        });
        let t_mut_enc = TypeId(19);
        interns.intern_type(TypeDescriptor {
            id: t_mut_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_enc,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_enc),
        });

        let mk_opt = |id: TypeId, inner: TypeId, hash: u64| {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: sym_none,
                                logical_discr: 0,
                                fields: mires_object::index_vec::IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: sym_some,
                                logical_discr: 1,
                                fields: mires_object::index_vec::IndexVec::from(vec![
                                    FieldDescriptor {
                                        key: FieldKey::Name(sym_f0),
                                        ty: inner,
                                        offset: 0,
                                    },
                                ]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                layout: sized(8, 4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
            };
            d.js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            d
        };
        let t_opt_u16 = TypeId(20);
        interns.intern_type(mk_opt(t_opt_u16, t_u16, 20));
        let t_opt_usize = TypeId(21);
        interns.intern_type(mk_opt(t_opt_usize, t_usize, 21));
        let t_hint = TypeId(22);
        interns.intern_type(TypeDescriptor {
            id: t_hint,
            name: None,
            kind: TypeKind::Tuple(vec![t_usize, t_opt_usize]),
            layout: sized(16, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_hint)
            },
        });
        let t_res = TypeId(23);
        interns.intern_type(TypeDescriptor {
            id: t_res,
            name: None,
            kind: TypeKind::Tuple(vec![t_hint, t_opt_u16, t_opt_u16, t_opt_u16]),
            layout: sized(48, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_res)
            },
        });

        let mk_call = |h: u64,
                       sym: mires_object::jir::StrId,
                       op: StandardOperation,
                       args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: h,
                    },
                    instantiation: 0,
                },
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(op),
            track_caller: CallerLocation::None,
        };

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_str],
                result: t_res,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: mires_object::jir::semantic::InlineHint::None,
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let s = b.param(t_ref_str, OriginId(0));
        let low = b.op(
            e,
            mk_call(1, sym_str_low, StandardOperation::StrToLowercase, vec![s]),
            t_string,
            OriginId(0),
        );
        let c_low = b.cell(t_string, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(c_low), OriginId(0));
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_low,
                v: low,
            },
            OriginId(0),
        );
        let r_low = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_low),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_string,
            OriginId(0),
        );
        let low_str = b.op(
            e,
            mk_call(
                2,
                sym_str_as_str,
                StandardOperation::StringAsStr,
                vec![r_low],
            ),
            t_ref_str,
            OriginId(0),
        );
        let it = b.op(
            e,
            mk_call(
                3,
                sym_str_enc,
                StandardOperation::StrEncodeUtf16,
                vec![low_str],
            ),
            t_enc,
            OriginId(0),
        );
        let c_it = b.cell(t_enc, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(c_it), OriginId(0));
        b.effect(e, OpKind::CellStore { cell: c_it, v: it }, OriginId(0));
        let r_it_shared = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_it),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_enc,
            OriginId(0),
        );
        let hint = b.op(
            e,
            mk_call(
                4,
                sym_enc_hint,
                StandardOperation::EncodeUtf16SizeHint,
                vec![r_it_shared],
            ),
            t_hint,
            OriginId(0),
        );
        let mut nexts = Vec::new();
        for k in 0..3 {
            let r_it = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_it),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            nexts.push(b.op(
                e,
                mk_call(
                    5 + k,
                    sym_enc_next,
                    StandardOperation::EncodeUtf16Next,
                    vec![r_it],
                ),
                t_opt_u16,
                OriginId(0),
            ));
        }
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c_it),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c_low),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            OriginId(0),
        );
        let out = b.op(
            e,
            OpKind::Aggregate {
                ty: t_res,
                variant: 0,
                active_field: None,
                fields: vec![hint, nexts[0], nexts[1], nexts[2]],
            },
            t_res,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(out)));
        let func = b.finish();

        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = crate::item::JsName::new("host_lower_enc".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut heap = crate::analysis::heap::HeapPlan::default()
            .with_native_string(true)
            .with_native_vec(true);
        heap.set_utf16_str_enabled(false);
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            !js.contains("bstr_out") && !js.contains("bstr_in") && !js.contains("TextEncoder"),
            "HostUtf16 to_lowercase + encode_utf16 must emit zero bstr/TextEncoder round-trips:\n{js}"
        );
        assert!(
            js.contains("start") && js.contains("end") && js.contains("charCodeAt"),
            "patched 3-field Chars must use exact s/start/end keys and charCodeAt:\n{js}"
        );

        let script = format!(
            "{js}\nconst cases = ['Hi', 'É😀', 'İA', 'ΟΔΥΣΣΕΥΣ'];\n\
             const out = cases.map(s => host_lower_enc(s));\n\
             console.log(JSON.stringify(out));"
        );
        let node = test_node::run(test_node::Node::Stdin(&script)).expect("node execution");
        assert!(
            node.status.success(),
            "node failed: {}\njs:\n{js}",
            String::from_utf8_lossy(&node.stderr)
        );
        let stdout = String::from_utf8_lossy(&node.stdout);
        // Check exact UTF-16 code units matching Rust `s.to_lowercase().encode_utf16()`:
        // "Hi" -> "hi" (len 2): 104, 105, None
        // "É😀" -> "é😀" (len 3: 0x00E9=233, 0xD83D=55357, 0xDE00=56832)
        // "İA" -> "i\u{0307}a" (len 3: 105, 775, 97)
        // "ΟΔΥΣΣΕΥΣ" -> "οδυσσευς" (len 8: 959, 948, 965)
        let rust_expected: Vec<(usize, Vec<Option<u16>>)> = ["Hi", "É😀", "İA", "ΟΔΥΣΣΕΥΣ"]
            .iter()
            .map(|s| {
                let low = s.to_lowercase();
                let units: Vec<u16> = low.encode_utf16().collect();
                (
                    units.len(),
                    vec![
                        units.first().copied(),
                        units.get(1).copied(),
                        units.get(2).copied(),
                    ],
                )
            })
            .collect();
        for (len, units) in &rust_expected {
            assert!(
                stdout.contains(&format!("[{len},")),
                "expected size_hint {len} in {stdout}"
            );
            for u in units.iter().flatten() {
                assert!(
                    stdout.contains(&u.to_string()),
                    "expected UTF-16 code unit {u} in {stdout}"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests HostUtf16 StrJoin (Join::join + fused join_generic_copy) in Node across edge cases and fail-closed Bytes mode"
    )]
    fn str_slice_join_host_utf16_executes_in_node_and_fails_closed_in_bytes() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
            FnBody, ItemId, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
        };

        const RUNTIME: &str = include_str!("../../../../../runtime/shim.js");

        let mut interns = Interns::new();
        let alloc_crate = 8888u64;
        let sym_string = interns.intern_str("String");
        let sym_vec = interns.intern_str("Vec");
        let sym_join = interns.intern_str("alloc$str$impl_7_join$h0123456789abcdef");
        let sym_jgc = interns.intern_str("alloc$str$join_generic_copy$h9dae5ad3a620cc0b");
        let sym_from_vec = interns.intern_str("alloc$string$mires_str_from_vec");

        let mk_td = |id: TypeId, kind: TypeKind, is_indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: true,
            },
        };

        let t_u8 = TypeId(10);
        let t_str = TypeId(11);
        let t_ref_str = TypeId(12);
        let t_slice_u8 = TypeId(13);
        let t_ref_u8_slice = TypeId(14);
        let t_string = TypeId(15);
        let t_vec_u8 = TypeId(16);
        let t_slice_string = TypeId(17);
        let t_ref_slice_string = TypeId(18);
        let t_slice_rstr = TypeId(19);
        let t_ref_slice_rstr = TypeId(20);

        let mut d_u8 = mk_td(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            false,
        );
        d_u8.js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: IntWidth::W8,
            });
        interns.intern_type(d_u8);
        let mut d_str = mk_td(t_str, TypeKind::Str, true);
        d_str.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_str);
        let mut d_rstr = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
        );
        d_rstr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_rstr);
        let mut d_su8 = mk_td(t_slice_u8, TypeKind::Slice(t_u8), true);
        d_su8.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_su8);
        let mut d_rsu8 = mk_td(
            t_ref_u8_slice,
            TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            false,
        );
        d_rsu8.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsu8);
        interns.intern_type(mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_string,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            true,
        ));
        interns.intern_type(mk_td(
            t_vec_u8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 2,
                },
                args: vec![t_u8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            true,
        ));
        let mut d_ss = mk_td(t_slice_string, TypeKind::Slice(t_string), true);
        d_ss.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(d_ss);
        let mut d_rss = mk_td(
            t_ref_slice_string,
            TypeKind::Reference {
                pointee: t_slice_string,
                mutable: false,
            },
            false,
        );
        d_rss.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rss);
        let mut d_sr = mk_td(t_slice_rstr, TypeKind::Slice(t_ref_str), true);
        d_sr.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(d_sr);
        let mut d_rsr = mk_td(
            t_ref_slice_rstr,
            TypeKind::Reference {
                pointee: t_slice_rstr,
                mutable: false,
            },
            false,
        );
        d_rsr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsr);

        let alloc_callee = |local_hash: u64, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash,
                },
                instantiation: 0,
            },
            link_name,
        };

        let lower_fn_with = |name: &str,
                             func: mires_jir_ssa::repr::Func,
                             str_repr: crate::lower::StrWireRepr,
                             fat_str: bool|
         -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = crate::item::JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
            let items = crate::lower::js::host::ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let mut heap = crate::analysis::heap::HeapPlan::default()
                .with_native_string(true)
                .with_native_vec(true);
            heap.set_fat_str(fat_str);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };
        let lower_fn = |name: &str,
                        func: mires_jir_ssa::repr::Func,
                        str_repr: crate::lower::StrWireRepr|
         -> String { lower_fn_with(name, func, str_repr, false) };

        // 1. Direct `<[&str] as Join<&str>>::join`
        let f_join_rstr = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_rstr, t_ref_str],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let sl = b.param(t_ref_slice_rstr, OriginId(0));
            let sep = b.param(t_ref_str, OriginId(0));
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(10, sym_join),
                    args: vec![sl, sep],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // 2. Fused `NativeStrFromVec(join_generic_copy(&[String], b" "))` (const byte slice sep)
        let f_fused_const = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_string],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let sl = b.param(t_ref_slice_string, OriginId(0));
            let sep_bytes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Slice(vec![
                    ConstTree::Scalar {
                        bits: u128::from(b' '),
                        width: IntWidth::W8,
                    },
                ])))),
                t_ref_u8_slice,
                OriginId(0),
            );
            let vec_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(11, sym_jgc),
                    args: vec![sl, sep_bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(12, sym_from_vec),
                    args: vec![vec_v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // 3. Fused `NativeStrFromVec(join_generic_copy(&[String], dynamic_u8_slice))`
        let f_fused_dyn = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 3,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_string, t_ref_u8_slice],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let sl = b.param(t_ref_slice_string, OriginId(0));
            let sep = b.param(t_ref_u8_slice, OriginId(0));
            let vec_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(11, sym_jgc),
                    args: vec![sl, sep],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(12, sym_from_vec),
                    args: vec![vec_v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // 4. Fused with elided `&str -> &[u8]` cast
        let f_fused_cast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 4,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_string, t_ref_str],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let sl = b.param(t_ref_slice_string, OriginId(0));
            let sep = b.param(t_ref_str, OriginId(0));
            let sep_bytes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: sep,
                    from: t_ref_str,
                    to: t_ref_u8_slice,
                },
                t_ref_u8_slice,
                OriginId(0),
            );
            let vec_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(11, sym_jgc),
                    args: vec![sl, sep_bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(12, sym_from_vec),
                    args: vec![vec_v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // Directly exercise `try_lower_str_slice_join_call` in `Bytes` mode (independent of the
        // outer `call/mod.rs` dispatch gate) and run the emitted JS in Node.js to prove exact
        // Latin-1 UTF-8 byte-string semantics for Join::join and fused join_generic_copy.
        let lower_join_direct = |name: &str,
                                 func: &mires_jir_ssa::repr::Func,
                                 str_repr: crate::lower::StrWireRepr,
                                 fat_str: bool|
         -> Option<String> {
            let opts = crate::opts::Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
            let mut plan =
                crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
            for v in std::mem::take(&mut plan.inline) {
                plan.names.entry(v).or_insert_with(|| format!("$v{}", v.0));
            }
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let mut heap = HeapPlan::default()
                .with_native_string(true)
                .with_native_vec(true);
            heap.set_fat_str(fat_str);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = crate::lower::js::JsCx::for_test(
                func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    str_repr,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let params: Vec<String> = func
                .params()
                .iter()
                .map(|&p| match cx.expr_of(p).expect("param expr") {
                    jsast::Expr::Ident(id) => id,
                    other => panic!("expected ident param, got {other:?}"),
                })
                .collect();
            let mut body_stmts = Vec::new();
            let mut last_expr = None;
            for op in func.blocks[mires_jir_ssa::repr::RBlockId(0)].all_ops() {
                if let OpKind::Call {
                    callee,
                    args,
                    track_caller,
                    semantic,
                } = &op.kind
                {
                    let Some(super::Lowered::Value(setup, expr)) = cx
                        .try_lower_str_slice_join_call(op, callee, args, *track_caller, semantic)
                        .expect("try_lower_str_slice_join_call")
                    else {
                        return None;
                    };
                    body_stmts.extend(setup);
                    if let Some(res) = op.result {
                        if let jsast::Expr::Ident(id) = cx.expr_of(res).expect("res expr") {
                            body_stmts.push(jsast::Stmt::Let(id.clone(), Some(expr)));
                            last_expr = Some(jsast::id(id));
                        } else {
                            last_expr = Some(expr);
                        }
                    }
                }
            }
            body_stmts.push(jsast::Stmt::Return(last_expr));
            let decl = jsast::Stmt::FunctionDecl {
                name: name.to_owned(),
                params,
                body: body_stmts,
            };
            Some(jsast::stmt_to_string(&decl))
        };

        let js_rstr = lower_fn(
            "join_rstr",
            f_join_rstr.clone(),
            crate::lower::StrWireRepr::HostUtf16,
        );
        let js_const = lower_fn(
            "join_const",
            f_fused_const.clone(),
            crate::lower::StrWireRepr::HostUtf16,
        );
        let js_dyn = lower_fn(
            "join_dyn",
            f_fused_dyn.clone(),
            crate::lower::StrWireRepr::HostUtf16,
        );
        let js_cast = lower_fn(
            "join_cast",
            f_fused_cast.clone(),
            crate::lower::StrWireRepr::HostUtf16,
        );
        let js_bytes_rstr = lower_join_direct(
            "join_bytes_rstr",
            &f_join_rstr,
            crate::lower::StrWireRepr::Bytes,
            false,
        )
        .expect("join_bytes_rstr must intercept in Bytes mode");
        let js_bytes_const = lower_join_direct(
            "join_bytes_const",
            &f_fused_const,
            crate::lower::StrWireRepr::Bytes,
            false,
        )
        .expect("join_bytes_const must intercept in Bytes mode");
        let js_bytes_dyn = lower_join_direct(
            "join_bytes_dyn",
            &f_fused_dyn,
            crate::lower::StrWireRepr::Bytes,
            false,
        )
        .expect("join_bytes_dyn must intercept in Bytes mode");
        let js_bytes_cast = lower_join_direct(
            "join_bytes_cast",
            &f_fused_cast,
            crate::lower::StrWireRepr::Bytes,
            false,
        )
        .expect("join_bytes_cast must intercept in Bytes mode");
        assert!(
            lower_join_direct(
                "join_fat",
                &f_join_rstr,
                crate::lower::StrWireRepr::FatSlice,
                true,
            )
            .is_none(),
            "fat_str mode must fail closed in try_lower_str_slice_join_call"
        );
        let js_fat_str = lower_fn_with(
            "join_fat",
            f_join_rstr,
            crate::lower::StrWireRepr::FatSlice,
            true,
        );

        for (label, js) in [
            ("join_rstr", &js_rstr),
            ("join_const", &js_const),
            ("join_dyn", &js_dyn),
            ("join_cast", &js_cast),
            ("join_bytes_rstr", &js_bytes_rstr),
            ("join_bytes_const", &js_bytes_const),
            ("join_bytes_dyn", &js_bytes_dyn),
            ("join_bytes_cast", &js_bytes_cast),
        ] {
            assert!(
                !js.contains("join_generic_copy") && !js.contains("impl_7_join"),
                "{label} must intercept StrJoin in both HostUtf16 and Bytes modes:\n{js}"
            );
        }
        assert!(
            js_fat_str.contains("impl_7_join"),
            "fat_str mode must fail closed and keep normal call:\n{js_fat_str}"
        );

        let script = format!(
            "{RUNTIME}\n\
             {js_rstr}\n\
             {js_const}\n\
             {js_dyn}\n\
             {js_cast}\n\
             {js_bytes_rstr}\n\
             {js_bytes_const}\n\
             {js_bytes_dyn}\n\
             {js_bytes_cast}\n\
             const enc = new TextEncoder();\n\
             const bs = (s) => {{ const a = enc.encode(s); return {{ $b: a, $o: 0, $l: a.length }}; }};\n\
             const ss = (arr, o = 0, l = arr.length - o) => ({{ $b: arr.map(s => ({{ s }})), $o: o, $l: l }});\n\
             const rs = (arr, o = 0, l = arr.length - o) => ({{ $b: arr, $o: o, $l: l }});\n\
             const bss = (arr, o = 0, l = arr.length - o) => ({{ $b: arr.map(s => ({{ s: __rt.bstr_in(s) }})), $o: o, $l: l }});\n\
             const brs = (arr, o = 0, l = arr.length - o) => ({{ $b: arr.map(s => __rt.bstr_in(s)), $o: o, $l: l }});\n\
             // Empty, single, multi, non-zero offset, Unicode/surrogate elements & separator (HostUtf16)\n\
             if (join_rstr(rs([]), ' ').s !== '') throw new Error('empty rstr');\n\
             if (join_rstr(rs(['solo']), '—😀—').s !== 'solo') throw new Error('single rstr');\n\
             if (join_rstr(rs(['x', 'héllo', '🚀', '世界', 'y'], 1, 3), '—😀—').s !== 'héllo—😀—🚀—😀—世界') throw new Error('offset unicode rstr');\n\
             if (join_const(ss([])).s !== '') throw new Error('empty const');\n\
             const oneArr = [{{ s: 'alpha' }}];\n\
             const oneOut = join_const({{ $b: oneArr, $o: 0, $l: 1 }});\n\
             if (oneOut.s !== 'alpha' || oneOut === oneArr[0]) throw new Error('single owned must return fresh String');\n\
             if (join_const(ss(['p', 'a', 'b', 'c', 'q'], 1, 3)).s !== 'a b c') throw new Error('offset const');\n\
             if (join_dyn(ss(['a', 'b', 'c']), bs('')).s !== 'abc') throw new Error('empty dyn sep');\n\
             if (join_dyn(ss(['a', 'b', 'c']), bs(',')).s !== 'a,b,c') throw new Error('1-byte ascii dyn sep');\n\
             if (join_dyn(ss(['a', '😀', 'z']), bs('—😀—')).s !== 'a—😀—😀—😀—z') throw new Error('utf8 emoji dyn sep');\n\
             if (join_cast(ss(['x', 'y', 'z']), '::').s !== 'x::y::z') throw new Error('cast sep');\n\
             // Exact UTF-8 Latin-1 byte-string semantics in Bytes mode\n\
             if (__rt.bstr_out(join_bytes_rstr(brs([]), __rt.bstr_in(' ')).s) !== '') throw new Error('bytes empty rstr');\n\
             if (__rt.bstr_out(join_bytes_rstr(brs(['x', 'héllo', '🚀', '世界', 'y'], 1, 3), __rt.bstr_in('—😀—')).s) !== 'héllo—😀—🚀—😀—世界') throw new Error('bytes offset unicode rstr');\n\
             if (__rt.bstr_out(join_bytes_const(bss(['p', 'a', 'b', 'c', 'q'], 1, 3)).s) !== 'a b c') throw new Error('bytes offset const');\n\
             if (__rt.bstr_out(join_bytes_dyn(bss(['a', 'b', 'c']), bs('')).s) !== 'abc') throw new Error('bytes empty dyn sep');\n\
             if (__rt.bstr_out(join_bytes_dyn(bss(['a', 'b', 'c']), bs(',')).s) !== 'a,b,c') throw new Error('bytes 1-byte dyn sep');\n\
             if (__rt.bstr_out(join_bytes_dyn(bss(['a', '😀', 'z']), bs('—😀—')).s) !== 'a—😀—😀—😀—z') throw new Error('bytes utf8 emoji dyn sep');\n\
             if (__rt.bstr_out(join_bytes_cast(bss(['x', '😀', 'z']), __rt.bstr_in('::')).s) !== 'x::😀::z') throw new Error('bytes cast sep');\n\
             console.log('ok');\n"
        );
        let node = test_node::run(test_node::Node::Stdin(&script)).expect("node execution");
        assert!(
            node.status.success(),
            "node failed:\nstderr: {}\njs_dyn:\n{js_dyn}",
            String::from_utf8_lossy(&node.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "lowers Map<EncodeUtf16, ZstClosure> in HostUtf16 and Bytes modes and runs in Node"
    )]
    fn map_encode_utf16_transparent_wrapper_lowers_and_runs_in_node() {
        use crate::opts::{OptimizerConfig, Opts, Profile};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
            ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx,
            FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, StructMeta, TransparentField, TypeDescriptor, TypeId,
            TypeKind, VariantDescriptor,
        };

        const RUNTIME: &str = include_str!("../../../../../runtime/shim.js");

        let mut interns = Interns::new();
        let sym_enc = interns.intern_str("EncodeUtf16");
        let sym_map = interns.intern_str("Map");
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_iter = interns.intern_str("iter");
        let sym_f = interns.intern_str("f");
        let sym_s = interns.intern_str("s");
        let sym_start = interns.intern_str("start");
        let sym_end = interns.intern_str("end");
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("_0");
        let sym_str_enc = interns.intern_str("core$str$encode_utf16");
        let sym_enc_next = interns.intern_str("core$str$EncodeUtf16$next");

        let mk_td = |id: TypeId, kind: TypeKind, indirect: bool, zst: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: if zst {
                LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap())
            } else {
                LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap())
            },
            js: JsFacts {
                is_indirect: indirect,
                ..JsFacts::plain(id)
            },
        };

        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_u16 = TypeId(3);
        let t_usize = TypeId(4);
        let t_chars = TypeId(5);
        let t_enc = TypeId(6);
        let t_zst = TypeId(7);
        let t_map = TypeId(8);
        let t_mut_map = TypeId(9);
        let t_mut_enc = TypeId(10);
        let t_opt_u16 = TypeId(11);

        interns.intern_type(mk_td(t_str, TypeKind::Str, true, false));
        let mut d_ref_str = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);
        let mut d_u16 = mk_td(
            t_u16,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            false,
            false,
        );
        d_u16.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W16,
        });
        interns.intern_type(d_u16);
        let mut d_usize = mk_td(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        );
        d_usize.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(d_usize);

        interns.intern_type(mk_td(
            t_chars,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_s),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_start),
                            ty: t_usize,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_end),
                            ty: t_usize,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(
            t_enc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(t_zst, TypeKind::Tuple(Vec::new()), false, true));
        let mut d_map = mk_td(
            t_map,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![t_enc, t_zst],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_iter),
                            ty: t_enc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_f),
                            ty: t_zst,
                            offset: 20,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        );
        d_map.js.peeled = t_enc;
        d_map.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: t_enc,
        });
        interns.intern_type(d_map);
        let mut d_mut_map = mk_td(
            t_mut_map,
            TypeKind::Reference {
                pointee: t_map,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_map.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_map);
        let mut d_mut_enc = mk_td(
            t_mut_enc,
            TypeKind::Reference {
                pointee: t_enc,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_enc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_enc);
        let mut d_opt_u16 = mk_td(
            t_opt_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: sym_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: sym_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(sym_f0),
                                ty: t_u16,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            true,
            false,
        );
        d_opt_u16.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(d_opt_u16);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 201,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_str],
                result: t_opt_u16,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p_s = b.param(t_ref_str, OriginId(0));
        let e = FuncBuilder::ENTRY;
        let enc = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 50,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_str_enc,
                },
                args: vec![p_s],
                semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                track_caller: CallerLocation::None,
            },
            t_enc,
            OriginId(0),
        );
        let zst = b.op(e, OpKind::Const(ConstTree::Unit), t_zst, OriginId(0));
        let map_v = b.op(
            e,
            OpKind::Aggregate {
                ty: t_map,
                variant: 0,
                active_field: None,
                fields: vec![enc, zst],
            },
            t_map,
            OriginId(0),
        );
        let c_map = b.cell(t_map, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(c_map), OriginId(0));
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_map,
                v: map_v,
            },
            OriginId(0),
        );
        let ref_map = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_map),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_map,
            OriginId(0),
        );
        let ref_enc = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(ref_map),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_enc,
                    },
                ],
                mutable: true,
            },
            t_mut_enc,
            OriginId(0),
        );
        let _u0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 51,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_enc_next,
                },
                args: vec![ref_enc],
                semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                track_caller: CallerLocation::None,
            },
            t_opt_u16,
            OriginId(0),
        );
        let u1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 51,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_enc_next,
                },
                args: vec![ref_enc],
                semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                track_caller: CallerLocation::None,
            },
            t_opt_u16,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(u1)));
        let func = b.finish();

        let lower_one = |name: &str, str_repr: crate::lower::StrWireRepr| {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = crate::item::JsName::new(name.to_owned());
            let summary =
                crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = crate::lower::js::host::ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_host = lower_one("second_u16_host", crate::lower::StrWireRepr::HostUtf16);
        let js_bytes = lower_one("second_u16_bytes", crate::lower::StrWireRepr::Bytes);
        for (label, js) in [("HostUtf16", &js_host), ("Bytes", &js_bytes)] {
            assert!(
                js.contains("charCodeAt") && !js.contains("core$str$encode_utf16"),
                "{label} Map<EncodeUtf16, ZST> must intercept via charCodeAt:\n{js}"
            );
        }

        let script = format!(
            "{RUNTIME}\n\
             {js_host}\n\
             {js_bytes}\n\
             const h_ab = second_u16_host('ab');\n\
             if (h_ab.TAG !== 'Some' || h_ab._0 !== 0x62) throw new Error('host ab: ' + JSON.stringify(h_ab));\n\
             const h_em = second_u16_host('😀');\n\
             if (h_em.TAG !== 'Some' || h_em._0 !== 0xDE00) throw new Error('host emoji low surrogate: ' + JSON.stringify(h_em));\n\
             const h_one = second_u16_host('€');\n\
             if (h_one.TAG !== 'None') throw new Error('host single bmp: ' + JSON.stringify(h_one));\n\
             const b_em = second_u16_bytes(__rt.bstr_in('😀'));\n\
             if (b_em.TAG !== 'Some' || b_em._0 !== 0xDE00) throw new Error('bytes emoji low surrogate: ' + JSON.stringify(b_em));\n\
             console.log('ok');\n"
        );
        let node = test_node::run(test_node::Node::Stdin(&script)).expect("node execution");
        assert!(
            node.status.success(),
            "node failed:\nstderr: {}\njs_host:\n{js_host}\njs_bytes:\n{js_bytes}",
            String::from_utf8_lossy(&node.stderr)
        );
        assert!(
            js_host.contains("} else {") && js_bytes.contains("} else {"),
            "EncodeUtf16Next must emit if/else without pre-allocating dead None:\n{js_host}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "lowers 1-arg Concat::concat and fused/unfused encode_utf16().count() in HostUtf16 and Bytes modes and runs in Node"
    )]
    fn str_slice_concat_and_fused_encode_utf16_count_run_in_node_and_fail_closed() {
        use crate::opts::{OptimizerConfig, Opts, Profile};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_jsast::jsast;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor,
            TypeId, TypeKind,
        };

        const RUNTIME: &str = include_str!("../../../../../runtime/shim.js");

        let mut interns = Interns::new();
        let sym_string = interns.intern_str("String");
        let sym_vec = interns.intern_str("vec");
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_enc = interns.intern_str("EncodeUtf16");
        let sym_s = interns.intern_str("s");
        let sym_start = interns.intern_str("start");
        let sym_end = interns.intern_str("end");
        let sym_concat_rstr = interns.intern_str("alloc$slice$impl_7_concat$h0123456789abcdef");
        let sym_concat_str = interns.intern_str("alloc$str$impl_2_concat$hfedcba9876543210");
        let sym_str_enc = interns.intern_str("core$str$encode_utf16");
        let sym_enc_cnt = interns.intern_str("core$str$EncodeUtf16$count");
        let sym_enc_hint = interns.intern_str("core$str$EncodeUtf16$size_hint");

        let mk_td = |id: TypeId, kind: TypeKind, indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                ..JsFacts::plain(id)
            },
        };

        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_string = TypeId(3);
        let t_slice_rstr = TypeId(4);
        let t_ref_slice_rstr = TypeId(5);
        let t_slice_string = TypeId(6);
        let t_ref_slice_string = TypeId(7);
        let t_usize = TypeId(8);
        let t_u16 = TypeId(9);
        let t_chars = TypeId(10);
        let t_enc = TypeId(11);
        let t_ref_enc = TypeId(12);

        interns.intern_type(mk_td(t_str, TypeKind::Str, true));
        let mut d_ref_str = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
        );
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);
        interns.intern_type(mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_string,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_vec),
                        ty: t_usize,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            true,
        ));
        interns.intern_type(mk_td(t_slice_rstr, TypeKind::Slice(t_ref_str), true));
        let mut d_ref_slice_rstr = mk_td(
            t_ref_slice_rstr,
            TypeKind::Reference {
                pointee: t_slice_rstr,
                mutable: false,
            },
            false,
        );
        d_ref_slice_rstr.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_ref_slice_rstr);
        interns.intern_type(mk_td(t_slice_string, TypeKind::Slice(t_string), true));
        let mut d_ref_slice_string = mk_td(
            t_ref_slice_string,
            TypeKind::Reference {
                pointee: t_slice_string,
                mutable: false,
            },
            false,
        );
        d_ref_slice_string.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_ref_slice_string);

        let mut d_usize = mk_td(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
        );
        d_usize.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(d_usize);
        let mut d_u16 = mk_td(
            t_u16,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            false,
        );
        d_u16.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W16,
        });
        interns.intern_type(d_u16);
        interns.intern_type(mk_td(
            t_chars,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_s),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_start),
                            ty: t_usize,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_end),
                            ty: t_usize,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
        ));
        interns.intern_type(mk_td(
            t_enc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
        ));
        let mut d_ref_enc = mk_td(
            t_ref_enc,
            TypeKind::Reference {
                pointee: t_enc,
                mutable: false,
            },
            false,
        );
        d_ref_enc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_enc);

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        let mk_concat = |h: u64, arg_ty: TypeId, link_name| {
            let mut b = FuncBuilder::new(
                mk_item(h),
                Signature {
                    arguments: vec![arg_ty],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let sl = b.param(arg_ty, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: h + 100,
                            },
                            instantiation: 0,
                        },
                        link_name,
                    },
                    args: vec![sl],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        let f_concat_rstr = mk_concat(301, t_ref_slice_rstr, sym_concat_rstr);
        let f_concat_string = mk_concat(302, t_ref_slice_string, sym_concat_str);

        let mk_count = |h: u64, extra_use: bool| {
            let mut b = FuncBuilder::new(
                mk_item(h),
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let iter = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(400),
                        link_name: sym_str_enc,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                t_enc,
                OriginId(0),
            );
            if extra_use {
                let _ = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(401),
                            link_name: sym_enc_hint,
                        },
                        args: vec![iter],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    t_usize,
                    OriginId(0),
                );
            }
            let cnt = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(402),
                        link_name: sym_enc_cnt,
                    },
                    args: vec![iter],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Count),
                    track_caller: CallerLocation::None,
                },
                t_usize,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cnt)));
            b.finish()
        };

        let f_fused_cnt = mk_count(303, false);
        let f_unfused_cnt = mk_count(304, true);

        let lower_one = |name: &str,
                         func: &mires_jir_ssa::repr::Func,
                         str_repr: crate::lower::StrWireRepr,
                         fat_str: bool| {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = crate::item::JsName::new(name.to_owned());
            let summary =
                crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let items = crate::lower::js::host::ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let heap = crate::analysis::heap::HeapPlan::default().with_native_string(!fat_str);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let lower_concat_direct = |name: &str,
                                   func: &mires_jir_ssa::repr::Func,
                                   str_repr: crate::lower::StrWireRepr,
                                   fat_str: bool|
         -> Option<String> {
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let mut plan =
                crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
            for v in std::mem::take(&mut plan.inline) {
                plan.names.entry(v).or_insert_with(|| format!("$v{}", v.0));
            }
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let mut heap = HeapPlan::default().with_native_string(true);
            heap.set_fat_str(fat_str);
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = crate::lower::js::JsCx::for_test(
                func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    str_repr,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let params: Vec<String> = func
                .params()
                .iter()
                .map(|&p| match cx.expr_of(p).expect("param expr") {
                    jsast::Expr::Ident(id) => id,
                    other => panic!("expected ident param, got {other:?}"),
                })
                .collect();
            let op = func.blocks[mires_jir_ssa::repr::RBlockId(0)]
                .all_ops()
                .next()
                .expect("call op");
            let OpKind::Call {
                callee,
                args,
                track_caller,
                semantic,
            } = &op.kind
            else {
                panic!("expected call");
            };
            let Some(super::Lowered::Value(mut body_stmts, expr)) = cx
                .try_lower_str_slice_join_call(op, callee, args, *track_caller, semantic)
                .expect("try_lower_str_slice_join_call")
            else {
                return None;
            };
            body_stmts.push(jsast::Stmt::Return(Some(expr)));
            Some(jsast::stmt_to_string(&jsast::Stmt::FunctionDecl {
                name: name.to_owned(),
                params,
                body: body_stmts,
            }))
        };

        let js_cat_rstr_h = lower_one(
            "cat_rstr_h",
            &f_concat_rstr,
            crate::lower::StrWireRepr::HostUtf16,
            false,
        );
        let js_cat_str_b = lower_concat_direct(
            "cat_str_b",
            &f_concat_string,
            crate::lower::StrWireRepr::Bytes,
            false,
        )
        .expect("Concat::concat must intercept in Bytes mode");
        assert!(
            lower_concat_direct(
                "cat_fat_direct",
                &f_concat_rstr,
                crate::lower::StrWireRepr::FatSlice,
                true,
            )
            .is_none(),
            "fat_str mode must fail closed on direct Bytes Concat::concat"
        );
        let js_cat_fat = lower_one(
            "cat_fat",
            &f_concat_rstr,
            crate::lower::StrWireRepr::FatSlice,
            true,
        );
        assert!(
            !js_cat_rstr_h.contains("impl_7_concat") && !js_cat_str_b.contains("impl_2_concat"),
            "Concat::concat must intercept inline in HostUtf16 and Bytes:\n{js_cat_rstr_h}\n{js_cat_str_b}"
        );
        assert!(
            js_cat_fat.contains("impl_7_concat"),
            "fat_str mode must fail closed on Concat::concat:\n{js_cat_fat}"
        );

        let js_cnt_h = lower_one(
            "cnt_h",
            &f_fused_cnt,
            crate::lower::StrWireRepr::HostUtf16,
            false,
        );
        let js_cnt_b = lower_one(
            "cnt_b",
            &f_fused_cnt,
            crate::lower::StrWireRepr::Bytes,
            false,
        );
        let js_cnt_unfused = lower_one(
            "cnt_unfused",
            &f_unfused_cnt,
            crate::lower::StrWireRepr::Bytes,
            false,
        );
        assert!(
            js_cnt_h.contains(".length")
                && !js_cnt_h.contains("chars:")
                && !js_cnt_h.contains("bstr_out"),
            "HostUtf16 fused encode_utf16().count() must emit direct .length:\n{js_cnt_h}"
        );
        assert!(
            js_cnt_b.contains("_bstr_is_ascii")
                && js_cnt_b.contains("bstr_out")
                && !js_cnt_b.contains("chars:"),
            "Bytes fused encode_utf16().count() must fast-path ASCII without iterator allocation:\n{js_cnt_b}"
        );
        assert!(
            js_cnt_unfused.contains("chars:") || js_cnt_unfused.contains("core$str$encode_utf16"),
            "multi-use EncodeUtf16 must fail closed and NOT elide iterator:\n{js_cnt_unfused}"
        );

        let script = format!(
            "{RUNTIME}\n\
             {js_cat_rstr_h}\n\
             {js_cat_str_b}\n\
             {js_cnt_h}\n\
             {js_cnt_b}\n\
             const rs = (arr, o = 0, l = arr.length - o) => ({{ $b: arr, $o: o, $l: l }});\n\
             const bss = (arr, o = 0, l = arr.length - o) => ({{ $b: arr.map(s => ({{ s: __rt.bstr_in(s) }})), $o: o, $l: l }});\n\
             if (cat_rstr_h(rs([])).s !== '') throw new Error('empty cat');\n\
             if (cat_rstr_h(rs(['x', 'héllo', '🚀', '世界', 'y'], 1, 3)).s !== 'héllo🚀世界') throw new Error('host cat');\n\
             const oneArr = [{{ s: __rt.bstr_in('solo') }}];\n\
             const oneOut = cat_str_b({{ $b: oneArr, $o: 0, $l: 1 }});\n\
             if (__rt.bstr_out(oneOut.s) !== 'solo' || oneOut === oneArr[0]) throw new Error('bytes single fresh');\n\
             if (__rt.bstr_out(cat_str_b(bss(['p', 'héllo', '🚀', '世界', 'q'], 1, 3)).s) !== 'héllo🚀世界') throw new Error('bytes cat');\n\
             for (const [s, expected] of [['', 0], ['hello', 5], ['café', 4], ['世界', 2], ['🚀', 2], ['a😀b世界', 6]]) {{\n\
               if (cnt_h(s) !== expected) throw new Error('cnt_h ' + s);\n\
               if (cnt_b(__rt.bstr_in(s)) !== expected) throw new Error('cnt_b ' + s);\n\
             }}\n\
             console.log('ok');\n"
        );
        let node = test_node::run(test_node::Node::Stdin(&script)).expect("node execution");
        assert!(
            node.status.success(),
            "node failed:\nstderr: {}\njs_cnt_b:\n{js_cnt_b}",
            String::from_utf8_lossy(&node.stderr)
        );
    }
}
