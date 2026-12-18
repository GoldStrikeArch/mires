//! Universal native `{ s: byteString, cap: number }` `String` hooks and
//! `str::to_{lower,upper}case` lowering.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast;
use mires_object::jir::semantic::StandardOperation;
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, value, JsCx, Res};
use super::Lowered;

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
        let s_obj = self.bind_atom(s_expr, &mut setup);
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

    fn lower_native_str_construct_and_query(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeStrNew => Ok(Some(Lowered::value(jsast::object_of(vec![
                ("s", jsast::string("")),
                ("cap", jsast::num(0)),
            ])))),
            StandardOperation::NativeStrWithCapacity => {
                let [cap_v] = args else {
                    return Ok(None);
                };
                if let Some(c) = self.const_scalar_u128(*cap_v) {
                    if c <= 2_147_483_647 {
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            ("s", jsast::string("")),
                            ("cap", jsast::num(c as f64)),
                        ]))));
                    }
                }
                let cap = self.expr_of(*cap_v)?;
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
                let s = self.bind_atom(s_expr, &mut setup);
                let obj =
                    jsast::object_of(vec![("s", s.clone()), ("cap", jsast::member(s, "length"))]);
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
                Ok(Some(Lowered::value(jsast::member(
                    jsast::member(s, "s"),
                    "length",
                ))))
            }
            StandardOperation::NativeStrCapacity => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(s_expr, &mut setup);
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
                let s = self.expr_of(*s_v)?;
                let rhs = self.expr_of(*rhs_v)?;
                let stmt = if self.heap().string_capacity_observed {
                    jsast::expr_stmt(shim_call(ShimHelper::NstrPush, vec![s, rhs]))
                } else {
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(s, "s"),
                        rhs,
                    ))
                };
                Ok(Some(Lowered::Done(vec![stmt])))
            }
            StandardOperation::NativeStrPush => {
                let [s_v, ch_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let track_cap = self.heap().string_capacity_observed;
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
                let s = self.bind_atom(s, &mut setup);
                let ch_expr = self.expr_of(*ch_v)?;
                let ch = self.bind_atom(ch_expr, &mut setup);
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
                let s = self.bind_atom(s_expr, &mut setup);
                let new_len_expr = self.expr_of(*len_v)?;
                let new_len = self.bind_atom(new_len_expr, &mut setup);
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
                let s = self.bind_atom(s_expr, &mut setup);
                let is_prepend = self.is_const_zero_val(*start_v) && self.is_const_zero_val(*end_v);
                let concat = if is_prepend {
                    let rep = self.expr_of(*rep_v)?;
                    jsast::binary(jsast::BinOp::Add, rep, jsast::member(s.clone(), "s"))
                } else {
                    let start_expr = self.expr_of(*start_v)?;
                    let start = self.bind_atom(start_expr, &mut setup);
                    let end_expr = self.expr_of(*end_v)?;
                    let end = self.bind_atom(end_expr, &mut setup);
                    let rep_expr = self.expr_of(*rep_v)?;
                    let rep = self.bind_atom(rep_expr, &mut setup);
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
                if self.heap().string_capacity_observed {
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
                let s = self.bind_atom(s_expr, &mut setup);
                let start_expr = self.expr_of(*start_v)?;
                let start = self.bind_atom(start_expr, &mut setup);
                let end_expr = self.expr_of(*end_v)?;
                let end = self.bind_atom(end_expr, &mut setup);
                let sub =
                    jsast::method_call(jsast::member(s.clone(), "s"), "slice", vec![start, end]);
                let stmt = if self.heap().string_capacity_observed {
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
                let mut setup = Vec::new();
                let dst_expr = self.expr_of(*dst_v)?;
                let dst = self.bind_atom(dst_expr, &mut setup);
                let src_expr = self.expr_of(*src_v)?;
                let src = self.bind_atom(src_expr, &mut setup);
                let src_s = jsast::member(src, "s");
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(dst.clone(), "s"),
                    src_s.clone(),
                ));
                if self.heap().string_capacity_observed {
                    setup.push(jsast::expr_stmt(shim_call(ShimHelper::NstrGrow, vec![dst])));
                } else {
                    let dst_cap = jsast::member(dst.clone(), "cap");
                    let src_len = jsast::member(src_s, "length");
                    setup.push(jsast::if_(
                        jsast::binary(jsast::BinOp::Gt, src_len.clone(), dst_cap),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::member(dst, "cap"),
                            src_len,
                        )],
                    ));
                }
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
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(s_expr, &mut setup);
                let min_cap_expr = self.expr_of(*min_v)?;
                let min_cap = self.bind_atom(min_cap_expr, &mut setup);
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
                let v = self.bind_atom(v_expr, &mut setup);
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
                    let obj = jsast::object_of(vec![
                        ("s", s_expr),
                        ("cap", jsast::member(buf, "length")),
                    ]);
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
                let obj = jsast::object_of(vec![("s", s_id), ("cap", jsast::member(inner, "cap"))]);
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
                        self.heap().native_vec_enabled && !self.heap().has_disqualified_vecs()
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
                let s = self.expr_of(*s_v)?;
                Ok(Some(Lowered::value(shim_call(
                    ShimHelper::NstrAsciiLower,
                    vec![s],
                ))))
            }
            StandardOperation::NativeStrToAsciiUppercase => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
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
                let s = self.expr_of(*s_v)?;
                let converted = if self.is_host_utf16() || self.is_known_ascii(*s_v) {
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
                let (bind, t) = self.temp(converted);
                let obj =
                    jsast::object_of(vec![("s", t.clone()), ("cap", jsast::member(t, "length"))]);
                Ok(Some(Lowered::Value(vec![bind], obj)))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    /// Lowers `String::from_utf16`, `str::encode_utf16`, `EncodeUtf16::{next, size_hint, count}`,
    /// and `Vec<u16>::{from_iter, extend}(EncodeUtf16)`.
    #[expect(
        clippy::too_many_lines,
        reason = "handles all 7 UTF-16 string and EncodeUtf16 StandardOperation variants in one dispatch"
    )]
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
            StandardOperation::StrFromUtf16 => {
                if !self.heap().native_string_enabled || self.is_fat_str() {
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
                let mut setup = Vec::new();
                let slice_expr = self.expr_of(*slice_v)?;
                let sl = self.bind_atom(slice_expr, &mut setup);
                if self.utf16_str_enabled() {
                    let ok_val = if self.is_host_utf16() {
                        let nstr = jsast::object_of(vec![
                            ("s", sl.clone()),
                            ("cap", jsast::member(sl.clone(), "length")),
                        ]);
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
                        let (bind_b, b_id) =
                            self.temp(shim_call(ShimHelper::BstrIn, vec![sl.clone()]));
                        let nstr = jsast::object_of(vec![
                            ("s", b_id.clone()),
                            ("cap", jsast::member(b_id, "length")),
                        ]);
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
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident(res_name.clone()),
                                    ok_e,
                                ),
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
                let nstr = jsast::object_of(vec![
                    ("s", s_id.clone()),
                    ("cap", jsast::member(s_id.clone(), "length")),
                ]);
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
            StandardOperation::StrEncodeUtf16 => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let Some(result) = op.result else {
                    return Ok(None);
                };
                // Fused fast path: when `s.encode_utf16()` is consumed solely by
                // `VecFromEncodeUtf16` or `VecExtendEncodeUtf16` (in either `Bytes` or
                // `HostUtf16` mode), elide iterator allocation completely.
                if self.heap().native_vec_enabled
                    && !self.is_fat_str()
                    && self.encode_utf16_consumed_only_by_vec_op(result)
                {
                    return Ok(Some(Lowered::value(jsast::undefined())));
                }
                if !self.is_host_utf16() {
                    return Ok(None);
                }
                let res_ty = self.ty_of(result)?;
                let Some((chars_key, extra_key)) = self.encode_utf16_outer_keys(res_ty) else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let s_expr = self.expr_of(*s_v)?;
                let s = self.bind_atom(s_expr, &mut setup);
                let chars_obj = jsast::object_of(vec![
                    ("s", s.clone()),
                    ("i", jsast::num(0)),
                    ("e", jsast::member(s, "length")),
                ]);
                let iter_obj =
                    jsast::object(vec![(chars_key, chars_obj), (extra_key, jsast::num(0))]);
                Ok(Some(Lowered::Value(setup, iter_obj)))
            }
            StandardOperation::EncodeUtf16Next => {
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
                let Some((chars_key, _extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                    return Ok(None);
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
                let iter_id = self.bind_atom(iter_expr, &mut setup);
                let (bind_c, c_id) = self.temp(jsast::member(iter_id, chars_key));
                setup.push(bind_c);
                let (bind_i, i_id) = self.temp(jsast::member(c_id.clone(), "i"));
                setup.push(bind_i);
                let unit = jsast::method_call(
                    jsast::member(c_id.clone(), "s"),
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
                let (decl_r, r_name) = self.temp_var(none_val);
                setup.push(decl_r);
                let r_id = jsast::id(r_name.clone());
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Lt,
                        i_id.clone(),
                        jsast::member(c_id.clone(), "e"),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(c_id, "i"),
                            jsast::binary(
                                jsast::BinOp::BitOr,
                                jsast::binary(jsast::BinOp::Add, i_id, jsast::num(1)),
                                jsast::num(0),
                            ),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident(r_name), some_val),
                    ],
                ));
                Ok(Some(Lowered::Value(setup, r_id)))
            }
            StandardOperation::EncodeUtf16SizeHint => {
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
                let Some((chars_key, _extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                    return Ok(None);
                };
                let res_ty = self.ty_of(result)?;
                let opt_ty = match self.table.get(self.table.peeled(res_ty)).map(|d| &d.kind) {
                    Some(mires_object::jir::types::TypeKind::Tuple(elems)) if elems.len() == 2 => {
                        elems[1]
                    }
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
                let mut setup = Vec::new();
                let iter_expr = self.expr_of(*iter_ref_v)?;
                let iter_id = self.bind_atom(iter_expr, &mut setup);
                let (bind_c, c_id) = self.temp(jsast::member(iter_id, chars_key));
                setup.push(bind_c);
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
                let Some(some_rem) = value::enum_value(
                    self.table,
                    self.interns,
                    opt_ty,
                    some_idx as u32,
                    vec![(some_key, rem_id.clone())],
                ) else {
                    return Ok(None);
                };
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::array(vec![rem_id, some_rem]),
                )))
            }
            StandardOperation::EncodeUtf16Count => {
                if !self.is_host_utf16() {
                    return Ok(None);
                }
                let [iter_v] = args else {
                    return Ok(None);
                };
                let iter_ty = self.ty_of(*iter_v)?;
                let Some((chars_key, _extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let iter_expr = self.expr_of(*iter_v)?;
                let iter_id = self.bind_atom(iter_expr, &mut setup);
                let (bind_c, c_id) = self.temp(jsast::member(iter_id, chars_key));
                setup.push(bind_c);
                let count = jsast::binary(
                    jsast::BinOp::BitOr,
                    jsast::binary(
                        jsast::BinOp::Sub,
                        jsast::member(c_id.clone(), "e"),
                        jsast::member(c_id, "i"),
                    ),
                    jsast::num(0),
                );
                Ok(Some(Lowered::Value(setup, count)))
            }
            StandardOperation::VecFromEncodeUtf16 => {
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
                if self.utf16_str_enabled() {
                    if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
                        let mut setup = Vec::new();
                        let s_expr = self.expr_of(s_v)?;
                        let s_id = if self.is_host_utf16() {
                            self.bind_atom(s_expr, &mut setup)
                        } else {
                            let (bind_s, id) =
                                self.temp(shim_call(ShimHelper::BstrOut, vec![s_expr]));
                            setup.push(bind_s);
                            id
                        };
                        return Ok(Some(Lowered::Value(
                            setup,
                            jsast::object_of(vec![
                                ("buf", s_id.clone()),
                                ("len", jsast::member(s_id, "length")),
                            ]),
                        )));
                    }
                    if !self.is_host_utf16() {
                        return Ok(None);
                    }
                    let iter_ty = self.ty_of(*iter_v)?;
                    let Some((chars_key, extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                        return Ok(None);
                    };
                    let mut setup = Vec::new();
                    let iter_expr = self.expr_of(*iter_v)?;
                    let iter_id = self.bind_atom(iter_expr, &mut setup);
                    let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), chars_key));
                    setup.push(bind_c);
                    let (bind_x, x_id) = self.temp(jsast::member(iter_id, extra_key));
                    setup.push(bind_x);
                    let slice = jsast::method_call(
                        jsast::member(c_id.clone(), "s"),
                        "slice",
                        vec![jsast::member(c_id.clone(), "i"), jsast::member(c_id, "e")],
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
                    return Ok(Some(Lowered::Value(
                        setup,
                        jsast::object_of(vec![
                            ("buf", s_id.clone()),
                            ("len", jsast::member(s_id, "length")),
                        ]),
                    )));
                }
                let helper = if self.is_host_utf16() {
                    ShimHelper::HstrToU16Vec
                } else {
                    ShimHelper::BstrToU16Vec
                };
                if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
                    let mut setup = Vec::new();
                    let s_expr = self.expr_of(s_v)?;
                    let s_id = self.bind_atom(s_expr, &mut setup);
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
                if !self.is_host_utf16() {
                    return Ok(None);
                }
                let iter_ty = self.ty_of(*iter_v)?;
                let Some((chars_key, extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let iter_expr = self.expr_of(*iter_v)?;
                let iter_id = self.bind_atom(iter_expr, &mut setup);
                let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), chars_key));
                setup.push(bind_c);
                let call = shim_call(
                    helper,
                    vec![
                        jsast::member(c_id.clone(), "s"),
                        jsast::member(c_id.clone(), "i"),
                        jsast::member(c_id, "e"),
                        jsast::member(iter_id, extra_key),
                    ],
                );
                Ok(Some(Lowered::Value(setup, call)))
            }
            StandardOperation::VecExtendEncodeUtf16 => {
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
                if self.utf16_str_enabled() {
                    if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
                        let mut setup = Vec::new();
                        let vec_expr = self.expr_of(*vec_ref_v)?;
                        let vec_id = self.bind_atom(vec_expr, &mut setup);
                        let s_expr = self.expr_of(s_v)?;
                        let s_id = if self.is_host_utf16() {
                            self.bind_atom(s_expr, &mut setup)
                        } else {
                            let (bind_s, id) =
                                self.temp(shim_call(ShimHelper::BstrOut, vec![s_expr]));
                            setup.push(bind_s);
                            id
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
                    if !self.is_host_utf16() {
                        return Ok(None);
                    }
                    let iter_ty = self.ty_of(*iter_v)?;
                    let Some((chars_key, extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                        return Ok(None);
                    };
                    let mut setup = Vec::new();
                    let vec_expr = self.expr_of(*vec_ref_v)?;
                    let vec_id = self.bind_atom(vec_expr, &mut setup);
                    let iter_expr = self.expr_of(*iter_v)?;
                    let iter_id = self.bind_atom(iter_expr, &mut setup);
                    let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), chars_key));
                    setup.push(bind_c);
                    let (bind_x, x_id) = self.temp(jsast::member(iter_id, extra_key));
                    setup.push(bind_x);
                    let slice = jsast::method_call(
                        jsast::member(c_id.clone(), "s"),
                        "slice",
                        vec![jsast::member(c_id.clone(), "i"), jsast::member(c_id, "e")],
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
                let helper = if self.is_host_utf16() {
                    ShimHelper::HstrExtendU16Vec
                } else {
                    ShimHelper::BstrExtendU16Vec
                };
                if let Some(s_v) = self.direct_encode_utf16_str_arg(*iter_v) {
                    let mut setup = Vec::new();
                    let vec_expr = self.expr_of(*vec_ref_v)?;
                    let vec_id = self.bind_atom(vec_expr, &mut setup);
                    let s_expr = self.expr_of(s_v)?;
                    let s_id = self.bind_atom(s_expr, &mut setup);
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
                if !self.is_host_utf16() {
                    return Ok(None);
                }
                let iter_ty = self.ty_of(*iter_v)?;
                let Some((chars_key, extra_key)) = self.encode_utf16_outer_keys(iter_ty) else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let vec_expr = self.expr_of(*vec_ref_v)?;
                let vec_id = self.bind_atom(vec_expr, &mut setup);
                let iter_expr = self.expr_of(*iter_v)?;
                let iter_id = self.bind_atom(iter_expr, &mut setup);
                let (bind_c, c_id) = self.temp(jsast::member(iter_id.clone(), chars_key));
                setup.push(bind_c);
                setup.push(jsast::expr_stmt(shim_call(
                    helper,
                    vec![
                        vec_id,
                        jsast::member(c_id.clone(), "s"),
                        jsast::member(c_id.clone(), "i"),
                        jsast::member(c_id, "e"),
                        jsast::member(iter_id, extra_key),
                    ],
                )));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::StrFromUtf16Lossy => {
                if !self.heap().native_string_enabled || self.is_fat_str() {
                    return Ok(None);
                }
                let [slice_v] = args else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let slice_expr = self.expr_of(*slice_v)?;
                let sl = self.bind_atom(slice_expr, &mut setup);
                if self.utf16_str_enabled() {
                    let wf = shim_call(ShimHelper::HstrToWellFormed, vec![sl]);
                    let call = if self.is_host_utf16() {
                        wf
                    } else {
                        shim_call(ShimHelper::BstrIn, vec![wf])
                    };
                    let (bind_s, s_id) = self.temp(call);
                    setup.push(bind_s);
                    let nstr = jsast::object_of(vec![
                        ("s", s_id.clone()),
                        ("cap", jsast::member(s_id, "length")),
                    ]);
                    return Ok(Some(Lowered::Value(setup, nstr)));
                }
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
                let (bind_s, s_id) = self.temp(call);
                setup.push(bind_s);
                let nstr = jsast::object_of(vec![
                    ("s", s_id.clone()),
                    ("cap", jsast::member(s_id, "length")),
                ]);
                Ok(Some(Lowered::Value(setup, nstr)))
            }
            StandardOperation::StrReplace | StandardOperation::StrReplacen => {
                if !self.heap().native_string_enabled || !self.is_host_utf16() {
                    return Ok(None);
                }
                let (s_v, pat_v, to_v, limit_v) = match (operation, args) {
                    (StandardOperation::StrReplace, [s, pat, to]) => (*s, *pat, *to, None),
                    (StandardOperation::StrReplacen, [s, pat, to, count]) => {
                        (*s, *pat, *to, Some(*count))
                    }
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
                let (bind_out, out_id) =
                    self.temp(shim_call(ShimHelper::HstrReplace, vec![s, pat, to, limit]));
                setup.push(bind_out);
                let nstr = jsast::object_of(vec![
                    ("s", out_id.clone()),
                    ("cap", jsast::member(out_id, "length")),
                ]);
                Ok(Some(Lowered::Value(setup, nstr)))
            }
            StandardOperation::StrChars => {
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
            StandardOperation::CharsNext | StandardOperation::CharsNextBack => {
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
            StandardOperation::CharsCount => {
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
            StandardOperation::CharsAsStr => {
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
                let c_id = self.bind_atom(iter_expr, &mut setup);
                let sliced = jsast::method_call(
                    jsast::member(c_id.clone(), "s"),
                    "slice",
                    vec![jsast::member(c_id.clone(), "i"), jsast::member(c_id, "e")],
                );
                Ok(Some(Lowered::Value(setup, sliced)))
            }
            StandardOperation::CharsSizeHint => {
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
                let res_ty = self.ty_of(result)?;
                let opt_ty = match self.table.get(self.table.peeled(res_ty)).map(|d| &d.kind) {
                    Some(mires_object::jir::types::TypeKind::Tuple(elems)) if elems.len() == 2 => {
                        elems[1]
                    }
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
                let mut setup = Vec::new();
                let iter_expr = self.expr_of(*iter_ref_v)?;
                let c_id = self.bind_atom(iter_expr, &mut setup);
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
                    some_idx as u32,
                    vec![(some_key, rem_id)],
                ) else {
                    return Ok(None);
                };
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::array(vec![lo, some_rem]),
                )))
            }
            _ => Ok(None),
        }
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

    fn encode_utf16_outer_keys(
        &self,
        ty: mires_object::jir::types::TypeId,
    ) -> Option<(String, String)> {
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
                (name == wanted).then_some(name)
            })
        };
        let chars_key = find_field("chars")?;
        let extra_key = find_field("extra")?;
        Some((chars_key, extra_key))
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
        AdtKind, AdtMeta, AllocatorIdentity, FieldDescriptor, FieldKey, IntFacts, IntWidth,
        JsFacts, LayoutFacts, RepresentationCandidate, TypeDescriptor, TypeId, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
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
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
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
                kind: AdtKind::Struct {
                    name: v_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        vec_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Vec;
        vec_desc.adt_meta_mut().unwrap().allocator = AllocatorIdentity::Global;
        interns.types.insert(vec_desc);

        let mut str_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: vec_u8_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        str_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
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

        let heap = HeapPlan {
            typed_heap_enabled: !non_rc_raw_alloc_reachable,
            native_string_enabled: true,
            native_vec_enabled,
            raw_alloc_reachable: non_rc_raw_alloc_reachable,
            non_rc_raw_alloc_reachable,
            any_boxed: false,
            all_non_adt_boxed: false,
            all_adts_boxed: false,
            all_zst_fields_observed: false,
            world2_mode: crate::analysis::heap::World2Mode::Off,
            ..HeapPlan::default()
        };

        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_nstr"), None);
        let js_name = JsName::new("test_nstr".to_owned());
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::Opts::default()
        };
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: Some(&heap),
            nested_clone: NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::Bytes,
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(&func),
            )
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_with_pass_plans(
                &input,
                &verified,
                crate::lower::LowerPassPlans {
                    has_int_to_ptr,
                    ..crate::lower::LowerPassPlans::default()
                },
            )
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
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        str_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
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

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            string_capacity_observed,
            native_vec_enabled: true,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: false,
            all_non_adt_boxed: false,
            all_adts_boxed: false,
            all_zst_fields_observed: false,
            world2_mode: crate::analysis::heap::World2Mode::Off,
            ..HeapPlan::default()
        };

        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_nstr_mut"), None);
        let js_name = JsName::new("test_nstr_mut".to_owned());
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::Opts::default()
        };
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: Some(&heap),
            nested_clone: NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::Bytes,
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(&func),
            )
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_with_pass_plans(
                &input,
                &verified,
                crate::lower::LowerPassPlans::default(),
            )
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
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        str_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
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
                            bytes: 4,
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

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            string_capacity_observed: false,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("test_prepend"), None);
        let js_name = JsName::new("test_prepend".to_owned());
        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..crate::opts::Opts::default()
        };
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            phase: crate::lower::LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: Some(&heap),
            nested_clone: NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::HostUtf16,
            track_panic_unwind: false,
        };
        let verified = func
            .clone()
            .into_verified_carriers::<crate::jir::repr::AnyStage>(
                input.table,
                crate::opt::observed_carriers(&func),
            )
            .expect("valid test func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_with_pass_plans(
                &input,
                &verified,
                crate::lower::LowerPassPlans::default(),
            )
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
                    kind: AdtKind::Struct {
                        name: s_name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(len_key),
                            ty: usize_ty,
                            offset: 0,
                        }],
                    },
                    meta: AdtMeta::default(),
                },
                12,
                true,
            );
            str_desc.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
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
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: Vec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: char_ty,
                                    offset: 0,
                                }],
                                logical_discr: 1,
                            },
                        ],
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                8,
                true,
            );
            opt_desc.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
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
            let opts = crate::opts::Opts {
                optimizer: crate::opts::OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..crate::opts::Opts::default()
            };
            let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
            let summary = ItemSummary::synthetic_available(JsName::from("pop_test"), None);
            let heap = HeapPlan {
                typed_heap_enabled: true,
                native_string_enabled: true,
                string_capacity_observed: false,
                ..HeapPlan::default()
            };
            let mut cx = JsCx::with_plans(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::ProgramPlans {
                    heap: Some(&heap),
                    str_repr,
                    ..crate::lower::js::ProgramPlans::default()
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
            none_variant: 0,
            some_variant: 1,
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
}
