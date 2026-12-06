//! Phase 5 universal native `{ s: byteString, cap: number }` `String` hooks and
//! `str::to_{lower,upper}case` lowering.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast;
use rcgjs_object::jir::semantic::StandardOperation;

use super::super::{shim_call, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    /// Lowers Phase 5 `alloc::string::rcgjs_str_*` hooks and `str::to_{lower,upper}case` directly
    /// against the universal `{ s: byteString, cap: number }` `String` representation.
    pub(super) fn lower_native_string_call(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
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
                self.lower_native_str_capacity_and_convert(operation, args)
            }
            StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase => self.lower_native_str_transform(operation, args),
            _ => Ok(None),
        }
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
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(
                    jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(s, "s"),
                        rhs,
                    ),
                )])))
            }
            StandardOperation::NativeStrPush => {
                let [s_v, ch_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                if let Some(c) = self.const_scalar_u128(*ch_v) {
                    if let Some(ch) = u32::try_from(c).ok().and_then(char::from_u32) {
                        let mut buf = [0u8; 4];
                        let piece = crate::lower::bstr::literal_for(
                            ch.encode_utf8(&mut buf),
                            self.bstr_enabled() || self.heap().native_string_enabled,
                        );
                        return Ok(Some(Lowered::Done(vec![jsast::expr_stmt(
                            jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::member(s, "s"),
                                piece,
                            ),
                        )])));
                    }
                }
                let mut setup = Vec::new();
                let s = self.bind_atom(s, &mut setup);
                let ch_expr = self.expr_of(*ch_v)?;
                let ch = self.bind_atom(ch_expr, &mut setup);
                let piece = jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, ch.clone(), jsast::num(128)),
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                    shim_call(ShimHelper::BstrChar, vec![ch]),
                );
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(s, "s"),
                    piece,
                )));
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
                let start_expr = self.expr_of(*start_v)?;
                let start = self.bind_atom(start_expr, &mut setup);
                let end_expr = self.expr_of(*end_v)?;
                let end = self.bind_atom(end_expr, &mut setup);
                let rep_expr = self.expr_of(*rep_v)?;
                let rep = self.bind_atom(rep_expr, &mut setup);
                let field = jsast::member(s.clone(), "s");
                let head = jsast::method_call(field.clone(), "slice", vec![jsast::num(0), start]);
                let tail = jsast::method_call(field, "slice", vec![end]);
                let concat = jsast::binary(
                    jsast::BinOp::Add,
                    jsast::binary(jsast::BinOp::Add, head, rep),
                    tail,
                );
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(s, "s"),
                    concat,
                ));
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
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(s, "s"),
                    sub,
                )));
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
                let dst_cap = jsast::member(dst.clone(), "cap");
                let src_len = jsast::member(src_s, "length");
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, src_len.clone(), dst_cap),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(dst, "cap"),
                        src_len,
                    )],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            _ => unreachable!("matched in lower_native_string_call"),
        }
    }

    fn lower_native_str_capacity_and_convert(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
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
                if self.heap().native_vec_enabled {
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
                let inner = jsast::member(jsast::member(v, "buf"), "inner");
                let ptr = jsast::member(inner.clone(), "ptr");
                let s_expr = jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, len.clone(), jsast::num(0)),
                    jsast::string(""),
                    shim_call(
                        ShimHelper::BstrOf,
                        vec![
                            jsast::member(ptr.clone(), mires_jsast::ptr::BUF),
                            jsast::member(ptr, mires_jsast::ptr::OFF),
                            len,
                        ],
                    ),
                );
                let obj =
                    jsast::object_of(vec![("s", s_expr), ("cap", jsast::member(inner, "cap"))]);
                Ok(Some(Lowered::Value(setup, obj)))
            }
            StandardOperation::NativeStrIntoBytes => {
                let [s_v] = args else {
                    return Ok(None);
                };
                let s = self.expr_of(*s_v)?;
                let helper = if self.heap().native_vec_enabled {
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
                let converted = if self.is_known_ascii(*s_v) {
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
}
