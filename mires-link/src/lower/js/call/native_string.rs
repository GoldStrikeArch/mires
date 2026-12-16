//! Universal native `{ s: byteString, cap: number }` `String` hooks and
//! `str::to_{lower,upper}case` lowering.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast;
use mires_object::jir::semantic::StandardOperation;
use mires_runtime::rt_helper::ShimHelper;

use super::super::{shim_call, JsCx, Res};
use super::Lowered;

impl JsCx<'_> {
    /// Lowers `alloc::string::mires_str_*` hooks and `str::to_{lower,upper}case` directly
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
                if let Some(c) = self.const_scalar_u128(*ch_v) {
                    if let Some(ch) = u32::try_from(c).ok().and_then(char::from_u32) {
                        let mut buf = [0u8; 4];
                        let piece =
                            crate::lower::bstr::ByteStrExpr::literal(ch.encode_utf8(&mut buf))
                                .into_expr();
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
                let piece = jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, ch.clone(), jsast::num(128)),
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                    shim_call(ShimHelper::BstrChar, vec![ch]),
                );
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
                if self.has_int_to_ptr() {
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
}
