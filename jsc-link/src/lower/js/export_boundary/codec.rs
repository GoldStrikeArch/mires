//! `ExportSchema` named-field helpers and `WireStyle::JsonCodec` (`#[derive(ToJs, FromJs)]`)
//! emission for [`MarshalEmitter`].

use rcgjs_object::jir::types::{
    BoundaryKind, EnumRepr, FieldDescriptor, NominalForm, TypeId, TypeKind, VariantDescriptor,
};
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp};

use super::classify::{
    field_key_str, field_schema, field_wire_key, find_map_entry_option, has_export_schema,
    is_string_key_ty, is_tuple_fields, option_info, variant_wire_name, CodecHostKind,
    MiresJsHashMapInfo,
};
use super::helpers::{
    assign_obj_prop_stmt, default_field_expr, err_message_expr, has_own_expr, is_plain_object_expr,
    is_uint8_array_expr, throw_type_error, MarshalEmitter, MarshalPool,
};
use super::BoundaryCx;
use crate::lower::js::value;

impl MarshalEmitter<'_, '_> {
    pub(super) fn codec_unit_js_to_rust(&mut self, expr: Expr) -> Expr {
        let v_name = self.fresh("u");
        let v_id = jsast::id(v_name.clone());
        let is_nullish = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, v_id.clone(), jsast::null()),
            jsast::binary(BinOp::StrictEq, v_id, jsast::undefined()),
        );
        let stmts = vec![
            jsast::if_(is_nullish, vec![jsast::ret(jsast::undefined())]),
            throw_type_error(jsast::string("expected null or undefined")),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_bool_js_to_rust(&mut self, expr: Expr) -> Expr {
        let v_name = self.fresh("b");
        let v_id = jsast::id(v_name.clone());
        let bad = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("boolean"),
        );
        let stmts = vec![
            jsast::if_(
                bad,
                vec![throw_type_error(jsast::string("expected boolean"))],
            ),
            jsast::ret(v_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_int_js_to_rust(
        &mut self,
        expr: Expr,
        signed: bool,
        bits: u32,
        type_label: &'static str,
    ) -> Expr {
        let v_name = self.fresh("n");
        let v_id = jsast::id(v_name.clone());
        let (min_val, max_val, wrapped) = if signed {
            let min = -(1i64 << (bits - 1)) as f64;
            let max = ((1i64 << (bits - 1)) - 1) as f64;
            (min, max, jsast::i32_wrap(v_id.clone()))
        } else {
            let max = ((1u64 << bits) - 1) as f64;
            (0.0, max, jsast::u32_wrap(v_id.clone()))
        };
        let bad_type = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("number"),
        );
        let not_finite = jsast::not(jsast::method_call(
            jsast::id("Number"),
            "isFinite",
            vec![v_id.clone()],
        ));
        let not_int = jsast::binary(
            BinOp::StrictNe,
            jsast::method_call(jsast::id("Math"), "trunc", vec![v_id.clone()]),
            v_id.clone(),
        );
        let out_of_range = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, v_id.clone(), jsast::num(min_val)),
            jsast::binary(BinOp::Gt, v_id, jsast::num(max_val)),
        );
        let invalid = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Or, bad_type, not_finite),
            jsast::binary(BinOp::Or, not_int, out_of_range),
        );
        let msg = format!("expected number for {type_label}");
        let stmts = vec![
            jsast::if_(invalid, vec![throw_type_error(jsast::string(msg))]),
            jsast::ret(wrapped),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_bigint_js_to_rust(&mut self, expr: Expr, signed: bool, bits: u32) -> Expr {
        let v_name = self.fresh("bi");
        let v_id = jsast::id(v_name.clone());
        let ty_name = match (signed, bits) {
            (false, 64) => "u64",
            (true, 64) => "i64",
            (false, 128) => "u128",
            _ => "i128",
        };
        let type_err = format!("expected number or bigint for {ty_name}");
        let range_err = if signed {
            format!("expected integer for {ty_name}")
        } else {
            format!("expected non-negative integer for {ty_name}")
        };
        let (min_bi, max_bi) = match (signed, bits) {
            (false, 64) => (jsast::bigint(0u64), jsast::bigint(u64::MAX)),
            (true, 64) => (jsast::bigint(i64::MIN), jsast::bigint(i64::MAX)),
            (false, 128) => (jsast::bigint(0u128), jsast::bigint(u128::MAX)),
            _ => (jsast::bigint(i128::MIN), jsast::bigint(i128::MAX)),
        };
        let is_bigint = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("bigint"),
        );
        let bi_out_of_range = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, v_id.clone(), min_bi.clone()),
            jsast::binary(BinOp::Gt, v_id.clone(), max_bi.clone()),
        );
        let bad_num_type = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("number"),
        );
        let not_finite_int = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Number"),
                "isFinite",
                vec![v_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::method_call(jsast::id("Math"), "trunc", vec![v_id.clone()]),
                v_id.clone(),
            ),
        );
        let conv_name = self.fresh("bv");
        let conv_id = jsast::id(conv_name.clone());
        let conv_out_of_range = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, conv_id.clone(), min_bi),
            jsast::binary(BinOp::Gt, conv_id.clone(), max_bi),
        );
        let stmts = vec![
            jsast::if_(
                is_bigint,
                vec![
                    jsast::if_(
                        bi_out_of_range,
                        vec![throw_type_error(jsast::string(range_err.clone()))],
                    ),
                    jsast::ret(v_id.clone()),
                ],
            ),
            jsast::if_(
                bad_num_type,
                vec![throw_type_error(jsast::string(type_err))],
            ),
            jsast::if_(
                not_finite_int,
                vec![throw_type_error(jsast::string(range_err.clone()))],
            ),
            jsast::const_(conv_name, jsast::to_bigint(v_id)),
            jsast::if_(
                conv_out_of_range,
                vec![throw_type_error(jsast::string(range_err))],
            ),
            jsast::ret(conv_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn export_bigint_js_to_rust(&mut self, expr: Expr, signed: bool, bits: u32) -> Expr {
        let v_name = self.fresh("bi");
        let v_id = jsast::id(v_name.clone());
        let ty_name = match (signed, bits) {
            (false, 64) => "u64",
            (true, 64) => "i64",
            (false, 128) => "u128",
            _ => "i128",
        };
        let (min_bi, max_bi) = match (signed, bits) {
            (false, 64) => (jsast::bigint(0u64), jsast::bigint(u64::MAX)),
            (true, 64) => (jsast::bigint(i64::MIN), jsast::bigint(i64::MAX)),
            (false, 128) => (jsast::bigint(0u128), jsast::bigint(u128::MAX)),
            _ => (jsast::bigint(i128::MIN), jsast::bigint(i128::MAX)),
        };
        let bad_type = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("bigint"),
        );
        let out_of_range = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, v_id.clone(), min_bi),
            jsast::binary(BinOp::Gt, v_id.clone(), max_bi),
        );
        let stmts = vec![
            jsast::if_(
                bad_type,
                vec![throw_type_error(jsast::string(format!(
                    "expected bigint for {ty_name}"
                )))],
            ),
            jsast::if_(
                out_of_range,
                vec![throw_type_error(jsast::string(format!(
                    "expected {ty_name} bigint in range"
                )))],
            ),
            jsast::ret(v_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_float_js_to_rust(&mut self, expr: Expr, bits: u32) -> Expr {
        let v_name = self.fresh("f");
        let v_id = jsast::id(v_name.clone());
        let bad = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("number"),
        );
        let msg = if bits == 32 {
            "expected number for f32"
        } else {
            "expected number for f64"
        };
        let ret_val = if bits == 32 && self.is_json_codec() {
            jsast::fround(v_id)
        } else {
            v_id
        };
        let stmts = vec![
            jsast::if_(bad, vec![throw_type_error(jsast::string(msg))]),
            jsast::ret(ret_val),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn export_char_js_to_rust(&mut self, expr: Expr) -> Expr {
        let v_name = self.fresh("ch");
        let v_id = jsast::id(v_name.clone());
        let bad_type = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("number"),
        );
        let not_int = jsast::not(jsast::method_call(
            jsast::id("Number"),
            "isInteger",
            vec![v_id.clone()],
        ));
        let out_of_range = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Lt, v_id.clone(), jsast::num(0)),
            jsast::binary(BinOp::Gt, v_id.clone(), jsast::num(0x10_FFFF)),
        );
        let is_surrogate = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Ge, v_id.clone(), jsast::num(0xD800)),
            jsast::binary(BinOp::Le, v_id.clone(), jsast::num(0xDFFF)),
        );
        let invalid = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Or, bad_type, not_int),
            jsast::binary(BinOp::Or, out_of_range, is_surrogate),
        );
        let stmts = vec![
            jsast::if_(
                invalid,
                vec![throw_type_error(jsast::string(
                    "expected Unicode scalar value for char",
                ))],
            ),
            jsast::ret(v_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_char_rust_to_js(&self, expr: Expr) -> Expr {
        jsast::method_call(jsast::id("String"), "fromCodePoint", vec![expr])
    }

    pub(super) fn codec_char_js_to_rust(&mut self, expr: Expr) -> Expr {
        let v_name = self.fresh("ch");
        let v_id = jsast::id(v_name.clone());
        let cp_name = self.fresh("cp");
        let cp_id = jsast::id(cp_name.clone());
        let err = "expected single-character string";
        let bad_type = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("string"),
        );
        let is_surrogate = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::Ge, cp_id.clone(), jsast::num(0xD800)),
            jsast::binary(BinOp::Le, cp_id.clone(), jsast::num(0xDFFF)),
        );
        let bad_cp = jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, cp_id.clone(), jsast::undefined()),
                is_surrogate,
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::method_call(jsast::id("String"), "fromCodePoint", vec![cp_id.clone()]),
                v_id.clone(),
            ),
        );
        let stmts = vec![
            jsast::if_(bad_type, vec![throw_type_error(jsast::string(err))]),
            jsast::const_(
                cp_name,
                jsast::method_call(v_id, "codePointAt", vec![jsast::num(0)]),
            ),
            jsast::if_(bad_cp, vec![throw_type_error(jsast::string(err))]),
            jsast::ret(cp_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn codec_host_check_js_to_rust(&mut self, expr: Expr, kind: CodecHostKind) -> Expr {
        let v_name = self.fresh("h");
        let v_id = jsast::id(v_name.clone());
        let (invalid, msg) = match kind {
            CodecHostKind::String => (
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, v_id.clone()),
                    jsast::string("string"),
                ),
                "expected string",
            ),
            CodecHostKind::Object => (
                jsast::not(is_plain_object_expr(v_id.clone())),
                "expected object",
            ),
            CodecHostKind::Array => (
                jsast::not(jsast::method_call(
                    jsast::id("Array"),
                    "isArray",
                    vec![v_id.clone()],
                )),
                "expected array",
            ),
            CodecHostKind::Uint8Array => (
                jsast::not(is_uint8_array_expr(v_id.clone())),
                "expected Uint8Array",
            ),
            CodecHostKind::Fn => (
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, v_id.clone()),
                    jsast::string("function"),
                ),
                "expected function",
            ),
        };
        let stmts = vec![
            jsast::if_(invalid, vec![throw_type_error(jsast::string(msg))]),
            jsast::ret(v_id),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn wrap_field_try_catch(
        &mut self,
        stmts: &mut Vec<Stmt>,
        target_name: &str,
        prefix_expr: Expr,
        decode_expr: Expr,
    ) {
        let err_name = self.fresh("e");
        let err_id = jsast::id(err_name.clone());
        let prefixed = jsast::binary(BinOp::Add, prefix_expr, err_message_expr(err_id));
        stmts.push(Stmt::TryCatch {
            body: vec![jsast::assign_stmt(jsast::id(target_name), decode_expr)],
            binding: err_name,
            handler: vec![throw_type_error(prefixed)],
        });
    }

    pub(super) fn emit_named_fields_rust_to_js_stmts(
        &mut self,
        ty: TypeId,
        v_idx: u32,
        fields: &[FieldDescriptor],
        base_entries: Vec<(String, Expr)>,
        mut read_field: impl FnMut(&mut Self, u32, &FieldDescriptor) -> Expr,
    ) -> (Vec<Stmt>, Expr) {
        let mut entries = base_entries;
        let mut conditional = Vec::new();
        let json_codec = self.is_json_codec();

        for (f_idx, field) in fields.iter().enumerate() {
            let f_idx_u32 = f_idx as u32;
            let fschema = field_schema(self.cx, ty, v_idx, f_idx_u32);
            if fschema.skip {
                continue;
            }
            let Some(wire_key) = field_wire_key(self.cx, ty, v_idx, f_idx_u32, field) else {
                continue;
            };
            let raw = read_field(self, f_idx_u32, field);
            if fschema.skip_if_none {
                if let Some(opt) = option_info(self.cx.table, self.cx.interns, field.ty) {
                    conditional.push((wire_key, raw, opt));
                    continue;
                }
            }
            let val = if !json_codec && self.cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                self.rust_to_js(raw, field.ty)
            };
            entries.push((wire_key, val));
        }

        if conditional.is_empty() {
            return (Vec::new(), jsast::object(entries));
        }

        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let mut stmts = vec![jsast::const_(out_name, jsast::object(entries))];
        for (wire_key, raw, opt) in conditional {
            let f_name = self.fresh("opt");
            let f_id = jsast::id(f_name.clone());
            stmts.push(jsast::const_(f_name, raw));
            if let Some(is_none) =
                self.enum_variant_test(opt.ty, opt.repr, opt.none_idx, f_id.clone())
            {
                let payload = self.extract_variant_field(
                    opt.repr,
                    opt.some_idx,
                    opt.some_field_key,
                    opt.inner_ty,
                    f_id,
                );
                let js_val = if !json_codec && self.cx.table.is_zst(opt.inner_ty) {
                    jsast::undefined()
                } else {
                    self.rust_to_js(payload, opt.inner_ty)
                };
                stmts.push(jsast::if_(
                    jsast::not(is_none),
                    vec![assign_obj_prop_stmt(out_id.clone(), &wire_key, js_val)],
                ));
            } else {
                let js_val = self.rust_to_js(f_id, opt.ty);
                stmts.push(assign_obj_prop_stmt(out_id.clone(), &wire_key, js_val));
            }
        }
        (stmts, out_id)
    }

    pub(super) fn emit_named_fields_js_to_rust_stmts(
        &mut self,
        ty: TypeId,
        v_idx: u32,
        fields: &[FieldDescriptor],
        obj_id: &Expr,
    ) -> (Vec<Stmt>, Vec<(u32, String, Expr)>) {
        let strict_codec = self.is_json_codec();
        let mut stmts = Vec::new();
        let mut decoded = Vec::with_capacity(fields.len());

        for (f_idx, field) in fields.iter().enumerate() {
            let f_idx_u32 = f_idx as u32;
            let fschema = field_schema(self.cx, ty, v_idx, f_idx_u32);
            let rust_key = field_key_str(self.cx.interns, field.key)
                .unwrap_or_else(|| format!("_{f_idx_u32}"));
            if fschema.skip {
                let val = default_field_expr(self.cx, field.ty, fschema.default_fn);
                decoded.push((f_idx_u32, rust_key, val));
                continue;
            }
            let Some(wire_key) = field_wire_key(self.cx, ty, v_idx, f_idx_u32, field) else {
                continue;
            };
            let prop_expr = jsast::member(obj_id.clone(), wire_key.clone());
            if fschema.default {
                let f_name = self.fresh("f");
                stmts.push(jsast::let_uninit(f_name.clone()));
                let absent_or_null = jsast::binary(
                    BinOp::Or,
                    jsast::not(has_own_expr(obj_id.clone(), &wire_key)),
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(BinOp::StrictEq, prop_expr.clone(), jsast::undefined()),
                        jsast::binary(BinOp::StrictEq, prop_expr.clone(), jsast::null()),
                    ),
                );
                let def_expr = default_field_expr(self.cx, field.ty, fschema.default_fn);
                let else_stmts = if strict_codec && self.needs_js_to_rust_value(field.ty) {
                    let mut inner = Vec::new();
                    let conv = self.js_to_rust(prop_expr, field.ty);
                    self.wrap_field_try_catch(
                        &mut inner,
                        &f_name,
                        jsast::string(format!("{wire_key}: ")),
                        conv,
                    );
                    inner
                } else {
                    let val = if !strict_codec && self.cx.table.is_zst(field.ty) {
                        jsast::undefined()
                    } else {
                        self.js_to_rust(prop_expr, field.ty)
                    };
                    vec![jsast::assign_stmt(jsast::id(f_name.clone()), val)]
                };
                stmts.push(jsast::if_else(
                    absent_or_null,
                    vec![jsast::assign_stmt(jsast::id(f_name.clone()), def_expr)],
                    else_stmts,
                ));
                decoded.push((f_idx_u32, rust_key, jsast::id(f_name)));
                continue;
            }

            if !strict_codec {
                let val = if self.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else {
                    self.js_to_rust(prop_expr, field.ty)
                };
                decoded.push((f_idx_u32, rust_key, val));
                continue;
            }

            let optional_on_wire = option_info(self.cx.table, self.cx.interns, field.ty).is_some()
                || self
                    .cx
                    .table
                    .get(self.cx.table.peeled(field.ty))
                    .is_some_and(|d| d.meta.boundary_kind == BoundaryKind::HostAny)
                || self.cx.table.is_zst(field.ty);
            if !optional_on_wire {
                stmts.push(jsast::if_(
                    jsast::not(has_own_expr(obj_id.clone(), &wire_key)),
                    vec![throw_type_error(jsast::string(format!(
                        "missing field `{wire_key}`"
                    )))],
                ));
            }
            if self.needs_js_to_rust_value(field.ty) {
                let f_name = self.fresh("f");
                stmts.push(jsast::let_uninit(f_name.clone()));
                let conv = self.js_to_rust(prop_expr, field.ty);
                self.wrap_field_try_catch(
                    &mut stmts,
                    &f_name,
                    jsast::string(format!("{wire_key}: ")),
                    conv,
                );
                decoded.push((f_idx_u32, rust_key, jsast::id(f_name)));
            } else {
                decoded.push((f_idx_u32, rust_key, prop_expr));
            }
        }
        (stmts, decoded)
    }

    pub(super) fn struct_field_read_expr(
        &self,
        ty: TypeId,
        f_idx: u32,
        field: &FieldDescriptor,
        src: Expr,
    ) -> Expr {
        if let Some(tf) = self.cx.table.get(ty).and_then(|d| d.js.transparent) {
            return if f_idx == tf.field {
                src
            } else {
                jsast::undefined()
            };
        }
        if self.cx.table.is_zst(ty) {
            return jsast::undefined();
        }
        value::field_expr(self.cx.interns, src, field.key)
    }

    pub(super) fn build_rust_struct_expr(
        &self,
        ty: TypeId,
        decoded: Vec<(u32, String, Expr)>,
    ) -> Expr {
        if self.cx.table.is_zst(ty) {
            return jsast::undefined();
        }
        if let Some(tf) = self.cx.table.get(ty).and_then(|d| d.js.transparent) {
            if let Some((_, _, expr)) = decoded.into_iter().find(|(idx, _, _)| *idx == tf.field) {
                return expr;
            }
            return jsast::undefined();
        }
        jsast::object(decoded.into_iter().map(|(_, k, v)| (k, v)).collect())
    }

    pub(super) fn struct_codec_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        fields: &[FieldDescriptor],
    ) -> Expr {
        if fields.is_empty() {
            return jsast::null();
        }
        if is_tuple_fields(self.cx, ty, 0, fields) {
            return self.tuple_fields_codec_rust_to_js(expr, ty, 0, fields, |this, idx, f, src| {
                this.struct_field_read_expr(ty, idx, f, src)
            });
        }
        self.struct_named_rust_to_js(expr, ty, fields)
    }

    pub(super) fn struct_named_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        fields: &[FieldDescriptor],
    ) -> Expr {
        let has_cond = fields.iter().enumerate().any(|(idx, f)| {
            let s = field_schema(self.cx, ty, 0, idx as u32);
            !s.skip && s.skip_if_none && option_info(self.cx.table, self.cx.interns, f.ty).is_some()
        });
        if !has_cond && matches!(expr, Expr::Ident(_)) {
            let (_, direct) = self.emit_named_fields_rust_to_js_stmts(
                ty,
                0,
                fields,
                Vec::new(),
                |this, idx, f| this.struct_field_read_expr(ty, idx, f, expr.clone()),
            );
            return direct;
        }
        let v_name = self.fresh("st");
        let v_id = jsast::id(v_name.clone());
        let (mut stmts, out_expr) =
            self.emit_named_fields_rust_to_js_stmts(ty, 0, fields, Vec::new(), |this, idx, f| {
                this.struct_field_read_expr(ty, idx, f, v_id.clone())
            });
        stmts.push(jsast::ret(out_expr));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn struct_codec_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        fields: &[FieldDescriptor],
    ) -> Expr {
        if fields.is_empty() {
            return self.codec_unit_js_to_rust(expr);
        }
        let v_name = self.fresh("st");
        let v_id = jsast::id(v_name.clone());
        let (mut stmts, decoded) = if is_tuple_fields(self.cx, ty, 0, fields) {
            self.emit_tuple_fields_codec_js_to_rust(ty, 0, fields, &v_id)
        } else {
            let mut body = vec![jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            )];
            let (field_stmts, decoded) =
                self.emit_named_fields_js_to_rust_stmts(ty, 0, fields, &v_id);
            body.extend(field_stmts);
            (body, decoded)
        };
        stmts.push(jsast::ret(self.build_rust_struct_expr(ty, decoded)));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn tuple_fields_codec_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        v_idx: u32,
        fields: &[FieldDescriptor],
        mut read_field: impl FnMut(&mut Self, u32, &FieldDescriptor, Expr) -> Expr,
    ) -> Expr {
        if fields.len() == 1 {
            let fschema = field_schema(self.cx, ty, v_idx, 0);
            if fschema.skip {
                return jsast::null();
            }
            let raw = read_field(self, 0, &fields[0], expr);
            return self.rust_to_js(raw, fields[0].ty);
        }
        self.bind_once(expr, "ts", |this, v| {
            let mut items = Vec::with_capacity(fields.len());
            for (idx, field) in fields.iter().enumerate() {
                if field_schema(this.cx, ty, v_idx, idx as u32).skip {
                    continue;
                }
                let raw = read_field(this, idx as u32, field, v.clone());
                items.push(this.rust_to_js(raw, field.ty));
            }
            jsast::array(items)
        })
    }

    fn emit_tuple_fields_codec_js_to_rust(
        &mut self,
        ty: TypeId,
        v_idx: u32,
        fields: &[FieldDescriptor],
        val_id: &Expr,
    ) -> (Vec<Stmt>, Vec<(u32, String, Expr)>) {
        if fields.len() == 1 {
            let f = &fields[0];
            let fschema = field_schema(self.cx, ty, v_idx, 0);
            let rust_key = field_key_str(self.cx.interns, f.key).unwrap_or_else(|| "_0".to_owned());
            if fschema.skip {
                let def = default_field_expr(self.cx, f.ty, fschema.default_fn);
                return (Vec::new(), vec![(0, rust_key, def)]);
            }
            if fschema.default {
                let is_nullish = jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictEq, val_id.clone(), jsast::null()),
                    jsast::binary(BinOp::StrictEq, val_id.clone(), jsast::undefined()),
                );
                let def = default_field_expr(self.cx, f.ty, fschema.default_fn);
                let conv = self.js_to_rust(val_id.clone(), f.ty);
                return (
                    Vec::new(),
                    vec![(0, rust_key, jsast::cond(is_nullish, def, conv))],
                );
            }
            let conv = self.js_to_rust(val_id.clone(), f.ty);
            return (Vec::new(), vec![(0, rust_key, conv)]);
        }

        let active_count = fields
            .iter()
            .enumerate()
            .filter(|(idx, _)| !field_schema(self.cx, ty, v_idx, *idx as u32).skip)
            .count();
        let bad_arr = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![val_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(val_id.clone(), "length"),
                jsast::num(active_count as f64),
            ),
        );
        let msg = format!("expected {active_count}-element array");
        let mut stmts = vec![jsast::if_(
            bad_arr,
            vec![throw_type_error(jsast::string(msg))],
        )];
        let mut decoded = Vec::with_capacity(fields.len());
        let mut slot = 0usize;

        for (idx, field) in fields.iter().enumerate() {
            let f_idx = idx as u32;
            let fschema = field_schema(self.cx, ty, v_idx, f_idx);
            let rust_key =
                field_key_str(self.cx.interns, field.key).unwrap_or_else(|| format!("_{idx}"));
            if fschema.skip {
                let def = default_field_expr(self.cx, field.ty, fschema.default_fn);
                decoded.push((f_idx, rust_key, def));
                continue;
            }
            let elem_expr = jsast::index(val_id.clone(), jsast::num(slot as f64));
            let prefix = jsast::string(format!("[{slot}]: "));
            slot += 1;
            let f_name = self.fresh("e");
            stmts.push(jsast::let_uninit(f_name.clone()));
            if fschema.default {
                let is_nullish = jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::StrictEq, elem_expr.clone(), jsast::null()),
                    jsast::binary(BinOp::StrictEq, elem_expr.clone(), jsast::undefined()),
                );
                let def = default_field_expr(self.cx, field.ty, fschema.default_fn);
                let conv = self.js_to_rust(elem_expr, field.ty);
                let mut else_stmts = Vec::new();
                self.wrap_field_try_catch(&mut else_stmts, &f_name, prefix, conv);
                stmts.push(jsast::if_else(
                    is_nullish,
                    vec![jsast::assign_stmt(jsast::id(f_name.clone()), def)],
                    else_stmts,
                ));
            } else {
                let conv = self.js_to_rust(elem_expr, field.ty);
                self.wrap_field_try_catch(&mut stmts, &f_name, prefix, conv);
            }
            decoded.push((f_idx, rust_key, jsast::id(f_name)));
        }
        (stmts, decoded)
    }

    pub(super) fn enum_codec_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: Option<EnumRepr>,
        variants: &[VariantDescriptor],
        tag_key: Option<&str>,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());

        if variants.len() == 1 {
            let body =
                self.emit_enum_codec_variant_out(peeled, repr, 0, &variants[0], tag_key, &v_id);
            return jsast::call(jsast::arrow_block(vec![v_name], body), vec![expr]);
        }
        let Some(repr) = repr else {
            return expr;
        };
        if let Some((none_v, some_v, _)) = repr.niche_variants() {
            let Some(none_expr) = value::niche_none_expr(self.cx.table, repr) else {
                return expr;
            };
            let none_body = self.emit_enum_codec_variant_out(
                peeled,
                Some(repr),
                none_v,
                &variants[none_v as usize],
                tag_key,
                &v_id,
            );
            let some_body = self.emit_enum_codec_variant_out(
                peeled,
                Some(repr),
                some_v,
                &variants[some_v as usize],
                tag_key,
                &v_id,
            );
            let stmt = jsast::if_else(
                jsast::binary(BinOp::StrictEq, v_id, none_expr),
                none_body,
                some_body,
            );
            return jsast::call(jsast::arrow_block(vec![v_name], vec![stmt]), vec![expr]);
        }

        let mut cases = Vec::with_capacity(variants.len());
        for (idx, variant) in variants.iter().enumerate() {
            let Some(rust_tag) =
                value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let body = self.emit_enum_codec_variant_out(
                peeled,
                Some(repr),
                idx as u32,
                variant,
                tag_key,
                &v_id,
            );
            cases.push(jsast::case(vec![rust_tag], body));
        }
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }

    fn emit_enum_codec_variant_out(
        &mut self,
        ty: TypeId,
        repr: Option<EnumRepr>,
        v_idx: u32,
        variant: &VariantDescriptor,
        tag_key: Option<&str>,
        v_id: &Expr,
    ) -> Vec<Stmt> {
        let wire_vname = variant_wire_name(self.cx, ty, v_idx, variant).to_owned();
        let read_vfield = |this: &mut Self, f: &FieldDescriptor, src: Expr| -> Expr {
            match repr {
                Some(r) => this.extract_variant_field(r, v_idx, f.key, f.ty, src),
                None if this.cx.table.is_zst(f.ty) => jsast::undefined(),
                None => value::field_expr(this.cx.interns, src, f.key),
            }
        };

        if let Some(tag_key) = tag_key {
            if variant.fields.is_empty() {
                return vec![jsast::ret(jsast::object(vec![(
                    tag_key.to_owned(),
                    jsast::string(wire_vname),
                )]))];
            }
            let (mut stmts, out_expr) = self.emit_named_fields_rust_to_js_stmts(
                ty,
                v_idx,
                &variant.fields,
                vec![(tag_key.to_owned(), jsast::string(wire_vname))],
                |this, _, f| read_vfield(this, f, v_id.clone()),
            );
            stmts.push(jsast::ret(out_expr));
            return stmts;
        }

        if variant.fields.is_empty() {
            return vec![jsast::ret(jsast::string(wire_vname))];
        }
        if is_tuple_fields(self.cx, ty, v_idx, &variant.fields) {
            let payload = self.tuple_fields_codec_rust_to_js(
                v_id.clone(),
                ty,
                v_idx,
                &variant.fields,
                |this, _, f, src| read_vfield(this, f, src),
            );
            return vec![jsast::ret(jsast::object(vec![(wire_vname, payload)]))];
        }
        let (mut stmts, payload) = self.emit_named_fields_rust_to_js_stmts(
            ty,
            v_idx,
            &variant.fields,
            Vec::new(),
            |this, _, f| read_vfield(this, f, v_id.clone()),
        );
        stmts.push(jsast::ret(jsast::object(vec![(wire_vname, payload)])));
        stmts
    }

    pub(super) fn enum_codec_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
        tag_key: Option<&str>,
    ) -> Expr {
        if let Some(tag_key) = tag_key {
            return self.enum_codec_tagged_js_to_rust(expr, ty, variants, tag_key);
        }
        self.enum_codec_external_js_to_rust(expr, ty, variants)
    }

    fn construct_enum_variant(
        &self,
        ty: TypeId,
        v_idx: u32,
        decoded: Vec<(u32, String, Expr)>,
    ) -> Expr {
        let fields: Vec<(String, Expr)> = decoded.into_iter().map(|(_, k, v)| (k, v)).collect();
        if let Some(val) =
            value::enum_value(self.cx.table, self.cx.interns, ty, v_idx, fields.clone())
        {
            return val;
        }
        if self.cx.table.is_zst(ty) {
            jsast::undefined()
        } else {
            jsast::object(fields)
        }
    }

    fn enum_codec_tagged_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
        tag_key: &str,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let tag_name = self.fresh("tag");
        let tag_id = jsast::id(tag_name.clone());

        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let v_idx = idx as u32;
            let wire_vname = variant_wire_name(self.cx, peeled, v_idx, variant).to_owned();
            let (mut body, decoded) = if variant.fields.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                self.emit_named_fields_js_to_rust_stmts(peeled, v_idx, &variant.fields, &v_id)
            };
            body.push(jsast::ret(
                self.construct_enum_variant(peeled, v_idx, decoded),
            ));
            let case_body = if body.len() > 1 {
                vec![Stmt::Block(body)]
            } else {
                body
            };
            cases.push(jsast::case(vec![jsast::string(wire_vname)], case_body));
        }
        let unknown_msg = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                jsast::string("unknown variant `"),
                tag_id.clone(),
            ),
            jsast::string("`"),
        );
        cases.push(jsast::default_case(vec![throw_type_error(unknown_msg)]));

        let stmts = vec![
            jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ),
            jsast::const_(tag_name, jsast::member(v_id, tag_key)),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, tag_id.clone()),
                    jsast::string("string"),
                ),
                vec![throw_type_error(jsast::string(format!(
                    "{tag_key}: expected string tag `{tag_key}`"
                )))],
            ),
            jsast::switch(tag_id, cases),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn enum_codec_external_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());

        let mut unit_cases = Vec::new();
        let mut payload_cases = Vec::new();
        let val_name = self.fresh("val");
        let val_id = jsast::id(val_name.clone());

        for (idx, variant) in variants.iter().enumerate() {
            let v_idx = idx as u32;
            let wire_vname = variant_wire_name(self.cx, peeled, v_idx, variant).to_owned();
            if variant.fields.is_empty() {
                unit_cases.push(jsast::case(
                    vec![jsast::string(wire_vname)],
                    vec![jsast::ret(self.construct_enum_variant(
                        peeled,
                        v_idx,
                        Vec::new(),
                    ))],
                ));
                continue;
            }
            let (mut inner_stmts, decoded) =
                if is_tuple_fields(self.cx, peeled, v_idx, &variant.fields) {
                    self.emit_tuple_fields_codec_js_to_rust(peeled, v_idx, &variant.fields, &val_id)
                } else {
                    let mut stmts = vec![jsast::if_(
                        jsast::not(is_plain_object_expr(val_id.clone())),
                        vec![throw_type_error(jsast::string("expected object"))],
                    )];
                    let (field_stmts, decoded) = self.emit_named_fields_js_to_rust_stmts(
                        peeled,
                        v_idx,
                        &variant.fields,
                        &val_id,
                    );
                    stmts.extend(field_stmts);
                    (stmts, decoded)
                };
            inner_stmts.push(jsast::ret(
                self.construct_enum_variant(peeled, v_idx, decoded),
            ));
            let err_name = self.fresh("e");
            let err_id = jsast::id(err_name.clone());
            let wrapped = Stmt::TryCatch {
                body: inner_stmts,
                binding: err_name,
                handler: vec![throw_type_error(jsast::binary(
                    BinOp::Add,
                    jsast::string(format!("{wire_vname}: ")),
                    err_message_expr(err_id),
                ))],
            };
            payload_cases.push(jsast::case(vec![jsast::string(wire_vname)], vec![wrapped]));
        }

        let mut stmts = Vec::new();
        if !unit_cases.is_empty() {
            let unknown_unit = jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Add, jsast::string("unknown variant `"), v_id.clone()),
                jsast::string("`"),
            );
            unit_cases.push(jsast::default_case(vec![throw_type_error(unknown_unit)]));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, v_id.clone()),
                    jsast::string("string"),
                ),
                vec![jsast::switch(v_id.clone(), unit_cases)],
            ));
        }

        if payload_cases.is_empty() {
            stmts.push(throw_type_error(jsast::string("expected string")));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let keys_name = self.fresh("ks");
        let keys_id = jsast::id(keys_name.clone());
        let tag_name = self.fresh("tag");
        let tag_id = jsast::id(tag_name.clone());
        let unknown_obj = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                jsast::string("unknown variant `"),
                tag_id.clone(),
            ),
            jsast::string("`"),
        );
        payload_cases.push(jsast::default_case(vec![throw_type_error(unknown_obj)]));

        stmts.extend([
            jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ),
            jsast::const_(
                keys_name,
                jsast::method_call(jsast::id("Object"), "keys", vec![v_id.clone()]),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::member(keys_id.clone(), "length"),
                    jsast::num(1),
                ),
                vec![throw_type_error(jsast::string(
                    "expected single-key object for enum",
                ))],
            ),
            jsast::const_(tag_name, jsast::index(keys_id, jsast::num(0))),
            jsast::const_(val_name, jsast::index(v_id, tag_id.clone())),
            jsast::switch(tag_id, payload_cases),
        ]);
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn tuple_codec_js_to_rust(&mut self, expr: Expr, elems: &[TypeId]) -> Expr {
        let v_name = self.fresh("tup");
        let v_id = jsast::id(v_name.clone());
        let n = elems.len();
        let bad = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![v_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(v_id.clone(), "length"),
                jsast::num(n as f64),
            ),
        );
        let msg = format!("expected {n}-element tuple array");
        let mut stmts = vec![jsast::if_(bad, vec![throw_type_error(jsast::string(msg))])];
        let mut out_items = Vec::with_capacity(n);
        for (idx, &elem_ty) in elems.iter().enumerate() {
            let e_name = self.fresh("t");
            stmts.push(jsast::let_uninit(e_name.clone()));
            let raw = jsast::index(v_id.clone(), jsast::num(idx as f64));
            let conv = self.js_to_rust(raw, elem_ty);
            self.wrap_field_try_catch(
                &mut stmts,
                &e_name,
                jsast::string(format!("[{idx}]: ")),
                conv,
            );
            out_items.push(jsast::id(e_name));
        }
        stmts.push(jsast::ret(jsast::array(out_items)));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    pub(super) fn decode_array_loop_codec(
        &mut self,
        a_id: Expr,
        n_id: Expr,
        elem_ty: TypeId,
        collect_out: bool,
    ) -> (Vec<Stmt>, Option<Expr>) {
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        let err_name = self.fresh("e");
        let err_id = jsast::id(err_name.clone());
        let mut stmts = Vec::new();
        let out_id = if collect_out {
            let out_name = self.fresh("out");
            stmts.push(jsast::const_(
                out_name.clone(),
                jsast::new(jsast::id("Array"), vec![n_id.clone()]),
            ));
            Some(jsast::id(out_name))
        } else {
            None
        };
        stmts.push(jsast::let_(i_name, jsast::num(0)));
        let conv = self.js_to_rust(jsast::index(a_id, i_id.clone()), elem_ty);
        let try_body = match &out_id {
            Some(out) => vec![jsast::assign_stmt(
                jsast::index(out.clone(), i_id.clone()),
                conv,
            )],
            None => vec![jsast::expr_stmt(conv)],
        };
        let prefix = jsast::binary(
            BinOp::Add,
            jsast::binary(BinOp::Add, jsast::string("["), i_id.clone()),
            jsast::string("]: "),
        );
        let try_stmt = Stmt::TryCatch {
            body: try_body,
            binding: err_name,
            handler: vec![throw_type_error(jsast::binary(
                BinOp::Add,
                prefix,
                err_message_expr(err_id),
            ))],
        };
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                try_stmt,
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        (stmts, out_id)
    }

    pub(super) fn array_codec_js_to_rust(
        &mut self,
        expr: Expr,
        elem_ty: TypeId,
        length: u64,
    ) -> Expr {
        let a_name = self.fresh("arr");
        let a_id = jsast::id(a_name.clone());
        let bad = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![a_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(a_id.clone(), "length"),
                jsast::num(length as f64),
            ),
        );
        let msg = format!("expected {length}-element array");
        let mut stmts = vec![jsast::if_(bad, vec![throw_type_error(jsast::string(msg))])];
        let (loop_stmts, out_id) =
            self.decode_array_loop_codec(a_id, jsast::num(length as f64), elem_ty, true);
        stmts.extend(loop_stmts);
        stmts.push(jsast::ret(out_id.expect("collect_out is true")));
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    pub(super) fn mires_js_hashmap_codec_js_to_rust(
        &mut self,
        expr: Expr,
        info: &MiresJsHashMapInfo,
    ) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        if !string_key {
            return self.mires_js_hashmap_export_js_to_rust(expr, info);
        }
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let opt_info = find_map_entry_option(self.cx.table, self.cx.interns, info.val_ty);

        let m_name = self.fresh("hm");
        let m_id = jsast::id(m_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let ks_name = self.fresh("ks");
        let ks_id = jsast::id(ks_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        let k_name = self.fresh("k");
        let k_id = jsast::id(k_name.clone());
        let v_name = self.fresh("v");
        let v_id = jsast::id(v_name.clone());

        let rust_key = if self.cx.bstr {
            jsast::rt_call("bstr_in", vec![k_id.clone()])
        } else {
            k_id.clone()
        };
        let mut loop_body = vec![
            jsast::const_(k_name, jsast::index(ks_id.clone(), i_id.clone())),
            jsast::let_uninit(v_name.clone()),
        ];
        let raw_val = jsast::index(m_id.clone(), k_id.clone());
        let conv = self.js_to_rust(raw_val, info.val_ty);
        let key_prefix = jsast::binary(BinOp::Add, k_id, jsast::string(": "));
        self.wrap_field_try_catch(&mut loop_body, &v_name, key_prefix, conv);

        let rust_val = if val_is_zst { jsast::undefined() } else { v_id };
        let some_val = opt_info
            .and_then(|opt| {
                let field_key = field_key_str(self.cx.interns, opt.some_field_key)
                    .unwrap_or_else(|| "_0".to_owned());
                value::enum_value(
                    self.cx.table,
                    self.cx.interns,
                    opt.ty,
                    opt.some_idx,
                    vec![(field_key, rust_val.clone())],
                )
            })
            .unwrap_or_else(|| {
                jsast::object_of(vec![(value::TAG, jsast::string("Some")), ("_0", rust_val)])
            });
        let entry_obj = jsast::object_of(vec![("value", some_val)]);
        loop_body.push(jsast::expr_stmt(jsast::method_call(
            out_id.clone(),
            "set",
            vec![rust_key, entry_obj],
        )));
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));

        let stmts = vec![
            jsast::if_(
                jsast::not(is_plain_object_expr(m_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ),
            jsast::const_(out_name, jsast::new(jsast::id("Map"), Vec::new())),
            jsast::const_(
                ks_name,
                jsast::method_call(jsast::id("Object"), "keys", vec![m_id]),
            ),
            jsast::let_(i_name, jsast::num(0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, i_id, jsast::member(ks_id, "length")),
                loop_body,
            ),
            jsast::ret(out_id),
        ];
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    pub(super) fn enum_fieldless_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
        js_tag: Option<&str>,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let Some(rust_tag) =
                value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let wire_vname = variant_wire_name(self.cx, peeled, idx as u32, variant);
            let out = match js_tag {
                Some(tag) => jsast::object(vec![(tag.to_owned(), jsast::string(wire_vname))]),
                None => jsast::string(wire_vname),
            };
            cases.push(jsast::case(vec![rust_tag], vec![jsast::ret(out)]));
        }
        cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }

    pub(super) fn enum_fieldless_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
        js_tag: Option<&str>,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let checked = self.is_export_checked();
        let has_schema = has_export_schema(self.cx, peeled);
        let wire_is_rust_tag = checked && js_tag.is_none() && !has_schema;
        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let Some(rust_tag) =
                value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let match_val = if wire_is_rust_tag {
                rust_tag.clone()
            } else {
                let wire_vname = variant_wire_name(self.cx, peeled, idx as u32, variant);
                jsast::string(wire_vname)
            };
            cases.push(jsast::case(vec![match_val], vec![jsast::ret(rust_tag)]));
        }
        if !checked {
            cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
            let disc = match js_tag {
                Some(tag) => jsast::member(v_id, tag),
                None => v_id,
            };
            let sw = jsast::switch(disc, cases);
            return jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr]);
        }

        let mut stmts = Vec::new();
        let disc = if let Some(tag) = js_tag {
            let tag_name = self.fresh("tag");
            let tag_id = jsast::id(tag_name.clone());
            stmts.push(jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ));
            stmts.push(jsast::const_(tag_name, jsast::member(v_id, tag)));
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, tag_id.clone()),
                    jsast::string("string"),
                ),
                vec![throw_type_error(jsast::string(format!(
                    "{tag}: expected string tag `{tag}`"
                )))],
            ));
            tag_id
        } else {
            if !wire_is_rust_tag {
                stmts.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, v_id.clone()),
                        jsast::string("string"),
                    ),
                    vec![throw_type_error(jsast::string("expected string"))],
                ));
            }
            v_id
        };
        let unknown_msg = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                jsast::string("unknown variant `"),
                jsast::call(jsast::id("String"), vec![disc.clone()]),
            ),
            jsast::string("`"),
        );
        cases.push(jsast::default_case(vec![throw_type_error(unknown_msg)]));
        stmts.push(jsast::switch(disc, cases));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }
}

/// Builds a Rust `JsDecodeError` value (matching `err_ty`'s exact `TypeDescriptor`, whether
/// transparent or `{ message: String }`) from a JavaScript string expression `msg_expr`.
pub(super) fn build_decode_error_expr(
    cx: &BoundaryCx<'_>,
    err_ty: TypeId,
    msg_expr: Expr,
    pool: &mut MarshalPool,
) -> Expr {
    let mut export_emitter = MarshalEmitter::new_wrapper(cx, pool);
    let Some(desc) = cx.table.get(err_ty) else {
        return msg_expr;
    };
    if desc.meta.boundary_kind == BoundaryKind::String {
        return export_emitter.js_to_rust(msg_expr, err_ty);
    }
    if let Some(tf) = desc.js.transparent {
        return export_emitter.js_to_rust(msg_expr, tf.ty);
    }
    if let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    {
        if let Some(variant) = variants.first() {
            let msg_idx = variant
                .fields
                .iter()
                .position(|f| {
                    cx.table
                        .get(cx.table.peeled(f.ty))
                        .is_some_and(|d| d.meta.boundary_kind == BoundaryKind::String)
                })
                .or_else(|| variant.fields.iter().position(|f| !cx.table.is_zst(f.ty)));
            if let Some(msg_idx) = msg_idx {
                let mut entries = Vec::with_capacity(variant.fields.len());
                for (i, field) in variant.fields.iter().enumerate() {
                    let Some(key) = field_key_str(cx.interns, field.key) else {
                        continue;
                    };
                    let val = if i == msg_idx {
                        export_emitter.js_to_rust(msg_expr.clone(), field.ty)
                    } else {
                        jsast::undefined()
                    };
                    entries.push((key, val));
                }
                return jsast::object(entries);
            }
        }
    }
    msg_expr
}
