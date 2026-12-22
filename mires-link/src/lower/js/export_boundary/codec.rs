//! `ExportSchema` named-field helpers, primitive validation builders, and `JsonCodec`
//! (`#[derive(ToJs, FromJs)]`) emission for [`MarshalEmitter`].

use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::semantic::DirectItemRef;
use mires_object::jir::types::{
    BoundaryKind, EnumRepr, FieldDescriptor, TypeId, VariantDescriptor,
};

use super::classify::{
    field_key_str, field_schema, field_wire_key, has_export_schema, is_tuple_fields, option_info,
    struct_fields, variant_wire_name, CodecHostKind, ConvertMode,
};
use super::helpers::{
    assign_obj_prop_stmt, default_field_expr, err_message_expr, guard_array_len,
    guard_plain_object, guard_type_error, has_own_expr, is_array_expr, is_nullish_strict,
    is_plain_object_expr, is_surrogate_expr, is_uint8_array_expr, not_finite_int_expr, or_all,
    out_of_range_expr, throw_type_error, typeof_is, typeof_ne, unknown_variant_msg, wrap_case_body,
    FinalizedMarshalPool, MarshalEmitter, MarshalRecorder,
};
use super::BoundaryCx;
use crate::lower::js::value;

struct DefaultDecodeSpec {
    var_prefix: &'static str,
    absent_cond: Expr,
    field_ty: TypeId,
    default_fn: Option<DirectItemRef>,
    raw_expr: Expr,
    err_prefix: Expr,
    wrap_err: bool,
}

fn bigint_spec(signed: bool, bits: u32) -> (&'static str, Expr, Expr) {
    match (signed, bits) {
        (false, 64) => ("u64", jsast::bigint(0u64), jsast::bigint(u64::MAX)),
        (true, 64) => ("i64", jsast::bigint(i64::MIN), jsast::bigint(i64::MAX)),
        (false, 128) => ("u128", jsast::bigint(0u128), jsast::bigint(u128::MAX)),
        _ => ("i128", jsast::bigint(i128::MIN), jsast::bigint(i128::MAX)),
    }
}

impl MarshalEmitter<'_, '_> {
    pub(super) fn codec_unit_js_to_rust(&mut self, expr: Expr) -> Expr {
        self.guarded_iife(
            "u",
            expr,
            |v| jsast::not(is_nullish_strict(v)),
            "expected null or undefined",
            |_, _| jsast::undefined(),
        )
    }

    pub(super) fn codec_bool_js_to_rust(&mut self, expr: Expr) -> Expr {
        self.guarded_iife(
            "b",
            expr,
            |v| typeof_ne(v, "boolean"),
            "expected boolean",
            |_, v| v,
        )
    }

    pub(super) fn codec_int_js_to_rust(
        &mut self,
        expr: Expr,
        signed: bool,
        bits: u32,
        type_label: &'static str,
    ) -> Expr {
        let (min_val, max_val) = if signed {
            (
                -(1i64 << (bits - 1)) as f64,
                ((1i64 << (bits - 1)) - 1) as f64,
            )
        } else {
            (0.0, ((1u64 << bits) - 1) as f64)
        };
        self.guarded_iife(
            "n",
            expr,
            |v| {
                if bits == 32 {
                    let coerced = if signed {
                        jsast::i32_wrap(v.clone())
                    } else {
                        jsast::u32_wrap(v.clone())
                    };
                    jsast::binary(
                        BinOp::Or,
                        typeof_ne(v.clone(), "number"),
                        jsast::binary(BinOp::StrictNe, coerced, v),
                    )
                } else {
                    or_all([
                        typeof_ne(v.clone(), "number"),
                        not_finite_int_expr(v.clone()),
                        out_of_range_expr(v, jsast::num(min_val), jsast::num(max_val)),
                    ])
                }
            },
            format!("expected number for {type_label}"),
            |_, v| {
                if signed {
                    jsast::i32_wrap(v)
                } else {
                    jsast::u32_wrap(v)
                }
            },
        )
    }

    pub(super) fn codec_bigint_js_to_rust(&mut self, expr: Expr, signed: bool, bits: u32) -> Expr {
        let (ty_name, min_bi, max_bi) = bigint_spec(signed, bits);
        let type_err = format!("expected number or bigint for {ty_name}");
        let range_err = if signed {
            format!("expected integer for {ty_name}")
        } else {
            format!("expected non-negative integer for {ty_name}")
        };
        self.iife_block("bi", expr, |this, v_id| {
            let conv_name = this.fresh("bv");
            let conv_id = jsast::id(conv_name.clone());
            vec![
                jsast::if_(
                    typeof_is(v_id.clone(), "bigint"),
                    vec![
                        guard_type_error(
                            out_of_range_expr(v_id.clone(), min_bi.clone(), max_bi.clone()),
                            range_err.clone(),
                        ),
                        jsast::ret(v_id.clone()),
                    ],
                ),
                guard_type_error(typeof_ne(v_id.clone(), "number"), type_err),
                guard_type_error(not_finite_int_expr(v_id.clone()), range_err.clone()),
                jsast::const_(conv_name, jsast::to_bigint(v_id)),
                guard_type_error(
                    out_of_range_expr(conv_id.clone(), min_bi, max_bi),
                    range_err,
                ),
                jsast::ret(conv_id),
            ]
        })
    }

    pub(super) fn export_bigint_js_to_rust(&mut self, expr: Expr, signed: bool, bits: u32) -> Expr {
        let (ty_name, min_bi, max_bi) = bigint_spec(signed, bits);
        self.iife_block("bi", expr, |_, v_id| {
            vec![
                guard_type_error(
                    typeof_ne(v_id.clone(), "bigint"),
                    format!("expected bigint for {ty_name}"),
                ),
                guard_type_error(
                    out_of_range_expr(v_id.clone(), min_bi, max_bi),
                    format!("expected {ty_name} bigint in range"),
                ),
                jsast::ret(v_id),
            ]
        })
    }

    pub(super) fn codec_float_js_to_rust(&mut self, expr: Expr, bits: u32) -> Expr {
        let msg = if bits == 32 {
            "expected number for f32"
        } else {
            "expected number for f64"
        };
        let fround = bits == 32 && self.is_json_codec();
        self.guarded_iife(
            "f",
            expr,
            |v| typeof_ne(v, "number"),
            msg,
            |_, v| if fround { jsast::fround(v) } else { v },
        )
    }

    pub(super) fn codec_char_rust_to_js(&self, expr: Expr) -> Expr {
        jsast::method_call(jsast::id("String"), "fromCodePoint", vec![expr])
    }

    pub(super) fn codec_char_js_to_rust(&mut self, expr: Expr) -> Expr {
        const ERR: &str = "expected single-character string";
        self.iife_block("ch", expr, |this, v_id| {
            let cp_name = this.fresh("cp");
            let cp_id = jsast::id(cp_name.clone());
            let bad_cp = or_all([
                jsast::binary(BinOp::StrictEq, cp_id.clone(), jsast::undefined()),
                is_surrogate_expr(cp_id.clone()),
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::method_call(jsast::id("String"), "fromCodePoint", vec![cp_id.clone()]),
                    v_id.clone(),
                ),
            ]);
            vec![
                guard_type_error(typeof_ne(v_id.clone(), "string"), ERR),
                jsast::const_(
                    cp_name,
                    jsast::method_call(v_id, "codePointAt", vec![jsast::num(0)]),
                ),
                guard_type_error(bad_cp, ERR),
                jsast::ret(cp_id),
            ]
        })
    }

    pub(super) fn codec_host_check_js_to_rust(&mut self, expr: Expr, kind: CodecHostKind) -> Expr {
        let (msg, check): (&str, fn(Expr) -> Expr) = match kind {
            CodecHostKind::String => ("expected string", |v| typeof_ne(v, "string")),
            CodecHostKind::Object => ("expected object", |v| jsast::not(is_plain_object_expr(v))),
            CodecHostKind::Array => ("expected array", |v| jsast::not(is_array_expr(v))),
            CodecHostKind::Uint8Array => ("expected Uint8Array", |v| {
                jsast::not(is_uint8_array_expr(v))
            }),
            CodecHostKind::Fn => ("expected function", |v| typeof_ne(v, "function")),
        };
        self.guarded_iife("h", expr, check, msg, |_, v| v)
    }

    fn emit_defaultable_field_decode(
        &mut self,
        stmts: &mut Vec<Stmt>,
        spec: DefaultDecodeSpec,
    ) -> Expr {
        let f_name = self.fresh(spec.var_prefix);
        stmts.push(jsast::let_uninit(f_name.clone()));
        let def_expr = default_field_expr(self.cx, spec.field_ty, spec.default_fn);
        let else_stmts = if spec.wrap_err {
            let mut inner = Vec::new();
            let conv = self.js_to_rust(spec.raw_expr, spec.field_ty);
            self.wrap_field_try_catch(&mut inner, &f_name, spec.err_prefix, conv);
            inner
        } else {
            let val = if !self.is_json_codec() && self.cx.table.is_zst(spec.field_ty) {
                jsast::undefined()
            } else {
                self.js_to_rust(spec.raw_expr, spec.field_ty)
            };
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(f_name.clone()),
                val,
            )]
        };
        stmts.push(jsast::if_else(
            spec.absent_cond,
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(f_name.clone()),
                def_expr,
            )],
            else_stmts,
        ));
        jsast::id(f_name)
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
            if fschema.is_omit() {
                continue;
            }
            let Some(wire_key) = field_wire_key(self.cx, ty, v_idx, f_idx_u32, field) else {
                continue;
            };
            let raw = read_field(self, f_idx_u32, field);
            if fschema.skip_if_none() {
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
        let policy = self.input_policy();
        let mut stmts = Vec::new();
        let mut decoded = Vec::with_capacity(fields.len());

        for (f_idx, field) in fields.iter().enumerate() {
            let f_idx_u32 = f_idx as u32;
            let fschema = field_schema(self.cx, ty, v_idx, f_idx_u32);
            let rust_key = field_key_str(self.cx.interns, field.key)
                .unwrap_or_else(|| format!("_{f_idx_u32}"));
            if fschema.is_omit() {
                let val = default_field_expr(self.cx, field.ty, fschema.default_fn());
                decoded.push((f_idx_u32, rust_key, val));
                continue;
            }
            let Some(wire_key) = field_wire_key(self.cx, ty, v_idx, f_idx_u32, field) else {
                continue;
            };
            let prop_expr = jsast::member(obj_id.clone(), wire_key.clone());
            if fschema.is_default() {
                let absent_or_null = or_all([
                    jsast::not(has_own_expr(obj_id.clone(), &wire_key)),
                    is_nullish_strict(prop_expr.clone()),
                ]);
                let wrap_err = policy.wrap_field_errors && self.needs_js_to_rust_value(field.ty);
                let val = self.emit_defaultable_field_decode(
                    &mut stmts,
                    DefaultDecodeSpec {
                        var_prefix: "f",
                        absent_cond: absent_or_null,
                        field_ty: field.ty,
                        default_fn: fschema.default_fn(),
                        raw_expr: prop_expr,
                        err_prefix: jsast::string(format!("{wire_key}: ")),
                        wrap_err,
                    },
                );
                decoded.push((f_idx_u32, rust_key, val));
                continue;
            }

            if !policy.strict_codec {
                let val = if self.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else if policy.wrap_field_errors && self.needs_js_to_rust_value(field.ty) {
                    let conv = self.js_to_rust(prop_expr, field.ty);
                    self.maybe_wrap_field_err(
                        &mut stmts,
                        "f",
                        jsast::string(format!("{wire_key}: ")),
                        conv,
                        true,
                    )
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
                    .is_some_and(|d| d.boundary_kind() == BoundaryKind::HostAny)
                || self.cx.table.is_zst(field.ty);
            if !optional_on_wire {
                stmts.push(guard_type_error(
                    jsast::not(has_own_expr(obj_id.clone(), &wire_key)),
                    format!("missing field `{wire_key}`"),
                ));
            }
            let val = if self.needs_js_to_rust_value(field.ty) {
                let conv = self.js_to_rust(prop_expr, field.ty);
                self.maybe_wrap_field_err(
                    &mut stmts,
                    "f",
                    jsast::string(format!("{wire_key}: ")),
                    conv,
                    policy.wrap_field_errors,
                )
            } else {
                prop_expr
            };
            decoded.push((f_idx_u32, rust_key, val));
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
            return if f_idx == tf.field.as_u32() {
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
            return decoded
                .into_iter()
                .find(|(idx, _, _)| *idx == tf.field.as_u32())
                .map_or_else(jsast::undefined, |(_, _, expr)| expr);
        }
        jsast::object(decoded.into_iter().map(|(_, k, v)| (k, v)).collect())
    }

    pub(super) fn struct_named_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        fields: &[FieldDescriptor],
    ) -> Expr {
        let has_cond = fields.iter().enumerate().any(|(idx, f)| {
            let s = field_schema(self.cx, ty, 0, idx as u32);
            s.skip_if_none() && option_info(self.cx.table, self.cx.interns, f.ty).is_some()
        });
        if !has_cond {
            return self.bind_once(expr, "st", |this, v| {
                let (_, direct) = this.emit_named_fields_rust_to_js_stmts(
                    ty,
                    0,
                    fields,
                    Vec::new(),
                    |inner, idx, f| inner.struct_field_read_expr(ty, idx, f, v.clone()),
                );
                direct
            });
        }
        self.iife_block("st", expr, |this, v_id| {
            let (mut stmts, out_expr) = this.emit_named_fields_rust_to_js_stmts(
                ty,
                0,
                fields,
                Vec::new(),
                |inner, idx, f| inner.struct_field_read_expr(ty, idx, f, v_id.clone()),
            );
            stmts.push(jsast::ret(out_expr));
            stmts
        })
    }

    pub(super) fn tuple_fields_codec_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        v_idx: u32,
        fields: &[FieldDescriptor],
        mut read_field: impl FnMut(&mut Self, u32, &FieldDescriptor, Expr) -> Expr,
    ) -> Expr {
        if fields.len() == 1 {
            if field_schema(self.cx, ty, v_idx, 0).is_omit() {
                return jsast::null();
            }
            let raw = read_field(self, 0, &fields[0], expr);
            return self.rust_to_js(raw, fields[0].ty);
        }
        self.bind_once(expr, "ts", |this, v| {
            let mut items = Vec::with_capacity(fields.len());
            for (idx, field) in fields.iter().enumerate() {
                if field_schema(this.cx, ty, v_idx, idx as u32).is_omit() {
                    continue;
                }
                let raw = read_field(this, idx as u32, field, v.clone());
                items.push(this.rust_to_js(raw, field.ty));
            }
            jsast::array(items)
        })
    }

    pub(super) fn emit_tuple_fields_codec_js_to_rust(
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
            if fschema.is_omit() {
                return (
                    Vec::new(),
                    vec![(
                        0,
                        rust_key,
                        default_field_expr(self.cx, f.ty, fschema.default_fn()),
                    )],
                );
            }
            let conv = self.js_to_rust(val_id.clone(), f.ty);
            let expr = if fschema.is_default() {
                let def = default_field_expr(self.cx, f.ty, fschema.default_fn());
                jsast::cond(is_nullish_strict(val_id.clone()), def, conv)
            } else {
                conv
            };
            return (Vec::new(), vec![(0, rust_key, expr)]);
        }

        let policy = self.input_policy();
        let active_count = fields
            .iter()
            .enumerate()
            .filter(|(idx, _)| !field_schema(self.cx, ty, v_idx, *idx as u32).is_omit())
            .count();
        let mut stmts = if policy.check_shape {
            vec![guard_array_len(
                val_id.clone(),
                active_count,
                format!("expected {active_count}-element array"),
            )]
        } else {
            Vec::new()
        };
        let mut decoded = Vec::with_capacity(fields.len());
        let mut slot = 0usize;

        for (idx, field) in fields.iter().enumerate() {
            let f_idx = idx as u32;
            let fschema = field_schema(self.cx, ty, v_idx, f_idx);
            let rust_key =
                field_key_str(self.cx.interns, field.key).unwrap_or_else(|| format!("_{idx}"));
            if fschema.is_omit() {
                decoded.push((
                    f_idx,
                    rust_key,
                    default_field_expr(self.cx, field.ty, fschema.default_fn()),
                ));
                continue;
            }
            let elem_expr = jsast::index(val_id.clone(), jsast::num(slot as f64));
            let prefix = jsast::string(format!("[{slot}]: "));
            slot += 1;
            let wrap_err = policy.wrap_field_errors && self.needs_js_to_rust_value(field.ty);
            let val = if fschema.is_default() {
                self.emit_defaultable_field_decode(
                    &mut stmts,
                    DefaultDecodeSpec {
                        var_prefix: "e",
                        absent_cond: is_nullish_strict(elem_expr.clone()),
                        field_ty: field.ty,
                        default_fn: fschema.default_fn(),
                        raw_expr: elem_expr,
                        err_prefix: prefix,
                        wrap_err,
                    },
                )
            } else if !policy.strict_codec && self.cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                let conv = self.js_to_rust(elem_expr, field.ty);
                self.maybe_wrap_field_err(&mut stmts, "e", prefix, conv, wrap_err)
            };
            decoded.push((f_idx, rust_key, val));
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
        self.emit_enum_rust_to_js_dispatch(
            expr,
            peeled,
            repr,
            variants,
            false,
            |this, v_idx, variant, v_id| {
                this.emit_enum_codec_variant_out(peeled, repr, v_idx, variant, tag_key, v_id)
            },
        )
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
                variant.fields.as_slice(),
                vec![(tag_key.to_owned(), jsast::string(wire_vname))],
                |this, _, f| read_vfield(this, f, v_id.clone()),
            );
            stmts.push(jsast::ret(out_expr));
            return stmts;
        }

        if variant.fields.is_empty() {
            return vec![jsast::ret(jsast::string(wire_vname))];
        }
        if is_tuple_fields(self.cx, ty, v_idx, variant.fields.as_slice()) {
            let payload = self.tuple_fields_codec_rust_to_js(
                v_id.clone(),
                ty,
                v_idx,
                variant.fields.as_slice(),
                |this, _, f, src| read_vfield(this, f, src),
            );
            return vec![jsast::ret(jsast::object(vec![(wire_vname, payload)]))];
        }
        let (mut stmts, payload) = self.emit_named_fields_rust_to_js_stmts(
            ty,
            v_idx,
            variant.fields.as_slice(),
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
            return self.enum_tagged_decode_js_to_rust(expr, ty, None, variants, tag_key, false);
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

    /// Unified internally-tagged enum JS→Rust decoder across `Export` (custom tag/schema),
    /// `ExportChecked` (raw or custom tag), and `JsonCodec` (`tag = ".."`).
    pub(super) fn enum_tagged_decode_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: Option<EnumRepr>,
        variants: &[VariantDescriptor],
        tag_key: &str,
        use_raw_rust_tags: bool,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let policy = self.input_policy();
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());

        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let v_idx = idx as u32;
            let match_tag = if use_raw_rust_tags {
                let Some(tag) = value::variant_tag(self.cx.table, self.cx.interns, peeled, v_idx)
                else {
                    continue;
                };
                tag
            } else {
                jsast::string(variant_wire_name(self.cx, peeled, v_idx, variant))
            };
            let (mut body, decoded) = if variant.fields.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                self.emit_named_fields_js_to_rust_stmts(
                    peeled,
                    v_idx,
                    variant.fields.as_slice(),
                    &v_id,
                )
            };
            let constructed = if policy.strict_codec {
                self.construct_enum_variant(peeled, v_idx, decoded)
            } else {
                let fields: Vec<(String, Expr)> =
                    decoded.into_iter().map(|(_, k, v)| (k, v)).collect();
                let Some(val) =
                    value::enum_value(self.cx.table, self.cx.interns, peeled, v_idx, fields)
                else {
                    continue;
                };
                val
            };
            body.push(jsast::ret(constructed));
            cases.push(jsast::case(match_tag, wrap_case_body(body)));
        }
        if cases.is_empty() && !policy.strict_codec {
            return expr;
        }
        let stmts = if !policy.check_shape {
            cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
            vec![jsast::switch(jsast::member(v_id, tag_key), cases)]
        } else {
            let tag_expr = if use_raw_rust_tags {
                value::tag_expr(repr.expect("raw rust tags require EnumRepr"), v_id.clone())
            } else {
                jsast::member(v_id.clone(), tag_key)
            };
            let require_str = if use_raw_rust_tags {
                matches!(
                    repr,
                    Some(EnumRepr::Wire(
                        mires_object::jir::types::WireEnumRepr::Tag { .. }
                    ))
                )
                .then_some(value::TAG)
            } else {
                Some(tag_key)
            };
            let (mut stmts, tag_id) = self.emit_tagged_object_prelude(&v_id, tag_expr, require_str);
            cases.push(jsast::default_case(vec![throw_type_error(
                unknown_variant_msg(tag_id.clone(), use_raw_rust_tags),
            )]));
            stmts.push(jsast::switch(tag_id, cases));
            stmts
        };
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn enum_codec_external_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        self.iife_block("en", expr, |this, v_id| {
            let mut unit_cases = Vec::new();
            let mut payload_cases = Vec::new();
            let val_name = this.fresh("val");
            let val_id = jsast::id(val_name.clone());

            for (idx, variant) in variants.iter().enumerate() {
                let v_idx = idx as u32;
                let wire_vname = variant_wire_name(this.cx, peeled, v_idx, variant).to_owned();
                if variant.fields.is_empty() {
                    unit_cases.push(jsast::case(
                        jsast::string(wire_vname),
                        vec![jsast::ret(this.construct_enum_variant(
                            peeled,
                            v_idx,
                            Vec::new(),
                        ))],
                    ));
                    continue;
                }
                let (mut inner_stmts, decoded) =
                    if is_tuple_fields(this.cx, peeled, v_idx, variant.fields.as_slice()) {
                        this.emit_tuple_fields_codec_js_to_rust(
                            peeled,
                            v_idx,
                            variant.fields.as_slice(),
                            &val_id,
                        )
                    } else {
                        let mut stmts = vec![guard_plain_object(val_id.clone())];
                        let (field_stmts, decoded) = this.emit_named_fields_js_to_rust_stmts(
                            peeled,
                            v_idx,
                            variant.fields.as_slice(),
                            &val_id,
                        );
                        stmts.extend(field_stmts);
                        (stmts, decoded)
                    };
                inner_stmts.push(jsast::ret(
                    this.construct_enum_variant(peeled, v_idx, decoded),
                ));
                let err_name = this.fresh("e");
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
                payload_cases.push(jsast::case(jsast::string(wire_vname), vec![wrapped]));
            }

            let mut stmts = Vec::new();
            if !unit_cases.is_empty() {
                unit_cases.push(jsast::default_case(vec![throw_type_error(
                    unknown_variant_msg(v_id.clone(), false),
                )]));
                stmts.push(jsast::if_(
                    typeof_is(v_id.clone(), "string"),
                    vec![jsast::switch(v_id.clone(), unit_cases)],
                ));
            }
            if payload_cases.is_empty() {
                stmts.push(throw_type_error(jsast::string("expected string")));
                return stmts;
            }

            let keys_name = this.fresh("ks");
            let keys_id = jsast::id(keys_name.clone());
            let tag_name = this.fresh("tag");
            let tag_id = jsast::id(tag_name.clone());
            payload_cases.push(jsast::default_case(vec![throw_type_error(
                unknown_variant_msg(tag_id.clone(), false),
            )]));
            stmts.extend([
                guard_plain_object(v_id.clone()),
                jsast::const_(
                    keys_name,
                    jsast::method_call(jsast::id("Object"), "keys", vec![v_id.clone()]),
                ),
                guard_type_error(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(keys_id.clone(), "length"),
                        jsast::num(1),
                    ),
                    "expected single-key object for enum",
                ),
                jsast::const_(tag_name, jsast::index(keys_id, jsast::num(0))),
                jsast::const_(val_name, jsast::index(v_id, tag_id.clone())),
                jsast::switch(tag_id, payload_cases),
            ]);
            stmts
        })
    }

    pub(super) fn decode_array_loop_codec(
        &mut self,
        a_id: Expr,
        n_id: Expr,
        elem_ty: TypeId,
        collect_out: bool,
    ) -> (Vec<Stmt>, Option<Expr>) {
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
        let out_ref = out_id.clone();
        self.emit_index_loop(&mut stmts, jsast::num(0), n_id, |this, i_id| {
            let err_name = this.fresh("e");
            let err_id = jsast::id(err_name.clone());
            let conv = this.js_to_rust(jsast::index(a_id, i_id.clone()), elem_ty);
            let try_body = match &out_ref {
                Some(out) => vec![jsast::assign_stmt(
                    jsast::AssignTarget::index(out.clone(), i_id.clone()),
                    conv,
                )],
                None => vec![jsast::expr_stmt(conv)],
            };
            let prefix = jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Add, jsast::string("["), i_id),
                jsast::string("]: "),
            );
            vec![Stmt::TryCatch {
                body: try_body,
                binding: err_name,
                handler: vec![throw_type_error(jsast::binary(
                    BinOp::Add,
                    prefix,
                    err_message_expr(err_id),
                ))],
            }]
        });
        (stmts, out_id)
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
        self.iife_block("en", expr, |this, v_id| {
            let mut cases = Vec::with_capacity(variants.len() + 1);
            for (idx, variant) in variants.iter().enumerate() {
                let Some(rust_tag) =
                    value::variant_tag(this.cx.table, this.cx.interns, peeled, idx as u32)
                else {
                    continue;
                };
                let wire_vname = variant_wire_name(this.cx, peeled, idx as u32, variant);
                let out = match js_tag {
                    Some(tag) => jsast::object(vec![(tag.to_owned(), jsast::string(wire_vname))]),
                    None => jsast::string(wire_vname),
                };
                cases.push(jsast::case(rust_tag, vec![jsast::ret(out)]));
            }
            cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
            vec![jsast::switch(value::tag_expr(repr, v_id), cases)]
        })
    }

    pub(super) fn enum_fieldless_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
        js_tag: Option<&str>,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let checked = self.is_export_checked();
        let wire_is_rust_tag = checked && js_tag.is_none() && !has_export_schema(self.cx, peeled);
        self.iife_block("en", expr, |this, v_id| {
            let mut cases = Vec::with_capacity(variants.len() + 1);
            for (idx, variant) in variants.iter().enumerate() {
                let Some(rust_tag) =
                    value::variant_tag(this.cx.table, this.cx.interns, peeled, idx as u32)
                else {
                    continue;
                };
                let match_val = if wire_is_rust_tag {
                    rust_tag.clone()
                } else {
                    jsast::string(variant_wire_name(this.cx, peeled, idx as u32, variant))
                };
                cases.push(jsast::case(match_val, vec![jsast::ret(rust_tag)]));
            }
            if !checked {
                cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
                let disc = match js_tag {
                    Some(tag) => jsast::member(v_id, tag),
                    None => v_id,
                };
                return vec![jsast::switch(disc, cases)];
            }
            let (mut stmts, disc) = if let Some(tag) = js_tag {
                this.emit_tagged_object_prelude(&v_id, jsast::member(v_id.clone(), tag), Some(tag))
            } else {
                let mut stmts = Vec::new();
                if !wire_is_rust_tag {
                    stmts.push(guard_type_error(
                        typeof_ne(v_id.clone(), "string"),
                        "expected string",
                    ));
                }
                (stmts, v_id)
            };
            cases.push(jsast::default_case(vec![throw_type_error(
                unknown_variant_msg(disc.clone(), true),
            )]));
            stmts.push(jsast::switch(disc, cases));
            stmts
        })
    }
}

/// Records the decode-error type (or its string field) into `recorder` during Pass 1 so
/// [`build_decode_error_expr`] never mutates the finalized pool during Pass 2.
pub(super) fn record_decode_error(
    cx: &BoundaryCx<'_>,
    err_ty: TypeId,
    recorder: &mut MarshalRecorder,
) {
    let mode = ConvertMode::export_in(false);
    let Some(desc) = cx.table.get(err_ty) else {
        return;
    };
    if desc.boundary_kind() == BoundaryKind::String {
        recorder.record_type(cx, err_ty, mode);
        return;
    }
    if let Some(tf) = desc.js.transparent {
        recorder.record_type(cx, tf.ty, mode);
        return;
    }
    if let Some(fields) = struct_fields(cx.table, err_ty) {
        let msg_idx = fields
            .iter()
            .position(|f| {
                cx.table
                    .get(cx.table.peeled(f.ty))
                    .is_some_and(|d| d.boundary_kind() == BoundaryKind::String)
            })
            .or_else(|| fields.iter().position(|f| !cx.table.is_zst(f.ty)));
        if let Some(msg_idx) = msg_idx {
            recorder.record_type(cx, fields[msg_idx].ty, mode);
        }
    }
}

/// Builds a Rust `JsDecodeError` value (matching `err_ty`'s exact `TypeDescriptor`, whether
/// transparent or `{ message: String }`) from a JavaScript string expression `msg_expr`.
pub(super) fn build_decode_error_expr(
    cx: &BoundaryCx<'_>,
    err_ty: TypeId,
    msg_expr: Expr,
    pool: &mut FinalizedMarshalPool,
) -> Expr {
    let mut export_emitter = MarshalEmitter::new_wrapper(cx, pool);
    let Some(desc) = cx.table.get(err_ty) else {
        return msg_expr;
    };
    if desc.boundary_kind() == BoundaryKind::String {
        return export_emitter.js_to_rust(msg_expr, err_ty);
    }
    if let Some(tf) = desc.js.transparent {
        return export_emitter.js_to_rust(msg_expr, tf.ty);
    }
    if let Some(fields) = struct_fields(cx.table, err_ty) {
        let msg_idx = fields
            .iter()
            .position(|f| {
                cx.table
                    .get(cx.table.peeled(f.ty))
                    .is_some_and(|d| d.boundary_kind() == BoundaryKind::String)
            })
            .or_else(|| fields.iter().position(|f| !cx.table.is_zst(f.ty)));
        if let Some(msg_idx) = msg_idx {
            let mut entries = Vec::with_capacity(fields.len());
            for (i, field) in fields.iter().enumerate() {
                let Some(key) = field_key_str(cx.interns, field.key) else {
                    continue;
                };
                let val = if i == msg_idx {
                    export_emitter.js_to_rust(msg_expr.clone(), field.ty)
                } else {
                    default_field_expr(cx, field.ty, None)
                };
                entries.push((key, val));
            }
            return jsast::object(entries);
        }
    }
    msg_expr
}
