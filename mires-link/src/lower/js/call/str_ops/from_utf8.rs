//! ASCII fast paths for `core::str::converts::from_utf8` and `run_utf8_validation`.

use mires_jir_ssa::repr::{Op, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr;
use mires_object::jir::interns::StrId;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::types::{TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::call::Lowered;
use crate::lower::js::{shim_call, value, ByteView, JsCx, Res};
use crate::plan::abi_flat::{ByteStrParam, FlatParamKind, FlatResultKind, SentinelOkPayload};

use super::has_16_hex_hash;

#[derive(Clone, Copy)]
enum FromUtf8ParamMode {
    PlainSlice,
    FlatSlice { zero_offset: bool },
    ByteStrFull,
    ByteStrSub,
}

impl JsCx<'_> {
    /// Fast ASCII-first path for authenticated `core::str::converts::from_utf8` and
    /// `core::str::validations::run_utf8_validation`.
    ///
    /// Scans bytes with a tight `byte < 128` loop; when every byte is ASCII, returns `Ok(...)`
    /// directly without invoking `core`'s `align_offset` / `unscale_scalar` word loop. Any byte
    /// `>= 128` falls back to the original Rust function so multi-byte UTF-8 and `Utf8Error`
    /// details remain bit-identical.
    pub(super) fn try_lower_str_from_utf8(
        &mut self,
        op: &Op,
        item: ItemId,
        link_name: StrId,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.plans.items.get(&item).is_some_and(|e| e.is_core) {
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
            Some(flat_res) => match &flat_res.kind {
                FlatResultKind::Sentinel(shape) => {
                    if is_from_utf8 {
                        let SentinelOkPayload::Single { ty: ok_ty, .. } = shape.ok_payload else {
                            return Ok(None);
                        };
                        if !crate::lower::bstr::is_str_pointer(table, ok_ty) {
                            return Ok(None);
                        }
                        OkBuilder::SentinelStr
                    } else {
                        if !matches!(shape.ok_payload, SentinelOkPayload::Zst) {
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
                let buf = self.bind_atom(&mut prelude, b).into_expr();
                let off = self.bind_atom(&mut prelude, o).into_expr();
                let len = self.bind_atom(&mut prelude, l).into_expr();
                let rebuilt = ptr::fat_slice(buf.clone(), off.clone(), len.clone());
                (buf, off, len, rebuilt)
            }
            other => {
                let s = self.bind_atom(&mut prelude, other).into_expr();
                let buf = self
                    .bind_atom(&mut prelude, ptr::slot_buf(s.clone()))
                    .into_expr();
                let off = self
                    .bind_atom(&mut prelude, ptr::slot_off(s.clone()))
                    .into_expr();
                let len = self
                    .bind_atom(&mut prelude, ptr::slot_len(s.clone()))
                    .into_expr();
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

pub(super) fn is_core_str_from_utf8_link_name(name: &str) -> bool {
    name.strip_prefix("core$str$converts$from_utf8$h")
        .is_some_and(has_16_hex_hash)
}

pub(super) fn is_core_str_run_utf8_validation_link_name(name: &str) -> bool {
    name.strip_prefix("core$str$validations$run_utf8_validation$h")
        .is_some_and(has_16_hex_hash)
}
