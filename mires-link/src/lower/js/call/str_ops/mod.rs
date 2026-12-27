mod bstr_ops;
mod encode_utf8;
mod fast_search;
mod from_utf8;
#[cfg(test)]
mod tests;

pub(crate) use bstr_ops::{
    classify_trim_matches_pred, is_core_slice_is_ascii_link_name,
    is_core_str_trim_matches_link_name, TrimMatchesPred,
};

use mires_jir_ssa::repr::{OpKind, Root, ValueId};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::jir::semantic::{CastKind, ConstTree};
use mires_object::jir::types::{TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use crate::lower::js::{match_shim_member, value, JsCx, Res};

impl JsCx<'_> {
    pub(super) fn is_str_val(&self, value: ValueId) -> Res<bool> {
        Ok(crate::lower::bstr::is_str_pointer(
            self.table,
            self.ty_of(value)?,
        ))
    }

    pub(super) fn is_char_val(&self, value: ValueId) -> Res<bool> {
        Ok(matches!(
            value::kind(self.table, self.ty_of(value)?),
            Some(TypeKind::Char)
        ))
    }

    /// Holds an expression in a temp if it is not already an atomic literal/ident.
    pub(super) fn hold_str_atom(&mut self, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
        if matches!(expr, Expr::Ident(_) | Expr::Str(_) | Expr::Num(_)) {
            expr
        } else {
            let (bind, held) = self.temp(expr);
            prelude.push(bind);
            held
        }
    }

    pub(in super::super) fn hold_str_val(
        &mut self,
        value: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        let expr = self.expr_of(value)?;
        Ok(self.hold_str_atom(expr, prelude))
    }

    pub(super) fn str_needle_expr(
        &mut self,
        value: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Option<Expr>> {
        if self.is_str_val(value)? {
            if self.bstr_enabled() {
                if let Some(encoded) = self.const_utf8_from_encoded_str(value) {
                    return Ok(Some(jsast::string(encoded)));
                }
            }
            return Ok(Some(self.hold_str_val(value, prelude)?));
        }
        if self.is_char_val(value)? {
            let is_host = self.is_host_utf16();
            if let Some(ch) = self.const_char_value(value) {
                if is_host {
                    return Ok(Some(jsast::string(ch.to_string())));
                }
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
                        if is_host {
                            jsast::string(ch.to_string())
                        } else {
                            let mut buf = [0u8; 4];
                            jsast::string(crate::lower::bstr::byte_string(ch.encode_utf8(&mut buf)))
                        }
                    } else if is_host {
                        self.hold_str_atom(
                            jsast::method_call(
                                jsast::id("String"),
                                "fromCodePoint",
                                vec![Expr::Num(point)],
                            ),
                            prelude,
                        )
                    } else {
                        self.hold_str_atom(
                            crate::lower::bstr::ByteStrExpr::from_char(Expr::Num(point))
                                .into_expr(),
                            prelude,
                        )
                    }
                }
                point if is_host => self.hold_str_atom(
                    jsast::method_call(jsast::id("String"), "fromCodePoint", vec![point]),
                    prelude,
                ),
                point => self.hold_str_atom(
                    crate::lower::bstr::ByteStrExpr::from_char(point).into_expr(),
                    prelude,
                ),
            }));
        }
        Ok(None)
    }

    /// Three-way `Ordering` result expression.
    ///
    /// Under `Bytes`, code-unit `<` is exact UTF-8 byte order; under `HostUtf16`, delegates to
    /// `__rt.hstr_cmp(a, b)` so `U+E000..=U+FFFF` vs `U+10000..=U+10FFFF` matches Rust UTF-8 `Ord`.
    pub(super) fn str_cmp_expr(
        &mut self,
        ordering_ty: TypeId,
        a: Expr,
        b: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> Option<Expr> {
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
        if self.is_host_utf16() {
            let (bind, cmp_id) =
                self.temp(crate::lower::js::shim_call(ShimHelper::HstrCmp, vec![a, b]));
            prelude.push(bind);
            return Some(jsast::cond(
                jsast::binary(jsast::BinOp::Lt, cmp_id.clone(), jsast::num(0)),
                less,
                jsast::cond(
                    jsast::binary(jsast::BinOp::StrictEq, cmp_id, jsast::num(0)),
                    equal,
                    greater,
                ),
            ));
        }
        Some(jsast::cond(
            jsast::binary(jsast::BinOp::Lt, a.clone(), b.clone()),
            less,
            jsast::cond(jsast::binary(jsast::BinOp::StrictEq, a, b), equal, greater),
        ))
    }

    /// The `(None, (Some, field key))` variant indices of an `Option` result.
    pub(super) fn option_variants(&self, result: ValueId) -> Res<Option<(u32, (u32, String))>> {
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
    pub(super) fn const_char_value(&self, mut v: ValueId) -> Option<char> {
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
                OpKind::Const(ConstTree::Scalar {
                    bits,
                    width: mires_object::jir::types::IntWidth::W32,
                }) => {
                    return char::from_u32(u32::try_from(*bits).ok()?);
                }
                _ => return None,
            }
        }
        None
    }

    /// Resolves a constant `&str` / `str` value to its original UTF-8 text.
    pub(super) fn const_utf8_str(&self, mut v: ValueId) -> Option<&str> {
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

    /// Resolves a constant `&str` / `str` value to its active JS string representation.
    pub(super) fn const_str_value(&self, v: ValueId) -> Option<String> {
        let text = self.const_utf8_str(v)?;
        if self.is_host_utf16() {
            return Some(text.to_owned());
        }
        Some(crate::lower::bstr::byte_string(text))
    }
}

/// Emits a 1-code-unit guarded `startsWith` / `endsWith` check for a multi-unit literal `lit`
/// against an atomic string expression `s` (optionally at `pos`/`end`), allowing V8 to reject
/// non-matching inputs with one inline `charCodeAt` comparison instead of entering `startsWith` /
/// `endsWith`.
pub(super) fn guarded_str_affix(is_starts: bool, s: Expr, lit: &str, pos: Option<Expr>) -> Expr {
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

pub(super) fn has_16_hex_hash(s: &str) -> bool {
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
pub(super) fn match_bstr_char_arg(expr: &Expr) -> Option<Expr> {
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
