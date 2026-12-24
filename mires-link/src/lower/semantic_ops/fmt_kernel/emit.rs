//! Emit-time JavaScript lowering of committed `Carrier::FmtKernel` calls.

use mires_runtime::rt_helper::ShimHelper;

use crate::jir::decline::OpClass;
use crate::jir::repr::{Carrier, Op, OpKind, Proj, RCallee, Root, ValueId};
use crate::jir::semantic::{CallSemantic, StandardOperation};
use crate::jsast::{self, BinOp, Expr, Stmt};
use crate::lower::js::call::Lowered;
use crate::lower::js::{decline, JsCx, Res};

use super::template::decode_template;
use super::view::View;
use super::{
    can_inline_unsigned_hex, concat_format_pieces_with_bytes, is_format_machinery,
    supported_arg_spec, write_ok_expr, ArgFormat, DisplayKind, PlaceholderSpec,
};

/// A recognized format operation still needs a committed carrier before interception.
pub(crate) fn intercept(cx: &mut JsCx<'_>, op: &Op) -> Res<Option<Lowered>> {
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return Ok(None);
    };
    let operation = match callee {
        RCallee::Nop => match semantic {
            CallSemantic::Standard(operation)
                if matches!(
                    operation,
                    StandardOperation::FormatArgsNew
                        | StandardOperation::FormatArgumentNewDisplay
                        | StandardOperation::FormatArgumentNewLowerHex
                        | StandardOperation::FormatArgumentNewUpperHex
                ) =>
            {
                *operation
            }
            _ => return Ok(None),
        },
        RCallee::Direct { item, .. } => {
            match cx.plans.items.get(item).and_then(|entry| entry.standard) {
                Some(operation) if is_format_machinery(operation) => operation,
                // The index may not know the item (a driverless lowering); the consumer identity is
                // also on the call itself.
                _ => match semantic {
                    CallSemantic::Standard(
                        operation @ (StandardOperation::FormatArgsToString
                        | StandardOperation::StringFmtWriteFmt),
                    ) => *operation,
                    _ => return Ok(None),
                },
            }
        }
        _ => return Ok(None),
    };
    let func = cx.func;
    let marked = |v: ValueId| func.values[v].carrier != Carrier::Baseline;
    let view = View::new(func, cx.table, cx.interns);
    match operation {
        StandardOperation::FormatArgumentNewDisplay
        | StandardOperation::FormatArgumentNewLowerHex
        | StandardOperation::FormatArgumentNewUpperHex => {
            let Some(result) = op.result.filter(|result| marked(*result)) else {
                return Ok(None);
            };
            let [reference] = args.as_slice() else {
                return Err(kernel_decline("marked new_argument arity"));
            };
            let Some((root, path, kind)) = view.display_source(*reference) else {
                return Err(kernel_decline("marked new_argument has no proven source"));
            };
            let format = match operation {
                StandardOperation::FormatArgumentNewDisplay => ArgFormat::Display,
                StandardOperation::FormatArgumentNewLowerHex => ArgFormat::LowerHex,
                StandardOperation::FormatArgumentNewUpperHex => ArgFormat::UpperHex,
                _ => unreachable!(),
            };
            let Some(spec) = find_placeholder_spec(&view, cx.plans.items, result) else {
                return Err(kernel_decline(
                    "marked new_argument has no unique Arguments::new consumer",
                ));
            };
            if !supported_arg_spec(format, kind, spec) {
                return Err(kernel_decline(
                    "marked new_argument placeholder spec unsupported",
                ));
            }
            let (stmts, text) = format_text(
                cx,
                root,
                &path,
                kind,
                format,
                spec,
                cx.func.values[result].carrier,
            )?;
            if stmts.is_empty() {
                Ok(Some(Lowered::value(text)))
            } else {
                Ok(Some(Lowered::Value(stmts, text)))
            }
        }
        StandardOperation::FormatArgsNew => {
            if op.result.filter(|result| marked(*result)).is_none() {
                return Ok(None);
            }
            intercept_format_args_new(cx, &view, callee, args)
        }
        StandardOperation::FormatArgsToString => {
            let [arguments] = args.as_slice() else {
                if args.iter().any(|&a| marked(view.chase_copies(a))) {
                    return Err(kernel_decline("marked format! arity"));
                }
                return Ok(None);
            };
            if !marked(view.chase_copies(*arguments)) {
                return Ok(None);
            }
            let result = op
                .result
                .ok_or_else(|| kernel_decline("marked format! has no destination"))?;
            let text = cx.expr_of(*arguments)?;
            match cx.func.values[result].carrier {
                Carrier::Baseline if cx.heap().native_string_enabled() => {
                    if cx.heap().string_capacity_observed() {
                        let (bind, name) = cx.temp(text);
                        Ok(Some(Lowered::Value(
                            vec![bind],
                            jsast::object_of(vec![
                                ("s", name.clone()),
                                ("cap", jsast::member(name, "length")),
                            ]),
                        )))
                    } else {
                        Ok(Some(Lowered::value(jsast::object_of(vec![("s", text)]))))
                    }
                }
                _ => Err(kernel_decline("marked format! destination is not native")),
            }
        }
        StandardOperation::StringFmtWriteFmt => {
            let [receiver, arguments] = args.as_slice() else {
                if args.iter().any(|&a| marked(view.chase_copies(a))) {
                    return Err(kernel_decline("marked write_fmt arity"));
                }
                return Ok(None);
            };
            if !marked(view.chase_copies(*arguments)) {
                return Ok(None);
            }
            let walk = cx.pointee_place(*receiver)?;
            let recv = cx.read_place(&walk.place);
            if !cx.heap().native_string_enabled() {
                return Err(kernel_decline(
                    "marked write_fmt requires universal native String",
                ));
            }
            let text = cx.expr_of(*arguments)?;
            let stmts = vec![if cx.heap().string_capacity_observed() {
                jsast::expr_stmt(jsast::rt_call(
                    ShimHelper::NstrPush.name(),
                    vec![recv, text],
                ))
            } else {
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(recv, "s"),
                    text,
                ))
            }];
            match op.result {
                None => Ok(Some(Lowered::Done(stmts))),
                Some(result) => {
                    let ok =
                        write_ok_expr(cx.table, cx.interns, cx.ty_of(result)?).map_err(|_| {
                            kernel_decline("marked write_fmt result is not Result<(), fmt::Error>")
                        })?;
                    Ok(Some(Lowered::Value(stmts, ok)))
                }
            }
        }
        _ => Ok(None),
    }
}

fn intercept_format_args_new(
    cx: &mut JsCx<'_>,
    view: &View<'_>,
    callee: &RCallee,
    args: &[ValueId],
) -> Res<Option<Lowered>> {
    let func = cx.func;
    let marked = |v: ValueId| func.values[v].carrier != Carrier::Baseline;
    if matches!(callee, RCallee::Nop) {
        if let [const_args] = args {
            if let Some(lit) = view.const_from_str_arguments(*const_args) {
                if cx.is_fat_str() {
                    return Err(kernel_decline(
                        "marked from_str literal requires byte-string representation",
                    ));
                }
                return Ok(Some(Lowered::value(jsast::string(
                    crate::lower::bstr::byte_string(&lit),
                ))));
            }
        } else if let [tpl_val, len_val] = args {
            if !marked(view.chase_copies(*len_val)) {
                if let Some(lit) = view.const_from_str_pair(*tpl_val, *len_val) {
                    if cx.is_fat_str() {
                        return Err(kernel_decline(
                            "marked from_str literal requires byte-string representation",
                        ));
                    }
                    return Ok(Some(Lowered::value(jsast::string(
                        crate::lower::bstr::byte_string(&lit),
                    ))));
                }
            }
        }
    }
    let (template, elements) = if matches!(callee, RCallee::Nop) {
        let Some((template, rest)) = args.split_first() else {
            return Err(kernel_decline("marked Arguments::new arity"));
        };
        (*template, rest.to_vec())
    } else {
        let [template, list] = args else {
            return Err(kernel_decline("marked Arguments::new arity"));
        };
        let Some((elements, _)) = view.list_elements(*list) else {
            return Err(kernel_decline(
                "marked Arguments::new has no argument array",
            ));
        };
        (*template, elements)
    };
    let (pieces, _) = if let Some(decoded) = view
        .const_bytes(template)
        .as_deref()
        .and_then(decode_template)
    {
        decoded
    } else if matches!(callee, RCallee::Nop) && elements.is_empty() {
        let lit = view
            .const_single_literal_template(template)
            .ok_or_else(|| kernel_decline("marked Arguments::new has no constant template"))?;
        if cx.is_fat_str() {
            return Err(kernel_decline(
                "marked single-literal template requires byte-string representation",
            ));
        }
        return Ok(Some(Lowered::value(jsast::string(
            crate::lower::bstr::byte_string(&lit),
        ))));
    } else {
        return Err(kernel_decline(
            "marked Arguments::new has no constant template",
        ));
    };
    let mut texts = Vec::with_capacity(elements.len());
    for element in &elements {
        let value = view.chase_copies(*element);
        if !marked(value) {
            return Err(kernel_decline(
                "marked Arguments::new reads an unmarked argument",
            ));
        }
        texts.push(cx.expr_of(value)?);
    }
    if pieces.len() != texts.len() + 1 {
        return Err(kernel_decline("marked format template arity"));
    }
    let byte_strings =
        !cx.is_host_utf16() && (cx.heap().native_string_enabled() || cx.bstr_enabled());
    Ok(Some(Lowered::value(concat_format_pieces_with_bytes(
        &pieces,
        &texts,
        byte_strings,
    ))))
}

fn kernel_decline(detail: &str) -> crate::jir::decline::Decline {
    decline(OpClass::Call, format!("format kernel: {detail}"))
}

/// Finds the unique `Arguments::new` call whose element array consumes `arg_result` and returns
/// its decoded [`PlaceholderSpec`] at that element's index. Fails closed (`None`) unless
/// `arg_result` appears in exactly one element of one marked `Arguments::new` call.
fn find_placeholder_spec(
    view: &View<'_>,
    items: &crate::lower::js::host::ItemIndex,
    arg_result: ValueId,
) -> Option<PlaceholderSpec> {
    let mut found: Option<PlaceholderSpec> = None;
    for block in &view.func.blocks {
        for op in block.all_ops() {
            let OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            if view.func.values[res].carrier == Carrier::Baseline {
                continue;
            }
            let (template, elements) = match callee {
                RCallee::Nop
                    if matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::FormatArgsNew)
                    ) =>
                {
                    let Some((template, rest)) = args.split_first() else {
                        continue;
                    };
                    (*template, rest.to_vec())
                }
                RCallee::Direct { item, .. }
                    if items.get(item).and_then(|e| e.standard)
                        == Some(StandardOperation::FormatArgsNew) =>
                {
                    let [template, list] = args.as_slice() else {
                        continue;
                    };
                    let Some((elements, _)) = view.list_elements(*list) else {
                        continue;
                    };
                    (*template, elements)
                }
                _ => continue,
            };
            let Some((_, specs)) = view
                .const_bytes(template)
                .as_deref()
                .and_then(decode_template)
            else {
                continue;
            };
            if specs.len() != elements.len() {
                continue;
            }
            for (elem, &spec) in elements.iter().zip(&specs) {
                if view.chase_copies(*elem) == arg_result {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(spec);
                }
            }
        }
    }
    found
}

/// The host text of one formatted argument: the place read, wrapped by its proven kind, format,
/// and placeholder options. `mark` is the committed carrier of the `new_*` result, which for a
/// `String` source records the source's own carrier.
///
/// Every piece a site concatenates is well formed on its own, so the concatenation is exactly
/// the text the baseline `String` decodes from its bytes, and two adjacent pieces can never pair
/// into a scalar the baseline never held. A host `&str` is the one piece that may hold a lone
/// surrogate, so it is taken as Rust holds it (`__rt.native_str_wf`: U+FFFD) where it is read.
/// Everything else is well formed by construction: the template's literal pieces are decoded
/// UTF-8 (`decode_template`), the integer, `bool`, `f64`, and `f32` texts are ASCII, a `char` is
/// one scalar, and a native `String` source's text is itself only ever built from such pieces.
fn format_text(
    cx: &mut JsCx<'_>,
    root: Root,
    path: &[Proj],
    kind: DisplayKind,
    format: ArgFormat,
    spec: PlaceholderSpec,
    mark: Carrier,
) -> Res<(Vec<Stmt>, Expr)> {
    let walk = cx.walk_place(&root, path)?;
    let loaded = cx.read_place(&walk.place);
    let byte_strings =
        !cx.is_host_utf16() && (cx.heap().native_string_enabled() || cx.bstr_enabled());
    let mut setup = Vec::new();
    let expr = match (format, kind) {
        (ArgFormat::Display, DisplayKind::Integer { .. }) => {
            if spec.is_default() {
                jsast::call(jsast::id("String"), vec![loaded])
            } else {
                jsast::rt_call(
                    ShimHelper::FmtIntDec.name(),
                    vec![
                        loaded,
                        jsast::num(f64::from(spec.width.unwrap_or(0))),
                        jsast::boolean(spec.zero_pad),
                        jsast::boolean(spec.sign_plus),
                    ],
                )
            }
        }
        (ArgFormat::LowerHex | ArgFormat::UpperHex, DisplayKind::Integer { signed, bits }) => {
            let upper = format == ArgFormat::UpperHex;
            if can_inline_unsigned_hex(signed, bits, spec) {
                let mut expr = jsast::method_call(loaded, "toString", vec![jsast::num(16)]);
                if upper {
                    expr = jsast::method_call(expr, "toUpperCase", Vec::new());
                }
                if let Some(width) = spec.width.filter(|w| *w > 0) {
                    expr = jsast::method_call(
                        expr,
                        "padStart",
                        vec![jsast::num(f64::from(width)), jsast::string("0")],
                    );
                }
                expr
            } else {
                jsast::rt_call(
                    ShimHelper::FmtIntHex.name(),
                    vec![
                        loaded,
                        jsast::num(f64::from(bits)),
                        jsast::boolean(upper),
                        jsast::num(f64::from(spec.width.unwrap_or(0))),
                        jsast::boolean(spec.zero_pad),
                        jsast::boolean(spec.alternate),
                    ],
                )
            }
        }
        (ArgFormat::Display, DisplayKind::Bool) => {
            jsast::cond(loaded, jsast::string("true"), jsast::string("false"))
        }
        (ArgFormat::Display, DisplayKind::Char) => {
            if byte_strings {
                let ch = if matches!(loaded, Expr::Ident(_) | Expr::Num(_)) {
                    loaded
                } else {
                    let (bind, id) = cx.temp(loaded);
                    setup.push(bind);
                    id
                };
                jsast::cond(
                    jsast::binary(BinOp::Lt, ch.clone(), jsast::num(128)),
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                    jsast::rt_call(ShimHelper::BstrChar.name(), vec![ch]),
                )
            } else {
                jsast::method_call(jsast::id("String"), "fromCodePoint", vec![loaded])
            }
        }
        (ArgFormat::Display, DisplayKind::Str) => {
            if byte_strings || cx.is_host_utf16() {
                loaded
            } else {
                return Err(kernel_decline("Str display requires byte-string mode"));
            }
        }
        (ArgFormat::Display, DisplayKind::F64) => match spec.precision {
            Some(prec) => jsast::rt_call(
                ShimHelper::FmtFloatFixed.name(),
                vec![
                    loaded,
                    jsast::num(f64::from(prec)),
                    jsast::boolean(spec.sign_plus),
                ],
            ),
            None => jsast::rt_call(ShimHelper::F64DisplayStr.name(), vec![loaded]),
        },
        (ArgFormat::Display, DisplayKind::F32) => match spec.precision {
            Some(prec) => jsast::rt_call(
                ShimHelper::FmtFloatFixed.name(),
                vec![
                    loaded,
                    jsast::num(f64::from(prec)),
                    jsast::boolean(spec.sign_plus),
                ],
            ),
            None => jsast::rt_call(ShimHelper::F32DisplayStr.name(), vec![loaded]),
        },
        (ArgFormat::Display, DisplayKind::String) => match mark {
            Carrier::FmtKernel if cx.heap().native_string_enabled() => jsast::member(loaded, "s"),
            _ => loaded,
        },
        _ => return Err(kernel_decline("unsupported format/kind combination")),
    };
    Ok((setup, expr))
}
