//! Control-flow reachability and flat CFG emission for direct JIR-S → JavaScript `dev` lowering.

use std::fmt::Write as _;

use rcgjs_object::jir::origin::SourceFact;
use rcgjs_object::jir::semantic::{
    AssertMessage, BlockId, Call, Callee, DropGlue, FnBody, LocalId, TerminateReason, Terminator,
    Unwind,
};
use rcgjs_object::jir::types::{AdtKind, IntRepr, TypeId, TypeKind};
use rcgjs_object::opts::StrRepr;

use crate::lower::js::constant::hoisted_name;
use crate::lower::js::value;

use super::{
    expr, format_int_lit, format_u64_bigint_lit, write_prop_key, write_quoted_str, AssertPlan,
    Emitter, LocArg,
};

/// Returns the cleanup landing-pad block for a throwing terminator, matching
/// `lower/ssa/mod.rs::cleanup_target`.
pub(super) fn cleanup_target(terminator: &Terminator) -> Option<BlockId> {
    match terminator {
        Terminator::Call(Call {
            callee,
            unwind: Unwind::Cleanup(target),
            ..
        }) if !matches!(callee, Callee::Nop) => Some(*target),
        Terminator::Drop {
            unwind: Unwind::Cleanup(target),
            glue,
            ..
        } if !matches!(glue, DropGlue::None) => Some(*target),
        Terminator::Assert {
            unwind: Unwind::Cleanup(target),
            ..
        } => Some(*target),
        _ => None,
    }
}

/// Computes reachable basic blocks from `BlockId(0)` iteratively, including cleanup landing pads
/// reachable from throwing terminators (`Call`, non-empty `Drop`, `Assert`).
///
/// Returns `(order, has_self_loop, has_unwind_cleanup)`, or `None` if any reachable block index is
/// out of bounds.
pub(super) fn compute_reachable(body: &FnBody) -> Option<(Vec<BlockId>, bool, bool)> {
    let n = body.blocks.len();
    if n == 0 {
        return None;
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![BlockId(0)];
    let mut has_self_loop = false;
    let mut has_unwind_cleanup = false;

    while let Some(bb) = stack.pop() {
        let idx = bb.0 as usize;
        if idx >= n {
            return None;
        }
        if visited[idx] {
            continue;
        }
        let block = &body.blocks[bb];
        visited[idx] = true;
        order.push(bb);

        // Push successors in reverse order so DFS visits primary paths in natural order.
        let mut succs: Vec<BlockId> = Vec::new();
        match &block.terminator {
            Terminator::Goto(t)
            | Terminator::FalseEdge { real: t, .. }
            | Terminator::FalseUnwind { real: t, .. }
            | Terminator::Drop { target: t, .. }
            | Terminator::Assert { target: t, .. } => succs.push(*t),
            Terminator::Call(call) => {
                if let Some(t) = call.target {
                    succs.push(t);
                }
            }
            Terminator::Switch {
                targets, otherwise, ..
            } => {
                for &(_, t) in targets {
                    succs.push(t);
                }
                succs.push(*otherwise);
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
        if let Some(cleanup) = cleanup_target(&block.terminator) {
            has_unwind_cleanup = true;
            succs.push(cleanup);
        }
        for &s in &succs {
            if s.0 as usize >= n {
                return None;
            }
            if bb == BlockId(0) && s == BlockId(0) {
                has_self_loop = true;
            }
        }
        for s in succs.into_iter().rev() {
            if !visited[s.0 as usize] {
                stack.push(s);
            }
        }
    }

    Some((order, has_self_loop, has_unwind_cleanup))
}

/// Emits the executable body into `em.out` (straight-line for single-block functions, flat
/// `$bb` switch trampoline for multi-block functions).
pub(super) fn emit_body(em: &mut Emitter<'_>) -> Option<()> {
    let reachable = &em.analysis.reachable;
    let is_single_block =
        reachable.len() == 1 && !em.analysis.has_self_loop && !em.analysis.has_unwind_cleanup;
    if is_single_block {
        emit_block_contents(em, reachable[0], "  ", false)?;
        return Some(());
    }

    em.out.push_str("  let $bb = 0;\n");
    em.out.push_str("  while (true) {\n");
    em.out.push_str("    switch ($bb) {\n");

    // Emit reachable blocks in ascending BlockId order (BlockId(0) first) for clean, deterministic JS.
    let mut blocks = reachable.clone();
    blocks.sort_unstable();
    for bb in blocks {
        let _ = writeln!(em.out, "      case {}:", bb.0);
        emit_block_contents(em, bb, "        ", true)?;
    }

    em.record_ref("Error");
    em.out.push_str(
        "      default:\n        throw new Error(\"rustc_codegen_js: bad block \" + $bb);\n",
    );
    em.out.push_str("    }\n");
    em.out.push_str("  }\n");
    Some(())
}

fn emit_block_contents(
    em: &mut Emitter<'_>,
    bb: BlockId,
    indent: &str,
    in_trampoline: bool,
) -> Option<()> {
    let block = &em.input.body.blocks[bb];
    let stmt_base = em.analysis.stmt_bases[bb.0 as usize];

    for (idx, stmt) in block.statements.iter().enumerate() {
        let origin = em.input.origins.and_then(|o| o.statement(stmt_base + idx));
        em.record_origin(origin);
        expr::emit_statement(em, indent, stmt)?;
    }

    let term_origin = em.input.origins.and_then(|o| o.terminator(bb));
    em.record_origin(term_origin);
    emit_terminator(em, bb, &block.terminator, indent, in_trampoline)
}

fn emit_jump(em: &mut Emitter<'_>, indent: &str, target: BlockId) {
    let _ = writeln!(em.out, "{indent}$bb = {};", target.0);
    let _ = writeln!(em.out, "{indent}break;");
}

fn emit_cleanup_catch(em: &mut Emitter<'_>, indent: &str, cleanup_bb: BlockId) {
    em.record_rt();
    let _ = writeln!(em.out, "{indent}}} catch ($e) {{");
    let _ = writeln!(em.out, "{indent}  if (__rt.is_abort($e)) {{ throw $e; }}");
    if em.input.track_panic_unwind {
        let _ = writeln!(em.out, "{indent}  __rt.unwind_enter($e);");
    }
    let _ = writeln!(em.out, "{indent}  $ex = $e;");
    let _ = writeln!(em.out, "{indent}  $bb = {};", cleanup_bb.0);
    let _ = writeln!(em.out, "{indent}}}");
    let _ = writeln!(em.out, "{indent}break;");
}

fn emit_terminator(
    em: &mut Emitter<'_>,
    bb: BlockId,
    term: &Terminator,
    indent: &str,
    in_trampoline: bool,
) -> Option<()> {
    let table = em.input.table;
    let interns = em.input.interns;

    match term {
        Terminator::Goto(t)
        | Terminator::FalseEdge { real: t, .. }
        | Terminator::FalseUnwind { real: t, .. } => {
            if !in_trampoline {
                return None;
            }
            emit_jump(em, indent, *t);
            Some(())
        }
        Terminator::Return => {
            if table.is_zst(em.input.body.signature.result) {
                let _ = writeln!(em.out, "{indent}return;");
            } else {
                let name = em.local_name(LocalId(0)).to_owned();
                if em.is_boxed(LocalId(0)) {
                    let _ = writeln!(em.out, "{indent}return {name}[0];");
                } else {
                    let _ = writeln!(em.out, "{indent}return {name};");
                }
            }
            Some(())
        }
        Terminator::Unreachable => {
            em.record_rt();
            em.record_ref("Error");
            let _ = writeln!(
                em.out,
                "{indent}throw __rt.abort_error(new Error(\"rustc_codegen_js: entered unreachable code\"));"
            );
            Some(())
        }
        Terminator::Switch {
            discriminant,
            targets,
            otherwise,
        } => {
            if !in_trampoline {
                return None;
            }
            let disc = expr::emit_operand(em, indent, discriminant)?;
            let disc_ty = discriminant.ty;

            if value::is_bool(table, disc_ty) {
                let false_bb = targets
                    .iter()
                    .find_map(|&(v, t)| (v == 0).then_some(t))
                    .unwrap_or(*otherwise);
                let true_bb = targets
                    .iter()
                    .find_map(|&(v, t)| (v == 1).then_some(t))
                    .unwrap_or(*otherwise);
                if true_bb == false_bb {
                    emit_jump(em, indent, true_bb);
                } else {
                    let _ = writeln!(
                        em.out,
                        "{indent}if ({disc}) {{ $bb = {}; }} else {{ $bb = {}; }}",
                        true_bb.0, false_bb.0
                    );
                    let _ = writeln!(em.out, "{indent}break;");
                }
                return Some(());
            }

            let is_char = value::is_char(table, disc_ty);
            let int_info = if is_char {
                None
            } else {
                Some((table.int_info(disc_ty)?, table.int_repr(disc_ty)))
            };

            let _ = writeln!(em.out, "{indent}switch ({disc}) {{");
            let mut i = 0usize;
            while i < targets.len() {
                let target_bb = targets[i].1;
                while i < targets.len() && targets[i].1 == target_bb {
                    let raw = targets[i].0;
                    let lit = if is_char {
                        (raw as u32).to_string()
                    } else {
                        let ((signed, bits), repr) = int_info?;
                        match repr {
                            IntRepr::Number => value::resign(signed, bits, raw).to_string(),
                            IntRepr::BigInt => format_u64_bigint_lit(signed, bits, raw),
                        }
                    };
                    let _ = writeln!(em.out, "{indent}  case {lit}:");
                    i += 1;
                }
                let _ = writeln!(em.out, "{indent}    $bb = {};", target_bb.0);
                let _ = writeln!(em.out, "{indent}    break;");
            }
            let _ = writeln!(em.out, "{indent}  default:");
            let _ = writeln!(em.out, "{indent}    $bb = {};", otherwise.0);
            let _ = writeln!(em.out, "{indent}    break;");
            let _ = writeln!(em.out, "{indent}}}");
            let _ = writeln!(em.out, "{indent}break;");
            Some(())
        }
        Terminator::Call(call) => {
            emit_call_terminator(em, bb, call, cleanup_target(term), indent, in_trampoline)
        }
        Terminator::Drop {
            place,
            target,
            glue,
            ..
        } => {
            if !in_trampoline {
                return None;
            }
            let cleanup_bb = cleanup_target(term);
            match glue {
                DropGlue::None => {
                    emit_jump(em, indent, *target);
                }
                DropGlue::Direct(direct) => {
                    let name = interns.str(direct.link_name)?;
                    em.record_ref(name);
                    if let Some(cleanup_bb) = cleanup_bb {
                        let _ = writeln!(em.out, "{indent}try {{");
                        let op_indent = format!("{indent}  ");
                        let arg = expr::emit_borrow_place(em, &op_indent, place)?;
                        let _ = writeln!(em.out, "{op_indent}{name}({arg});");
                        let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
                        emit_cleanup_catch(em, indent, cleanup_bb);
                    } else {
                        let arg = expr::emit_borrow_place(em, indent, place)?;
                        let _ = writeln!(em.out, "{indent}{name}({arg});");
                        emit_jump(em, indent, *target);
                    }
                }
                DropGlue::Dynamic => return None,
            }
            Some(())
        }
        Terminator::Assert {
            condition,
            expected,
            message,
            target,
            ..
        } => {
            if !in_trampoline {
                return None;
            }
            let cleanup_bb = cleanup_target(term);
            let op_indent_owned;
            let op_indent = if cleanup_bb.is_some() {
                let _ = writeln!(em.out, "{indent}try {{");
                op_indent_owned = format!("{indent}  ");
                op_indent_owned.as_str()
            } else {
                indent
            };
            let cond = expr::emit_operand(em, op_indent, condition)?;
            let fail_cond = if *expected {
                format!("!({cond})")
            } else {
                cond
            };
            let plan = em.analysis.assert_plans.get(&bb)?.clone();
            let _ = writeln!(em.out, "{op_indent}if ({fail_cond}) {{");
            let inner_indent = format!("{op_indent}  ");
            match plan {
                AssertPlan::Abort(msg) => {
                    em.record_rt();
                    em.out.push_str(&inner_indent);
                    em.out.push_str("__rt.js_abort(");
                    write_quoted_str(&mut em.out, msg, StrRepr::Utf16);
                    em.out.push_str(");\n");
                }
                AssertPlan::LangCall { panic_fn, loc } => {
                    let mut args: Vec<String> = Vec::new();
                    match message {
                        AssertMessage::BoundsCheck { length, index } => {
                            args.push(expr::emit_operand(em, &inner_indent, index)?);
                            args.push(expr::emit_operand(em, &inner_indent, length)?);
                        }
                        AssertMessage::MisalignedPointer { required, found } => {
                            args.push(expr::emit_operand(em, &inner_indent, required)?);
                            args.push(expr::emit_operand(em, &inner_indent, found)?);
                        }
                        AssertMessage::InvalidEnum(src) => {
                            args.push(expr::emit_operand(em, &inner_indent, src)?);
                        }
                        _ => {}
                    }
                    let loc_expr = emit_loc_arg(em, &loc)?;
                    args.push(loc_expr);
                    em.record_ref(panic_fn.as_str());
                    let _ = writeln!(
                        em.out,
                        "{inner_indent}{}({});",
                        panic_fn.as_str(),
                        args.join(", ")
                    );
                }
            }
            let _ = writeln!(em.out, "{op_indent}}}");
            if let Some(cleanup_bb) = cleanup_bb {
                let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
                emit_cleanup_catch(em, indent, cleanup_bb);
            } else {
                emit_jump(em, indent, *target);
            }
            Some(())
        }
        Terminator::UnwindResume | Terminator::UnwindTerminate(TerminateReason::Abi) => {
            if !em.analysis.has_unwind_cleanup {
                return None;
            }
            if em.input.track_panic_unwind {
                em.record_rt();
                let _ = writeln!(em.out, "{indent}__rt.unwind_exit($ex);");
            }
            let _ = writeln!(em.out, "{indent}throw $ex;");
            Some(())
        }
        Terminator::UnwindTerminate(TerminateReason::InCleanup) => None,
    }
}

fn emit_call_terminator(
    em: &mut Emitter<'_>,
    bb: BlockId,
    call: &Call,
    cleanup_bb: Option<BlockId>,
    indent: &str,
    in_trampoline: bool,
) -> Option<()> {
    let table = em.input.table;
    let interns = em.input.interns;

    if matches!(call.callee, Callee::Nop) {
        if let Some(target) = call.target {
            if !in_trampoline {
                return None;
            }
            emit_jump(em, indent, target);
        } else if in_trampoline {
            let _ = writeln!(em.out, "{indent}return;");
        }
        return Some(());
    }

    if let Callee::Intrinsic { name, types, .. } = &call.callee {
        let iname = interns.str(*name)?;
        return emit_intrinsic_call(
            em,
            bb,
            call,
            iname,
            types,
            indent,
            in_trampoline,
            cleanup_bb,
        );
    }

    let op_indent_owned;
    let op_indent = if cleanup_bb.is_some() {
        if !in_trampoline {
            return None;
        }
        let _ = writeln!(em.out, "{indent}try {{");
        op_indent_owned = format!("{indent}  ");
        op_indent_owned.as_str()
    } else {
        indent
    };

    let mut args = Vec::with_capacity(call.arguments.len() + 1);
    for arg in &call.arguments {
        args.push(expr::emit_operand(em, op_indent, arg)?);
    }
    if let Some(loc_arg) = em.analysis.call_loc_plans.get(&bb).cloned() {
        args.push(emit_loc_arg(em, &loc_arg)?);
    }

    let call_expr = match &call.callee {
        Callee::Direct(direct) => {
            let name = interns.str(direct.link_name)?;
            em.record_ref(name);
            format!("{name}({})", args.join(", "))
        }
        Callee::Foreign { symbol, .. } => {
            let name = interns.str(*symbol)?;
            em.record_ref(name);
            format!("{name}({})", args.join(", "))
        }
        Callee::Indirect { function, .. } => {
            let func = expr::emit_operand(em, op_indent, function)?;
            format!("({func})({})", args.join(", "))
        }
        Callee::Runtime { member, .. } => {
            let member_name = interns.str(*member)?;
            em.record_rt();
            format!("__rt.{member_name}({})", args.join(", "))
        }
        Callee::Virtual { slot, .. } => {
            let mut iter = args.into_iter();
            let recv = iter.next()?;
            let r = expr::materialize_if_needed(em, op_indent, recv);
            let mut vargs = Vec::with_capacity(iter.len() + 1);
            vargs.push(format!("{r}.$p"));
            vargs.extend(iter);
            format!("{r}.$m[{slot}]({})", vargs.join(", "))
        }
        Callee::Nop | Callee::Intrinsic { .. } => return None,
    };

    if let Some(target) = call.target {
        if !in_trampoline {
            return None;
        }
        if table.is_zst(call.destination.ty) {
            let _ = writeln!(em.out, "{op_indent}{call_expr};");
        } else {
            expr::emit_write_place(em, op_indent, &call.destination, call_expr)?;
        }
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else {
            emit_jump(em, indent, target);
        }
    } else {
        let _ = writeln!(em.out, "{op_indent}{call_expr};");
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}return;");
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else if in_trampoline {
            let _ = writeln!(em.out, "{indent}return;");
        }
    }
    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal terminator helper emitting screened Callee::Intrinsic calls"
)]
fn emit_intrinsic_call(
    em: &mut Emitter<'_>,
    bb: BlockId,
    call: &Call,
    name: &str,
    types: &[TypeId],
    indent: &str,
    in_trampoline: bool,
    cleanup_bb: Option<BlockId>,
) -> Option<()> {
    let table = em.input.table;
    let op_indent_owned;
    let op_indent = if cleanup_bb.is_some() {
        if !in_trampoline {
            return None;
        }
        let _ = writeln!(em.out, "{indent}try {{");
        op_indent_owned = format!("{indent}  ");
        op_indent_owned.as_str()
    } else {
        indent
    };

    let val_expr: Option<String> = match name {
        "cold_path"
        | "assume"
        | "prefetch_read_data"
        | "prefetch_write_data"
        | "prefetch_read_instruction"
        | "prefetch_write_instruction" => None,
        "forget" => Some("undefined".to_owned()),
        "abort" => {
            em.record_rt();
            let _ = writeln!(
                em.out,
                "{op_indent}__rt.js_abort(\"rustc_codegen_js: `abort` intrinsic\");"
            );
            None
        }
        "unreachable" => {
            em.record_rt();
            em.record_ref("Error");
            let _ = writeln!(
                em.out,
                "{op_indent}throw __rt.abort_error(new Error(\"rustc_codegen_js: entered unreachable code\"));"
            );
            None
        }
        "assert_inhabited" => {
            let ty = *types.first()?;
            if value::is_uninhabited(table, ty) {
                em.record_rt();
                let _ = writeln!(
                    em.out,
                    "{op_indent}__rt.js_abort(\"attempted to instantiate uninhabited type\");"
                );
            }
            None
        }
        "likely" | "unlikely" | "black_box" | "rustc_peek" => {
            Some(expr::emit_operand(em, op_indent, call.arguments.first()?)?)
        }
        "select_unpredictable" => {
            let c = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let t = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            let f = expr::emit_operand(em, op_indent, call.arguments.get(2)?)?;
            Some(format!("(({c}) ? ({t}) : ({f}))"))
        }
        "is_val_statically_known" | "ub_checks" | "contract_checks" | "overflow_checks" => {
            Some("false".to_owned())
        }
        "overflow_checks_on" => Some("true".to_owned()),
        "size_of" => {
            let ty = *types.first()?;
            let bytes = value::size_of(table, ty)?;
            let repr = table.int_repr(call.destination.ty);
            Some(format_int_lit(repr, i128::from(bytes)))
        }
        "align_of" => {
            let ty = *types.first()?;
            let align = value::align_of(table, ty)?;
            let repr = table.int_repr(call.destination.ty);
            Some(format_int_lit(repr, i128::from(align)))
        }
        "variant_count" => {
            let ty = *types.first()?;
            let count = match value::kind(table, table.peeled(ty)) {
                Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) => variants.len(),
                _ => 1,
            };
            let repr = table.int_repr(call.destination.ty);
            Some(format_int_lit(repr, count as i128))
        }
        "needs_drop" => {
            let ty = *types.first()?;
            let needs = table.get(ty)?.layout.needs_drop();
            Some(if needs { "true" } else { "false" }.to_owned())
        }
        "caller_location" => {
            let loc_arg = em.analysis.call_loc_plans.get(&bb)?.clone();
            Some(emit_loc_arg(em, &loc_arg)?)
        }
        _ => return None,
    };

    if let Some(target) = call.target {
        if !in_trampoline {
            return None;
        }
        if let Some(rhs) = val_expr {
            if !table.is_zst(call.destination.ty) {
                expr::emit_write_place(em, op_indent, &call.destination, rhs)?;
            }
        }
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else {
            emit_jump(em, indent, target);
        }
    } else if let Some(cleanup_bb) = cleanup_bb {
        let _ = writeln!(em.out, "{op_indent}return;");
        emit_cleanup_catch(em, indent, cleanup_bb);
    } else if in_trampoline {
        let _ = writeln!(em.out, "{indent}return;");
    }
    Some(())
}

pub(super) fn emit_loc_arg(em: &mut Emitter<'_>, loc: &LocArg) -> Option<String> {
    match loc {
        LocArg::Forward => Some("$loc".to_owned()),
        LocArg::Site(fact) => emit_caller_location(em, fact),
    }
}

fn emit_caller_location(em: &mut Emitter<'_>, fact: &SourceFact) -> Option<String> {
    let keys = em.analysis.location_keys.as_ref()?;
    let file = em.input.interns.str(fact.file).unwrap_or("");
    let line = fact.line;
    let column = fact.col + 1;
    let bytes = em.bstr_enabled();

    let hoisted = hoisted_name("loc", &format!("loc\u{1}{file}\u{1}{line}\u{1}{column}"));
    if (!em.input.fat_str || keys.file_is_mut_str)
        && (!bytes || keys.file_is_mut_str || file.is_ascii())
        && em.summary_deps().iter().any(|d| d.as_str() == hoisted)
    {
        em.record_ref(&hoisted);
        return Some(hoisted);
    }

    let mut file_lit = String::new();
    if bytes {
        let encoded = crate::lower::bstr::byte_string(file);
        write_quoted_str(&mut file_lit, &encoded, StrRepr::Bytes);
    } else {
        write_quoted_str(&mut file_lit, file, em.str_repr());
    }
    let file_expr = if keys.file_is_mut_str {
        em.record_rt();
        if bytes {
            format!("__rt.bstr_bytes({file_lit})")
        } else {
            format!("__rt.str_bytes({file_lit})")
        }
    } else {
        file_lit
    };

    let mut out = String::from("{ ");
    write_prop_key(&mut out, &keys.file_key);
    out.push_str(": ");
    out.push_str(&file_expr);
    out.push_str(", ");
    write_prop_key(&mut out, &keys.line_key);
    let _ = write!(out, ": {line}, ");
    write_prop_key(&mut out, &keys.col_key);
    let _ = write!(out, ": {column} }}");
    Some(out)
}
