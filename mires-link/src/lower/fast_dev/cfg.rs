//! Control-flow reachability and flat CFG emission for direct JIR-S → JavaScript `dev` lowering.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use mires_object::jir::origin::SourceFact;
use mires_object::jir::semantic::{
    AssertMessage, BinaryOp, BlockId, Call, Callee, DropGlue, FnBody, LocalId, Operand,
    TerminateReason, Terminator, Unwind,
};
use mires_object::jir::types::{AdtKind, IntRepr, TypeId, TypeKind, TypeTable};

use crate::link::SHIM_NAMESPACE;
use crate::lower::js::value;
use crate::ptr::PtrProp;
use crate::rt_helper::ShimHelper;

use super::{
    classify_float_intrinsic, expr, format_int_lit, math_runtime_method, write_prop_key,
    write_quoted_bstr, write_quoted_host_str, AssertPlan, BstrCallPlan, Emitter, FloatIntrinsic,
    LocArg, PtrMember, StrRangeKind,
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

enum LinearSucc {
    Next(BlockId),
    Terminal,
    Switch,
    Other,
}

fn linear_succ(term: &Terminator) -> LinearSucc {
    match term {
        Terminator::Goto(t)
        | Terminator::FalseEdge { real: t, .. }
        | Terminator::FalseUnwind { real: t, .. }
        | Terminator::Drop { target: t, .. }
        | Terminator::Assert { target: t, .. } => LinearSucc::Next(*t),
        Terminator::Call(call) => match call.target {
            Some(t) => LinearSucc::Next(t),
            None => LinearSucc::Terminal,
        },
        Terminator::Return | Terminator::Unreachable => LinearSucc::Terminal,
        Terminator::Switch { .. } => LinearSucc::Switch,
        Terminator::UnwindResume | Terminator::UnwindTerminate(_) => LinearSucc::Other,
    }
}

enum AcyclicPlan {
    Linear(Vec<BlockId>),
    SingleBranch {
        prefix: Vec<BlockId>,
        branch_bb: BlockId,
        arm_chains: BTreeMap<BlockId, Vec<BlockId>>,
        join: Vec<BlockId>,
    },
}

/// Attempts to plan an acyclic, unwind-free function without a `while (true) { switch ($bb) }`
/// trampoline: either a straight-line chain of blocks or a single `Switch` fork/diamond with at
/// most one convergence tail and zero block duplication.
fn plan_acyclic(
    body: &FnBody,
    table: &TypeTable,
    has_self_loop: bool,
    has_unwind_cleanup: bool,
) -> Option<AcyclicPlan> {
    if has_self_loop || has_unwind_cleanup || body.blocks.is_empty() {
        return None;
    }
    let n = body.blocks.len();
    let mut prefix_seen = vec![false; n];
    let mut prefix = Vec::new();
    let mut cur = BlockId(0);
    let branch_bb = loop {
        let idx = cur.0 as usize;
        if idx >= n || prefix_seen[idx] {
            return None;
        }
        prefix_seen[idx] = true;
        match linear_succ(&body.blocks[cur].terminator) {
            LinearSucc::Next(next) => {
                prefix.push(cur);
                cur = next;
            }
            LinearSucc::Terminal => {
                prefix.push(cur);
                return Some(AcyclicPlan::Linear(prefix));
            }
            LinearSucc::Switch => break cur,
            LinearSucc::Other => return None,
        }
    };

    let Terminator::Switch {
        discriminant,
        targets,
        otherwise,
    } = &body.blocks[branch_bb].terminator
    else {
        return None;
    };

    let mut unique_targets: Vec<BlockId> = Vec::new();
    let mut push_unique = |t: BlockId| {
        if !unique_targets.contains(&t) {
            unique_targets.push(t);
        }
    };
    if value::is_bool(table, discriminant.ty) {
        let false_bb = targets
            .iter()
            .find_map(|&(v, t)| (v == 0).then_some(t))
            .unwrap_or(*otherwise);
        let true_bb = targets
            .iter()
            .find_map(|&(v, t)| (v == 1).then_some(t))
            .unwrap_or(*otherwise);
        push_unique(true_bb);
        push_unique(false_bb);
    } else {
        for &(_, t) in targets {
            push_unique(t);
        }
        push_unique(*otherwise);
    }

    let mut full_walks: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    let mut reach_count = vec![0usize; n];
    for &t in &unique_targets {
        let mut walk = Vec::new();
        let mut arm_seen = vec![false; n];
        let mut b = t;
        loop {
            let idx = b.0 as usize;
            if idx >= n || prefix_seen[idx] || arm_seen[idx] {
                return None;
            }
            arm_seen[idx] = true;
            walk.push(b);
            reach_count[idx] += 1;
            match linear_succ(&body.blocks[b].terminator) {
                LinearSucc::Next(next) => b = next,
                LinearSucc::Terminal => break,
                LinearSucc::Switch | LinearSucc::Other => return None,
            }
        }
        full_walks.insert(t, walk);
    }

    let mut join_bb: Option<BlockId> = None;
    let mut arm_chains: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for &t in &unique_targets {
        let walk = &full_walks[&t];
        if let Some(pos) = walk.iter().position(|b| reach_count[b.0 as usize] > 1) {
            let cand = walk[pos];
            match join_bb {
                None => join_bb = Some(cand),
                Some(prev) if prev == cand => {}
                Some(_) => return None,
            }
            arm_chains.insert(t, walk[..pos].to_vec());
        } else {
            arm_chains.insert(t, walk.clone());
        }
    }

    let join = if let Some(jbb) = join_bb {
        let walk = full_walks
            .values()
            .find(|w| w.contains(&jbb))
            .expect("invariant: join_bb came from a full walk");
        let pos = walk
            .iter()
            .position(|&b| b == jbb)
            .expect("invariant: join_bb position in walk");
        walk[pos..].to_vec()
    } else {
        Vec::new()
    };

    if !value::is_bool(table, discriminant.ty) {
        let mut target_uses: BTreeMap<BlockId, usize> = BTreeMap::new();
        let mut i = 0usize;
        while i < targets.len() {
            let t = targets[i].1;
            *target_uses.entry(t).or_default() += 1;
            while i < targets.len() && targets[i].1 == t {
                i += 1;
            }
        }
        *target_uses.entry(*otherwise).or_default() += 1;
        for (&t, &uses) in &target_uses {
            if uses > 1 && arm_chains.get(&t).is_some_and(|c| !c.is_empty()) {
                return None;
            }
        }
    }

    Some(AcyclicPlan::SingleBranch {
        prefix,
        branch_bb,
        arm_chains,
        join,
    })
}

/// How a block is positioned within the emitted function body.
#[derive(Clone, Copy)]
enum CfgFlow {
    /// Inside the `while (true) { switch ($bb) { ... } }` trampoline: fallthrough edges jump via
    /// `$bb = target; break;` and diverging calls emit `return;`.
    Trampoline,
    /// Structured acyclic emission (no `$bb` trampoline): fallthrough edges flow straight through,
    /// and diverging calls emit `return;` only when `diverge_return` is true.
    Acyclic { diverge_return: bool },
}

impl CfgFlow {
    const fn in_trampoline(self) -> bool {
        matches!(self, Self::Trampoline)
    }

    const fn diverge_return(self) -> bool {
        match self {
            Self::Trampoline => true,
            Self::Acyclic { diverge_return } => diverge_return,
        }
    }
}

fn emit_block_statements(em: &mut Emitter<'_>, bb: BlockId, indent: &str) -> Option<()> {
    let block = &em.input().body.blocks[bb];
    let stmt_base = em.analysis().stmt_bases[bb.0 as usize];
    for (idx, stmt) in block.statements.iter().enumerate() {
        let origin = em
            .input()
            .origins
            .and_then(|o| o.statement(stmt_base + idx));
        em.record_origin(origin);
        expr::emit_statement(em, indent, stmt)?;
    }
    Some(())
}

fn emit_chain(em: &mut Emitter<'_>, chain: &[BlockId], indent: &str, flow: CfgFlow) -> Option<()> {
    for &bb in chain {
        emit_block_contents(em, bb, indent, flow)?;
    }
    Some(())
}

fn chain_exits_function(body: &FnBody, chain: &[BlockId]) -> bool {
    chain.last().is_some_and(|&bb| {
        matches!(
            body.blocks[bb].terminator,
            Terminator::Return | Terminator::Unreachable
        )
    })
}

fn emit_acyclic(em: &mut Emitter<'_>, plan: &AcyclicPlan) -> Option<()> {
    let straight = CfgFlow::Acyclic {
        diverge_return: false,
    };
    match plan {
        AcyclicPlan::Linear(chain) => emit_chain(em, chain, "  ", straight),
        AcyclicPlan::SingleBranch {
            prefix,
            branch_bb,
            arm_chains,
            join,
        } => {
            emit_chain(em, prefix, "  ", straight)?;
            emit_block_statements(em, *branch_bb, "  ")?;
            let term_origin = em.input().origins.and_then(|o| o.terminator(*branch_bb));
            em.record_origin(term_origin);
            let Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } = &em.input().body.blocks[*branch_bb].terminator
            else {
                return None;
            };
            emit_structured_switch(
                em,
                discriminant,
                targets,
                *otherwise,
                arm_chains,
                !join.is_empty(),
            )?;
            emit_chain(em, join, "  ", straight)
        }
    }
}

fn emit_structured_switch(
    em: &mut Emitter<'_>,
    discriminant: &Operand,
    targets: &[(u128, BlockId)],
    otherwise: BlockId,
    arm_chains: &BTreeMap<BlockId, Vec<BlockId>>,
    has_join: bool,
) -> Option<()> {
    let table = em.input().table;
    let body = em.input().body;
    let disc = expr::emit_operand(em, "  ", discriminant)?;
    let disc_ty = discriminant.ty;

    if value::is_bool(table, disc_ty) {
        let false_bb = targets
            .iter()
            .find_map(|&(v, t)| (v == 0).then_some(t))
            .unwrap_or(otherwise);
        let true_bb = targets
            .iter()
            .find_map(|&(v, t)| (v == 1).then_some(t))
            .unwrap_or(otherwise);
        let branch_flow = CfgFlow::Acyclic {
            diverge_return: has_join,
        };
        if true_bb == false_bb {
            return emit_chain(em, &arm_chains[&true_bb], "  ", branch_flow);
        }
        let then_chain = &arm_chains[&true_bb];
        let else_chain = &arm_chains[&false_bb];
        match (then_chain.is_empty(), else_chain.is_empty()) {
            (false, false) => {
                let _ = writeln!(em.out, "  if ({disc}) {{");
                emit_chain(em, then_chain, "    ", branch_flow)?;
                em.out.push_str("  } else {\n");
                emit_chain(em, else_chain, "    ", branch_flow)?;
                em.out.push_str("  }\n");
            }
            (false, true) => {
                let _ = writeln!(em.out, "  if ({disc}) {{");
                emit_chain(em, then_chain, "    ", branch_flow)?;
                em.out.push_str("  }\n");
            }
            (true, false) => {
                let _ = writeln!(em.out, "  if (!({disc})) {{");
                emit_chain(em, else_chain, "    ", branch_flow)?;
                em.out.push_str("  }\n");
            }
            (true, true) => {}
        }
        return Some(());
    }

    let is_char = value::is_char(table, disc_ty);
    let int_info = if is_char {
        None
    } else {
        Some((table.int_info(disc_ty)?, table.int_repr(disc_ty)))
    };

    let _ = writeln!(em.out, "  switch ({disc}) {{");
    let switch_arm_flow = CfgFlow::Acyclic {
        diverge_return: true,
    };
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
                    IntRepr::BigInt => em.bigint_lits().format_bits(signed, bits, raw)?,
                }
            };
            let _ = writeln!(em.out, "    case {lit}:");
            i += 1;
        }
        let chain = &arm_chains[&target_bb];
        emit_chain(em, chain, "      ", switch_arm_flow)?;
        if !chain_exits_function(body, chain) {
            em.out.push_str("      break;\n");
        }
    }
    let def_chain = &arm_chains[&otherwise];
    if !def_chain.is_empty() {
        em.out.push_str("    default:\n");
        emit_chain(em, def_chain, "      ", switch_arm_flow)?;
        if !chain_exits_function(body, def_chain) {
            em.out.push_str("      break;\n");
        }
    }
    em.out.push_str("  }\n");
    Some(())
}

/// Emits the executable body into `em.out` (structured straight-line / single-branch code for
/// acyclic unwind-free functions, flat `$bb` switch trampoline for loops or unwind cleanup).
pub(super) fn emit_body(em: &mut Emitter<'_>) -> Option<()> {
    if let Some(plan) = plan_acyclic(
        em.input().body,
        em.input().table,
        em.analysis().has_self_loop,
        em.analysis().has_unwind_cleanup,
    ) {
        return emit_acyclic(em, &plan);
    }

    let reachable = &em.analysis().reachable;
    em.out.push_str("  let $bb = 0;\n");
    em.out.push_str("  while (true) {\n");
    em.out.push_str("    switch ($bb) {\n");

    // Emit reachable blocks in ascending BlockId order (BlockId(0) first) for clean, deterministic JS.
    let mut blocks = reachable.clone();
    blocks.sort_unstable();
    for bb in blocks {
        let _ = writeln!(em.out, "      case {}:", bb.0);
        emit_block_contents(em, bb, "        ", CfgFlow::Trampoline)?;
    }

    em.record_ref("Error");
    em.out
        .push_str("      default:\n        throw new Error(\"mires: bad block \" + $bb);\n");
    em.out.push_str("    }\n");
    em.out.push_str("  }\n");
    Some(())
}

fn emit_block_contents(
    em: &mut Emitter<'_>,
    bb: BlockId,
    indent: &str,
    flow: CfgFlow,
) -> Option<()> {
    emit_block_statements(em, bb, indent)?;
    let term_origin = em.input().origins.and_then(|o| o.terminator(bb));
    em.record_origin(term_origin);
    emit_terminator(em, bb, &em.input().body.blocks[bb].terminator, indent, flow)
}

fn emit_jump(em: &mut Emitter<'_>, indent: &str, target: BlockId) {
    let _ = writeln!(em.out, "{indent}$bb = {};", target.0);
    let _ = writeln!(em.out, "{indent}break;");
}

fn emit_cleanup_catch(em: &mut Emitter<'_>, indent: &str, cleanup_bb: BlockId) {
    let is_abort = em.rt(ShimHelper::IsAbort);
    let _ = writeln!(em.out, "{indent}}} catch ($e) {{");
    let _ = writeln!(em.out, "{indent}  if ({is_abort}($e)) {{ throw $e; }}");
    if em.input().track_panic_unwind {
        let unwind_enter = em.rt(ShimHelper::UnwindEnter);
        let _ = writeln!(em.out, "{indent}  {unwind_enter}($e);");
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
    flow: CfgFlow,
) -> Option<()> {
    let table = em.input().table;
    let in_trampoline = flow.in_trampoline();

    match term {
        Terminator::Goto(t)
        | Terminator::FalseEdge { real: t, .. }
        | Terminator::FalseUnwind { real: t, .. } => {
            if in_trampoline {
                emit_jump(em, indent, *t);
            }
            Some(())
        }
        Terminator::Return => {
            if table.is_zst(em.input().body.signature.result) {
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
            let abort_error = em.rt(ShimHelper::AbortError);
            em.record_ref("Error");
            let _ = writeln!(
                em.out,
                "{indent}throw {abort_error}(new Error(\"mires: entered unreachable code\"));"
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
                            IntRepr::BigInt => em.bigint_lits().format_bits(signed, bits, raw)?,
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
            emit_call_terminator(em, bb, call, cleanup_target(term), indent, flow)
        }
        Terminator::Drop {
            place,
            target,
            glue,
            ..
        } => emit_drop_terminator(em, place, *target, glue, cleanup_target(term), indent, flow),
        Terminator::Assert {
            condition,
            expected,
            message,
            target,
            ..
        } => {
            let cleanup_bb = cleanup_target(term);
            if cleanup_bb.is_some() && !in_trampoline {
                return None;
            }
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
            let plan = em.analysis().assert_plans.get(&bb)?.clone();
            let _ = writeln!(em.out, "{op_indent}if ({fail_cond}) {{");
            let inner_indent = format!("{op_indent}  ");
            match plan {
                AssertPlan::Abort(msg) => {
                    let js_abort = em.rt(ShimHelper::JsAbort);
                    let _ = write!(em.out, "{inner_indent}{js_abort}(");
                    write_quoted_host_str(&mut em.out, msg);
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
            } else if in_trampoline {
                emit_jump(em, indent, *target);
            }
            Some(())
        }
        Terminator::UnwindResume | Terminator::UnwindTerminate(TerminateReason::Abi) => {
            if !em.analysis().has_unwind_cleanup {
                return None;
            }
            if em.input().track_panic_unwind {
                let unwind_exit = em.rt(ShimHelper::UnwindExit);
                let _ = writeln!(em.out, "{indent}{unwind_exit}($ex);");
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
    flow: CfgFlow,
) -> Option<()> {
    let table = em.input().table;
    let interns = em.input().interns;
    let in_trampoline = flow.in_trampoline();
    let diverge_return = flow.diverge_return();

    if matches!(call.callee, Callee::Nop) {
        if let Some(target) = call.target {
            if in_trampoline {
                emit_jump(em, indent, target);
            }
        } else if diverge_return {
            let _ = writeln!(em.out, "{indent}return;");
        }
        return Some(());
    }

    if let Some(plan) = em.analysis().bstr_call_plans.get(&bb).cloned() {
        return emit_bstr_call(em, bb, call, &plan, cleanup_bb, indent, flow);
    }

    if let Callee::Intrinsic { name, types, .. } = &call.callee {
        let iname = interns.str(*name)?;
        return emit_intrinsic_call(em, bb, call, iname, types, indent, flow);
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
    if let Some(loc_arg) = em.analysis().call_loc_plans.get(&bb).cloned() {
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
            let resolve_fn = em.rt(ShimHelper::ResolveFnAddr);
            format!("({resolve_fn}({func}))({})", args.join(", "))
        }
        Callee::Runtime { member, .. } => {
            let member_name = interns.str(*member)?;
            if let Some((method, _)) = math_runtime_method(member_name) {
                em.record_ref("Math");
                format!("Math.{method}({})", args.join(", "))
            } else {
                em.record_rt();
                format!("{SHIM_NAMESPACE}.{member_name}({})", args.join(", "))
            }
        }
        Callee::Virtual { slot, .. } => {
            let mut iter = args.into_iter();
            let recv = iter.next()?;
            let r = expr::materialize_if_needed(em, op_indent, recv);
            let raw_dyn_ptr = call
                .arguments
                .first()
                .map(|a| table.peeled(a.ty))
                .and_then(|peeled| table.get(peeled))
                .is_some_and(|desc| {
                    matches!(
                        desc.kind,
                        TypeKind::RawPointer { pointee, .. }
                            if matches!(
                                table.get(table.peeled(pointee)).map(|d| &d.kind),
                                Some(TypeKind::Dynamic { .. })
                            )
                    )
                });
            let mut vargs = Vec::with_capacity(iter.len() + 1);
            let data_expr = PtrMember(&r, PtrProp::Ptr).to_string();
            if raw_dyn_ptr {
                let unref = em.rt(ShimHelper::Unref);
                vargs.push(format!("{unref}({data_expr})"));
            } else {
                vargs.push(data_expr);
            }
            vargs.extend(iter);
            format!(
                "{}[{slot}]({})",
                PtrMember(&r, PtrProp::Meta),
                vargs.join(", ")
            )
        }
        Callee::Nop | Callee::Intrinsic { .. } => return None,
    };

    if let Some(target) = call.target {
        if table.is_zst(call.destination.ty) {
            let _ = writeln!(em.out, "{op_indent}{call_expr};");
        } else {
            expr::emit_write_place(em, op_indent, &call.destination, call_expr)?;
        }
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else if in_trampoline {
            emit_jump(em, indent, target);
        }
    } else {
        let _ = writeln!(em.out, "{op_indent}{call_expr};");
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}return;");
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else if diverge_return {
            let _ = writeln!(em.out, "{indent}return;");
        }
    }
    Some(())
}

fn emit_drop_terminator(
    em: &mut Emitter<'_>,
    place: &mires_object::jir::semantic::Place,
    target: BlockId,
    glue: &DropGlue,
    cleanup_bb: Option<BlockId>,
    indent: &str,
    flow: CfgFlow,
) -> Option<()> {
    let interns = em.input().interns;
    let in_trampoline = flow.in_trampoline();
    if cleanup_bb.is_some() && !in_trampoline {
        return None;
    }
    match glue {
        DropGlue::None => {
            if in_trampoline {
                emit_jump(em, indent, target);
            }
        }
        DropGlue::Direct(direct) => {
            let name = interns.str(direct.link_name)?;
            em.record_ref(name);
            if let Some(cleanup_bb) = cleanup_bb {
                let _ = writeln!(em.out, "{indent}try {{");
                let op_indent = format!("{indent}  ");
                let arg = expr::emit_borrow_place(em, &op_indent, place, true)?;
                let _ = writeln!(em.out, "{op_indent}{name}({arg});");
                let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
                emit_cleanup_catch(em, indent, cleanup_bb);
            } else {
                let arg = expr::emit_borrow_place(em, indent, place, true)?;
                let _ = writeln!(em.out, "{indent}{name}({arg});");
                if in_trampoline {
                    emit_jump(em, indent, target);
                }
            }
        }
        DropGlue::Dynamic => {
            if let Some(cleanup_bb) = cleanup_bb {
                let _ = writeln!(em.out, "{indent}try {{");
                let op_indent = format!("{indent}  ");
                let arg = expr::emit_borrow_place(em, &op_indent, place, true)?;
                let r = expr::materialize_if_needed(em, &op_indent, arg);
                let drop_slot = format!("{}[0]", PtrMember(&r, PtrProp::Meta));
                let _ = writeln!(em.out, "{op_indent}if ({drop_slot} !== null) {{");
                let _ = writeln!(
                    em.out,
                    "{op_indent}  {drop_slot}({});",
                    PtrMember(&r, PtrProp::Ptr)
                );
                let _ = writeln!(em.out, "{op_indent}}}");
                let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
                emit_cleanup_catch(em, indent, cleanup_bb);
            } else {
                let arg = expr::emit_borrow_place(em, indent, place, true)?;
                let r = expr::materialize_if_needed(em, indent, arg);
                let drop_slot = format!("{}[0]", PtrMember(&r, PtrProp::Meta));
                let _ = writeln!(em.out, "{indent}if ({drop_slot} !== null) {{");
                let _ = writeln!(
                    em.out,
                    "{indent}  {drop_slot}({});",
                    PtrMember(&r, PtrProp::Ptr)
                );
                let _ = writeln!(em.out, "{indent}}}");
                if in_trampoline {
                    emit_jump(em, indent, target);
                }
            }
        }
    }
    Some(())
}

fn emit_intrinsic_call(
    em: &mut Emitter<'_>,
    bb: BlockId,
    call: &Call,
    name: &str,
    types: &[TypeId],
    indent: &str,
    flow: CfgFlow,
) -> Option<()> {
    let table = em.input().table;
    let in_trampoline = flow.in_trampoline();
    let diverge_return = flow.diverge_return();
    let cleanup_bb = match call.unwind {
        Unwind::Cleanup(target) => Some(target),
        _ => None,
    };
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

    let val_expr = emit_intrinsic_value(em, bb, call, name, types, op_indent)?;

    if let Some(target) = call.target {
        if let Some(rhs) = val_expr {
            if !table.is_zst(call.destination.ty) {
                expr::emit_write_place(em, op_indent, &call.destination, rhs)?;
            }
        }
        if let Some(cleanup_bb) = cleanup_bb {
            let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
            emit_cleanup_catch(em, indent, cleanup_bb);
        } else if in_trampoline {
            emit_jump(em, indent, target);
        }
    } else if let Some(cleanup_bb) = cleanup_bb {
        let _ = writeln!(em.out, "{op_indent}return;");
        emit_cleanup_catch(em, indent, cleanup_bb);
    } else if diverge_return {
        let _ = writeln!(em.out, "{indent}return;");
    }
    Some(())
}

/// Evaluates an intrinsic's body/expression; outer `Option` fails closed on invalid input, while
/// inner `Option<String>` is `None` for statement-only/void intrinsics.
fn emit_intrinsic_value(
    em: &mut Emitter<'_>,
    bb: BlockId,
    call: &Call,
    name: &str,
    types: &[TypeId],
    op_indent: &str,
) -> Option<Option<String>> {
    let table = em.input().table;
    let binary_op = match name {
        "wrapping_add" | "unchecked_add" => Some(BinaryOp::Add),
        "wrapping_sub" | "unchecked_sub" => Some(BinaryOp::Sub),
        "wrapping_mul" | "unchecked_mul" => Some(BinaryOp::Mul),
        "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
        "unchecked_rem" => Some(BinaryOp::Rem),
        "unchecked_shl" => Some(BinaryOp::ShlUnchecked),
        "unchecked_shr" => Some(BinaryOp::ShrUnchecked),
        "add_with_overflow" => Some(BinaryOp::AddWithOverflow),
        "sub_with_overflow" => Some(BinaryOp::SubWithOverflow),
        "mul_with_overflow" => Some(BinaryOp::MulWithOverflow),
        "three_way_compare" => Some(BinaryOp::Cmp),
        _ => None,
    };
    if let Some(op) = binary_op {
        return Some(Some(expr::emit_binary(
            em,
            op_indent,
            op,
            call.arguments.first()?,
            call.arguments.get(1)?,
            call.destination.ty,
        )?));
    }

    let val_expr: Option<String> = match name {
        "cold_path"
        | "assume"
        | "breakpoint"
        | "prefetch_read_data"
        | "prefetch_write_data"
        | "prefetch_read_instruction"
        | "prefetch_write_instruction" => None,
        "forget" => Some("undefined".to_owned()),
        "abort" | "abort_immediate" => {
            let js_abort = em.rt(ShimHelper::JsAbort);
            let _ = writeln!(
                em.out,
                "{op_indent}{js_abort}(\"mires: `abort` intrinsic\");"
            );
            None
        }
        "unreachable" => {
            let abort_error = em.rt(ShimHelper::AbortError);
            em.record_ref("Error");
            let _ = writeln!(
                em.out,
                "{op_indent}throw {abort_error}(new Error(\"mires: entered unreachable code\"));"
            );
            None
        }
        "assert_inhabited" => {
            let ty = *types.first()?;
            if value::is_uninhabited(table, ty) {
                let js_abort = em.rt(ShimHelper::JsAbort);
                let _ = writeln!(
                    em.out,
                    "{op_indent}{js_abort}(\"attempted to instantiate uninhabited type\");"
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
        "integer_min" | "integer_max" => {
            let lhs = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let rhs = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            let a = em.alloc_temp();
            let b = em.alloc_temp();
            let _ = writeln!(em.out, "{op_indent}{a} = {lhs};");
            let _ = writeln!(em.out, "{op_indent}{b} = {rhs};");
            if name == "integer_min" {
                Some(format!("({a} < {b} ? {a} : {b})"))
            } else {
                Some(format!("({a} < {b} ? {b} : {a})"))
            }
        }
        "disjoint_bitor" => {
            let a0 = call.arguments.first()?;
            let a1 = call.arguments.get(1)?;
            if value::is_bool(table, a0.ty) {
                let l = expr::emit_operand(em, op_indent, a0)?;
                let r = expr::emit_operand(em, op_indent, a1)?;
                Some(format!("(({l}) || ({r}))"))
            } else {
                Some(expr::emit_binary(
                    em,
                    op_indent,
                    BinaryOp::BitOr,
                    a0,
                    a1,
                    call.destination.ty,
                )?)
            }
        }
        "saturating_add" | "saturating_sub" => Some(emit_saturating_int_intrinsic(
            em,
            op_indent,
            name == "saturating_add",
            call.arguments.first()?,
            call.arguments.get(1)?,
        )?),
        "rotate_left" | "rotate_right" => Some(emit_rotate_intrinsic(
            em,
            op_indent,
            name == "rotate_left",
            call.arguments.first()?,
            call.arguments.get(1)?,
        )?),
        "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop" | "bswap" | "bitreverse" => {
            Some(emit_bit_intrinsic(
                em,
                op_indent,
                name,
                call.arguments.first()?,
            )?)
        }
        "ptr_metadata" => {
            let arg = call.arguments.first()?;
            let v = expr::emit_operand(em, op_indent, arg)?;
            Some(expr::emit_ptr_metadata(em, arg.ty, v)?)
        }
        "arith_offset" => {
            let ptr_arg = call.arguments.first()?;
            let cnt_arg = call.arguments.get(1)?;
            let TypeKind::RawPointer { pointee, .. } = table.get(table.peeled(ptr_arg.ty))?.kind
            else {
                return None;
            };
            let size = value::size_of(table, pointee)?;
            let p = expr::emit_operand(em, op_indent, ptr_arg)?;
            let c = expr::emit_operand(em, op_indent, cnt_arg)?;
            if size == 0 {
                if !expr::is_simple_ident(&c) {
                    let _ = writeln!(em.out, "{op_indent}{c};");
                }
                Some(p)
            } else {
                let offset_fn = em.rt(ShimHelper::Offset);
                Some(format!("{offset_fn}({p}, {c}, {size})"))
            }
        }
        "type_name" => {
            let ty = *types.first()?;
            let name_id = table.get(ty)?.name?;
            let text = em.input().interns.str(name_id)?;
            Some(expr::emit_string_literal(em, text))
        }
        "is_val_statically_known" | "ub_checks" | "contract_checks" | "overflow_checks" => {
            Some("false".to_owned())
        }
        "overflow_checks_on" => Some("true".to_owned()),
        "size_of" => {
            let ty = *types.first()?;
            let bytes = value::size_of(table, ty)?;
            let repr = table.int_repr(call.destination.ty);
            Some(format_int_lit(em.bigint_lits(), repr, i128::from(bytes))?)
        }
        "align_of" => {
            let ty = *types.first()?;
            let align = value::align_of(table, ty)?;
            let repr = table.int_repr(call.destination.ty);
            Some(format_int_lit(em.bigint_lits(), repr, i128::from(align))?)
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
            Some(format_int_lit(em.bigint_lits(), repr, count as i128)?)
        }
        "needs_drop" => {
            let ty = *types.first()?;
            let needs = table.get(ty)?.layout.needs_drop();
            Some(if needs { "true" } else { "false" }.to_owned())
        }
        "caller_location" => {
            let loc_arg = em.analysis().call_loc_plans.get(&bb)?.clone();
            Some(emit_loc_arg(em, &loc_arg)?)
        }
        _ => Some(emit_float_intrinsic(
            em,
            op_indent,
            classify_float_intrinsic(name)?,
            &call.arguments,
            call.destination.ty,
        )?),
    };
    Some(val_expr)
}

pub(super) fn emit_loc_arg(em: &mut Emitter<'_>, loc: &LocArg) -> Option<String> {
    match loc {
        LocArg::Forward => Some("$loc".to_owned()),
        LocArg::Site(fact) => emit_caller_location(em, fact),
    }
}

fn emit_caller_location(em: &mut Emitter<'_>, fact: &SourceFact) -> Option<String> {
    let keys = em.analysis().location_keys.as_ref()?;
    let file = em.input().interns.str(fact.file).unwrap_or("");
    let line = fact.line;
    let column = fact.col + 1;

    let mut file_lit = String::new();
    let encoded = crate::lower::bstr::byte_string(file);
    write_quoted_bstr(&mut file_lit, &encoded);
    let file_expr = if keys.file_is_mut_str || em.input().str_repr.is_fat() {
        em.rt_call(ShimHelper::BstrBytes, &file_lit)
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

fn emit_bstr_call(
    em: &mut Emitter<'_>,
    bb: BlockId,
    call: &Call,
    plan: &BstrCallPlan,
    cleanup_bb: Option<BlockId>,
    indent: &str,
    flow: CfgFlow,
) -> Option<()> {
    let table = em.input().table;
    let in_trampoline = flow.in_trampoline();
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

    let dest_ty = call.destination.ty;
    let emit_needle = |em: &mut Emitter<'_>, op: &Operand, pat_is_char: bool| -> Option<String> {
        let raw = expr::emit_operand(em, op_indent, op)?;
        if pat_is_char {
            Some(em.rt_call(ShimHelper::BstrChar, &raw))
        } else {
            Some(raw)
        }
    };
    let val_expr = match plan {
        BstrCallPlan::Len => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            format!("({s}).length")
        }
        BstrCallPlan::ByteAt => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let idx = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            format!("({s}).charCodeAt({idx})")
        }
        BstrCallPlan::SliceUnchecked => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let start = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            let end = expr::emit_operand(em, op_indent, call.arguments.get(2)?)?;
            format!("({s}).slice({start}, {end})")
        }
        BstrCallPlan::Eq => {
            let a = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let b = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            format!("(({a}) === ({b}))")
        }
        BstrCallPlan::Helper1(helper) => {
            let a = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            em.rt_call(*helper, &a)
        }
        BstrCallPlan::Helper2(helper) => {
            let a = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let b = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            let fn_name = em.rt(*helper);
            format!("{fn_name}({a}, {b})")
        }
        BstrCallPlan::SearchBool {
            method,
            pat_is_char,
        } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let needle = emit_needle(em, call.arguments.get(1)?, *pat_is_char)?;
            format!("{s}.{method}({needle})")
        }
        BstrCallPlan::Find {
            method,
            pat_is_char,
            option,
        } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let needle = emit_needle(em, call.arguments.get(1)?, *pat_is_char)?;
            let at = em.alloc_temp();
            let _ = writeln!(em.out, "{op_indent}{at} = {s}.{method}({needle});");
            let none = expr::emit_enum_value(em, dest_ty, option.none_idx, Vec::new())?;
            let some = expr::emit_enum_value(
                em,
                dest_ty,
                option.some_idx,
                vec![(option.some_field_key.clone(), at.clone())],
            )?;
            format!("({at} < 0 ? {none} : {some})")
        }
        BstrCallPlan::Cmp => {
            let a = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let b = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            expr::emit_ordering_cmp(em, op_indent, a, b, dest_ty)?
        }
        BstrCallPlan::PartialCmp {
            option,
            ordering_ty,
        } => {
            let a = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let b = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            let cmp = expr::emit_ordering_cmp(em, op_indent, a, b, *ordering_ty)?;
            expr::emit_enum_value(
                em,
                dest_ty,
                option.some_idx,
                vec![(option.some_field_key.clone(), cmp)],
            )?
        }
        BstrCallPlan::Strip {
            is_prefix,
            pat_is_char,
            option,
        } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let needle = emit_needle(em, call.arguments.get(1)?, *pat_is_char)?;
            let needle = expr::materialize_if_needed(em, op_indent, needle);
            let (cond, rest) = if *is_prefix {
                (
                    format!("{s}.startsWith({needle})"),
                    format!("{s}.slice({needle}.length)"),
                )
            } else {
                (
                    format!("{s}.endsWith({needle})"),
                    format!("{s}.slice(0, {s}.length - {needle}.length)"),
                )
            };
            let none = expr::emit_enum_value(em, dest_ty, option.none_idx, Vec::new())?;
            let some = expr::emit_enum_value(
                em,
                dest_ty,
                option.some_idx,
                vec![(option.some_field_key.clone(), rest)],
            )?;
            format!("({cond} ? {some} : {none})")
        }
        BstrCallPlan::SplitOnce {
            method,
            pat_is_char,
            option,
        } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let needle = emit_needle(em, call.arguments.get(1)?, *pat_is_char)?;
            let needle = expr::materialize_if_needed(em, op_indent, needle);
            let idx = em.alloc_temp();
            let _ = writeln!(em.out, "{op_indent}{idx} = {s}.{method}({needle});");
            let pair = format!("[{s}.slice(0, {idx}), {s}.slice({idx} + {needle}.length)]");
            let none = expr::emit_enum_value(em, dest_ty, option.none_idx, Vec::new())?;
            let some = expr::emit_enum_value(
                em,
                dest_ty,
                option.some_idx,
                vec![(option.some_field_key.clone(), pair)],
            )?;
            format!("({idx} < 0 ? {none} : {some})")
        }
        BstrCallPlan::Get { range, option } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let range_val = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            if *range == StrRangeKind::Full {
                expr::emit_enum_value(
                    em,
                    dest_ty,
                    option.some_idx,
                    vec![(option.some_field_key.clone(), s)],
                )?
            } else {
                let r = expr::materialize_if_needed(em, op_indent, range_val);
                let got = match range {
                    StrRangeKind::Full => unreachable!(),
                    StrRangeKind::Bounds => {
                        let f = em.rt(ShimHelper::BstrGet);
                        format!("{f}({s}, {r}.start, {r}.end)")
                    }
                    StrRangeKind::From => {
                        let f = em.rt(ShimHelper::BstrGetFrom);
                        format!("{f}({s}, {r}.start)")
                    }
                    StrRangeKind::To => {
                        let f = em.rt(ShimHelper::BstrGetTo);
                        format!("{f}({s}, {r}.end)")
                    }
                };
                let at = em.alloc_temp();
                let _ = writeln!(em.out, "{op_indent}{at} = {got};");
                let none = expr::emit_enum_value(em, dest_ty, option.none_idx, Vec::new())?;
                let some = expr::emit_enum_value(
                    em,
                    dest_ty,
                    option.some_idx,
                    vec![(option.some_field_key.clone(), at.clone())],
                )?;
                format!("({at} === undefined ? {none} : {some})")
            }
        }
        BstrCallPlan::Index { range } => {
            let s = expr::emit_operand(em, op_indent, call.arguments.first()?)?;
            let s = expr::materialize_if_needed(em, op_indent, s);
            let range_val = expr::emit_operand(em, op_indent, call.arguments.get(1)?)?;
            if *range == StrRangeKind::Full {
                s
            } else {
                let r = expr::materialize_if_needed(em, op_indent, range_val);
                let Callee::Direct(direct) = &call.callee else {
                    return None;
                };
                let name = em.input().interns.str(direct.link_name)?;
                em.record_ref(name);
                let mut orig_args = vec![s.clone(), r.clone()];
                if let Some(loc_arg) = em.analysis().call_loc_plans.get(&bb).cloned() {
                    orig_args.push(emit_loc_arg(em, &loc_arg)?);
                }
                let fallback = format!("() => {name}({})", orig_args.join(", "));
                match range {
                    StrRangeKind::Full => unreachable!(),
                    StrRangeKind::Bounds => {
                        let f = em.rt(ShimHelper::BstrSub);
                        format!("{f}({s}, {r}.start, {r}.end, {fallback})")
                    }
                    StrRangeKind::From => {
                        let f = em.rt(ShimHelper::BstrSubFrom);
                        format!("{f}({s}, {r}.start, {fallback})")
                    }
                    StrRangeKind::To => {
                        let f = em.rt(ShimHelper::BstrSubTo);
                        format!("{f}({s}, {r}.end, {fallback})")
                    }
                }
            }
        }
    };

    let target = call.target?;
    if table.is_zst(dest_ty) {
        let _ = writeln!(em.out, "{op_indent}{val_expr};");
    } else {
        expr::emit_write_place(em, op_indent, &call.destination, val_expr)?;
    }
    if let Some(cleanup_bb) = cleanup_bb {
        let _ = writeln!(em.out, "{op_indent}$bb = {};", target.0);
        emit_cleanup_catch(em, indent, cleanup_bb);
    } else if in_trampoline {
        emit_jump(em, indent, target);
    }
    Some(())
}

fn emit_saturating_int_intrinsic(
    em: &mut Emitter<'_>,
    indent: &str,
    add: bool,
    lhs_op: &Operand,
    rhs_op: &Operand,
) -> Option<String> {
    let table = em.input().table;
    let (signed, bits) = table.int_info(lhs_op.ty)?;
    let repr = table.int_repr(lhs_op.ty);
    let l = expr::emit_operand(em, indent, lhs_op)?;
    let r = expr::emit_operand(em, indent, rhs_op)?;
    let op = if add { "+" } else { "-" };
    let sum = em.alloc_temp();
    let _ = writeln!(em.out, "{indent}{sum} = ({l}) {op} ({r});");
    let (min_lit, max_lit) = if signed {
        let (min_val, max_val): (i128, i128) = if bits == 128 {
            (i128::MIN, i128::MAX)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        };
        (
            format_int_lit(em.bigint_lits(), repr, min_val)?,
            format_int_lit(em.bigint_lits(), repr, max_val)?,
        )
    } else if bits == 128 {
        (
            format_int_lit(em.bigint_lits(), repr, 0)?,
            em.bigint_lits().format_bits(false, 128, u128::MAX)?,
        )
    } else {
        (
            format_int_lit(em.bigint_lits(), repr, 0)?,
            format_int_lit(em.bigint_lits(), repr, (1i128 << bits) - 1)?,
        )
    };
    Some(format!(
        "({sum} > {max_lit} ? {max_lit} : {sum} < {min_lit} ? {min_lit} : {sum})"
    ))
}

fn emit_rotate_intrinsic(
    em: &mut Emitter<'_>,
    indent: &str,
    left: bool,
    val_op: &Operand,
    amt_op: &Operand,
) -> Option<String> {
    let table = em.input().table;
    let (signed, bits) = table.int_info(val_op.ty)?;
    let repr = table.int_repr(val_op.ty);
    let raw_v = expr::emit_operand(em, indent, val_op)?;
    let raw_k = expr::emit_operand(em, indent, amt_op)?;
    match repr {
        IntRepr::Number => {
            let v = if bits == 32 {
                expr::materialize_if_needed(em, indent, raw_v)
            } else {
                let t = em.alloc_temp();
                let mask = (1u64 << bits) - 1;
                let _ = writeln!(em.out, "{indent}{t} = ({raw_v}) & {mask};");
                t
            };
            let k = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{k} = ({raw_k}) & {};", bits - 1);
            let raw = if left {
                format!("(({v} << {k}) | ({v} >>> ({bits} - {k})))")
            } else {
                format!("(({v} << ({bits} - {k})) | ({v} >>> {k}))")
            };
            Some(expr::mask_expr(em, IntRepr::Number, signed, bits, raw))
        }
        IntRepr::BigInt => {
            em.record_ref("BigInt");
            let v = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{v} = BigInt.asUintN({bits}, {raw_v});");
            let k = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{k} = BigInt(({raw_k}) & {});", bits - 1);
            let width_lit = em.bigint_lits().format_signed(i128::from(bits))?;
            let raw = if left {
                format!("(({v} << {k}) | ({v} >> ({width_lit} - {k})))")
            } else {
                format!("(({v} << ({width_lit} - {k})) | ({v} >> {k}))")
            };
            Some(expr::mask_expr(em, IntRepr::BigInt, signed, bits, raw))
        }
    }
}

fn emit_bit_intrinsic(
    em: &mut Emitter<'_>,
    indent: &str,
    name: &str,
    arg: &Operand,
) -> Option<String> {
    let table = em.input().table;
    let (signed, bits) = table.int_info(arg.ty)?;
    if table.int_repr(arg.ty) != IntRepr::Number {
        return None;
    }
    let raw = expr::emit_operand(em, indent, arg)?;
    if name == "bswap" && bits == 8 {
        return Some(raw);
    }
    let val_expr = if bits == 32 {
        raw
    } else {
        let mask = (1u64 << bits) - 1;
        format!("(({raw}) & {mask})")
    };
    match name {
        "ctlz" | "ctlz_nonzero" => {
            em.record_ref("Math");
            if bits == 32 {
                Some(format!("Math.clz32({val_expr})"))
            } else {
                Some(format!("(Math.clz32({val_expr}) - {})", 32 - bits))
            }
        }
        "cttz" | "cttz_nonzero" => {
            em.record_ref("Math");
            let v = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{v} = {val_expr};");
            Some(format!(
                "({v} === 0 ? {bits} : (31 - Math.clz32({v} & -{v})))"
            ))
        }
        "ctpop" => {
            em.record_ref("Math");
            let v = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{v} = {val_expr};");
            let _ = writeln!(em.out, "{indent}{v} = {v} - (({v} >>> 1) & 1431655765);");
            let _ = writeln!(
                em.out,
                "{indent}{v} = ({v} & 858993459) + (({v} >>> 2) & 858993459);"
            );
            let _ = writeln!(em.out, "{indent}{v} = ({v} + ({v} >>> 4)) & 252645135;");
            Some(format!("(Math.imul({v}, 16843009) >>> 24)"))
        }
        "bswap" => {
            let v = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{v} = {val_expr};");
            let swapped = if bits == 16 {
                format!("(({v} >>> 8) | ({v} << 8))")
            } else {
                format!(
                    "((({v} >>> 24) | (({v} >>> 8) & 65280)) | ((({v} << 8) & 16711680) | ({v} << 24)))"
                )
            };
            Some(expr::mask_expr(em, IntRepr::Number, signed, bits, swapped))
        }
        "bitreverse" => {
            let v = em.alloc_temp();
            let _ = writeln!(em.out, "{indent}{v} = {val_expr};");
            let _ = writeln!(
                em.out,
                "{indent}{v} = (({v} >>> 1) & 1431655765) | (({v} & 1431655765) << 1);"
            );
            let _ = writeln!(
                em.out,
                "{indent}{v} = (({v} >>> 2) & 858993459) | (({v} & 858993459) << 2);"
            );
            let _ = writeln!(
                em.out,
                "{indent}{v} = (({v} >>> 4) & 252645135) | (({v} & 252645135) << 4);"
            );
            let _ = writeln!(
                em.out,
                "{indent}{v} = (({v} >>> 8) & 16711935) | (({v} & 16711935) << 8);"
            );
            let _ = writeln!(em.out, "{indent}{v} = ({v} >>> 16) | ({v} << 16);");
            let rev = if bits == 32 {
                v
            } else {
                format!("({v} >>> {})", 32 - bits)
            };
            Some(expr::mask_expr(em, IntRepr::Number, signed, bits, rev))
        }
        _ => None,
    }
}

fn emit_float_intrinsic(
    em: &mut Emitter<'_>,
    indent: &str,
    fl: FloatIntrinsic,
    args: &[Operand],
    dest_ty: TypeId,
) -> Option<String> {
    match fl {
        FloatIntrinsic::UnaryMath { method, exact, .. } => {
            let x = expr::emit_operand(em, indent, args.first()?)?;
            em.record_ref("Math");
            let raw = format!("Math.{method}({x})");
            Some(if exact {
                raw
            } else {
                expr::float_round(em, dest_ty, raw)
            })
        }
        FloatIntrinsic::Exp2 { .. } => {
            let x = expr::emit_operand(em, indent, args.first()?)?;
            em.record_ref("Math");
            Some(expr::float_round(em, dest_ty, format!("Math.pow(2, {x})")))
        }
        FloatIntrinsic::Round { .. } => {
            let x = expr::emit_operand(em, indent, args.first()?)?;
            let xv = expr::materialize_if_needed(em, indent, x);
            em.record_ref("Math");
            Some(format!(
                "({xv} < 0 ? -Math.round(-{xv}) : Math.round({xv}))"
            ))
        }
        FloatIntrinsic::BinaryMath { method, .. } => {
            let a = expr::emit_operand(em, indent, args.first()?)?;
            let b = expr::emit_operand(em, indent, args.get(1)?)?;
            em.record_ref("Math");
            Some(format!("Math.{method}({a}, {b})"))
        }
        FloatIntrinsic::MinMaxNumberNsz { is_min, .. } => {
            let x = expr::emit_operand(em, indent, args.first()?)?;
            let y = expr::emit_operand(em, indent, args.get(1)?)?;
            let xv = expr::materialize_if_needed(em, indent, x);
            let yv = expr::materialize_if_needed(em, indent, y);
            let cmp = if is_min { "<=" } else { ">=" };
            Some(format!(
                "(({xv} !== {xv} || {yv} {cmp} {xv}) ? {yv} : {xv})"
            ))
        }
        FloatIntrinsic::Fma { bits } => {
            let a = expr::emit_operand(em, indent, args.first()?)?;
            let b = expr::emit_operand(em, indent, args.get(1)?)?;
            let c = expr::emit_operand(em, indent, args.get(2)?)?;
            let helper = if bits == 32 {
                ShimHelper::Fmaf32
            } else {
                ShimHelper::Fmaf64
            };
            let f = em.rt(helper);
            Some(format!("{f}({a}, {b}, {c})"))
        }
        FloatIntrinsic::FastBinOp(op) => {
            let a = expr::emit_operand(em, indent, args.first()?)?;
            let b = expr::emit_operand(em, indent, args.get(1)?)?;
            Some(expr::float_round(
                em,
                dest_ty,
                format!("(({a}) {op} ({b}))"),
            ))
        }
    }
}
