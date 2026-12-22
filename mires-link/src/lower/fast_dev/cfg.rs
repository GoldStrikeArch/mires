//! Control-flow reachability and flat CFG emission for direct JIR-S → JavaScript `dev` lowering.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use mires_object::jir::origin::SourceFact;
use mires_object::jir::semantic::{
    AssertMessage, BlockId, Call, Callee, DropGlue, FnBody, LocalId, Operand, TerminateReason,
    Terminator, Unwind,
};
use mires_object::jir::types::{AdtKind, IntRepr, TypeId, TypeKind, TypeTable};

use crate::link::SHIM_NAMESPACE;
use crate::lower::js::value;
use crate::ptr::PtrProp;
use crate::rt_helper::ShimHelper;

use super::{
    expr, format_int_lit, write_prop_key, write_quoted_bstr, write_quoted_host_str, AssertPlan,
    Emitter, LocArg, PtrMember,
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
    let interns = em.input().interns;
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
        } => {
            let cleanup_bb = cleanup_target(term);
            if cleanup_bb.is_some() && !in_trampoline {
                return None;
            }
            match glue {
                DropGlue::None => {
                    if in_trampoline {
                        emit_jump(em, indent, *target);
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
                            emit_jump(em, indent, *target);
                        }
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
            let resolve_addr = em.rt(ShimHelper::ResolveAddr);
            format!("({resolve_addr}({func}, 1))({})", args.join(", "))
        }
        Callee::Runtime { member, .. } => {
            let member_name = interns.str(*member)?;
            em.record_rt();
            format!("{SHIM_NAMESPACE}.{member_name}({})", args.join(", "))
        }
        Callee::Virtual { slot, .. } => {
            let mut iter = args.into_iter();
            let recv = iter.next()?;
            let r = expr::materialize_if_needed(em, op_indent, recv);
            let mut vargs = Vec::with_capacity(iter.len() + 1);
            vargs.push(PtrMember(&r, PtrProp::Ptr).to_string());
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

    let val_expr: Option<String> = match name {
        "cold_path"
        | "assume"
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
        _ => return None,
    };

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
