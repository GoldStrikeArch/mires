//! Dead-feature elision planning, capability-flag folding, and dead-branch pruning.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jslex::{self, TokenKind};

use crate::runtime_shim::ShimIndex;

use super::mangle::{
    apply_span_edits, collect_mangle_tokens, find_matching_delim, scan_non_trivia_tokens,
    DelimDepth, MangleTok,
};
use super::{BoxSymMode, TableKeepRule, ELIDABLE_TABLES, TAIL_REF_BOXES_READERS};

#[derive(Clone, Copy)]
pub(super) enum ElidedMember {
    Null,
    Bool(bool),
    BlockFn {
        params: &'static str,
        body: &'static str,
    },
    ExprFn {
        params: &'static str,
        expr: &'static str,
        paren_in_arrow: bool,
    },
}

impl ElidedMember {
    pub(super) fn to_global_stmt(self, name: &str) -> String {
        match self {
            Self::Null => format!("globalThis.__rt.{name} = null;"),
            Self::Bool(value) => format!("globalThis.__rt.{name} = {value};"),
            Self::BlockFn { params, body } => {
                format!("globalThis.__rt.{name} = {params} => {{ {body} }};")
            }
            Self::ExprFn {
                params,
                expr,
                paren_in_arrow,
            } => {
                if paren_in_arrow {
                    format!("globalThis.__rt.{name} = {params} => ({expr});")
                } else {
                    format!("globalThis.__rt.{name} = {params} => {expr};")
                }
            }
        }
    }

    pub(super) fn to_lexical_stmt(self, name: &str) -> String {
        match self {
            Self::Null => format!("const $rt_{name} = null;"),
            Self::Bool(value) => format!("const $rt_{name} = {value};"),
            Self::BlockFn { params, body } => format!("function $rt_{name}{params} {{ {body} }}"),
            Self::ExprFn { params, expr, .. } => {
                format!("function $rt_{name}{params} {{ return {expr}; }}")
            }
        }
    }
}

#[derive(Clone, Copy)]
enum SpecializationGuard {
    TailRefBoxes,
    Rc,
    Blocks,
    Boxes,
}

pub(super) struct ElidedSpecialization {
    pub(super) member: &'static str,
    guard: SpecializationGuard,
    replacement: ElidedMember,
}

pub(super) const ELIDED_SPECIALIZATIONS: &[ElidedSpecialization] = &[
    ElidedSpecialization {
        member: "tail_ref",
        guard: SpecializationGuard::TailRefBoxes,
        replacement: ElidedMember::BlockFn {
            params: "(p)",
            body: "const slot = p.$p; if (slot === null || typeof slot !== \"object\") return { $p: slot, $m: p.$m }; let record = slot.$b[slot.$o]; if (record === undefined) { record = {}; slot.$b[slot.$o] = record; } return { $p: record, $m: p.$m };",
        },
    },
    ElidedSpecialization {
        member: "tail_slice",
        guard: SpecializationGuard::Rc,
        replacement: ElidedMember::ExprFn {
            params: "(record, key, len)",
            expr: "{ $b: record !== null && typeof record === \"object\" ? record[key] : record, $o: 0, $l: len }",
            paren_in_arrow: true,
        },
    },
    ElidedSpecialization {
        member: "tail_slice_raw",
        guard: SpecializationGuard::Rc,
        replacement: ElidedMember::BlockFn {
            params: "(p, key)",
            body: "const s = p.$p, r = s !== null && typeof s === \"object\" ? s.$b[s.$o] : s; return { $b: r !== null && typeof r === \"object\" ? r[key] : r, $o: 0, $l: p.$m };",
        },
    },
    ElidedSpecialization {
        member: "_blk_get",
        guard: SpecializationGuard::Blocks,
        replacement: ElidedMember::ExprFn {
            params: "()",
            expr: "undefined",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: "_heap_block",
        guard: SpecializationGuard::Blocks,
        replacement: ElidedMember::ExprFn {
            params: "()",
            expr: "undefined",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: "sync_boxes",
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::BlockFn {
            params: "()",
            body: "",
        },
    },
    ElidedSpecialization {
        member: "t_box_new_tracked",
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(x)",
            expr: "{ $b: [x], $o: 0 }",
            paren_in_arrow: true,
        },
    },
    ElidedSpecialization {
        member: "_track_elem",
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(buf, idx)",
            expr: "buf[idx]",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: "_track_field",
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(obj, key)",
            expr: "typeof key === \"string\" && !Object.prototype.hasOwnProperty.call(obj, key) ? undefined : obj[key]",
            paren_in_arrow: false,
        },
    },
];

pub(super) struct ElisionPlan {
    elide_rc: bool,
    elide_tail_ref_boxes: bool,
    elide_boxes: bool,
    elide_blocks: bool,
    box_sym_mode: BoxSymMode,
    has_w: bool,
    null_flags: BTreeSet<&'static str>,
    null_replacements: BTreeSet<&'static str>,
    bool_knobs: BTreeMap<&'static str, bool>,
}

impl ElisionPlan {
    pub(super) fn from_needed(
        direct: &BTreeSet<String>,
        needed: &BTreeSet<String>,
        options: super::RuntimeBundleOptions,
    ) -> Self {
        let box_sym_mode = options.box_sym_mode;
        let has = |name: &str| needed.contains(name);
        let has_direct = |name: &str| direct.contains(name);
        let elide_rc = !has("retype_rc");
        let elide_tail_ref_boxes = !TAIL_REF_BOXES_READERS.iter().any(|name| has(name));

        let mut elide_blocks = true;
        let mut elide_boxes = true;
        let mut null_flags = BTreeSet::new();
        let mut null_replacements = BTreeSet::new();

        for table in ELIDABLE_TABLES {
            let kept = match table.rule {
                TableKeepRule::AnyPresent => table.kept_by.iter().any(|name| has(name)),
                TableKeepRule::DirectPresent => table.kept_by.iter().any(|name| has_direct(name)),
                TableKeepRule::BlocksAndAnyPresent => {
                    !elide_blocks && table.kept_by.iter().any(|name| has(name))
                }
                TableKeepRule::BoxesTable => {
                    table.kept_by.iter().any(|name| has(name))
                        || ((has("tail_ref")
                            || has("_track_elem")
                            || has("_track_field")
                            || has("array_ref")
                            || has("t_box_new_tracked")
                            || has("t_box_new_blk_tracked"))
                            && !elide_tail_ref_boxes)
                        || (has("tail_slice") && !elide_rc)
                }
            };
            let elided = !kept;
            if table.table_member == "_blocks" {
                elide_blocks = elided;
            } else if table.table_member == "_boxes" {
                elide_boxes = elided;
            }
            if elided {
                null_flags.insert(table.table_member);
                if table.replace_with_null {
                    null_replacements.insert(table.table_member);
                }
            }
        }

        let has_w = !options.elide_window_slots || has("pod_window_slot");
        let bv_has_slice =
            has("slice_from_parts") || has("js_getrandom_bytes") || has("js_rofs_take");
        let bv_has_thin = has("thin");
        let bv_has_sk = has("scale_scalar")
            || has("unscale_scalar")
            || has("pod_byte_view")
            || (has("erase") && (bv_has_slice || bv_has_thin));
        let mut bool_knobs = BTreeMap::new();
        bool_knobs.insert("_fast_sym", matches!(box_sym_mode, BoxSymMode::FastDirect));
        bool_knobs.insert("_has_w", has_w);
        bool_knobs.insert("_bv_has_sk", bv_has_sk);
        bool_knobs.insert("_bv_has_scale", has("scale"));
        bool_knobs.insert("_bv_has_fb", bv_has_sk && has("_extract_field_back"));
        bool_knobs.insert("_bv_has_slice", bv_has_slice);
        bool_knobs.insert("_bv_has_bsr", has("byte_slice_ref"));
        bool_knobs.insert("_bv_has_copy", has("_copy_slow"));
        bool_knobs.insert("_bv_has_wb", has("write_bytes"));
        bool_knobs.insert("_bv_has_bytes", has("_bytes"));
        bool_knobs.insert(
            "_bv_has_raw_buf",
            has("read_array")
                || has("array_ref")
                || has("write_array")
                || has("chunk_slice")
                || has("write_bytes"),
        );
        let bv_has_sign = !options.elide_signed_byte_views
            || has_direct("byte_sign")
            || has("pod_byte_view")
            || has("pod_unbyte_view")
            || has("pod_byte_array_view")
            || has("pod_byte_elem_view");
        bool_knobs.insert("_bv_has_us", has("unscale_scalar"));
        bool_knobs.insert("_bv_has_thin", bv_has_thin);
        bool_knobs.insert("_bv_has_sign", bv_has_sign);

        Self {
            elide_rc,
            elide_tail_ref_boxes,
            elide_boxes,
            elide_blocks,
            box_sym_mode,
            has_w,
            null_flags,
            null_replacements,
            bool_knobs,
        }
    }

    fn guard_active(&self, guard: SpecializationGuard) -> bool {
        match guard {
            SpecializationGuard::TailRefBoxes => self.elide_tail_ref_boxes,
            SpecializationGuard::Rc => self.elide_rc,
            SpecializationGuard::Blocks => self.elide_blocks,
            SpecializationGuard::Boxes => self.elide_boxes,
        }
    }

    /// Canonical dead-feature replacement lookup shared by pruning (`prepare_member_stmt`) and
    /// lexical rendering (`render_lexical_shim`).
    pub(super) fn replacement(&self, name: &str) -> Option<ElidedMember> {
        if name == "_fast_sym" && self.box_sym_mode == BoxSymMode::FastDirect {
            return Some(ElidedMember::Bool(true));
        }
        if name == "_has_w" && !self.has_w {
            return Some(ElidedMember::Bool(false));
        }
        if name.starts_with("_bv_has_") {
            return self.bool_knobs.get(name).copied().map(ElidedMember::Bool);
        }
        if self.null_replacements.contains(name) {
            return Some(ElidedMember::Null);
        }
        ELIDED_SPECIALIZATIONS
            .iter()
            .find(|spec| spec.member == name && self.guard_active(spec.guard))
            .map(|spec| spec.replacement)
    }
}

pub(super) fn prepare_member_stmt(
    index: &ShimIndex,
    name: &str,
    plan: &ElisionPlan,
    false_flags: &BTreeSet<String>,
    prune_branches: bool,
) -> String {
    if let Some(elided) = plan.replacement(name) {
        return elided.to_global_stmt(name);
    }
    let mut stmt = index.members[name].clone();
    if plan.elide_boxes && name == "_put" {
        stmt = strip_put_boxes_block(&stmt);
    }
    if prune_branches
        && (!plan.null_flags.is_empty() || !false_flags.is_empty() || !plan.bool_knobs.is_empty())
    {
        stmt = prune_elided_branches_with_knobs(
            &stmt,
            &plan.null_flags,
            false_flags,
            &plan.bool_knobs,
        );
    } else if !false_flags.is_empty() {
        stmt = prune_elided_branches(&stmt, &BTreeSet::new(), false_flags);
    }
    if !false_flags.is_empty() {
        stmt = rewrite_false_flag_decls_to_const(&stmt, false_flags);
    }
    stmt
}

pub(super) fn reachable_after_pruning(
    index: &ShimIndex,
    direct: &BTreeSet<String>,
    pruned_stmts: &BTreeMap<String, String>,
) -> BTreeSet<String> {
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: Vec<String> = Vec::new();
    for name in direct {
        if pruned_stmts.contains_key(name) && visited.insert(name.clone()) {
            queue.push(name.clone());
        }
    }
    while let Some(cur) = queue.pop() {
        let Some(stmt) = pruned_stmts.get(&cur) else {
            continue;
        };
        for dep in index.statement_dependencies(stmt) {
            if dep != cur && pruned_stmts.contains_key(&dep) && visited.insert(dep.clone()) {
                queue.push(dep);
            }
        }
    }
    visited
}

/// Collects top-level `let _has_* = false;` (or already-folded `const _has_* = false;`) capability
/// flags that are never reassigned, updated, or shadowed anywhere in `sources`.
pub(super) fn collect_dead_false_flags<'a>(
    sources: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<String> {
    let srcs: Vec<&'a str> = sources
        .into_iter()
        .filter(|src| src.contains("_has_"))
        .collect();
    if srcs.is_empty() {
        return BTreeSet::new();
    }

    let tokenized: Vec<(&'a str, Vec<MangleTok>)> = srcs
        .into_iter()
        .map(|src| (src, collect_mangle_tokens(src)))
        .collect();

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    for (src, tokens) in &tokenized {
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.brace_depth != 0
                || tok.enclosing_delim.is_some()
                || tok.token.kind != TokenKind::Ident
                || !matches!(tok.token.text(src), "let" | "const")
            {
                continue;
            }
            if is_false_flag_decl_at(src, tokens, idx) {
                candidates.insert(tokens[idx + 1].token.text(src).to_owned());
            }
        }
    }
    if candidates.is_empty() {
        return candidates;
    }

    let mut live: BTreeSet<String> = BTreeSet::new();
    for (src, tokens) in &tokenized {
        for (idx, tok) in tokens.iter().enumerate() {
            if tok.token.kind != TokenKind::Ident {
                continue;
            }
            let word = tok.token.text(src);
            if !candidates.contains(word) {
                continue;
            }
            let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(src));
            if matches!(prev, Some("." | "?.")) {
                continue;
            }
            if idx > 0
                && tokens[idx - 1].brace_depth == 0
                && tokens[idx - 1].enclosing_delim.is_none()
                && matches!(prev, Some("let" | "const"))
                && is_false_flag_decl_at(src, tokens, idx - 1)
            {
                continue;
            }
            let is_shadow = matches!(prev, Some("let" | "const" | "var" | "function"));
            let prev_is_update = matches!(prev, Some("++" | "--"));
            let next_is_assign = tokens.get(idx + 1).is_some_and(|n| {
                n.token.kind == TokenKind::Punct && is_assign_or_update_punct(n.token.text(src))
            });
            if is_shadow || prev_is_update || next_is_assign {
                live.insert(word.to_owned());
            }
        }
    }
    for flag in live {
        candidates.remove(&flag);
    }
    candidates
}

fn is_false_flag_decl_at(source: &str, tokens: &[MangleTok], kw_idx: usize) -> bool {
    kw_idx + 4 < tokens.len()
        && tokens[kw_idx + 1].token.kind == TokenKind::Ident
        && tokens[kw_idx + 1].token.text(source).starts_with("_has_")
        && tokens[kw_idx + 2].token.kind == TokenKind::Punct
        && tokens[kw_idx + 2].token.text(source) == "="
        && tokens[kw_idx + 3].token.kind == TokenKind::Ident
        && tokens[kw_idx + 3].token.text(source) == "false"
        && tokens[kw_idx + 4].token.kind == TokenKind::Punct
        && tokens[kw_idx + 4].token.text(source) == ";"
}

/// Rewrites top-level `let <flag> = false;` declarations for dead capability flags to
/// `const <flag> = false;`.
pub(super) fn rewrite_false_flag_decls_to_const(
    source: &str,
    false_flags: &BTreeSet<String>,
) -> String {
    if false_flags.is_empty() || !source.contains("_has_") {
        return source.to_owned();
    }
    let tokens = collect_mangle_tokens(source);
    let mut edits: Vec<(usize, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.brace_depth == 0
            && tok.enclosing_delim.is_none()
            && tok.token.kind == TokenKind::Ident
            && tok.token.text(source) == "let"
            && is_false_flag_decl_at(source, &tokens, idx)
            && false_flags.contains(tokens[idx + 1].token.text(source))
        {
            edits.push((tok.token.start, tok.token.end));
        }
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits.into_iter().map(|(s, e)| (s, e, "const")))
}

/// Rewrites every top-level (`brace_depth == 0`, outside parenthesized `for (...)` headers)
/// `let` declaration in a lexical shim body to `var` so zero top-level lexical TDZ checks remain.
pub(super) fn rewrite_top_level_let_to_var(source: &str) -> String {
    if !source.contains("let") {
        return source.to_owned();
    }
    let tokens = collect_mangle_tokens(source);
    let mut edits: Vec<(usize, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.brace_depth != 0
            || tok.enclosing_delim.is_some()
            || tok.token.kind != TokenKind::Ident
            || tok.token.text(source) != "let"
        {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| tokens[i].token.text(source));
        if matches!(
            prev,
            Some("." | "?." | "=" | "(" | "," | ":" | "?" | "return" | "throw")
        ) {
            continue;
        }
        let next_is_binding = tokens.get(idx + 1).is_some_and(|n| {
            n.token.kind == TokenKind::Ident
                || (n.token.kind == TokenKind::Punct && matches!(n.token.text(source), "[" | "{"))
        });
        if next_is_binding {
            edits.push((tok.token.start, tok.token.end));
        }
    }
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits.into_iter().map(|(s, e)| (s, e, "var")))
}

/// Prunes statically dead branches and expressions for runtime feature tables that are provably
/// `null` (`elided`) and capability flags that are provably `false` (`false_flags`).
pub(super) fn prune_elided_branches(
    stmt: &str,
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
) -> String {
    prune_elided_branches_with_knobs(stmt, elided, false_flags, &BTreeMap::new())
}

/// Like [`prune_elided_branches`], also folding compile-time boolean runtime knobs (`bool_knobs`,
/// e.g. `globalThis.__rt._fast_sym`).
pub(super) fn prune_elided_branches_with_knobs(
    stmt: &str,
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> String {
    let mut cur = stmt.to_owned();
    for _ in 0..16 {
        let tokens = scan_non_trivia_tokens(&cur);
        let edits = collect_pruned_branch_edits(&cur, &tokens, elided, false_flags, bool_knobs);
        if edits.is_empty() {
            break;
        }
        cur = apply_span_edits(&cur, edits);
    }
    cur
}

#[derive(Clone, Copy)]
struct PruneFacts<'a> {
    elided: &'a BTreeSet<&'a str>,
    false_flags: &'a BTreeSet<String>,
    bool_knobs: &'a BTreeMap<&'a str, bool>,
}

fn try_prune_if_stmt(
    source: &str,
    tokens: &[jslex::Token],
    i: usize,
    last_edit_end: &mut usize,
    edits: &mut Vec<(usize, usize, String)>,
    facts: PruneFacts<'_>,
) -> Option<usize> {
    let PruneFacts {
        elided,
        false_flags,
        bool_knobs,
    } = facts;
    if tokens[i].kind != TokenKind::Ident
        || tokens[i].text(source) != "if"
        || i + 1 >= tokens.len()
        || tokens[i + 1].text(source) != "("
    {
        return None;
    }
    // If an earlier dead `else if` on this pass just consumed the `else` immediately
    // preceding this `if`, defer pruning this `if` to the next fixpoint pass so it sees
    // the surviving leading `else` cleanly instead of leaving a dangling `else`.
    let preceded_by_consumed_else = i > 0
        && tokens[i - 1].start < *last_edit_end
        && tokens[i - 1].kind == TokenKind::Ident
        && tokens[i - 1].text(source) == "else";
    if preceded_by_consumed_else {
        return Some(i + 1);
    }
    let close_paren = find_matching_delim(source, tokens, i + 1, "(", ")")?;
    let cond_slice = &tokens[i + 2..close_paren];
    if cond_is_provably_false(source, cond_slice, elided, false_flags, bool_knobs) {
        let body_end = find_if_then_end(source, tokens, close_paren + 1)?;
        let prev_is_else = i > 0
            && tokens[i - 1].start >= *last_edit_end
            && tokens[i - 1].kind == TokenKind::Ident
            && tokens[i - 1].text(source) == "else";
        let next_is_else = body_end + 1 < tokens.len()
            && tokens[body_end + 1].kind == TokenKind::Ident
            && tokens[body_end + 1].text(source) == "else";

        if next_is_else {
            let rep = if prev_is_else { " " } else { "" };
            let end = tokens[body_end + 1].end;
            edits.push((tokens[i].start, end, rep.to_owned()));
            *last_edit_end = end;
            return Some(body_end + 2);
        }
        if prev_is_else {
            let end = tokens[body_end].end;
            edits.push((tokens[i - 1].start, end, String::new()));
            *last_edit_end = end;
            return Some(body_end + 1);
        }
        let needs_semi = i > 0 && matches!(tokens[i - 1].text(source), ")" | "do" | ":");
        let rep = if needs_semi { ";" } else { "" };
        let end = tokens[body_end].end;
        edits.push((tokens[i].start, end, rep.to_owned()));
        *last_edit_end = end;
        return Some(body_end + 1);
    }
    if cond_is_provably_true(source, cond_slice, elided, false_flags, bool_knobs)
        && i > 0
        && matches!(tokens[i - 1].text(source), "{" | ";" | "}" | "else")
    {
        let prev_is_else = tokens[i - 1].start >= *last_edit_end
            && tokens[i - 1].kind == TokenKind::Ident
            && tokens[i - 1].text(source) == "else";
        let body_end = find_if_then_end(source, tokens, close_paren + 1)?;
        let next_is_else = body_end + 1 < tokens.len()
            && tokens[body_end + 1].kind == TokenKind::Ident
            && tokens[body_end + 1].text(source) == "else";
        if next_is_else {
            if let Some(else_end) = find_else_branch_end(source, tokens, body_end + 2) {
                let rep = if prev_is_else { " " } else { "" };
                edits.push((tokens[i].start, tokens[close_paren].end, rep.to_owned()));
                let end = tokens[else_end].end;
                edits.push((tokens[body_end + 1].start, end, String::new()));
                *last_edit_end = end;
                return Some(else_end + 1);
            }
        } else if !prev_is_else
            && close_paren + 1 < tokens.len()
            && tokens[close_paren + 1].kind == TokenKind::Ident
            && tokens[close_paren + 1].text(source) == "return"
        {
            if let Some(enclosing_close) = find_enclosing_block_close(source, tokens, body_end + 1)
            {
                if !block_tail_has_label_or_hoisting(source, &tokens[body_end + 1..enclosing_close])
                {
                    let ret_stmt =
                        source[tokens[close_paren + 1].start..tokens[body_end].end].to_owned();
                    let end = tokens[enclosing_close].start;
                    edits.push((tokens[i].start, end, ret_stmt));
                    *last_edit_end = end;
                    return Some(enclosing_close);
                }
            }
        } else if close_paren + 1 < tokens.len()
            && tokens[close_paren + 1].kind == TokenKind::Punct
            && tokens[close_paren + 1].text(source) == "{"
        {
            let rep = if prev_is_else { " " } else { "" };
            let end = tokens[close_paren].end;
            edits.push((tokens[i].start, end, rep.to_owned()));
            *last_edit_end = end;
            return Some(close_paren + 1);
        }
    }
    None
}

fn try_prune_ternary(
    source: &str,
    tokens: &[jslex::Token],
    i: usize,
    last_edit_end: &mut usize,
    edits: &mut Vec<(usize, usize, String)>,
    facts: PruneFacts<'_>,
) -> Option<usize> {
    let PruneFacts {
        elided,
        false_flags,
        bool_knobs,
    } = facts;
    if i == 0
        || !matches!(
            tokens[i - 1].text(source),
            "=" | "(" | "," | ":" | "?" | "return" | "=>"
        )
    {
        return None;
    }
    let q_idx = find_top_level_question(source, tokens, i)?;
    let cond = &tokens[i..q_idx];
    if cond_is_provably_false(source, cond, elided, false_flags, bool_knobs) {
        let colon_idx = find_matching_ternary_colon(source, tokens, q_idx + 1)?;
        let end = tokens
            .get(colon_idx + 1)
            .map_or(tokens[colon_idx].end, |t| t.start);
        edits.push((tokens[i].start, end, " ".to_owned()));
        *last_edit_end = end;
        return Some(colon_idx + 1);
    }
    if cond_is_provably_true(source, cond, elided, false_flags, bool_knobs) {
        let colon_idx = find_matching_ternary_colon(source, tokens, q_idx + 1)?;
        let false_end = find_ternary_false_end(source, tokens, colon_idx + 1)?;
        let arrow_before_brace = tokens[i - 1].text(source) == "=>"
            && tokens.get(q_idx + 1).is_some_and(|t| t.text(source) == "{");
        if !arrow_before_brace && q_idx + 1 < colon_idx {
            let head_end = tokens[q_idx + 1].start;
            let tail_end = tokens[false_end].start;
            edits.push((tokens[i].start, head_end, " ".to_owned()));
            edits.push((tokens[colon_idx].start, tail_end, String::new()));
            *last_edit_end = tail_end;
            return Some(false_end);
        }
    }
    None
}

fn collect_pruned_branch_edits(
    source: &str,
    tokens: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> Vec<(usize, usize, String)> {
    let facts = PruneFacts {
        elided,
        false_flags,
        bool_knobs,
    };
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut last_edit_end = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if let Some(next_i) =
            try_prune_if_stmt(source, tokens, i, &mut last_edit_end, &mut edits, facts)
        {
            i = next_i;
            continue;
        }

        // Fold `!(<provably_false>)` -> `true` (drops references in dead `&&` tails such as
        // `!(_has_boxed && globalThis.__rt._boxed.has(db))`).
        if tokens[i].kind == TokenKind::Punct
            && tokens[i].text(source) == "!"
            && i + 1 < tokens.len()
            && tokens[i + 1].kind == TokenKind::Punct
            && tokens[i + 1].text(source) == "("
        {
            if let Some(close_paren) = find_matching_delim(source, tokens, i + 1, "(", ")") {
                let followed_by_postfix = tokens.get(close_paren + 1).is_some_and(|n| {
                    matches!(n.kind, TokenKind::TemplateNoSub | TokenKind::TemplateHead)
                        || (n.kind == TokenKind::Punct
                            && matches!(n.text(source), "." | "?." | "[" | "("))
                });
                if !followed_by_postfix {
                    let inner = &tokens[i + 2..close_paren];
                    let replacement =
                        if cond_is_provably_false(source, inner, elided, false_flags, bool_knobs) {
                            Some("true")
                        } else if cond_is_provably_true(
                            source,
                            inner,
                            elided,
                            false_flags,
                            bool_knobs,
                        ) {
                            Some("false")
                        } else {
                            None
                        };
                    if let Some(val) = replacement {
                        let needs_space = i > 0
                            && matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
                        let rep = if needs_space {
                            format!(" {val}")
                        } else {
                            val.to_owned()
                        };
                        let end = tokens[close_paren].end;
                        edits.push((tokens[i].start, end, rep));
                        last_edit_end = end;
                        i = close_paren + 1;
                        continue;
                    }
                }
            }
        }

        // Fold `return <provably_boolean_false>;` -> `return false;`.
        if tokens[i].kind == TokenKind::Ident
            && tokens[i].text(source) == "return"
            && (i == 0 || !matches!(tokens[i - 1].text(source), "." | "?."))
            && i + 1 < tokens.len()
            && !jslex::contains_line_terminator(&source[tokens[i].end..tokens[i + 1].start])
        {
            if let Some(semi) = find_if_then_end(source, tokens, i + 1) {
                if semi > i + 1
                    && tokens[semi].kind == TokenKind::Punct
                    && tokens[semi].text(source) == ";"
                    && cond_is_provably_boolean_false(
                        source,
                        &tokens[i + 1..semi],
                        elided,
                        false_flags,
                        bool_knobs,
                    )
                {
                    let end = tokens[semi].start;
                    edits.push((tokens[i + 1].start, end, "false".to_owned()));
                    last_edit_end = end;
                    i = semi + 1;
                    continue;
                }
            }
        }

        if let Some(next_i) =
            try_prune_ternary(source, tokens, i, &mut last_edit_end, &mut edits, facts)
        {
            i = next_i;
            continue;
        }

        // Fold parenthesized `(<provably_boolean_false>)` -> `false` (e.g. `p.$pv !== undefined ||
        // (_has_prefix_views && globalThis.__rt._prefix_of.has(p.$b))`).
        if tokens[i].kind == TokenKind::Punct
            && tokens[i].text(source) == "("
            && i > 0
            && matches!(
                tokens[i - 1].text(source),
                "||" | "&&" | "??" | "?" | ":" | "=" | "," | "(" | "return" | "=>"
            )
        {
            if let Some(close_paren) = find_matching_delim(source, tokens, i, "(", ")") {
                let followed_by_postfix = tokens.get(close_paren + 1).is_some_and(|n| {
                    matches!(n.kind, TokenKind::TemplateNoSub | TokenKind::TemplateHead)
                        || (n.kind == TokenKind::Punct
                            && matches!(n.text(source), "." | "?." | "[" | "(" | "=>"))
                });
                if !followed_by_postfix {
                    let inner = &tokens[i + 1..close_paren];
                    let folded = if cond_is_provably_boolean_false(
                        source,
                        inner,
                        elided,
                        false_flags,
                        bool_knobs,
                    ) {
                        Some("false")
                    } else if cond_is_provably_boolean_true(
                        source,
                        inner,
                        elided,
                        false_flags,
                        bool_knobs,
                    ) {
                        Some("true")
                    } else {
                        None
                    };
                    if let Some(val) = folded {
                        let needs_space =
                            matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
                        let rep = if needs_space {
                            format!(" {val}")
                        } else {
                            val.to_owned()
                        };
                        let end = tokens[close_paren].end;
                        edits.push((tokens[i].start, end, rep));
                        last_edit_end = end;
                        i = close_paren + 1;
                        continue;
                    }
                }
            }
        }

        i += 1;
    }
    edits
}

fn find_enclosing_block_close(
    source: &str,
    tokens: &[jslex::Token],
    start: usize,
) -> Option<usize> {
    let mut brace_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        match tok.kind {
            TokenKind::TemplateHead => brace_depth += 1,
            TokenKind::TemplateTail => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Punct => match tok.text(source) {
                "{" => brace_depth += 1,
                "}" => {
                    if brace_depth == 0 {
                        return Some(idx);
                    }
                    brace_depth -= 1;
                }
                _ => {}
            },
            _ => {}
        }
    }
    None
}

fn block_tail_has_label_or_hoisting(source: &str, tail: &[jslex::Token]) -> bool {
    let mut brace_depth = 0usize;
    for tok in tail {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct {
            match text {
                "{" => brace_depth += 1,
                "}" => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
            continue;
        }
        if brace_depth == 0
            && tok.kind == TokenKind::Ident
            && matches!(text, "case" | "default" | "var" | "function")
        {
            return true;
        }
    }
    false
}

fn strip_enclosing_parens<'a>(source: &str, mut slice: &'a [jslex::Token]) -> &'a [jslex::Token] {
    while slice.len() >= 2
        && slice[0].text(source) == "("
        && slice[slice.len() - 1].text(source) == ")"
    {
        if find_matching_delim(source, slice, 0, "(", ")") == Some(slice.len() - 1) {
            slice = &slice[1..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

fn match_elided_null_cmp(
    source: &str,
    slice: &[jslex::Token],
    op: &str,
    elided: &BTreeSet<&str>,
) -> bool {
    let ident_idx = if slice.len() == 7
        && slice[0].text(source) == "globalThis"
        && slice[1].text(source) == "."
        && slice[2].text(source) == "__rt"
        && slice[3].text(source) == "."
    {
        4
    } else if slice.len() == 5 && slice[0].text(source) == "__rt" && slice[1].text(source) == "." {
        2
    } else {
        return false;
    };
    slice[ident_idx].kind == TokenKind::Ident
        && slice[ident_idx + 1].text(source) == op
        && slice[ident_idx + 2].text(source) == "null"
        && elided.contains(slice[ident_idx].text(source))
}

fn match_rt_member_ident<'a>(source: &'a str, slice: &[jslex::Token]) -> Option<&'a str> {
    let slice = strip_enclosing_parens(source, slice);
    if slice.len() == 5
        && slice[0].text(source) == "globalThis"
        && slice[1].text(source) == "."
        && slice[2].text(source) == "__rt"
        && slice[3].text(source) == "."
        && slice[4].kind == TokenKind::Ident
    {
        return Some(slice[4].text(source));
    }
    if slice.len() == 3
        && slice[0].text(source) == "__rt"
        && slice[1].text(source) == "."
        && slice[2].kind == TokenKind::Ident
    {
        return Some(slice[2].text(source));
    }
    None
}

fn match_bool_knob(
    source: &str,
    slice: &[jslex::Token],
    expected: bool,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    if bool_knobs.is_empty() {
        return false;
    }
    let slice = strip_enclosing_parens(source, slice);
    if !slice.is_empty() && slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        if let Some(member) = match_rt_member_ident(source, &slice[1..]) {
            return bool_knobs.get(member) == Some(&!expected);
        }
        return false;
    }
    if let Some(member) = match_rt_member_ident(source, slice) {
        return bool_knobs.get(member) == Some(&expected);
    }
    false
}

fn is_single_provably_true(
    source: &str,
    disj: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    let slice = strip_enclosing_parens(source, disj);
    if !slice.is_empty()
        && slice[0].kind == TokenKind::Punct
        && slice[0].text(source) == "!"
        && is_false_flag_ident(source, &slice[1..], false_flags)
    {
        return true;
    }
    match_elided_null_cmp(source, slice, "===", elided)
        || match_bool_knob(source, slice, true, bool_knobs)
}

fn cond_is_provably_true(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    cond_is_provably_true_inner(source, cond, elided, false_flags, bool_knobs, false)
}

fn cond_is_provably_boolean_true(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    cond_is_provably_true_inner(source, cond, elided, false_flags, bool_knobs, true)
}

fn cond_is_provably_true_inner(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
    require_boolean_result: bool,
) -> bool {
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return false;
    }
    let mut depth = DelimDepth::default();
    let mut splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "||" {
                splits.push(idx);
            } else if matches!(text, "&&" | "??" | "?" | ":" | "," | ";")
                || (is_assign_or_update_punct(text) && !matches!(text, "++" | "--"))
            {
                return false;
            }
        }
        depth.step(tok.kind, text);
    }

    let mut start = 0usize;
    let mut end_indices = splits;
    end_indices.push(cond.len());
    for end in end_indices {
        let disj = &cond[start..end];
        start = end + 1;
        if is_single_provably_true(source, disj, elided, false_flags, bool_knobs) {
            return true;
        }
        if !conjunct_is_side_effect_free(source, disj) {
            return false;
        }
        if require_boolean_result && !conjunct_is_boolean_valued(source, disj) {
            return false;
        }
    }
    false
}

fn find_else_branch_end(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    let mut cur = start;
    loop {
        if cur >= tokens.len() {
            return None;
        }
        if tokens[cur].kind == TokenKind::Ident
            && tokens[cur].text(source) == "if"
            && cur + 1 < tokens.len()
            && tokens[cur + 1].text(source) == "("
        {
            let close_paren = find_matching_delim(source, tokens, cur + 1, "(", ")")?;
            let then_end = find_if_then_end(source, tokens, close_paren + 1)?;
            if then_end + 1 < tokens.len()
                && tokens[then_end + 1].kind == TokenKind::Ident
                && tokens[then_end + 1].text(source) == "else"
            {
                cur = then_end + 2;
                continue;
            }
            return Some(then_end);
        }
        return find_if_then_end(source, tokens, cur);
    }
}

fn find_ternary_false_end(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    let mut depth = DelimDepth::default();
    let mut ternary_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "?" {
                ternary_depth += 1;
                continue;
            }
            if text == ":" {
                if ternary_depth == 0 {
                    return Some(idx);
                }
                ternary_depth -= 1;
                continue;
            }
            if matches!(text, ";" | "," | ")" | "]" | "}") {
                return Some(idx);
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn find_if_then_end(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    if start >= tokens.len() {
        return None;
    }
    if tokens[start].kind == TokenKind::Punct && tokens[start].text(source) == "{" {
        return find_matching_delim(source, tokens, start, "{", "}");
    }
    let mut depth = DelimDepth::default();
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct && text == ";" {
                return Some(idx);
            }
            if tok.kind == TokenKind::Ident
                && matches!(text, "if" | "for" | "while" | "switch" | "try" | "else")
            {
                return None;
            }
            if tok.kind == TokenKind::Punct && text == "}" {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn find_top_level_question(source: &str, tokens: &[jslex::Token], start: usize) -> Option<usize> {
    let mut depth = DelimDepth::default();
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "?" {
                return Some(idx);
            }
            if matches!(text, ";" | "," | ")" | "]" | "}" | ":" | "=" | "=>") {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn find_matching_ternary_colon(
    source: &str,
    tokens: &[jslex::Token],
    start: usize,
) -> Option<usize> {
    let mut depth = DelimDepth::default();
    let mut ternary_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(start) {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "?" {
                ternary_depth += 1;
                continue;
            }
            if text == ":" {
                if ternary_depth == 0 {
                    return Some(idx);
                }
                ternary_depth -= 1;
                continue;
            }
            if matches!(text, ";" | ")" | "]" | "}") {
                return None;
            }
        }
        depth.step(tok.kind, text);
    }
    None
}

fn cond_is_provably_false(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    cond_is_provably_false_inner(source, cond, elided, false_flags, bool_knobs, false)
}

/// Like [`cond_is_provably_false`], but additionally guarantees the JS expression evaluates to
/// the exact boolean value `false` (never a non-boolean falsy value like `0`/`null`/`undefined`),
/// making it safe to fold in value positions (`return <expr>;`, `(<expr>)`).
fn cond_is_provably_boolean_false(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
) -> bool {
    cond_is_provably_false_inner(source, cond, elided, false_flags, bool_knobs, true)
}

fn cond_is_provably_false_inner(
    source: &str,
    cond: &[jslex::Token],
    elided: &BTreeSet<&str>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<&str, bool>,
    require_boolean_result: bool,
) -> bool {
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return false;
    }
    let mut depth = DelimDepth::default();
    let mut splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "&&" {
                splits.push(idx);
            } else if matches!(text, "||" | "??" | "?" | ":" | "," | ";")
                || (is_assign_or_update_punct(text) && !matches!(text, "++" | "--"))
            {
                return false;
            }
        }
        depth.step(tok.kind, text);
    }

    let mut start = 0usize;
    let mut end_indices = splits;
    end_indices.push(cond.len());
    for end in end_indices {
        let conj = &cond[start..end];
        start = end + 1;
        if is_false_flag_ident(source, conj, false_flags)
            || is_elided_not_null_check(source, conj, elided)
            || match_bool_knob(source, conj, false, bool_knobs)
        {
            return true;
        }
        if !conjunct_is_side_effect_free(source, conj) {
            return false;
        }
        if require_boolean_result && !conjunct_is_boolean_valued(source, conj) {
            return false;
        }
    }
    false
}

/// Conservatively checks whether a side-effect-free conjunct is guaranteed to evaluate to a JS
/// `boolean` (comparison, `!expr`, or boolean literal) so short-circuiting `lhs && false` cannot
/// return a non-boolean falsy value (`0`, `""`, `null`, `undefined`).
fn conjunct_is_boolean_valued(source: &str, conj: &[jslex::Token]) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    if slice.is_empty() {
        return false;
    }
    if slice.len() == 1
        && slice[0].kind == TokenKind::Ident
        && matches!(slice[0].text(source), "true" | "false")
    {
        return true;
    }
    if slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        return true;
    }
    let mut depth = DelimDepth::default();
    for tok in slice {
        let text = tok.text(source);
        if depth.is_zero() {
            if tok.kind == TokenKind::Punct
                && matches!(text, "===" | "!==" | "==" | "!=" | "<" | "<=" | ">" | ">=")
            {
                return true;
            }
            if tok.kind == TokenKind::Ident && matches!(text, "instanceof" | "in") {
                return true;
            }
        }
        depth.step(tok.kind, text);
    }
    false
}

fn is_false_flag_ident(
    source: &str,
    conj: &[jslex::Token],
    false_flags: &BTreeSet<String>,
) -> bool {
    if false_flags.is_empty() {
        return false;
    }
    let slice = strip_enclosing_parens(source, conj);
    slice.len() == 1
        && slice[0].kind == TokenKind::Ident
        && false_flags.contains(slice[0].text(source))
}

fn is_elided_not_null_check(source: &str, conj: &[jslex::Token], elided: &BTreeSet<&str>) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    match_elided_null_cmp(source, slice, "!==", elided)
}

fn conjunct_is_side_effect_free(source: &str, conj: &[jslex::Token]) -> bool {
    if conj.is_empty() {
        return false;
    }
    for tok in conj {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct
            && (matches!(text, "(" | "=>") || is_assign_or_update_punct(text))
        {
            return false;
        }
        if tok.kind == TokenKind::Ident && matches!(text, "new" | "delete" | "await" | "yield") {
            return false;
        }
    }
    true
}

pub(super) fn is_assign_or_update_punct(punct: &str) -> bool {
    matches!(
        punct,
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "**="
            | "|="
            | "&="
            | "^="
            | "<<="
            | ">>="
            | ">>>="
            | "&&="
            | "||="
            | "??="
            | "++"
            | "--"
    )
}

/// Removes `_put`'s `_boxes` registration branch when `_boxes` is elided.
///
/// Mirrors `scripts/minimal-shim.mjs`'s `_put` elision regex.
pub(super) fn strip_put_boxes_block(stmt: &str) -> String {
    let Some((start, end)) = find_put_boxes_block(stmt) else {
        return stmt.to_owned();
    };
    let mut out = String::with_capacity(stmt.len() - (end - start));
    out.push_str(&stmt[..start]);
    out.push_str(&stmt[end..]);
    out
}

pub(super) fn find_put_boxes_block(stmt: &str) -> Option<(usize, usize)> {
    let bytes = stmt.as_bytes();
    let mut search = 0;
    while let Some(rel) = stmt[search..].find('\n') {
        let nl = search + rel;
        search = nl + 1;
        let match_start = if nl > 0 && bytes[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let mut p = nl + 1;
        let header_ok = consume_ws_token(stmt, &mut p, "if")
            && consume_ws_token(stmt, &mut p, "(")
            && consume_ws_token(stmt, &mut p, "value")
            && consume_ws_token(stmt, &mut p, "!==")
            && consume_ws_token(stmt, &mut p, "null")
            && consume_ws_token(stmt, &mut p, "&&")
            && consume_ws_token(stmt, &mut p, "typeof value")
            && consume_ws_token(stmt, &mut p, "===")
            && consume_ws_token(stmt, &mut p, "\"object\"")
            && consume_ws_token(stmt, &mut p, "&&");
        if !header_ok {
            continue;
        }
        let Some(has_rel) = stmt[p..].find("_boxes.has(value)") else {
            continue;
        };
        p += has_rel + "_boxes.has(value)".len();
        if !consume_ws_token(stmt, &mut p, ")") || !consume_ws_token(stmt, &mut p, "{") {
            continue;
        }
        let Some(set_rel) = stmt[p..].find("_boxes.set(") else {
            continue;
        };
        if stmt[p..p + set_rel].contains('}') {
            continue;
        }
        p += set_rel + "_boxes.set(".len();
        let Some(semi_rel) = stmt[p..].find(';') else {
            continue;
        };
        if semi_rel == 0 || bytes[p + semi_rel - 1] != b')' {
            continue;
        }
        p += semi_rel + 1;
        if !consume_ws_token(stmt, &mut p, "}") {
            continue;
        }
        return Some((match_start, p));
    }
    None
}

fn consume_ws_token(source: &str, cursor: &mut usize, token: &str) -> bool {
    let bytes = source.as_bytes();
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
    if source[*cursor..].starts_with(token) {
        *cursor += token.len();
        true
    } else {
        false
    }
}
