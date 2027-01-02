//! Dead-feature elision planning, capability-flag folding, and dead-branch pruning.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jslex::{self, TokenKind};

use crate::rt_helper::ShimHelper;
use crate::runtime_shim::{self, ShimDeclKind, ShimIndex, TopLevelLetKind};

use super::mangle::{
    apply_span_edits, collect_mangle_tokens, find_matching_delim, scan_non_trivia_tokens,
    DelimDepth, MangleTok,
};
use super::{BoxSymMode, RuntimeKnob, TableKeepRule, ELIDABLE_TABLES, TAIL_REF_BOXES_READERS};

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
            Self::BlockFn { params, body } => {
                let body = super::bundle::rewrite_rt_refs(body);
                format!("function $rt_{name}{params} {{ {body} }}")
            }
            Self::ExprFn { params, expr, .. } => {
                let expr = super::bundle::rewrite_rt_refs(expr);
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
    ResolveAddrIdentity,
    ResolveFnAddrIdentity,
    BstrSrcEmpty,
}

pub(super) struct ElidedSpecialization {
    pub(super) member: ShimHelper,
    guard: SpecializationGuard,
    replacement: ElidedMember,
}

pub(super) const ELIDED_SPECIALIZATIONS: &[ElidedSpecialization] = &[
    ElidedSpecialization {
        member: ShimHelper::TailRef,
        guard: SpecializationGuard::TailRefBoxes,
        replacement: ElidedMember::BlockFn {
            params: "(p)",
            body: "const slot = p.$p; if (slot === null || typeof slot !== \"object\" || slot.$s !== undefined) return { $p: slot, $m: p.$m }; let record = slot.$b[slot.$o]; if (record === undefined) { record = {}; slot.$b[slot.$o] = record; } return { $p: record, $m: p.$m };",
        },
    },
    ElidedSpecialization {
        member: ShimHelper::TailSlice,
        guard: SpecializationGuard::Rc,
        replacement: ElidedMember::BlockFn {
            params: "(record, key, len, bo)",
            body: "if (record === null || typeof record !== \"object\") return globalThis.__rt.slice_from_parts(record, len); if (record.$b !== undefined && record.$o !== undefined && record.$s !== undefined) return globalThis.__rt.slice_from_parts(bo !== undefined && bo > 0 ? { $b: record.$b, $o: record.$o + bo, $s: record.$s } : record, len); const tail = record[key]; if (tail === undefined && len === 0) return { $b: globalThis.__rt._field_view(record, key, bo, true), $o: 0, $l: 0 }; return { $b: tail, $o: 0, $l: len };",
        },
    },
    ElidedSpecialization {
        member: ShimHelper::BlkGet,
        guard: SpecializationGuard::Blocks,
        replacement: ElidedMember::ExprFn {
            params: "()",
            expr: "undefined",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::HeapBlock,
        guard: SpecializationGuard::Blocks,
        replacement: ElidedMember::ExprFn {
            params: "()",
            expr: "undefined",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::SyncBoxes,
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::BlockFn {
            params: "()",
            body: "",
        },
    },
    ElidedSpecialization {
        member: ShimHelper::TBoxNewTracked,
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(x)",
            expr: "{ $b: [x], $o: 0 }",
            paren_in_arrow: true,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::TrackElem,
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(buf, idx)",
            expr: "buf[idx]",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::TrackField,
        guard: SpecializationGuard::Boxes,
        replacement: ElidedMember::ExprFn {
            params: "(obj, key)",
            expr: "typeof key === \"string\" && !Object.prototype.hasOwnProperty.call(obj, key) ? undefined : obj[key]",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::ResolveAddr,
        guard: SpecializationGuard::ResolveAddrIdentity,
        replacement: ElidedMember::ExprFn {
            params: "(a)",
            expr: "a",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::ResolveFnAddr,
        guard: SpecializationGuard::ResolveFnAddrIdentity,
        replacement: ElidedMember::ExprFn {
            params: "(a)",
            expr: "a",
            paren_in_arrow: false,
        },
    },
    ElidedSpecialization {
        member: ShimHelper::BstrOf,
        guard: SpecializationGuard::BstrSrcEmpty,
        replacement: ElidedMember::ExprFn {
            params: "(buf, off, len)",
            expr: "len === 0 ? \"\" : globalThis.__rt._bstr_units(buf, off, len)",
            paren_in_arrow: false,
        },
    },
];

#[derive(Clone, Copy, Default)]
struct ElisionGuards(u8);

impl ElisionGuards {
    const fn mask(guard: SpecializationGuard) -> u8 {
        match guard {
            SpecializationGuard::TailRefBoxes => 1 << 0,
            SpecializationGuard::Rc => 1 << 1,
            SpecializationGuard::Blocks => 1 << 2,
            SpecializationGuard::Boxes => 1 << 3,
            SpecializationGuard::ResolveAddrIdentity => 1 << 4,
            SpecializationGuard::ResolveFnAddrIdentity => 1 << 5,
            SpecializationGuard::BstrSrcEmpty => 1 << 6,
        }
    }

    const fn set(&mut self, guard: SpecializationGuard, active: bool) {
        let bit = Self::mask(guard);
        if active {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }

    const fn is_active(self, guard: SpecializationGuard) -> bool {
        (self.0 & Self::mask(guard)) != 0
    }
}

pub(super) struct ElisionPlan {
    guards: ElisionGuards,
    null_flags: BTreeSet<ShimHelper>,
    null_replacements: BTreeSet<ShimHelper>,
    bool_knobs: BTreeMap<RuntimeKnob, bool>,
}

impl ElisionPlan {
    pub(super) fn from_needed(
        direct: &BTreeSet<String>,
        needed: &BTreeSet<String>,
        options: super::RuntimeBundleOptions,
    ) -> Self {
        let box_sym_mode = options.box_sym_mode;
        let has = |helper: ShimHelper| needed.contains(helper.js_name());
        let has_direct = |helper: ShimHelper| direct.contains(helper.js_name());
        let has_addr_mint = has(ShimHelper::AddrMint);
        let live_addrs_kept = has_addr_mint && has_direct(ShimHelper::ResolveAddr);
        let elide_rc = !has(ShimHelper::RetypeRc);
        let elide_tail_ref_boxes = !TAIL_REF_BOXES_READERS.iter().copied().any(|reader| {
            if reader == ShimHelper::ResolveAddr {
                live_addrs_kept
            } else {
                has(reader)
            }
        });

        let mut elide_blocks = true;
        let mut elide_boxes = true;
        let mut elide_w2 = true;
        let mut null_flags = BTreeSet::new();
        let mut null_replacements = BTreeSet::new();

        for table in ELIDABLE_TABLES {
            let kept = match table.rule {
                TableKeepRule::AnyPresent => table.kept_by.iter().copied().any(has),
                TableKeepRule::DirectPresent => table.kept_by.iter().copied().any(has_direct),
                TableKeepRule::AddrMintAndDirectPresent => {
                    has_addr_mint && table.kept_by.iter().copied().any(has_direct)
                }
                TableKeepRule::BlocksAndAnyPresent => {
                    !elide_blocks && table.kept_by.iter().copied().any(has)
                }
                TableKeepRule::OpaqueTable => {
                    has(ShimHelper::Scale) || has(ShimHelper::BvEnable) || live_addrs_kept
                }
                TableKeepRule::BoxesTable => {
                    table.kept_by.iter().copied().any(has)
                        || ((has(ShimHelper::TailRef)
                            || has(ShimHelper::TrackElem)
                            || has(ShimHelper::TrackField)
                            || has(ShimHelper::ArrayRef)
                            || has(ShimHelper::TBoxNewTracked)
                            || has(ShimHelper::TBoxNewBlkTracked))
                            && !elide_tail_ref_boxes)
                        || (has(ShimHelper::TailSlice) && !elide_rc)
                }
            };
            let elided = !kept;
            if table.table_member == ShimHelper::Blocks {
                elide_blocks = elided;
            } else if table.table_member == ShimHelper::Boxes {
                elide_boxes = elided;
            } else if table.table_member == ShimHelper::W2State {
                elide_w2 = elided;
            }
            if elided {
                null_flags.insert(table.table_member);
                if table.replace_with_null {
                    null_replacements.insert(table.table_member);
                }
            }
        }

        let has_w = !options.elide_window_slots || has(ShimHelper::PodWindowSlot);
        let bv_has_slice = has(ShimHelper::SliceFromParts)
            || has(ShimHelper::JsGetrandomBytes)
            || has(ShimHelper::JsRofsTake);
        let bv_has_thin = has(ShimHelper::Thin);
        let bv_has_sk = has(ShimHelper::ScaleScalar)
            || has(ShimHelper::UnscaleScalar)
            || has(ShimHelper::PodByteView)
            || (has(ShimHelper::Erase) && (bv_has_slice || bv_has_thin));
        let bv_has_sign = !options.elide_signed_byte_views
            || has_direct(ShimHelper::ByteSign)
            || has(ShimHelper::PodByteView)
            || has(ShimHelper::PodUnbyteView)
            || has(ShimHelper::PodByteArrayView);
        let bool_knobs: BTreeMap<RuntimeKnob, bool> = RuntimeKnob::ALL
            .iter()
            .copied()
            .map(|knob| {
                let value = match knob {
                    RuntimeKnob::FastSym => matches!(box_sym_mode, BoxSymMode::FastDirect),
                    RuntimeKnob::BoxChildProxyGuard => {
                        has(ShimHelper::Overwrite) && !options.elide_box_child_proxy_guard
                    }
                    RuntimeKnob::HasW => has_w,
                    RuntimeKnob::WbHasAgg => !options.elide_write_bytes_agg,
                    RuntimeKnob::WaHasIndirect => {
                        !options.elide_write_array_indirect
                            || (has_w
                                && (has(ShimHelper::Copy) || has(ShimHelper::CopyNonoverlapping)))
                    }
                    RuntimeKnob::BvHasSk => bv_has_sk,
                    RuntimeKnob::BvHasScale => has(ShimHelper::Scale),
                    RuntimeKnob::BvHasFb => bv_has_sk && has(ShimHelper::ExtractFieldBack),
                    RuntimeKnob::BvHasSlice => bv_has_slice,
                    RuntimeKnob::BvHasBsr => has(ShimHelper::ByteSliceRef),
                    RuntimeKnob::BvHasCopy => has(ShimHelper::CopySlow),
                    RuntimeKnob::BvHasWb => has(ShimHelper::WriteBytes),
                    RuntimeKnob::BvHasBytes => has(ShimHelper::Bytes),
                    RuntimeKnob::BvHasRawBuf => {
                        has(ShimHelper::ReadArray)
                            || has(ShimHelper::ArrayRef)
                            || has(ShimHelper::WriteArray)
                            || has(ShimHelper::ChunkSlice)
                            || has(ShimHelper::WriteBytes)
                    }
                    RuntimeKnob::BvHasUs => has(ShimHelper::UnscaleScalar),
                    RuntimeKnob::BvHasThin => bv_has_thin,
                    RuntimeKnob::BvHasSign => bv_has_sign,
                };
                (knob, value)
            })
            .collect();

        let elide_bstr_src = !has(ShimHelper::BstrBytes)
            && !has(ShimHelper::BstrBytesConst)
            && !has(ShimHelper::BstrUtf8Bytes);

        let mut guards = ElisionGuards::default();
        guards.set(SpecializationGuard::Rc, elide_rc && elide_boxes);
        guards.set(SpecializationGuard::TailRefBoxes, elide_tail_ref_boxes);
        guards.set(SpecializationGuard::Boxes, elide_boxes);
        guards.set(SpecializationGuard::Blocks, elide_blocks);
        guards.set(
            SpecializationGuard::ResolveAddrIdentity,
            !has_addr_mint && elide_w2,
        );
        guards.set(SpecializationGuard::ResolveFnAddrIdentity, !has_addr_mint);
        guards.set(SpecializationGuard::BstrSrcEmpty, elide_bstr_src);

        Self {
            guards,
            null_flags,
            null_replacements,
            bool_knobs,
        }
    }

    pub(super) fn knob_value(&self, knob: RuntimeKnob) -> bool {
        self.bool_knobs
            .get(&knob)
            .copied()
            .unwrap_or_else(|| knob.default_value())
    }

    pub(super) fn is_null_replaced(&self, table: ShimHelper) -> bool {
        self.null_replacements.contains(&table)
    }

    const fn guard_active(&self, guard: SpecializationGuard) -> bool {
        self.guards.is_active(guard)
    }

    /// Canonical dead-feature replacement lookup shared by pruning (`prepare_member_stmt`) and
    /// lexical rendering (`render_lexical_shim`).
    pub(super) fn replacement(&self, name: &str) -> Option<ElidedMember> {
        if let Some(knob) = RuntimeKnob::from_name(name) {
            return Some(ElidedMember::Bool(self.knob_value(knob)));
        }
        let helper = ShimHelper::from_name(name)?;
        if self.null_replacements.contains(&helper) {
            return Some(ElidedMember::Null);
        }
        ELIDED_SPECIALIZATIONS
            .iter()
            .find(|spec| spec.member == helper && self.guard_active(spec.guard))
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
    if plan.guard_active(SpecializationGuard::Boxes)
        && ShimHelper::from_name(name) == Some(ShimHelper::Put)
    {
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

/// Filters structurally classified [`TopLevelLetKind::FalseInit`] `candidates` (from
/// [`ShimIndex::false_init_let_candidates`]) to those that are never reassigned, updated, or
/// shadowed anywhere in `sources`.
pub(super) fn collect_dead_false_flags<'a>(
    mut candidates: BTreeSet<String>,
    sources: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<String> {
    if candidates.is_empty() {
        return candidates;
    }

    let mut live: BTreeSet<String> = BTreeSet::new();
    for src in sources {
        if !candidates.iter().any(|flag| src.contains(flag.as_str())) {
            continue;
        }
        let tokens = collect_mangle_tokens(src);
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
                && is_false_init_decl_at(src, &tokens, idx - 1)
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

fn is_false_init_decl_at(source: &str, tokens: &[MangleTok], kw_idx: usize) -> bool {
    kw_idx + 4 < tokens.len()
        && tokens[kw_idx + 1].token.kind == TokenKind::Ident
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
    if false_flags.is_empty()
        || !false_flags
            .iter()
            .any(|flag| source.contains(flag.as_str()))
    {
        return source.to_owned();
    }
    let edits: Vec<(usize, usize)> = runtime_shim::scan_top_level_decls(source)
        .into_iter()
        .filter(|decl| {
            decl.kind == ShimDeclKind::Let(TopLevelLetKind::FalseInit)
                && decl
                    .names
                    .first()
                    .is_some_and(|name| false_flags.contains(*name))
        })
        .map(|decl| (decl.kw_start, decl.kw_end))
        .collect();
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
    let edits: Vec<(usize, usize)> = runtime_shim::scan_top_level_decls(source)
        .into_iter()
        .filter(|decl| matches!(decl.kind, ShimDeclKind::Let(_)))
        .map(|decl| (decl.kw_start, decl.kw_end))
        .collect();
    if edits.is_empty() {
        return source.to_owned();
    }
    apply_span_edits(source, edits.into_iter().map(|(s, e)| (s, e, "var")))
}

/// Prunes statically dead branches and expressions for runtime feature tables that are provably
/// `null` (`elided`) and capability flags that are provably `false` (`false_flags`).
pub(super) fn prune_elided_branches(
    stmt: &str,
    elided: &BTreeSet<ShimHelper>,
    false_flags: &BTreeSet<String>,
) -> String {
    prune_elided_branches_with_knobs(stmt, elided, false_flags, &BTreeMap::new())
}

/// Like [`prune_elided_branches`], also folding compile-time boolean runtime knobs (`bool_knobs`,
/// e.g. `globalThis.__rt._fast_sym`).
pub(super) fn prune_elided_branches_with_knobs(
    stmt: &str,
    elided: &BTreeSet<ShimHelper>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<RuntimeKnob, bool>,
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
struct ConstUndefScope<'a> {
    name: &'a str,
    decl_start_idx: usize,
    decl_end_idx: usize,
    scope_start_byte: usize,
    scope_end_byte: usize,
    has_live_use: bool,
}

#[derive(Clone, Copy)]
struct PruneFacts<'a> {
    elided: &'a BTreeSet<ShimHelper>,
    false_flags: &'a BTreeSet<String>,
    bool_knobs: &'a BTreeMap<RuntimeKnob, bool>,
    const_undefs: &'a [ConstUndefScope<'a>],
}

fn try_prune_if_stmt(
    source: &str,
    tokens: &[jslex::Token],
    i: usize,
    last_edit_end: &mut usize,
    edits: &mut Vec<(usize, usize, String)>,
    facts: PruneFacts<'_>,
) -> Option<usize> {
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
    if cond_is_provably_false(source, cond_slice, facts) {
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
    if cond_is_provably_true(source, cond_slice, facts)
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
    if let Some(simplified) = try_simplify_boolean_cond(source, cond_slice, facts) {
        let start = cond_slice[0].start;
        let end = cond_slice[cond_slice.len() - 1].end;
        edits.push((start, end, simplified));
        *last_edit_end = end;
        return Some(close_paren + 1);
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
    if cond_is_provably_false(source, cond, facts) {
        let colon_idx = find_matching_ternary_colon(source, tokens, q_idx + 1)?;
        let end = tokens
            .get(colon_idx + 1)
            .map_or(tokens[colon_idx].end, |t| t.start);
        edits.push((tokens[i].start, end, " ".to_owned()));
        *last_edit_end = end;
        return Some(colon_idx + 1);
    }
    if cond_is_provably_true(source, cond, facts) {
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
    // Fold `<pure_ident_or_not> ? undefined : undefined` -> `undefined` (arises after folding
    // `isArr ? globalThis.__rt._blk_get(srcBuf) : undefined` when `_blocks` is elided).
    if is_pure_single_ident_or_not(source, cond) {
        if let Some(colon_idx) = find_matching_ternary_colon(source, tokens, q_idx + 1) {
            if let Some(false_end) = find_ternary_false_end(source, tokens, colon_idx + 1) {
                let then_arm = &tokens[q_idx + 1..colon_idx];
                let else_arm = &tokens[colon_idx + 1..false_end];
                if then_arm.len() == 1
                    && else_arm.len() == 1
                    && then_arm[0].kind == TokenKind::Ident
                    && else_arm[0].kind == TokenKind::Ident
                    && then_arm[0].text(source) == "undefined"
                    && else_arm[0].text(source) == "undefined"
                {
                    let needs_space =
                        matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
                    let rep = if needs_space {
                        " undefined".to_owned()
                    } else {
                        "undefined".to_owned()
                    };
                    let end = tokens[false_end - 1].end;
                    edits.push((tokens[i].start, end, rep));
                    *last_edit_end = end;
                    return Some(false_end);
                }
            }
        }
    }
    if let Some(simplified) = try_simplify_boolean_cond(source, cond, facts) {
        let needs_space = matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
        let rep = if needs_space {
            format!(" {simplified}")
        } else {
            simplified
        };
        let end = cond[cond.len() - 1].end;
        edits.push((cond[0].start, end, rep));
        *last_edit_end = end;
        return Some(q_idx);
    }
    None
}

fn try_fold_elided_call(
    source: &str,
    tokens: &[jslex::Token],
    i: usize,
    last_edit_end: &mut usize,
    edits: &mut Vec<(usize, usize, String)>,
    facts: PruneFacts<'_>,
) -> Option<usize> {
    let blocks_elided = facts.elided.contains(&ShimHelper::Blocks);
    let boxes_elided = facts.elided.contains(&ShimHelper::Boxes);
    if !blocks_elided && !boxes_elided {
        return None;
    }
    if i > 0 && matches!(tokens[i - 1].text(source), "." | "?.") {
        return None;
    }
    let (member_idx, open_paren) = if i + 5 < tokens.len()
        && tokens[i].text(source) == "globalThis"
        && tokens[i + 1].text(source) == "."
        && tokens[i + 2].text(source) == "__rt"
        && tokens[i + 3].text(source) == "."
        && tokens[i + 4].kind == TokenKind::Ident
        && tokens[i + 5].kind == TokenKind::Punct
        && tokens[i + 5].text(source) == "("
    {
        (i + 4, i + 5)
    } else if i + 3 < tokens.len()
        && tokens[i].text(source) == "__rt"
        && tokens[i + 1].text(source) == "."
        && tokens[i + 2].kind == TokenKind::Ident
        && tokens[i + 3].kind == TokenKind::Punct
        && tokens[i + 3].text(source) == "("
    {
        (i + 2, i + 3)
    } else {
        return None;
    };

    let helper = ShimHelper::from_name(tokens[member_idx].text(source))?;
    let close_paren = find_matching_delim(source, tokens, open_paren, "(", ")")?;
    let args = &tokens[open_paren + 1..close_paren];

    // 1. Fold `_blk_get(<ident>)` / `_heap_block(<ident>)` -> `undefined` when `_blocks` is elided.
    if blocks_elided && matches!(helper, ShimHelper::BlkGet | ShimHelper::HeapBlock) {
        let pure_arg = args.is_empty()
            || (args.len() == 1
                && args[0].kind == TokenKind::Ident
                && !matches!(
                    args[0].text(source),
                    "new" | "delete" | "typeof" | "void" | "await" | "yield"
                ));
        if pure_arg {
            let needs_space =
                i > 0 && matches!(tokens[i - 1].kind, TokenKind::Ident | TokenKind::Number);
            let rep = if needs_space {
                " undefined".to_owned()
            } else {
                "undefined".to_owned()
            };
            let end = tokens[close_paren].end;
            edits.push((tokens[i].start, end, rep));
            *last_edit_end = end;
            return Some(close_paren + 1);
        }
    }

    // 2. Drop standalone `sync_boxes(<simple_args>);` statement when `_boxes` is elided.
    if boxes_elided
        && helper == ShimHelper::SyncBoxes
        && i > 0
        && matches!(
            tokens[i - 1].text(source),
            "{" | ";" | "}" | ")" | "else" | "do" | ":"
        )
        && close_paren + 1 < tokens.len()
        && tokens[close_paren + 1].kind == TokenKind::Punct
        && tokens[close_paren + 1].text(source) == ";"
        && args_are_simple_idents_or_numbers(source, args)
    {
        let needs_semi = matches!(tokens[i - 1].text(source), ")" | "else" | "do" | ":");
        let rep = if needs_semi { ";" } else { "" };
        let end = tokens[close_paren + 1].end;
        edits.push((tokens[i].start, end, rep.to_owned()));
        *last_edit_end = end;
        return Some(close_paren + 2);
    }

    None
}

fn collect_pruned_branch_edits(
    source: &str,
    tokens: &[jslex::Token],
    elided: &BTreeSet<ShimHelper>,
    false_flags: &BTreeSet<String>,
    bool_knobs: &BTreeMap<RuntimeKnob, bool>,
) -> Vec<(usize, usize, String)> {
    let const_undefs = collect_const_undefined_scopes(source, tokens);
    let facts = PruneFacts {
        elided,
        false_flags,
        bool_knobs,
        const_undefs: &const_undefs,
    };
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut last_edit_end = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        // Delete dead `const <id> = undefined;` whose remaining uses inside its block have all
        // been folded away.
        if let Some(scope) = const_undefs
            .iter()
            .find(|s| s.decl_start_idx == i && !s.has_live_use)
        {
            let end = tokens[scope.decl_end_idx].end;
            edits.push((tokens[i].start, end, String::new()));
            last_edit_end = end;
            i = scope.decl_end_idx + 1;
            continue;
        }

        if let Some(next_i) =
            try_fold_elided_call(source, tokens, i, &mut last_edit_end, &mut edits, facts)
        {
            i = next_i;
            continue;
        }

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
                    let replacement = if cond_is_provably_false(source, inner, facts) {
                        Some("true")
                    } else if cond_is_provably_true(source, inner, facts) {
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
                    && cond_is_provably_boolean_false(source, &tokens[i + 1..semi], facts)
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
                    let folded = if cond_is_provably_boolean_false(source, inner, facts) {
                        Some("false")
                    } else if cond_is_provably_boolean_true(source, inner, facts) {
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

/// Identifies block-scoped `const <id> = undefined;` declarations inside a shim statement whose
/// binding is never shadowed, redeclared, assigned, or referenced before its initializer within
/// its enclosing `{ ... }` block.
fn collect_const_undefined_scopes<'a>(
    source: &'a str,
    tokens: &[jslex::Token],
) -> Vec<ConstUndefScope<'a>> {
    if !source.contains("const") || !source.contains("undefined") {
        return Vec::new();
    }
    let mut brace_pairs: BTreeMap<usize, usize> = BTreeMap::new();
    let mut enclosing_block: Vec<Option<(usize, usize)>> = vec![None; tokens.len()];
    let mut stack: Vec<(u8, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        let text = tok.text(source);
        match (tok.kind, text) {
            (TokenKind::TemplateHead, _) => stack.push((b'T', idx)),
            (TokenKind::TemplateTail, _) => {
                if stack.last().is_some_and(|&(k, _)| k == b'T') {
                    stack.pop();
                }
            }
            (TokenKind::Punct, "{") => stack.push((b'{', idx)),
            (TokenKind::Punct, "}") if stack.last().is_some_and(|&(k, _)| k == b'{') => {
                if let Some((_, open)) = stack.pop() {
                    brace_pairs.insert(open, idx);
                }
            }
            _ => {}
        }
    }
    let mut active_blocks: Vec<(usize, usize)> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct
            && text == "}"
            && active_blocks.last().is_some_and(|&(_, close)| close == idx)
        {
            active_blocks.pop();
        }
        enclosing_block[idx] = active_blocks.last().copied();
        if tok.kind == TokenKind::Punct && text == "{" {
            if let Some(&close) = brace_pairs.get(&idx) {
                active_blocks.push((idx, close));
            }
        }
    }

    let mut scopes = Vec::new();
    for i in 1..tokens.len().saturating_sub(4) {
        if tokens[i].kind != TokenKind::Ident
            || tokens[i].text(source) != "const"
            || !matches!(tokens[i - 1].text(source), "{" | ";" | "}")
            || tokens[i + 1].kind != TokenKind::Ident
            || tokens[i + 2].kind != TokenKind::Punct
            || tokens[i + 2].text(source) != "="
            || tokens[i + 3].kind != TokenKind::Ident
            || tokens[i + 3].text(source) != "undefined"
            || tokens[i + 4].kind != TokenKind::Punct
            || tokens[i + 4].text(source) != ";"
        {
            continue;
        }
        let name = tokens[i + 1].text(source);
        if matches!(
            name,
            "undefined" | "null" | "true" | "false" | "eval" | "with"
        ) {
            continue;
        }
        let Some((block_open, block_close)) = enclosing_block[i] else {
            continue;
        };
        let mut safe = true;
        let mut has_live_use = false;
        for idx in (block_open + 1)..block_close {
            if idx == i + 1 {
                continue;
            }
            if tokens[idx].kind != TokenKind::Ident {
                continue;
            }
            let word = tokens[idx].text(source);
            if matches!(word, "eval" | "with") {
                safe = false;
                break;
            }
            if word != name {
                continue;
            }
            let prev = idx.checked_sub(1).map(|p| tokens[p].text(source));
            let next = tokens.get(idx + 1).map(|n| n.text(source));
            if matches!(prev, Some("." | "?.")) {
                continue;
            }
            if matches!(prev, Some("{" | ",")) && next == Some(":") {
                continue;
            }
            if idx < i
                || matches!(
                    prev,
                    Some("const" | "let" | "var" | "function" | "catch" | "++" | "--")
                )
                || next == Some("=>")
                || next.is_some_and(is_assign_or_update_punct)
            {
                safe = false;
                break;
            }
            // Conservatively reject if `name` could be a nested parameter, destructuring target,
            // or shorthand property inside this block.
            if matches!(prev, Some("(" | "[" | "{" | "," | "..."))
                && matches!(next, Some("," | ")" | "]" | "}" | "="))
            {
                safe = false;
                break;
            }
            has_live_use = true;
        }
        if safe {
            scopes.push(ConstUndefScope {
                name,
                decl_start_idx: i,
                decl_end_idx: i + 4,
                scope_start_byte: tokens[i + 4].end,
                scope_end_byte: tokens[block_close].start,
                has_live_use,
            });
        }
    }
    scopes
}

fn is_pure_single_ident_or_not(source: &str, slice: &[jslex::Token]) -> bool {
    let slice = strip_enclosing_parens(source, slice);
    let tok = match slice {
        [t] => t,
        [bang, t] if bang.kind == TokenKind::Punct && bang.text(source) == "!" => t,
        _ => return false,
    };
    tok.kind == TokenKind::Ident
        && !matches!(
            tok.text(source),
            "new" | "delete" | "typeof" | "void" | "await" | "yield"
        )
}

fn args_are_simple_idents_or_numbers(source: &str, args: &[jslex::Token]) -> bool {
    if args.is_empty() {
        return true;
    }
    let mut expect_arg = true;
    for tok in args {
        if expect_arg {
            let ok = tok.kind == TokenKind::Number
                || (tok.kind == TokenKind::Ident
                    && !matches!(
                        tok.text(source),
                        "new" | "delete" | "typeof" | "void" | "await" | "yield"
                    ));
            if !ok {
                return false;
            }
            expect_arg = false;
        } else {
            if tok.kind != TokenKind::Punct || tok.text(source) != "," {
                return false;
            }
            expect_arg = true;
        }
    }
    !expect_arg
}

/// Simplifies a boolean-coerced condition (`if (cond)` or `cond ? t : f`) by dropping provably
/// false side-effect-free `||` disjuncts or provably true side-effect-free `&&` conjuncts.
fn try_simplify_boolean_cond(
    source: &str,
    cond: &[jslex::Token],
    facts: PruneFacts<'_>,
) -> Option<String> {
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return None;
    }
    let mut depth = DelimDepth::default();
    let mut or_splits = Vec::new();
    let mut and_splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            match text {
                "||" => or_splits.push(idx),
                "&&" => and_splits.push(idx),
                "??" | "?" | ":" | "," | ";" => return None,
                _ if is_assign_or_update_punct(text) && !matches!(text, "++" | "--") => {
                    return None;
                }
                _ => {}
            }
        }
        depth.step(tok.kind, text);
    }

    if !or_splits.is_empty() && and_splits.is_empty() {
        let mut surviving = Vec::new();
        let mut dropped = false;
        let mut start = 0usize;
        or_splits.push(cond.len());
        for end in or_splits {
            let part = &cond[start..end];
            start = end + 1;
            if !part.is_empty()
                && cond_is_provably_false(source, part, facts)
                && conjunct_is_side_effect_free(source, part)
            {
                dropped = true;
            } else if !part.is_empty() {
                surviving.push(&source[part[0].start..part[part.len() - 1].end]);
            }
        }
        if dropped && !surviving.is_empty() {
            return Some(surviving.join(" || "));
        }
    } else if !and_splits.is_empty() && or_splits.is_empty() {
        let mut surviving = Vec::new();
        let mut dropped = false;
        let mut start = 0usize;
        and_splits.push(cond.len());
        for end in and_splits {
            let part = &cond[start..end];
            start = end + 1;
            if !part.is_empty()
                && cond_is_provably_true(source, part, facts)
                && conjunct_is_side_effect_free(source, part)
            {
                dropped = true;
            } else if !part.is_empty() {
                surviving.push(&source[part[0].start..part[part.len() - 1].end]);
            }
        }
        if dropped && !surviving.is_empty() {
            return Some(surviving.join(" && "));
        }
    }

    None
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
    elided: &BTreeSet<ShimHelper>,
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
        && ShimHelper::from_name(slice[ident_idx].text(source))
            .is_some_and(|helper| elided.contains(&helper))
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
    bool_knobs: &BTreeMap<RuntimeKnob, bool>,
) -> bool {
    if bool_knobs.is_empty() {
        return false;
    }
    let slice = strip_enclosing_parens(source, slice);
    if !slice.is_empty() && slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        if let Some(member) = match_rt_member_ident(source, &slice[1..]) {
            return RuntimeKnob::from_name(member).and_then(|knob| bool_knobs.get(&knob))
                == Some(&!expected);
        }
        return false;
    }
    if let Some(member) = match_rt_member_ident(source, slice) {
        return RuntimeKnob::from_name(member).and_then(|knob| bool_knobs.get(&knob))
            == Some(&expected);
    }
    false
}

fn is_provably_undefined_atom(
    source: &str,
    tok: jslex::Token,
    const_undefs: &[ConstUndefScope<'_>],
) -> bool {
    if tok.kind != TokenKind::Ident {
        return false;
    }
    let text = tok.text(source);
    if text == "undefined" {
        return true;
    }
    const_undefs
        .iter()
        .any(|s| s.name == text && tok.start >= s.scope_start_byte && tok.end <= s.scope_end_byte)
}

fn match_undefined_cmp(
    source: &str,
    slice: &[jslex::Token],
    op: &str,
    const_undefs: &[ConstUndefScope<'_>],
) -> bool {
    slice.len() == 3
        && slice[1].kind == TokenKind::Punct
        && slice[1].text(source) == op
        && is_provably_undefined_atom(source, slice[0], const_undefs)
        && is_provably_undefined_atom(source, slice[2], const_undefs)
}

fn is_single_provably_true(source: &str, disj: &[jslex::Token], facts: PruneFacts<'_>) -> bool {
    let slice = strip_enclosing_parens(source, disj);
    if slice.len() == 1 && slice[0].kind == TokenKind::Ident && slice[0].text(source) == "true" {
        return true;
    }
    if !slice.is_empty() && slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        let rest = strip_enclosing_parens(source, &slice[1..]);
        if (rest.len() == 1 && rest[0].kind == TokenKind::Ident && rest[0].text(source) == "false")
            || is_false_flag_ident(source, rest, facts.false_flags)
        {
            return true;
        }
    }
    match_elided_null_cmp(source, slice, "===", facts.elided)
        || match_bool_knob(source, slice, true, facts.bool_knobs)
        || match_undefined_cmp(source, slice, "===", facts.const_undefs)
}

fn is_single_provably_false(source: &str, conj: &[jslex::Token], facts: PruneFacts<'_>) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    if slice.len() == 1 && slice[0].kind == TokenKind::Ident && slice[0].text(source) == "false" {
        return true;
    }
    if !slice.is_empty() && slice[0].kind == TokenKind::Punct && slice[0].text(source) == "!" {
        let rest = strip_enclosing_parens(source, &slice[1..]);
        if rest.len() == 1 && rest[0].kind == TokenKind::Ident && rest[0].text(source) == "true" {
            return true;
        }
    }
    is_false_flag_ident(source, slice, facts.false_flags)
        || is_elided_not_null_check(source, slice, facts.elided)
        || match_bool_knob(source, slice, false, facts.bool_knobs)
        || match_undefined_cmp(source, slice, "!==", facts.const_undefs)
}

fn cond_is_provably_true(source: &str, cond: &[jslex::Token], facts: PruneFacts<'_>) -> bool {
    cond_is_provably_true_inner(source, cond, facts, false, 0)
}

fn cond_is_provably_boolean_true(
    source: &str,
    cond: &[jslex::Token],
    facts: PruneFacts<'_>,
) -> bool {
    cond_is_provably_true_inner(source, cond, facts, true, 0)
}

fn cond_is_provably_true_inner(
    source: &str,
    cond: &[jslex::Token],
    facts: PruneFacts<'_>,
    require_boolean_result: bool,
    rec_depth: u8,
) -> bool {
    if rec_depth >= 12 {
        return false;
    }
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return false;
    }
    let mut depth = DelimDepth::default();
    let mut or_splits = Vec::new();
    let mut and_splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "||" {
                or_splits.push(idx);
            } else if text == "&&" {
                and_splits.push(idx);
            } else if matches!(text, "??" | "?" | ":" | "," | ";")
                || (is_assign_or_update_punct(text) && !matches!(text, "++" | "--"))
            {
                return false;
            }
        }
        depth.step(tok.kind, text);
    }

    if !and_splits.is_empty() && or_splits.is_empty() {
        let mut start = 0usize;
        let last_idx = and_splits.len();
        and_splits.push(cond.len());
        for (part_i, end) in and_splits.into_iter().enumerate() {
            let part = &cond[start..end];
            start = end + 1;
            let need_bool = require_boolean_result && part_i == last_idx;
            if !cond_is_provably_true_inner(source, part, facts, need_bool, rec_depth + 1)
                || !conjunct_is_side_effect_free(source, part)
            {
                return false;
            }
        }
        return true;
    }
    if !and_splits.is_empty() {
        return false;
    }

    let mut start = 0usize;
    let mut end_indices = or_splits;
    let had_or = !end_indices.is_empty();
    end_indices.push(cond.len());
    for end in end_indices {
        let disj = &cond[start..end];
        start = end + 1;
        if is_single_provably_true(source, disj, facts)
            || (had_or
                && cond_is_provably_true_inner(
                    source,
                    disj,
                    facts,
                    require_boolean_result,
                    rec_depth + 1,
                ))
        {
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

fn cond_is_provably_false(source: &str, cond: &[jslex::Token], facts: PruneFacts<'_>) -> bool {
    cond_is_provably_false_inner(source, cond, facts, false, 0)
}

/// Like [`cond_is_provably_false`], but additionally guarantees the JS expression evaluates to
/// the exact boolean value `false` (never a non-boolean falsy value like `0`/`null`/`undefined`),
/// making it safe to fold in value positions (`return <expr>;`, `(<expr>)`).
fn cond_is_provably_boolean_false(
    source: &str,
    cond: &[jslex::Token],
    facts: PruneFacts<'_>,
) -> bool {
    cond_is_provably_false_inner(source, cond, facts, true, 0)
}

fn cond_is_provably_false_inner(
    source: &str,
    cond: &[jslex::Token],
    facts: PruneFacts<'_>,
    require_boolean_result: bool,
    rec_depth: u8,
) -> bool {
    if rec_depth >= 12 {
        return false;
    }
    let cond = strip_enclosing_parens(source, cond);
    if cond.is_empty() {
        return false;
    }
    let mut depth = DelimDepth::default();
    let mut and_splits = Vec::new();
    let mut or_splits = Vec::new();
    for (idx, tok) in cond.iter().enumerate() {
        let text = tok.text(source);
        if depth.is_zero() && tok.kind == TokenKind::Punct {
            if text == "&&" {
                and_splits.push(idx);
            } else if text == "||" {
                or_splits.push(idx);
            } else if matches!(text, "??" | "?" | ":" | "," | ";")
                || (is_assign_or_update_punct(text) && !matches!(text, "++" | "--"))
            {
                return false;
            }
        }
        depth.step(tok.kind, text);
    }

    if !or_splits.is_empty() && and_splits.is_empty() {
        let mut start = 0usize;
        let last_idx = or_splits.len();
        or_splits.push(cond.len());
        for (part_i, end) in or_splits.into_iter().enumerate() {
            let part = &cond[start..end];
            start = end + 1;
            let need_bool = require_boolean_result && part_i == last_idx;
            if !cond_is_provably_false_inner(source, part, facts, need_bool, rec_depth + 1)
                || !conjunct_is_side_effect_free(source, part)
            {
                return false;
            }
        }
        return true;
    }
    if !or_splits.is_empty() {
        return false;
    }

    let mut start = 0usize;
    let mut end_indices = and_splits;
    let had_and = !end_indices.is_empty();
    end_indices.push(cond.len());
    for end in end_indices {
        let conj = &cond[start..end];
        start = end + 1;
        if is_single_provably_false(source, conj, facts)
            || (had_and
                && cond_is_provably_false_inner(
                    source,
                    conj,
                    facts,
                    require_boolean_result,
                    rec_depth + 1,
                ))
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

fn is_elided_not_null_check(
    source: &str,
    conj: &[jslex::Token],
    elided: &BTreeSet<ShimHelper>,
) -> bool {
    let slice = strip_enclosing_parens(source, conj);
    match_elided_null_cmp(source, slice, "!==", elided)
}

fn conjunct_is_side_effect_free(source: &str, conj: &[jslex::Token]) -> bool {
    if conj.is_empty() {
        return false;
    }
    for (idx, tok) in conj.iter().enumerate() {
        let text = tok.text(source);
        if tok.kind == TokenKind::Punct {
            if text == "=>" || is_assign_or_update_punct(text) {
                return false;
            }
            if text == "(" {
                // Allow grouping parentheses `(...)`, while rejecting call expressions `f(...)` /
                // `a[i](...)` / `(...)()`.
                let is_grouping = idx == 0 || {
                    let prev = conj[idx - 1];
                    let prev_text = prev.text(source);
                    (prev.kind == TokenKind::Punct && !matches!(prev_text, ")" | "]"))
                        || (prev.kind == TokenKind::Ident
                            && matches!(prev_text, "typeof" | "void" | "in" | "instanceof"))
                };
                if !is_grouping {
                    return false;
                }
            }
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
