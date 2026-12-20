//! Direct JIR-S → JavaScript `dev` emitter (`!opts.is_optimized()`).
//!
//! Bypasses SSA construction, expression fusion, CFG structurization, `JsCx`, and `jsast` heap AST
//! allocation for eligible unoptimized functions, streaming flat JavaScript text directly from
//! [`FnBody`]. Any unsupported or subtle construct returns [`FastDevOutcome::Fallback`] so the full
//! JIR-R pipeline handles it cleanly with zero silent miscompilations.

mod cfg;
mod expr;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use mires_jsast::jsast::{Loc, Mapping};
use mires_jsast::sourcemap::item_map;
use mires_object::ident::{
    is_plain_ident, is_reserved, sanitize_ident, write_js_string, write_utf16_js_string,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemMap, JsName, LinkItem, Zombie};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, Origin, OriginTable, SourceFact};
use mires_object::jir::semantic::{
    AggregateKind, AssertMessage, BinaryOp, BodySemantic, Call, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, LocalId, LocalRole, Operand, OperandKind, Place,
    Projection, Rvalue, StandardOperation, StatementKind, TerminateReason, Terminator, UnaryOp,
    Unwind,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, EnumRepr, EnumTagLayout, FieldKey, FloatWidth, IntRepr, IntWidth,
    NominalAbi, PinnedBoundary, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use mires_object::opts::Opts;

use crate::lower::js::emit::names_lang_fn;
use crate::lower::js::host::{self, DropGlueIndex, ItemIndex};
use crate::lower::js::value;

const MAX_TYPE_DEPTH: usize = 64;
const MAX_CONST_DEPTH: usize = 64;
const MAX_CLONE_DEPTH: usize = 32;
const MAX_CLONE_VARIANTS: usize = 8;

/// Inputs required to attempt fast direct `dev` JavaScript emission for one JIR-S function.
pub(crate) struct FastDevInput<'a> {
    pub(crate) name: &'a JsName,
    pub(crate) body: &'a FnBody,
    pub(crate) interns: &'a Interns,
    pub(crate) origins: Option<&'a OriginTable>,
    pub(crate) table: &'a TypeTable,
    pub(crate) items: &'a ItemIndex,
    #[expect(
        dead_code,
        reason = "carried on FastDevInput for driver.rs LowerInput parity and future drop-glue extensions"
    )]
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) opts: &'a Opts,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
    pub(crate) link_table: &'a BTreeMap<JsName, LinkItem>,
}

/// Emitted JavaScript declaration and linker metadata produced by [`try_lower_fn`].
pub(crate) struct FastDevItem {
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) zombies: Vec<Zombie>,
    pub(crate) bigints: BTreeSet<String>,
}

/// Result of attempting fast direct `dev` emission.
pub(crate) enum FastDevOutcome {
    Emitted(FastDevItem),
    Fallback,
}

/// Attempts direct JIR-S → JavaScript emission for an unoptimized `dev` function.
///
/// Returns [`FastDevOutcome::Fallback`] on any construct that requires the full JIR-R pipeline.
pub(crate) fn try_lower_fn(input: &FastDevInput<'_>) -> FastDevOutcome {
    if input.opts.is_optimized() || !input.opts.fast_dev {
        return FastDevOutcome::Fallback;
    }
    let Some(analysis) = analyze_and_screen(input) else {
        return FastDevOutcome::Fallback;
    };
    match emit_function(input, &analysis) {
        Some(item) => FastDevOutcome::Emitted(item),
        None => FastDevOutcome::Fallback,
    }
}

/// Resolved field keys of `core::panic::Location` when unambiguous in `TypeTable`.
#[derive(Clone, Debug)]
pub(super) struct LocationKeys {
    pub(super) file_key: String,
    pub(super) file_is_mut_str: bool,
    pub(super) line_key: String,
    pub(super) col_key: String,
}

/// How a `#[track_caller]` location argument is emitted at an `Assert` or `Call` site.
#[derive(Clone, Debug)]
pub(super) enum LocArg {
    /// Forward the enclosing `#[track_caller]` function's `$loc` parameter.
    Forward,
    /// Emit a concrete `core::panic::Location` constant (or hoisted `loc$h*` reference).
    Site(SourceFact),
}

/// How an `Assert` terminator emits its failure branch.
#[derive(Clone, Debug)]
pub(super) enum AssertPlan {
    /// No panic lang item in `summary.deps`: emit `__rt.js_abort(<msg>)`.
    Abort(&'static str),
    /// Resolved unique panic lang item + trailing `Location` argument.
    LangCall { panic_fn: JsName, loc: LocArg },
}

/// Pre-screened per-function lowering plan produced in one linear pass over reachable blocks.
pub(super) struct Analysis {
    pub(super) reachable: Vec<mires_object::jir::semantic::BlockId>,
    pub(super) has_self_loop: bool,
    pub(super) has_unwind_cleanup: bool,
    pub(super) stmt_bases: Vec<usize>,
    pub(super) boxed_locals: IndexVec<LocalId, bool>,
    pub(super) indirect_borrowed: IndexVec<LocalId, bool>,
    pub(super) needs_fresh_container: IndexVec<LocalId, bool>,
    pub(super) local_names: IndexVec<LocalId, String>,
    pub(super) spread_param_names: Vec<String>,
    pub(super) reserved_names: BTreeSet<String>,
    pub(super) assert_plans: BTreeMap<mires_object::jir::semantic::BlockId, AssertPlan>,
    pub(super) call_loc_plans: BTreeMap<mires_object::jir::semantic::BlockId, LocArg>,
    pub(super) location_keys: Option<LocationKeys>,
}

/// Direct string emitter holding output buffers, outgoing references, temps, and source mappings.
pub(super) struct Emitter<'a> {
    pub(super) input: &'a FastDevInput<'a>,
    pub(super) analysis: &'a Analysis,
    pub(super) out: String,
    pub(super) refs: BTreeSet<JsName>,
    pub(super) bigints: BTreeSet<String>,
    pub(super) temps: Vec<String>,
    pub(super) raw_maps: Vec<(usize, Loc, Option<String>)>,
    last_loc: Option<Loc>,
    loc_files: BTreeMap<StrId, Arc<str>>,
}

impl<'a> Emitter<'a> {
    pub(super) fn new(input: &'a FastDevInput<'a>, analysis: &'a Analysis, cap: usize) -> Self {
        Self {
            input,
            analysis,
            out: String::with_capacity(cap),
            refs: BTreeSet::new(),
            bigints: BTreeSet::new(),
            temps: Vec::new(),
            raw_maps: Vec::new(),
            last_loc: None,
            loc_files: BTreeMap::new(),
        }
    }

    #[inline]
    pub(super) fn record_ref(&mut self, name: &str) {
        if !name.is_empty() && name != self.input.name.as_str() && !self.refs.contains(name) {
            self.refs.insert(JsName::new(name.to_owned()));
        }
    }

    #[inline]
    pub(super) fn record_rt(&mut self) {
        self.record_ref(crate::link::SHIM_NAMESPACE);
    }

    /// Allocates a collision-free hoisted `$tN` temporary declared in the function prologue.
    pub(super) fn alloc_temp(&mut self) -> String {
        let base = format!("$t{}", self.temps.len());
        let mut name = base.clone();
        let mut suffix = 0usize;
        while self.analysis.reserved_names.contains(&name) {
            suffix += 1;
            name = format!("{base}${suffix}");
        }
        self.temps.push(name.clone());
        name
    }

    /// Records a source-map entry at the current output byte offset when `source_map` is enabled.
    pub(super) fn record_origin(&mut self, origin: Option<&Origin>) {
        if !self.input.opts.source_map {
            return;
        }
        let Some(fact) = origin
            .and_then(|o| o.source)
            .and_then(|id| self.input.interns.source_fact(id))
        else {
            return;
        };
        let Some(loc) = self.fact_to_loc(fact) else {
            return;
        };
        if self.last_loc.as_ref() == Some(&loc) {
            return;
        }
        self.last_loc = Some(loc.clone());
        self.raw_maps.push((self.out.len(), loc, None));
    }

    pub(super) fn fact_to_loc(&mut self, fact: &SourceFact) -> Option<Loc> {
        if let Some(cached) = self.loc_files.get(&fact.file) {
            if cached.is_empty() {
                return None;
            }
            return Some(Loc {
                file: Arc::clone(cached),
                line: fact.line,
                col: fact.col,
            });
        }
        let raw = self.input.interns.str(fact.file)?;
        let file: Arc<str> = Arc::from(raw);
        self.loc_files.insert(fact.file, Arc::clone(&file));
        if file.is_empty() {
            return None;
        }
        Some(Loc {
            file,
            line: fact.line,
            col: fact.col,
        })
    }

    #[inline]
    pub(super) fn local_name(&self, local: LocalId) -> &str {
        self.analysis.local_names[local].as_str()
    }

    #[inline]
    pub(super) fn is_boxed(&self, local: LocalId) -> bool {
        self.analysis.boxed_locals[local]
    }
}

pub(super) fn summary_deps<'a>(input: &'a FastDevInput<'a>) -> &'a [JsName] {
    input
        .link_table
        .get(input.name)
        .and_then(|item| item.jir.summary())
        .map_or(&[], |s| s.deps.as_slice())
}

pub(super) fn debug_path<'a>(input: &'a FastDevInput<'a>) -> &'a str {
    if let Some(item) = input.link_table.get(input.name) {
        if !item.debug_path.is_empty() {
            return item.debug_path.as_str();
        }
    }
    if let Some(origins) = input.origins {
        if let Some(path) = input.interns.str(origins.item_path) {
            return path;
        }
    }
    input.name.as_str()
}

fn emit_function(input: &FastDevInput<'_>, analysis: &Analysis) -> Option<FastDevItem> {
    let estimated = 128 + analysis.reachable.len() * 96 + input.body.locals.len() * 12;
    let mut body_em = Emitter::new(input, analysis, estimated);
    cfg::emit_body(&mut body_em)?;

    // Build header + declarations + hoisted temps, then splice the body buffer and shift mappings.
    let mut header = String::with_capacity(body_em.out.len() + 256);
    let mut all_raw: Vec<(usize, Loc, Option<String>)> = Vec::new();
    let dpath = debug_path(input);

    if input.opts.comments && !dpath.is_empty() {
        header.push_str("// ");
        for ch in dpath.chars() {
            if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                header.push(' ');
            } else {
                header.push(ch);
            }
        }
        header.push('\n');
    }

    if input.opts.source_map {
        if let Some(root_loc) = input
            .origins
            .and_then(|o| o.root)
            .and_then(|id| input.interns.source_fact(id))
            .and_then(|fact| body_em.fact_to_loc(fact))
        {
            let name = (!dpath.is_empty()).then(|| dpath.to_owned());
            all_raw.push((header.len(), root_loc, name));
        }
    }

    header.push_str("function ");
    header.push_str(input.name.as_str());
    header.push('(');
    let arg_count = input.body.signature.arguments.len();
    let spread = input.body.signature.abi.spread;
    let mut param_emitted = false;
    for i in 0..arg_count {
        let local = LocalId(1 + i as u32);
        if spread.is_some_and(|s| s.local == local) {
            for sp_name in &analysis.spread_param_names {
                if param_emitted {
                    header.push_str(", ");
                }
                header.push_str(sp_name);
                param_emitted = true;
            }
        } else {
            if param_emitted {
                header.push_str(", ");
            }
            header.push_str(analysis.local_names[local].as_str());
            param_emitted = true;
        }
    }
    if input.body.signature.abi.caller_location {
        if param_emitted {
            header.push_str(", ");
        }
        header.push_str("$loc");
    }
    header.push_str(") {\n");

    // Reassemble `"rust-call"` spread tuple argument before any body statement runs.
    if let Some(sp) = spread {
        if !input.table.is_zst(input.body.locals[sp.local].ty) {
            let name = analysis.local_names[sp.local].as_str();
            let elems = analysis.spread_param_names.join(", ");
            if analysis.boxed_locals[sp.local] {
                let _ = writeln!(header, "  let {name} = [[{elems}]];");
            } else {
                let _ = writeln!(header, "  let {name} = [{elems}];");
            }
        }
    }

    // Box direct bare-borrowed parameters before any body statement runs.
    for i in 0..arg_count {
        let local = LocalId(1 + i as u32);
        if spread.is_some_and(|s| s.local == local) {
            continue;
        }
        if analysis.boxed_locals[local] {
            let name = analysis.local_names[local].as_str();
            if value::float_bits(input.table, input.body.locals[local].ty).is_some() {
                let _ = writeln!(
                    header,
                    "  {{ const $fp = {name}; {name} = [undefined]; {name}[0] = $fp; }}"
                );
            } else {
                let _ = writeln!(header, "  {name} = [{name}];");
            }
        }
    }

    // Declare non-argument locals (Return + Temporaries).
    let mut plain_decls: Vec<&str> = Vec::new();
    let mut init_decls: Vec<(&str, String)> = Vec::new();
    for (local, decl) in input.body.locals.iter_enumerated() {
        if decl.role == LocalRole::Argument {
            continue;
        }
        if input.table.is_zst(decl.ty) {
            continue;
        }
        let name = analysis.local_names[local].as_str();
        if analysis.boxed_locals[local] {
            let init = if value::float_bits(input.table, decl.ty).is_some() {
                "[undefined]"
            } else {
                "[]"
            };
            init_decls.push((name, init.to_owned()));
        } else if analysis.needs_fresh_container[local] {
            let init = expr::fresh_container_expr(&mut body_em, decl.ty)?;
            init_decls.push((name, init));
        } else {
            plain_decls.push(name);
        }
    }

    // Hoisted exception slot for unwind cleanup landing pads, plus body temporaries.
    if analysis.has_unwind_cleanup {
        plain_decls.push("$ex");
    }
    for temp in &body_em.temps {
        plain_decls.push(temp.as_str());
    }

    if !plain_decls.is_empty() {
        header.push_str("  let ");
        for (i, name) in plain_decls.iter().enumerate() {
            if i > 0 {
                header.push_str(", ");
            }
            header.push_str(name);
        }
        header.push_str(";\n");
    }
    for (name, init) in init_decls {
        let _ = writeln!(header, "  let {name} = {init};");
    }

    let body_offset = header.len();
    header.push_str(&body_em.out);
    header.push_str("}\n");

    if input.opts.source_map {
        for (off, loc, name) in body_em.raw_maps {
            all_raw.push((body_offset + off, loc, name));
        }
    }

    let map = if input.opts.source_map && !all_raw.is_empty() {
        item_map(resolve_offsets(&header, all_raw))
    } else {
        ItemMap::default()
    };

    Some(FastDevItem {
        js: header,
        refs: body_em.refs,
        map,
        zombies: Vec::new(),
        bigints: body_em.bigints,
    })
}

/// Resolves monotonic byte offsets into UTF-16 source-map [`Mapping`] records in one linear pass,
/// matching `mires_jsast::jsast::print::resolve_offsets`.
fn resolve_offsets(out: &str, raw: Vec<(usize, Loc, Option<String>)>) -> Vec<Mapping> {
    let mut mappings = Vec::with_capacity(raw.len());
    let mut cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    for (offset, loc, name) in raw {
        let offset = offset.min(out.len());
        while cursor < offset {
            let ch = out[cursor..]
                .chars()
                .next()
                .expect("offset is a UTF-8 character boundary");
            cursor += ch.len_utf8();
            if ch == '\n' {
                line += 1;
                col = 0;
            } else {
                col += ch.len_utf16() as u32;
            }
        }
        mappings.push(Mapping {
            gen_line: line,
            gen_col: col,
            loc,
            name,
        });
    }
    mappings
}

// ---------------------------------------------------------------------------------------------
// Pre-screen eligibility and local analysis (O(|blocks| + |stmts| + |locals|))
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct LocalUsage {
    direct_bare_borrowed: bool,
    indirect_borrowed: bool,
    whole_writes: u32,
    proj_writes: u32,
    deep_proj_write: bool,
    whole_moves: u32,
    has_storage_live: bool,
}

fn is_global_box_type(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|desc| {
        desc.candidate() == RepresentationCandidate::Box
            && desc.abi() == NominalAbi::Rust
            && desc.allocator() == AllocatorIdentity::Global
            && desc.boundary() == PinnedBoundary::None
            && desc.layout.is_sized()
            && !desc.layout.is_zst()
    })
}

fn is_potential_self_tail_call(body: &FnBody, table: &TypeTable, call: &Call) -> bool {
    if call.arguments.len() != body.signature.arguments.len()
        || !call.destination.projection.is_empty()
    {
        return false;
    }
    if let Unwind::Cleanup(mut unw_bb) = call.unwind {
        let mut unw_hops = 0usize;
        loop {
            if unw_hops >= 8 {
                return false;
            }
            unw_hops += 1;
            let Some(block) = body.blocks.get(unw_bb) else {
                return false;
            };
            if !block.statements.iter().all(|stmt| {
                matches!(
                    stmt.kind,
                    StatementKind::Nop
                        | StatementKind::StorageLive(_)
                        | StatementKind::StorageDead(_)
                )
            }) {
                return false;
            }
            match &block.terminator {
                Terminator::UnwindResume | Terminator::Unreachable => break,
                Terminator::Goto(target)
                | Terminator::Drop {
                    glue: DropGlue::None,
                    target,
                    ..
                } => unw_bb = *target,
                _ => return false,
            }
        }
    }
    let Some(mut cur) = call.target else {
        return false;
    };
    let mut carried = call.destination.local;
    let unit_ret = table.is_zst(body.signature.result);
    let mut visited = BTreeSet::new();
    for _ in 0..16 {
        if !visited.insert(cur) {
            return false;
        }
        let Some(block) = body.blocks.get(cur) else {
            return false;
        };
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Nop
                | StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_) => {}
                StatementKind::Assign { destination, value }
                    if destination.projection.is_empty() =>
                {
                    match value {
                        Rvalue::Use(Operand {
                            kind: OperandKind::Copy(src) | OperandKind::Move(src),
                            ..
                        }) if src.projection.is_empty() && src.local == carried => {
                            carried = destination.local;
                        }
                        Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::ZeroSized),
                            ..
                        }) if unit_ret => {}
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        match &block.terminator {
            Terminator::Return => return unit_ret || carried == LocalId(0),
            Terminator::Goto(target)
            | Terminator::Drop {
                glue: DropGlue::None,
                target,
                ..
            } => cur = *target,
            _ => return false,
        }
    }
    false
}

fn analyze_and_screen(input: &FastDevInput<'_>) -> Option<Analysis> {
    let body = input.body;
    let table = input.table;
    let _opts = input.opts;

    let semantic_ok = match body.semantic {
        BodySemantic::Ordinary | BodySemantic::StdContainerDrop => true,
        BodySemantic::DropGlue { ty, .. } => !is_global_box_type(table, ty),
        BodySemantic::Standard(op) => !matches!(
            op,
            StandardOperation::F64FromStr
                | StandardOperation::F32FromStr
                | StandardOperation::SliceSort
        ),
        _ => false,
    };
    if !semantic_ok {
        return None;
    }
    if input.track_panic_unwind && body.semantic == BodySemantic::PanicImpl {
        return None;
    }
    if body.blocks.is_empty() || body.locals.is_empty() {
        return None;
    }

    // Validate local layout: LocalId(0) is Return, LocalId(1..=arg_count) are Arguments.
    let arg_count = body.signature.arguments.len();
    if body.locals.len() < 1 + arg_count {
        return None;
    }
    if body.locals[LocalId(0)].role != LocalRole::Return {
        return None;
    }
    for (local, decl) in body.locals.iter_enumerated() {
        let idx = local.0 as usize;
        let expected_arg = idx >= 1 && idx <= arg_count;
        if expected_arg && decl.role != LocalRole::Argument {
            return None;
        }
        if !expected_arg && decl.role == LocalRole::Argument {
            return None;
        }
    }

    // Validate `"rust-call"` spread tuple argument if present (matching `ssa/mod.rs:1254`).
    if let Some(spread) = body.signature.abi.spread {
        let decl = body.locals.get(spread.local)?;
        if decl.role != LocalRole::Argument {
            return None;
        }
        let TypeKind::Tuple(elements) = &table.get(decl.ty)?.kind else {
            return None;
        };
        if elements.len() != usize::from(spread.arity) {
            return None;
        }
    }

    let (reachable, has_self_loop, has_unwind_cleanup) = cfg::compute_reachable(body)?;

    // Block-major statement base offsets for OriginTable::statements indexing.
    let mut stmt_bases = Vec::with_capacity(body.blocks.len());
    let mut stmt_cursor = 0usize;
    for block in &body.blocks {
        stmt_bases.push(stmt_cursor);
        stmt_cursor += block.statements.len();
    }

    // Screen signature and local types using a memoized checked set.
    let mut screened_types = BTreeSet::new();
    screen_type(input, body.signature.result, &mut screened_types)?;
    for &arg_ty in &body.signature.arguments {
        screen_type(input, arg_ty, &mut screened_types)?;
    }
    for decl in &body.locals {
        screen_type(input, decl.ty, &mut screened_types)?;
    }

    let mut usage: IndexVec<LocalId, LocalUsage> =
        IndexVec::from_fn(body.locals.len(), |_| LocalUsage::default());
    let mut referenced_globals = BTreeSet::new();
    let mut assert_plans = BTreeMap::new();
    let mut call_loc_plans = BTreeMap::new();
    let mut location_keys: Option<LocationKeys> = None;
    let mut location_keys_computed = false;
    let is_single_block = reachable.len() == 1 && !has_self_loop && !has_unwind_cleanup;

    for &bb in &reachable {
        screen_block(
            input,
            bb,
            has_unwind_cleanup,
            &mut screened_types,
            &mut usage,
            &mut referenced_globals,
            &mut assert_plans,
            &mut call_loc_plans,
            &mut location_keys,
            &mut location_keys_computed,
        )?;
    }

    // Finalize local boxing, fresh-container needs, and soundness bailouts.
    let mut boxed_locals = IndexVec::from_elem(false, body.locals.len());
    let mut indirect_borrowed = IndexVec::from_elem(false, body.locals.len());
    let mut needs_fresh_container = IndexVec::from_elem(false, body.locals.len());

    for (local, decl) in body.locals.iter_enumerated() {
        let u = &usage[local];
        let is_indirect = table.is_indirect(decl.ty);
        if is_indirect {
            indirect_borrowed[local] = u.indirect_borrowed;
            // Identity-preservation bailout: an indirect local that is borrowed and overwritten
            // whole more than once (or argument overwritten whole, or mixed whole + proj write)
            // may require `__rt.overwrite` identity preservation handled by full SSA.
            if u.indirect_borrowed
                && (u.whole_writes > 1
                    || (decl.role == LocalRole::Argument && u.whole_writes > 0)
                    || (u.whole_writes > 0 && u.proj_writes > 0))
            {
                return None;
            }
            // Nested field-by-field assembly (`_0.a.b = v`) on an uninitialized non-argument local
            // needs recursive container initialization; fall back cleanly.
            if u.deep_proj_write && decl.role != LocalRole::Argument && u.whole_writes == 0 {
                return None;
            }
            if u.proj_writes > 0 {
                // Multi-block in-place assembly that also moves the local whole without
                // `StorageLive` could re-mutate an already moved object across loop iterations.
                if !is_single_block && u.whole_moves > 0 && !u.has_storage_live {
                    return None;
                }
                if decl.role != LocalRole::Argument {
                    // Verify `fresh_container` exists for this indirect type.
                    if !supports_fresh_container(table, decl.ty) {
                        return None;
                    }
                    needs_fresh_container[local] = true;
                }
            }
        } else if u.direct_bare_borrowed && !table.is_zst(decl.ty) {
            boxed_locals[local] = true;
        }
    }

    let (local_names, spread_param_names, reserved_names) =
        allocate_local_names(input, &referenced_globals);

    Some(Analysis {
        reachable,
        has_self_loop,
        has_unwind_cleanup,
        stmt_bases,
        boxed_locals,
        indirect_borrowed,
        needs_fresh_container,
        local_names,
        spread_param_names,
        reserved_names,
        assert_plans,
        call_loc_plans,
        location_keys,
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PlaceAccess {
    Read,
    Write,
    SetDiscriminant,
    Borrow { mutable: bool },
    RawPtr { mutable: bool },
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-block pre-screen helper threading shared screening accumulators"
)]
fn screen_block(
    input: &FastDevInput<'_>,
    bb: mires_object::jir::semantic::BlockId,
    has_unwind_cleanup: bool,
    screened_types: &mut BTreeSet<TypeId>,
    usage: &mut IndexVec<LocalId, LocalUsage>,
    referenced_globals: &mut BTreeSet<String>,
    assert_plans: &mut BTreeMap<mires_object::jir::semantic::BlockId, AssertPlan>,
    call_loc_plans: &mut BTreeMap<mires_object::jir::semantic::BlockId, LocArg>,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
) -> Option<()> {
    let body = input.body;
    let table = input.table;
    let interns = input.interns;
    let block = &body.blocks[bb];
    let mut moved_since_init: BTreeSet<LocalId> = BTreeSet::new();

    for stmt in &block.statements {
        match &stmt.kind {
            StatementKind::Nop | StatementKind::StorageDead(_) => {}
            StatementKind::StorageLive(local) => {
                body.locals.get(*local)?;
                usage[*local].has_storage_live = true;
                moved_since_init.remove(local);
            }
            StatementKind::Assume(op) => {
                screen_operand(
                    input,
                    op,
                    screened_types,
                    usage,
                    referenced_globals,
                    &mut moved_since_init,
                )?;
            }
            StatementKind::CopyNonOverlapping { .. } => return None,
            StatementKind::Assign { destination, value } => {
                screen_place(
                    input,
                    destination,
                    PlaceAccess::Write,
                    screened_types,
                    usage,
                    &mut moved_since_init,
                )?;
                screen_rvalue(
                    input,
                    value,
                    destination.ty,
                    screened_types,
                    usage,
                    referenced_globals,
                    &mut moved_since_init,
                )?;
            }
            StatementKind::SetDiscriminant { place, variant } => {
                screen_place(
                    input,
                    place,
                    PlaceAccess::SetDiscriminant,
                    screened_types,
                    usage,
                    &mut moved_since_init,
                )?;
                let peeled = table.peeled(place.ty);
                let repr = table.enum_repr(peeled)?;
                if !matches!(repr, EnumRepr::Number { .. } | EnumRepr::Tag { .. }) {
                    return None;
                }
                if (*variant as usize) >= table.variants(peeled).len() {
                    return None;
                }
            }
        }
    }

    match &block.terminator {
        Terminator::Goto(_)
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => {}
        Terminator::UnwindResume | Terminator::UnwindTerminate(TerminateReason::Abi) => {
            if !has_unwind_cleanup {
                return None;
            }
        }
        Terminator::UnwindTerminate(TerminateReason::InCleanup) => return None,
        Terminator::Switch { discriminant, .. } => {
            screen_operand(
                input,
                discriminant,
                screened_types,
                usage,
                referenced_globals,
                &mut moved_since_init,
            )?;
            let disc_ty = discriminant.ty;
            if !value::is_bool(table, disc_ty)
                && !value::is_char(table, disc_ty)
                && table.int_info(disc_ty).is_none()
            {
                return None;
            }
        }
        Terminator::Call(call) => {
            if let Some(loc_arg) = screen_call(
                input,
                bb,
                call,
                screened_types,
                usage,
                referenced_globals,
                location_keys,
                location_keys_computed,
                &mut moved_since_init,
            )? {
                call_loc_plans.insert(bb, loc_arg);
            }
        }
        Terminator::Drop {
            place,
            async_drop,
            glue,
            ..
        } => {
            if async_drop.is_some() {
                return None;
            }
            match glue {
                DropGlue::None => {
                    screen_place(
                        input,
                        place,
                        PlaceAccess::Read,
                        screened_types,
                        usage,
                        &mut moved_since_init,
                    )?;
                }
                DropGlue::Direct(direct) => {
                    let name = interns.str(direct.link_name)?;
                    if name.is_empty() {
                        return None;
                    }
                    referenced_globals.insert(name.to_owned());
                    screen_place(
                        input,
                        place,
                        PlaceAccess::Borrow { mutable: true },
                        screened_types,
                        usage,
                        &mut moved_since_init,
                    )?;
                }
                DropGlue::Dynamic => return None,
            }
        }
        Terminator::Assert {
            condition,
            message,
            track_caller,
            ..
        } => {
            screen_operand(
                input,
                condition,
                screened_types,
                usage,
                referenced_globals,
                &mut moved_since_init,
            )?;
            let mut ok = true;
            message.for_each_operand(|op| {
                if ok
                    && screen_operand(
                        input,
                        op,
                        screened_types,
                        usage,
                        referenced_globals,
                        &mut moved_since_init,
                    )
                    .is_none()
                {
                    ok = false;
                }
            });
            if !ok {
                return None;
            }
            let plan = resolve_assert_plan(
                input,
                bb,
                message,
                *track_caller,
                location_keys,
                location_keys_computed,
                referenced_globals,
            )?;
            assert_plans.insert(bb, plan);
        }
    }
    Some(())
}

fn supports_fresh_container(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        }) => true,
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        }) => matches!(
            table.enum_repr(peeled),
            Some(EnumRepr::Tag { fieldless: false })
        ),
        Some(TypeKind::Tuple(elems)) => !elems.is_empty(),
        Some(TypeKind::Closure { .. }) => true,
        Some(TypeKind::Array { length, .. }) => *length <= u64::from(u32::MAX),
        _ => false,
    }
}

/// Iteratively screens a type and its transitively reachable components against `fast_dev` limits.
fn screen_type(
    input: &FastDevInput<'_>,
    root_ty: TypeId,
    checked: &mut BTreeSet<TypeId>,
) -> Option<()> {
    let table = input.table;
    let interns = input.interns;
    let ecma_target = input.opts.ecma_target;
    let mut stack: Vec<(TypeId, usize)> = vec![(root_ty, 0)];

    while let Some((ty, depth)) = stack.pop() {
        if depth > MAX_TYPE_DEPTH {
            return None;
        }
        if checked.contains(&ty) {
            continue;
        }
        let desc = table.get(ty)?;
        // Reject specialized link-time enum representations and custom tag keys.
        if table.specialized_enum_repr(ty).is_some() || desc.tag_key().is_some() {
            return None;
        }
        // Reject transparent unions (`MaybeUninit<T>`) where `undefined` sentinel rules apply.
        if table.crosses_transparent_union(ty) {
            return None;
        }
        // Reject unsized-tail structs (DST structs).
        if table.unsized_tail(ty).is_some() {
            return None;
        }
        checked.insert(ty);

        if let Some(inner) = desc.js.transparent {
            stack.push((inner.ty, depth + 1));
            continue;
        }
        match &desc.kind {
            TypeKind::Bool | TypeKind::Char | TypeKind::Never => {}
            TypeKind::Integer { width, .. } => match width {
                IntWidth::W8 | IntWidth::W16 | IntWidth::W32 => {}
                IntWidth::W64 => {
                    if !ecma_target.supports_bigint_literals() {
                        return None;
                    }
                }
                IntWidth::W128 => return None,
            },
            TypeKind::Float(width) => match width {
                FloatWidth::F32 | FloatWidth::F64 => {}
                FloatWidth::F16 | FloatWidth::F128 => return None,
            },
            TypeKind::Str => {}
            TypeKind::Pattern(base) => {
                stack.push((*base, depth + 1));
            }
            TypeKind::Reference { pointee, mutable } => {
                if value::is_str(table, *pointee) && *mutable {
                    return None;
                }
                stack.push((*pointee, depth + 1));
            }
            TypeKind::Slice(elem) => {
                stack.push((*elem, depth + 1));
            }
            TypeKind::Array { element, .. } => {
                stack.push((*element, depth + 1));
            }
            TypeKind::Tuple(elems) => {
                for &e in elems {
                    stack.push((e, depth + 1));
                }
            }
            TypeKind::Closure { upvars, .. } => {
                for &e in upvars {
                    stack.push((e, depth + 1));
                }
            }
            TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Dynamic { .. } => {}
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } => {
                    for f in fields {
                        if let FieldKey::Name(id) = f.key {
                            if interns.str(id) == Some("__proto__") {
                                return None;
                            }
                        }
                        stack.push((f.ty, depth + 1));
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    let repr = table.enum_repr(ty)?;
                    match repr {
                        EnumRepr::Number { width, .. } => {
                            if width == IntWidth::W128
                                || (width == IntWidth::W64
                                    && !ecma_target.supports_bigint_literals())
                            {
                                return None;
                            }
                        }
                        EnumRepr::Tag { .. } => {}
                        EnumRepr::State
                        | EnumRepr::IntTag { .. }
                        | EnumRepr::NullNiche { .. }
                        | EnumRepr::SentinelNiche { .. }
                        | EnumRepr::ErrBox { .. } => return None,
                    }
                    for v in variants {
                        for f in &v.fields {
                            if let FieldKey::Name(id) = f.key {
                                if interns.str(id) == Some("__proto__") {
                                    return None;
                                }
                            }
                            stack.push((f.ty, depth + 1));
                        }
                    }
                }
                AdtKind::Union { .. } | AdtKind::Opaque => return None,
            },
            TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque => return None,
        }
    }
    Some(())
}

/// Verifies that deep cloning `root_ty` inline never needs synthesized `$__mires_clone_*` helpers
/// (i.e., every transitively cloned indirect enum has `<= 8` variants and bounded nesting depth).
fn can_inline_clone(table: &TypeTable, root_ty: TypeId) -> bool {
    let mut stack: Vec<(TypeId, usize)> = vec![(root_ty, 0)];
    while let Some((ty, depth)) = stack.pop() {
        if depth > MAX_CLONE_DEPTH {
            return false;
        }
        if !table.needs_clone(ty) {
            continue;
        }
        let peeled = table.peeled(ty);
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    if !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty) {
                        stack.push((f.ty, depth + 1));
                    }
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !matches!(
                    table.enum_repr(peeled),
                    Some(EnumRepr::Tag { fieldless: false })
                ) {
                    return false;
                }
                if variants.len() > MAX_CLONE_VARIANTS {
                    return false;
                }
                for v in variants {
                    for f in &v.fields {
                        if !matches!(f.key, FieldKey::Transparent) && table.needs_clone(f.ty) {
                            stack.push((f.ty, depth + 1));
                        }
                    }
                }
            }
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                for &e in elems {
                    if table.needs_clone(e) {
                        stack.push((e, depth + 1));
                    }
                }
            }
            TypeKind::Array { element, .. } => {
                if table.needs_clone(*element) {
                    stack.push((*element, depth + 1));
                }
            }
            _ => return false,
        }
    }
    true
}

fn screen_deref_projection(
    input: &FastDevInput<'_>,
    cur_ty: TypeId,
    is_last: bool,
    access: PlaceAccess,
) -> Option<TypeId> {
    let table = input.table;
    let peeled = table.peeled(cur_ty);
    match table.get(peeled)?.kind {
        TypeKind::Reference { pointee, mutable } => {
            if value::is_str(table, pointee) {
                // Allow `&*s` (shared reborrow) or `&raw const *s` on shared `&str`.
                let ok = !mutable
                    && is_last
                    && matches!(
                        access,
                        PlaceAccess::Borrow { mutable: false }
                            | PlaceAccess::RawPtr { mutable: false }
                    );
                if !ok {
                    return None;
                }
            } else if matches!(
                table.get(table.peeled(pointee)).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            ) {
                // Allow reborrowing `&*d` / `&mut *d` or `&raw *d` on trait-object refs.
                if !is_last
                    || !matches!(
                        access,
                        PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                    )
                {
                    return None;
                }
            }
            Some(pointee)
        }
        TypeKind::RawPointer { pointee, .. } => {
            if table.unsized_tail(pointee).is_some() || table.crosses_transparent_union(pointee) {
                return None;
            }
            let pt_peeled = table.peeled(pointee);
            match table.get(pt_peeled)?.kind {
                TypeKind::Str => {
                    if !input.fat_str
                        || !is_last
                        || !matches!(
                            access,
                            PlaceAccess::Borrow { mutable: false }
                                | PlaceAccess::RawPtr { mutable: false }
                        )
                    {
                        return None;
                    }
                }
                TypeKind::Dynamic { .. } => {
                    if !is_last
                        || !matches!(
                            access,
                            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                        )
                    {
                        return None;
                    }
                }
                TypeKind::Slice(elem) => {
                    // Raw byte slices (`*const [u8]`/`*const [i8]`) use `JsPlace::ByteAt`
                    // (`__rt.read_byte_at`) under conservative `dev` `raw_byte_derefs`;
                    // allow `&raw *slice` / `&*slice`, fall back on indexing into raw byte slices.
                    let is_byte_elem = matches!(
                        table.get(table.peeled(elem)).map(|d| &d.kind),
                        Some(TypeKind::Integer {
                            width: IntWidth::W8,
                            ..
                        })
                    );
                    if is_byte_elem
                        && (!is_last
                            || !matches!(
                                access,
                                PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                            ))
                    {
                        return None;
                    }
                }
                TypeKind::Array { .. } => {
                    // Raw array derefs use `JsPlace::Array` (`__rt.read_array`/`write_array`).
                    return None;
                }
                _ => {
                    if !table.get(pt_peeled)?.layout.is_sized() {
                        return None;
                    }
                    if table.is_zst(pointee)
                        && matches!(
                            access,
                            PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
                        )
                    {
                        // ZST raw pointer deref preserves address (`JsPlace::Unit(value)`).
                        return None;
                    }
                    if is_last
                        && matches!(access, PlaceAccess::Borrow { .. })
                        && table.is_indirect(pointee)
                    {
                        // Borrowing `&*raw_ptr` / `&mut *raw_ptr` on indirect sized pointees
                        // needs SSA lowering's lazy POD slot materialization (`pod_init_ref`).
                        return None;
                    }
                }
            }
            Some(pointee)
        }
        _ => None,
    }
}

fn screen_place(
    input: &FastDevInput<'_>,
    place: &Place,
    access: PlaceAccess,
    screened_types: &mut BTreeSet<TypeId>,
    usage: &mut IndexVec<LocalId, LocalUsage>,
    moved_since_init: &mut BTreeSet<LocalId>,
) -> Option<()> {
    let table = input.table;
    let decl = input.body.locals.get(place.local)?;
    screen_type(input, place.ty, screened_types)?;

    let mut cur_ty = decl.ty;
    let mut cur_variant: Option<u32> = None;
    let mut saw_deref = false;
    let mut only_transparent_or_downcast = true;
    let mut real_steps_before_deref = 0usize;

    for (step_idx, proj) in place.projection.iter().enumerate() {
        let is_last = step_idx + 1 == place.projection.len();
        match *proj {
            Projection::Deref => {
                saw_deref = true;
                only_transparent_or_downcast = false;
                cur_ty = screen_deref_projection(input, cur_ty, is_last, access)?;
                cur_variant = None;
                screen_type(input, cur_ty, screened_types)?;
            }
            Projection::Downcast { variant } => {
                let peeled = table.peeled(cur_ty);
                if (variant as usize) >= table.variants(peeled).len() {
                    return None;
                }
                cur_variant = Some(variant);
            }
            Projection::Field { field, ty } => {
                let field_desc = table.field(cur_ty, cur_variant, field)?;
                if !matches!(field_desc.key, FieldKey::Transparent) {
                    only_transparent_or_downcast = false;
                    if !saw_deref {
                        real_steps_before_deref += 1;
                    }
                }
                if let FieldKey::Name(id) = field_desc.key {
                    if input.interns.str(id) == Some("__proto__") {
                        return None;
                    }
                }
                cur_ty = ty;
                cur_variant = None;
                screen_type(input, cur_ty, screened_types)?;
            }
            Projection::Index(idx_local) => {
                only_transparent_or_downcast = false;
                if !saw_deref {
                    real_steps_before_deref += 1;
                }
                let idx_decl = input.body.locals.get(idx_local)?;
                screen_type(input, idx_decl.ty, screened_types)?;
                let peeled = table.peeled(cur_ty);
                cur_ty = match table.get(peeled)?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                    _ => return None,
                };
                cur_variant = None;
                screen_type(input, cur_ty, screened_types)?;
            }
            Projection::ConstantIndex {
                offset, from_end, ..
            } => {
                only_transparent_or_downcast = false;
                if !saw_deref {
                    real_steps_before_deref += 1;
                }
                let peeled = table.peeled(cur_ty);
                cur_ty = match table.get(peeled)?.kind {
                    TypeKind::Array { element, length } => {
                        if from_end && offset > length {
                            return None;
                        }
                        element
                    }
                    TypeKind::Slice(element) => element,
                    _ => return None,
                };
                cur_variant = None;
                screen_type(input, cur_ty, screened_types)?;
            }
            Projection::Subslice { .. } => {
                only_transparent_or_downcast = false;
                if !saw_deref {
                    real_steps_before_deref += 1;
                }
                let peeled = table.peeled(cur_ty);
                // Support subslicing slices (`(*slice)[from..to]`), fallback on fixed-array subslice.
                if !matches!(table.get(peeled)?.kind, TypeKind::Slice(_)) {
                    return None;
                }
                cur_variant = None;
            }
            Projection::OpaqueCast(ty) => {
                cur_ty = ty;
                cur_variant = None;
                screen_type(input, cur_ty, screened_types)?;
            }
            Projection::UnwrapUnsafeBinder(_) => return None,
        }
    }

    // Reject taking a reference or raw pointer to a ZST field inside a non-ZST container (would
    // require `__rt.scale` address computation in `place.rs::zst_field_addr`).
    if matches!(
        access,
        PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. }
    ) && table.is_zst(place.ty)
        && !place.projection.is_empty()
    {
        return None;
    }

    // For `Rvalue::RawPointer`, reject trailing `Projection::Field` on a potentially homogeneous
    // POD aggregate where `place.rs::try_pod_elem_field_raw_view` emits `__rt.pod_elem_view`.
    if matches!(access, PlaceAccess::RawPtr { .. })
        && may_trigger_pod_elem_field_raw_view(input, place)
    {
        return None;
    }

    // Reject writing directly to any unsized place (`Slice`, `Str`, `Dynamic`, DST).
    if matches!(access, PlaceAccess::Write | PlaceAccess::SetDiscriminant) {
        let peeled_end = table.peeled(place.ty);
        if !table.get(peeled_end)?.layout.is_sized() {
            return None;
        }
    }

    let u = &mut usage[place.local];
    let local_indirect = table.is_indirect(decl.ty);
    match access {
        PlaceAccess::Read => {}
        PlaceAccess::Write => {
            if !saw_deref {
                if only_transparent_or_downcast {
                    u.whole_writes = u.whole_writes.saturating_add(1);
                    moved_since_init.remove(&place.local);
                } else {
                    if local_indirect && moved_since_init.contains(&place.local) {
                        return None;
                    }
                    if real_steps_before_deref > 1 {
                        u.deep_proj_write = true;
                    }
                    u.proj_writes = u.proj_writes.saturating_add(1);
                }
            }
        }
        PlaceAccess::SetDiscriminant => {
            if !saw_deref {
                if local_indirect && moved_since_init.contains(&place.local) {
                    return None;
                }
                if real_steps_before_deref > 0 {
                    u.deep_proj_write = true;
                }
                u.proj_writes = u.proj_writes.saturating_add(1);
            }
        }
        PlaceAccess::Borrow { .. } | PlaceAccess::RawPtr { .. } => {
            if !saw_deref {
                if local_indirect {
                    u.indirect_borrowed = true;
                } else if only_transparent_or_downcast {
                    u.direct_bare_borrowed = true;
                }
            }
        }
    }
    Some(())
}

fn screen_operand(
    input: &FastDevInput<'_>,
    op: &Operand,
    screened_types: &mut BTreeSet<TypeId>,
    usage: &mut IndexVec<LocalId, LocalUsage>,
    referenced_globals: &mut BTreeSet<String>,
    moved_since_init: &mut BTreeSet<LocalId>,
) -> Option<()> {
    screen_type(input, op.ty, screened_types)?;
    match &op.kind {
        OperandKind::Copy(place) => {
            screen_place(
                input,
                place,
                PlaceAccess::Read,
                screened_types,
                usage,
                moved_since_init,
            )?;
            if input.table.needs_clone(op.ty) && !can_inline_clone(input.table, op.ty) {
                return None;
            }
            Some(())
        }
        OperandKind::Move(place) => {
            screen_place(
                input,
                place,
                PlaceAccess::Read,
                screened_types,
                usage,
                moved_since_init,
            )?;
            if place.projection.is_empty() {
                usage[place.local].whole_moves = usage[place.local].whole_moves.saturating_add(1);
                if input.table.is_indirect(input.body.locals[place.local].ty) {
                    moved_since_init.insert(place.local);
                }
            }
            Some(())
        }
        OperandKind::RuntimeCheck(_) => Some(()),
        OperandKind::Constant(c) => {
            screen_constant(input, c, op.ty, screened_types, referenced_globals)
        }
    }
}

fn screen_constant(
    input: &FastDevInput<'_>,
    constant: &Constant,
    ty: TypeId,
    screened_types: &mut BTreeSet<TypeId>,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<()> {
    match constant {
        Constant::ZeroSized => Some(()),
        Constant::Scalar { bits, .. } => screen_const_tree(
            input,
            &ConstTree::Scalar {
                bits: *bits,
                bytes: 0,
            },
            ty,
            screened_types,
            referenced_globals,
        ),
        Constant::String(id) => screen_const_tree(
            input,
            &ConstTree::Str(*id),
            ty,
            screened_types,
            referenced_globals,
        ),
        Constant::Pointer { target, offset } => screen_const_tree(
            input,
            &ConstTree::Global {
                target: *target,
                offset: *offset,
            },
            ty,
            screened_types,
            referenced_globals,
        ),
        Constant::Memory(tree) => {
            screen_const_tree(input, tree, ty, screened_types, referenced_globals)
        }
    }
}

fn screen_const_tree(
    input: &FastDevInput<'_>,
    root_tree: &ConstTree,
    root_ty: TypeId,
    screened_types: &mut BTreeSet<TypeId>,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<()> {
    let table = input.table;
    let interns = input.interns;
    let mut stack: Vec<(&ConstTree, TypeId, usize)> = vec![(root_tree, root_ty, 0)];

    while let Some((tree, ty, depth)) = stack.pop() {
        if depth > MAX_CONST_DEPTH {
            return None;
        }
        screen_type(input, ty, screened_types)?;
        let desc = table.get(ty)?;
        if let Some(inner) = desc.js.transparent {
            if let ConstTree::Aggregate(fields) = tree {
                let inner_is_agg = table.get(table.peeled(inner.ty)).is_some_and(|d| {
                    matches!(
                        d.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                            ..
                        } | TypeKind::Tuple(_)
                            | TypeKind::Array { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::CoroutineClosure { .. }
                    )
                });
                if !inner_is_agg {
                    if let TypeKind::Adt {
                        kind:
                            AdtKind::Struct {
                                fields: sfields, ..
                            },
                        ..
                    } = &desc.kind
                    {
                        if fields.len() == sfields.len() {
                            if let Some(sub) = fields.get(inner.field as usize) {
                                stack.push((sub, inner.ty, depth + 1));
                                continue;
                            }
                        }
                    }
                }
            }
            stack.push((tree, inner.ty, depth + 1));
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            stack.push((tree, base, depth + 1));
            continue;
        }

        match tree {
            ConstTree::Unit => {}
            ConstTree::Address(_) => {}
            ConstTree::Scalar { bits, .. } => {
                screen_scalar_const(table, interns, *bits, ty, depth)?;
            }
            ConstTree::Str(id) => {
                let ok = value::is_const_str_ptr(table, ty)
                    || (input.fat_str
                        && value::is_mut_str_ptr(table, ty)
                        && !value::is_mutable_ptr(table, ty));
                if !ok {
                    return None;
                }
                let _text = interns.str(*id)?;
            }
            ConstTree::Aggregate(fields) => match &desc.kind {
                TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => {
                    if fields.len() != sfields.len() {
                        return None;
                    }
                    for (fd, sub) in sfields.iter().zip(fields.iter()) {
                        if !matches!(fd.key, FieldKey::Transparent) {
                            stack.push((sub, fd.ty, depth + 1));
                        }
                    }
                }
                TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                    if fields.len() != elems.len() {
                        return None;
                    }
                    for (&et, sub) in elems.iter().zip(fields.iter()) {
                        stack.push((sub, et, depth + 1));
                    }
                }
                TypeKind::Array { element, length } => {
                    if fields.len() as u64 != *length {
                        return None;
                    }
                    for sub in fields {
                        stack.push((sub, *element, depth + 1));
                    }
                }
                _ => return None,
            },
            ConstTree::Variant { variant, fields } => {
                let variants = table.variants(ty);
                let vdesc = variants.get(*variant as usize)?;
                if fields.len() != vdesc.fields.len() {
                    return None;
                }
                for (fd, sub) in vdesc.fields.iter().zip(fields.iter()) {
                    if !matches!(fd.key, FieldKey::Transparent) {
                        stack.push((sub, fd.ty, depth + 1));
                    }
                }
            }
            ConstTree::Global { target, offset } => match target {
                GlobalReference::Function(f) => {
                    // Reject ZST closure receivers that need closure-fn-ptr wrapping.
                    if matches!(desc.kind, TypeKind::FnPtr { .. })
                        && (*offset != 0
                            || input
                                .items
                                .get(&f.item)
                                .is_some_and(|e| e.is_zst_closure_receiver))
                    {
                        return None;
                    }
                    let name = interns.str(f.link_name)?;
                    if name.is_empty() {
                        return None;
                    }
                    referenced_globals.insert(name.to_owned());
                }
                GlobalReference::Static(s) => {
                    if *offset != 0 {
                        return None;
                    }
                    let TypeKind::Reference { pointee, .. } = desc.kind else {
                        return None;
                    };
                    if value::is_str(table, pointee)
                        || !table.get(table.peeled(pointee))?.layout.is_sized()
                    {
                        return None;
                    }
                    let name = interns.str(s.link_name)?;
                    if name.is_empty() {
                        return None;
                    }
                    referenced_globals.insert(name.to_owned());
                }
                GlobalReference::Type(_) => {}
            },
            // Only handle `Reference(Str)` (for `&str`, or `*const str` under `fat_str`) and ZST
            // pointees without hoisting; non-ZST anonymous memory refs/slices may hoist
            // `$cr$h*`/`$ms$h*` in full lowering.
            ConstTree::Reference(inner) => match desc.kind {
                TypeKind::Reference { pointee, mutable } => {
                    if value::is_str(table, pointee) && !mutable {
                        if let ConstTree::Str(_) = inner.as_ref() {
                            stack.push((inner.as_ref(), ty, depth + 1));
                        } else {
                            return None;
                        }
                    } else if table.is_zst(pointee) {
                        // ZST reference constant (`&()` etc.) lowers to `undefined`.
                    } else {
                        return None;
                    }
                }
                TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                } if input.fat_str && value::is_str(table, pointee) => {
                    if let ConstTree::Str(_) = inner.as_ref() {
                        stack.push((inner.as_ref(), ty, depth + 1));
                    } else {
                        return None;
                    }
                }
                _ => return None,
            },
            // Empty slice `&[]` never hoists `$ms$h*`.
            ConstTree::Slice(elems) if elems.is_empty() => {
                let TypeKind::Reference { pointee, .. } = desc.kind else {
                    return None;
                };
                if !matches!(
                    table.get(table.peeled(pointee)).map(|d| &d.kind),
                    Some(TypeKind::Slice(_))
                ) {
                    return None;
                }
            }
            ConstTree::Slice(_)
            | ConstTree::Dyn { .. }
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => return None,
        }
    }
    Some(())
}

fn screen_scalar_const(
    table: &TypeTable,
    _interns: &Interns,
    bits: u128,
    root_ty: TypeId,
    start_depth: usize,
) -> Option<()> {
    let mut ty = root_ty;
    let mut depth = start_depth;
    loop {
        if depth > MAX_CONST_DEPTH {
            return None;
        }
        let desc = table.get(ty)?;
        if let Some(inner) = desc.js.transparent {
            ty = inner.ty;
            depth += 1;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            ty = base;
            depth += 1;
            continue;
        }
        return match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Reference { .. }
            | TypeKind::FnPtr { .. } => Some(()),
            TypeKind::RawPointer { pointee, .. } => table
                .get(table.peeled(*pointee))
                .is_some_and(|d| d.layout.is_sized())
                .then_some(()),
            TypeKind::Adt {
                kind:
                    AdtKind::Enum {
                        variants,
                        tag_layout,
                        ..
                    },
                ..
            } => {
                if matches!(table.enum_repr(ty), Some(EnumRepr::Number { .. })) {
                    return Some(());
                }
                if let EnumTagLayout::Direct(width) = tag_layout {
                    let idx = variants
                        .iter()
                        .position(|v| width.truncate(v.logical_discr as u128) == bits)?;
                    if variants[idx].fields.iter().all(|f| table.is_zst(f.ty)) {
                        return Some(());
                    }
                    return None;
                }
                let (idx, carries_payload) = if let EnumTagLayout::Niche(niche) = tag_layout {
                    let idx = value::niche_variant(table, variants, niche, bits);
                    (idx, idx == niche.untagged_variant)
                } else {
                    let mut inhabited = variants.iter().enumerate().filter(|(_, v)| {
                        !v.fields.iter().any(|f| value::is_uninhabited(table, f.ty))
                    });
                    match (inhabited.next(), inhabited.next()) {
                        (Some((sole, _)), None) => (sole as u32, true),
                        _ => return None,
                    }
                };
                let v = variants.get(idx as usize)?;
                let mut payload_ty = None;
                for f in &v.fields {
                    if matches!(f.key, FieldKey::Transparent) || table.is_zst(f.ty) {
                        continue;
                    }
                    if !carries_payload || payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(f.ty);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let mut payload_ty = None;
                for f in fields {
                    if matches!(f.key, FieldKey::Transparent) || table.is_zst(f.ty) {
                        continue;
                    }
                    if payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(f.ty);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Tuple(elems) | TypeKind::Closure { upvars: elems, .. } => {
                let mut payload_ty = None;
                for &e in elems {
                    if table.is_zst(e) {
                        continue;
                    }
                    if payload_ty.is_some() {
                        return None;
                    }
                    payload_ty = Some(e);
                }
                if let Some(next_ty) = payload_ty {
                    ty = next_ty;
                    depth += 1;
                    continue;
                }
                Some(())
            }
            TypeKind::Array { element, length } => {
                if *length == 0 || table.is_zst(*element) {
                    return Some(());
                }
                if *length != 1 {
                    return None;
                }
                ty = *element;
                depth += 1;
                continue;
            }
            _ => None,
        };
    }
}

fn screen_rvalue(
    input: &FastDevInput<'_>,
    rvalue: &Rvalue,
    dest_ty: TypeId,
    screened_types: &mut BTreeSet<TypeId>,
    usage: &mut IndexVec<LocalId, LocalUsage>,
    referenced_globals: &mut BTreeSet<String>,
    moved_since_init: &mut BTreeSet<LocalId>,
) -> Option<()> {
    let table = input.table;
    match rvalue {
        Rvalue::Use(op) | Rvalue::WrapUnsafeBinder(op) => screen_operand(
            input,
            op,
            screened_types,
            usage,
            referenced_globals,
            moved_since_init,
        ),
        Rvalue::CopyForDeref(place) => screen_place(
            input,
            place,
            PlaceAccess::Read,
            screened_types,
            usage,
            moved_since_init,
        ),
        Rvalue::Repeat { value, count } => {
            screen_operand(
                input,
                value,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
            if *count > u64::from(u32::MAX) {
                return None;
            }
            if table.needs_clone(value.ty) && !can_inline_clone(table, value.ty) {
                return None;
            }
            Some(())
        }
        Rvalue::Reference { kind, place } => {
            let mutable = matches!(
                kind,
                mires_object::jir::semantic::BorrowKind::Mutable
                    | mires_object::jir::semantic::BorrowKind::TwoPhase
            );
            screen_place(
                input,
                place,
                PlaceAccess::Borrow { mutable },
                screened_types,
                usage,
                moved_since_init,
            )
        }
        Rvalue::Reborrow { mutable, place } => screen_place(
            input,
            place,
            PlaceAccess::Borrow { mutable: *mutable },
            screened_types,
            usage,
            moved_since_init,
        ),
        Rvalue::RawPointer { kind, place } => {
            let mutable = matches!(kind, mires_object::jir::semantic::RawPointerKind::Mutable);
            screen_place(
                input,
                place,
                PlaceAccess::RawPtr { mutable },
                screened_types,
                usage,
                moved_since_init,
            )
        }
        Rvalue::Cast {
            kind,
            value: op,
            result,
        } => {
            screen_operand(
                input,
                op,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
            screen_type(input, *result, screened_types)?;
            screen_cast(input, *kind, op.ty, *result, referenced_globals)
        }
        Rvalue::Binary { op, left, right } => {
            screen_operand(
                input,
                left,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
            screen_operand(
                input,
                right,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
            screen_binary(table, input.interns, *op, left.ty, right.ty, dest_ty)
        }
        Rvalue::Unary { op, value: operand } => {
            screen_operand(
                input,
                operand,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
            match op {
                UnaryOp::Not => {
                    if value::is_bool(table, operand.ty) || table.int_info(operand.ty).is_some() {
                        Some(())
                    } else {
                        None
                    }
                }
                UnaryOp::Neg => {
                    if table.int_info(operand.ty).is_some()
                        || value::float_bits(table, operand.ty).is_some()
                    {
                        Some(())
                    } else {
                        None
                    }
                }
                UnaryOp::PtrMetadata => {
                    let pointee = value::pointee_of(table, operand.ty)?;
                    let pt_peeled = table.peeled(pointee);
                    match &table.get(pt_peeled)?.kind {
                        TypeKind::Slice(_) | TypeKind::Str => Some(()),
                        _ if table.get(pt_peeled)?.layout.is_sized() => Some(()),
                        _ => None,
                    }
                }
            }
        }
        Rvalue::Discriminant(place) => {
            screen_place(
                input,
                place,
                PlaceAccess::Read,
                screened_types,
                usage,
                moved_since_init,
            )?;
            if table.int_info(dest_ty).is_none() && !table.is_zst(dest_ty) {
                return None;
            }
            Some(())
        }
        Rvalue::Aggregate {
            kind,
            result,
            operands,
        } => {
            screen_type(input, *result, screened_types)?;
            for op in operands {
                screen_operand(
                    input,
                    op,
                    screened_types,
                    usage,
                    referenced_globals,
                    moved_since_init,
                )?;
            }
            match kind {
                AggregateKind::Array(_) | AggregateKind::Tuple | AggregateKind::Closure(_) => {
                    Some(())
                }
                AggregateKind::Adt {
                    active_field,
                    variant,
                    ..
                } => {
                    if active_field.is_some() {
                        return None;
                    }
                    let desc = table.get(*result)?;
                    match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. },
                            ..
                        } => (fields.len() == operands.len()).then_some(()),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => {
                            let v = variants.get(*variant as usize)?;
                            (v.fields.len() == operands.len()).then_some(())
                        }
                        _ => None,
                    }
                }
                AggregateKind::Coroutine(_)
                | AggregateKind::CoroutineClosure(_)
                | AggregateKind::RawPointer { .. } => None,
            }
        }
    }
}

fn screen_cast(
    input: &FastDevInput<'_>,
    kind: CastKind,
    from_ty: TypeId,
    to_ty: TypeId,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<()> {
    let table = input.table;
    match kind {
        CastKind::IntToInt => {
            let from_ok = value::is_bool(table, from_ty)
                || value::is_char(table, from_ty)
                || table.int_info(from_ty).is_some()
                || matches!(
                    table.enum_repr(table.peeled(from_ty)),
                    Some(EnumRepr::Number { .. })
                );
            let to_ok = value::is_char(table, to_ty) || table.int_info(to_ty).is_some();
            (from_ok && to_ok).then_some(())
        }
        CastKind::FloatToFloat => (value::float_bits(table, from_ty).is_some()
            && value::float_bits(table, to_ty).is_some())
        .then_some(()),
        CastKind::IntToFloat => (table.int_info(from_ty).is_some()
            && value::float_bits(table, to_ty).is_some())
        .then_some(()),
        CastKind::FloatToInt => (value::float_bits(table, from_ty).is_some()
            && table.int_info(to_ty).is_some())
        .then_some(()),
        CastKind::Subtype => {
            if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
                return (classify_fat_str_cast(table, input.fat_str, from_ty, to_ty)
                    == Some(FatStrCast::Identity))
                .then_some(());
            }
            Some(())
        }
        CastKind::PointerCoercion => {
            let from_kind = value::kind(table, from_ty)?;
            let to_kind = value::kind(table, to_ty)?;
            match (from_kind, to_kind) {
                (
                    TypeKind::FnDef {
                        instance: Some(inst),
                        ..
                    },
                    TypeKind::FnPtr { .. },
                ) => {
                    let name = input.interns.str(inst.link_name)?;
                    if name.is_empty() {
                        return None;
                    }
                    referenced_globals.insert(name.to_owned());
                    Some(())
                }
                (
                    TypeKind::Reference {
                        pointee: src_pt, ..
                    },
                    TypeKind::Reference {
                        pointee: dst_pt, ..
                    },
                ) => {
                    if let (
                        Some(TypeKind::Array { element, .. }),
                        Some(TypeKind::Slice(slice_elem)),
                    ) = (value::kind(table, *src_pt), value::kind(table, *dst_pt))
                    {
                        if !table.is_zst(*element)
                            && table.peeled(*element) == table.peeled(*slice_elem)
                        {
                            return Some(());
                        }
                    }
                    None
                }
                (
                    TypeKind::RawPointer {
                        pointee: src_pt, ..
                    },
                    TypeKind::RawPointer {
                        pointee: dst_pt, ..
                    },
                ) => {
                    if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
                        return (*src_pt == *dst_pt
                            && classify_fat_str_cast(table, input.fat_str, from_ty, to_ty)
                                == Some(FatStrCast::Identity))
                        .then_some(());
                    }
                    if *src_pt == *dst_pt {
                        return Some(());
                    }
                    if let Some(TypeKind::Array { element, .. }) = value::kind(table, *src_pt) {
                        if table.peeled(*element) == table.peeled(*dst_pt) {
                            return Some(());
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        CastKind::PtrToPtr => screen_ptr_to_ptr(table, input.fat_str, from_ty, to_ty),
        CastKind::Transmute => screen_transmute(table, input.fat_str, from_ty, to_ty),
        CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance
        | CastKind::FnPtrToPtr
        | CastKind::DynUpcast { .. } => None,
    }
}

/// Conservative O(|projection|) check mirroring `place.rs::try_pod_elem_field_raw_view` so
/// `fast_dev` falls back whenever `&raw const agg.field` might need `__rt.pod_elem_view`.
fn may_trigger_pod_elem_field_raw_view(input: &FastDevInput<'_>, place: &Place) -> bool {
    let table = input.table;
    if table.is_zst(place.ty) || !value::is_slot_pointee(table, place.ty) {
        return false;
    }
    let Some(leaf_size) = value::size_of(table, place.ty).filter(|&s| s > 0) else {
        return false;
    };
    let mut cur_ty = input.body.locals[place.local].ty;
    let mut cur_variant: Option<u32> = None;
    let mut step_tys: Vec<TypeId> = Vec::with_capacity(place.projection.len());
    let mut field_offsets: Vec<Option<u64>> = Vec::with_capacity(place.projection.len());
    for proj in &place.projection {
        step_tys.push(cur_ty);
        match *proj {
            Projection::Downcast { variant } => {
                cur_variant = Some(variant);
                field_offsets.push(None);
            }
            Projection::OpaqueCast(ty) => {
                cur_ty = ty;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Deref => {
                let Some(pt) = value::pointee_of(table, table.peeled(cur_ty)) else {
                    return true;
                };
                cur_ty = pt;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Index(_) | Projection::ConstantIndex { .. } => {
                let peeled = table.peeled(cur_ty);
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    table.get(peeled).map(|d| &d.kind)
                else {
                    return true;
                };
                cur_ty = *element;
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Subslice { .. } => {
                cur_variant = None;
                field_offsets.push(None);
            }
            Projection::Field { field, ty } => {
                if cur_variant.is_some() {
                    field_offsets.push(None);
                } else {
                    field_offsets.push(table.field(cur_ty, None, field).map(|d| d.offset));
                }
                cur_ty = ty;
                cur_variant = None;
            }
            Projection::UnwrapUnsafeBinder(_) => return true,
        }
    }
    let mut suffix_start = place.projection.len();
    while suffix_start > 0
        && matches!(place.projection[suffix_start - 1], Projection::Field { .. })
        && field_offsets[suffix_start - 1].is_some()
    {
        suffix_start -= 1;
    }
    if suffix_start == place.projection.len() {
        return false;
    }
    for k in suffix_start..place.projection.len() {
        let agg_ty = step_tys[k];
        if !table.is_indirect(agg_ty) {
            continue;
        }
        let suffix_byte_offset: u64 = field_offsets[k..].iter().flatten().sum();
        if !suffix_byte_offset.is_multiple_of(leaf_size) {
            continue;
        }
        // `field_ptr` path preserves container_of and skips pod_elem_view (`place.rs:2320`).
        if suffix_byte_offset > 0
            && k > 0
            && matches!(place.projection[k - 1], Projection::Deref)
            && value::is_slot(table, step_tys[k - 1])
        {
            continue;
        }
        // Only homogeneous zero-padding POD aggregates (struct/tuple/array of size >= 2 * leaf_size
        // with size a multiple of leaf_size and no enum/unsized fields) can match `classify_pod_elem_dag`.
        let peeled_agg = table.peeled(agg_ty);
        let Some(agg_size) = value::size_of(table, peeled_agg) else {
            continue;
        };
        if agg_size < leaf_size.saturating_mul(2) || !agg_size.is_multiple_of(leaf_size) {
            continue;
        }
        let is_struct_or_tuple = matches!(
            table.get(peeled_agg).map(|d| &d.kind),
            Some(
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } | TypeKind::Tuple(_)
            )
        );
        if is_struct_or_tuple {
            // Check whether every non-ZST field is itself a scalar/pointer/struct/tuple (no enum
            // or non-POD). If so, conservatively fall back to full `place.rs` for `pod_elem_view`.
            let fields = match table.get(peeled_agg).map(|d| &d.kind) {
                Some(TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                }) => fields.as_slice(),
                Some(TypeKind::Tuple(_)) => table
                    .get(peeled_agg)
                    .map_or(&[][..], |d| d.js.fields.as_slice()),
                _ => &[],
            };
            let all_same_size_or_nested = fields.iter().all(|f| {
                table.is_zst(f.ty)
                    || value::size_of(table, table.peeled(f.ty))
                        .is_some_and(|s| s > 0 && s.is_multiple_of(leaf_size))
            });
            if all_same_size_or_nested {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `ty` could trigger `ptr/cast_aggregate.rs::offset0_strict_prefix_chain`
/// during `*const T as *const ()` erasure (requiring `__rt.note_prefix`).
pub(super) fn has_offset0_strict_prefix(table: &TypeTable, ty: TypeId) -> bool {
    let outer = table.peeled(ty);
    let Some(outer_size) = value::size_of(table, outer) else {
        return true;
    };
    let Some(desc) = table.get(outer) else {
        return true;
    };
    if desc.candidate().is_special_repr() {
        return false;
    }
    let fields = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.as_slice(),
        TypeKind::Tuple(_) => desc.js.fields.as_slice(),
        _ => return false,
    };
    let Some(first) = fields
        .iter()
        .find(|f| f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent))
    else {
        return false;
    };
    let fty = table.peeled(first.ty);
    let Some(fsize) = value::size_of(table, fty) else {
        return true;
    };
    fsize > 0 && fsize < outer_size
}

pub(super) fn direct_enum_int_tag(table: &TypeTable, ty: TypeId) -> Option<(u32, bool)> {
    match table.enum_repr(table.peeled(ty))? {
        EnumRepr::Number { width, signed } => Some((width.bits(), signed)),
        _ => None,
    }
}

pub(super) fn ptr_addr_stride(table: &TypeTable, pointee: TypeId) -> u64 {
    let elem = match value::kind(table, table.peeled(pointee)) {
        Some(TypeKind::Slice(el)) => *el,
        _ => pointee,
    };
    value::size_of(table, elem)
        .filter(|&s| s > 0)
        .or_else(|| value::align_of(table, elem))
        .unwrap_or(1)
        .max(1)
}

pub(super) fn is_fat_str_ptr(table: &TypeTable, fat_str: bool, ty: TypeId) -> bool {
    value::is_mut_str_ptr(table, ty) || (fat_str && value::is_const_str_ptr(table, ty))
}

pub(super) fn is_any_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    value::pointee_of(table, ty).is_some_and(|pt| value::is_str(table, pt))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FatStrCast {
    Identity,
    DataSlot,
}

pub(super) fn classify_fat_str_cast(
    table: &TypeTable,
    fat_str: bool,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<FatStrCast> {
    if !fat_str {
        return None;
    }
    let from_pt = value::pointee_of(table, from_ty)?;
    let to_pt = value::pointee_of(table, to_ty)?;
    let from_str = value::is_str(table, from_pt);
    let to_str = value::is_str(table, to_pt);
    if !from_str && !to_str {
        return None;
    }
    // Fall back on any mutable target (`FatConst -> FatMut` requires `__rt.detach_str_memo`).
    if value::is_mutable_ptr(table, to_ty) {
        return None;
    }
    match (from_str, to_str) {
        (true, true) => Some(FatStrCast::Identity),
        (true, false) => match value::kind(table, to_pt) {
            Some(TypeKind::Slice(elem)) if value::is_u8(table, *elem) => Some(FatStrCast::Identity),
            _ if value::is_raw(table, to_ty)
                && (value::is_u8(table, to_pt) || table.is_zst(to_pt)) =>
            {
                Some(FatStrCast::DataSlot)
            }
            _ => None,
        },
        (false, true) => match value::kind(table, from_pt) {
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem) => Some(FatStrCast::Identity),
            _ => None,
        },
        (false, false) => None,
    }
}

/// Screens `CastKind::PtrToPtr` against exact safe fast-path cases matching `lower/js/rvalue/cast.rs`
/// and `lower/js/ptr/cast.rs`.
fn screen_ptr_to_ptr(
    table: &TypeTable,
    fat_str: bool,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<()> {
    if is_any_str_ptr(table, from_ty) || is_any_str_ptr(table, to_ty) {
        return classify_fat_str_cast(table, fat_str, from_ty, to_ty).map(|_| ());
    }
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_ty),
        value::pointee_of(table, to_ty),
    ) else {
        return Some(());
    };
    if table.unsized_tail(from_pt).is_some()
        || table.unsized_tail(to_pt).is_some()
        || table.crosses_transparent_union(from_pt)
        || table.crosses_transparent_union(to_pt)
    {
        return None;
    }
    let from = table.peeled(from_pt);
    let to = table.peeled(to_pt);
    // Same-principal `dyn` pointer cast.
    if let (
        Some(TypeKind::Dynamic { principal: a, .. }),
        Some(TypeKind::Dynamic { principal: b, .. }),
    ) = (value::kind(table, from), value::kind(table, to))
    {
        return (a == b || b.is_none()).then_some(());
    }
    // Same peeled pointee (e.g. `*const T -> *mut T`, `&T -> *const T`).
    if from == to {
        return Some(());
    }
    // `*const [T] -> *const T` (`slice.as_ptr()`): identity when peeled element == `to`.
    if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
        if table.peeled(*elem) == to {
            return Some(());
        }
    }
    // Erasure to `*const ()` / `*mut ()`.
    if table.is_zst(to) {
        if let Some(TypeKind::Slice(elem)) = value::kind(table, from) {
            if table.is_zst(*elem) {
                return Some(());
            }
            return None;
        }
        if matches!(
            value::kind(table, from),
            Some(TypeKind::Array { .. } | TypeKind::Dynamic { .. })
        ) {
            return None;
        }
        let size = value::size_of(table, from)?;
        if table.is_indirect(from) {
            if !value::is_slot_pointee(table, from) || has_offset0_strict_prefix(table, from) {
                return None;
            }
            return Some(());
        }
        let _ = size;
        return Some(());
    }
    // Restoration from `*const ()` / `*mut ()` to sized non-ZST `*const T` (`__rt.thin`).
    if table.is_zst(from) && value::size_of(table, to).is_some() && !table.is_zst(to) {
        return Some(());
    }
    None
}

/// Screens `CastKind::Transmute` against exact safe fast-path cases matching `lower/js/unsize.rs`.
fn screen_transmute(
    table: &TypeTable,
    fat_str: bool,
    from_ty: TypeId,
    to_ty: TypeId,
) -> Option<()> {
    if table.crosses_transparent_union(from_ty) || table.crosses_transparent_union(to_ty) {
        return None;
    }
    let from = table.peeled(from_ty);
    let to = table.peeled(to_ty);
    if from_ty == to_ty || from == to {
        return Some(());
    }
    if table.is_zst(to_ty) {
        return Some(());
    }
    if is_any_str_ptr(table, from) || is_any_str_ptr(table, to) {
        return classify_fat_str_cast(table, fat_str, from, to).map(|_| ());
    }
    // Reject single-field indirect struct wrapper transmutes handled by `unwrap_wrappers` /
    // `target_wrappers` (they have `peeled != inner` when not `repr(transparent)`).
    // Only handle direct primitive/enum/fnptr/pointer pairs here.
    if let (Some((_, fb)), Some((_, tb))) = (table.int_info(from), table.int_info(to)) {
        return (fb == tb).then_some(());
    }
    if value::is_bool(table, from) && table.int_info(to).is_some_and(|(_, b)| b == 8) {
        return Some(());
    }
    if table.int_info(from).is_some_and(|(_, b)| b == 8) && value::is_bool(table, to) {
        return Some(());
    }
    if value::is_char(table, from) && table.int_info(to).is_some_and(|(_, b)| b == 32) {
        return Some(());
    }
    if table.int_info(from).is_some_and(|(_, b)| b == 32) && value::is_char(table, to) {
        return Some(());
    }
    // Fieldless `Number` enum <-> integer of matching width.
    if let (Some((ebits, _)), Some((_, ibits))) =
        (direct_enum_int_tag(table, from), table.int_info(to))
    {
        return (ebits == ibits).then_some(());
    }
    if let (Some((_, ibits)), Some((ebits, _))) =
        (table.int_info(from), direct_enum_int_tag(table, to))
    {
        return (ibits == ebits).then_some(());
    }
    // `FnPtr -> FnPtr`.
    if matches!(
        (value::kind(table, from), value::kind(table, to)),
        (Some(TypeKind::FnPtr { .. }), Some(TypeKind::FnPtr { .. }))
    ) {
        return Some(());
    }
    // Thin pointer helpers (`is_thin_ptr`: sized pointee ref/raw or `FnPtr`).
    let is_thin_ptr = |ty: TypeId| -> bool {
        match value::kind(table, ty) {
            Some(TypeKind::FnPtr { .. }) => true,
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                !value::is_str(table, *pointee)
                    && table.unsized_tail(*pointee).is_none()
                    && table
                        .get(table.peeled(*pointee))
                        .is_some_and(|d| d.layout.is_sized())
            }
            _ => false,
        }
    };
    // `Alignment` (`Number` enum `u32`) -> thin raw/ref pointer (`NonNull::dangling()`).
    if direct_enum_int_tag(table, from) == Some((32, false)) && is_thin_ptr(to) {
        return Some(());
    }
    // `u32`/`i32`/`usize`/`isize` -> thin pointer.
    if table.int_info(from).is_some_and(|(_, b)| b == 32) && is_thin_ptr(to) {
        return Some(());
    }
    // Thin pointer -> `u32`/`i32`/`usize`/`isize`.
    if is_thin_ptr(from) && table.int_info(to).is_some_and(|(_, b)| b == 32) {
        return Some(());
    }
    // Pointer <-> Pointer (`Ref` / `RawPointer`).
    if let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    {
        if table.unsized_tail(from_pt).is_some()
            || table.unsized_tail(to_pt).is_some()
            || table.crosses_transparent_union(from_pt)
            || table.crosses_transparent_union(to_pt)
        {
            return None;
        }
        let from_shape = table.peeled(from_pt);
        let to_shape = table.peeled(to_pt);
        // Same-principal `dyn` pointers.
        if let (
            Some(TypeKind::Dynamic { principal: a, .. }),
            Some(TypeKind::Dynamic { principal: b, .. }),
        ) = (value::kind(table, from_shape), value::kind(table, to_shape))
        {
            return (a == b || b.is_none()).then_some(());
        }
        let from_is_ref = !value::is_raw(table, from);
        let to_is_ref = !value::is_raw(table, to);
        // `preserve_ref` fast paths (`unsize.rs:493-500`):
        if from_is_ref
            && ((to_is_ref && from_shape == to_shape)
                || (!to_is_ref
                    && table.is_zst(to_pt)
                    && value::is_slot_pointee(table, from_pt)
                    && table.is_indirect(from_pt)))
        {
            return Some(());
        }
        // Reject `RawPtr -> Ref` when `to_pt` is indirect & sized (needs `raw_to_ref` unbox/array/pod logic).
        if to_is_ref && value::is_slot_pointee(table, to_pt) && table.is_indirect(to_pt) {
            return None;
        }
        // Reject array refs/ptrs in transmute (need `unwindow` / `flat_array_shape`).
        if matches!(value::kind(table, from_shape), Some(TypeKind::Array { .. }))
            || matches!(value::kind(table, to_shape), Some(TypeKind::Array { .. }))
        {
            return None;
        }
        return screen_ptr_to_ptr(table, fat_str, from, to);
    }
    None
}

fn screen_binary(
    table: &TypeTable,
    interns: &Interns,
    op: BinaryOp,
    lhs_ty: TypeId,
    rhs_ty: TypeId,
    dest_ty: TypeId,
) -> Option<()> {
    match op {
        BinaryOp::Offset => {
            let TypeKind::RawPointer { pointee, .. } = table.get(table.peeled(lhs_ty))?.kind else {
                return None;
            };
            if table.int_info(rhs_ty).is_none() || table.int_repr(rhs_ty) != IntRepr::Number {
                return None;
            }
            let pt_peeled = table.peeled(pointee);
            if table.crosses_transparent_union(pointee)
                || !table.get(pt_peeled)?.layout.is_sized()
                || matches!(
                    table.get(pt_peeled).map(|d| &d.kind),
                    Some(TypeKind::Array { .. })
                )
            {
                return None;
            }
            Some(())
        }
        BinaryOp::Cmp => {
            if table.int_info(lhs_ty).is_none()
                && !value::is_bool(table, lhs_ty)
                && !value::is_char(table, lhs_ty)
            {
                return None;
            }
            // Verify `dest_ty` is `Ordering` with Less/Equal/Greater variants.
            let variants = value::enum_variants(table, dest_ty);
            let has = |w: &str| {
                variants
                    .iter()
                    .any(|v| value::variant_name(interns, v) == w)
            };
            (has("Less") && has("Equal") && has("Greater")).then_some(())
        }
        BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow => {
            table.int_info(lhs_ty).map(|_| ())
        }
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            let ok = table.int_info(lhs_ty).is_some()
                || value::float_bits(table, lhs_ty).is_some()
                || value::is_bool(table, lhs_ty)
                || value::is_char(table, lhs_ty);
            ok.then_some(())
        }
        BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if table.int_info(lhs_ty).is_none() || table.int_info(rhs_ty).is_none() {
                return None;
            }
            Some(())
        }
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
            let ok = table.int_info(lhs_ty).is_some() || value::is_bool(table, lhs_ty);
            ok.then_some(())
        }
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::Div
        | BinaryOp::Rem => {
            let ok = table.int_info(lhs_ty).is_some() || value::float_bits(table, lhs_ty).is_some();
            ok.then_some(())
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pre-screen helper threading cached LocationKeys and screening accumulators"
)]
fn screen_call(
    input: &FastDevInput<'_>,
    bb: mires_object::jir::semantic::BlockId,
    call: &Call,
    screened_types: &mut BTreeSet<TypeId>,
    usage: &mut IndexVec<LocalId, LocalUsage>,
    referenced_globals: &mut BTreeSet<String>,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
    moved_since_init: &mut BTreeSet<LocalId>,
) -> Option<Option<LocArg>> {
    let table = input.table;
    if call.semantic.is_host() {
        return None;
    }
    if !input.fat_str && call.semantic.standard().is_some_and(|op| op.is_str()) {
        return None;
    }

    let mut intrinsic_loc: Option<LocArg> = None;
    match &call.callee {
        Callee::Direct(direct) => {
            let link_name = input.interns.str(direct.link_name)?;
            if link_name.is_empty() || host::is_marker_name(link_name) {
                return None;
            }
            // Fall back to SSA for tail-position direct self-recursive calls so self-TCO
            // eliminates stack frames in `dev` builds while keeping non-tail recursion fast.
            if link_name == input.name.as_str()
                && is_potential_self_tail_call(input.body, input.table, call)
            {
                return None;
            }
            referenced_globals.insert(link_name.to_owned());
        }
        Callee::Foreign { symbol, .. } => {
            let name = input.interns.str(*symbol)?;
            if name.is_empty() {
                return None;
            }
            referenced_globals.insert(name.to_owned());
        }
        Callee::Indirect { function, .. } => {
            screen_operand(
                input,
                function,
                screened_types,
                usage,
                referenced_globals,
                moved_since_init,
            )?;
        }
        Callee::Virtual { .. } => {
            let recv = call.arguments.first()?;
            let recv_peeled = table.peeled(recv.ty);
            let pointee = match table.get(recv_peeled)?.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    pointee
                }
                _ => return None,
            };
            if !matches!(
                table.get(table.peeled(pointee)).map(|d| &d.kind),
                Some(TypeKind::Dynamic { .. })
            ) {
                return None;
            }
        }
        Callee::Runtime { member, .. } => {
            let member_name = input.interns.str(*member)?;
            if member_name.is_empty()
                || !is_plain_ident(member_name)
                || member_name.starts_with("__mires_math_")
                || member_name == "dealloc"
            {
                return None;
            }
            // `emit_runtime_call` applies host-boundary string conversions (`bstr_in`/`bstr_out`
            // or `bstr_utf8_bytes`/`fstr_out`) in both `fat_str = false` and `fat_str = true`.
            if call
                .arguments
                .iter()
                .any(|a| crate::lower::bstr::reaches_str(table, a.ty))
            {
                return None;
            }
            if call.target.is_some() && crate::lower::bstr::reaches_str(table, call.destination.ty)
            {
                return None;
            }
        }
        Callee::Intrinsic { name, types, .. } => {
            let iname = input.interns.str(*name)?;
            intrinsic_loc = screen_intrinsic(
                input,
                bb,
                iname,
                types,
                call,
                location_keys,
                location_keys_computed,
                referenced_globals,
            )?;
        }
        Callee::Nop => {}
    }

    let loc_arg = match &call.callee {
        Callee::Nop => None,
        Callee::Intrinsic { .. } => intrinsic_loc,
        _ => resolve_call_loc_arg(
            input,
            call,
            location_keys,
            location_keys_computed,
            referenced_globals,
        )?,
    };

    for arg in &call.arguments {
        screen_operand(
            input,
            arg,
            screened_types,
            usage,
            referenced_globals,
            moved_since_init,
        )?;
    }

    if call.target.is_some() {
        screen_place(
            input,
            &call.destination,
            PlaceAccess::Write,
            screened_types,
            usage,
            moved_since_init,
        )?;
    }
    Some(loc_arg)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal intrinsic pre-screen helper threading cached LocationKeys"
)]
fn screen_intrinsic(
    input: &FastDevInput<'_>,
    bb: mires_object::jir::semantic::BlockId,
    name: &str,
    types: &[TypeId],
    call: &Call,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<Option<LocArg>> {
    let table = input.table;
    match name {
        "cold_path"
        | "assume"
        | "prefetch_read_data"
        | "prefetch_write_data"
        | "prefetch_read_instruction"
        | "prefetch_write_instruction"
        | "forget"
        | "abort"
        | "abort_immediate"
        | "unreachable"
        | "is_val_statically_known"
        | "ub_checks"
        | "contract_checks"
        | "overflow_checks"
        | "overflow_checks_on" => Some(None),
        "likely" | "unlikely" | "black_box" | "rustc_peek" => {
            (call.arguments.len() == 1).then_some(None)
        }
        "select_unpredictable" => (call.arguments.len() == 3).then_some(None),
        "integer_min" | "integer_max" => {
            if call.arguments.len() != 2 {
                return None;
            }
            let a_info = table.int_info(call.arguments[0].ty)?;
            let b_info = table.int_info(call.arguments[1].ty)?;
            let d_info = table.int_info(call.destination.ty)?;
            (a_info == b_info && a_info == d_info).then_some(None)
        }
        "assert_inhabited" => (!types.is_empty()).then_some(None),
        "size_of" => {
            let ty = *types.first()?;
            value::size_of(table, ty)?;
            table.int_info(call.destination.ty)?;
            Some(None)
        }
        "align_of" => {
            let ty = *types.first()?;
            value::align_of(table, ty)?;
            table.int_info(call.destination.ty)?;
            Some(None)
        }
        "variant_count" => {
            let _ = *types.first()?;
            table.int_info(call.destination.ty)?;
            Some(None)
        }
        "needs_drop" => {
            let ty = *types.first()?;
            table.get(ty)?;
            Some(None)
        }
        "caller_location" => {
            let loc = match call.track_caller {
                CallerLocation::Site(fact_id) => {
                    let fact = input.interns.source_fact(fact_id)?.clone();
                    ensure_location_site(
                        input,
                        fact,
                        location_keys,
                        location_keys_computed,
                        referenced_globals,
                    )?
                }
                CallerLocation::Forward => {
                    if !input.body.signature.abi.caller_location {
                        return None;
                    }
                    LocArg::Forward
                }
                CallerLocation::None | CallerLocation::NotTracked => {
                    if input.body.signature.abi.caller_location {
                        LocArg::Forward
                    } else {
                        let origin = input.origins?.terminator(bb)?;
                        let fact = input.interns.source_fact(origin.source?)?.clone();
                        ensure_location_site(
                            input,
                            fact,
                            location_keys,
                            location_keys_computed,
                            referenced_globals,
                        )?
                    }
                }
            };
            Some(Some(loc))
        }
        _ => None,
    }
}

fn ensure_location_site(
    input: &FastDevInput<'_>,
    fact: SourceFact,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<LocArg> {
    if !*location_keys_computed {
        *location_keys = find_unanimous_location_keys(input.table, input.interns);
        *location_keys_computed = true;
    }
    let _keys = location_keys.as_ref()?;
    let _ = referenced_globals;
    Some(LocArg::Site(fact))
}

/// Resolves the optional trailing caller `Location` argument for `call`, matching
/// `lower/js/call/mod.rs::caller_location_argument` 1:1.
fn resolve_call_loc_arg(
    input: &FastDevInput<'_>,
    call: &Call,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<Option<LocArg>> {
    match call.track_caller {
        CallerLocation::NotTracked => return Some(None),
        CallerLocation::Forward => {
            if !input.body.signature.abi.caller_location {
                return None;
            }
            return Some(Some(LocArg::Forward));
        }
        CallerLocation::Site(fact_id) => {
            let fact = input.interns.source_fact(fact_id)?.clone();
            let loc = ensure_location_site(
                input,
                fact,
                location_keys,
                location_keys_computed,
                referenced_globals,
            )?;
            return Some(Some(loc));
        }
        CallerLocation::None => {}
    }
    if !input.body.signature.abi.caller_location {
        return Some(None);
    }
    match &call.callee {
        Callee::Direct(direct) => {
            let Some(entry) = input.items.get(&direct.item) else {
                // Matches `call/mod.rs:883-889`: unemitted callee in an unreachable branch inside
                // a `#[track_caller]` body forwards `$loc`.
                return Some(Some(LocArg::Forward));
            };
            let params = entry.params?;
            if params != call.arguments.len() + usize::from(entry.caller_location) {
                return None;
            }
            Some(entry.caller_location.then_some(LocArg::Forward))
        }
        Callee::Foreign { .. } | Callee::Runtime { .. } | Callee::Indirect { .. } => Some(None),
        _ => None,
    }
}

fn resolve_assert_plan(
    input: &FastDevInput<'_>,
    bb: mires_object::jir::semantic::BlockId,
    msg: &AssertMessage,
    track_caller: CallerLocation,
    location_keys: &mut Option<LocationKeys>,
    location_keys_computed: &mut bool,
    referenced_globals: &mut BTreeSet<String>,
) -> Option<AssertPlan> {
    let lang_fn = assert_lang_fn(msg);
    let deps = summary_deps(input);
    let candidates: Vec<&JsName> = deps
        .iter()
        .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
        .collect();
    match candidates.as_slice() {
        [] => Some(AssertPlan::Abort(assert_abort_message(msg))),
        [panic_fn] => {
            let loc = match track_caller {
                CallerLocation::Site(id) => {
                    let fact = input.interns.source_fact(id)?.clone();
                    ensure_location_site(
                        input,
                        fact,
                        location_keys,
                        location_keys_computed,
                        referenced_globals,
                    )?
                }
                CallerLocation::Forward => {
                    if !input.body.signature.abi.caller_location {
                        return None;
                    }
                    LocArg::Forward
                }
                CallerLocation::None | CallerLocation::NotTracked => {
                    if input.body.signature.abi.caller_location {
                        LocArg::Forward
                    } else {
                        let origin = input.origins?.terminator(bb)?;
                        let fact = input.interns.source_fact(origin.source?)?.clone();
                        ensure_location_site(
                            input,
                            fact,
                            location_keys,
                            location_keys_computed,
                            referenced_globals,
                        )?
                    }
                }
            };
            referenced_globals.insert(panic_fn.as_str().to_owned());
            Some(AssertPlan::LangCall {
                panic_fn: (*panic_fn).clone(),
                loc,
            })
        }
        _ => None,
    }
}

/// Resolves `core::panic::Location`'s `(file, line, col)` field keys, preferring an authentic
/// `core::panic::Location` path (matching `lower/js/constant.rs::try_unique_core_location_keys`)
/// and falling back to unanimous `Location`-shaped structs in `table`, returning `None` on
/// ambiguity so `fast_dev` falls back cleanly.
fn find_unanimous_location_keys(table: &TypeTable, interns: &Interns) -> Option<LocationKeys> {
    let mut core_found: Option<LocationKeys> = None;
    let mut core_ambiguous = false;
    let mut any_found: Option<LocationKeys> = None;
    let mut any_ambiguous = false;

    for desc in table.iter() {
        let TypeKind::Adt {
            kind: AdtKind::Struct { name, fields },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let short_name = interns.str(*name).unwrap_or("");
        let full_name = desc.name.and_then(|id| interns.str(id)).unwrap_or("");
        let is_core_path = matches!(
            full_name,
            "core::panic::location::Location" | "core::panic::Location"
        ) || full_name.starts_with("core::panic::location::Location<")
            || full_name.starts_with("core::panic::Location<");
        if !is_core_path
            && short_name != "Location"
            && full_name != "Location"
            && !full_name.ends_with("::Location")
        {
            continue;
        }
        let non_zst: Vec<_> = fields
            .iter()
            .filter(|f| !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent))
            .collect();
        if non_zst.len() < 3 {
            continue;
        }
        let file_ty = non_zst[0].ty;
        let line_ty = non_zst[1].ty;
        let col_ty = non_zst[2].ty;
        let file_is_mut_str = value::is_mut_str_ptr(table, file_ty);
        let file_is_const_str = value::is_const_str_ptr(table, file_ty);
        if !file_is_mut_str && !file_is_const_str {
            continue;
        }
        if table.int_info(line_ty) != Some((false, 32))
            || table.int_info(col_ty) != Some((false, 32))
        {
            continue;
        }
        let (FieldKey::Name(fk), FieldKey::Name(lk), FieldKey::Name(ck)) =
            (non_zst[0].key, non_zst[1].key, non_zst[2].key)
        else {
            continue;
        };
        let (Some(file_key), Some(line_key), Some(col_key)) =
            (interns.str(fk), interns.str(lk), interns.str(ck))
        else {
            continue;
        };
        if file_key == "__proto__" || line_key == "__proto__" || col_key == "__proto__" {
            return None;
        }
        let cand = LocationKeys {
            file_key: file_key.to_owned(),
            file_is_mut_str,
            line_key: line_key.to_owned(),
            col_key: col_key.to_owned(),
        };
        let merge = |slot: &mut Option<LocationKeys>, ambig: &mut bool, c: &LocationKeys| {
            if let Some(prev) = slot.as_ref() {
                if prev.file_key != c.file_key
                    || prev.file_is_mut_str != c.file_is_mut_str
                    || prev.line_key != c.line_key
                    || prev.col_key != c.col_key
                {
                    *ambig = true;
                }
            } else {
                *slot = Some(c.clone());
            }
        };
        if is_core_path {
            merge(&mut core_found, &mut core_ambiguous, &cand);
        }
        merge(&mut any_found, &mut any_ambiguous, &cand);
    }

    if core_found.is_some() {
        return (!core_ambiguous).then_some(core_found).flatten();
    }
    (!any_ambiguous).then_some(any_found).flatten()
}

pub(super) fn assert_lang_fn(msg: &AssertMessage) -> &'static str {
    use mires_object::jir::semantic::{CoroutineDesugaring, CoroutineKind};
    match msg {
        AssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        AssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        AssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
        AssertMessage::Overflow { op, .. } => match op {
            BinaryOp::Add => "panic_const_add_overflow",
            BinaryOp::Sub => "panic_const_sub_overflow",
            BinaryOp::Mul => "panic_const_mul_overflow",
            BinaryOp::Div => "panic_const_div_overflow",
            BinaryOp::Rem => "panic_const_rem_overflow",
            BinaryOp::Shr => "panic_const_shr_overflow",
            BinaryOp::Shl => "panic_const_shl_overflow",
            _ => "panic_const_generic_overflow",
        },
        AssertMessage::OverflowNeg(_) => "panic_const_neg_overflow",
        AssertMessage::DivisionByZero(_) => "panic_const_div_by_zero",
        AssertMessage::RemainderByZero(_) => "panic_const_rem_by_zero",
        AssertMessage::ResumedAfterReturn(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed",
        },
        AssertMessage::ResumedAfterPanic(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_panic",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_panic",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_panic",
        },
        AssertMessage::ResumedAfterDrop(kind) => match kind {
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Async,
                ..
            } => "panic_const_async_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::AsyncGen,
                ..
            } => "panic_const_async_gen_fn_resumed_drop",
            CoroutineKind::Desugared {
                kind: CoroutineDesugaring::Gen,
                ..
            } => "panic_const_gen_fn_none_drop",
            CoroutineKind::Coroutine { .. } => "panic_const_coroutine_resumed_drop",
        },
        AssertMessage::NullPointer => "panic_null_pointer_dereference",
        AssertMessage::NullReference => "panic_null_reference_construction",
    }
}

fn assert_abort_message(msg: &AssertMessage) -> &'static str {
    match msg {
        AssertMessage::BoundsCheck { .. } => "index out of bounds",
        AssertMessage::DivisionByZero(..) => "attempt to divide by zero",
        AssertMessage::RemainderByZero(..) => {
            "attempt to calculate the remainder with a divisor of zero"
        }
        AssertMessage::OverflowNeg(..) => "attempt to negate with overflow",
        AssertMessage::Overflow { .. } => "attempt to compute with overflow",
        _ => "assertion failed",
    }
}

fn allocate_local_names(
    input: &FastDevInput<'_>,
    referenced_globals: &BTreeSet<String>,
) -> (IndexVec<LocalId, String>, Vec<String>, BTreeSet<String>) {
    let mut reserved: BTreeSet<String> = referenced_globals.clone();
    reserved.insert(input.name.as_str().to_owned());
    for builtin in [
        "__rt",
        "Math",
        "BigInt",
        "Array",
        "Object",
        "Error",
        "Number",
        "String",
        "Uint32Array",
        "Float32Array",
        "Float64Array",
        "undefined",
        "NaN",
        "Infinity",
        "arguments",
        "eval",
        "$bb",
        "$e",
        "$ex",
        "$loc",
    ] {
        reserved.insert(builtin.to_owned());
    }

    let mut spread_param_names = Vec::new();
    if let Some(spread) = input.body.signature.abi.spread {
        spread_param_names.reserve(usize::from(spread.arity));
        for i in 0..usize::from(spread.arity) {
            let base = format!("$sp{i}");
            let mut candidate = base.clone();
            let mut suffix = 0usize;
            while is_reserved(&candidate) || reserved.contains(&candidate) {
                suffix += 1;
                candidate = format!("{base}${suffix}");
            }
            reserved.insert(candidate.clone());
            spread_param_names.push(candidate);
        }
    }

    let readable = !input.opts.minify.is_enabled();
    let mut names = Vec::with_capacity(input.body.locals.len());

    for (local, _decl) in input.body.locals.iter_enumerated() {
        let base = if readable {
            input
                .origins
                .and_then(|o| o.local(local))
                .and_then(|orig| orig.local_name)
                .and_then(|id| input.interns.str(id))
                .filter(|s| !s.is_empty())
                .map(sanitize_ident)
                .filter(|s| !is_temp_like(s))
                .unwrap_or_else(|| format!("_{}", local.0))
        } else {
            format!("_{}", local.0)
        };
        let mut candidate = base.clone();
        let mut suffix = 0usize;
        while is_reserved(&candidate) || reserved.contains(&candidate) || is_temp_like(&candidate) {
            suffix += 1;
            candidate = format!("{base}${suffix}");
        }
        reserved.insert(candidate.clone());
        names.push(candidate);
    }

    (IndexVec::from(names), spread_param_names, reserved)
}

fn is_temp_like(s: &str) -> bool {
    s.strip_prefix("$t")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

// ---------------------------------------------------------------------------------------------
// Low-level JS formatting utilities
// ---------------------------------------------------------------------------------------------

pub(super) fn write_quoted_bstr(out: &mut String, text: &str) {
    write_js_string(out, text);
}

pub(super) fn write_quoted_host_str(out: &mut String, text: &str) {
    write_utf16_js_string(out, text);
}

pub(super) fn write_prop_access(out: &mut String, base: &str, key: &str) {
    out.push_str(base);
    if is_plain_ident(key) {
        out.push('.');
        out.push_str(key);
    } else {
        out.push('[');
        write_quoted_host_str(out, key);
        out.push(']');
    }
}

pub(super) fn write_prop_key(out: &mut String, key: &str) {
    if is_plain_ident(key) {
        out.push_str(key);
    } else {
        write_quoted_host_str(out, key);
    }
}

pub(super) fn format_int_lit(repr: IntRepr, value: i128) -> String {
    match repr {
        IntRepr::Number => value.to_string(),
        IntRepr::BigInt => format!("{value}n"),
    }
}

pub(super) fn format_u64_bigint_lit(signed: bool, bits: u32, raw: u128) -> String {
    if signed {
        format!("{}n", value::resign(true, bits, raw))
    } else {
        format!("{raw}n")
    }
}

/// Formats an `f64` using shortest exact IEEE-754 round-trip JavaScript numeric syntax, preserving
/// `-0`, `NaN`, `Infinity`, and `-Infinity`.
pub(super) fn write_f64_literal(out: &mut String, n: f64) {
    if n.is_nan() {
        out.push_str("NaN");
    } else if n.is_infinite() {
        out.push_str(if n > 0.0 { "Infinity" } else { "-Infinity" });
    } else if n == 0.0 {
        out.push_str(if n.is_sign_negative() { "-0" } else { "0" });
    } else {
        let _ = write!(out, "{n}");
    }
}
