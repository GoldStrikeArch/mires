//! Whole-program `&str` pointer/offset provenance demand analysis.
//!
//! By default, shared `&str` references lower to primitive JavaScript strings (UTF-16 in dev,
//! byte strings under `js-str=bytes`) for zero-overhead string operations and host FFI. Primitive
//! JS strings have no memory address or parent-slice offset, so slicing `"a + a"` into two `"a"`
//! subslices produces identical values.
//!
//! This analysis determines whether any reachable non-stdlib (`!core && !alloc`) function observes
//! `&str` pointer/offset provenance — e.g. `str::as_ptr() as usize - base.as_ptr() as usize`,
//! `offset_from`, `ptr::eq(a, b)` on `&str`, `(&str)::as_bytes().offset_from(&base.as_bytes())`,
//! `String::as_ptr() == s.as_str().as_ptr()`, or `&mut str -> &str` pointer identity — while
//! ignoring:
//!
//! - Internal `core`/`alloc` stdlib plumbing (`str::eq`, `str::len`, `str::chars`, `str::is_ascii`,
//!   `count_chars`, `align_offset`, `align_to`, `fmt::Display`, etc.);
//! - Pure small-alignment checks (`(ptr as usize) & mask` with `mask <= 63`, `addr % align` with
//!   power-of-two `align <= 64`) and null checks (`ptr == null` / `(ptr as usize) == 0`);
//! - Same-origin byte-slice cursor arithmetic (e.g. inlined `core::slice::Iter` or `memchr`
//!   computing `ptr == end` or `end.offset_from_unsigned(ptr)` on pointers derived from one single
//!   `s.as_bytes()` buffer, where the base address cancels out algebraically).
//!
//! When [`analyze_reachable`] returns `false`, the link step leaves the default primitive-string
//! lowering untouched (0% speed/size regression, byte-identical output). When it returns `true`,
//! the link step promotes `&str` to `{ $b, $o, $l }` fat slices (`PointerForm::FatSlice`) unified
//! with `&mut str` / `*const str` / `Box<str>`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use rcgjs_object::jir::semantic::{BinaryOp, Callee, CastKind, ConstTree, UnaryOp};
use rcgjs_object::jir::types::{
    FieldKey, NominalForm, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::byte_views::{
    collect_reachable_items, collect_std_crate_ids, reachable_blocks,
};
use crate::analysis::reach;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// Override policy controlled by `JSC_STR_PROVENANCE=auto|fat|off`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StrProvenanceMode {
    /// Run whole-program demand analysis (default).
    Auto,
    /// Force fat-slice `&str` lowering unconditionally.
    Fat,
    /// Force primitive-string `&str` lowering unconditionally.
    Off,
}

/// Reads `JSC_STR_PROVENANCE` (`auto`, `fat`, `off`; defaults to `auto`).
pub fn env_mode() -> StrProvenanceMode {
    match std::env::var("JSC_STR_PROVENANCE").ok().as_deref() {
        Some("fat" | "FAT" | "1" | "true") => StrProvenanceMode::Fat,
        Some("off" | "OFF" | "0" | "false") => StrProvenanceMode::Off,
        _ => StrProvenanceMode::Auto,
    }
}

fn str_prov_debug_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(
        || match std::env::var("RCGJS_STR_PROV_DEBUG").ok().as_deref() {
            None | Some("" | "0") => 0,
            Some("2" | "verbose") => 2,
            Some(_) => 1,
        },
    )
}

fn str_prov_debug_enabled() -> bool {
    str_prov_debug_level() > 0
}

/// Computes whether the reachable program requires fat-slice `{ $b, $o, $l }` `&str` provenance.
pub fn analyze_reachable(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
) -> bool {
    analyze_reachable_with_mode(table, funcs, native_bodies, extra_roots, env_mode())
}

/// Same as [`analyze_reachable`] with an explicit [`StrProvenanceMode`] (used by tests).
pub fn analyze_reachable_with_mode(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    extra_roots: &[String],
    mode: StrProvenanceMode,
) -> bool {
    let debug = str_prov_debug_enabled();
    match mode {
        StrProvenanceMode::Fat => {
            if debug {
                eprintln!("[str-prov] forced fat_str=true via JSC_STR_PROVENANCE=fat");
            }
            return true;
        }
        StrProvenanceMode::Off => {
            if debug {
                eprintln!("[str-prov] forced fat_str=false via JSC_STR_PROVENANCE=off");
            }
            return false;
        }
        StrProvenanceMode::Auto => {}
    }

    let std_crate_ids = collect_std_crate_ids(table);
    let reachable_items = collect_reachable_items(table, funcs, native_bodies, extra_roots);

    // Precompute reachable blocks and metadata for every reachable JIR function.
    let mut active_funcs: Vec<ActiveFunc<'_>> = Vec::new();
    for name in &reachable_items {
        if native_bodies.contains_key(name) {
            continue;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if reach::is_host_delegated_body(item, true) {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let reached = reachable_blocks(func, &interns.types);
        let facts = FuncFacts::build(func, &reached);
        let is_std = is_std_item(item, &std_crate_ids);
        active_funcs.push(ActiveFunc {
            name,
            func,
            interns,
            reached,
            facts,
            is_std,
        });
    }

    // Phase 1a: Fixed-point over return-flow summaries (`param_ret_*`, `returns_str_raw`).
    // Return flow MUST converge before computing observations (`param_solo_obs`, `param_pair_obs`),
    // because an uninitialized `param_ret_passthrough == 0` on iteration 0 makes a same-origin
    // pair `(found, start)` look like `(empty, start)` and would falsely poison `param_solo_obs`.
    let mut summaries: BTreeMap<JsName, FuncSummary> = BTreeMap::new();
    for af in &active_funcs {
        summaries.insert(af.name.clone(), FuncSummary::default());
    }

    const MAX_SUMMARY_ITERS: usize = 16;
    for _ in 0..MAX_SUMMARY_ITERS {
        let mut changed = false;
        for af in &active_funcs {
            let next = compute_summary(af, &std_crate_ids, &summaries, false);
            let slot = summaries.entry(af.name.clone()).or_default();
            if slot.merge_returns_from(&next) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Phase 1b: Fixed-point over observation summaries (`param_solo_obs`, `param_pair_obs`),
    // using the converged return-flow summaries from Phase 1a.
    for _ in 0..MAX_SUMMARY_ITERS {
        let mut changed = false;
        for af in &active_funcs {
            let next = compute_summary(af, &std_crate_ids, &summaries, true);
            let slot = summaries.entry(af.name.clone()).or_default();
            if slot.merge_obs_from(&next) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Phase 2: Demand detection over reachable NON-stdlib functions only.
    let mut triggered = false;
    for af in &active_funcs {
        if af.is_std {
            continue;
        }
        if let Some(reason) = detect_func_demand(af, &std_crate_ids, &summaries) {
            triggered = true;
            if debug {
                eprintln!("[str-prov] trigger in `{}`: {reason}", af.name.as_str());
            } else {
                return true;
            }
        }
    }

    if debug {
        eprintln!("[str-prov] result: fat_str={triggered}");
    }
    triggered
}

/// Precomputed metadata for one reachable JIR function analyzed by Phase 1 & Phase 2.
struct ActiveFunc<'a> {
    name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    reached: BTreeSet<RBlockId>,
    facts: FuncFacts,
    is_std: bool,
}

/// Per-function interprocedural provenance summary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct FuncSummary {
    /// Bit `i` (`i < 64`): parameter `i`'s pointer provenance/address is observed independently
    /// (not cancelled against the same parameter, and not a pure small-alignment/null check), or
    /// compared against a non-parameter pointer.
    param_solo_obs: u64,
    /// Ordered pairs `(i, j)` (`i < j < 64`): parameters `i` and `j` have their pointers compared
    /// or subtracted (`offset_from*` or `(p_i as usize) - (p_j as usize)`) against each other.
    param_pair_obs: BTreeSet<(u8, u8)>,
    /// Bit `i`: parameter `i` yields a `StrRaw` pointer in the return value (e.g. `str::as_ptr`).
    param_ret_str_raw: u64,
    /// Bit `i`: parameter `i` yields a `StrBytes` slice in the return value (e.g. `str::as_bytes`).
    param_ret_str_bytes: u64,
    /// Bit `i`: parameter `i`'s existing provenance taint passes through to the return value.
    param_ret_passthrough: u64,
    /// Bit `i`: function returns the exposed integer address (`PointerExposeProvenance`) of
    /// parameter `i` without observing it directly (e.g. `core::ptr::addr`,
    /// `memchr::ext::Pointer::as_usize`).
    param_ret_addr: u64,
    /// Function returns a `StrRaw` pointer created internally (e.g. from a `&'static str` const).
    returns_str_raw: bool,
}

impl FuncSummary {
    fn merge_returns_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let raw = self.param_ret_str_raw | other.param_ret_str_raw;
        if raw != self.param_ret_str_raw {
            self.param_ret_str_raw = raw;
            changed = true;
        }
        let bytes = self.param_ret_str_bytes | other.param_ret_str_bytes;
        if bytes != self.param_ret_str_bytes {
            self.param_ret_str_bytes = bytes;
            changed = true;
        }
        let pass = self.param_ret_passthrough | other.param_ret_passthrough;
        if pass != self.param_ret_passthrough {
            self.param_ret_passthrough = pass;
            changed = true;
        }
        let addr = self.param_ret_addr | other.param_ret_addr;
        if addr != self.param_ret_addr {
            self.param_ret_addr = addr;
            changed = true;
        }
        if other.returns_str_raw && !self.returns_str_raw {
            self.returns_str_raw = true;
            changed = true;
        }
        changed
    }

    fn merge_obs_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let solo = self.param_solo_obs | other.param_solo_obs;
        if solo != self.param_solo_obs {
            self.param_solo_obs = solo;
            changed = true;
        }
        for pair in &other.param_pair_obs {
            if self.param_pair_obs.insert(*pair) {
                changed = true;
            }
        }
        changed
    }
}

fn is_std_item(item: &LinkItem, std_crate_ids: &BTreeSet<u64>) -> bool {
    item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .body
            .as_ref()
            .is_some_and(|b| std_crate_ids.contains(&b.item.definition.crate_id))
}

fn is_std_alignment_helper(name: &JsName, is_std: bool) -> bool {
    if !is_std {
        return false;
    }
    let s = name.as_str();
    s.contains("align_offset") || s.contains("align_to")
}

fn is_std_adt(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    matches!(&desc.kind, TypeKind::Adt { def, .. } if std_crate_ids.contains(&def.crate_id))
}

/// Whether `(ty, field_idx)` is the private `template` field of `core::fmt::Arguments`.
///
/// In Rust 1.99, `core::fmt::Arguments::from_str(s)` packs `s.as_ptr()` into `Arguments.template`
/// and `(s.len() << 1) | 1` into `Arguments.args`, and MIR inlining exposes this struct literal at
/// `write!`/`writeln!` call sites targeting `&mut dyn fmt::Write`. Passing `Arguments` to
/// `fmt::Write::write_fmt` only reads the template bytes sequentially (reconstructing a `&str` for
/// `write_str`) and does NOT observe string address provenance; any concrete `impl fmt::Write`
/// that observes `as_ptr()` on `write_str`'s argument is analyzed directly via the vtable.
/// Meanwhile, the `args` field (field 1) still propagates taint so formatting a pointer such as
/// `write!(dyn_writer, "{:p}", s.as_ptr())` continues to fail closed (`fat_str = true`).
fn is_fmt_arguments_template_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    field_idx: usize,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if field_idx != 0 {
        return false;
    }
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let TypeKind::Adt {
        def,
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return false;
    };
    if !std_crate_ids.contains(&def.crate_id) {
        return false;
    }
    if let Some(name) = desc.name.and_then(|id| interns.str(id)) {
        if !name.contains("Arguments") {
            return false;
        }
    }
    let [variant] = variants.as_slice() else {
        return false;
    };
    let [f0, f1] = variant.fields.as_slice() else {
        return false;
    };
    let field_name = |key: FieldKey| match key {
        FieldKey::Name(id) => interns.str(id),
        _ => None,
    };
    field_name(f0.key) == Some("template") && field_name(f1.key) == Some("args")
}

fn is_const_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    value::is_const_str_ptr(table, ty)
}

fn is_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_byte_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Reference { pointee, .. }) => matches!(
            value::kind(table, table.peeled(*pointee)),
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
        ),
        _ => false,
    }
}

fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

fn is_str_bytes_carrier(table: &TypeTable, ty: TypeId, std_crate_ids: &BTreeSet<u64>) -> bool {
    let peeled = table.peeled(ty);
    if is_const_str_ref(table, peeled) || is_owned_string(table, peeled) {
        return false;
    }
    match value::kind(table, peeled) {
        Some(TypeKind::Adt { def, .. }) => std_crate_ids.contains(&def.crate_id),
        _ => true,
    }
}

fn is_string_or_ref_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let inner = match value::kind(table, peeled) {
        Some(TypeKind::Reference { pointee, .. }) => table.peeled(*pointee),
        _ => peeled,
    };
    table
        .get(inner)
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

fn is_ptr_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_addr_pair_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Sub
            | BinaryOp::SubUnchecked
            | BinaryOp::SubWithOverflow
            | BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Cmp
    )
}

fn is_offset_from_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr"
    )
}

fn is_str_raw_transmute_target(table: &TypeTable, to: TypeId) -> bool {
    let peeled = table.peeled(to);
    match value::kind(table, peeled) {
        Some(TypeKind::RawPointer { .. } | TypeKind::Integer { .. }) => true,
        Some(TypeKind::Tuple(elems)) => elems.iter().any(|e| {
            is_raw_ptr(table, *e)
                || matches!(
                    value::kind(table, table.peeled(*e)),
                    Some(TypeKind::Integer { .. })
                )
        }),
        _ => false,
    }
}

/// Precomputed per-function scalar constants, null-pointer flags, cell-pointer aliases, and
/// reverse use lists over reachable blocks.
struct FuncFacts {
    int_consts: Vec<Option<u128>>,
    null_ptrs: Vec<bool>,
    cell_alias: Vec<Option<CellId>>,
    val_alias: Vec<Option<ValueId>>,
    /// For each `ValueId`, the reachable `(block_idx, op_idx)` sites reading it.
    op_uses: Vec<Vec<(RBlockId, usize)>>,
    /// Whether each `ValueId` is read by any reachable block terminator (including `Return` or
    /// `Switch`).
    term_uses: Vec<bool>,
    /// Whether each `ValueId` is returned directly (or via `Copy`/`Move`) by a reachable `Return`.
    returned_vals: Vec<bool>,
    /// Ordered reachable block indices in `func.blocks`.
    reached_indices: Vec<RBlockId>,
}

impl FuncFacts {
    fn build(func: &Func, reached: &BTreeSet<RBlockId>) -> Self {
        let n = func.values.len();
        let mut int_consts: Vec<Option<u128>> = vec![None; n];
        let mut null_ptrs: Vec<bool> = vec![false; n];
        let mut cell_alias: Vec<Option<CellId>> = vec![None; n];
        let mut val_alias: Vec<Option<ValueId>> = vec![None; n];
        let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n];
        let mut term_uses: Vec<bool> = vec![false; n];
        let mut returned_vals: Vec<bool> = vec![false; n];
        let mut reached_indices = Vec::new();

        for (b_idx, block) in func.blocks.iter_enumerated() {
            if !reached.contains(&block.id) {
                continue;
            }
            reached_indices.push(b_idx);
            for (o_idx, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = op_uses.get_mut(u.0 as usize) {
                        list.push((b_idx, o_idx));
                    }
                });
                if let Some(res) = op.result {
                    let r = res.0 as usize;
                    match &op.kind {
                        OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                            int_consts[r] = Some(*bits);
                            if *bits == 0 {
                                null_ptrs[r] = true;
                            }
                        }
                        OpKind::Const(ConstTree::Address(0)) => {
                            null_ptrs[r] = true;
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } => {
                            cell_alias[r] = Some(*c);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            ..
                        } => {
                            val_alias[r] = Some(*v);
                        }
                        _ => {}
                    }
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                    returned_vals[v.0 as usize] = true;
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    term_uses[scrut.0 as usize] = true;
                    for (_, _, args) in cases {
                        for a in args {
                            term_uses[a.0 as usize] = true;
                        }
                    }
                    for a in &default.1 {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Goto(_, args) => {
                    for a in args {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Throw(Some(v)) => {
                    term_uses[v.0 as usize] = true;
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    for a in &normal.1 {
                        term_uses[a.0 as usize] = true;
                    }
                    for a in &unwind.1 {
                        term_uses[a.0 as usize] = true;
                    }
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }

        // Propagate simple constants, null pointers, and cell aliases through copies/casts.
        for _ in 0..4 {
            let mut changed = false;
            for &b_idx in &reached_indices {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    let r = res.0 as usize;
                    match &op.kind {
                        OpKind::Copy(v) | OpKind::Move(v) => {
                            let vi = v.0 as usize;
                            if int_consts[r].is_none() && int_consts[vi].is_some() {
                                int_consts[r] = int_consts[vi];
                                changed = true;
                            }
                            if !null_ptrs[r] && null_ptrs[vi] {
                                null_ptrs[r] = true;
                                changed = true;
                            }
                            if cell_alias[r].is_none() && cell_alias[vi].is_some() {
                                cell_alias[r] = cell_alias[vi];
                                changed = true;
                            }
                            if val_alias[r].is_none() && val_alias[vi].is_some() {
                                val_alias[r] = val_alias[vi];
                                changed = true;
                            }
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::IntToInt
                                | CastKind::PtrToPtr
                                | CastKind::PointerWithExposedProvenance,
                            v,
                            ..
                        } => {
                            let vi = v.0 as usize;
                            if int_consts[r].is_none() && int_consts[vi].is_some() {
                                int_consts[r] = int_consts[vi];
                                changed = true;
                            }
                            if !null_ptrs[r] && null_ptrs[vi] {
                                null_ptrs[r] = true;
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            int_consts,
            null_ptrs,
            cell_alias,
            val_alias,
            op_uses,
            term_uses,
            returned_vals,
            reached_indices,
        }
    }
}

/// Classification of how an exposed integer address (`PointerExposeProvenance` or `param_ret_addr`)
/// is consumed within a function.
struct AddrUseOutcome {
    /// Whether the address escapes or is observed outside pure alignment/null checks and
    /// pair-comparison/subtraction ops (e.g. returned, passed to a call, stored, added, hashed).
    escapes_or_solo: bool,
    /// Whether the address is directly returned via `RTerm::Return` (and nowhere else observed).
    purely_returned: bool,
    /// Partner operands compared or subtracted against this address (`a - b`, `a < b`, etc.).
    pair_partners: Vec<ValueId>,
}

fn classify_exposed_addr_uses(func: &Func, facts: &FuncFacts, addr: ValueId) -> AddrUseOutcome {
    let mut escapes_or_solo = false;
    let mut purely_returned = false;
    let mut has_non_return_obs = false;
    let mut pair_partners = Vec::new();
    let mut visited = BTreeSet::new();
    let mut queue: VecDeque<(ValueId, bool)> = VecDeque::new();
    queue.push_back((addr, false));
    visited.insert((addr, false));

    while let Some((cur, must_mask)) = queue.pop_front() {
        let ci = cur.0 as usize;
        if facts.term_uses[ci] {
            if !must_mask && facts.returned_vals[ci] {
                purely_returned = true;
            } else {
                escapes_or_solo = true;
                has_non_return_obs = true;
            }
        }
        for &(b_idx, o_idx) in &facts.op_uses[ci] {
            let Some(op) = func.blocks[b_idx].op(o_idx) else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, must_mask)) {
                            queue.push_back((res, must_mask));
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    ..
                } if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, must_mask)) {
                            queue.push_back((res, must_mask));
                        }
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Neg,
                    v,
                    ..
                } if *v == cur => {
                    if let Some(res) = op.result {
                        if visited.insert((res, true)) {
                            queue.push_back((res, true));
                        }
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } => {
                    let other = if *l == cur { *r } else { *l };
                    if facts.int_consts[other.0 as usize].is_some_and(|c| c <= 63) {
                        // Pure small-alignment mask (up to 64-byte alignment): destroys address
                        // provenance. Do not traverse further uses.
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Rem,
                    l,
                    r,
                    ..
                } if !must_mask && *l == cur => {
                    if facts.int_consts[r.0 as usize]
                        .is_some_and(|c| (1..=64).contains(&c) && c.is_power_of_two())
                    {
                        // Pure power-of-two alignment modulo <= 64.
                    } else {
                        escapes_or_solo = true;
                        has_non_return_obs = true;
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Eq | BinaryOp::Ne,
                    l,
                    r,
                    ..
                } if !must_mask => {
                    let other = if *l == cur { *r } else { *l };
                    if facts.int_consts[other.0 as usize] == Some(0) {
                        // Null check `(ptr as usize) == 0` / `!= 0`: not provenance.
                    } else {
                        has_non_return_obs = true;
                        pair_partners.push(other);
                    }
                }
                OpKind::Binary { op: bop, l, r, .. } if !must_mask && is_addr_pair_op(*bop) => {
                    let other = if *l == cur { *r } else { *l };
                    has_non_return_obs = true;
                    pair_partners.push(other);
                }
                _ => {
                    escapes_or_solo = true;
                    has_non_return_obs = true;
                }
            }
        }
    }

    if purely_returned && !has_non_return_obs && pair_partners.is_empty() {
        // Pure address-extraction wrapper (e.g. `core::ptr::addr`, `Pointer::as_usize`).
        return AddrUseOutcome {
            escapes_or_solo: false,
            purely_returned: true,
            pair_partners,
        };
    }

    if purely_returned {
        escapes_or_solo = true;
    }

    AddrUseOutcome {
        escapes_or_solo,
        purely_returned: false,
        pair_partners,
    }
}

// ============================================================================
// Phase 1: Interprocedural Summary Computation
// ============================================================================

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
enum ParamKind {
    #[default]
    Direct,
    StrBytes,
    StrRaw,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct ParamTaint {
    /// Bitmask of parameters (`0..64`) contributing to this value.
    params: u64,
    /// Strongest provenance kind among those parameters.
    kind: ParamKind,
    /// Whether a local/const `StrRaw` pointer (not from a parameter) also contributes.
    local_str_raw: bool,
}

impl ParamTaint {
    const NONE: Self = Self {
        params: 0,
        kind: ParamKind::Direct,
        local_str_raw: false,
    };

    const LOCAL_STR_RAW: Self = Self {
        params: 0,
        kind: ParamKind::Direct,
        local_str_raw: true,
    };

    fn param(idx: u8) -> Self {
        Self {
            params: 1u64 << idx,
            kind: ParamKind::Direct,
            local_str_raw: false,
        }
    }

    fn is_empty(self) -> bool {
        self.params == 0 && !self.local_str_raw
    }

    fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            params: self.params | other.params,
            kind: self.kind.max(other.kind),
            local_str_raw: self.local_str_raw | other.local_str_raw,
        }
    }

    fn upgrade_str_raw(self) -> Self {
        if self.params != 0 {
            Self {
                params: self.params,
                kind: ParamKind::StrRaw,
                local_str_raw: self.local_str_raw,
            }
        } else {
            Self::LOCAL_STR_RAW
        }
    }

    fn upgrade_str_bytes(self) -> Self {
        if self.params != 0 {
            Self {
                params: self.params,
                kind: self.kind.max(ParamKind::StrBytes),
                local_str_raw: self.local_str_raw,
            }
        } else {
            self
        }
    }
}

fn for_each_bit(mut mask: u64, mut f: impl FnMut(u8)) {
    while mask != 0 {
        let bit = mask.trailing_zeros() as u8;
        f(bit);
        mask &= mask - 1;
    }
}

fn compute_summary(
    af: &ActiveFunc<'_>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &BTreeMap<JsName, FuncSummary>,
    collect_obs: bool,
) -> FuncSummary {
    let facts = &af.facts;
    let (val_taint, addr_taint) = propagate_summary_taint(af, facts, std_crate_ids, summaries);
    collect_summary_obs(
        af,
        facts,
        &val_taint,
        &addr_taint,
        std_crate_ids,
        summaries,
        collect_obs,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "single intra-function parameter taint propagation loop over all JIR OpKind variants"
)]
fn propagate_summary_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &BTreeMap<JsName, FuncSummary>,
) -> (Vec<ParamTaint>, Vec<ParamTaint>) {
    let func = af.func;
    let interns = af.interns;
    let reached = &af.reached;
    let ty_table = &interns.types;

    let mut val_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.values.len()];
    // Tracks the pointer taint of exposed integer addresses so `(a as usize) - (b as usize)` can
    // resolve partner origins cleanly.
    let mut addr_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.values.len()];
    let mut cell_taint: Vec<ParamTaint> = vec![ParamTaint::NONE; func.cells.len()];

    for (idx, param) in func.params.iter().enumerate() {
        if idx < 64 {
            val_taint[param.0 as usize] = ParamTaint::param(idx as u8);
        }
    }

    // Intra-function fixed point over SSA values, cells, and block params.
    for _ in 0..8 {
        let mut changed = false;
        for &b_idx in &facts.reached_indices {
            let block = &func.blocks[b_idx];
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                        if next != cell_taint[cell.0 as usize] {
                            cell_taint[cell.0 as usize] = next;
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(cell) = facts.cell_alias[ptr.0 as usize] {
                            let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                            if next != cell_taint[cell.0 as usize] {
                                cell_taint[cell.0 as usize] = next;
                                changed = true;
                            }
                        }
                        if let Some(base) = facts.val_alias[ptr.0 as usize] {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        let base_ty = func.values[*base].ty;
                        if !is_fmt_arguments_template_field(
                            ty_table,
                            interns,
                            base_ty,
                            *field as usize,
                            std_crate_ids,
                        ) {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let res_ty = func.values[res].ty;
                let mut next = val_taint[r];
                let mut next_addr = addr_taint[r];

                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => {
                        next = next.join(val_taint[v.0 as usize]);
                        next_addr = next_addr.join(addr_taint[v.0 as usize]);
                    }
                    OpKind::CellLoad(c) => {
                        next = next.join(cell_taint[c.0 as usize]);
                    }
                    OpKind::Deref(ptr) | OpKind::Field { base: ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::BorrowView { root, .. } => {
                        let base = match root {
                            Root::Cell(c) => cell_taint[c.0 as usize],
                            Root::Value(v) => val_taint[v.0 as usize],
                        };
                        next = next.join(base);
                    }
                    OpKind::RawView { root, path, .. } => {
                        let (base_taint, base_ty) = match root {
                            Root::Cell(c) => (cell_taint[c.0 as usize], func.cells[*c].ty),
                            Root::Value(v) => (val_taint[v.0 as usize], func.values[*v].ty),
                        };
                        if is_const_str_ref(ty_table, base_ty)
                            && matches!(path.first(), Some(Proj::Deref))
                        {
                            next = next.join(base_taint.upgrade_str_raw());
                        } else {
                            next = next.join(base_taint);
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => {
                        next = next.join(val_taint[l.0 as usize]);
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        // Propagate parameter taints across fields; do not carry `StrBytes` into
                        // user-defined ADTs (e.g. `SliceRead`) or `core::fmt::Arguments.template`.
                        let allow_str_bytes = is_str_bytes_carrier(ty_table, *ty, std_crate_ids);
                        let mut acc = ParamTaint::NONE;
                        for (idx, f) in fields.iter().enumerate() {
                            if is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                *ty,
                                idx,
                                std_crate_ids,
                            ) {
                                continue;
                            }
                            let ft = val_taint[f.0 as usize];
                            if ft.kind == ParamKind::StrBytes
                                && !ft.local_str_raw
                                && !allow_str_bytes
                            {
                                continue;
                            }
                            acc = acc.join(ft);
                        }
                        if !acc.is_empty() {
                            next = next.join(acc);
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        let vt = val_taint[v.0 as usize];
                        match kind {
                            CastKind::PointerExposeProvenance => {
                                next_addr = next_addr.join(vt);
                            }
                            CastKind::IntToInt => {
                                next_addr = next_addr.join(addr_taint[v.0 as usize]);
                            }
                            CastKind::Transmute => {
                                if is_const_str_ref(ty_table, *from)
                                    && is_byte_slice_ref(ty_table, *to)
                                {
                                    next = next.join(vt.upgrade_str_bytes());
                                } else if is_const_str_ref(ty_table, *from)
                                    && is_str_raw_transmute_target(ty_table, *to)
                                {
                                    next = next.join(vt.upgrade_str_raw());
                                } else {
                                    next = next.join(vt);
                                }
                            }
                            _ => {
                                if is_const_str_ref(ty_table, *from) && is_raw_ptr(ty_table, *to) {
                                    next = next.join(vt.upgrade_str_raw());
                                } else if is_const_str_ref(ty_table, *from)
                                    && is_byte_slice_ref(ty_table, *to)
                                {
                                    next = next.join(vt.upgrade_str_bytes());
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname, args, ..
                    } => match interns.str(*iname) {
                        Some("offset" | "arith_offset" | "slice_get_unchecked") => {
                            if let Some(a0) = args.first() {
                                next = next.join(val_taint[a0.0 as usize]);
                            }
                        }
                        Some("transmute") => {
                            if let Some(a0) = args.first() {
                                let from = func.values[*a0].ty;
                                let vt = val_taint[a0.0 as usize];
                                if is_const_str_ref(ty_table, from)
                                    && is_byte_slice_ref(ty_table, res_ty)
                                {
                                    next = next.join(vt.upgrade_str_bytes());
                                } else if is_const_str_ref(ty_table, from)
                                    && is_str_raw_transmute_target(ty_table, res_ty)
                                {
                                    next = next.join(vt.upgrade_str_raw());
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(csum) = interns.str(*link_name).and_then(|s| summaries.get(s)) {
                            if csum.returns_str_raw {
                                next = next.join(ParamTaint::LOCAL_STR_RAW);
                            }
                            for (i, a) in args.iter().enumerate() {
                                if i >= 64 {
                                    break;
                                }
                                let bit = 1u64 << i;
                                let at = val_taint[a.0 as usize];
                                if csum.param_ret_str_raw & bit != 0 {
                                    next = next.join(at.upgrade_str_raw());
                                }
                                if csum.param_ret_str_bytes & bit != 0 {
                                    next = next.join(at.upgrade_str_bytes());
                                }
                                if csum.param_ret_passthrough & bit != 0 {
                                    next = next.join(at);
                                }
                                if csum.param_ret_addr & bit != 0 {
                                    next_addr = next_addr.join(at);
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // A safe `&str` or freshly-owned `String` is never an escaped raw pointer or
                // raw byte-slice view: downgrade `StrRaw`/`StrBytes` back to `Direct` on `&str`,
                // and clear provenance taint on owned `String`. Also do not carry `StrBytes` into
                // non-stdlib user ADTs (such as `serde_json::SliceRead`).
                if is_const_str_ref(ty_table, res_ty) {
                    next = ParamTaint {
                        params: next.params,
                        kind: ParamKind::Direct,
                        local_str_raw: false,
                    };
                } else if is_owned_string(ty_table, res_ty)
                    || (next.kind == ParamKind::StrBytes
                        && !next.local_str_raw
                        && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids))
                {
                    next = ParamTaint::NONE;
                }

                if next != val_taint[r] {
                    val_taint[r] = next;
                    changed = true;
                }
                if next_addr != addr_taint[r] {
                    addr_taint[r] = next_addr;
                    changed = true;
                }
            }

            // Propagate across CFG edges to block parameters.
            let mut propagate_edge = |target: RBlockId, edge_args: &[ValueId]| {
                if !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args.iter()) {
                    let next = val_taint[param.0 as usize].join(val_taint[arg.0 as usize]);
                    if next != val_taint[param.0 as usize] {
                        val_taint[param.0 as usize] = next;
                        changed = true;
                    }
                    let next_a = addr_taint[param.0 as usize].join(addr_taint[arg.0 as usize]);
                    if next_a != addr_taint[param.0 as usize] {
                        addr_taint[param.0 as usize] = next_a;
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t, args) => propagate_edge(*t, args),
                RTerm::Switch { cases, default, .. } => {
                    for (_, t, args) in cases {
                        propagate_edge(*t, args);
                    }
                    propagate_edge(default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    propagate_edge(normal.0, &normal.1);
                    propagate_edge(unwind.0, &unwind.1);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
        if !changed {
            break;
        }
    }

    (val_taint, addr_taint)
}

#[allow(
    clippy::too_many_lines,
    reason = "single-pass observation collector pairs each JIR op kind with summary return recording"
)]
fn collect_summary_obs(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    val_taint: &[ParamTaint],
    addr_taint: &[ParamTaint],
    std_crate_ids: &BTreeSet<u64>,
    summaries: &BTreeMap<JsName, FuncSummary>,
    collect_obs: bool,
) -> FuncSummary {
    let name = af.name;
    let func = af.func;
    let interns = af.interns;
    let is_std = af.is_std;
    let ty_table = &interns.types;
    let ignore_obs = is_std_alignment_helper(name, is_std);

    let mut out = FuncSummary::default();
    let verbose = collect_obs && str_prov_debug_level() >= 2;
    let mut solo_reason: Option<String> = None;

    // Helper: record a pair comparison / offset_from between two parameter taints.
    let record_pair = |out: &mut FuncSummary,
                       solo_reason: &mut Option<String>,
                       a: ParamTaint,
                       b: ParamTaint,
                       a_is_null: bool,
                       b_is_null: bool,
                       why: &str| {
        if !collect_obs || ignore_obs || a_is_null || b_is_null || (a.is_empty() && b.is_empty()) {
            return;
        }
        let prev_solo = out.param_solo_obs;
        if a.local_str_raw || b.local_str_raw || a.params == 0 || b.params == 0 {
            out.param_solo_obs |= a.params | b.params;
        } else {
            for_each_bit(a.params, |p1| {
                for_each_bit(b.params, |p2| {
                    if p1 == p2 {
                        if a.kind == ParamKind::StrRaw || b.kind == ParamKind::StrRaw {
                            out.param_solo_obs |= 1u64 << p1;
                        }
                        // Otherwise same-parameter subtraction/comparison cancels out!
                    } else {
                        out.param_pair_obs.insert((p1.min(p2), p1.max(p2)));
                    }
                });
            });
        }
        if verbose && prev_solo == 0 && out.param_solo_obs != 0 && solo_reason.is_none() {
            *solo_reason = Some(format!("{why} ({a:?} vs {b:?})"));
        }
    };

    // Collect observations and return summaries across reachable blocks.
    for &b_idx in &facts.reached_indices {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            let prev_solo = out.param_solo_obs;
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v,
                    ..
                } => {
                    if let Some(res) = op.result {
                        let vt = val_taint[v.0 as usize];
                        let use_out = classify_exposed_addr_uses(func, facts, res);
                        if use_out.purely_returned {
                            if vt.params != 0 && vt.kind == ParamKind::Direct && !vt.local_str_raw {
                                out.param_ret_addr |= vt.params;
                            } else if collect_obs && !ignore_obs {
                                out.param_solo_obs |= vt.params;
                            }
                        } else if collect_obs {
                            if use_out.escapes_or_solo && !ignore_obs {
                                out.param_solo_obs |= vt.params;
                            }
                            for partner in use_out.pair_partners {
                                record_pair(
                                    &mut out,
                                    &mut solo_reason,
                                    vt,
                                    addr_taint[partner.0 as usize],
                                    false,
                                    facts.int_consts[partner.0 as usize] == Some(0),
                                    "expose_pair",
                                );
                            }
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    ..
                } => {
                    // Format-argument constructors like `Argument::new_pointer(&p)` coerce
                    // `<*const T as Pointer>::fmt` (which has `param_solo_obs & 1 != 0`) into a
                    // function pointer while storing param 0 (`&p`). Propagate that observation
                    // onto param 0 when param 0 is a reference/pointer.
                    if collect_obs && !ignore_obs {
                        if let Some(TypeKind::FnDef {
                            instance: Some(inst),
                            ..
                        }) = value::kind(ty_table, ty_table.peeled(*from))
                        {
                            if let Some(csum) =
                                interns.str(inst.link_name).and_then(|s| summaries.get(s))
                            {
                                if csum.param_solo_obs & 1 != 0 && !func.params.is_empty() {
                                    let p0_ty = func.values[func.params[0]].ty;
                                    if matches!(
                                        value::kind(ty_table, ty_table.peeled(p0_ty)),
                                        Some(
                                            TypeKind::Reference { .. }
                                                | TypeKind::RawPointer { .. }
                                        )
                                    ) && !is_const_str_ref(ty_table, p0_ty)
                                    {
                                        out.param_solo_obs |= 1;
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Binary {
                    op: bop, l, r, ty, ..
                } if is_ptr_cmp_op(*bop) && is_raw_ptr(ty_table, *ty) => {
                    record_pair(
                        &mut out,
                        &mut solo_reason,
                        val_taint[l.0 as usize],
                        val_taint[r.0 as usize],
                        facts.null_ptrs[l.0 as usize],
                        facts.null_ptrs[r.0 as usize],
                        "ptr_cmp",
                    );
                }
                OpKind::Intrinsic {
                    name: iname, args, ..
                } => {
                    if interns.str(*iname).is_some_and(is_offset_from_intrinsic) && args.len() >= 2
                    {
                        record_pair(
                            &mut out,
                            &mut solo_reason,
                            val_taint[args[0].0 as usize],
                            val_taint[args[1].0 as usize],
                            false,
                            false,
                            "offset_from",
                        );
                    }
                }
                OpKind::Call {
                    callee: Callee::Direct { link_name, .. },
                    args,
                    ..
                } => {
                    if let Some(csum) = interns.str(*link_name).and_then(|s| summaries.get(s)) {
                        if collect_obs && !ignore_obs {
                            for (i, a) in args.iter().enumerate() {
                                if i >= 64 {
                                    break;
                                }
                                if csum.param_solo_obs & (1u64 << i) != 0 {
                                    out.param_solo_obs |= val_taint[a.0 as usize].params;
                                }
                            }
                        }
                        for &(i, j) in &csum.param_pair_obs {
                            if let (Some(&ai), Some(&aj)) =
                                (args.get(i as usize), args.get(j as usize))
                            {
                                record_pair(
                                    &mut out,
                                    &mut solo_reason,
                                    val_taint[ai.0 as usize],
                                    val_taint[aj.0 as usize],
                                    facts.null_ptrs[ai.0 as usize],
                                    facts.null_ptrs[aj.0 as usize],
                                    interns.str(*link_name).unwrap_or("call_pair"),
                                );
                            }
                        }
                        // If callee returned an exposed address via `param_ret_addr`, inspect
                        // how this function consumes that returned address.
                        if let Some(res) = op.result {
                            if csum.param_ret_addr != 0 {
                                let use_out = classify_exposed_addr_uses(func, facts, res);
                                for (i, a) in args.iter().enumerate() {
                                    if i >= 64 || (csum.param_ret_addr & (1u64 << i)) == 0 {
                                        continue;
                                    }
                                    let at = val_taint[a.0 as usize];
                                    if use_out.purely_returned {
                                        if at.params != 0
                                            && at.kind == ParamKind::Direct
                                            && !at.local_str_raw
                                        {
                                            out.param_ret_addr |= at.params;
                                        }
                                    } else if collect_obs {
                                        if use_out.escapes_or_solo && !ignore_obs {
                                            out.param_solo_obs |= at.params;
                                        }
                                        for partner in &use_out.pair_partners {
                                            record_pair(
                                                &mut out,
                                                &mut solo_reason,
                                                at,
                                                addr_taint[partner.0 as usize],
                                                false,
                                                facts.int_consts[partner.0 as usize] == Some(0),
                                                "ret_addr_pair",
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            if verbose && prev_solo == 0 && out.param_solo_obs != 0 && solo_reason.is_none() {
                solo_reason = Some(format!("bb{}#op{o_idx}: {:?}", b_idx.0, op.kind));
            }
        }

        if let RTerm::Return(Some(ret_v)) = block.term {
            let ret_ty = func.values[ret_v].ty;
            let rt = val_taint[ret_v.0 as usize];
            if rt.params != 0 {
                if is_const_str_ref(ty_table, ret_ty) {
                    out.param_ret_passthrough |= rt.params;
                } else if is_owned_string(ty_table, ret_ty) {
                    // Fresh heap allocation; does not alias parameter provenance.
                } else {
                    match rt.kind {
                        ParamKind::StrRaw => {
                            if is_std && is_byte_slice_ref(ty_table, ret_ty) {
                                out.param_ret_str_bytes |= rt.params;
                            } else {
                                out.param_ret_str_raw |= rt.params;
                            }
                        }
                        ParamKind::StrBytes => {
                            if is_str_bytes_carrier(ty_table, ret_ty, std_crate_ids) {
                                out.param_ret_str_bytes |= rt.params;
                            }
                        }
                        ParamKind::Direct => {
                            for_each_bit(rt.params, |param| {
                                let bit = 1u64 << param;
                                // Special case: `String::as_bytes(&self) -> &[u8]` / `String::as_ptr(&self) -> *const u8`
                                // access `self.vec` directly inside `alloc` without going through `&str`.
                                let p_ty =
                                    func.params.get(param as usize).map(|v| func.values[*v].ty);
                                if p_ty.is_some_and(|t| is_string_or_ref_string(ty_table, t)) {
                                    if is_raw_ptr(ty_table, ret_ty) {
                                        out.param_ret_str_raw |= bit;
                                    } else if is_byte_slice_ref(ty_table, ret_ty) {
                                        out.param_ret_str_bytes |= bit;
                                    } else {
                                        out.param_ret_passthrough |= bit;
                                    }
                                } else {
                                    out.param_ret_passthrough |= bit;
                                }
                            });
                        }
                    }
                }
            }
            if rt.local_str_raw
                && !is_const_str_ref(ty_table, ret_ty)
                && !is_owned_string(ty_table, ret_ty)
            {
                out.returns_str_raw = true;
            }
        }
    }

    // Never let internal `core`/`alloc` single-`&str` helpers (like `str::is_ascii`, `count_chars`,
    // `str::len`, `fmt::Display`) claim `param_solo_obs` on a `&str` parameter. Provenance-observing
    // stdlib helpers either take raw pointers (`ptr::eq`, `offset_from`, `Pointer::fmt`) or compare
    // TWO `&str` parameters (`str::substr_range`, recorded in `param_pair_obs`).
    if is_std {
        for (i, p) in func.params.iter().enumerate() {
            if i < 64 && is_const_str_ref(ty_table, func.values[*p].ty) {
                out.param_solo_obs &= !(1u64 << i);
            }
        }
    }

    if verbose && out.param_solo_obs != 0 {
        eprintln!(
            "[str-prov:sum] `{}` solo={:#x} pair={:?} ret_pass={:#x} reason={}",
            name.as_str(),
            out.param_solo_obs,
            out.param_pair_obs,
            out.param_ret_passthrough,
            solo_reason.as_deref().unwrap_or("<none>"),
        );
    }

    out
}

// ============================================================================
// Phase 2: Origin-Sensitive Demand Detection (Non-Stdlib Functions Only)
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrOrigin {
    /// Direct raw pointer from `&str` (or `String::as_ptr`).
    StrRaw(u32),
    /// Byte slice `&[u8]` derived from one specific `str::as_bytes()` / `String::as_bytes()` site.
    StrBytes(u32),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum DemandTaint {
    #[default]
    None,
    One(StrOrigin),
    Multi,
}

impl DemandTaint {
    fn is_tainted(self) -> bool {
        !matches!(self, Self::None)
    }

    fn is_str_raw_or_multi(self) -> bool {
        matches!(self, Self::One(StrOrigin::StrRaw(_)) | Self::Multi)
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::One(a), Self::One(b)) if a == b => Self::One(a),
            _ => Self::Multi,
        }
    }
}

fn same_single_str_bytes(a: DemandTaint, b: DemandTaint) -> bool {
    matches!(
        (a, b),
        (
            DemandTaint::One(StrOrigin::StrBytes(s1)),
            DemandTaint::One(StrOrigin::StrBytes(s2))
        ) if s1 == s2
    )
}

fn site_id(b_idx: RBlockId, o_idx: usize) -> u32 {
    (b_idx.0 << 16) ^ (o_idx as u32)
}

fn detect_func_demand(
    af: &ActiveFunc<'_>,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &BTreeMap<JsName, FuncSummary>,
) -> Option<String> {
    let func = af.func;
    let interns = af.interns;
    let ty_table = &interns.types;
    let facts = &af.facts;
    let (val_taint, addr_taint) = propagate_demand_taint(af, facts, std_crate_ids, summaries);

    // Check demand sinks across all reachable blocks of this non-stdlib function.
    for &b_idx in &facts.reached_indices {
        let block = &func.blocks[b_idx];
        for (o_idx, op) in block.all_ops().enumerate() {
            if let Some(reason) = check_demand_op(
                func,
                interns,
                ty_table,
                facts,
                &val_taint,
                &addr_taint,
                summaries,
                b_idx,
                o_idx,
                op,
            ) {
                return Some(reason);
            }
        }
    }

    None
}

#[allow(
    clippy::too_many_lines,
    reason = "single intra-function demand taint propagation loop over all JIR OpKind variants"
)]
fn propagate_demand_taint(
    af: &ActiveFunc<'_>,
    facts: &FuncFacts,
    std_crate_ids: &BTreeSet<u64>,
    summaries: &BTreeMap<JsName, FuncSummary>,
) -> (Vec<DemandTaint>, Vec<DemandTaint>) {
    let func = af.func;
    let interns = af.interns;
    let reached = &af.reached;
    let ty_table = &interns.types;

    let mut val_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.values.len()];
    let mut addr_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.values.len()];
    let mut cell_taint: Vec<DemandTaint> = vec![DemandTaint::None; func.cells.len()];

    for _ in 0..8 {
        let mut changed = false;
        for &b_idx in &facts.reached_indices {
            let block = &func.blocks[b_idx];
            for (o_idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                        if next != cell_taint[cell.0 as usize] {
                            cell_taint[cell.0 as usize] = next;
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(cell) = facts.cell_alias[ptr.0 as usize] {
                            let next = cell_taint[cell.0 as usize].join(val_taint[v.0 as usize]);
                            if next != cell_taint[cell.0 as usize] {
                                cell_taint[cell.0 as usize] = next;
                                changed = true;
                            }
                        }
                        if let Some(base) = facts.val_alias[ptr.0 as usize] {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        let base_ty = func.values[*base].ty;
                        if !is_fmt_arguments_template_field(
                            ty_table,
                            interns,
                            base_ty,
                            *field as usize,
                            std_crate_ids,
                        ) {
                            let next = val_taint[base.0 as usize].join(val_taint[v.0 as usize]);
                            if next != val_taint[base.0 as usize] {
                                val_taint[base.0 as usize] = next;
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let res_ty = func.values[res].ty;
                let site = site_id(b_idx, o_idx);
                let mut next = val_taint[r];
                let mut next_addr = addr_taint[r];

                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => {
                        next = next.join(val_taint[v.0 as usize]);
                        next_addr = next_addr.join(addr_taint[v.0 as usize]);
                    }
                    OpKind::CellLoad(c) => {
                        next = next.join(cell_taint[c.0 as usize]);
                    }
                    OpKind::Deref(ptr) | OpKind::Field { base: ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::BorrowView { root, .. } => {
                        let base = match root {
                            Root::Cell(c) => cell_taint[c.0 as usize],
                            Root::Value(v) => val_taint[v.0 as usize],
                        };
                        next = next.join(base);
                    }
                    OpKind::RawView { root, path, .. } => {
                        let (base_taint, base_ty) = match root {
                            Root::Cell(c) => (cell_taint[c.0 as usize], func.cells[*c].ty),
                            Root::Value(v) => (val_taint[v.0 as usize], func.values[*v].ty),
                        };
                        if is_const_str_ref(ty_table, base_ty)
                            && matches!(path.first(), Some(Proj::Deref))
                        {
                            next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                        } else {
                            next = next.join(base_taint);
                        }
                    }
                    OpKind::SliceView { ptr, .. } => {
                        next = next.join(val_taint[ptr.0 as usize]);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => {
                        next = next.join(val_taint[l.0 as usize]);
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        // Propagate `StrRaw` through any aggregate (tuples, NonNull, Option, user
                        // structs) except `core::fmt::Arguments.template`. Propagate `StrBytes`
                        // ONLY through stdlib ADTs (`NonNull`, `slice::Iter`, `Chars`, `Option`,
                        // `Result`) and tuples/slices — NOT user structs (such as
                        // `serde_json::SliceRead`), where a single `s.as_bytes()` view is stored
                        // once and parsed internally.
                        let allow_str_bytes = is_std_adt(ty_table, *ty, std_crate_ids)
                            || matches!(
                                value::kind(ty_table, ty_table.peeled(*ty)),
                                Some(TypeKind::Tuple(_) | TypeKind::Array { .. })
                            );
                        let mut acc = DemandTaint::None;
                        for (idx, f) in fields.iter().enumerate() {
                            if is_fmt_arguments_template_field(
                                ty_table,
                                interns,
                                *ty,
                                idx,
                                std_crate_ids,
                            ) {
                                continue;
                            }
                            let ft = val_taint[f.0 as usize];
                            if ft.is_str_raw_or_multi() || (allow_str_bytes && ft.is_tainted()) {
                                acc = acc.join(ft);
                            }
                        }
                        next = next.join(acc);
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        let vt = val_taint[v.0 as usize];
                        match kind {
                            CastKind::PointerExposeProvenance => {
                                next_addr = next_addr.join(vt);
                            }
                            CastKind::IntToInt => {
                                next_addr = next_addr.join(addr_taint[v.0 as usize]);
                            }
                            CastKind::Transmute => {
                                if is_const_str_ref(ty_table, *from)
                                    && is_byte_slice_ref(ty_table, *to)
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                } else if is_const_str_ref(ty_table, *from)
                                    && is_str_raw_transmute_target(ty_table, *to)
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                } else {
                                    next = next.join(vt);
                                }
                            }
                            _ => {
                                if is_const_str_ref(ty_table, *from) && is_raw_ptr(ty_table, *to) {
                                    next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                } else if is_const_str_ref(ty_table, *from)
                                    && is_byte_slice_ref(ty_table, *to)
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname, args, ..
                    } => match interns.str(*iname) {
                        Some("offset" | "arith_offset" | "slice_get_unchecked") => {
                            if let Some(a0) = args.first() {
                                next = next.join(val_taint[a0.0 as usize]);
                            }
                        }
                        Some("transmute") => {
                            if let Some(a0) = args.first() {
                                let from = func.values[*a0].ty;
                                let vt = val_taint[a0.0 as usize];
                                if is_const_str_ref(ty_table, from)
                                    && is_byte_slice_ref(ty_table, res_ty)
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                } else if is_const_str_ref(ty_table, from)
                                    && is_str_raw_transmute_target(ty_table, res_ty)
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                } else {
                                    next = next.join(vt);
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(csum) = interns.str(*link_name).and_then(|s| summaries.get(s)) {
                            if csum.returns_str_raw {
                                next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                            }
                            for (i, a) in args.iter().enumerate() {
                                if i >= 64 {
                                    break;
                                }
                                let bit = 1u64 << i;
                                let at = val_taint[a.0 as usize];
                                let a_ty = func.values[*a].ty;
                                if csum.param_ret_str_raw & bit != 0
                                    && (is_const_str_ref(ty_table, a_ty)
                                        || is_string_or_ref_string(ty_table, a_ty)
                                        || at.is_tainted())
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrRaw(site)));
                                }
                                if csum.param_ret_str_bytes & bit != 0
                                    && (is_const_str_ref(ty_table, a_ty)
                                        || is_string_or_ref_string(ty_table, a_ty)
                                        || at.is_tainted())
                                {
                                    next = next.join(DemandTaint::One(StrOrigin::StrBytes(site)));
                                }
                                if csum.param_ret_passthrough & bit != 0 {
                                    next = next.join(at);
                                }
                                if csum.param_ret_addr & bit != 0 {
                                    next_addr = next_addr.join(at);
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // A safe `&str` or owned `String` is never an escaped raw pointer or byte-slice
                // view; any subsequent `.as_ptr()` / `.as_bytes()` creates its own origin site.
                if is_const_str_ref(ty_table, res_ty)
                    || is_owned_string(ty_table, res_ty)
                    || (matches!(next, DemandTaint::One(StrOrigin::StrBytes(_)))
                        && !is_str_bytes_carrier(ty_table, res_ty, std_crate_ids))
                {
                    next = DemandTaint::None;
                }

                if next != val_taint[r] {
                    val_taint[r] = next;
                    changed = true;
                }
                if next_addr != addr_taint[r] {
                    addr_taint[r] = next_addr;
                    changed = true;
                }
            }

            let mut propagate_edge = |target: RBlockId, edge_args: &[ValueId]| {
                if !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args.iter()) {
                    let next = val_taint[param.0 as usize].join(val_taint[arg.0 as usize]);
                    if next != val_taint[param.0 as usize] {
                        val_taint[param.0 as usize] = next;
                        changed = true;
                    }
                    let next_a = addr_taint[param.0 as usize].join(addr_taint[arg.0 as usize]);
                    if next_a != addr_taint[param.0 as usize] {
                        addr_taint[param.0 as usize] = next_a;
                        changed = true;
                    }
                }
            };
            match &block.term {
                RTerm::Goto(t, args) => propagate_edge(*t, args),
                RTerm::Switch { cases, default, .. } => {
                    for (_, t, args) in cases {
                        propagate_edge(*t, args);
                    }
                    propagate_edge(default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    propagate_edge(normal.0, &normal.1);
                    propagate_edge(unwind.0, &unwind.1);
                }
                RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
            }
        }
        if !changed {
            break;
        }
    }

    (val_taint, addr_taint)
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-op demand sink check reads the enclosing function tables directly"
)]
fn check_demand_op(
    func: &Func,
    interns: &Interns,
    ty_table: &TypeTable,
    facts: &FuncFacts,
    val_taint: &[DemandTaint],
    addr_taint: &[DemandTaint],
    summaries: &BTreeMap<JsName, FuncSummary>,
    b_idx: RBlockId,
    o_idx: usize,
    op: &Op,
) -> Option<String> {
    let b_num = b_idx.0;
    let check_pair = |a: DemandTaint,
                      b: DemandTaint,
                      a_is_null: bool,
                      b_is_null: bool,
                      label: &str|
     -> Option<String> {
        if a_is_null || b_is_null {
            return None;
        }
        if (a.is_tainted() || b.is_tainted()) && !same_single_str_bytes(a, b) {
            return Some(format!("bb{b_num}#op{o_idx}: {label} ({a:?} vs {b:?})"));
        }
        None
    };

    match &op.kind {
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v,
            ..
        } => {
            let vt = val_taint[v.0 as usize];
            if !vt.is_tainted() {
                return None;
            }
            let res = op.result?;
            let use_out = classify_exposed_addr_uses(func, facts, res);
            if use_out.escapes_or_solo || use_out.purely_returned {
                return Some(format!(
                    "bb{b_num}#op{o_idx}: PointerExposeProvenance on {vt:?}"
                ));
            }
            for partner in use_out.pair_partners {
                if let Some(r) = check_pair(
                    vt,
                    addr_taint[partner.0 as usize],
                    false,
                    facts.int_consts[partner.0 as usize] == Some(0),
                    "exposed-address arithmetic/comparison",
                ) {
                    return Some(r);
                }
            }
            None
        }
        OpKind::Binary {
            op: bop, l, r, ty, ..
        } if is_ptr_cmp_op(*bop) && is_raw_ptr(ty_table, *ty) => check_pair(
            val_taint[l.0 as usize],
            val_taint[r.0 as usize],
            facts.null_ptrs[l.0 as usize],
            facts.null_ptrs[r.0 as usize],
            "raw pointer comparison",
        ),
        OpKind::Intrinsic {
            name: iname, args, ..
        } => {
            if let Some(s) = interns.str(*iname) {
                if is_offset_from_intrinsic(s) && args.len() >= 2 {
                    return check_pair(
                        val_taint[args[0].0 as usize],
                        val_taint[args[1].0 as usize],
                        false,
                        false,
                        s,
                    );
                }
            }
            None
        }
        OpKind::Call { callee, args, .. } => match callee {
            Callee::Direct { link_name, .. } => {
                let callee_name = interns.str(*link_name).unwrap_or("<direct>");
                let Some(csum) = summaries.get(callee_name) else {
                    // External/missing body: trigger if a direct `StrRaw` pointer escapes.
                    if args
                        .iter()
                        .any(|a| val_taint[a.0 as usize].is_str_raw_or_multi())
                    {
                        return Some(format!(
                            "bb{b_num}#op{o_idx}: StrRaw passed to unsummarized `{callee_name}`"
                        ));
                    }
                    return None;
                };
                for (i, a) in args.iter().enumerate() {
                    if i >= 64 {
                        break;
                    }
                    if csum.param_solo_obs & (1u64 << i) != 0 {
                        let at = val_taint[a.0 as usize];
                        if at.is_tainted() {
                            return Some(format!(
                                "bb{b_num}#op{o_idx}: call `{callee_name}` solo-observes arg{i} ({at:?})"
                            ));
                        }
                    }
                }
                for &(i, j) in &csum.param_pair_obs {
                    if let (Some(&ai), Some(&aj)) = (args.get(i as usize), args.get(j as usize)) {
                        let ti = val_taint[ai.0 as usize];
                        let tj = val_taint[aj.0 as usize];
                        if let Some(r) = check_pair(
                            ti,
                            tj,
                            facts.null_ptrs[ai.0 as usize],
                            facts.null_ptrs[aj.0 as usize],
                            &format!("call `{callee_name}` pair({i},{j})"),
                        ) {
                            return Some(r);
                        }
                        // Also catch direct `(&str, &str)` provenance helpers like `str::substr_range`.
                        let ai_str = is_const_str_ref(ty_table, func.values[ai].ty);
                        let aj_str = is_const_str_ref(ty_table, func.values[aj].ty);
                        if ai_str || aj_str {
                            return Some(format!(
                                "bb{b_num}#op{o_idx}: call `{callee_name}` compares `&str` provenance pair({i},{j})"
                            ));
                        }
                    }
                }
                // If callee returned an exposed address via `param_ret_addr`, inspect its uses.
                if let Some(res) = op.result {
                    if csum.param_ret_addr != 0 {
                        let use_out = classify_exposed_addr_uses(func, facts, res);
                        for (i, a) in args.iter().enumerate() {
                            if i >= 64 || (csum.param_ret_addr & (1u64 << i)) == 0 {
                                continue;
                            }
                            let at = val_taint[a.0 as usize];
                            if !at.is_tainted() {
                                continue;
                            }
                            if use_out.escapes_or_solo || use_out.purely_returned {
                                return Some(format!(
                                    "bb{b_num}#op{o_idx}: exposed address from `{callee_name}` on {at:?}"
                                ));
                            }
                            for partner in &use_out.pair_partners {
                                if let Some(r) = check_pair(
                                    at,
                                    addr_taint[partner.0 as usize],
                                    false,
                                    facts.int_consts[partner.0 as usize] == Some(0),
                                    &format!("exposed address from `{callee_name}` pair"),
                                ) {
                                    return Some(r);
                                }
                            }
                        }
                    }
                }
                None
            }
            Callee::Indirect { .. } | Callee::Virtual { .. } | Callee::Foreign { .. } => {
                // Only `StrRaw` (an explicit raw pointer extracted from `&str`) escaping to an
                // indirect/foreign call triggers; `StrBytes` (`s.as_bytes()`) passed to `dyn
                // io::Write` / `Hasher::write` is ordinary byte I/O and must NOT trigger.
                if args
                    .iter()
                    .any(|a| val_taint[a.0 as usize].is_str_raw_or_multi())
                {
                    return Some(format!(
                        "bb{b_num}#op{o_idx}: StrRaw passed to indirect/foreign callee"
                    ));
                }
                None
            }
            Callee::Intrinsic { .. } | Callee::Runtime { .. } | Callee::Nop => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{
        AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
    };
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::repr::{Carrier, RBlock, ValueDef};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use rcgjs_object::jir::types::{
        FieldDescriptor, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm, PointerForm,
        TypeDescriptor, TypeMeta, VariantDescriptor,
    };

    struct FixtureBuilder {
        interns: Interns,
        u8_ty: TypeId,
        usize_ty: TypeId,
        bool_ty: TypeId,
        unit_ty: TypeId,
        ref_str_ty: TypeId,
        ref_slice_u8_ty: TypeId,
        ptr_u8_ty: TypeId,
        ptr_str_ty: TypeId,
        user_struct_ty: TypeId,
        std_iter_ty: TypeId,
    }

    fn make_desc(
        id: u128,
        kind: TypeKind,
        size: Option<u64>,
        int: Option<(bool, u32)>,
        pointer_form: Option<PointerForm>,
        is_indirect: bool,
    ) -> TypeDescriptor {
        let id = TypeId(id);
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size,
                align: Some(size.unwrap_or(1).max(1)),
                sized: size.is_some(),
                zst: size == Some(0),
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int: int.map(|(signed, bits)| IntFacts {
                    signed,
                    bits,
                    repr: if bits > 32 {
                        IntRepr::BigInt
                    } else {
                        IntRepr::Number
                    },
                }),
                is_indirect,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: matches!(int, Some((false, 8))),
                pointer_form,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    impl FixtureBuilder {
        fn new() -> Self {
            let mut interns = Interns::new();
            let u8_ty = TypeId(0);
            let usize_ty = TypeId(1);
            let bool_ty = TypeId(2);
            let unit_ty = TypeId(3);
            let str_ty = TypeId(4);
            let ref_str_ty = TypeId(5);
            let slice_u8_ty = TypeId(6);
            let ref_slice_u8_ty = TypeId(7);
            let ptr_u8_ty = TypeId(8);
            let ptr_str_ty = TypeId(9);
            let user_struct_ty = TypeId(10);
            let std_iter_ty = TypeId(11);

            let mut types = TypeTable::new();
            types.insert(make_desc(
                0,
                TypeKind::Integer {
                    bits: 8,
                    signed: false,
                },
                Some(1),
                Some((false, 8)),
                None,
                false,
            ));
            types.insert(make_desc(
                1,
                TypeKind::Integer {
                    bits: 32,
                    signed: false,
                },
                Some(4),
                Some((false, 32)),
                None,
                false,
            ));
            types.insert(make_desc(2, TypeKind::Bool, Some(1), None, None, false));
            types.insert(make_desc(
                3,
                TypeKind::Tuple(Vec::new()),
                Some(0),
                None,
                None,
                false,
            ));
            types.insert(make_desc(4, TypeKind::Str, None, None, None, false));
            types.insert(make_desc(
                5,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::Str),
                false,
            ));
            types.insert(make_desc(
                6,
                TypeKind::Slice(u8_ty),
                None,
                None,
                None,
                false,
            ));
            types.insert(make_desc(
                7,
                TypeKind::Reference {
                    pointee: slice_u8_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::FatSlice),
                false,
            ));
            types.insert(make_desc(
                8,
                TypeKind::RawPointer {
                    pointee: u8_ty,
                    mutable: false,
                },
                Some(4),
                None,
                Some(PointerForm::Slot),
                false,
            ));
            types.insert(make_desc(
                9,
                TypeKind::RawPointer {
                    pointee: str_ty,
                    mutable: false,
                },
                Some(8),
                None,
                Some(PointerForm::FatSlice),
                false,
            ));
            types.insert(make_desc(
                10,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 99,
                        local_hash: 1,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: Vec::new(),
                    niche: None,
                },
                Some(8),
                None,
                None,
                true,
            ));
            types.insert(make_desc(
                11,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: Vec::new(),
                    niche: None,
                },
                Some(8),
                None,
                None,
                true,
            ));
            interns.types = types;
            Self {
                interns,
                u8_ty,
                usize_ty,
                bool_ty,
                unit_ty,
                ref_str_ty,
                ref_slice_u8_ty,
                ptr_u8_ty,
                ptr_str_ty,
                user_struct_ty,
                std_iter_ty,
            }
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "test fixture builder specifies explicit LinkItem metadata fields"
        )]
        fn make_item(
            &self,
            name: &str,
            crate_name: &str,
            crate_id: u64,
            local_hash: u64,
            linkage: Linkage,
            refs: &[&str],
            func: Func,
        ) -> (JsName, LinkItem, Func) {
            let js_name = JsName::new(name.to_owned());
            let mut ref_set = BTreeSet::new();
            for r in refs {
                ref_set.insert(JsName::new((*r).to_owned()));
            }
            let body = Body {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash,
                    },
                    instantiation: 1,
                },
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let mut jir = LinkJir::default();
            jir.use_interns(self.interns.clone());
            jir.body = Some(body);
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: ref_set,
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: crate_name.to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            };
            (js_name, item, func)
        }
    }

    fn val_def(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }
    }

    fn make_func(
        crate_id: u64,
        local_hash: u64,
        param_tys: Vec<TypeId>,
        result_ty: TypeId,
        extra_tys: Vec<TypeId>,
        ops: Vec<Op>,
        term: RTerm,
    ) -> Func {
        let mut values = Vec::new();
        let mut params = Vec::new();
        for ty in &param_tys {
            let id = ValueId(values.len() as u32);
            params.push(id);
            values.push(val_def(*ty));
        }
        for ty in extra_tys {
            values.push(val_def(ty));
        }
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash,
                },
                instantiation: 1,
            },
            sig: Signature {
                abi: AbiSignature::default(),
                arguments: param_tys,
                result: result_ty,
            },
            params: params.clone(),
            values: IndexVec::from(values),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params,
                plain_ops: ops,
                term,
            }]),
        }
    }

    fn op(result: Option<u32>, kind: OpKind) -> Op {
        Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        }
    }

    fn run_program(items: Vec<(JsName, LinkItem, Func)>, mode: StrProvenanceMode) -> bool {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, item, func) in items {
            table.insert(name.clone(), item);
            funcs.insert(name, Ok(func));
        }
        analyze_reachable_with_mode(&table, &funcs, &BTreeMap::new(), &[], mode)
    }

    #[test]
    fn direct_str_as_ptr_sub_triggers_fat_str() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(run_program(vec![item.clone()], StrProvenanceMode::Auto));
        assert!(!run_program(vec![item], StrProvenanceMode::Off));
    }

    #[test]
    fn pest_ptr_eq_on_str_triggers_fat_str() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.bool_ty,
            vec![fb.ptr_str_ty, fb.ptr_str_ty, fb.bool_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_str_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ptr_str_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(2),
                        r: ValueId(3),
                        ty: fb.ptr_str_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(run_program(vec![item], StrProvenanceMode::Auto));
    }

    #[test]
    fn winnow_two_as_bytes_offset_from_triggers_fat_str() {
        let mut fb = FixtureBuilder::new();
        let offset_sym = fb.interns.intern_str("winnow_offset_from");
        let offset_fn = make_func(
            99,
            2,
            vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: offset_sym,
                        },
                        function: None,
                        args: vec![ValueId(2), ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(4))),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["winnow_offset_from"],
                main_fn,
            ),
            fb.make_item(
                "winnow_offset_from",
                "user",
                99,
                2,
                Linkage::internal(),
                &[],
                offset_fn,
            ),
        ];
        assert!(run_program(items, StrProvenanceMode::Auto));
    }

    #[test]
    fn single_as_bytes_slice_iter_does_not_trigger() {
        let mut fb = FixtureBuilder::new();
        let off_name = fb.interns.intern_str("ptr_offset_from_unsigned");
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.usize_ty],
            fb.usize_ty,
            vec![
                fb.ref_slice_u8_ty, // 2: b = s.as_bytes()
                fb.ptr_u8_ty,       // 3: ptr = b.as_ptr()
                fb.ptr_u8_ty,       // 4: end = ptr.offset(len)
                fb.std_iter_ty,     // 5: Iter { ptr, end }
                fb.ptr_u8_ty,       // 6: iter.ptr
                fb.ptr_u8_ty,       // 7: iter.end
                fb.bool_ty,         // 8: iter.ptr == iter.end
                fb.usize_ty,        // 9: ptr as usize
                fb.usize_ty,        // 10: const 7
                fb.usize_ty,        // 11: addr & 7
                fb.usize_ty,        // 12: offset_from_unsigned(end, ptr)
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Aggregate {
                        ty: fb.std_iter_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(4)],
                    },
                ),
                op(
                    Some(6),
                    OpKind::Field {
                        base: ValueId(5),
                        variant: None,
                        field: 0,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Field {
                        base: ValueId(5),
                        variant: None,
                        field: 1,
                    },
                ),
                op(
                    Some(8),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(6),
                        r: ValueId(7),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(9),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(6),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(10),
                    OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
                ),
                op(
                    Some(11),
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l: ValueId(9),
                        r: ValueId(10),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(12),
                    OpKind::Intrinsic {
                        name: off_name,
                        types: vec![fb.u8_ty],
                        fallback: None,
                        args: vec![ValueId(7), ValueId(6)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(12))),
        );
        let core_dummy = make_func(
            1,
            0,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &[],
                func,
            ),
            fb.make_item(
                "core_dummy",
                "core",
                1,
                0,
                Linkage::internal(),
                &[],
                core_dummy,
            ),
        ];
        assert!(!run_program(items.clone(), StrProvenanceMode::Auto));
        assert!(run_program(items, StrProvenanceMode::Fat));
    }

    #[test]
    fn memchr_single_slice_distance_and_align_does_not_trigger() {
        let mut fb = FixtureBuilder::new();
        let memchr_sym = fb.interns.intern_str("memchr_scan");
        let as_usize_sym = fb.interns.intern_str("ptr_as_usize");
        let off_name = fb.interns.intern_str("ptr_offset_from");

        let as_usize_fn = make_func(
            99,
            3,
            vec![fb.ptr_u8_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(0),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );

        let memchr_fn = make_func(
            99,
            2,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            fb.usize_ty,
            vec![
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(2),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 3,
                                },
                                instantiation: 1,
                            },
                            link_name: as_usize_sym,
                        },
                        function: None,
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 }),
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l: ValueId(4),
                        r: ValueId(5),
                        ty: fb.usize_ty,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Intrinsic {
                        name: off_name,
                        types: vec![fb.u8_ty],
                        fallback: None,
                        args: vec![ValueId(3), ValueId(2)],
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(7))),
        );

        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.usize_ty],
            fb.usize_ty,
            vec![fb.ref_slice_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: memchr_sym,
                        },
                        function: None,
                        args: vec![ValueId(2), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["memchr_scan"],
                main_fn,
            ),
            fb.make_item(
                "memchr_scan",
                "user",
                99,
                2,
                Linkage::internal(),
                &["ptr_as_usize"],
                memchr_fn,
            ),
            fb.make_item(
                "ptr_as_usize",
                "user",
                99,
                3,
                Linkage::internal(),
                &[],
                as_usize_fn,
            ),
        ];
        assert!(!run_program(items, StrProvenanceMode::Auto));
    }

    #[test]
    fn serde_json_slice_read_struct_does_not_trigger() {
        let fb = FixtureBuilder::new();
        let func = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ptr_u8_ty],
            fb.bool_ty,
            vec![
                fb.ref_slice_u8_ty,
                fb.user_struct_ty,
                fb.ref_slice_u8_ty,
                fb.ptr_u8_ty,
                fb.bool_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: fb.user_struct_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                ),
                op(
                    Some(4),
                    OpKind::Field {
                        base: ValueId(3),
                        variant: None,
                        field: 0,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(5),
                        r: ValueId(1),
                        ty: fb.ptr_u8_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(6))),
        );
        let item = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        );
        assert!(!run_program(vec![item], StrProvenanceMode::Auto));
    }

    #[test]
    fn core_internal_provenance_does_not_trigger_normal_programs() {
        let mut fb = FixtureBuilder::new();
        let core_fn_sym = fb.interns.intern_str("core_str_internal");
        let core_fn = make_func(
            1,
            10,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.ptr_u8_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty],
            vec![op(
                Some(1),
                OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: core_fn_sym,
                    },
                    function: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["core_str_internal"],
                main_fn,
            ),
            fb.make_item(
                "core_str_internal",
                "core",
                1,
                10,
                Linkage::internal(),
                &[],
                core_fn,
            ),
        ];
        assert!(!run_program(items, StrProvenanceMode::Auto));
    }

    fn build_fmt_arguments_test(args_crate_id: u64, taint_args_field: bool) -> bool {
        let mut fb = FixtureBuilder::new();
        let template_key = fb.interns.intern_str("template");
        let args_key = fb.interns.intern_str("args");
        let variant_name = fb.interns.intern_str("Arguments");
        let mut args_desc = make_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: args_crate_id,
                    local_hash: 42,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: variant_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(template_key),
                            ty: fb.ptr_u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(args_key),
                            ty: fb.ptr_u8_ty,
                            offset: 4,
                        },
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            Some(8),
            None,
            None,
            true,
        );
        args_desc.name = Some(fb.interns.intern_str("core::fmt::Arguments"));
        let args_ty = TypeId(20);
        fb.interns.types.insert(args_desc);

        // Register crate_id = 1 as stdlib (`core`) via a reachable dummy core item.
        let core_noop_sym = fb.interns.intern_str("core_noop");
        let core_noop = make_func(
            1,
            10,
            vec![],
            fb.unit_ty,
            vec![],
            vec![],
            RTerm::Return(None),
        );

        let (template_field, args_field) = if taint_args_field {
            (ValueId(1), ValueId(2))
        } else {
            (ValueId(2), ValueId(1))
        };
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty, fb.ptr_u8_ty],
            fb.unit_ty,
            vec![fb.ptr_u8_ty, args_ty, fb.unit_ty, fb.unit_ty],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: args_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![template_field, args_field],
                    },
                ),
                op(
                    Some(4),
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 10,
                                },
                                instantiation: 1,
                            },
                            link_name: core_noop_sym,
                        },
                        function: None,
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Call {
                        callee: Callee::Virtual {
                            slot: 3,
                            receiver: fb.ptr_u8_ty,
                        },
                        function: None,
                        args: vec![ValueId(1), ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                ),
            ],
            RTerm::Return(None),
        );
        let items = vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["core_noop"],
                main_fn,
            ),
            fb.make_item(
                "core_noop",
                "core",
                1,
                10,
                Linkage::internal(),
                &[],
                core_noop,
            ),
        ];
        run_program(items, StrProvenanceMode::Auto)
    }

    #[test]
    fn fmt_arguments_from_str_to_dyn_write_does_not_trigger() {
        assert!(
            !build_fmt_arguments_test(1, false),
            "core::fmt::Arguments::from_str template pointer passed to dyn fmt::Write must not force fat_str"
        );
    }

    #[test]
    fn fmt_arguments_with_str_raw_in_args_field_still_triggers() {
        assert!(
            build_fmt_arguments_test(1, true),
            "StrRaw passed via core::fmt::Arguments.args (e.g. write!(w, \"{{:p}}\", s.as_ptr())) must fail closed"
        );
    }

    #[test]
    fn user_struct_named_arguments_still_triggers() {
        assert!(
            build_fmt_arguments_test(99, false),
            "non-stdlib struct with template/args fields must still fail closed"
        );
    }
}
