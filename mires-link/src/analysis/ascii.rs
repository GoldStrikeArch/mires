//! Cycles of calls can preserve ASCII without ever producing it. Require both a
//! preserving flow and a known ASCII source before skipping UTF-8 conversion.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::{Idx, IndexVec};

use crate::analysis::graph::WorklistSolver;
use crate::analysis::program_index::{FuncIdx, ProgramIndex};
use crate::analysis::refs::{self, RefScan};
use crate::analysis::std_index::StdCrateIndex;
use crate::item::{JsName, LinkItem};
use crate::jir::repr::{Carrier, CellId, Func, Op, OpKind, Proj, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, GlobalReference, ItemId, StandardOperation,
    StaticStep, TypeId,
};
use crate::jir::types::{
    IntWidth, RepresentationCandidate, TypeKind, TypeTable, VariantDescriptor,
};
use crate::jir::{Interns, StrId};
use crate::plan::abi_flat::AbiPlan;
use crate::plan::native_types::ReprOutcome;

#[derive(Clone, Debug, Default)]
pub struct AsciiFacts {
    /// Per-function set of SSA `ValueId`s proven to contain only ASCII bytes (`&str` or
    /// `Carrier::FmtKernel`). Anything absent is `MaybeNonAscii`.
    pub funcs: BTreeMap<JsName, BTreeSet<ValueId>>,
    /// Live `core::str::slice_error_fail` JS name when lowered with exact 4-arg `#[track_caller]`
    /// signature `(s, start, end, $loc)`.
    pub slice_error_fail: Option<JsName>,
    /// Authenticated `core::slice::<impl [T]>::reverse` item IDs.
    pub slice_reverse: BTreeSet<ItemId>,
    /// Authenticated `core::slice::<impl [T]>::reverse::revswap` item IDs.
    pub slice_revswap: BTreeSet<ItemId>,
    /// Authenticated `core::slice::<impl [u8]>::starts_with` item IDs (including `bstr_abi` clones).
    pub slice_starts_with: BTreeSet<ItemId>,
    /// Authenticated `core::slice::<impl [u8]>::ends_with` item IDs (including `bstr_abi` clones).
    pub slice_ends_with: BTreeSet<ItemId>,
}

/// Borrowed slice of [`AsciiFacts`] for one function being lowered.
#[derive(Clone, Copy, Debug, Default)]
pub struct FuncAsciiFacts<'a> {
    pub known: Option<&'a BTreeSet<ValueId>>,
    pub slice_error_fail: Option<&'a str>,
    pub slice_reverse: Option<&'a BTreeSet<ItemId>>,
    pub slice_revswap: Option<&'a BTreeSet<ItemId>>,
    pub slice_starts_with: Option<&'a BTreeSet<ItemId>>,
    pub slice_ends_with: Option<&'a BTreeSet<ItemId>>,
}

impl AsciiFacts {
    pub fn for_item(&self, name: &JsName) -> FuncAsciiFacts<'_> {
        FuncAsciiFacts {
            known: self.funcs.get(name),
            slice_error_fail: self.slice_error_fail.as_ref().map(|name| name.as_str()),
            slice_reverse: (!self.slice_reverse.is_empty()).then_some(&self.slice_reverse),
            slice_revswap: (!self.slice_revswap.is_empty()).then_some(&self.slice_revswap),
            slice_starts_with: (!self.slice_starts_with.is_empty())
                .then_some(&self.slice_starts_with),
            slice_ends_with: (!self.slice_ends_with.is_empty()).then_some(&self.slice_ends_with),
        }
    }
}

impl<'a> FuncAsciiFacts<'a> {
    pub fn is_known_ascii(&self, value: ValueId) -> bool {
        self.known.is_some_and(|set| set.contains(&value))
    }

    pub fn is_slice_reverse(&self, item: ItemId) -> bool {
        self.slice_reverse.is_some_and(|set| set.contains(&item))
    }

    pub fn is_slice_revswap(&self, item: ItemId) -> bool {
        self.slice_revswap.is_some_and(|set| set.contains(&item))
    }

    pub fn is_slice_starts_with(&self, item: ItemId) -> bool {
        self.slice_starts_with
            .is_some_and(|set| set.contains(&item))
    }

    pub fn is_slice_ends_with(&self, item: ItemId) -> bool {
        self.slice_ends_with.is_some_and(|set| set.contains(&item))
    }
}

/// Maximum number of enum variants tracked by [`EnumStrSpec`].
const MAX_TRACKED_ENUM_VARIANTS: usize = 64;

/// String payload kind carried by a tracked enum variant field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EnumStrKind {
    SharedStr,
    OwnedString,
}

impl EnumStrKind {
    fn ascii_type(self) -> AsciiType {
        match self {
            Self::SharedStr => AsciiType::SharedStr,
            Self::OwnedString => AsciiType::OwnedString,
        }
    }
}

/// Live tracked-string payload field of one enum variant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct EnumStrField {
    field: u32,
    kind: EnumStrKind,
}

/// Non-empty specification of which variants of an N-variant enum (`1..=64`) carry one or more
/// tracked string fields (`&str` or `String`), alongside any non-string fields.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumStrSpec {
    variants: Vec<Vec<EnumStrField>>,
}

impl EnumStrSpec {
    fn new(variants: Vec<Vec<EnumStrField>>) -> Option<Self> {
        if variants.is_empty()
            || variants.len() > MAX_TRACKED_ENUM_VARIANTS
            || !variants.iter().any(|fields| !fields.is_empty())
        {
            return None;
        }
        Some(Self { variants })
    }

    /// Returns `Some(fields)` for a valid variant index, or `None` if out of range.
    fn variant_fields(&self, variant: u32) -> Option<&[EnumStrField]> {
        self.variants.get(variant as usize).map(Vec::as_slice)
    }

    fn field_kind(&self, variant: u32, field: u32) -> Option<EnumStrKind> {
        self.variant_fields(variant)?
            .iter()
            .find(|f| f.field == field)
            .map(|f| f.kind)
    }
}

/// What ASCII-trackable value shape an SSA value has in JIR.
#[derive(Clone, Debug, Eq, PartialEq)]
enum AsciiType {
    /// Shared string slice `&str` (peeling transparent wrappers).
    SharedStr,
    /// `Carrier::FmtKernel` value (format argument / `fmt::Arguments` / `format!` result).
    HostString,
    /// Owned `String` with `Carrier::Baseline` (`RepresentationCandidate::String`, including
    /// universal native `{ s, cap }` `String`). Tracked internally to propagate ASCII across
    /// `NativeStr*` / `String*` / enums / `Rc<str>`, never published directly.
    OwnedString,
    /// Immutable `[&str; N]`, `&[&str; N]`, or `&[&str]` slice/array of shared string slices
    /// (never `&mut`). Tracked internally to propagate ASCII from static/const tables.
    StrSlice,
    /// Immutable `Rc<str>` / `Arc<str>` container (`RepresentationCandidate::Rc | Arc` with
    /// pointee `TypeKind::Str`). Tracked internally, never published directly.
    RcStr,
    /// N-variant enum (`1..=64` variants, e.g. `Option<&str>`, `Option<String>`,
    /// `Result<String, E>`, multi-variant AST/message enums) where at least one variant carries a
    /// `SharedStr` or `OwnedString` field. Never published directly.
    EnumStr(EnumStrSpec),
    /// Any other type/carrier (`MaybeNonAscii` always).
    Other,
}

impl AsciiType {
    fn is_published(&self) -> bool {
        matches!(self, Self::SharedStr | Self::HostString)
    }
}

#[derive(Clone, Debug)]
enum Rule {
    Never,
    Root,
    Single(ValueId),
    /// Every listed dependency must be ASCII (Phase A) AND grounded (Phase B). Used for mutated
    /// local `String` cells / values that accumulate stores and pushed slices.
    All(Vec<ValueId>),
    BlockParam(Vec<ValueId>),
    FuncParam(Vec<(FuncIdx, ValueId)>),
    CallReturn(FuncIdx),
}

struct FuncState<'a> {
    name: &'a JsName,
    func: &'a Func,
    val_types: IndexVec<ValueId, AsciiType>,
    disqualified: BTreeSet<ValueId>,
    rules: IndexVec<ValueId, Rule>,
    returns: Vec<ValueId>,
    is_open: bool,
}

/// Shared whole-program inputs for ASCII provenance computation.
struct AsciiInput<'a> {
    funcs: &'a BTreeMap<JsName, &'a Func>,
    table: &'a BTreeMap<JsName, LinkItem>,
    repr: &'a ReprOutcome,
    abi: &'a AbiPlan,
    roots: &'a BTreeSet<JsName>,
    defined: &'a BTreeSet<JsName>,
    live: &'a BTreeSet<JsName>,
}

/// Computes [`AsciiFacts`] across the program's post-optimization JIR functions.
pub fn compute(
    funcs: &BTreeMap<JsName, &Func>,
    table: &BTreeMap<JsName, LinkItem>,
    repr: &ReprOutcome,
    abi: &AbiPlan,
    roots: &BTreeSet<JsName>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
) -> AsciiFacts {
    let input = AsciiInput {
        funcs,
        table,
        repr,
        abi,
        roots,
        defined,
        live,
    };
    compute_with_interns(&input, |name| {
        table.get(name).and_then(|item| item.jir.interns())
    })
}

fn compute_with_interns<'a, F>(input: &AsciiInput<'a>, get_interns: F) -> AsciiFacts
where
    F: Fn(&JsName) -> Option<&'a Interns>,
{
    let program = ProgramIndex::from_refs(input.funcs);

    // 1. Collect all non-direct references (`RefScan` + unlowered items + roots/exports).
    let (mut open_names, mut open_items) = collect_open_items(input, &get_interns);

    // Locate authentic `core::str::slice_error_fail` if live and keeping its standard 4-arg ABI,
    // plus authenticated `core::slice::{reverse,revswap,starts_with,ends_with}` items.
    let std_index = StdCrateIndex::discover_from_funcs(
        input.funcs.iter().filter_map(|(name, &func)| {
            (input.defined.contains(name)
                && input.live.contains(name)
                && !input.repr.bodies.contains_key(name))
            .then_some((name, func))
        }),
        input.table,
        &get_interns,
    );
    let slice_error_fail = find_slice_error_fail(input, &std_index, &get_interns);
    if let Some(fail_name) = &slice_error_fail {
        // Outlined `StrIndex` jumps directly to `slice_error_fail` without modifying JIR calls.
        open_names.insert(fail_name.clone());
    }
    let core_slice_items = find_core_slice_items(input, &std_index, &get_interns);

    // 2. Build per-function value metadata, intra-procedural rules, and direct call edges.
    let mut incoming_calls: IndexVec<FuncIdx, Vec<Vec<(FuncIdx, ValueId)>>> =
        IndexVec::from_fn(program.len(), |idx| {
            vec![Vec::new(); program.func(idx).params().len()]
        });
    let mut force_open_idx: IndexVec<FuncIdx, bool> = IndexVec::from_elem(false, program.len());

    let mut calls = FuncCallCollector {
        caller_idx: FuncIdx(0),
        open_names: &open_names,
        open_items: &mut open_items,
        incoming_calls: &mut incoming_calls,
        force_open_idx: &mut force_open_idx,
    };
    let mut states: IndexVec<FuncIdx, FuncState<'_>> = IndexVec::with_capacity(program.len());
    for (caller_idx, name, func) in program.iter() {
        let Some(interns) = get_interns(name) else {
            return AsciiFacts {
                funcs: BTreeMap::new(),
                slice_error_fail,
                slice_reverse: core_slice_items.reverse,
                slice_revswap: core_slice_items.revswap,
                slice_starts_with: core_slice_items.starts_with,
                slice_ends_with: core_slice_items.ends_with,
            };
        };
        calls.caller_idx = caller_idx;
        let state = build_func_state(name, func, interns, input, &program, &mut calls);
        states.push(state);
    }

    // 3. Wire entry parameter rules using already-classified caller `val_types`.
    wire_entry_params(
        &mut states,
        &mut incoming_calls,
        &force_open_idx,
        &open_items,
    );

    // 4. Solve Phase A (GFP) + Phase B (LFP) and publish proven ASCII values.
    let out = solve_ascii_fixpoints(&states);

    AsciiFacts {
        funcs: out,
        slice_error_fail,
        slice_reverse: core_slice_items.reverse,
        slice_revswap: core_slice_items.revswap,
        slice_starts_with: core_slice_items.starts_with,
        slice_ends_with: core_slice_items.ends_with,
    }
}

fn collect_open_items<'a, F>(
    input: &AsciiInput<'a>,
    get_interns: &F,
) -> (BTreeSet<JsName>, BTreeSet<ItemId>)
where
    F: Fn(&JsName) -> Option<&'a Interns>,
{
    let mut scan = RefScan::default();
    let mut open_names: BTreeSet<JsName> = BTreeSet::new();

    for (name, func) in input.funcs {
        let types = get_interns(name).map(|i| &i.types);
        for block in &func.blocks {
            for op in block.all_ops() {
                refs::scan_op(func, op, types, &mut scan);
                if let OpKind::Host { payload, .. } = &op.kind {
                    for (_, helper) in payload.helpers() {
                        scan.named.insert(helper.item);
                    }
                }
            }
        }
    }

    // Items outside `funcs` (statics, vtables, `NativeBody` overrides, declined/baseline items)
    // may call or take pointers to anything in their `refs`.
    for (name, item) in input.table {
        if item.linkage.is_exported()
            || item.linkage.is_root()
            || input.roots.contains(name)
            || !input.defined.contains(name)
            || !input.live.contains(name)
        {
            open_names.insert(name.clone());
        }
        if !input.funcs.contains_key(name) {
            open_names.insert(name.clone());
            for referenced in &item.refs {
                open_names.insert(referenced.clone());
            }
        }
    }

    (open_names, scan.ineligible())
}

struct FuncCallCollector<'a> {
    caller_idx: FuncIdx,
    open_names: &'a BTreeSet<JsName>,
    open_items: &'a mut BTreeSet<ItemId>,
    incoming_calls: &'a mut IndexVec<FuncIdx, Vec<Vec<(FuncIdx, ValueId)>>>,
    force_open_idx: &'a mut IndexVec<FuncIdx, bool>,
}

fn build_func_state<'a>(
    caller_name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    input: &AsciiInput<'a>,
    program: &'a ProgramIndex<'a>,
    calls: &mut FuncCallCollector<'_>,
) -> FuncState<'a> {
    AsciiFuncCx::new(caller_name, func, interns, input, program).build_state(calls)
}

/// Per-function context for building intra-procedural ASCII provenance rules.
struct AsciiFuncCx<'a> {
    caller_name: &'a JsName,
    func: &'a Func,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    defs: IndexVec<ValueId, Option<&'a Op>>,
    val_types: IndexVec<ValueId, AsciiType>,
    owned_strings: OwnedStringAnalysis,
    disqualified: BTreeSet<ValueId>,
    repr: &'a ReprOutcome,
    abi: &'a AbiPlan,
    program: &'a ProgramIndex<'a>,
}

impl<'a> AsciiFuncCx<'a> {
    fn new(
        caller_name: &'a JsName,
        func: &'a Func,
        interns: &'a Interns,
        input: &AsciiInput<'a>,
        program: &'a ProgramIndex<'a>,
    ) -> Self {
        let type_table = &interns.types;
        let val_types: IndexVec<ValueId, AsciiType> = func
            .values
            .iter()
            .map(|v| classify_value_type(type_table, interns, v.ty, v.carrier))
            .collect();
        let mut defs: IndexVec<ValueId, Option<&'a Op>> =
            IndexVec::from_elem(None, func.values.len());
        for block in &func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    defs[res] = Some(op);
                }
            }
        }
        let owned_strings =
            analyze_owned_strings(func, defs.as_slice(), val_types.as_slice(), type_table);
        let disqualified = collect_disqualified(func, &owned_strings.accounted_mut_values);
        Self {
            caller_name,
            func,
            interns,
            table: input.table,
            defs,
            val_types,
            owned_strings,
            disqualified,
            repr: input.repr,
            abi: input.abi,
            program,
        }
    }

    fn build_state(self, calls: &mut FuncCallCollector<'_>) -> FuncState<'a> {
        let func = self.func;
        let type_table = &self.interns.types;
        let mut rules: IndexVec<ValueId, Rule> =
            IndexVec::from_elem(Rule::Never, func.values.len());

        // Incoming edges for every non-entry block parameter.
        let mut block_incoming: Vec<Vec<Vec<ValueId>>> = func
            .blocks
            .iter()
            .map(|b| vec![Vec::new(); b.params.len()])
            .collect();
        for block in &func.blocks {
            for (target, edge_args) in block.term.edges() {
                let target_idx = target.0 as usize;
                let Some(target_slots) = block_incoming.get_mut(target_idx) else {
                    continue;
                };
                if edge_args.len() != target_slots.len() {
                    for slots in target_slots.iter_mut() {
                        slots.clear();
                    }
                    continue;
                }
                for (slot, &arg) in target_slots.iter_mut().zip(edge_args.iter()) {
                    slot.push(arg);
                }
            }
        }

        // Entry block parameters match `func.params` (`FuncParam` rule assigned below).
        for (block_idx, block) in func.blocks.iter().enumerate() {
            if block_idx == 0 {
                continue;
            }
            for (param_idx, &val) in block.params.iter().enumerate() {
                if self.disqualified.contains(&val) || self.val_types[val] == AsciiType::Other {
                    continue;
                }
                let incoming = std::mem::take(&mut block_incoming[block_idx][param_idx]);
                if incoming.is_empty() {
                    continue;
                }
                let src_ty = &self.val_types[val];
                if incoming.iter().all(|&src| &self.val_types[src] == src_ty) {
                    let mut rule = Rule::BlockParam(incoming);
                    if *src_ty == AsciiType::OwnedString {
                        if let Some(mut_deps) = self.owned_strings.val_mut_deps.get(&val) {
                            if !mut_deps.is_empty() {
                                rule = match rule {
                                    Rule::BlockParam(mut inc) if inc.len() == 1 => {
                                        inc.extend_from_slice(mut_deps);
                                        Rule::All(inc)
                                    }
                                    _ => Rule::Never,
                                };
                            }
                        }
                    }
                    rules[val] = rule;
                }
            }
        }

        // Ops and calls.
        let mut returns = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                // Record direct call edges regardless of whether the result is trackable.
                if let OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    semantic,
                    ..
                } = &op.kind
                {
                    if !semantic.is_host() {
                        if let Some(target_name) = resolve_callee(
                            self.caller_name,
                            *item,
                            *link_name,
                            self.interns,
                            self.repr,
                            self.abi,
                        ) {
                            if let Some(callee_idx) = self.program.idx_of(target_name) {
                                let callee = self.program.func(callee_idx);
                                let expected =
                                    args.len() + usize::from(callee.sig.abi.caller_location);
                                if callee.params().len() == expected {
                                    for (i, &arg) in args.iter().enumerate() {
                                        calls.incoming_calls[callee_idx][i]
                                            .push((calls.caller_idx, arg));
                                    }
                                } else {
                                    calls.force_open_idx[callee_idx] = true;
                                }
                            }
                        } else {
                            calls.open_items.insert(*item);
                        }
                    }
                }

                let Some(result) = op.result else { continue };
                let r_ty = &self.val_types[result];
                if self.disqualified.contains(&result) || *r_ty == AsciiType::Other {
                    continue;
                }
                let mut rule = match &op.kind {
                    OpKind::Const(tree) => {
                        if is_ascii_const(type_table, self.interns, self.table, tree, r_ty) {
                            Rule::Root
                        } else {
                            Rule::Never
                        }
                    }
                    OpKind::Move(src) | OpKind::Copy(src) => {
                        if &self.val_types[*src] == r_ty {
                            Rule::Single(*src)
                        } else {
                            Rule::Never
                        }
                    }
                    OpKind::CellLoad(cell) if *r_ty == AsciiType::OwnedString => self
                        .owned_strings
                        .cell_deps
                        .get(cell)
                        .map(|deps| Rule::All(deps.clone()))
                        .unwrap_or(Rule::Never),
                    OpKind::Repeat { v, .. }
                        if *r_ty == AsciiType::StrSlice
                            && self.val_types[*v] == AsciiType::SharedStr =>
                    {
                        Rule::Single(*v)
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        ..
                    } if *r_ty == AsciiType::StrSlice
                        && self.val_types[*v] == AsciiType::StrSlice =>
                    {
                        Rule::Single(*v)
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } => self.classify_borrow_view(r_ty, *src, path),
                    OpKind::Deref(ptr) => self.classify_deref(r_ty, *ptr),
                    OpKind::Aggregate {
                        variant,
                        active_field: None,
                        fields,
                        ..
                    } => self.classify_aggregate(r_ty, *variant, fields),
                    OpKind::Field {
                        base,
                        variant: Some(variant),
                        field,
                    } if matches!(r_ty, AsciiType::SharedStr | AsciiType::OwnedString)
                        && !self.disqualified.contains(base) =>
                    {
                        match &self.val_types[*base] {
                            AsciiType::EnumStr(spec) => match spec.field_kind(*variant, *field) {
                                Some(kind) if *r_ty == kind.ascii_type() => Rule::Single(*base),
                                _ => Rule::Never,
                            },
                            _ => Rule::Never,
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } if !semantic.is_host() && !matches!(callee, RCallee::Indirect { .. }) => {
                        self.classify_call_result(r_ty, semantic, callee, args)
                    }
                    _ => Rule::Never,
                };
                if *r_ty == AsciiType::OwnedString {
                    if let Some(mut_deps) = self.owned_strings.val_mut_deps.get(&result) {
                        if !mut_deps.is_empty() {
                            rule = match rule {
                                Rule::Root => Rule::All(mut_deps.clone()),
                                Rule::Single(src) => {
                                    let mut all = Vec::with_capacity(1 + mut_deps.len());
                                    all.push(src);
                                    all.extend_from_slice(mut_deps);
                                    Rule::All(all)
                                }
                                Rule::All(mut existing) => {
                                    existing.extend_from_slice(mut_deps);
                                    Rule::All(existing)
                                }
                                _ => Rule::Never,
                            };
                        }
                    }
                }
                rules[result] = rule;
            }

            if let RTerm::Return(Some(val)) = block.term {
                returns.push(val);
            }
        }

        let is_open =
            calls.open_names.contains(self.caller_name) || calls.open_items.contains(&func.item);
        FuncState {
            name: self.caller_name,
            func,
            val_types: self.val_types,
            disqualified: self.disqualified,
            rules,
            returns,
            is_open,
        }
    }

    fn classify_borrow_view(&self, r_ty: &AsciiType, src: ValueId, path: &[Proj]) -> Rule {
        if self.disqualified.contains(&src) {
            return Rule::Never;
        }
        match (r_ty, &self.val_types[src]) {
            (AsciiType::SharedStr, AsciiType::SharedStr) if matches!(path, [Proj::Deref]) => {
                Rule::Single(src)
            }
            (AsciiType::StrSlice, AsciiType::StrSlice)
                if matches!(
                    path,
                    [] | [Proj::Deref]
                        | [Proj::Subslice { .. }]
                        | [Proj::Deref, Proj::Subslice { .. }]
                ) =>
            {
                Rule::Single(src)
            }
            (AsciiType::SharedStr, AsciiType::StrSlice)
                if matches!(
                    path,
                    [Proj::Index(_) | Proj::ConstantIndex { .. }]
                        | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) =>
            {
                Rule::Single(src)
            }
            _ => Rule::Never,
        }
    }

    fn classify_deref(&self, r_ty: &AsciiType, ptr: ValueId) -> Rule {
        let ptr_root = chase_copies(self.defs.as_slice(), ptr);
        let Some(def) = self.defs[ptr_root] else {
            return Rule::Never;
        };
        match (&def.kind, r_ty) {
            (
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                },
                AsciiType::SharedStr,
            ) if !self.disqualified.contains(src)
                && self.val_types[*src] == AsciiType::StrSlice
                && matches!(
                    path.as_slice(),
                    [Proj::Index(_) | Proj::ConstantIndex { .. }]
                        | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }]
                ) =>
            {
                Rule::Single(*src)
            }
            (OpKind::Const(ConstTree::ConstSlot { index, elements }), AsciiType::SharedStr) => {
                if elements
                    .get(*index as usize)
                    .is_some_and(|e| is_ascii_str_const(self.interns, e))
                {
                    Rule::Root
                } else {
                    Rule::Never
                }
            }
            (
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(sref),
                    offset: 0,
                }),
                AsciiType::StrSlice,
            ) => {
                if is_immutable_ascii_static_str_slice(self.interns, self.table, sref.link_name) {
                    Rule::Root
                } else {
                    Rule::Never
                }
            }
            (OpKind::Const(ConstTree::StaticField { target, path }), AsciiType::SharedStr) => {
                if is_immutable_ascii_static_str_field(
                    self.interns,
                    self.table,
                    target.link_name,
                    path.iter(),
                ) {
                    Rule::Root
                } else {
                    Rule::Never
                }
            }
            _ => Rule::Never,
        }
    }

    fn classify_aggregate(&self, r_ty: &AsciiType, variant: u32, fields: &[ValueId]) -> Rule {
        match r_ty {
            AsciiType::EnumStr(spec) => {
                let Some(field_specs) = spec.variant_fields(variant) else {
                    return Rule::Never;
                };
                if field_specs.is_empty() {
                    return Rule::Root;
                }
                let mut deps = Vec::with_capacity(field_specs.len());
                for f in field_specs {
                    let expected_ty = f.kind.ascii_type();
                    let Some(&fv) = fields.get(f.field as usize) else {
                        return Rule::Never;
                    };
                    if self.val_types[fv] != expected_ty {
                        return Rule::Never;
                    }
                    deps.push(fv);
                }
                match deps.as_slice() {
                    [] => Rule::Root,
                    [one] => Rule::Single(*one),
                    _ => Rule::All(deps),
                }
            }
            AsciiType::StrSlice if variant == 0 => {
                if fields.is_empty() {
                    return Rule::Root;
                }
                if fields
                    .iter()
                    .all(|&fv| self.val_types[fv] == AsciiType::SharedStr)
                {
                    if fields.len() == 1 {
                        Rule::Single(fields[0])
                    } else {
                        Rule::All(fields.to_vec())
                    }
                } else {
                    Rule::Never
                }
            }
            _ => Rule::Never,
        }
    }

    fn classify_format_argument_call(&self, args: &[ValueId]) -> Rule {
        let Some(&arg_ref) = args.first() else {
            return Rule::Never;
        };
        let table = &self.interns.types;
        // Peel `&T` / `*const T` (including `&'a &'b str` or `&String`) to inspect the formatted type.
        let mut cur_ty = table.peeled(self.func.values[arg_ref].ty);
        for _ in 0..4 {
            match table.get(cur_ty).map(|d| &d.kind) {
                Some(TypeKind::Reference {
                    mutable: false,
                    pointee,
                })
                | Some(TypeKind::RawPointer {
                    mutable: false,
                    pointee,
                }) => cur_ty = table.peeled(*pointee),
                _ => break,
            }
        }
        match table.get(cur_ty).map(|d| &d.kind) {
            Some(TypeKind::Integer { .. } | TypeKind::Bool | TypeKind::Float(_)) => Rule::Root,
            Some(TypeKind::Char) => {
                let peeled = chase_copies(self.defs.as_slice(), arg_ref);
                if let Some(Op {
                    kind:
                        OpKind::BorrowView {
                            root: Root::Value(ch_val),
                            path,
                            mutable: false,
                        },
                    ..
                }) = self.defs[peeled]
                {
                    if path.is_empty()
                        && !self.disqualified.contains(ch_val)
                        && is_proven_ascii_char(self.func, self.defs.as_slice(), table, *ch_val)
                    {
                        return Rule::Root;
                    }
                }
                Rule::Never
            }
            Some(TypeKind::Str) => {
                if self.val_types[arg_ref] == AsciiType::SharedStr {
                    return Rule::Single(arg_ref);
                }
                let peeled = chase_copies(self.defs.as_slice(), arg_ref);
                if let Some(Op {
                    kind:
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            path,
                            mutable: false,
                        },
                    ..
                }) = self.defs[peeled]
                {
                    if (path.is_empty() || path.as_slice() == [Proj::Deref])
                        && !self.disqualified.contains(v)
                        && self.val_types[*v] == AsciiType::SharedStr
                    {
                        return Rule::Single(*v);
                    }
                }
                Rule::Never
            }
            _ if is_owned_string_ty(table, cur_ty) => {
                match peel_shared_string_borrow(
                    self.defs.as_slice(),
                    self.val_types.as_slice(),
                    &self.disqualified,
                    &self.owned_strings.cell_deps,
                    arg_ref,
                ) {
                    Some(StringBorrowSource::Value(v)) => Rule::Single(v),
                    Some(StringBorrowSource::Cell(deps)) => Rule::All(deps.to_vec()),
                    None => Rule::Never,
                }
            }
            _ => Rule::Never,
        }
    }

    fn classify_format_args_new_call(&self, callee: &RCallee, args: &[ValueId]) -> Rule {
        let Some(&tpl_val) = args.first() else {
            return Rule::Never;
        };
        if matches!(callee, RCallee::Nop) {
            // 1. Single-arg `from_str`: `args = [const_arguments]`
            if args.len() == 1 {
                if self.is_ascii_const_from_str_arguments(tpl_val) {
                    return Rule::Root;
                }
                return Rule::Never;
            }
            // 2. Two-arg `from_str_pair`: `args = [template, odd_len]` (2nd arg is NOT FmtKernel)
            if args.len() == 2 && self.val_types[args[1]] != AsciiType::HostString {
                if self.is_ascii_from_str_pair(tpl_val, args[1]) {
                    return Rule::Root;
                }
                return Rule::Never;
            }
            // 3. Committed fmt_kernel call: `args = [template, arg0, arg1, ...]`
            if !self.is_ascii_fmt_template_value(tpl_val) {
                return Rule::Never;
            }
            let dyn_args = &args[1..];
            if dyn_args.is_empty() {
                return Rule::Root;
            }
            let mut deps = Vec::with_capacity(dyn_args.len());
            for &a in dyn_args {
                let peeled = chase_copies(self.defs.as_slice(), a);
                if self.val_types[peeled] != AsciiType::HostString {
                    return Rule::Never;
                }
                deps.push(peeled);
            }
            return match deps.as_slice() {
                [one] => Rule::Single(*one),
                _ => Rule::All(deps),
            };
        }

        // Uncommitted / direct `FormatArgsNew(template, args_slice)` with `Carrier::FmtKernel`.
        if args.len() == 2 && self.is_ascii_fmt_template_value(tpl_val) {
            if let Some(elems) = self.collect_fmt_arg_array_elems(args[1]) {
                if elems.is_empty() {
                    return Rule::Root;
                }
                if elems
                    .iter()
                    .all(|&e| self.val_types[e] == AsciiType::HostString)
                {
                    return if elems.len() == 1 {
                        Rule::Single(elems[0])
                    } else {
                        Rule::All(elems)
                    };
                }
            }
        }
        Rule::Never
    }

    fn const_tree_of(&self, mut v: ValueId) -> Option<&'a ConstTree> {
        for _ in 0..16 {
            let def = self.defs[v]?;
            match &def.kind {
                OpKind::Const(tree) => return Some(tree),
                OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                } if path.is_empty() || path.as_slice() == [Proj::Deref] => v = *inner,
                OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    ..
                } if path.is_empty() || path.as_slice() == [Proj::Deref] => v = *inner,
                OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                _ => return None,
            }
        }
        None
    }

    fn is_ascii_fmt_template_value(&self, tpl_val: ValueId) -> bool {
        let Some(tree) = self.const_tree_of(tpl_val) else {
            return false;
        };
        let Some(bytes) = tree_bytes_local(tree, self.interns) else {
            return false;
        };
        decode_fmt_template_is_ascii(&bytes)
    }

    fn is_ascii_const_from_str_arguments(&self, v: ValueId) -> bool {
        let Some(ConstTree::Aggregate(fields)) = self.const_tree_of(v) else {
            return false;
        };
        let [tpl_tree, args_tree] = fields.as_slice() else {
            return false;
        };
        if let Some(len) = decode_odd_from_str_len_local(args_tree) {
            return decode_from_str_template_is_ascii(tpl_tree, len, self.interns);
        }
        decode_single_lit_template_is_ascii(tpl_tree, self.interns)
    }

    fn is_ascii_from_str_pair(&self, tpl_val: ValueId, len_val: ValueId) -> bool {
        let (Some(tpl_tree), Some(len_tree)) =
            (self.const_tree_of(tpl_val), self.const_tree_of(len_val))
        else {
            return false;
        };
        let Some(len) = decode_odd_from_str_len_local(len_tree) else {
            return false;
        };
        decode_from_str_template_is_ascii(tpl_tree, len, self.interns)
    }

    fn collect_fmt_arg_array_elems(&self, mut v: ValueId) -> Option<Vec<ValueId>> {
        for _ in 0..16 {
            let def = self.defs[v]?;
            match &def.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                } if path.is_empty() || path.as_slice() == [Proj::Deref] => v = *inner,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                OpKind::Aggregate {
                    variant: 0,
                    active_field: None,
                    fields,
                    ..
                } => {
                    return Some(
                        fields
                            .iter()
                            .map(|&f| chase_copies(self.defs.as_slice(), f))
                            .collect(),
                    );
                }
                OpKind::Const(ConstTree::Reference(inner))
                    if matches!(
                        inner.as_ref(),
                        ConstTree::Aggregate(e) | ConstTree::Slice(e) if e.is_empty()
                    ) =>
                {
                    return Some(Vec::new());
                }
                OpKind::Const(ConstTree::SliceAddress { length: 0, .. }) => {
                    return Some(Vec::new());
                }
                _ => return None,
            }
        }
        None
    }

    fn classify_call_result(
        &self,
        r_ty: &AsciiType,
        semantic: &CallSemantic,
        callee: &RCallee,
        args: &[ValueId],
    ) -> Rule {
        let is_owned_ret = matches!(r_ty, AsciiType::HostString | AsciiType::OwnedString);
        if let CallSemantic::Standard(std_op) = semantic {
            match *std_op {
                StandardOperation::IntToString
                | StandardOperation::BoolToString
                | StandardOperation::F64SpecToString
                | StandardOperation::NativeStrNew
                | StandardOperation::NativeStrWithCapacity
                | StandardOperation::StringNew
                | StandardOperation::StringWithCapacity
                    if is_owned_ret =>
                {
                    return Rule::Root;
                }
                StandardOperation::CharToString if is_owned_ret => {
                    if let Some(&ch) = args.first() {
                        if is_proven_ascii_char(
                            self.func,
                            self.defs.as_slice(),
                            &self.interns.types,
                            ch,
                        ) {
                            return Rule::Root;
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::StrToLowercase
                | StandardOperation::StrToUppercase
                | StandardOperation::NativeStrFromStr
                | StandardOperation::NativeStrToAsciiLowercase
                | StandardOperation::NativeStrToAsciiUppercase
                | StandardOperation::NativeStrRepeat
                    if is_owned_ret =>
                {
                    if let Some(&recv) = args.first() {
                        if self.val_types[recv] == AsciiType::SharedStr {
                            return Rule::Single(recv);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::StrReplace | StandardOperation::StrReplacen if is_owned_ret => {
                    if let (Some(&recv), Some(&to)) = (args.first(), args.get(2)) {
                        if self.val_types[recv] == AsciiType::SharedStr
                            && self.val_types[to] == AsciiType::SharedStr
                        {
                            return Rule::All(vec![recv, to]);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::StrIndex
                | StandardOperation::StrTrim
                | StandardOperation::StrTrimStart
                | StandardOperation::StrTrimEnd
                | StandardOperation::StrTrimAscii
                | StandardOperation::StrTrimAsciiStart
                | StandardOperation::StrTrimAsciiEnd
                | StandardOperation::StrSliceUnchecked
                    if *r_ty == AsciiType::SharedStr =>
                {
                    if let Some(&recv) = args.first() {
                        if self.val_types[recv] == AsciiType::SharedStr {
                            return Rule::Single(recv);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::StrGet
                | StandardOperation::StrStripPrefix
                | StandardOperation::StrStripSuffix
                    if matches!(r_ty, AsciiType::EnumStr(_)) =>
                {
                    if let Some(&recv) = args.first() {
                        if self.val_types[recv] == AsciiType::SharedStr {
                            return Rule::Single(recv);
                        }
                    }
                    return Rule::Never;
                }
                // `Rc<str>` / `Arc<str>` immutable constructors, clones, and deref.
                StandardOperation::RcFromStr if *r_ty == AsciiType::RcStr => {
                    if let Some(&src) = args.first() {
                        if self.val_types[src] == AsciiType::SharedStr {
                            return Rule::Single(src);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::RcFromString if *r_ty == AsciiType::RcStr => {
                    if let Some(&src) = args.first() {
                        if matches!(
                            self.val_types[src],
                            AsciiType::OwnedString | AsciiType::HostString
                        ) {
                            return Rule::Single(src);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::RcClone if *r_ty == AsciiType::RcStr => {
                    if let Some(&recv) = args.first() {
                        if let Some(rc) = peel_shared_rc_str_borrow(
                            self.defs.as_slice(),
                            self.val_types.as_slice(),
                            &self.disqualified,
                            recv,
                        ) {
                            return Rule::Single(rc);
                        }
                    }
                    return Rule::Never;
                }
                StandardOperation::RcDeref if *r_ty == AsciiType::SharedStr => {
                    if let Some(&recv) = args.first() {
                        if let Some(rc) = peel_shared_rc_str_borrow(
                            self.defs.as_slice(),
                            self.val_types.as_slice(),
                            &self.disqualified,
                            recv,
                        ) {
                            return Rule::Single(rc);
                        }
                    }
                    return Rule::Never;
                }
                // Committed `Carrier::FmtKernel` formatting pipeline: propagate ASCII through
                // `FormatArgumentNew*` -> `FormatArgsNew` -> `FormatArgsToString`.
                StandardOperation::FormatArgumentNewDisplay
                | StandardOperation::FormatArgumentNewLowerHex
                | StandardOperation::FormatArgumentNewUpperHex
                    if *r_ty == AsciiType::HostString =>
                {
                    return self.classify_format_argument_call(args);
                }
                StandardOperation::FormatArgsNew if *r_ty == AsciiType::HostString => {
                    return self.classify_format_args_new_call(callee, args);
                }
                StandardOperation::FormatArgsToString if is_owned_ret => {
                    if let Some(&fmt_args) = args.first() {
                        let peeled = chase_copies(self.defs.as_slice(), fmt_args);
                        if self.val_types[peeled] == AsciiType::HostString {
                            return Rule::Single(peeled);
                        }
                    }
                    return Rule::Never;
                }
                // Immutable whole-value borrow of an SSA `HostString` or tracked `OwnedString`
                // value/cell preserves ASCII across `String::as_str` / `mires_str_as_str`.
                StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                    if *r_ty == AsciiType::SharedStr =>
                {
                    if let Some(&recv) = args.first() {
                        match peel_shared_string_borrow(
                            self.defs.as_slice(),
                            self.val_types.as_slice(),
                            &self.disqualified,
                            &self.owned_strings.cell_deps,
                            recv,
                        ) {
                            Some(StringBorrowSource::Value(v)) => return Rule::Single(v),
                            Some(StringBorrowSource::Cell(deps)) => {
                                return Rule::All(deps.to_vec())
                            }
                            None => {}
                        }
                    }
                    return Rule::Never;
                }
                // Explicit safeguard: arbitrary `String::as_str`, `char::to_string`, non-kernel `format!` remain unproven.
                StandardOperation::StringAsStr
                | StandardOperation::NativeStrAsStr
                | StandardOperation::CharToString
                | StandardOperation::FormatArgsToString => return Rule::Never,
                _ => {}
            }
        }

        let RCallee::Direct { item, link_name } = callee else {
            return Rule::Never;
        };
        let Some(target) = resolve_callee(
            self.caller_name,
            *item,
            *link_name,
            self.interns,
            self.repr,
            self.abi,
        ) else {
            return Rule::Never;
        };
        let Some(callee_idx) = self.program.idx_of(target) else {
            return Rule::Never;
        };
        Rule::CallReturn(callee_idx)
    }
}

fn wire_entry_params(
    states: &mut IndexVec<FuncIdx, FuncState<'_>>,
    incoming_calls: &mut IndexVec<FuncIdx, Vec<Vec<(FuncIdx, ValueId)>>>,
    force_open_idx: &IndexVec<FuncIdx, bool>,
    open_items: &BTreeSet<ItemId>,
) {
    for raw in 0..states.len() {
        let idx = FuncIdx::new(raw);
        if force_open_idx[idx] || open_items.contains(&states[idx].func.item) {
            states[idx].is_open = true;
        }
        if states[idx].is_open {
            continue;
        }
        let param_count = states[idx].func.params().len();
        for (param_idx, incoming_slot) in
            incoming_calls[idx].iter_mut().enumerate().take(param_count)
        {
            let val = states[idx].func.params()[param_idx];
            if states[idx].disqualified.contains(&val) {
                continue;
            }
            let val_ty = &states[idx].val_types[val];
            if *val_ty == AsciiType::Other {
                continue;
            }
            let callers = std::mem::take(incoming_slot);
            if callers.is_empty() {
                continue;
            }
            if callers.iter().all(|&(c_idx, arg)| {
                let actual = &states[c_idx].val_types[arg];
                *actual != AsciiType::Other && actual == val_ty
            }) {
                states[idx].rules[val] = Rule::FuncParam(callers);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AsciiNodeId(u32);

impl Idx for AsciiNodeId {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(idx as u32)
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy)]
enum AsciiNode {
    Value(FuncIdx, ValueId),
    Return(FuncIdx),
}

fn solve_ascii_fixpoints(
    states: &IndexVec<FuncIdx, FuncState<'_>>,
) -> BTreeMap<JsName, BTreeSet<ValueId>> {
    // Assign dense flat node IDs only to non-`Never` SSA values and non-empty function returns
    // (avoiding O(all_values) worklist/edge allocations for unrelated non-string values).
    let mut val_nodes: IndexVec<FuncIdx, IndexVec<ValueId, Option<AsciiNodeId>>> =
        IndexVec::with_capacity(states.len());
    let mut ret_nodes: IndexVec<FuncIdx, Option<AsciiNodeId>> =
        IndexVec::with_capacity(states.len());
    let mut node_kind: IndexVec<AsciiNodeId, AsciiNode> = IndexVec::new();
    for (f_idx, state) in states.iter_enumerated() {
        let mut f_nodes = IndexVec::from_elem(None, state.rules.len());
        for (val, rule) in state.rules.iter_enumerated() {
            if !matches!(rule, Rule::Never) {
                let id = node_kind.push(AsciiNode::Value(f_idx, val));
                f_nodes[val] = Some(id);
            }
        }
        val_nodes.push(f_nodes);
        if state.returns.is_empty() {
            ret_nodes.push(None);
        } else {
            let id = node_kind.push(AsciiNode::Return(f_idx));
            ret_nodes.push(Some(id));
        }
    }
    let total_nodes = node_kind.len();
    if total_nodes == 0 {
        return BTreeMap::new();
    }

    let mut rev_deps: IndexVec<AsciiNodeId, Vec<AsciiNodeId>> =
        IndexVec::from_elem(Vec::new(), total_nodes);
    let mut gfp_solver: WorklistSolver<AsciiNodeId, bool> =
        WorklistSolver::with_states(IndexVec::from_elem(false, total_nodes));

    for (f_idx, state) in states.iter_enumerated() {
        for (val, rule) in state.rules.iter_enumerated() {
            let Some(u) = val_nodes[f_idx][val] else {
                continue;
            };
            match rule {
                Rule::Never => {}
                Rule::Root => {}
                Rule::Single(src) => {
                    if let Some(s) = val_nodes[f_idx][*src] {
                        rev_deps[s].push(u);
                    } else {
                        gfp_solver.enqueue(u);
                    }
                }
                Rule::All(deps) | Rule::BlockParam(deps) => {
                    if deps.is_empty() {
                        gfp_solver.enqueue(u);
                    } else {
                        for &src in deps {
                            if let Some(s) = val_nodes[f_idx][src] {
                                rev_deps[s].push(u);
                            } else {
                                gfp_solver.enqueue(u);
                            }
                        }
                    }
                }
                Rule::FuncParam(callers) => {
                    if state.is_open || callers.is_empty() {
                        gfp_solver.enqueue(u);
                    } else {
                        for &(c_idx, arg) in callers {
                            if let Some(s) = val_nodes[c_idx][arg] {
                                rev_deps[s].push(u);
                            } else {
                                gfp_solver.enqueue(u);
                            }
                        }
                    }
                }
                Rule::CallReturn(callee_idx) => {
                    if let Some(r) = ret_nodes[*callee_idx] {
                        rev_deps[r].push(u);
                    } else {
                        gfp_solver.enqueue(u);
                    }
                }
            }
        }

        if let Some(r) = ret_nodes[f_idx] {
            for &v in &state.returns {
                if let Some(s) = val_nodes[f_idx][v] {
                    rev_deps[s].push(r);
                } else {
                    gfp_solver.enqueue(r);
                }
            }
        }
    }

    // Phase A: Greatest Fixpoint (propagate disproof `non_ascii = true` along conjunctive
    // reverse dependencies in O(V + E)).
    gfp_solver.solve(
        |_node, _states| true,
        |node, enqueue| {
            for &dep in &rev_deps[node] {
                enqueue(dep);
            }
        },
    );
    let non_ascii = gfp_solver.into_states();

    // Phase B: Least Fixpoint for groundedness from constructive Roots over values proven in
    // Phase A.
    let mut lfp_solver: WorklistSolver<AsciiNodeId, bool> =
        WorklistSolver::with_states(IndexVec::from_elem(false, total_nodes));
    for (f_idx, state) in states.iter_enumerated() {
        for (val, rule) in state.rules.iter_enumerated() {
            if matches!(rule, Rule::Root) {
                if let Some(u) = val_nodes[f_idx][val] {
                    if !non_ascii[u] {
                        lfp_solver.enqueue(u);
                    }
                }
            }
        }
    }
    let val_grounded = |f: FuncIdx, v: ValueId, grounded: &IndexVec<AsciiNodeId, bool>| {
        val_nodes[f][v].is_some_and(|id| grounded[id])
    };
    lfp_solver.solve(
        |node, grounded| {
            if non_ascii[node] {
                return false;
            }
            match node_kind[node] {
                AsciiNode::Value(f_idx, val) => match &states[f_idx].rules[val] {
                    Rule::Never => false,
                    Rule::Root => true,
                    Rule::Single(src) => val_grounded(f_idx, *src, grounded),
                    Rule::All(deps) => {
                        !deps.is_empty()
                            && deps.iter().all(|&src| val_grounded(f_idx, src, grounded))
                    }
                    Rule::BlockParam(incoming) => incoming
                        .iter()
                        .any(|&src| val_grounded(f_idx, src, grounded)),
                    Rule::FuncParam(callers) => callers
                        .iter()
                        .any(|&(c_idx, arg)| val_grounded(c_idx, arg, grounded)),
                    Rule::CallReturn(callee_idx) => {
                        ret_nodes[*callee_idx].is_some_and(|id| grounded[id])
                    }
                },
                AsciiNode::Return(f_idx) => states[f_idx]
                    .returns
                    .iter()
                    .any(|&v| val_grounded(f_idx, v, grounded)),
            }
        },
        |node, enqueue| {
            for &dep in &rev_deps[node] {
                if !non_ascii[dep] {
                    enqueue(dep);
                }
            }
        },
    );
    let grounded = lfp_solver.into_states();

    // Publish only scalar `&str` and `Carrier::FmtKernel` values proven in both phases.
    let mut out = BTreeMap::new();
    for (f_idx, state) in states.iter_enumerated() {
        let mut known = BTreeSet::new();
        for (val, ty) in state.val_types.iter_enumerated() {
            if ty.is_published()
                && val_nodes[f_idx][val].is_some_and(|u| !non_ascii[u] && grounded[u])
            {
                known.insert(val);
            }
        }
        if !known.is_empty() {
            out.insert(state.name.clone(), known);
        }
    }
    out
}

enum StringBorrowSource<'a> {
    Value(ValueId),
    Cell(&'a [ValueId]),
}

fn peel_shared_string_borrow<'a>(
    defs: &[Option<&Op>],
    val_types: &[AsciiType],
    disqualified: &BTreeSet<ValueId>,
    cell_deps: &'a BTreeMap<CellId, Vec<ValueId>>,
    mut reference: ValueId,
) -> Option<StringBorrowSource<'a>> {
    for _ in 0..defs.len() {
        let def = (*defs.get(reference.0 as usize)?)?;
        match &def.kind {
            OpKind::Move(value) | OpKind::Copy(value) => reference = *value,
            OpKind::BorrowView {
                root: Root::Value(value),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref] && !disqualified.contains(value) => {
                reference = *value;
            }
            OpKind::BorrowView {
                root: Root::Value(value),
                path,
                mutable: false,
            } if path.is_empty()
                && !disqualified.contains(value)
                && matches!(
                    val_types.get(value.0 as usize),
                    Some(AsciiType::HostString | AsciiType::OwnedString)
                ) =>
            {
                return Some(StringBorrowSource::Value(*value));
            }
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                mutable: false,
            } if path.is_empty() => {
                if let Some(deps) = cell_deps.get(cell) {
                    return Some(StringBorrowSource::Cell(deps.as_slice()));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum StringTarget {
    Cell(CellId),
    Value(ValueId),
}

#[derive(Default)]
struct OwnedStringAnalysis {
    /// Non-disqualified `OwnedString` cells mapped to all stored values + pushed `&str` deps.
    cell_deps: BTreeMap<CellId, Vec<ValueId>>,
    /// Accounted `OwnedString` SSA values mapped to all pushed `&str` deps via mutable borrows.
    val_mut_deps: BTreeMap<ValueId, Vec<ValueId>>,
    /// SSA `OwnedString` values whose mutable borrows were all verified ASCII-safe.
    accounted_mut_values: BTreeSet<ValueId>,
}

struct OwnedStringState {
    owned_cells: BTreeSet<CellId>,
    bad: BTreeSet<StringTarget>,
    cell_stores: BTreeMap<CellId, Vec<ValueId>>,
    mut_refs: BTreeMap<ValueId, StringTarget>,
    has_mut_borrow: BTreeSet<StringTarget>,
    mut_deps: BTreeMap<StringTarget, Vec<ValueId>>,
}

fn analyze_owned_strings(
    func: &Func,
    defs: &[Option<&Op>],
    val_types: &[AsciiType],
    table: &TypeTable,
) -> OwnedStringAnalysis {
    let owned_cells: BTreeSet<CellId> = func
        .cells
        .iter_enumerated()
        .filter_map(|(cell_id, cell)| is_owned_string_ty(table, cell.ty).then_some(cell_id))
        .collect();
    let has_owned_vals = val_types.contains(&AsciiType::OwnedString);
    if owned_cells.is_empty() && !has_owned_vals {
        return OwnedStringAnalysis::default();
    }

    let mut state = OwnedStringState {
        owned_cells,
        bad: BTreeSet::new(),
        cell_stores: BTreeMap::new(),
        mut_refs: BTreeMap::new(),
        has_mut_borrow: BTreeSet::new(),
        mut_deps: BTreeMap::new(),
    };
    let cx = OwnedStringCx {
        func,
        defs,
        val_types,
        table,
    };
    collect_owned_string_ops(func, val_types, &mut state);
    propagate_mut_string_refs(func, &mut state.mut_refs);
    audit_mut_string_ref_uses(&cx, &mut state);
    finalize_owned_string_analysis(func, state)
}

fn collect_owned_string_ops(func: &Func, val_types: &[AsciiType], state: &mut OwnedStringState) {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, v } if state.owned_cells.contains(cell) => {
                    if val_types.get(v.0 as usize) == Some(&AsciiType::OwnedString) {
                        state.cell_stores.entry(*cell).or_default().push(*v);
                    } else {
                        state.bad.insert(StringTarget::Cell(*cell));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: true,
                } if state.owned_cells.contains(cell) => {
                    let target = StringTarget::Cell(*cell);
                    state.has_mut_borrow.insert(target);
                    if path.is_empty() {
                        if let Some(res) = op.result {
                            state.mut_refs.insert(res, target);
                        } else {
                            state.bad.insert(target);
                        }
                    } else {
                        state.bad.insert(target);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: true,
                } if val_types.get(v.0 as usize) == Some(&AsciiType::OwnedString) => {
                    let target = StringTarget::Value(*v);
                    state.has_mut_borrow.insert(target);
                    if path.is_empty() {
                        if let Some(res) = op.result {
                            state.mut_refs.insert(res, target);
                        } else {
                            state.bad.insert(target);
                        }
                    } else {
                        state.bad.insert(target);
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } if state.owned_cells.contains(cell) => {
                    state.bad.insert(StringTarget::Cell(*cell));
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } if val_types.get(v.0 as usize) == Some(&AsciiType::OwnedString) => {
                    state.bad.insert(StringTarget::Value(*v));
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if val_types.get(base.0 as usize) == Some(&AsciiType::OwnedString) =>
                {
                    state.bad.insert(StringTarget::Value(*base));
                }
                _ => {}
            }
        }
    }
}

/// Transitively propagates mutable `&mut String` reference aliases (`Move`, `Copy`, `&mut *r`).
fn propagate_mut_string_refs(func: &Func, mut_refs: &mut BTreeMap<ValueId, StringTarget>) {
    if mut_refs.is_empty() {
        return;
    }
    loop {
        let mut changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if mut_refs.contains_key(&res) {
                    continue;
                }
                let src = match &op.kind {
                    OpKind::Move(v) | OpKind::Copy(v) => Some(*v),
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable: true,
                    } if path.as_slice() == [Proj::Deref] => Some(*v),
                    _ => None,
                };
                if let Some(target) = src.and_then(|s| mut_refs.get(&s).copied()) {
                    mut_refs.insert(res, target);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

struct OwnedStringCx<'a> {
    func: &'a Func,
    defs: &'a [Option<&'a Op>],
    val_types: &'a [AsciiType],
    table: &'a TypeTable,
}

/// Inspects EVERY use of EVERY mutable reference in `state.mut_refs`.
fn audit_mut_string_ref_uses(cx: &OwnedStringCx<'_>, state: &mut OwnedStringState) {
    if state.mut_refs.is_empty() {
        return;
    }
    let mut use_counts: BTreeMap<ValueId, usize> = BTreeMap::new();

    for block in &cx.func.blocks {
        for used in block.term.uses() {
            if let Some(&target) = state.mut_refs.get(&used) {
                state.bad.insert(target);
            }
        }
        for op in block.all_ops() {
            let uses = op.kind.uses();
            let mut touched: Vec<(ValueId, StringTarget)> = Vec::new();
            for u in &uses {
                if let Some(&target) = state.mut_refs.get(u) {
                    touched.push((*u, target));
                }
            }
            if touched.is_empty() {
                continue;
            }
            match &op.kind {
                OpKind::Move(v) | OpKind::Copy(v) if touched.len() == 1 && touched[0].0 == *v => {
                    *use_counts.entry(*v).or_insert(0) += 1;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref]
                    && touched.len() == 1
                    && touched[0].0 == *v =>
                {
                    *use_counts.entry(*v).or_insert(0) += 1;
                }
                OpKind::Call {
                    callee,
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if !matches!(callee, RCallee::Indirect { .. })
                    && touched.len() == 1
                    && args.first().copied() == Some(touched[0].0) =>
                {
                    let (r, target) = touched[0];
                    *use_counts.entry(r).or_insert(0) += 1;
                    audit_mut_string_std_call(cx, *std_op, args, target, state);
                }
                _ => {
                    for (_, target) in touched {
                        state.bad.insert(target);
                    }
                }
            }
        }
    }

    // Require every mutable borrow to have at least one accounted use (dead synthetic borrows
    // remain conservative).
    for (r, target) in &state.mut_refs {
        if use_counts.get(r).copied().unwrap_or(0) == 0 {
            state.bad.insert(*target);
        }
    }
}

fn audit_mut_string_std_call(
    cx: &OwnedStringCx<'_>,
    std_op: StandardOperation,
    args: &[ValueId],
    target: StringTarget,
    state: &mut OwnedStringState,
) {
    match std_op {
        StandardOperation::NativeStrClear
        | StandardOperation::StringClear
        | StandardOperation::NativeStrTruncate
        | StandardOperation::NativeStrPop
        | StandardOperation::NativeStrReserve
        | StandardOperation::NativeStrShrinkTo
        | StandardOperation::NativeStrExtendWithin
        | StandardOperation::NativeStrLen
        | StandardOperation::NativeStrCapacity
        | StandardOperation::StringLen
        | StandardOperation::StringCapacity
        | StandardOperation::NativeStrAsStr
        | StandardOperation::StringAsStr
        | StandardOperation::StringDrop => {}
        StandardOperation::NativeStrPush
        | StandardOperation::StringPush
        | StandardOperation::StringFmtWriteChar => {
            if args.len() != 2 || !is_proven_ascii_char(cx.func, cx.defs, cx.table, args[1]) {
                state.bad.insert(target);
            }
        }
        StandardOperation::NativeStrPushStr
        | StandardOperation::StringPushStr
        | StandardOperation::StringFmtWriteStr => {
            if args.len() == 2
                && cx.val_types.get(args[1].0 as usize) == Some(&AsciiType::SharedStr)
            {
                state.mut_deps.entry(target).or_default().push(args[1]);
            } else {
                state.bad.insert(target);
            }
        }
        StandardOperation::StringFmtWriteFmt => {
            if args.len() == 2 {
                let fmt_src = chase_copies(cx.defs, args[1]);
                if cx.val_types.get(fmt_src.0 as usize) == Some(&AsciiType::HostString) {
                    state.mut_deps.entry(target).or_default().push(fmt_src);
                } else {
                    state.bad.insert(target);
                }
            } else {
                state.bad.insert(target);
            }
        }
        StandardOperation::NativeStrReplaceSlice => {
            if args.len() == 4
                && cx.val_types.get(args[3].0 as usize) == Some(&AsciiType::SharedStr)
            {
                state.mut_deps.entry(target).or_default().push(args[3]);
            } else {
                state.bad.insert(target);
            }
        }
        StandardOperation::NativeStrCloneFrom if args.len() == 2 => {
            // Only track immutable whole-value borrow of an SSA OwnedString.
            if let Some(src_v) = peel_owned_ssa_ref(cx.defs, cx.val_types, args[1]) {
                state.mut_deps.entry(target).or_default().push(src_v);
            } else {
                state.bad.insert(target);
            }
        }
        _ => {
            state.bad.insert(target);
        }
    }
}

fn finalize_owned_string_analysis(func: &Func, mut state: OwnedStringState) -> OwnedStringAnalysis {
    let mut out = OwnedStringAnalysis::default();
    for cell in state.owned_cells {
        let target = StringTarget::Cell(cell);
        if state.bad.contains(&target) {
            continue;
        }
        let Some(stores) = state.cell_stores.get(&cell) else {
            continue;
        };
        if stores.is_empty() {
            continue;
        }
        let mut deps = stores.clone();
        if let Some(extra) = state.mut_deps.get(&target) {
            deps.extend_from_slice(extra);
        }
        out.cell_deps.insert(cell, deps);
    }
    for target in state.has_mut_borrow {
        let StringTarget::Value(v) = target else {
            continue;
        };
        if state.bad.contains(&target) {
            continue;
        }
        let has_mut_deps = state
            .mut_deps
            .get(&target)
            .is_some_and(|deps| !deps.is_empty());
        // Entry function parameters wire `Rule::FuncParam` later without merging `val_mut_deps`;
        // keep mutated entry parameters disqualified so non-ASCII appends cannot be missed.
        if has_mut_deps && func.params().contains(&v) {
            continue;
        }
        out.accounted_mut_values.insert(v);
        if let Some(extra) = state.mut_deps.remove(&target) {
            out.val_mut_deps.insert(v, extra);
        }
    }
    out
}

fn peel_owned_ssa_ref(
    defs: &[Option<&Op>],
    val_types: &[AsciiType],
    mut reference: ValueId,
) -> Option<ValueId> {
    for _ in 0..defs.len() {
        let def = (*defs.get(reference.0 as usize)?)?;
        match &def.kind {
            OpKind::Move(v) | OpKind::Copy(v) => reference = *v,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref] => reference = *v,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: false,
            } if path.is_empty()
                && matches!(
                    val_types.get(v.0 as usize),
                    Some(AsciiType::HostString | AsciiType::OwnedString)
                ) =>
            {
                return Some(*v);
            }
            _ => return None,
        }
    }
    None
}

/// Proves that an SSA `char` (or unsigned integer) value is strictly in `0..=127` (ASCII).
fn is_proven_ascii_char(func: &Func, defs: &[Option<&Op>], table: &TypeTable, v: ValueId) -> bool {
    unsigned_upper_bound(func, defs, table, v, 0).is_some_and(|ub| ub <= 127)
}

fn unsigned_upper_bound(
    func: &Func,
    defs: &[Option<&Op>],
    table: &TypeTable,
    v: ValueId,
    depth: u8,
) -> Option<u64> {
    if depth > 8 {
        return None;
    }
    let ty = func.values.get(v)?.ty;
    let bit_width: u32 = match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Char) => 32,
        Some(TypeKind::Integer {
            signed: false,
            width,
        }) if width.bits() <= 64 => width.bits(),
        _ => return None,
    };
    let type_max: u64 = if bit_width >= 64 {
        u64::MAX
    } else {
        (1u64 << bit_width) - 1
    };
    let def = (*defs.get(v.0 as usize)?)?;
    match &def.kind {
        OpKind::Const(ConstTree::Scalar { bits, .. }) => u64::try_from(*bits).ok(),
        OpKind::Move(src) | OpKind::Copy(src) => {
            unsigned_upper_bound(func, defs, table, *src, depth + 1)
        }
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: src,
            ..
        } => {
            let ub = unsigned_upper_bound(func, defs, table, *src, depth + 1)?;
            // Sound without truncation wraparound only when `ub <= type_max`.
            (ub <= type_max).then_some(ub)
        }
        OpKind::Binary { op, l, r, .. } => match op {
            BinaryOp::BitAnd => {
                let ul = unsigned_upper_bound(func, defs, table, *l, depth + 1);
                let ur = unsigned_upper_bound(func, defs, table, *r, depth + 1);
                match (ul, ur) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
            BinaryOp::Rem => {
                let rhs = unsigned_upper_bound(func, defs, table, *r, depth + 1)?;
                // `Rem` divisor must be a constant scalar >= 1 so `x % c <= c - 1`.
                let is_const = matches!(
                    defs.get(r.0 as usize)
                        .and_then(|d| d.as_ref())
                        .map(|o| &o.kind),
                    Some(OpKind::Const(ConstTree::Scalar { .. }))
                );
                (is_const && rhs >= 1).then_some(rhs - 1)
            }
            BinaryOp::Shr => {
                let is_const = matches!(
                    defs.get(r.0 as usize)
                        .and_then(|d| d.as_ref())
                        .map(|o| &o.kind),
                    Some(OpKind::Const(ConstTree::Scalar { .. }))
                );
                let shift = unsigned_upper_bound(func, defs, table, *r, depth + 1)?;
                if !is_const || shift >= u64::from(bit_width) {
                    return None;
                }
                let lhs_ub =
                    unsigned_upper_bound(func, defs, table, *l, depth + 1).unwrap_or(type_max);
                Some(lhs_ub >> shift)
            }
            BinaryOp::Add => {
                let ul = unsigned_upper_bound(func, defs, table, *l, depth + 1)?;
                let ur = unsigned_upper_bound(func, defs, table, *r, depth + 1)?;
                let sum = ul.checked_add(ur)?;
                (sum <= type_max).then_some(sum)
            }
            _ => None,
        },
        _ => None,
    }
}

fn resolve_callee<'a>(
    caller_name: &JsName,
    item: ItemId,
    link_name: StrId,
    interns: &'a Interns,
    _repr: &ReprOutcome,
    abi: &'a AbiPlan,
) -> Option<&'a str> {
    if let Some(target) = abi.call_retargets(caller_name).get(&item) {
        return Some(target.as_str());
    }
    interns.str(link_name)
}

fn collect_disqualified(
    func: &Func,
    accounted_mut_values: &BTreeSet<ValueId>,
) -> BTreeSet<ValueId> {
    let mut bad = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    bad.insert(*base);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                } => {
                    if !accounted_mut_values.contains(v) {
                        bad.insert(*v);
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    bad.insert(*v);
                }
                _ => {}
            }
        }
    }
    bad
}

fn is_shared_str_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        }) if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        )
    )
}

fn is_owned_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

fn is_mut_slice_ref(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference {
            mutable: true,
            pointee,
        }) => match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
            Some(TypeKind::Slice(elem)) => Some(*elem),
            _ => None,
        },
        _ => None,
    }
}

fn is_shared_u8_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        }) if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Slice(elem)) if matches!(
                table.get(table.peeled(*elem)).map(|d| &d.kind),
                Some(TypeKind::Integer {
                    signed: false,
                    width: crate::jir::types::IntWidth::W8,
                })
            )
        )
    )
}

#[derive(Default)]
struct CoreSliceItems {
    reverse: BTreeSet<ItemId>,
    revswap: BTreeSet<ItemId>,
    starts_with: BTreeSet<ItemId>,
    ends_with: BTreeSet<ItemId>,
}

/// Authenticates live `core::slice::<impl [T]>::{reverse,reverse::revswap,starts_with,ends_with}`
/// items via an unforgeable unique `core` `StableCrateId`, origin metadata, and exact JIR
/// parameter/return types, propagating authenticated IDs to any `bstr_abi` synthetic clones.
fn find_core_slice_items<'a, F>(
    input: &AsciiInput<'a>,
    std_index: &StdCrateIndex,
    get_interns: &F,
) -> CoreSliceItems
where
    F: Fn(&JsName) -> Option<&'a Interns>,
{
    let Some(core_crate_id) = std_index.unique_core_crate() else {
        return CoreSliceItems::default();
    };

    // Map source item names to their `bstr_abi` / `abi_flat` synthetic clone `ItemId`s.
    let mut clones_of: BTreeMap<&JsName, Vec<ItemId>> = BTreeMap::new();
    for (clone_name, source_name) in input.abi.clones() {
        if let Some(&synth_id) = input.abi.synthetic_items.get(clone_name) {
            clones_of.entry(source_name).or_default().push(synth_id);
        }
    }

    let mut out = CoreSliceItems::default();
    for (name, func) in input.funcs {
        if !input.defined.contains(name)
            || !input.live.contains(name)
            || input.repr.bodies.contains_key(name)
        {
            continue;
        }
        if func.item.definition.crate_id != core_crate_id
            || func.sig.abi.caller_location
            || func.sig.abi.spread.is_some()
        {
            continue;
        }
        let Some(item) = input.table.get(name) else {
            continue;
        };
        if item.crate_name != "core" {
            continue;
        }
        let Some(interns) = get_interns(name) else {
            continue;
        };
        let (origin_crate, origin_path) =
            crate::lower::semantic_ops::item_origin_info(item, interns);
        if origin_crate != "core" {
            continue;
        }
        let type_table = &interns.types;
        let dp = item.debug_path.as_str();
        let path_matches = |suffix: &str, core_suffix: &str| {
            (origin_path == suffix || origin_path == core_suffix)
                && (dp == suffix || dp == core_suffix)
        };
        let insert_with_clones = |set: &mut BTreeSet<ItemId>| {
            set.insert(func.item);
            if let Some(synth_ids) = clones_of.get(name) {
                for &sid in synth_ids {
                    set.insert(sid);
                }
            }
        };

        if path_matches(
            "slice::<impl [T]>::reverse",
            "core::slice::<impl [T]>::reverse",
        ) && func.params().len() == 1
            && type_table.is_zst(func.sig.result)
        {
            if let Some(p0_ty) = func.values.get(func.params()[0]).map(|v| v.ty) {
                if let Some(elem) = is_mut_slice_ref(type_table, p0_ty) {
                    if type_table.get(elem).is_some_and(|d| d.layout.is_sized()) {
                        insert_with_clones(&mut out.reverse);
                    }
                }
            }
        } else if path_matches(
            "slice::<impl [T]>::reverse::revswap",
            "core::slice::<impl [T]>::reverse::revswap",
        ) && func.params().len() == 3
            && type_table.is_zst(func.sig.result)
        {
            let p0_ty = func.values.get(func.params()[0]).map(|v| v.ty);
            let p1_ty = func.values.get(func.params()[1]).map(|v| v.ty);
            let p2_ty = func.values.get(func.params()[2]).map(|v| v.ty);
            let is_usize = p2_ty.is_some_and(|ty| {
                matches!(
                    type_table.get(type_table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: crate::jir::types::IntWidth::W32,
                    })
                )
            });
            if is_usize {
                if let (Some(e0), Some(e1)) = (
                    p0_ty.and_then(|t| is_mut_slice_ref(type_table, t)),
                    p1_ty.and_then(|t| is_mut_slice_ref(type_table, t)),
                ) {
                    if e0 == e1 && type_table.get(e0).is_some_and(|d| d.layout.is_sized()) {
                        insert_with_clones(&mut out.revswap);
                    }
                }
            }
        } else if (path_matches(
            "slice::<impl [T]>::starts_with",
            "core::slice::<impl [T]>::starts_with",
        ) || path_matches(
            "slice::<impl [T]>::ends_with",
            "core::slice::<impl [T]>::ends_with",
        )) && func.params().len() == 2
            && matches!(
                type_table
                    .get(type_table.peeled(func.sig.result))
                    .map(|d| &d.kind),
                Some(TypeKind::Bool)
            )
        {
            let p0_ok = func
                .values
                .get(func.params()[0])
                .is_some_and(|v| is_shared_u8_slice_ref(type_table, v.ty));
            let p1_ok = func
                .values
                .get(func.params()[1])
                .is_some_and(|v| is_shared_u8_slice_ref(type_table, v.ty));
            if p0_ok && p1_ok {
                if origin_path.ends_with("starts_with") {
                    insert_with_clones(&mut out.starts_with);
                } else {
                    insert_with_clones(&mut out.ends_with);
                }
            }
        }
    }
    out
}

/// Locates the unique live `core::str::slice_error_fail` item authenticated by rustc-tagged
/// `core` operations' `StableCrateId` (`core` by Rust coherence/orphan rules), origin metadata,
/// and exact 4-parameter `(s: &str, start: usize, end: usize, $loc) -> !` ABI without a flat call
/// shape.
fn find_slice_error_fail<'a, F>(
    input: &AsciiInput<'a>,
    std_index: &StdCrateIndex,
    get_interns: &F,
) -> Option<JsName>
where
    F: Fn(&JsName) -> Option<&'a Interns>,
{
    let core_crate_id = std_index.unique_str_index_core_crate()?;

    let mut candidates = Vec::new();
    for (name, func) in input.funcs {
        if !input.defined.contains(name)
            || !input.live.contains(name)
            || input.repr.bodies.contains_key(name)
        {
            continue;
        }
        if func.item.definition.crate_id != core_crate_id {
            continue;
        }
        let Some(item) = input.table.get(name) else {
            continue;
        };
        if item.crate_name != "core" {
            continue;
        }
        if item.debug_path != "str::slice_error_fail"
            && item.debug_path != "core::str::slice_error_fail"
        {
            continue;
        }
        let Some(interns) = get_interns(name) else {
            continue;
        };
        let (origin_crate, origin_path) =
            crate::lower::semantic_ops::item_origin_info(item, interns);
        if origin_crate != "core"
            || !matches!(
                origin_path,
                "str::slice_error_fail" | "core::str::slice_error_fail"
            )
        {
            continue;
        }
        if !func.sig.abi.caller_location
            || func.params().len() != 4
            || input.abi.call_signature(func.item).is_some()
        {
            continue;
        }
        let type_table = &interns.types;
        if !matches!(
            type_table
                .get(type_table.peeled(func.sig.result))
                .map(|d| &d.kind),
            Some(TypeKind::Never)
        ) {
            continue;
        }
        let [p0, p1, p2, _p3] = func.params() else {
            continue;
        };
        let p0_ty = func.values.get(*p0).map(|v| v.ty);
        let p1_ty = func.values.get(*p1).map(|v| v.ty);
        let p2_ty = func.values.get(*p2).map(|v| v.ty);
        let is_usize = |ty: Option<TypeId>| {
            ty.is_some_and(|ty| {
                matches!(
                    type_table.get(type_table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: crate::jir::types::IntWidth::W32,
                    })
                )
            })
        };
        if !p0_ty.is_some_and(|ty| is_shared_str_ref(type_table, ty))
            || !is_usize(p1_ty)
            || !is_usize(p2_ty)
        {
            continue;
        }
        candidates.push(name.clone());
    }
    if candidates.len() == 1 {
        candidates.into_iter().next()
    } else {
        None
    }
}

fn chase_copies(defs: &[Option<&Op>], mut v: ValueId) -> ValueId {
    for _ in 0..16 {
        match defs
            .get(v.0 as usize)
            .and_then(|d| d.as_ref())
            .map(|o| &o.kind)
        {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => v = *inner,
            _ => break,
        }
    }
    v
}

fn peel_shared_rc_str_borrow(
    defs: &[Option<&Op>],
    val_types: &[AsciiType],
    disqualified: &BTreeSet<ValueId>,
    mut reference: ValueId,
) -> Option<ValueId> {
    for _ in 0..defs.len() {
        let def = (*defs.get(reference.0 as usize)?)?;
        match &def.kind {
            OpKind::Move(v) | OpKind::Copy(v) => reference = *v,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref] && !disqualified.contains(v) => reference = *v,
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable: false,
            } if path.is_empty()
                && !disqualified.contains(v)
                && val_types.get(v.0 as usize) == Some(&AsciiType::RcStr) =>
            {
                return Some(*v);
            }
            _ => return None,
        }
    }
    None
}

fn tree_bytes_local(tree: &ConstTree, interns: &Interns) -> Option<Vec<u8>> {
    match tree {
        ConstTree::Reference(inner) => tree_bytes_local(inner, interns),
        ConstTree::Scalar {
            bits,
            width: IntWidth::W8,
        } => Some(vec![u8::try_from(*bits).ok()?]),
        ConstTree::Str(id) => Some(interns.str(*id)?.as_bytes().to_vec()),
        ConstTree::Aggregate(elements) | ConstTree::Slice(elements) => {
            let mut bytes = Vec::with_capacity(elements.len());
            for element in elements {
                bytes.extend(tree_bytes_local(element, interns)?);
            }
            Some(bytes)
        }
        ConstTree::Unit => Some(Vec::new()),
        _ => None,
    }
}

/// Validates a Rust `format_args!` template byte sequence and verifies every literal run is
/// strictly ASCII (failing closed on any non-ASCII literal or custom non-ASCII fill character).
fn decode_fmt_template_is_ascii(bytes: &[u8]) -> bool {
    const FILL_MASK: u32 = 0x1f_ffff;
    const DEFAULT_FILL: u32 = ' ' as u32;
    const ALIGN_BITS: u32 = 0b11 << 29;
    const ALIGN_UNKNOWN: u32 = 3 << 29;
    const DEFAULT_FLAGS: u32 = DEFAULT_FILL | ALIGN_UNKNOWN;
    const UNSUPPORTED_FLAGS_MASK: u32 = (1 << 31) | (1 << 22) | (1 << 25) | (1 << 26);

    let mut cursor = 0usize;
    loop {
        let Some(&header) = bytes.get(cursor) else {
            return false;
        };
        cursor += 1;
        match header {
            0 => return cursor == bytes.len(),
            1..=0x7f => {
                let Some(end) = cursor
                    .checked_add(usize::from(header))
                    .filter(|e| *e <= bytes.len())
                else {
                    return false;
                };
                if !bytes[cursor..end].iter().all(|b| *b < 128) {
                    return false;
                }
                cursor = end;
            }
            0x80 => {
                let Some(raw) = bytes.get(cursor..cursor + 2) else {
                    return false;
                };
                let len = u16::from_le_bytes([raw[0], raw[1]]) as usize;
                cursor += 2;
                let Some(end) = cursor.checked_add(len).filter(|e| *e <= bytes.len()) else {
                    return false;
                };
                if !bytes[cursor..end].iter().all(|b| *b < 128) {
                    return false;
                }
                cursor = end;
            }
            0xc0 => {}
            0xc1..=0xff => {
                if header & 0x38 != 0 {
                    return false;
                }
                let flags = if header & 1 != 0 {
                    let Some(raw) = bytes.get(cursor..cursor + 4) else {
                        return false;
                    };
                    cursor += 4;
                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                } else {
                    DEFAULT_FLAGS
                };
                if header & 2 != 0 {
                    if (flags & (1 << 27)) == 0 || bytes.get(cursor..cursor + 2).is_none() {
                        return false;
                    }
                    cursor += 2;
                }
                if header & 4 != 0 {
                    if (flags & (1 << 28)) == 0 || bytes.get(cursor..cursor + 2).is_none() {
                        return false;
                    }
                    cursor += 2;
                }
                if (flags & FILL_MASK) != DEFAULT_FILL
                    || (flags & ALIGN_BITS) != ALIGN_UNKNOWN
                    || (flags & UNSUPPORTED_FLAGS_MASK) != 0
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn peel_single_const_wrapper_local(mut tree: &ConstTree) -> &ConstTree {
    for _ in 0..8 {
        match tree {
            ConstTree::Aggregate(elems) if elems.len() == 1 => tree = &elems[0],
            _ => break,
        }
    }
    tree
}

fn decode_odd_from_str_len_local(tree: &ConstTree) -> Option<usize> {
    let bits = match peel_single_const_wrapper_local(tree) {
        ConstTree::Address(a) => u128::from(*a),
        ConstTree::Scalar { bits, .. } => *bits,
        _ => return None,
    };
    if (bits & 1) != 1 {
        return None;
    }
    usize::try_from(bits >> 1).ok()
}

fn decode_from_str_template_is_ascii(tree: &ConstTree, len: usize, interns: &Interns) -> bool {
    let mut cur = tree;
    for _ in 0..8 {
        match cur {
            ConstTree::Reference(inner) => cur = inner,
            ConstTree::Aggregate(elems) if elems.len() == 1 => cur = &elems[0],
            _ => break,
        }
    }
    if len == 0 {
        return true;
    }
    match cur {
        ConstTree::ConstSlot { index, elements } => {
            let start = *index as usize;
            let Some(end) = start.checked_add(len) else {
                return false;
            };
            let Some(slice) = elements.get(start..end) else {
                return false;
            };
            let mut bytes = Vec::with_capacity(len);
            for elem in slice {
                let Some(b) = tree_bytes_local(elem, interns) else {
                    return false;
                };
                bytes.extend(b);
            }
            bytes.len() == len && bytes.iter().all(|b| *b < 128)
        }
        ConstTree::Scalar {
            bits,
            width: IntWidth::W8,
        } if len == 1 => u8::try_from(*bits).is_ok_and(|b| b < 128),
        ConstTree::Str(id) => interns
            .str(*id)
            .is_some_and(|s| s.len() == len && s.is_ascii()),
        ConstTree::Slice(elems) | ConstTree::Aggregate(elems) => {
            let mut bytes = Vec::with_capacity(len);
            for elem in elems {
                let Some(b) = tree_bytes_local(elem, interns) else {
                    return false;
                };
                bytes.extend(b);
            }
            bytes.len() == len && bytes.iter().all(|b| *b < 128)
        }
        _ => false,
    }
}

fn decode_single_lit_template_is_ascii(tree: &ConstTree, interns: &Interns) -> bool {
    let mut cur = tree;
    for _ in 0..8 {
        match cur {
            ConstTree::Reference(inner) => cur = inner,
            ConstTree::Aggregate(elems) if elems.len() == 1 => cur = &elems[0],
            _ => break,
        }
    }
    let bytes = match cur {
        ConstTree::ConstSlot { index, elements } => {
            let Some(tail) = elements.get(*index as usize..) else {
                return false;
            };
            let mut out = Vec::with_capacity(tail.len());
            for elem in tail {
                let Some(b) = tree_bytes_local(elem, interns) else {
                    return false;
                };
                out.extend(b);
            }
            out
        }
        other => match tree_bytes_local(other, interns) {
            Some(b) => b,
            None => return false,
        },
    };
    let Some(&header) = bytes.first() else {
        return false;
    };
    let (start, len) = match header {
        1..=0x7f => (1usize, usize::from(header)),
        0x80 => {
            let Some(raw) = bytes.get(1..3) else {
                return false;
            };
            (3usize, usize::from(u16::from_le_bytes([raw[0], raw[1]])))
        }
        _ => return false,
    };
    if len == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    bytes.get(end) == Some(&0) && bytes[start..end].iter().all(|b| *b < 128)
}

fn is_str_slice_or_array_ty(table: &TypeTable, ty: TypeId) -> bool {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. }) => is_shared_str_ref(table, *element),
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        }) => match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
            Some(TypeKind::Slice(element) | TypeKind::Array { element, .. }) => {
                is_shared_str_ref(table, *element)
            }
            _ => false,
        },
        _ => false,
    }
}

fn is_rc_str_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) {
        return false;
    }
    matches!(
        &desc.kind,
        crate::jir::types::TypeKind::Adt { args, .. }
            if args.first().is_some_and(|&arg| matches!(
                table.get(table.peeled(arg)).map(|d| &d.kind),
                Some(TypeKind::Str)
            ))
    )
}

fn classify_enum_str_spec(
    table: &TypeTable,
    variants: &[VariantDescriptor],
) -> Option<EnumStrSpec> {
    if variants.is_empty() || variants.len() > MAX_TRACKED_ENUM_VARIANTS {
        return None;
    }
    let mut per_variant = Vec::with_capacity(variants.len());
    for v in variants {
        let mut str_fields = Vec::new();
        for (fidx, field) in v.fields.iter().enumerate() {
            if table.is_zst(field.ty) {
                continue;
            }
            if is_shared_str_ref(table, field.ty) {
                str_fields.push(EnumStrField {
                    field: fidx as u32,
                    kind: EnumStrKind::SharedStr,
                });
            } else if is_owned_string_ty(table, field.ty) {
                str_fields.push(EnumStrField {
                    field: fidx as u32,
                    kind: EnumStrKind::OwnedString,
                });
            }
        }
        per_variant.push(str_fields);
    }
    EnumStrSpec::new(per_variant)
}

fn classify_value_type(
    table: &TypeTable,
    _interns: &Interns,
    ty: TypeId,
    carrier: Carrier,
) -> AsciiType {
    if carrier == Carrier::FmtKernel {
        return AsciiType::HostString;
    }
    if carrier != Carrier::Baseline {
        return AsciiType::Other;
    }
    if is_shared_str_ref(table, ty) {
        return AsciiType::SharedStr;
    }
    if is_owned_string_ty(table, ty) {
        return AsciiType::OwnedString;
    }
    if is_str_slice_or_array_ty(table, ty) {
        return AsciiType::StrSlice;
    }
    if is_rc_str_ty(table, ty) {
        return AsciiType::RcStr;
    }
    let peeled = table.peeled(ty);
    let variants = table.variants(peeled);
    if let Some(spec) = classify_enum_str_spec(table, variants) {
        return AsciiType::EnumStr(spec);
    }
    AsciiType::Other
}

fn is_ascii_str_const(interns: &Interns, tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Str(id) => interns.str(*id).is_some_and(|s| s.is_ascii()),
        ConstTree::Reference(inner) => matches!(
            inner.as_ref(),
            ConstTree::Str(id) if interns.str(*id).is_some_and(|s| s.is_ascii())
        ),
        _ => false,
    }
}

fn lookup_immutable_static<'a>(
    interns: &Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    link_name: StrId,
) -> Option<(&'a ConstTree, &'a Interns)> {
    let name = interns.str(link_name)?;
    let item = table.get(name)?;
    let (Some(Body::Static(sb)), Some(s_interns)) = (item.jir.body(), item.jir.interns()) else {
        return None;
    };
    if sb.mutable {
        return None;
    }
    Some((&sb.init, s_interns))
}

fn is_ascii_str_slice_tree(interns: &Interns, tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Slice(elems) | ConstTree::Aggregate(elems) => {
            elems.iter().all(|e| is_ascii_str_const(interns, e))
        }
        ConstTree::Reference(inner) => is_ascii_str_slice_tree(interns, inner),
        ConstTree::SliceAddress { length: 0, .. } => true,
        _ => false,
    }
}

fn is_immutable_ascii_static_str_slice(
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    link_name: StrId,
) -> bool {
    let Some((init, s_interns)) = lookup_immutable_static(interns, table, link_name) else {
        return false;
    };
    is_ascii_str_slice_tree(s_interns, init)
}

fn is_immutable_ascii_static_str_field<'a>(
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    link_name: StrId,
    path: impl IntoIterator<Item = &'a StaticStep>,
) -> bool {
    let Some((mut cur, s_interns)) = lookup_immutable_static(interns, table, link_name) else {
        return false;
    };
    for step in path {
        match (cur, step) {
            (ConstTree::Reference(inner), _) => {
                cur = inner;
                match (cur, step) {
                    (
                        ConstTree::Slice(elems) | ConstTree::Aggregate(elems),
                        StaticStep::Index(i),
                    ) => {
                        let Some(next) = elems.get(*i as usize) else {
                            return false;
                        };
                        cur = next;
                    }
                    _ => return false,
                }
            }
            (ConstTree::Slice(elems) | ConstTree::Aggregate(elems), StaticStep::Index(i)) => {
                let Some(next) = elems.get(*i as usize) else {
                    return false;
                };
                cur = next;
            }
            _ => return false,
        }
    }
    is_ascii_str_const(s_interns, cur)
}

fn is_ascii_str_slice_const(
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    tree: &ConstTree,
) -> bool {
    match tree {
        ConstTree::Slice(_)
        | ConstTree::Aggregate(_)
        | ConstTree::SliceAddress { length: 0, .. } => is_ascii_str_slice_tree(interns, tree),
        ConstTree::Reference(inner) => is_ascii_str_slice_const(interns, table, inner),
        ConstTree::Global {
            target: GlobalReference::Static(sref),
            offset: 0,
        } => is_immutable_ascii_static_str_slice(interns, table, sref.link_name),
        ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        } if path.is_empty() => {
            let Some((init, s_interns)) = lookup_immutable_static(interns, table, target.link_name)
            else {
                return false;
            };
            let elems = match init {
                ConstTree::Slice(e) | ConstTree::Aggregate(e) => e,
                ConstTree::Reference(inner) => match inner.as_ref() {
                    ConstTree::Slice(e) | ConstTree::Aggregate(e) => e,
                    _ => return false,
                },
                _ => return false,
            };
            let start_i = *start as usize;
            let Some(len_i) = usize::try_from(*length).ok() else {
                return false;
            };
            let Some(end_i) = start_i.checked_add(len_i) else {
                return false;
            };
            elems
                .get(start_i..end_i)
                .is_some_and(|slice| slice.iter().all(|e| is_ascii_str_const(s_interns, e)))
        }
        _ => false,
    }
}

fn is_ascii_const(
    _table: &TypeTable,
    interns: &Interns,
    item_table: &BTreeMap<JsName, LinkItem>,
    tree: &ConstTree,
    expected: &AsciiType,
) -> bool {
    match expected {
        AsciiType::SharedStr => is_ascii_str_const(interns, tree),
        AsciiType::StrSlice => is_ascii_str_slice_const(interns, item_table, tree),
        AsciiType::EnumStr(spec) => match tree {
            ConstTree::Variant { variant, fields } => {
                let Some(field_specs) = spec.variant_fields(variant.as_u32()) else {
                    return false;
                };
                field_specs.iter().all(|f| match f.kind {
                    EnumStrKind::SharedStr => fields
                        .get(f.field as usize)
                        .is_some_and(|fv| is_ascii_str_const(interns, fv)),
                    EnumStrKind::OwnedString => false,
                })
            }
            _ => false,
        },
        AsciiType::HostString | AsciiType::OwnedString | AsciiType::RcStr | AsciiType::Other => {
            false
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee, RTerm, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, ItemMap, LinkJir};
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor,
        VariantIdx,
    };
    use mires_object::jir::{CallerLocation, InlineHint, OriginId};
    use mires_object::object::Linkage;

    const STR_PRIM: TypeId = TypeId(1);
    const STR_REF: TypeId = TypeId(2);
    const STRING_TY: TypeId = TypeId(3);
    const BOOL_TY: TypeId = TypeId(4);
    const OPT_STR: TypeId = TypeId(5);
    const USIZE_TY: TypeId = TypeId(6);
    const NEVER_TY: TypeId = TypeId(7);
    const CORE_CRATE_ID: u64 = 77;

    fn desc(id: TypeId, kind: TypeKind) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(id),
        }
    }

    fn test_interns() -> (Interns, StrId, StrId, StrId, StrId) {
        let mut interns = Interns::new();
        let ascii_str = interns.intern_str("ascii");
        let non_ascii_str = interns.intern_str("é😀");
        let none_str = interns.intern_str("None");
        let some_str = interns.intern_str("Some");
        let callee_link = interns.intern_str("callee");
        let helper_link = interns.intern_str("helper");

        interns.types.insert(desc(STR_PRIM, TypeKind::Str));
        interns.types.insert(desc(
            STR_REF,
            TypeKind::Reference {
                pointee: STR_PRIM,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            STRING_TY,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
        ));
        interns.types.insert(desc(BOOL_TY, TypeKind::Bool));
        interns.types.insert(desc(
            USIZE_TY,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
        ));
        interns.types.insert(desc(NEVER_TY, TypeKind::Never));
        interns.types.insert(desc(
            OPT_STR,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_str,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_str,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: STR_REF,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        ));
        (interns, ascii_str, non_ascii_str, callee_link, helper_link)
    }

    fn item_id(hash: u64) -> ItemId {
        item_id_in(1, hash)
    }

    fn item_id_in(crate_id: u64, hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: hash,
            },
            instantiation: hash as u128,
        }
    }

    fn sig(args: Vec<TypeId>, result: TypeId, caller_location: bool) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16 + u16::from(caller_location),
                spread: None,
                caller_location,
                inline: InlineHint::None,
            },
            arguments: args,
            result,
        }
    }

    fn link_item(name: &str, linkage: Linkage, debug_path: &str) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: debug_path.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::default(),
        }
    }

    fn run(
        funcs: &BTreeMap<JsName, Func>,
        table: &BTreeMap<JsName, LinkItem>,
        interns: &Interns,
        roots: &BTreeSet<JsName>,
    ) -> AsciiFacts {
        let refs: BTreeMap<JsName, &Func> = funcs.iter().map(|(k, v)| (k.clone(), v)).collect();
        let defined: BTreeSet<JsName> = table.keys().cloned().collect();
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let repr = ReprOutcome::default();
        let abi = AbiPlan::default();
        let input = AsciiInput {
            funcs: &refs,
            table,
            repr: &repr,
            abi: &abi,
            roots,
            defined: &defined,
            live: &live,
        };
        compute_with_interns(&input, |_| Some(interns))
    }

    #[test]
    fn sound_across_callers_loops_exports_cycles_and_preserve_ops() {
        let (mut interns, ascii_id, wide_id, callee_link, helper_link) = test_interns();
        let cycle_str = interns.intern_str("cycle");
        let mixed_str = interns.intern_str("mixed");
        let exported_str = interns.intern_str("exported");
        let o = OriginId(0);

        // `callee(p: &str) -> &str`: called only with ASCII, trims & returns &str -> KnownAscii.
        let mut callee_b = FuncBuilder::new(item_id(1), sig(vec![STR_REF], STR_REF, false));
        let p = callee_b.param(STR_REF, o);
        let trimmed = callee_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(99),
                    link_name: helper_link,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrTrim),
            },
            STR_REF,
            o,
        );
        callee_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(trimmed)));
        let callee_func = callee_b.finish();

        // `mixed(p: &str) -> &str`: called once with "ascii" and once with "é😀" -> MUST NOT be KnownAscii.
        let mut mixed_b = FuncBuilder::new(item_id(2), sig(vec![STR_REF], STR_REF, false));
        let mp = mixed_b.param(STR_REF, o);
        mixed_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mp)));
        let mixed_func = mixed_b.finish();

        // `cycle() -> &str`: pure cycle calling itself -> ungrounded, MUST NOT be KnownAscii.
        let mut cycle_b = FuncBuilder::new(item_id(3), sig(vec![], STR_REF, false));
        let cy_res = cycle_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: cycle_str,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        cycle_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cy_res)));
        let cycle_func = cycle_b.finish();

        // `exported(p: &str)`: exported root -> param MUST stay MaybeNonAscii even if internal caller passes ASCII.
        let mut exp_b = FuncBuilder::new(item_id(4), sig(vec![STR_REF], STR_REF, false));
        let ep = exp_b.param(STR_REF, o);
        exp_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ep)));
        let exp_func = exp_b.finish();

        // `caller()`: tests literals, IntToString(HostString), StringAsStr, StrStripPrefix + Field unwrap,
        // loop block param with non-ASCII back-edge.
        let mut caller_b = FuncBuilder::new(item_id(5), sig(vec![], STR_REF, false));
        let lit_ascii = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(ascii_id)),
            STR_REF,
            o,
        );
        let lit_wide = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(wide_id)),
            STR_REF,
            o,
        );
        let slice_idx_arg = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE_TY,
            o,
        );
        caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id_in(CORE_CRATE_ID, 200),
                    link_name: helper_link,
                },
                args: vec![lit_ascii, slice_idx_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrIndex),
            },
            STR_REF,
            o,
        );
        // Test `String::as_str`: Baseline (`other_str`) and mutated `HostString` stay MaybeNonAscii;
        // immutable whole-value borrow of `IntToString` (`HostString`) preserves KnownAscii.
        let mut other_str_b = FuncBuilder::new(item_id(11), sig(vec![], STR_REF, false));
        let base_str = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(90),
                    link_name: helper_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::IntToString),
            },
            STRING_TY,
            o,
        );
        let base_borrow = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(base_str),
                path: Vec::new(),
                mutable: false,
            },
            STRING_TY,
            o,
        );
        let base_as_str = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(91),
                    link_name: helper_link,
                },
                args: vec![base_borrow],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
            },
            STR_REF,
            o,
        );
        let host_mutated = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(90),
                    link_name: helper_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::IntToString),
            },
            STRING_TY,
            o,
        );
        other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(host_mutated),
                path: Vec::new(),
                mutable: true,
            },
            STRING_TY,
            o,
        );
        let host_mut_borrow = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(host_mutated),
                path: Vec::new(),
                mutable: false,
            },
            STRING_TY,
            o,
        );
        let host_mut_as_str = other_str_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(91),
                    link_name: helper_link,
                },
                args: vec![host_mut_borrow],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
            },
            STR_REF,
            o,
        );
        other_str_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(base_as_str)));
        let mut string_cases_func = other_str_b.finish();
        string_cases_func.values[host_mutated].carrier = Carrier::FmtKernel;

        let int_str = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(90),
                    link_name: helper_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::IntToString),
            },
            STRING_TY,
            o,
        );
        let int_str_ref = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(int_str),
                path: Vec::new(),
                mutable: false,
            },
            STRING_TY,
            o,
        );
        let as_str = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(91),
                    link_name: helper_link,
                },
                args: vec![int_str_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
            },
            STR_REF,
            o,
        );
        let opt_strip = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(92),
                    link_name: helper_link,
                },
                args: vec![lit_ascii, lit_wide],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrStripPrefix),
            },
            OPT_STR,
            o,
        );
        let unwrapped = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: opt_strip,
                variant: Some(1),
                field: 0,
            },
            STR_REF,
            o,
        );
        let call_callee = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: callee_link,
                },
                args: vec![unwrapped],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: mixed_str,
                },
                args: vec![lit_ascii],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: mixed_str,
                },
                args: vec![lit_wide],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(4),
                    link_name: exported_str,
                },
                args: vec![lit_ascii],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        let loop_b = caller_b.block();
        let loop_phi = caller_b.block_param(loop_b, STR_REF, o);
        caller_b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(loop_b, vec![lit_ascii])),
        );
        // Back-edge feeds `lit_wide` into `loop_phi` -> `loop_phi` MUST NOT be KnownAscii.
        let cond = caller_b.op(
            loop_b,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            o,
        );
        caller_b.terminate(
            loop_b,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(0, BlockTarget::new(loop_b, vec![lit_wide]))],
                default: BlockTarget::new(loop_b, vec![loop_phi]),
            },
        );
        let mut caller_func = caller_b.finish();
        caller_func.values[int_str].carrier = Carrier::FmtKernel;

        let fail_path = interns.intern_str("str::slice_error_fail");

        // Also test live `core::str::slice_error_fail` detection.
        let mut fail_b = FuncBuilder::new(
            item_id_in(CORE_CRATE_ID, 10),
            sig(vec![STR_REF, USIZE_TY, USIZE_TY], NEVER_TY, true),
        );
        let _ = (
            fail_b.param(STR_REF, o),
            fail_b.param(USIZE_TY, o),
            fail_b.param(USIZE_TY, o),
            fail_b.param(USIZE_TY, o),
        );
        fail_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        let fail_func = fail_b.finish();

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("callee".to_owned()), callee_func);
        funcs.insert(JsName::new("mixed".to_owned()), mixed_func);
        funcs.insert(JsName::new("cycle".to_owned()), cycle_func);
        funcs.insert(JsName::new("exported".to_owned()), exp_func);
        funcs.insert(JsName::new("caller".to_owned()), caller_func);
        funcs.insert(JsName::new("string_cases".to_owned()), string_cases_func);
        funcs.insert(
            JsName::new("core$str$slice_error_fail$h123".to_owned()),
            fail_func,
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("callee".to_owned()),
            link_item("callee", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("mixed".to_owned()),
            link_item("mixed", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("cycle".to_owned()),
            link_item("cycle", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("exported".to_owned()),
            link_item("exported", Linkage::exported("exported".into()), ""),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("string_cases".to_owned()),
            link_item("string_cases", Linkage::internal(), ""),
        );
        let mut fail_item = link_item(
            "core$str$slice_error_fail$h123",
            Linkage::internal(),
            "str::slice_error_fail",
        );
        fail_item.crate_name = "core".to_owned();
        let fail_body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: item_id_in(CORE_CRATE_ID, 200),
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                signature: sig(vec![STR_REF, USIZE_TY, USIZE_TY], NEVER_TY, true),
            });
        fail_item.jir = mires_object::item::LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                JsName::from("core$str$slice_error_fail$h123"),
                Some(fail_body.item()),
            ),
            fail_body,
            mires_object::jir::OriginTable::empty(fail_path),
            std::sync::Arc::new(interns.clone()),
        );
        table.insert(
            JsName::new("core$str$slice_error_fail$h123".to_owned()),
            fail_item,
        );
        let roots = BTreeSet::from([
            JsName::new("caller".to_owned()),
            JsName::new("string_cases".to_owned()),
        ]);
        let facts = run(&funcs, &table, &interns, &roots);

        let caller_facts = facts.for_item(&JsName::new("caller".to_owned()));
        assert!(caller_facts.is_known_ascii(lit_ascii));
        assert!(!caller_facts.is_known_ascii(lit_wide));
        assert!(caller_facts.is_known_ascii(int_str));
        assert!(caller_facts.is_known_ascii(as_str)); // immutable HostString borrow preserves KnownAscii
        let sc_facts = facts.for_item(&JsName::new("string_cases".to_owned()));
        assert!(!sc_facts.is_known_ascii(base_as_str)); // Baseline String::as_str stays MaybeNonAscii
        assert!(!sc_facts.is_known_ascii(host_mut_as_str)); // mut-borrowed HostString stays MaybeNonAscii
        assert!(!caller_facts.is_known_ascii(opt_strip)); // Option<&str> is not scalar &str
        assert!(caller_facts.is_known_ascii(unwrapped));
        assert!(caller_facts.is_known_ascii(call_callee));
        assert!(!caller_facts.is_known_ascii(loop_phi)); // non-ASCII back-edge poisons loop param

        let callee_facts = facts.for_item(&JsName::new("callee".to_owned()));
        assert!(callee_facts.is_known_ascii(p));
        assert!(callee_facts.is_known_ascii(trimmed));

        let mixed_facts = facts.for_item(&JsName::new("mixed".to_owned()));
        assert!(!mixed_facts.is_known_ascii(mp));

        let cycle_facts = facts.for_item(&JsName::new("cycle".to_owned()));
        assert!(!cycle_facts.is_known_ascii(cy_res));

        let exp_facts = facts.for_item(&JsName::new("exported".to_owned()));
        assert!(!exp_facts.is_known_ascii(ep));

        assert_eq!(
            facts.slice_error_fail,
            Some(JsName::new("core$str$slice_error_fail$h123".to_owned()))
        );
    }

    #[test]
    fn slice_error_fail_rejects_lexical_and_crate_name_spoofs() {
        let (mut interns, ascii_id, _, _, helper_link) = test_interns();
        let fail_path = interns.intern_str("str::slice_error_fail");
        let core_fail_path = interns.intern_str("core::str::slice_error_fail");
        let o = OriginId(0);

        let mut caller_b = FuncBuilder::new(item_id(5), sig(vec![], STR_REF, false));
        let lit = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(ascii_id)),
            STR_REF,
            o,
        );
        let idx = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE_TY,
            o,
        );
        caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id_in(CORE_CRATE_ID, 200),
                    link_name: helper_link,
                },
                args: vec![lit, idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrIndex),
            },
            STR_REF,
            o,
        );
        caller_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(lit)));
        let caller_func = caller_b.finish();

        let make_fail_fn = |crate_id, hash, ret_ty| {
            let mut b = FuncBuilder::new(
                item_id_in(crate_id, hash),
                sig(vec![STR_REF, USIZE_TY, USIZE_TY], ret_ty, true),
            );
            let _ = (
                b.param(STR_REF, o),
                b.param(USIZE_TY, o),
                b.param(USIZE_TY, o),
                b.param(USIZE_TY, o),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            b.finish()
        };
        let make_fail_item = |name: &str, crate_name: &str, debug_path: &str, path_id| {
            let mut item = link_item(name, Linkage::internal(), debug_path);
            item.crate_name = crate_name.to_owned();
            let body =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: item_id_in(CORE_CRATE_ID, 200),
                    locals: mires_object::index_vec::IndexVec::new(),
                    blocks: mires_object::index_vec::IndexVec::new(),
                    semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                    signature: sig(vec![STR_REF, USIZE_TY, USIZE_TY], NEVER_TY, true),
                });
            item.jir = mires_object::item::LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                ),
                body,
                mires_object::jir::OriginTable::empty(path_id),
                std::sync::Arc::new(interns.clone()),
            );
            item
        };

        let lex_spoof_name = JsName::new("aaa_audit$str$slice_error_fail$h1".to_owned());
        let crate_spoof_name = JsName::new("core$str$slice_error_fail$h0_spoof".to_owned());
        let real_name = JsName::new("core$str$slice_error_fail$h999".to_owned());

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("caller".to_owned()), caller_func);
        // Lexical spoof sorting before `core`.
        funcs.insert(lex_spoof_name.clone(), make_fail_fn(2, 1, STR_REF));
        // `--crate-name core` spoof matching `Never`, 4 params, `#[track_caller]`, `"core"` path.
        funcs.insert(crate_spoof_name.clone(), make_fail_fn(3, 2, NEVER_TY));

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", Linkage::exported("caller".into()), "caller"),
        );
        table.insert(
            lex_spoof_name.clone(),
            make_fail_item(
                lex_spoof_name.as_str(),
                "aaa_audit",
                "str::slice_error_fail",
                fail_path,
            ),
        );
        table.insert(
            crate_spoof_name.clone(),
            make_fail_item(
                crate_spoof_name.as_str(),
                "core",
                "core::str::slice_error_fail",
                core_fail_path,
            ),
        );

        let roots = BTreeSet::from([JsName::new("caller".to_owned())]);
        // Without the authentic `core` item, both spoofs must be rejected.
        assert_eq!(run(&funcs, &table, &interns, &roots).slice_error_fail, None);

        // With the authentic `core` item present, it wins over both lexicographically earlier spoofs.
        funcs.insert(real_name.clone(), make_fail_fn(CORE_CRATE_ID, 3, NEVER_TY));
        table.insert(
            real_name.clone(),
            make_fail_item(
                real_name.as_str(),
                "core",
                "str::slice_error_fail",
                fail_path,
            ),
        );
        assert_eq!(
            run(&funcs, &table, &interns, &roots).slice_error_fail,
            Some(real_name)
        );

        // Non-unique authentic `core` candidates must fall back to `None`.
        let dup_name = JsName::new("core$str$slice_error_fail$h999b".to_owned());
        funcs.insert(dup_name.clone(), make_fail_fn(CORE_CRATE_ID, 4, NEVER_TY));
        table.insert(
            dup_name.clone(),
            make_fail_item(
                dup_name.as_str(),
                "core",
                "str::slice_error_fail",
                fail_path,
            ),
        );
        assert_eq!(run(&funcs, &table, &interns, &roots).slice_error_fail, None);
    }

    #[test]
    fn owned_string_cells_result_enums_and_core_slice_auth() {
        let (mut interns, ascii_id, wide_id, _, helper_link) = test_interns();
        let o = OriginId(0);
        let native_str_ty = TypeId(20);
        let ref_native_str_ty = TypeId(21);
        let mut_ref_native_str_ty = TypeId(22);
        let res_str_ty = TypeId(23);
        let char_ty = TypeId(24);
        let u8_ty = TypeId(25);
        let slice_u8_ty = TypeId(26);
        let ref_slice_u8_ty = TypeId(27);
        let mut_slice_u8_ty = TypeId(28);
        let unit_ty = TypeId(29);

        let ns_desc = desc(
            native_str_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
        );
        interns.types.insert(ns_desc);
        interns.types.insert(desc(
            ref_native_str_ty,
            TypeKind::Reference {
                pointee: native_str_ty,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            mut_ref_native_str_ty,
            TypeKind::Reference {
                pointee: native_str_ty,
                mutable: true,
            },
        ));
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        interns.types.insert(desc(
            res_str_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 23,
                },
                args: vec![native_str_ty, STR_REF],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: ok_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: native_str_ty,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: err_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: STR_REF,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        ));
        interns.types.insert(desc(char_ty, TypeKind::Char));
        let mut u8_desc = desc(
            u8_ty,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
        );
        u8_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
        interns.types.insert(u8_desc);
        interns
            .types
            .insert(desc(slice_u8_ty, TypeKind::Slice(u8_ty)));
        interns.types.insert(desc(
            ref_slice_u8_ty,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            mut_slice_u8_ty,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: true,
            },
        ));
        let mut unit_desc = desc(unit_ty, TypeKind::Tuple(Vec::new()));
        unit_desc.layout = LayoutFacts::zst();
        interns.types.insert(unit_desc);

        let build_link = interns.intern_str("build_ascii");
        let build_bad_link = interns.intern_str("build_bad");
        let rev_path = interns.intern_str("slice::<impl [T]>::reverse");
        let sw_path = interns.intern_str("slice::<impl [T]>::starts_with");

        // `build_ascii() -> Result<String, &str>`: creates String cell, pushes '-', pushes `(48 + (b & 7)) as char`,
        // pushes `"ascii"`, returns `Ok(load(cell))`.
        let mut b = FuncBuilder::new(item_id(50), sig(vec![u8_ty], res_str_ty, false));
        let byte_p = b.param(u8_ty, o);
        let cell = b.cell(native_str_ty, false, o);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), o);
        let init = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(200),
                    link_name: helper_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
            },
            native_str_ty,
            o,
        );
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: init }, o);
        let mref1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_native_str_ty,
            o,
        );
        let ch_dash = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(b'-'),
                width: IntWidth::W32,
            }),
            char_ty,
            o,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(201),
                    link_name: helper_link,
                },
                args: vec![mref1, ch_dash],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPush),
            },
            o,
        );
        let mask7 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W8,
            }),
            u8_ty,
            o,
        );
        let masked = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: byte_p,
                r: mask7,
                ty: u8_ty,
            },
            u8_ty,
            o,
        );
        let zero_b = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(b'0'),
                width: IntWidth::W8,
            }),
            u8_ty,
            o,
        );
        let digit_b = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: zero_b,
                r: masked,
                ty: u8_ty,
            },
            u8_ty,
            o,
        );
        let digit_ch = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: digit_b,
                from: u8_ty,
                to: char_ty,
            },
            char_ty,
            o,
        );
        let mref2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_native_str_ty,
            o,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(201),
                    link_name: helper_link,
                },
                args: vec![mref2, digit_ch],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPush),
            },
            o,
        );
        let lit_ascii = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(ascii_id)),
            STR_REF,
            o,
        );
        let mref3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_native_str_ty,
            o,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(202),
                    link_name: helper_link,
                },
                args: vec![mref3, lit_ascii],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
            },
            o,
        );
        let loaded = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), native_str_ty, o);
        let ok_res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: res_str_ty,
                variant: 0,
                active_field: None,
                fields: vec![loaded],
            },
            res_str_ty,
            o,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok_res)));
        let build_ascii_func = b.finish();

        // `build_bad()`: pushes a non-ASCII `"é😀"` -> MUST NOT be KnownAscii.
        let mut bb = FuncBuilder::new(item_id(51), sig(vec![], res_str_ty, false));
        let bcell = bb.cell(native_str_ty, false, o);
        let binit = bb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(200),
                    link_name: helper_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
            },
            native_str_ty,
            o,
        );
        bb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: bcell,
                v: binit,
            },
            o,
        );
        let bmref = bb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(bcell),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_native_str_ty,
            o,
        );
        let lit_wide = bb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(wide_id)),
            STR_REF,
            o,
        );
        bb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(202),
                    link_name: helper_link,
                },
                args: vec![bmref, lit_wide],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
            },
            o,
        );
        let bloaded = bb.op(
            FuncBuilder::ENTRY,
            OpKind::CellLoad(bcell),
            native_str_ty,
            o,
        );
        let bok = bb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: res_str_ty,
                variant: 0,
                active_field: None,
                fields: vec![bloaded],
            },
            res_str_ty,
            o,
        );
        bb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bok)));
        let build_bad_func = bb.finish();

        // `caller()`: unwraps `build_ascii` + `NativeStrAsStr` (KnownAscii!) vs `build_bad` (NOT KnownAscii!).
        let mut cb = FuncBuilder::new(item_id(52), sig(vec![u8_ty], STR_REF, false));
        let cp = cb.param(u8_ty, o);
        // Anchor real `core` crate ID via an authenticated `StrLen` call.
        let clit = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(ascii_id)),
            STR_REF,
            o,
        );
        cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id_in(CORE_CRATE_ID, 300),
                    link_name: helper_link,
                },
                args: vec![clit],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrLen),
            },
            USIZE_TY,
            o,
        );
        let good_res = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(50),
                    link_name: build_link,
                },
                args: vec![cp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            res_str_ty,
            o,
        );
        let good_str_obj = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: good_res,
                variant: Some(0),
                field: 0,
            },
            native_str_ty,
            o,
        );
        let good_ref = cb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(good_str_obj),
                path: Vec::new(),
                mutable: false,
            },
            ref_native_str_ty,
            o,
        );
        let good_as_str = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(203),
                    link_name: helper_link,
                },
                args: vec![good_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            STR_REF,
            o,
        );
        let bad_res = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(51),
                    link_name: build_bad_link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            res_str_ty,
            o,
        );
        let bad_str_obj = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: bad_res,
                variant: Some(0),
                field: 0,
            },
            native_str_ty,
            o,
        );
        let bad_ref = cb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(bad_str_obj),
                path: Vec::new(),
                mutable: false,
            },
            ref_native_str_ty,
            o,
        );
        let bad_as_str = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(203),
                    link_name: helper_link,
                },
                args: vec![bad_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            STR_REF,
            o,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(good_as_str)));
        let caller_func = cb.finish();

        // Authenticated core::slice::reverse + starts_with, plus a spoofed crate's reverse.
        let real_rev_id = item_id_in(CORE_CRATE_ID, 401);
        let mut rev_b = FuncBuilder::new(real_rev_id, sig(vec![mut_slice_u8_ty], unit_ty, false));
        let _ = rev_b.param(mut_slice_u8_ty, o);
        rev_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let real_rev_func = rev_b.finish();

        let spoof_rev_id = item_id_in(999, 402);
        let mut srev_b = FuncBuilder::new(spoof_rev_id, sig(vec![mut_slice_u8_ty], unit_ty, false));
        let _ = srev_b.param(mut_slice_u8_ty, o);
        srev_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let spoof_rev_func = srev_b.finish();

        let real_sw_id = item_id_in(CORE_CRATE_ID, 403);
        let mut sw_b = FuncBuilder::new(
            real_sw_id,
            sig(vec![ref_slice_u8_ty, ref_slice_u8_ty], BOOL_TY, false),
        );
        let _ = (
            sw_b.param(ref_slice_u8_ty, o),
            sw_b.param(ref_slice_u8_ty, o),
        );
        let f_const = sw_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            o,
        );
        sw_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(f_const)));
        let real_sw_func = sw_b.finish();

        let mk_core_item = |name: &str, crate_name: &str, dp: &str, path_id| {
            let mut item = link_item(name, Linkage::internal(), dp);
            item.crate_name = crate_name.to_owned();
            let body =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: item_id_in(CORE_CRATE_ID, 200),
                    locals: mires_object::index_vec::IndexVec::new(),
                    blocks: mires_object::index_vec::IndexVec::new(),
                    semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                    signature: sig(vec![], NEVER_TY, false),
                });
            item.jir = mires_object::item::LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                ),
                body,
                mires_object::jir::OriginTable::empty(path_id),
                std::sync::Arc::new(interns.clone()),
            );
            item
        };

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("build_ascii".to_owned()), build_ascii_func);
        funcs.insert(JsName::new("build_bad".to_owned()), build_bad_func);
        funcs.insert(JsName::new("caller".to_owned()), caller_func);
        funcs.insert(
            JsName::new("core$slice$impl_0$reverse$h1".to_owned()),
            real_rev_func,
        );
        funcs.insert(
            JsName::new("core$slice$impl_0$reverse$h_spoof".to_owned()),
            spoof_rev_func,
        );
        funcs.insert(
            JsName::new("core$slice$impl_0$starts_with$h1".to_owned()),
            real_sw_func,
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("build_ascii".to_owned()),
            link_item("build_ascii", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("build_bad".to_owned()),
            link_item("build_bad", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", Linkage::exported("caller".into()), ""),
        );
        table.insert(
            JsName::new("core$slice$impl_0$reverse$h1".to_owned()),
            mk_core_item(
                "core$slice$impl_0$reverse$h1",
                "core",
                "slice::<impl [T]>::reverse",
                rev_path,
            ),
        );
        table.insert(
            JsName::new("core$slice$impl_0$reverse$h_spoof".to_owned()),
            mk_core_item(
                "core$slice$impl_0$reverse$h_spoof",
                "core",
                "slice::<impl [T]>::reverse",
                rev_path,
            ),
        );
        table.insert(
            JsName::new("core$slice$impl_0$starts_with$h1".to_owned()),
            mk_core_item(
                "core$slice$impl_0$starts_with$h1",
                "core",
                "slice::<impl [T]>::starts_with",
                sw_path,
            ),
        );

        let roots = BTreeSet::from([JsName::new("caller".to_owned())]);
        let facts = run(&funcs, &table, &interns, &roots);
        let cf = facts.for_item(&JsName::new("caller".to_owned()));
        assert!(cf.is_known_ascii(good_as_str));
        assert!(!cf.is_known_ascii(bad_as_str));
        assert!(!cf.is_known_ascii(good_str_obj)); // OwnedString never directly published
        assert!(cf.is_slice_reverse(real_rev_id));
        assert!(!cf.is_slice_reverse(spoof_rev_id));
        assert!(cf.is_slice_starts_with(real_sw_id));
    }

    #[test]
    fn block_and_entry_param_owned_strings_respect_push_str_mutations() {
        let (mut interns, ..) = test_interns();
        let native_str_ty = TypeId(40);
        let ref_native_str_ty = TypeId(41);
        let mut_ref_native_str_ty = TypeId(42);
        let ns_desc = desc(
            native_str_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 40,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
        );
        interns.types.insert(ns_desc);
        interns.types.insert(desc(
            ref_native_str_ty,
            TypeKind::Reference {
                pointee: native_str_ty,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            mut_ref_native_str_ty,
            TypeKind::Reference {
                pointee: native_str_ty,
                mutable: true,
            },
        ));

        let ascii_id = interns.intern_str("char_indices");
        let ascii_suffix_id = interns.intern_str("_ok");
        let utf8_id = interns.intern_str("é");
        let helper_link = interns.intern_str("helper");
        let callee_link = interns.intern_str("mutate_param");
        let o = OriginId(0);

        // Case 1 & 2: single-predecessor block-param `OwnedString` (post-`prune_invoke` `Goto`
        // shape) mutated via `NativeStrPushStr`: ASCII append stays proven, non-ASCII append must
        // NOT be proven ASCII.
        let build_block_param_fn = |id_num: u64, append_id: StrId| {
            let mut b = FuncBuilder::new(item_id(id_num), sig(Vec::new(), STR_REF, false));
            let init_lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(ascii_id)),
                STR_REF,
                o,
            );
            let s0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(300),
                        link_name: helper_link,
                    },
                    args: vec![init_lit],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                native_str_ty,
                o,
            );
            let b1 = b.block();
            let s_param = b.block_param(b1, native_str_ty, o);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(b1, vec![s0])),
            );

            let mref = b.op(
                b1,
                OpKind::BorrowView {
                    root: Root::Value(s_param),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_ref_native_str_ty,
                o,
            );
            let suffix = b.op(b1, OpKind::Const(ConstTree::Str(append_id)), STR_REF, o);
            b.effect(
                b1,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(301),
                        link_name: helper_link,
                    },
                    args: vec![mref, suffix],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
                },
                o,
            );
            let sref = b.op(
                b1,
                OpKind::BorrowView {
                    root: Root::Value(s_param),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_native_str_ty,
                o,
            );
            let as_str = b.op(
                b1,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(302),
                        link_name: helper_link,
                    },
                    args: vec![sref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                STR_REF,
                o,
            );
            b.terminate(b1, RTerm::Return(Some(as_str)));
            (b.finish(), as_str)
        };

        let (good_bp_func, good_bp_ret) = build_block_param_fn(70, ascii_suffix_id);
        let (bad_bp_func, bad_bp_ret) = build_block_param_fn(71, utf8_id);

        // Case 3: private callee receives ASCII `OwnedString` entry parameter, appends non-ASCII
        // via `NativeStrPushStr`, and returns it as `&str` — must NOT be proven ASCII.
        let mut callee_b = FuncBuilder::new(item_id(72), sig(vec![native_str_ty], STR_REF, false));
        let p_str = callee_b.param(native_str_ty, o);
        let p_mref = callee_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_str),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_native_str_ty,
            o,
        );
        let p_utf8 = callee_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(utf8_id)),
            STR_REF,
            o,
        );
        callee_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(301),
                    link_name: helper_link,
                },
                args: vec![p_mref, p_utf8],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
            },
            o,
        );
        let p_sref = callee_b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_str),
                path: Vec::new(),
                mutable: false,
            },
            ref_native_str_ty,
            o,
        );
        let callee_ret = callee_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(302),
                    link_name: helper_link,
                },
                args: vec![p_sref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            STR_REF,
            o,
        );
        callee_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(callee_ret)));
        let callee_func = callee_b.finish();

        let mut caller_b = FuncBuilder::new(item_id(73), sig(Vec::new(), STR_REF, false));
        let init_lit = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(ascii_id)),
            STR_REF,
            o,
        );
        let owned = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(300),
                    link_name: helper_link,
                },
                args: vec![init_lit],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
            },
            native_str_ty,
            o,
        );
        let called = caller_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(72),
                    link_name: callee_link,
                },
                args: vec![owned],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STR_REF,
            o,
        );
        caller_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(called)));
        let caller_func = caller_b.finish();

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("good_bp".to_owned()), good_bp_func);
        funcs.insert(JsName::new("bad_bp".to_owned()), bad_bp_func);
        funcs.insert(JsName::new("mutate_param".to_owned()), callee_func);
        funcs.insert(JsName::new("caller".to_owned()), caller_func);

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("good_bp".to_owned()),
            link_item("good_bp", Linkage::exported("good_bp".into()), ""),
        );
        table.insert(
            JsName::new("bad_bp".to_owned()),
            link_item("bad_bp", Linkage::exported("bad_bp".into()), ""),
        );
        table.insert(
            JsName::new("mutate_param".to_owned()),
            link_item("mutate_param", Linkage::internal(), ""),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            link_item("caller", Linkage::exported("caller".into()), ""),
        );

        let roots = BTreeSet::from([
            JsName::new("good_bp".to_owned()),
            JsName::new("bad_bp".to_owned()),
            JsName::new("caller".to_owned()),
        ]);
        let facts = run(&funcs, &table, &interns, &roots);
        assert!(facts
            .for_item(&JsName::new("good_bp".to_owned()))
            .is_known_ascii(good_bp_ret));
        assert!(!facts
            .for_item(&JsName::new("bad_bp".to_owned()))
            .is_known_ascii(bad_bp_ret));
        assert!(!facts
            .for_item(&JsName::new("mutate_param".to_owned()))
            .is_known_ascii(callee_ret));
        assert!(!facts
            .for_item(&JsName::new("caller".to_owned()))
            .is_known_ascii(called));
    }

    struct FmtContainerFixture {
        interns: Interns,
        ascii_id: StrId,
        non_ascii_id: StrId,
        helper_link: StrId,
        u32_ty: TypeId,
        ref_u32_ty: TypeId,
        tpl_ty: TypeId,
        fmt_arg_ty: TypeId,
        fmt_args_ty: TypeId,
        native_str_ty: TypeId,
        ref_native_str_ty: TypeId,
        multi_enum_ty: TypeId,
        str_arr_ty: TypeId,
        rc_str_ty: TypeId,
        ref_rc_str_ty: TypeId,
    }

    fn fmt_and_container_test_fixture() -> FmtContainerFixture {
        let (mut interns, ascii_id, non_ascii_id, _, helper_link) = test_interns();
        let (u32_ty, ref_u32_ty, ref_str_ref_ty, tpl_ty, fmt_arg_ty, fmt_args_ty) = (
            TypeId(40),
            TypeId(41),
            TypeId(42),
            TypeId(43),
            TypeId(44),
            TypeId(45),
        );
        let (native_str_ty, ref_native_str_ty, multi_enum_ty, str_arr_ty, rc_str_ty, ref_rc_str_ty) = (
            TypeId(46),
            TypeId(47),
            TypeId(48),
            TypeId(49),
            TypeId(50),
            TypeId(51),
        );
        let v0 = interns.intern_str("Empty");
        let v1 = interns.intern_str("One");
        let v2 = interns.intern_str("Pair");
        let s_string_name = interns.intern_str("String");
        let s_rc_name = interns.intern_str("Rc");

        interns.types.insert(desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
        ));
        interns.types.insert(desc(
            ref_u32_ty,
            TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            ref_str_ref_ty,
            TypeKind::Reference {
                pointee: STR_REF,
                mutable: false,
            },
        ));
        interns.types.insert(desc(tpl_ty, TypeKind::Opaque));
        interns.types.insert(desc(fmt_arg_ty, TypeKind::Opaque));
        interns.types.insert(desc(fmt_args_ty, TypeKind::Opaque));
        interns.types.insert(desc(
            native_str_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 46,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
        ));
        interns.types.insert(desc(
            ref_native_str_ty,
            TypeKind::Reference {
                pointee: native_str_ty,
                mutable: false,
            },
        ));
        interns.types.insert(desc(
            multi_enum_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 48,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v0,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: STR_REF,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: v2,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: u32_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Index(1),
                                    ty: STR_REF,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Index(2),
                                    ty: STR_REF,
                                    offset: 12,
                                },
                            ]),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        ));
        interns.types.insert(desc(
            str_arr_ty,
            TypeKind::Array {
                element: STR_REF,
                length: 2,
            },
        ));
        interns.types.insert(desc(
            rc_str_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![STR_PRIM],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
        ));
        interns.types.insert(desc(
            ref_rc_str_ty,
            TypeKind::Reference {
                pointee: rc_str_ty,
                mutable: false,
            },
        ));
        FmtContainerFixture {
            interns,
            ascii_id,
            non_ascii_id,
            helper_link,
            u32_ty,
            ref_u32_ty,
            tpl_ty,
            fmt_arg_ty,
            fmt_args_ty,
            native_str_ty,
            ref_native_str_ty,
            multi_enum_ty,
            str_arr_ty,
            rc_str_ty,
            ref_rc_str_ty,
        }
    }

    #[test]
    fn fmt_kernel_propagates_ascii_and_fails_closed_on_utf8_template() {
        let fx = fmt_and_container_test_fixture();
        let o = OriginId(0);
        let bytes_const = |raw: &[u8]| {
            ConstTree::Slice(
                raw.iter()
                    .map(|&byte| ConstTree::Scalar {
                        bits: u128::from(byte),
                        width: IntWidth::W8,
                    })
                    .collect(),
            )
        };
        let mut b = FuncBuilder::new(item_id(90), sig(vec![fx.u32_ty], STR_REF, false));
        let p_num = b.param(fx.u32_ty, o);
        let e = FuncBuilder::ENTRY;
        let num_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_num),
                path: Vec::new(),
                mutable: false,
            },
            fx.ref_u32_ty,
            o,
        );
        let fmt_arg_num = b.op_with_carrier(
            e,
            OpKind::Call {
                callee: RCallee::Nop,
                args: vec![num_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
            },
            fx.fmt_arg_ty,
            Carrier::FmtKernel,
            o,
        );
        let mut emit_fmt = |tpl: ConstTree, id_to_s: u64, id_as_s: u64| {
            let tpl_v = b.op(e, OpKind::Const(tpl), fx.tpl_ty, o);
            let args_v = b.op_with_carrier(
                e,
                OpKind::Call {
                    callee: RCallee::Nop,
                    args: vec![tpl_v, fmt_arg_num],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                },
                fx.fmt_args_ty,
                Carrier::FmtKernel,
                o,
            );
            let str_v = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(id_to_s),
                        link_name: fx.helper_link,
                    },
                    args: vec![args_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                },
                fx.native_str_ty,
                o,
            );
            let ref_v = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(str_v),
                    path: Vec::new(),
                    mutable: false,
                },
                fx.ref_native_str_ty,
                o,
            );
            let as_str = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(id_as_s),
                        link_name: fx.helper_link,
                    },
                    args: vec![ref_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                STR_REF,
                o,
            );
            (args_v, as_str)
        };
        let (fmt_args_good, fmt_good_as_str) =
            emit_fmt(bytes_const(b"\x03id-\xC0\x02px\x00"), 901, 902);
        let (fmt_args_bad, fmt_bad_as_str) =
            emit_fmt(bytes_const(&[0x03, 0xC3, 0xA9, b'a', 0xC0, 0x00]), 903, 904);
        b.terminate(e, RTerm::Return(Some(fmt_good_as_str)));

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("test_fn".to_owned()), b.finish());
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("test_fn".to_owned()),
            link_item("test_fn", Linkage::exported("test_fn".into()), ""),
        );
        let roots = BTreeSet::from([JsName::new("test_fn".to_owned())]);
        let facts = run(&funcs, &table, &fx.interns, &roots);
        let ff = facts.for_item(&JsName::new("test_fn".to_owned()));
        assert!(ff.is_known_ascii(fmt_args_good));
        assert!(ff.is_known_ascii(fmt_good_as_str));
        assert!(!ff.is_known_ascii(fmt_args_bad));
        assert!(!ff.is_known_ascii(fmt_bad_as_str));
    }

    #[test]
    fn multi_variant_enum_str_slice_and_rc_str_propagate_and_fail_closed() {
        let fx = fmt_and_container_test_fixture();
        let o = OriginId(0);
        let mut b = FuncBuilder::new(item_id(91), sig(vec![fx.u32_ty], STR_REF, false));
        let p_num = b.param(fx.u32_ty, o);
        let e = FuncBuilder::ENTRY;
        let s_ok = b.op(e, OpKind::Const(ConstTree::Str(fx.ascii_id)), STR_REF, o);
        let s_bad = b.op(
            e,
            OpKind::Const(ConstTree::Str(fx.non_ascii_id)),
            STR_REF,
            o,
        );

        let enum_ok = b.op(
            e,
            OpKind::Aggregate {
                ty: fx.multi_enum_ty,
                variant: 2,
                active_field: None,
                fields: vec![p_num, s_ok, s_ok],
            },
            fx.multi_enum_ty,
            o,
        );
        let enum_ok_field = b.op(
            e,
            OpKind::Field {
                base: enum_ok,
                variant: Some(2),
                field: 2,
            },
            STR_REF,
            o,
        );
        let enum_bad = b.op(
            e,
            OpKind::Aggregate {
                ty: fx.multi_enum_ty,
                variant: 2,
                active_field: None,
                fields: vec![p_num, s_ok, s_bad],
            },
            fx.multi_enum_ty,
            o,
        );
        let enum_bad_field = b.op(
            e,
            OpKind::Field {
                base: enum_bad,
                variant: Some(2),
                field: 1,
            },
            STR_REF,
            o,
        );

        let arr_ok = b.op(
            e,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Str(fx.ascii_id),
                ConstTree::Str(fx.ascii_id),
            ])),
            fx.str_arr_ty,
            o,
        );
        let arr_ok_elem = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr_ok),
                path: vec![Proj::Index(p_num)],
                mutable: false,
            },
            STR_REF,
            o,
        );
        let arr_bad = b.op(
            e,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Str(fx.ascii_id),
                ConstTree::Str(fx.non_ascii_id),
            ])),
            fx.str_arr_ty,
            o,
        );
        let arr_bad_elem = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr_bad),
                path: vec![Proj::Index(p_num)],
                mutable: false,
            },
            STR_REF,
            o,
        );

        let rc_ok = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(905),
                    link_name: fx.helper_link,
                },
                args: vec![s_ok],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcFromStr),
            },
            fx.rc_str_ty,
            o,
        );
        let rc_ok_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(rc_ok),
                path: Vec::new(),
                mutable: false,
            },
            fx.ref_rc_str_ty,
            o,
        );
        let rc_ok_str = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(906),
                    link_name: fx.helper_link,
                },
                args: vec![rc_ok_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            STR_REF,
            o,
        );

        b.terminate(e, RTerm::Return(Some(enum_ok_field)));
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("test_fn".to_owned()), b.finish());
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("test_fn".to_owned()),
            link_item("test_fn", Linkage::exported("test_fn".into()), ""),
        );
        let roots = BTreeSet::from([JsName::new("test_fn".to_owned())]);
        let facts = run(&funcs, &table, &fx.interns, &roots);
        let ff = facts.for_item(&JsName::new("test_fn".to_owned()));
        assert!(ff.is_known_ascii(enum_ok_field));
        assert!(!ff.is_known_ascii(enum_bad_field));
        assert!(ff.is_known_ascii(arr_ok_elem));
        assert!(!ff.is_known_ascii(arr_bad_elem));
        assert!(ff.is_known_ascii(rc_ok_str));
    }
}
