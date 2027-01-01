//! IR-level Equivalence Modulo Inputs (EMI: Orion / Athena / Hermes) mutation pass over
//! [`VerifiedFunc<PreAbi>`](crate::jir::repr::VerifiedFunc).
//!
//! Controlled by `MIRES_EMI_SEED=<seed>[,rate=<pct>][,mode=all|athena|hermes|orion][,v]`.
//! Zero-overhead when unset: [`enabled`] and [`maybe_mutate`] fast-path through a single
//! process-sticky [`OnceLock`].
//!
//! Every mutation preserves observable Rust semantics by construction and re-verifies inside
//! [`VerifiedFunc::try_pass_tracked_with_interns`]:
//! - **Athena-Merge**: splits a reachable block `B` on a guaranteed-false opaque predicate
//!   (`(x * (x + 1)) & 1`, `x ^ x`, or `b ^ b`) into `B_head -> Switch(1 => B_decoy, _ => B_cont)`
//!   with `B_decoy -> Goto(B_cont)`, injecting dead cells, copies, field/binary reads, and
//!   optional `BorrowView`/`RawView` ops.
//! - **Athena-Unreachable**: same opaque split, terminating `B_decoy` with [`RTerm::Unreachable`].
//! - **Hermes-Live-Merge**: on Athena-Merge, threads a live never-moved primitive scalar `v`
//!   through a fresh block parameter `p` on `B_cont` (`B_head` passes `v`, `B_decoy` passes a
//!   mutated `v`), rewriting dominance-safe uses of `v` in `B_cont` and strictly dominated blocks
//!   to `p`.
//! - **Orion-Symmetric-Split**: splits `B` on a live scalar `x` (`0 => B_arm0, _ => B_arm1`) where
//!   both live arms execute harmless identity/copy ops and converge at `B_cont`.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{BinaryOp, ConstTree, TypeId, UnaryOp};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldIdx, IntWidth, JsShape, PinnedBoundary, PointerForm, TypeKind,
    TypeTable,
};

use crate::jir::repr::{
    BlockTarget, Carrier, CellDef, Dominators, Func, FuncMut, Op, OpKind, PreAbi, RBlock, RBlockId,
    RTerm, Root, SwitchCase, ValueId, VerifiedFunc,
};

/// Default percentage of functions selected for EMI mutation when `rate=` is omitted.
const DEFAULT_MUTATION_RATE_PCT: u8 = 40;
/// Upper bound on function block count to avoid quadratic blowup on generated giant dispatchers.
const MAX_EMI_BLOCKS: usize = 4_096;
/// Upper bound on function SSA values to keep mutation worklists fast.
const MAX_EMI_VALUES: usize = 65_536;
/// Maximum number of blocks mutated in a single function.
const MAX_BLOCKS_PER_FUNC: usize = 3;

/// Active EMI mutation family filter parsed from `mode=...`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum EmiMode {
    #[default]
    All,
    Athena,
    AthenaMerge,
    AthenaUnreachable,
    Hermes,
    Orion,
}

/// Concrete EMI mutation family applied to one block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EmiFamily {
    AthenaMerge,
    AthenaUnreachable,
    HermesLiveMerge,
    OrionSymmetricSplit,
}

impl EmiFamily {
    const fn label(self) -> &'static str {
        match self {
            Self::AthenaMerge => "athena-merge",
            Self::AthenaUnreachable => "athena-unreachable",
            Self::HermesLiveMerge => "hermes-live-merge",
            Self::OrionSymmetricSplit => "orion-symmetric-split",
        }
    }
}

/// Parsed `MIRES_EMI_SEED` configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EmiConfig {
    pub(crate) seed: u64,
    pub(crate) rate: u8,
    pub(crate) mode: EmiMode,
    pub(crate) verbose: bool,
}

impl EmiConfig {
    /// Parses `MIRES_EMI_SEED=<seed>[,rate=<pct>][,mode=all|athena|hermes|orion][,v]`.
    ///
    /// Supports `s0` / `seed=0` / `s<N>` / `seed=<N>` / positive integer seeds so
    /// [`crate::env::is_truthy_or_selector`] activates cleanly even for seed `0`.
    #[must_use]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut seed: Option<u64> = None;
        let mut rate: u8 = DEFAULT_MUTATION_RATE_PCT;
        let mut mode = EmiMode::All;
        let mut verbose = false;

        for raw_token in trimmed.split(',') {
            let token = raw_token.trim();
            if token.is_empty() {
                continue;
            }
            if token.eq_ignore_ascii_case("v")
                || token.eq_ignore_ascii_case("verbose")
                || token.eq_ignore_ascii_case("log")
            {
                verbose = true;
                continue;
            }
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim();
                let val = val.trim();
                if key.eq_ignore_ascii_case("seed") {
                    seed = Some(parse_seed_atom(val)?);
                } else if key.eq_ignore_ascii_case("rate") {
                    let parsed = val.parse::<u8>().ok()?;
                    rate = parsed.min(100);
                } else if key.eq_ignore_ascii_case("mode") {
                    mode = parse_mode(val)?;
                } else {
                    return None;
                }
                continue;
            }
            if seed.is_none() {
                seed = Some(parse_seed_atom(token)?);
                continue;
            }
            return None;
        }

        Some(Self {
            seed: seed?,
            rate,
            mode,
            verbose,
        })
    }
}

fn parse_seed_atom(raw: &str) -> Option<u64> {
    let stripped = raw
        .strip_prefix('s')
        .or_else(|| raw.strip_prefix('S'))
        .unwrap_or(raw);
    if stripped.is_empty() || !stripped.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stripped.parse::<u64>().ok()
}

fn parse_mode(raw: &str) -> Option<EmiMode> {
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "all" => Some(EmiMode::All),
        "athena" => Some(EmiMode::Athena),
        "athena-merge" | "athena_merge" => Some(EmiMode::AthenaMerge),
        "athena-unreachable" | "athena_unreachable" => Some(EmiMode::AthenaUnreachable),
        "hermes" | "hermes-live-merge" | "hermes_live_merge" => Some(EmiMode::Hermes),
        "orion" | "orion-symmetric-split" | "orion_symmetric_split" => Some(EmiMode::Orion),
        _ => None,
    }
}

fn config_from_env() -> Option<&'static EmiConfig> {
    static CONFIG: OnceLock<Option<EmiConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let raw = crate::env::read_knob(crate::env::EnvKnob::EmiSeed)?;
            if !crate::env::is_truthy_or_selector(&raw) {
                return None;
            }
            EmiConfig::parse(&raw)
        })
        .as_ref()
}

/// Returns `true` when `MIRES_EMI_SEED` parsed to an active EMI configuration.
#[inline]
#[must_use]
pub(crate) fn enabled() -> bool {
    config_from_env().is_some()
}

/// Deterministic `SplitMix64` PRNG seeded via [`Hasher128`].
#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn from_fn(seed: u64, fn_name: &str) -> Self {
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.opt.emi.fn.v1\0");
        hasher.write(&seed.to_le_bytes());
        hasher.write(&(fn_name.len() as u64).to_le_bytes());
        hasher.write(fn_name.as_bytes());
        let digest = hasher.finish();
        Self::new(digest.lo ^ digest.hi.rotate_left(17))
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn u64_below(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        self.next_u64() % bound
    }
}

/// Applies deterministic IR-level EMI mutations when `MIRES_EMI_SEED` is configured and
/// `MIRES_BISECT` does not exclude `"emi"` for `fn_name`.
#[must_use]
pub(crate) fn maybe_mutate(
    func: VerifiedFunc<PreAbi>,
    fn_name: &str,
    table: &TypeTable,
    interns: &Interns,
) -> VerifiedFunc<PreAbi> {
    let Some(&cfg) = config_from_env() else {
        return func;
    };
    if !crate::opt::bisect::enabled_explicit("emi", fn_name) {
        return func;
    }
    mutate_with_config(func, fn_name, table, interns, cfg)
}

#[derive(Clone, Copy, Debug, Default)]
struct MutationStats {
    applied: usize,
    families: [Option<EmiFamily>; MAX_BLOCKS_PER_FUNC],
}

impl MutationStats {
    fn record(&mut self, family: EmiFamily) {
        if self.applied < self.families.len() {
            self.families[self.applied] = Some(family);
        }
        self.applied += 1;
    }
}

/// Deterministic core entry point parameterized by `cfg` so unit tests do not depend on process
/// environment variables.
pub(crate) fn mutate_with_config(
    func: VerifiedFunc<PreAbi>,
    fn_name: &str,
    table: &TypeTable,
    interns: &Interns,
    cfg: EmiConfig,
) -> VerifiedFunc<PreAbi> {
    if cfg.rate == 0 {
        return func;
    }
    let raw = func.as_func();
    if raw.blocks.is_empty()
        || raw.blocks.len() > MAX_EMI_BLOCKS
        || raw.values.len() > MAX_EMI_VALUES
    {
        return func;
    }

    let mut rng = SplitMix64::from_fn(cfg.seed, fn_name);
    if cfg.rate < 100 && rng.u64_below(100) >= u64::from(cfg.rate) {
        return func;
    }

    let init_snap = FuncSnapshot::analyze(raw);
    if init_snap.doms.rpo.is_empty() {
        return func;
    }

    // Pick 1..=3 distinct reachable original blocks to attempt mutating.
    let mut candidate_blocks: Vec<RBlockId> = init_snap.doms.rpo.clone();
    shuffle_deterministic(&mut candidate_blocks, &mut rng);
    let target_count = (1 + rng.usize_below(MAX_BLOCKS_PER_FUNC)).min(candidate_blocks.len());
    let has_any_eligible = candidate_blocks
        .iter()
        .take(target_count.saturating_mul(2).max(4))
        .any(|&bb| {
            let max_idx = raw.blocks[bb].plain_ops.len();
            let lives = collect_live_at(raw, &init_snap, table, bb, max_idx);
            !lives.non_const_pred_ints.is_empty()
                || !lives.non_const_pred_bools.is_empty()
                || (matches!(cfg.mode, EmiMode::All | EmiMode::Orion)
                    && !lives.orion_scalars.is_empty())
        });
    if !has_any_eligible {
        return func;
    }

    let backup = func.clone();
    let mut stats = MutationStats::default();
    match func.try_pass_tracked_with_interns(interns, |fm| {
        for &bb in &candidate_blocks {
            if stats.applied >= target_count {
                break;
            }
            if fm.blocks.len() > MAX_EMI_BLOCKS || fm.values.len() > MAX_EMI_VALUES {
                break;
            }
            if let Some(family) = try_mutate_block(fm, table, bb, &mut rng, cfg.mode) {
                stats.record(family);
            }
        }
    }) {
        Ok((mutated, (), _changed)) => {
            if cfg.verbose && stats.applied > 0 {
                let mut names = String::new();
                for fam in stats.families.iter().flatten() {
                    if !names.is_empty() {
                        names.push(',');
                    }
                    names.push_str(fam.label());
                }
                eprintln!(
                    "[emi] seed={} fn={fn_name} mutated={} families=[{names}]",
                    cfg.seed, stats.applied
                );
            }
            mutated
        }
        Err(err) => {
            if cfg.verbose {
                eprintln!("[emi] seed={} fn={fn_name} verify_rollback={err}", cfg.seed);
            }
            backup
        }
    }
}

fn shuffle_deterministic<T>(items: &mut [T], rng: &mut SplitMix64) {
    let mut i = items.len();
    while i > 1 {
        i -= 1;
        let j = rng.usize_below(i + 1);
        items.swap(i, j);
    }
}

// ---------------------------------------------------------------------------
// Function Analysis Snapshot (Dominators, Defs, Exact May-Be-Moved Dataflow)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ValDefSite {
    Param(RBlockId),
    Op { block: RBlockId, idx: usize },
}

struct FuncSnapshot {
    doms: Dominators,
    defs: IndexVec<ValueId, Option<ValDefSite>>,
    is_const_val: IndexVec<ValueId, bool>,
    is_view_val: IndexVec<ValueId, bool>,
    /// Compact move bit (`0..moved_count`) per `ValueId`, or `u32::MAX` if never moved.
    move_bit: IndexVec<ValueId, u32>,
    moved_words: usize,
    /// Per-block entry may-be-moved bitset (indexed by `block.0 as usize * moved_words`).
    moved_in: Vec<u64>,
    /// Invoke results defined on entry to each block (`normal.block` -> result `ValueId`).
    invoke_results_at: IndexVec<RBlockId, Option<ValueId>>,
}

impl FuncSnapshot {
    fn analyze(func: &Func) -> Self {
        let doms = Dominators::of(func);
        let n_vals = func.values.len();
        let n_blocks = func.blocks.len();
        let mut defs: IndexVec<ValueId, Option<ValDefSite>> = IndexVec::from_elem(None, n_vals);
        let mut is_view_val: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        let mut invoke_results_at: IndexVec<RBlockId, Option<ValueId>> =
            IndexVec::from_elem(None, n_blocks);

        for (block_id, block) in func.blocks.iter_enumerated() {
            for &param in &block.params {
                if let Some(slot) = defs.get_mut(param) {
                    *slot = Some(ValDefSite::Param(block_id));
                }
            }
            for (idx, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    if let Some(slot) = defs.get_mut(res) {
                        *slot = Some(ValDefSite::Op {
                            block: block_id,
                            idx,
                        });
                    }
                    if matches!(op.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }) {
                        if let Some(slot) = is_view_val.get_mut(res) {
                            *slot = true;
                        }
                    }
                }
            }
            if let RTerm::Invoke { op, normal, .. } = &block.term {
                if let Some(res) = op.result() {
                    if let Some(slot) = defs.get_mut(res) {
                        *slot = Some(ValDefSite::Param(normal.block));
                    }
                    if let Some(slot) = invoke_results_at.get_mut(normal.block) {
                        *slot = Some(res);
                    }
                }
            }
        }

        let mut is_const_val: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_vals);
        for idx in 0..n_vals {
            let v = ValueId(idx as u32);
            if peels_to_const(func, &defs, v) {
                is_const_val[v] = true;
            }
        }

        let mut move_bit: IndexVec<ValueId, u32> = IndexVec::from_elem(u32::MAX, n_vals);
        let mut moved_count = 0u32;
        for &bb in &doms.rpo {
            for op in func.blocks[bb].all_ops() {
                if let Some(v) = op.kind.moved() {
                    if let Some(slot) = move_bit.get_mut(v) {
                        if *slot == u32::MAX {
                            *slot = moved_count;
                            moved_count += 1;
                        }
                    }
                }
            }
        }

        let moved_words = (moved_count as usize).div_ceil(64);
        let moved_in = if moved_words == 0 {
            Vec::new()
        } else {
            compute_moved_in(func, &doms, &move_bit, &invoke_results_at, moved_words)
        };

        Self {
            doms,
            defs,
            is_const_val,
            is_view_val,
            move_bit,
            moved_words,
            moved_in,
            invoke_results_at,
        }
    }

    #[inline]
    fn ever_moved(&self, v: ValueId) -> bool {
        self.move_bit.get(v).is_some_and(|&bit| bit != u32::MAX)
    }

    fn moved_at(&self, func: &Func, block: RBlockId, split_idx: usize) -> Vec<u64> {
        if self.moved_words == 0 {
            return Vec::new();
        }
        let base = (block.0 as usize) * self.moved_words;
        let mut cur = self.moved_in[base..base + self.moved_words].to_vec();
        let blk = &func.blocks[block];
        for &param in &blk.params {
            clear_move_bit(&self.move_bit, &mut cur, param);
        }
        if let Some(inv_res) = self.invoke_results_at[block] {
            clear_move_bit(&self.move_bit, &mut cur, inv_res);
        }
        for op in blk.plain_ops.iter().take(split_idx) {
            if let Some(def) = op.result {
                clear_move_bit(&self.move_bit, &mut cur, def);
            }
            if let Some(v) = op.kind.moved() {
                set_move_bit(&self.move_bit, &mut cur, v);
            }
        }
        cur
    }

    #[inline]
    fn is_moved_in_set(&self, moved_set: &[u64], v: ValueId) -> bool {
        if moved_set.is_empty() {
            return false;
        }
        let Some(&bit) = self.move_bit.get(v) else {
            return false;
        };
        if bit == u32::MAX {
            return false;
        }
        let idx = bit as usize;
        (moved_set[idx / 64] & (1u64 << (idx % 64))) != 0
    }
}

fn peels_to_const(
    func: &Func,
    defs: &IndexVec<ValueId, Option<ValDefSite>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..16 {
        let Some(ValDefSite::Op { block, idx }) = defs.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = func.blocks[block].plain_ops.get(idx) else {
            return false;
        };
        match op.kind {
            OpKind::Const(_) => return true,
            OpKind::Copy(inner) | OpKind::Move(inner) if inner != v => v = inner,
            _ => return false,
        }
    }
    false
}

#[inline]
fn set_move_bit(move_bit: &IndexVec<ValueId, u32>, words: &mut [u64], v: ValueId) {
    if let Some(&bit) = move_bit.get(v) {
        if bit != u32::MAX {
            let idx = bit as usize;
            words[idx / 64] |= 1u64 << (idx % 64);
        }
    }
}

#[inline]
fn clear_move_bit(move_bit: &IndexVec<ValueId, u32>, words: &mut [u64], v: ValueId) {
    if let Some(&bit) = move_bit.get(v) {
        if bit != u32::MAX {
            let idx = bit as usize;
            words[idx / 64] &= !(1u64 << (idx % 64));
        }
    }
}

fn compute_moved_in(
    func: &Func,
    doms: &Dominators,
    move_bit: &IndexVec<ValueId, u32>,
    invoke_results_at: &IndexVec<RBlockId, Option<ValueId>>,
    words: usize,
) -> Vec<u64> {
    let n_blocks = func.blocks.len();
    let mut moved_in = vec![0u64; n_blocks * words];
    let mut gen = vec![0u64; n_blocks * words];
    let mut kill = vec![0u64; n_blocks * words];

    for &bb in &doms.rpo {
        let base = (bb.0 as usize) * words;
        let g = &mut gen[base..base + words];
        let k = &mut kill[base..base + words];
        let block = &func.blocks[bb];
        for &param in &block.params {
            set_move_bit(move_bit, k, param);
            clear_move_bit(move_bit, g, param);
        }
        if let Some(inv_res) = invoke_results_at[bb] {
            set_move_bit(move_bit, k, inv_res);
            clear_move_bit(move_bit, g, inv_res);
        }
        for op in block.all_ops() {
            if let Some(def) = op.result {
                set_move_bit(move_bit, k, def);
                clear_move_bit(move_bit, g, def);
            }
            if let Some(v) = op.kind.moved() {
                set_move_bit(move_bit, g, v);
            }
        }
    }

    let mut out = vec![0u64; words];
    loop {
        let mut changed = false;
        for &bb in &doms.rpo {
            let base = (bb.0 as usize) * words;
            let mut any = false;
            for w in 0..words {
                let val = (moved_in[base + w] & !kill[base + w]) | gen[base + w];
                out[w] = val;
                any |= val != 0;
            }
            if !any {
                continue;
            }
            func.blocks[bb].term.for_each_succ(|succ| {
                if !doms.is_reachable(succ) {
                    return;
                }
                let dst_base = (succ.0 as usize) * words;
                for (w, &src) in out.iter().enumerate() {
                    let dst = &mut moved_in[dst_base + w];
                    let next = *dst | src;
                    if next != *dst {
                        *dst = next;
                        changed = true;
                    }
                }
            });
        }
        if !changed {
            break;
        }
    }
    moved_in
}

// ---------------------------------------------------------------------------
// Live Value Classification & Pointer Type Lookup
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScalarKind {
    Int(IntWidth),
    Bool,
    Char,
}

#[derive(Default)]
struct LivePool {
    non_const_pred_ints: Vec<(ValueId, TypeId, IntWidth)>,
    non_const_pred_bools: Vec<(ValueId, TypeId)>,
    orion_scalars: Vec<(ValueId, TypeId, ScalarKind, bool)>,
    hermes_scalars: Vec<(ValueId, TypeId, ScalarKind)>,
    decoy_lives: Vec<(ValueId, TypeId)>,
    decoy_fields: Vec<(ValueId, u32, TypeId)>,
    live_ints: Vec<(ValueId, TypeId, IntWidth)>,
}

fn classify_primitive_scalar(table: &TypeTable, ty: TypeId) -> Option<ScalarKind> {
    let desc = table.get(ty)?;
    if desc.js.transparent.is_some() || desc.layout.is_zst() {
        return None;
    }
    match desc.kind {
        TypeKind::Integer {
            width: w @ (IntWidth::W8 | IntWidth::W16 | IntWidth::W32),
            ..
        } => Some(ScalarKind::Int(w)),
        TypeKind::Bool => Some(ScalarKind::Bool),
        TypeKind::Char => Some(ScalarKind::Char),
        _ => None,
    }
}

fn is_safe_decoy_cell_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || table.unsized_tail(ty).is_some()
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. } => true,
        TypeKind::Reference { mutable: false, .. } | TypeKind::RawPointer { .. } => matches!(
            desc.js.pointer_form(),
            Some(PointerForm::Thin | PointerForm::Slot | PointerForm::FatSlice | PointerForm::Str)
        ),
        TypeKind::Reference { mutable: true, .. } => false,
        TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => true,
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => !variants.is_empty() && matches!(desc.js.shape, JsShape::Plain),
        TypeKind::Str
        | TypeKind::Never
        | TypeKind::Slice(_)
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque
        | TypeKind::Pattern(_)
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Adt {
            kind: AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        } => false,
    }
}

fn first_readable_field(table: &TypeTable, ty: TypeId) -> Option<(u32, TypeId)> {
    let desc = table.get(ty)?;
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
    {
        return None;
    }
    let count = match &desc.kind {
        TypeKind::Tuple(elems) => elems.len(),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.len(),
        _ => return None,
    };
    for idx in 0..count {
        let idx_u32 = idx as u32;
        if let Some(fd) = table.field(ty, None, FieldIdx(idx_u32)) {
            if let Some(fdesc) = table.get(fd.ty) {
                if fdesc.layout.is_sized() && !fdesc.layout.is_zst() {
                    return Some((idx_u32, fd.ty));
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct PtrCandidate {
    ptr_ty: TypeId,
    is_raw: bool,
    mutable: bool,
}

fn is_borrowable_pointee(table: &TypeTable, pointee_ty: TypeId) -> bool {
    let Some(desc) = table.get(pointee_ty) else {
        return false;
    };
    if desc.js.transparent.is_some()
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || table.unsized_tail(pointee_ty).is_some()
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
    {
        return false;
    }
    !matches!(
        desc.kind,
        TypeKind::Str
            | TypeKind::Slice(_)
            | TypeKind::Dynamic { .. }
            | TypeKind::Opaque
            | TypeKind::Never
            | TypeKind::Foreign(_)
            | TypeKind::Pattern(_)
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Adt {
                kind: AdtKind::Opaque | AdtKind::Union { .. },
                ..
            }
    )
}

fn find_ptr_candidates(table: &TypeTable, pointee_ty: TypeId) -> Vec<PtrCandidate> {
    if !is_borrowable_pointee(table, pointee_ty) {
        return Vec::new();
    }
    let indirect = table.is_indirect(pointee_ty);
    let mut out = Vec::new();
    for desc in table.iter() {
        if desc.js.transparent.is_some() || !desc.layout.is_sized() {
            continue;
        }
        let Some(form) = desc.js.pointer_form() else {
            continue;
        };
        if !matches!(form, PointerForm::Slot | PointerForm::Thin) {
            continue;
        }
        let form_ok =
            (!indirect && form == PointerForm::Slot) || (indirect && form == PointerForm::Thin);
        if !form_ok {
            continue;
        }
        match desc.kind {
            TypeKind::Reference { pointee, mutable } if pointee == pointee_ty => {
                out.push(PtrCandidate {
                    ptr_ty: desc.id,
                    is_raw: false,
                    mutable,
                });
            }
            TypeKind::RawPointer { pointee, mutable } if pointee == pointee_ty => {
                out.push(PtrCandidate {
                    ptr_ty: desc.id,
                    is_raw: true,
                    mutable,
                });
            }
            _ => {}
        }
    }
    out
}

fn collect_downstream_uses(
    func: &Func,
    doms: &Dominators,
    block: RBlockId,
    split_idx: usize,
) -> BTreeSet<ValueId> {
    let mut used = BTreeSet::new();
    let blk = &func.blocks[block];
    for op in blk.plain_ops.iter().skip(split_idx) {
        op.kind.for_each_use(|v| {
            used.insert(v);
        });
    }
    if let Some(inv) = blk.invoke_op() {
        inv.for_each_use(|v| {
            used.insert(v);
        });
    }
    blk.term.for_each_use(|v| {
        used.insert(v);
    });
    for &u in &doms.rpo {
        if u != block && doms.dominates(block, u) {
            func.blocks[u].for_each_use(|v| {
                used.insert(v);
            });
        }
    }
    used
}

fn collect_live_at(
    func: &Func,
    snap: &FuncSnapshot,
    table: &TypeTable,
    block: RBlockId,
    split_idx: usize,
) -> LivePool {
    let moved_set = snap.moved_at(func, block, split_idx);
    let downstream = collect_downstream_uses(func, &snap.doms, block, split_idx);
    let mut pool = LivePool::default();
    let mut hermes_unused = Vec::new();

    for (v, def) in func.values.iter_enumerated() {
        if def.carrier != Carrier::Baseline {
            continue;
        }
        let Some(site) = snap.defs[v] else {
            continue;
        };
        let available = match site {
            ValDefSite::Param(def_bb) => snap.doms.dominates(def_bb, block),
            ValDefSite::Op { block: def_bb, idx } => {
                if def_bb == block {
                    idx < split_idx
                } else {
                    snap.doms.dominates(def_bb, block)
                }
            }
        };
        // Place-view SSA values (`BorrowView` / `RawView`) may carry a non-pointer placeholder
        // `TypeId` (synthetic views from `ssa::build_with` whose sole consumer must inline them
        // in the same block). Never expose any view value as an EMI scalar, phi, or decoy operand.
        if !available || snap.is_moved_in_set(&moved_set, v) || snap.is_view_val[v] {
            continue;
        }

        let is_const = snap.is_const_val[v];
        if let Some(sk) = classify_primitive_scalar(table, def.ty) {
            if let ScalarKind::Int(width) = sk {
                pool.live_ints.push((v, def.ty, width));
                if !is_const {
                    pool.non_const_pred_ints.push((v, def.ty, width));
                }
            } else if sk == ScalarKind::Bool && !is_const {
                pool.non_const_pred_bools.push((v, def.ty));
            }
            pool.orion_scalars.push((v, def.ty, sk, !is_const));
            if !snap.ever_moved(v) {
                if downstream.contains(&v) {
                    pool.hermes_scalars.push((v, def.ty, sk));
                } else {
                    hermes_unused.push((v, def.ty, sk));
                }
            }
        }
        if is_safe_decoy_cell_ty(table, def.ty) {
            pool.decoy_lives.push((v, def.ty));
            if let Some((fi, fty)) = first_readable_field(table, def.ty) {
                pool.decoy_fields.push((v, fi, fty));
            }
        }
    }

    if pool.hermes_scalars.is_empty() {
        pool.hermes_scalars = hermes_unused;
    }
    pool
}

// ---------------------------------------------------------------------------
// Opaque Predicate & Decoy Emission
// ---------------------------------------------------------------------------

fn block_origin(func: &Func, block: RBlockId) -> OriginId {
    let blk = &func.blocks[block];
    if let Some(op) = blk.plain_ops.first() {
        return op.origin;
    }
    if let Some(inv) = blk.invoke_op() {
        return inv.origin();
    }
    if let Some(&param) = blk.params.first() {
        return func.values[param].origin;
    }
    OriginId(0)
}

/// Emits a guaranteed-zero / guaranteed-false opaque predicate that is non-foldable by
/// `const_fold`, `gvn`, and `range` with zero runtime or `Interns` dependencies.
fn emit_opaque_zero_predicate(
    fm: &mut FuncMut<'_>,
    pool: &LivePool,
    origin: OriginId,
    rng: &mut SplitMix64,
) -> Option<(Vec<Op>, ValueId, TypeId)> {
    let has_int = !pool.non_const_pred_ints.is_empty();
    let has_bool = !pool.non_const_pred_bools.is_empty();
    if !has_int && !has_bool {
        return None;
    }
    let use_bool = match (has_int, has_bool) {
        (false, true) => true,
        (true, false) => false,
        (true, true) => rng.usize_below(3) == 0,
        (false, false) => return None,
    };

    if use_bool {
        let idx = rng.usize_below(pool.non_const_pred_bools.len());
        let (b, ty) = pool.non_const_pred_bools[idx];
        let pred = fm.push_value(ty, Carrier::Baseline, origin);
        let ops = vec![Op::value(
            pred,
            origin,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: b,
                r: b,
                ty,
            },
        )];
        return Some((ops, pred, ty));
    }

    let idx = rng.usize_below(pool.non_const_pred_ints.len());
    let (x, ty, width) = pool.non_const_pred_ints[idx];
    if rng.usize_below(2) == 0 {
        // Int parity identity: `(x * (x + 1)) & 1 == 0` under wrapping arithmetic for W8/W16/W32.
        let c1 = fm.push_value(ty, Carrier::Baseline, origin);
        let xp1 = fm.push_value(ty, Carrier::Baseline, origin);
        let prod = fm.push_value(ty, Carrier::Baseline, origin);
        let pred = fm.push_value(ty, Carrier::Baseline, origin);
        let ops = vec![
            Op::value(
                c1,
                origin,
                OpKind::Const(ConstTree::Scalar { bits: 1, width }),
            ),
            Op::value(
                xp1,
                origin,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: x,
                    r: c1,
                    ty,
                },
            ),
            Op::value(
                prod,
                origin,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: x,
                    r: xp1,
                    ty,
                },
            ),
            Op::value(
                pred,
                origin,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: prod,
                    r: c1,
                    ty,
                },
            ),
        ];
        Some((ops, pred, ty))
    } else {
        // Int XOR identity: `x ^ x == 0`.
        let pred = fm.push_value(ty, Carrier::Baseline, origin);
        let ops = vec![Op::value(
            pred,
            origin,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: x,
                r: x,
                ty,
            },
        )];
        Some((ops, pred, ty))
    }
}

/// Builds dead decoy ops for `B_decoy`: fresh `CellAlloc` + `CellStore(Copy(live))` + `CellLoad`
/// + optional `BorrowView`/`RawView` + `Deref` + optional `Copy`/`Field`/`Binary` reads.
fn build_decoy_ops(
    fm: &mut FuncMut<'_>,
    table: &TypeTable,
    pool: &LivePool,
    origin: OriginId,
    rng: &mut SplitMix64,
) -> Vec<Op> {
    let mut ops = Vec::new();
    if !pool.decoy_lives.is_empty() {
        let idx = rng.usize_below(pool.decoy_lives.len());
        let (live_v, ty) = pool.decoy_lives[idx];
        let boxed = !table.is_indirect(ty);
        let cell = fm.cells_mut().push(CellDef {
            ty,
            boxed,
            preserve_identity: false,
            origin,
        });
        let copied = fm.push_value(ty, Carrier::Baseline, origin);
        let loaded = fm.push_value(ty, Carrier::Baseline, origin);
        ops.push(Op::effect(origin, OpKind::CellAlloc(cell)));
        ops.push(Op::value(copied, origin, OpKind::Copy(live_v)));
        ops.push(Op::effect(origin, OpKind::CellStore { cell, v: copied }));
        ops.push(Op::value(loaded, origin, OpKind::CellLoad(cell)));

        // Optional BorrowView / RawView + Deref ONLY when a valid ref/raw-ptr type exists in
        // `table` for a sized non-str/non-dyn pointee.
        let ptr_cands = find_ptr_candidates(table, ty);
        if !ptr_cands.is_empty() {
            let cand = ptr_cands[rng.usize_below(ptr_cands.len())];
            let view_val = fm.push_value(cand.ptr_ty, Carrier::Baseline, origin);
            let view_kind = if cand.is_raw {
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: cand.mutable,
                }
            } else {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: cand.mutable,
                }
            };
            ops.push(Op::value(view_val, origin, view_kind));
            let deref_val = fm.push_value(ty, Carrier::Baseline, origin);
            ops.push(Op::value(deref_val, origin, OpKind::Deref(view_val)));
        }

        // Extra harmless Copy read of loaded value.
        let copy2 = fm.push_value(ty, Carrier::Baseline, origin);
        ops.push(Op::value(copy2, origin, OpKind::Copy(loaded)));
    }

    if !pool.decoy_fields.is_empty() {
        let (base, field, fty) = pool.decoy_fields[rng.usize_below(pool.decoy_fields.len())];
        let fv = fm.push_value(fty, Carrier::Baseline, origin);
        ops.push(Op::value(
            fv,
            origin,
            OpKind::Field {
                base,
                variant: None,
                field,
            },
        ));
    }

    if !pool.live_ints.is_empty() {
        let (iv, ty, width) = pool.live_ints[rng.usize_below(pool.live_ints.len())];
        let mask_val = fm.push_value(ty, Carrier::Baseline, origin);
        let mixed = fm.push_value(ty, Carrier::Baseline, origin);
        let k = match width {
            IntWidth::W8 => 0x5au128,
            IntWidth::W16 => 0x5a5au128,
            _ => 0x5a5a_1337u128,
        };
        ops.push(Op::value(
            mask_val,
            origin,
            OpKind::Const(ConstTree::Scalar { bits: k, width }),
        ));
        let bin_op = match rng.usize_below(3) {
            0 => BinaryOp::BitXor,
            1 => BinaryOp::Add,
            _ => BinaryOp::BitOr,
        };
        ops.push(Op::value(
            mixed,
            origin,
            OpKind::Binary {
                op: bin_op,
                l: iv,
                r: mask_val,
                ty,
            },
        ));
    }
    ops
}

fn pick_family(mode: EmiMode, pool: &LivePool, rng: &mut SplitMix64) -> Option<EmiFamily> {
    let can_opaque = !pool.non_const_pred_ints.is_empty() || !pool.non_const_pred_bools.is_empty();
    let can_hermes = can_opaque && !pool.hermes_scalars.is_empty();
    let can_orion = !pool.orion_scalars.is_empty();

    let mut choices = [None; 4];
    let mut len = 0usize;
    let mut push = |fam: EmiFamily| {
        choices[len] = Some(fam);
        len += 1;
    };

    match mode {
        EmiMode::All => {
            if can_opaque {
                push(EmiFamily::AthenaMerge);
                push(EmiFamily::AthenaUnreachable);
            }
            if can_hermes {
                push(EmiFamily::HermesLiveMerge);
            }
            if can_orion {
                push(EmiFamily::OrionSymmetricSplit);
            }
        }
        EmiMode::Athena => {
            if can_opaque {
                push(EmiFamily::AthenaMerge);
                push(EmiFamily::AthenaUnreachable);
            }
        }
        EmiMode::AthenaMerge => {
            if can_opaque {
                push(EmiFamily::AthenaMerge);
            }
        }
        EmiMode::AthenaUnreachable => {
            if can_opaque {
                push(EmiFamily::AthenaUnreachable);
            }
        }
        EmiMode::Hermes => {
            if can_hermes {
                push(EmiFamily::HermesLiveMerge);
            }
        }
        EmiMode::Orion => {
            if can_orion {
                push(EmiFamily::OrionSymmetricSplit);
            }
        }
    }

    if len == 0 {
        return None;
    }
    choices[rng.usize_below(len)]
}

#[derive(Clone, Copy, Debug)]
struct SplitSite {
    block_id: RBlockId,
    split_idx: usize,
    origin: OriginId,
}

/// Returns all `split_idx` positions in `0..=n_ops` that do NOT separate any `BorrowView`/`RawView`
/// defined in `block` from a consumer in `block` (including `invoke_op` and `term`). Synthetic
/// place views rely on same-block inlining (`fuse.rs:inline_adjacent_place_views`), so splitting a
/// block across a view and its consumer would materialize a non-pointer-typed view across a switch.
fn valid_split_indices(block: &RBlock) -> Vec<usize> {
    let n_ops = block.plain_ops.len();
    let mut blocked = vec![false; n_ops + 1];
    for (def_idx, op) in block.plain_ops.iter().enumerate() {
        if !matches!(op.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }) {
            continue;
        }
        let Some(view_val) = op.result else {
            continue;
        };
        let mut used_in_tail = false;
        if let Some(inv) = block.invoke_op() {
            inv.for_each_use(|u| {
                if u == view_val {
                    used_in_tail = true;
                }
            });
        }
        block.term.for_each_use(|u| {
            if u == view_val {
                used_in_tail = true;
            }
        });
        if used_in_tail {
            for slot in &mut blocked[(def_idx + 1)..=n_ops] {
                *slot = true;
            }
            continue;
        }
        let mut max_use = None;
        for (use_idx, use_op) in block.plain_ops.iter().enumerate().skip(def_idx + 1) {
            use_op.kind.for_each_use(|u| {
                if u == view_val {
                    max_use = Some(use_idx);
                }
            });
        }
        if let Some(last_use) = max_use {
            for slot in &mut blocked[(def_idx + 1)..=last_use] {
                *slot = true;
            }
        }
    }
    blocked
        .into_iter()
        .enumerate()
        .filter_map(|(idx, is_blocked)| (!is_blocked).then_some(idx))
        .collect()
}

fn try_mutate_block(
    fm: &mut FuncMut<'_>,
    table: &TypeTable,
    block_id: RBlockId,
    rng: &mut SplitMix64,
    mode: EmiMode,
) -> Option<EmiFamily> {
    let snap = FuncSnapshot::analyze(fm.as_func());
    if !snap.doms.is_reachable(block_id) {
        return None;
    }
    let valid_splits = valid_split_indices(&fm.blocks[block_id]);
    if valid_splits.is_empty() {
        return None;
    }
    let split_idx = valid_splits[rng.usize_below(valid_splits.len())];
    let mut pool = collect_live_at(fm.as_func(), &snap, table, block_id, split_idx);
    let mut actual_split = split_idx;
    let mut family = pick_family(mode, &pool, rng);
    // If the random split point had no live predicate yet (e.g. ENTRY before its first op), retry
    // at the latest valid split point where more ops in the block are defined.
    let latest_valid = *valid_splits.last().expect("non-empty valid_splits");
    if family.is_none() && split_idx != latest_valid {
        pool = collect_live_at(fm.as_func(), &snap, table, block_id, latest_valid);
        actual_split = latest_valid;
        family = pick_family(mode, &pool, rng);
    }
    let family = family?;
    let site = SplitSite {
        block_id,
        split_idx: actual_split,
        origin: block_origin(fm.as_func(), block_id),
    };

    match family {
        EmiFamily::AthenaMerge => {
            apply_athena(fm, table, site, &pool, rng, false).then_some(family)
        }
        EmiFamily::AthenaUnreachable => {
            apply_athena(fm, table, site, &pool, rng, true).then_some(family)
        }
        EmiFamily::HermesLiveMerge => apply_hermes(fm, table, site, &pool, rng).then_some(family),
        EmiFamily::OrionSymmetricSplit => apply_orion(fm, site, &pool, rng).then_some(family),
    }
}

fn apply_athena(
    fm: &mut FuncMut<'_>,
    table: &TypeTable,
    site: SplitSite,
    pool: &LivePool,
    rng: &mut SplitMix64,
    unreachable_decoy: bool,
) -> bool {
    let Some((pred_ops, pred_val, pred_ty)) =
        emit_opaque_zero_predicate(fm, pool, site.origin, rng)
    else {
        return false;
    };
    let decoy_ops = build_decoy_ops(fm, table, pool, site.origin, rng);

    let tail_ops = fm
        .block_mut(site.block_id)
        .plain_ops_mut()
        .split_off(site.split_idx);
    let orig_term = std::mem::replace(fm.block_mut(site.block_id).term_mut(), RTerm::Unreachable);

    let b_cont = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: tail_ops,
        term: orig_term,
    });
    let decoy_term = if unreachable_decoy {
        RTerm::Unreachable
    } else {
        RTerm::Goto(BlockTarget::bare(b_cont))
    };
    let b_decoy = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: decoy_ops,
        term: decoy_term,
    });

    fm.block_mut(site.block_id).plain_ops_mut().extend(pred_ops);
    *fm.block_mut(site.block_id).term_mut() = RTerm::Switch {
        scrut: pred_val,
        scrut_ty: pred_ty,
        cases: vec![SwitchCase::bare(1, b_decoy)],
        default: BlockTarget::bare(b_cont),
    };
    true
}

fn apply_hermes(
    fm: &mut FuncMut<'_>,
    table: &TypeTable,
    site: SplitSite,
    pool: &LivePool,
    rng: &mut SplitMix64,
) -> bool {
    if pool.hermes_scalars.is_empty() {
        return false;
    }
    let Some((pred_ops, pred_val, pred_ty)) =
        emit_opaque_zero_predicate(fm, pool, site.origin, rng)
    else {
        return false;
    };
    let (v, v_ty, v_kind) = pool.hermes_scalars[rng.usize_below(pool.hermes_scalars.len())];
    let mut decoy_ops = build_decoy_ops(fm, table, pool, site.origin, rng);

    // Compute a distinct-typed mutated value `v_mut` along the dead `B_decoy` edge so optimizers
    // cannot trivially collapse the `B_cont` block parameter by syntactic edge equality.
    let v_mut = match v_kind {
        ScalarKind::Int(width) => {
            let c1 = fm.push_value(v_ty, Carrier::Baseline, site.origin);
            let xor_v = fm.push_value(v_ty, Carrier::Baseline, site.origin);
            decoy_ops.push(Op::value(
                c1,
                site.origin,
                OpKind::Const(ConstTree::Scalar { bits: 1, width }),
            ));
            decoy_ops.push(Op::value(
                xor_v,
                site.origin,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: v,
                    r: c1,
                    ty: v_ty,
                },
            ));
            xor_v
        }
        ScalarKind::Bool => {
            let not_v = fm.push_value(v_ty, Carrier::Baseline, site.origin);
            decoy_ops.push(Op::value(
                not_v,
                site.origin,
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ty: v_ty,
                },
            ));
            not_v
        }
        ScalarKind::Char => {
            let ch_v = fm.push_value(v_ty, Carrier::Baseline, site.origin);
            decoy_ops.push(Op::value(
                ch_v,
                site.origin,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::from('?')),
                    width: IntWidth::W32,
                }),
            ));
            ch_v
        }
    };

    let param_p = fm.push_value(v_ty, Carrier::Baseline, site.origin);
    let tail_ops = fm
        .block_mut(site.block_id)
        .plain_ops_mut()
        .split_off(site.split_idx);
    let orig_term = std::mem::replace(fm.block_mut(site.block_id).term_mut(), RTerm::Unreachable);

    let b_cont = fm.blocks_mut().push(RBlock {
        params: vec![param_p],
        plain_ops: tail_ops,
        term: orig_term,
    });
    let b_decoy = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: decoy_ops,
        term: RTerm::Goto(BlockTarget::new(b_cont, vec![v_mut])),
    });

    fm.block_mut(site.block_id).plain_ops_mut().extend(pred_ops);
    *fm.block_mut(site.block_id).term_mut() = RTerm::Switch {
        scrut: pred_val,
        scrut_ty: pred_ty,
        cases: vec![SwitchCase::bare(1, b_decoy)],
        default: BlockTarget::new(b_cont, vec![v]),
    };

    // Rewrite uses of `v` to `param_p` strictly within `b_cont` and blocks dominated by `b_cont`.
    let new_doms = Dominators::of(fm.as_func());
    let dominated_blocks: Vec<RBlockId> = new_doms
        .rpo
        .iter()
        .copied()
        .filter(|&u| {
            u == b_cont || (u != site.block_id && u != b_decoy && new_doms.dominates(b_cont, u))
        })
        .collect();
    for u in dominated_blocks {
        fm.block_mut(u).visit_values_mut(|used| {
            if *used == v {
                *used = param_p;
            }
        });
    }
    true
}

fn apply_orion(
    fm: &mut FuncMut<'_>,
    site: SplitSite,
    pool: &LivePool,
    rng: &mut SplitMix64,
) -> bool {
    if pool.orion_scalars.is_empty() {
        return false;
    }
    let non_const_indices: Vec<usize> = pool
        .orion_scalars
        .iter()
        .enumerate()
        .filter_map(|(i, &(_, _, _, is_non_const))| is_non_const.then_some(i))
        .collect();
    let chosen_idx = if !non_const_indices.is_empty() {
        non_const_indices[rng.usize_below(non_const_indices.len())]
    } else {
        rng.usize_below(pool.orion_scalars.len())
    };
    let (x, x_ty, x_kind, _) = pool.orion_scalars[chosen_idx];

    let arm0_ops = build_orion_identity_ops(fm, x, x_ty, x_kind, site.origin, true);
    let arm1_ops = build_orion_identity_ops(fm, x, x_ty, x_kind, site.origin, false);

    let tail_ops = fm
        .block_mut(site.block_id)
        .plain_ops_mut()
        .split_off(site.split_idx);
    let orig_term = std::mem::replace(fm.block_mut(site.block_id).term_mut(), RTerm::Unreachable);

    let b_cont = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: tail_ops,
        term: orig_term,
    });
    let b_arm0 = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: arm0_ops,
        term: RTerm::Goto(BlockTarget::bare(b_cont)),
    });
    let b_arm1 = fm.blocks_mut().push(RBlock {
        params: Vec::new(),
        plain_ops: arm1_ops,
        term: RTerm::Goto(BlockTarget::bare(b_cont)),
    });

    *fm.block_mut(site.block_id).term_mut() = RTerm::Switch {
        scrut: x,
        scrut_ty: x_ty,
        cases: vec![SwitchCase::bare(0, b_arm0)],
        default: BlockTarget::bare(b_arm1),
    };
    true
}

fn build_orion_identity_ops(
    fm: &mut FuncMut<'_>,
    x: ValueId,
    x_ty: TypeId,
    x_kind: ScalarKind,
    origin: OriginId,
    first_arm: bool,
) -> Vec<Op> {
    let cp = fm.push_value(x_ty, Carrier::Baseline, origin);
    let mut ops = vec![Op::value(cp, origin, OpKind::Copy(x))];
    match x_kind {
        ScalarKind::Int(width) => {
            let zero = fm.push_value(x_ty, Carrier::Baseline, origin);
            let id = fm.push_value(x_ty, Carrier::Baseline, origin);
            ops.push(Op::value(
                zero,
                origin,
                OpKind::Const(ConstTree::Scalar { bits: 0, width }),
            ));
            let op = if first_arm {
                BinaryOp::BitXor
            } else {
                BinaryOp::BitOr
            };
            ops.push(Op::value(
                id,
                origin,
                OpKind::Binary {
                    op,
                    l: cp,
                    r: zero,
                    ty: x_ty,
                },
            ));
        }
        ScalarKind::Bool => {
            let n1 = fm.push_value(x_ty, Carrier::Baseline, origin);
            let n2 = fm.push_value(x_ty, Carrier::Baseline, origin);
            ops.push(Op::value(
                n1,
                origin,
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v: cp,
                    ty: x_ty,
                },
            ));
            ops.push(Op::value(
                n2,
                origin,
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v: n1,
                    ty: x_ty,
                },
            ));
        }
        ScalarKind::Char => {
            let cp2 = fm.push_value(x_ty, Carrier::Baseline, origin);
            ops.push(Op::value(cp2, origin, OpKind::Copy(cp)));
        }
    }
    ops
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_interp::{compare_funcs, Heap, Hooks, Trap, Value};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, DirectItemRef, InlineHint, ItemId, Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, NominalAbi, StructMeta,
        TypeDescriptor,
    };

    use super::*;
    use crate::jir::repr::{CallLikeThrowingOpKind, FuncBuilder, RCallee};

    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const I32: TypeId = TypeId(4);
    const U32: TypeId = TypeId(5);
    const CHAR_TY: TypeId = TypeId(6);
    const PAIR: TypeId = TypeId(7);
    const REF_I32: TypeId = TypeId(8);
    const RAW_MUT_I32: TypeId = TypeId(9);
    const REF_PAIR: TypeId = TypeId(10);
    const O: OriginId = OriginId(0);

    fn def_id(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 7,
            local_hash: n,
        }
    }

    fn item_id(n: u64) -> ItemId {
        ItemId {
            definition: def_id(n),
            instantiation: u128::from(n),
        }
    }

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(
                size,
                NonZeroU64::new(size.clamp(1, 8)).expect("clamped align is non-zero"),
            ),
            js: JsFacts::plain(id),
        }
    }

    fn int_desc(id: TypeId, signed: bool, width: IntWidth) -> TypeDescriptor {
        let size = u64::from(width.bits() / 8);
        let mut d = base_desc(id, TypeKind::Integer { signed, width }, size);
        d.js.shape = JsShape::Int(IntFacts { signed, width });
        d
    }

    fn build_test_interns() -> Interns {
        let mut interns = Interns::new();
        let pair_name = interns.intern_str("Pair");
        let fa = interns.intern_str("a");
        let fb = interns.intern_str("b");
        let _helper = interns.intern_str("callee_add");

        let mut unit = base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0);
        unit.layout = LayoutFacts::zst();
        interns.intern_type(unit);
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        interns.intern_type(int_desc(U8, false, IntWidth::W8));
        interns.intern_type(int_desc(I32, true, IntWidth::W32));
        interns.intern_type(int_desc(U32, false, IntWidth::W32));
        interns.intern_type(base_desc(CHAR_TY, TypeKind::Char, 4));

        let mut pair = base_desc(
            PAIR,
            TypeKind::Adt {
                def: def_id(10),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            ty: I32,
                            offset: 0,
                            key: FieldKey::Name(fa),
                        },
                        FieldDescriptor {
                            ty: U32,
                            offset: 4,
                            key: FieldKey::Name(fb),
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
        );
        pair.name = Some(pair_name);
        pair.js.is_indirect = true;
        pair.js.needs_clone = true;
        interns.intern_type(pair);

        let mut ref_i32 = base_desc(
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            4,
        );
        ref_i32.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ref_i32);

        let mut raw_i32 = base_desc(
            RAW_MUT_I32,
            TypeKind::RawPointer {
                pointee: I32,
                mutable: true,
            },
            4,
        );
        raw_i32.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_i32);

        let mut ref_pair = base_desc(
            REF_PAIR,
            TypeKind::Reference {
                pointee: PAIR,
                mutable: false,
            },
            4,
        );
        ref_pair.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(ref_pair);

        interns
    }

    fn make_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn build_branch_cell_move_func(interns: &Interns) -> VerifiedFunc<PreAbi> {
        let mut b = FuncBuilder::new(item_id(1), make_sig(vec![I32, BOOL, CHAR_TY], I32));
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let else_bb = b.block();
        let join_bb = b.block();

        let x = b.param(I32, O);
        let flag = b.param(BOOL, O);
        let ch = b.param(CHAR_TY, O);

        // Allocate a cell, store `x`, build a Pair, and move one temporary so EMI must respect
        // both cell allocation and may-be-moved dataflow.
        let cell = b.cell(I32, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: x }, O);
        let u_const = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let pair_v = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, u_const],
            },
            PAIR,
            O,
        );
        let moved_pair = b.op(entry, OpKind::Move(pair_v), PAIR, O);
        let _ch_copy = b.op(entry, OpKind::Copy(ch), CHAR_TY, O);

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );

        let loaded = b.op(then_bb, OpKind::CellLoad(cell), I32, O);
        let c5 = b.op(
            then_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let sum = b.op(
            then_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: loaded,
                r: c5,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(then_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![sum])));

        let f0 = b.op(
            else_bb,
            OpKind::Field {
                base: moved_pair,
                variant: None,
                field: 0,
            },
            I32,
            O,
        );
        let c3 = b.op(
            else_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let diff = b.op(
            else_bb,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: f0,
                r: c3,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(else_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![diff])));

        let res = b.block_param(join_bb, I32, O);
        let final_v = b.op(
            join_bb,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: res,
                r: x,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(join_bb, RTerm::Return(Some(final_v)));

        b.finish()
            .into_verified_with_interns::<PreAbi>(interns)
            .expect("base func verifies")
    }

    fn build_invoke_unwind_func(interns: &Interns) -> VerifiedFunc<PreAbi> {
        let callee_name = interns.str_id("callee_add").expect("callee_add interned");
        let mut b = FuncBuilder::new(item_id(2), make_sig(vec![I32, BOOL], I32));
        let entry = FuncBuilder::ENTRY;
        let normal = b.block();
        let unwind = b.block();

        let x = b.param(I32, O);
        let flag = b.param(BOOL, O);
        let cell = b.cell(I32, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: x }, O);

        let call_res = b.invoke_op(
            entry,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(99),
                    link_name: callee_name,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );

        let loaded = b.op(normal, OpKind::CellLoad(cell), I32, O);
        let combined = b.op(
            normal,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: call_res,
                r: loaded,
                ty: I32,
            },
            I32,
            O,
        );
        let _flag_copy = b.op(normal, OpKind::Copy(flag), BOOL, O);
        b.terminate(normal, RTerm::Return(Some(combined)));

        let _unwind_read = b.op(unwind, OpKind::CellLoad(cell), I32, O);
        b.terminate(unwind, RTerm::Throw(None));

        b.finish()
            .into_verified_with_interns::<PreAbi>(interns)
            .expect("invoke func verifies")
    }

    fn hook_call(callee: &DirectItemRef, args: Vec<Value>) -> Result<Value, Trap> {
        let _ = callee;
        let x = args.first().and_then(Value::as_int).unwrap_or(0);
        if x == -99 {
            return Err(Trap::Unwind);
        }
        Ok(Value::from_int(
            x.wrapping_add(10) as u128,
            IntWidth::W32,
            true,
        ))
    }

    #[test]
    fn config_parses_all_forms_including_s0_and_rejects_malformed() {
        assert_eq!(
            EmiConfig::parse("42"),
            Some(EmiConfig {
                seed: 42,
                rate: DEFAULT_MUTATION_RATE_PCT,
                mode: EmiMode::All,
                verbose: false,
            })
        );
        assert_eq!(
            EmiConfig::parse("s0,rate=100,mode=hermes,v"),
            Some(EmiConfig {
                seed: 0,
                rate: 100,
                mode: EmiMode::Hermes,
                verbose: true,
            })
        );
        assert_eq!(
            EmiConfig::parse("seed=0,mode=athena,rate=75"),
            Some(EmiConfig {
                seed: 0,
                rate: 75,
                mode: EmiMode::Athena,
                verbose: false,
            })
        );
        assert_eq!(
            EmiConfig::parse("seed=17,mode=orion,log"),
            Some(EmiConfig {
                seed: 17,
                rate: DEFAULT_MUTATION_RATE_PCT,
                mode: EmiMode::Orion,
                verbose: true,
            })
        );
        assert_eq!(EmiConfig::parse(""), None);
        assert_eq!(EmiConfig::parse("false"), None);
        assert_eq!(EmiConfig::parse("rate=100"), None);
        assert_eq!(EmiConfig::parse("42,mode=bogus"), None);
        assert_eq!(EmiConfig::parse("42,unknown=1"), None);
    }

    type TestInputBuilder = Box<dyn Fn(&mut Heap) -> Vec<Value>>;

    #[test]
    fn all_four_families_verify_and_preserve_semantics_via_interp() {
        let interns = build_test_interns();
        let base = build_branch_cell_move_func(&interns);
        let hooks = Hooks::new(&hook_call);

        let inputs: Vec<TestInputBuilder> = vec![
            Box::new(|_| {
                vec![
                    Value::from_int(0, IntWidth::W32, true),
                    Value::Bool(false),
                    Value::Char('a'),
                ]
            }),
            Box::new(|_| {
                vec![
                    Value::from_int(1, IntWidth::W32, true),
                    Value::Bool(true),
                    Value::Char('\0'),
                ]
            }),
            Box::new(|_| {
                vec![
                    Value::from_int((-1i32) as u32 as u128, IntWidth::W32, true),
                    Value::Bool(true),
                    Value::Char('Z'),
                ]
            }),
            Box::new(|_| {
                vec![
                    Value::from_int(i32::MIN as u32 as u128, IntWidth::W32, true),
                    Value::Bool(false),
                    Value::Char('9'),
                ]
            }),
            Box::new(|_| {
                vec![
                    Value::from_int(i32::MAX as u32 as u128, IntWidth::W32, true),
                    Value::Bool(true),
                    Value::Char('?'),
                ]
            }),
        ];

        for mode in [
            EmiMode::AthenaMerge,
            EmiMode::AthenaUnreachable,
            EmiMode::Hermes,
            EmiMode::Orion,
            EmiMode::All,
        ] {
            for seed in 0..8u64 {
                let cfg = EmiConfig {
                    seed,
                    rate: 100,
                    mode,
                    verbose: false,
                };
                let mutated = mutate_with_config(
                    base.clone(),
                    "test$branch_cell_move",
                    &interns.types,
                    &interns,
                    cfg,
                );
                assert!(
                    mutated.as_func().blocks.len() > base.as_func().blocks.len(),
                    "mode={mode:?} seed={seed} must mutate eligible function"
                );
                mutated
                    .as_func()
                    .verify_stage_with_interns::<PreAbi>(&interns, mutated.carrier_policy())
                    .expect("mutated func must pass PreAbi verification");
                if let Err(diff) = compare_funcs(
                    base.as_func(),
                    mutated.as_func(),
                    &interns.types,
                    &interns,
                    &hooks,
                    &inputs,
                ) {
                    panic!("EMI semantic mismatch (mode={mode:?}, seed={seed}):\n{diff}");
                }
            }
        }
    }

    #[test]
    fn invoke_terminated_blocks_and_unwind_pads_verify_and_preserve_semantics() {
        let interns = build_test_interns();
        let base = build_invoke_unwind_func(&interns);
        let hooks = Hooks::new(&hook_call);

        let inputs: Vec<TestInputBuilder> = vec![
            Box::new(|_| vec![Value::from_int(0, IntWidth::W32, true), Value::Bool(false)]),
            Box::new(|_| vec![Value::from_int(42, IntWidth::W32, true), Value::Bool(true)]),
            Box::new(|_| {
                vec![
                    Value::from_int((-99i32) as u32 as u128, IntWidth::W32, true),
                    Value::Bool(true),
                ]
            }),
        ];

        for mode in [
            EmiMode::AthenaMerge,
            EmiMode::AthenaUnreachable,
            EmiMode::Hermes,
            EmiMode::Orion,
        ] {
            for seed in 0..8u64 {
                let cfg = EmiConfig {
                    seed,
                    rate: 100,
                    mode,
                    verbose: false,
                };
                let mutated = mutate_with_config(
                    base.clone(),
                    "test$invoke_unwind",
                    &interns.types,
                    &interns,
                    cfg,
                );
                assert!(
                    mutated.as_func().blocks.len() > base.as_func().blocks.len(),
                    "invoke func mode={mode:?} seed={seed} must mutate"
                );
                mutated
                    .as_func()
                    .verify_stage_with_interns::<PreAbi>(&interns, mutated.carrier_policy())
                    .expect("mutated invoke func must pass PreAbi verification");
                if let Err(diff) = compare_funcs(
                    base.as_func(),
                    mutated.as_func(),
                    &interns.types,
                    &interns,
                    &hooks,
                    &inputs,
                ) {
                    panic!("EMI invoke mismatch (mode={mode:?}, seed={seed}):\n{diff}");
                }
            }
        }
    }

    #[test]
    fn mutation_is_deterministic_and_inert_when_rate_zero_or_unset() {
        let interns = build_test_interns();
        let base = build_branch_cell_move_func(&interns);

        // Unset env check: `enabled()` is false unless MIRES_EMI_SEED was set for the test binary,
        // and `rate = 0` is always a strict no-op.
        let cfg_zero_rate = EmiConfig {
            seed: 42,
            rate: 0,
            mode: EmiMode::All,
            verbose: false,
        };
        let untouched = mutate_with_config(
            base.clone(),
            "test$inert",
            &interns.types,
            &interns,
            cfg_zero_rate,
        );
        assert_eq!(untouched, base);

        // Identical seed + name yields bit-for-bit identical IR.
        let cfg_a = EmiConfig {
            seed: 12345,
            rate: 100,
            mode: EmiMode::All,
            verbose: false,
        };
        let run1 = mutate_with_config(base.clone(), "test$det", &interns.types, &interns, cfg_a);
        let run2 = mutate_with_config(base.clone(), "test$det", &interns.types, &interns, cfg_a);
        assert_eq!(run1, run2);

        // Distinct seeds produce distinct mutated graphs across a small range.
        let any_diff = (1..16u64).any(|s| {
            let other = mutate_with_config(
                base.clone(),
                "test$det",
                &interns.types,
                &interns,
                EmiConfig { seed: s, ..cfg_a },
            );
            other != run1
        });
        assert!(any_diff, "different seeds should vary EMI mutations");
    }

    #[test]
    fn counted_loop_and_decoy_views_verify_and_preserve_semantics() {
        let interns = build_test_interns();
        let mut b = FuncBuilder::new(item_id(3), make_sig(vec![U32, I32], I32));
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        let n = b.param(U32, O);
        let init_acc = b.param(I32, O);
        let zero_u = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero_u, init_acc])),
        );

        let iv = b.block_param(header, U32, O);
        let acc = b.block_param(header, I32, O);
        let cont = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iv,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cont,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let one_u = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_iv = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iv,
                r: one_u,
                ty: U32,
            },
            U32,
            O,
        );
        let c7 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: c7,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_iv, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        let base = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("loop func verifies");
        let hooks = Hooks::new(&hook_call);
        let inputs: Vec<TestInputBuilder> = vec![
            Box::new(|_| {
                vec![
                    Value::from_int(0, IntWidth::W32, false),
                    Value::from_int(11, IntWidth::W32, true),
                ]
            }),
            Box::new(|_| {
                vec![
                    Value::from_int(5, IntWidth::W32, false),
                    Value::from_int((-3i32) as u32 as u128, IntWidth::W32, true),
                ]
            }),
        ];

        let mut saw_view = false;
        for seed in 0..12u64 {
            let cfg = EmiConfig {
                seed,
                rate: 100,
                mode: EmiMode::All,
                verbose: false,
            };
            let mutated = mutate_with_config(
                base.clone(),
                "test$counted_loop",
                &interns.types,
                &interns,
                cfg,
            );
            mutated
                .as_func()
                .verify_stage_with_interns::<PreAbi>(&interns, mutated.carrier_policy())
                .expect("mutated loop verifies");
            if mutated.as_func().blocks.iter().any(|blk| {
                blk.plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { .. } | OpKind::RawView { .. }))
            }) {
                saw_view = true;
            }
            if let Err(diff) = compare_funcs(
                base.as_func(),
                mutated.as_func(),
                &interns.types,
                &interns,
                &hooks,
                &inputs,
            ) {
                panic!("EMI loop mismatch (seed={seed}):\n{diff}");
            }
        }
        assert!(
            saw_view,
            "expected Athena/Hermes decoy blocks to emit BorrowView/RawView for matching I32 ref/raw types"
        );
    }

    #[test]
    fn synthetic_non_pointer_view_is_never_used_as_scalar_or_split_from_consumer() {
        let interns = build_test_interns();
        let mut b = FuncBuilder::new(
            item_id(91),
            Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let x = b.param(I32, O);
        let cell = b.cell(I32, true, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: x }, O);
        // Synthetic view with non-pointer scalar placeholder type `I32`, mirroring
        // `ssa::build_with` (`view_ty`) when `&mut T` is absent from the CGU TypeTable.
        let syn_view = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            I32,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: syn_view,
                v: x,
            },
            O,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));

        let base = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("synthetic-view func verifies");

        for mode in [
            EmiMode::All,
            EmiMode::Athena,
            EmiMode::Hermes,
            EmiMode::Orion,
        ] {
            for seed in 0..32u64 {
                let mutated = mutate_with_config(
                    base.clone(),
                    "core$cell$impl_53_drop$synthetic_view",
                    &interns.types,
                    &interns,
                    EmiConfig {
                        seed,
                        rate: 100,
                        mode,
                        verbose: false,
                    },
                );
                let func = mutated.as_func();
                func.verify_stage_with_interns::<PreAbi>(&interns, mutated.carrier_policy())
                    .expect("mutated synthetic-view func verifies");
                // The synthetic view must remain single-use in the exact same block as its
                // StoreThrough consumer, never referenced by any scalar op, switch, or phi.
                let mut def_block = None;
                let mut use_blocks = Vec::new();
                for (bb, blk) in func.blocks.iter_enumerated() {
                    for op in &blk.plain_ops {
                        if op.result == Some(syn_view) {
                            def_block = Some(bb);
                        }
                        op.kind.for_each_use(|u| {
                            if u == syn_view {
                                assert!(
                                    matches!(op.kind, OpKind::StoreThrough { ptr, .. } if ptr == syn_view),
                                    "seed={seed} mode={mode:?}: synthetic view misused in {:?}",
                                    op.kind
                                );
                                use_blocks.push(bb);
                            }
                        });
                    }
                    blk.term.for_each_use(|u| {
                        assert_ne!(
                            u, syn_view,
                            "seed={seed} mode={mode:?}: synthetic view leaked into terminator"
                        );
                    });
                }
                assert_eq!(
                    use_blocks,
                    vec![def_block.expect("syn_view def present")],
                    "seed={seed} mode={mode:?}: synthetic view must stay in the same block as its sole StoreThrough consumer"
                );
            }
        }
    }
}
