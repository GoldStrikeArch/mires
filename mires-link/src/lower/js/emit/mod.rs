//! Emit operations in block order. A fused expression is consumed at its use
//! site, so the inlining plan must account for intervening effects.

mod byte_view;
mod direct_rc;
mod i128;
mod i64;
pub(in crate::lower::js) mod loop_preheader;
pub(super) mod native_map;
mod native_rc;
mod native_vec;
mod ops;
pub(in crate::lower::js) mod places;
mod sentinel;
mod soa_vec;
mod terms;

#[cfg(test)]
mod tests;

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Op, OpKind, RBlockId, RTerm, ValueId};
use mires_jsast::jsast::{self, Expr, Loc, Stmt};
use mires_object::item::JsName;
use mires_object::jir::semantic::TypeId;
use mires_runtime::rt_helper::ShimHelper;
use structurizer::{Label, Region, Scrut, SelId, TmpId};

use super::super::plan::{self, BlockPayload, CopyOperand, RScrut};
use super::{decline, shim_call, JsCx, Res};

/// Per-edge temporary carrier classification for parallel-copy cycle breakers (`CopyOperand::Temp`).
/// Scoped to a single CFG edge so temp indices never inherit stale lane state from earlier edges.
#[derive(Default)]
struct EdgeCopyTemps {
    word32: Vec<u32>,
    physical_slot: Vec<u32>,
}

pub(crate) use ops::{names_lang_fn, panic_function};

macro_rules! prefix_table_64 {
    ($p:literal) => {
        [
            concat!($p, "0"),
            concat!($p, "1"),
            concat!($p, "2"),
            concat!($p, "3"),
            concat!($p, "4"),
            concat!($p, "5"),
            concat!($p, "6"),
            concat!($p, "7"),
            concat!($p, "8"),
            concat!($p, "9"),
            concat!($p, "10"),
            concat!($p, "11"),
            concat!($p, "12"),
            concat!($p, "13"),
            concat!($p, "14"),
            concat!($p, "15"),
            concat!($p, "16"),
            concat!($p, "17"),
            concat!($p, "18"),
            concat!($p, "19"),
            concat!($p, "20"),
            concat!($p, "21"),
            concat!($p, "22"),
            concat!($p, "23"),
            concat!($p, "24"),
            concat!($p, "25"),
            concat!($p, "26"),
            concat!($p, "27"),
            concat!($p, "28"),
            concat!($p, "29"),
            concat!($p, "30"),
            concat!($p, "31"),
            concat!($p, "32"),
            concat!($p, "33"),
            concat!($p, "34"),
            concat!($p, "35"),
            concat!($p, "36"),
            concat!($p, "37"),
            concat!($p, "38"),
            concat!($p, "39"),
            concat!($p, "40"),
            concat!($p, "41"),
            concat!($p, "42"),
            concat!($p, "43"),
            concat!($p, "44"),
            concat!($p, "45"),
            concat!($p, "46"),
            concat!($p, "47"),
            concat!($p, "48"),
            concat!($p, "49"),
            concat!($p, "50"),
            concat!($p, "51"),
            concat!($p, "52"),
            concat!($p, "53"),
            concat!($p, "54"),
            concat!($p, "55"),
            concat!($p, "56"),
            concat!($p, "57"),
            concat!($p, "58"),
            concat!($p, "59"),
            concat!($p, "60"),
            concat!($p, "61"),
            concat!($p, "62"),
            concat!($p, "63"),
        ]
    };
}

const LABELS_64: [&str; 64] = prefix_table_64!("L");
const SELS_64: [&str; 64] = prefix_table_64!("$s");
const TEMPS_64: [&str; 64] = prefix_table_64!("$t");
const SPILLS_64: [&str; 64] = prefix_table_64!("$r");
const SWITCHES_64: [&str; 64] = prefix_table_64!("$sw");

/// Formats `<prefix><n>` into a `String` without `std::fmt` machinery, using static lookup tables
/// for hot prefixes in `0..64`.
pub(super) fn prefixed_u32(prefix: &str, mut n: u32) -> String {
    if n < 64 {
        let table = match prefix {
            "L" => Some(&LABELS_64),
            "$s" => Some(&SELS_64),
            "$t" => Some(&TEMPS_64),
            "$r" => Some(&SPILLS_64),
            "$sw" => Some(&SWITCHES_64),
            _ => None,
        };
        if let Some(table) = table {
            return table[n as usize].to_owned();
        }
    }
    let mut digits = [0u8; 10];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let tail = &digits[i..];
    let mut out = String::with_capacity(prefix.len() + tail.len());
    out.push_str(prefix);
    out.push_str(std::str::from_utf8(tail).expect("ASCII decimal digits"));
    out
}

/// The name of a structurizer label.
pub fn label_name(label: Label) -> String {
    prefixed_u32("L", label.0)
}

/// The name of a structurizer temporary (`emit.rs::tmp_name`).
pub fn tmp_name(tmp: TmpId) -> String {
    prefixed_u32("$s", tmp.0)
}

/// The name of a structurizer dispatch selector.
pub fn sel_name(sel: SelId) -> String {
    prefixed_u32("$s", sel.0)
}

/// The name spill register `index` would prefer, one-based: `$r1`, `$r2`, ...
///
/// Each register is a module-scope `let` the link step synthesizes as an item of its own
/// (`mires_link::plan::abi_flat::AbiPlan::spill_items`), so both the reader and the writer name it
/// the same way and the reachability walk follows it like any other reference. Preferred rather
/// than fixed because the program may already call something `$r1`, in which case the plan
/// allocates the register a name around it and hands the printer the list ([`spill_name_of`]).
pub fn spill_name(index: u32) -> String {
    prefixed_u32("$r", index)
}

/// The name the plan allocated spill register `index`, falling back to the preferred spelling
/// when there is no plan (a lowering run outside the lane driver).
pub(super) fn spill_name_of(names: &[JsName], index: u32) -> String {
    match names.get(index as usize - 1) {
        Some(name) => name.as_str().to_owned(),
        None => spill_name(index),
    }
}

/// Algebraic representation of a switch scrutinee value.
///
/// Replaces the `(tag_enum, strict_i32, sentinel_niche)` bag so conflicting combinations
/// (such as enum tag + `strict_i32`, or a sentinel niche without an enum type) are unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScrutRepr {
    /// Ordinary scalar (integer, bool, char, or invoke completion flag) scrutinee of type `ty`.
    Scalar { ty: TypeId },
    /// Unsigned 32-bit scrutinee carried in strictly signed `Int32` (`-2^31..=2^31-1`) form.
    StrictI32 { ty: TypeId },
    /// Tagged enum discriminant scrutinee (`v.TAG`, `IntTag`, `NullNiche`, or `SentinelNiche`).
    EnumTag { ty: TypeId, enum_ty: TypeId },
    /// Virtual two-variant sentinel scrutinee (`SentinelResult` / `NicheProduct`).
    SentinelNiche {
        ty: TypeId,
        enum_ty: TypeId,
        sentinel_variant: u32,
        payload_variant: u32,
        deferred_err: Option<ValueId>,
    },
    /// Scalarized 64-bit zero-niche `NullNiche` enum (`lo | hi === 0` <=> `none_variant`).
    NullNicheI64 {
        ty: TypeId,
        enum_ty: TypeId,
        none_variant: u32,
        some_variant: u32,
    },
    /// 128-bit integer scrutinee lowered as 4 normalized signed-`Int32` limbs `[l0..l3]`.
    I128Limbs { ty: TypeId },
}

impl ScrutRepr {
    /// Underlying JIR discriminant/scrutinee type.
    #[must_use]
    pub const fn ty(self) -> TypeId {
        match self {
            Self::Scalar { ty }
            | Self::StrictI32 { ty }
            | Self::EnumTag { ty, .. }
            | Self::SentinelNiche { ty, .. }
            | Self::NullNicheI64 { ty, .. }
            | Self::I128Limbs { ty } => ty,
        }
    }

    /// Returns `true` for non-enum scalar scrutinees (`Scalar` or `StrictI32`).
    #[must_use]
    pub const fn is_scalar_value(self) -> bool {
        matches!(self, Self::Scalar { .. } | Self::StrictI32 { .. })
    }
}

/// The body of one function, and the names of the temporaries its prelude has to declare.
pub fn emit(
    cx: &mut JsCx<'_>,
    region: Region<BlockPayload, RScrut>,
) -> Res<(Vec<Stmt>, Vec<String>)> {
    let null_niche_pre_exprs: Vec<(ValueId, Expr)> = cx
        .env
        .i64_analysis
        .null_niche_i64
        .slots
        .iter()
        .filter_map(|(&v, (lo, hi))| {
            let info = cx.env.i64_analysis.null_niche_i64.values.get(&v)?;
            Some((
                v,
                super::i64_pair::pack_null_niche_i64(
                    info.signed,
                    super::i64_pair::I64PairExpr::from_names(lo.clone(), hi.clone()),
                ),
            ))
        })
        .collect();
    for (v, expr) in null_niche_pre_exprs {
        cx.cache_expr(v, expr);
    }
    let vt_borrows = cx.extend_virtual_tagged_carriers();
    let direct_rc = direct_rc::DirectRcPlan::build(cx, vt_borrows);
    let mut emitter = Emitter {
        cx,
        direct_rc,
        tmps: Vec::new(),
        sels: Vec::new(),
        next_switch_label: 0,
    };
    let body = emitter.region(region)?;
    let max_id = emitter.tmps.len().max(emitter.sels.len());
    let mut tmps: Vec<String> =
        Vec::with_capacity(max_id + emitter.cx.env.i64_analysis.null_niche_i64.hi_decls.len());
    for id in 0..max_id {
        let has_tmp = emitter.tmps.get(id).copied().flatten();
        let has_sel = emitter.sels.get(id).copied().unwrap_or(false);
        debug_assert!(
            !(has_tmp.is_some() && has_sel),
            "dispatch selector SelId({id}) collides with scrutinee temporary id",
        );
        if let Some(scrut) = has_tmp {
            let base = tmp_name(TmpId(id as u32));
            if matches!(scrut, ScrutRepr::I128Limbs { .. }) {
                tmps.extend(super::i128_limbs::limb_names(&base));
            } else if scrut.is_scalar_value() && emitter.cx.is_i64_ty(scrut.ty()) {
                let (lo, hi) = super::i64_pair::pair_names(&base);
                tmps.push(lo);
                tmps.push(hi);
            } else {
                tmps.push(base);
            }
        } else if has_sel {
            tmps.push(sel_name(SelId(id as u32)));
        }
    }
    tmps.extend(
        emitter
            .cx
            .env
            .i64_analysis
            .null_niche_i64
            .hi_decls
            .iter()
            .cloned(),
    );
    Ok((body, tmps))
}

struct Emitter<'a, 'b> {
    cx: &'a mut JsCx<'b>,
    direct_rc: direct_rc::DirectRcPlan,
    /// Every bound scrutinee temporary the tree names (dense by `TmpId`), with the scrutinee
    /// representation tests read back.
    tmps: Vec<Option<ScrutRepr>>,
    /// Every dispatch selector variable the tree names (dense by `SelId`).
    sels: Vec<bool>,
    next_switch_label: u32,
}

impl Emitter<'_, '_> {
    #[inline]
    pub(super) fn record_tmp(&mut self, tmp: TmpId, repr: ScrutRepr) {
        let idx = tmp.0 as usize;
        if idx >= self.tmps.len() {
            self.tmps.resize(idx + 1, None);
        }
        self.tmps[idx] = Some(repr);
    }

    #[inline]
    pub(super) fn record_sel(&mut self, sel: SelId) {
        let idx = sel.0 as usize;
        if idx >= self.sels.len() {
            self.sels.resize(idx + 1, false);
        }
        self.sels[idx] = true;
    }

    pub(super) fn region(&mut self, region: Region<BlockPayload, RScrut>) -> Res<Vec<Stmt>> {
        let cap = match &region {
            Region::Seq(regions) => regions.len(),
            Region::Block(BlockPayload::Block { op_count, .. }) => *op_count as usize,
            _ => 1,
        };
        let mut out = Vec::with_capacity(cap);
        self.region_into(region, &mut out)?;
        Ok(out)
    }

    fn region_into(
        &mut self,
        region: Region<BlockPayload, RScrut>,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        match region {
            Region::Seq(regions) => {
                out.reserve(regions.len());
                for region in regions {
                    let before = out.len();
                    self.region_into(region, out)?;
                    if out.len() > before
                        && matches!(
                            out.iter().rev().find(|s| !matches!(s, Stmt::Loc(_))),
                            Some(Stmt::Return(_))
                        )
                    {
                        break;
                    }
                }
            }
            Region::Block(payload) => self.cx.payload_into(&payload, &self.direct_rc, out)?,
            Region::Labeled { label, body } => {
                let body = self.region(*body)?;
                out.push(jsast::labeled(label_name(label), Stmt::Block(body)));
            }
            Region::Loop { label, body } => self.loop_into(label, *body, out)?,
            Region::LetTmp { tmp, value } => {
                let loc = self.scrutinee_loc(&Scrut::Payload(value));
                let scrut = self.cx.scrut_repr(&value);
                if matches!(scrut, ScrutRepr::I128Limbs { .. }) {
                    if let RScrut::Value { value: val_id, .. } = value {
                        let mut setup = Vec::new();
                        let limbs = self.cx.limbs_of_stmts(&mut setup, val_id)?;
                        self.record_tmp(tmp, scrut);
                        let dst = super::i128_limbs::limb_names(&tmp_name(tmp));
                        if let Some(loc) = loc {
                            out.push(Stmt::Loc(loc));
                        }
                        out.extend(setup);
                        super::i128_limbs::emit_assign_limbs(
                            self.cx,
                            out,
                            [&dst[0], &dst[1], &dst[2], &dst[3]],
                            limbs,
                        );
                        return Ok(());
                    }
                }
                if scrut.is_scalar_value() && self.cx.is_i64_ty(scrut.ty()) {
                    if let RScrut::Value { value: val_id, .. } = value {
                        if self.cx.is_i64_pair_value(val_id) {
                            let (lo, hi) = self.cx.pair_of(val_id)?.into_pair();
                            self.record_tmp(tmp, scrut);
                            let (dst_lo, dst_hi) = super::i64_pair::pair_names(&tmp_name(tmp));
                            if let Some(loc) = loc {
                                out.push(Stmt::Loc(loc));
                            }
                            out.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_lo), lo));
                            out.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst_hi), hi));
                            return Ok(());
                        }
                    }
                }
                let (expr, ty) = self.cx.scrutinee(&value)?;
                self.record_tmp(tmp, ty);
                if let Some(loc) = loc {
                    out.push(Stmt::Loc(loc));
                }
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(tmp_name(tmp)),
                    expr,
                ));
            }
            Region::If {
                scrut,
                test,
                then_,
                else_,
            } => self.if_into(scrut, test, *then_, *else_, out)?,
            Region::Switch {
                scrut,
                arms,
                default,
                label,
            } => self.switch_into(scrut, arms, *default, label, out)?,
            Region::Dispatch {
                sel,
                label,
                cases,
                trailing_break,
            } => out.push(self.dispatch(sel, label, cases, trailing_break)?),
            Region::SetSel { sel, case } => {
                self.record_sel(sel);
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(sel_name(sel)),
                    jsast::num(case.0),
                ));
            }
            Region::Break(label) => out.push(Stmt::Break(label.map(label_name))),
            Region::Continue(label) => out.push(Stmt::Continue(label.map(label_name))),
            Region::Return => {
                if self.cx.state.skip_next_return {
                    self.cx.state.skip_next_return = false;
                } else {
                    out.push(self.cx.return_stmt()?);
                }
            }
            Region::Unreachable => {
                if !matches!(
                    out.iter().rev().find(|s| !matches!(s, Stmt::Loc(_))),
                    Some(Stmt::Throw(_))
                ) {
                    out.push(jsast::throw_abort("mires: entered unreachable code"));
                }
            }
            Region::Throw if self.cx.has_invoke() => {}
            Region::Throw => out.push(jsast::throw_abort("mires: unwinding is not supported")),
        }
        Ok(())
    }

    fn loop_into(
        &mut self,
        label: Option<Label>,
        body: Region<BlockPayload, RScrut>,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let guard = if self.cx.opts.is_optimized() {
            Some(loop_preheader::enter_loop(self.cx, &body, out)?)
        } else {
            None
        };
        let body_res = self.region(body);
        if let Some(guard) = guard {
            loop_preheader::exit_loop(self.cx, guard);
        }
        let mut body = body_res?;
        // A marker-only body belongs to the executable empty loop itself.
        if body.iter().all(|stmt| matches!(stmt, Stmt::Loc(_))) {
            out.append(&mut body);
            out.push(maybe_labeled_loop(label, Vec::new()));
            return Ok(());
        }
        match as_while(&mut body) {
            Some((test, inner)) => {
                // `as_while` leaves the condition's leading source markers in `body`.
                let statement = match label {
                    Some(label) => jsast::labeled(label_name(label), jsast::while_(test, inner)),
                    None => jsast::while_(test, inner),
                };
                out.append(&mut body);
                out.push(statement);
            }
            None => out.push(maybe_labeled_loop(label, body)),
        }
        Ok(())
    }
}

fn maybe_labeled_loop(label: Option<Label>, body: Vec<Stmt>) -> Stmt {
    match label {
        Some(label) => jsast::loop_forever(label_name(label), body),
        None => Stmt::LoopForever(body),
    }
}

/// The test and body of a `for (;;)` that is really a `while` (`emit.rs::as_while`).
fn as_while(body: &mut Vec<Stmt>) -> Option<(Expr, Vec<Stmt>)> {
    if body
        .iter()
        .filter(|stmt| !matches!(stmt, Stmt::Loc(_)))
        .count()
        != 1
    {
        return None;
    }
    match body.pop()? {
        Stmt::If(test, then, Some(els))
            if matches!(els.as_slice(), [Stmt::Break(None)]) && !then.is_empty() =>
        {
            Some((test, then))
        }
        other => {
            body.push(other);
            None
        }
    }
}

impl<'a> JsCx<'a> {
    /// Appends the statements of one block payload directly into `out`, avoiding per-op and
    /// per-block temporary `Vec<Stmt>` heap allocations.
    fn payload_into(
        &mut self,
        payload: &BlockPayload,
        direct_rc: &direct_rc::DirectRcPlan,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        self.state.mul128_u16_halves.clear();
        let start_len = out.len();
        let emit_locs = self.emit_locs();
        let mut last: Option<Loc> = None;
        if let BlockPayload::Block { id, op_count, .. } = *payload {
            if self.is_eliminated_sentinel_return_block(id) {
                self.state.skip_next_return = true;
                return Ok(());
            }
            out.reserve(op_count as usize);
            let has_fresh_allocs = !self.plan.fresh_allocs.is_empty();
            let has_invoke = self.has_invoke();
            if let Some(start_cells) = self.state.boxed_cell_inits.at_block_start.get(&id).cloned()
            {
                for cell in start_cells {
                    let cell_name = self.cell_name(cell)?;
                    let cell_ty = self.cell_ty(cell)?;
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(cell_name),
                        super::boxed_cell_empty_init(self.table, cell_ty),
                    ));
                }
            }
            let has_before_op_cells = !self.state.boxed_cell_inits.before_op.is_empty();
            let has_fold_store_cells = !self.state.boxed_cell_inits.fold_store.is_empty();
            for index in 0..op_count {
                if has_before_op_cells {
                    if let Some(cells) = self
                        .state
                        .boxed_cell_inits
                        .before_op
                        .get(&(id, index))
                        .cloned()
                    {
                        for cell in cells {
                            let cell_name = self.cell_name(cell)?;
                            let cell_ty = self.cell_ty(cell)?;
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name),
                                super::boxed_cell_empty_init(self.table, cell_ty),
                            ));
                        }
                    }
                }
                let op = self.op(id, index)?;
                self.state.cur_op_loc = Some((id, index));
                self.at(super::super::plan::origin_opt(op.origin));
                if has_invoke && self.func.blocks[id].is_invoke_op(index as usize) {
                    let mut body = Vec::new();
                    self.mark(&mut body, &mut None, self.op_loc(op));
                    match op.kind {
                        OpKind::CellAlloc(cell)
                            if has_fresh_allocs
                                && self.plan.fresh_allocs.contains(&(id, index)) =>
                        {
                            if !direct_rc.try_emit_op(self, op, (id, index as usize), &mut body)? {
                                body.extend(self.fresh_container(cell)?);
                            }
                        }
                        _ => {
                            if !direct_rc.try_emit_op(self, op, (id, index as usize), &mut body)? {
                                self.op_stmts_into(op, &mut body)?;
                            }
                        }
                    }
                    let (success, exception, binding) = self
                        .plan
                        .invoke
                        .as_ref()
                        .and_then(|inv| inv.for_block(id))
                        .ok_or_else(|| {
                            decline(OpClass::Terminator, "invoke control names missing")
                        })?;
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(success),
                        jsast::num(1.0),
                    ));
                    let mut handler = vec![jsast::if_(
                        shim_call(ShimHelper::IsAbort, vec![jsast::id(binding)]),
                        vec![jsast::throw(jsast::id(binding))],
                    )];
                    if self.plans.track_panic_unwind {
                        handler.push(jsast::expr_stmt(shim_call(
                            ShimHelper::UnwindEnter,
                            vec![jsast::id(binding)],
                        )));
                    }
                    handler.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(exception),
                        jsast::id(binding),
                    ));
                    handler.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(success),
                        jsast::num(0.0),
                    ));
                    self.mark(out, &mut last, self.op_loc(op));
                    out.push(Stmt::TryCatch {
                        body,
                        binding: binding.to_owned(),
                        handler,
                    });
                    continue;
                }
                let before = out.len();
                if !direct_rc.try_emit_op(self, op, (id, index as usize), out)? {
                    match op.kind {
                        OpKind::CellAlloc(cell)
                            if has_fresh_allocs
                                && self.plan.fresh_allocs.contains(&(id, index)) =>
                        {
                            out.extend(self.fresh_container(cell)?);
                        }
                        OpKind::CellStore { cell, v }
                            if has_fold_store_cells
                                && self.state.boxed_cell_inits.fold_store.get(&(id, index))
                                    == Some(&cell) =>
                        {
                            let value = self.expr_of(v)?;
                            let cell_name = self.cell_name(cell)?;
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name),
                                jsast::array(vec![value]),
                            ));
                        }
                        _ => self.op_stmts_into(op, out)?,
                    }
                }
                if emit_locs && out.len() > before {
                    if let Some(loc) = self.op_loc(op) {
                        if last.as_ref() != Some(&loc) {
                            last = Some(loc.clone());
                            out.insert(before, Stmt::Loc(loc));
                        }
                    }
                }
            }
            // What the block's terminator runs before it transfers control: a thrown value, and the
            // returned value parked for the `Region::Return` that follows.
            self.state.cur_op_loc = None;
            let before = out.len();
            self.term_stmts_into(id, out)?;
            if emit_locs && out.len() > before {
                if let Some(loc) = self.term_loc(id) {
                    if last.as_ref() != Some(&loc) {
                        last = Some(loc.clone());
                        out.insert(before, Stmt::Loc(loc));
                    }
                }
            }
            self.state.emitted_blocks.insert(id);
        }
        if let Some(edge) = payload.edge() {
            if let Some(ret_stmt) = self.try_emit_trivial_sentinel_return_edge(edge)? {
                if emit_locs {
                    if let Some(copies) = self.plan.copies.get(&edge) {
                        if let Some(CopyOperand::Value(value)) = copies.first().map(|c| c.src) {
                            if self.is_inline(value) {
                                let loc = self.def_of(value).and_then(|op| self.op_loc(op));
                                self.mark(out, &mut last, loc);
                            }
                        }
                    }
                }
                out.push(ret_stmt);
            } else if let Some(copies) = self.plan.copies.get(&edge) {
                let mut temps = EdgeCopyTemps::default();
                for copy in copies {
                    // An expression fused into an edge assignment has no standalone op marker.
                    // Keep its definition's source, including an imported provider's origin.
                    if emit_locs {
                        if let CopyOperand::Value(value) = copy.src {
                            if self.is_inline(value) {
                                let loc = self.def_of(value).and_then(|op| self.op_loc(op));
                                self.mark(out, &mut last, loc);
                            }
                        }
                    }
                    self.emit_edge_copy(*copy, &mut temps, out)?;
                }
            }
        }
        if emit_locs {
            while out.len() > start_len && matches!(out.last(), Some(Stmt::Loc(_))) {
                out.pop();
            }
            // An empty self-loop still executes its backedge. Its marker belongs
            // on the recovered loop header rather than an absent body statement.
            if out.len() == start_len {
                if let BlockPayload::Block { id: block, .. } = *payload {
                    if matches!(&self.func.blocks[block].term, RTerm::Goto(target) if target.block == block)
                    {
                        self.mark(out, &mut last, self.term_loc(block));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `v` is physically carried as two plain scalar locals (`v$buf`, `v$off`) with no
    /// skipped pair-array or scalar-entry declaration overriding its binding.
    pub(super) fn is_plain_physical_slot_local(&self, v: ValueId) -> bool {
        self.plan.physical_slots.contains(&v)
            && !self.pair_arrays().is_skipped_decl(v)
            && !self.is_skipped_scalar_entry_decl(v)
    }

    fn is_const_unit_slot_value(&self, mut v: ValueId) -> bool {
        for _ in 0..4 {
            if self
                .func
                .values
                .get(v)
                .is_none_or(|d| d.carrier != mires_jir_ssa::repr::Carrier::Baseline)
            {
                return false;
            }
            let Some(op) = self.def_of(v) else {
                return false;
            };
            match &op.kind {
                OpKind::Const(mires_object::jir::semantic::ConstTree::Unit) => return true,
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                _ => return false,
            }
        }
        false
    }

    fn try_emit_physical_lane_edge_copy(
        &mut self,
        copy: plan::EdgeCopy,
        temps: &mut EdgeCopyTemps,
        out: &mut Vec<Stmt>,
    ) -> Res<bool> {
        if self.plan.physical_slices.is_empty() && self.plan.physical_slots.is_empty() {
            return Ok(false);
        }
        if !self.plan.physical_slots.is_empty() {
            if let (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) = (copy.dst, copy.src) {
                if self.is_plain_physical_slot_local(src_v) && self.byte_view(src_v).is_none() {
                    let tmp_buf = self.copy_operand_name(copy.dst)?;
                    let tmp_off = self.copy_temp_lane_var(tmp_idx, 1);
                    let Some(src_name) = self.name_of(src_v) else {
                        return Err(decline(
                            OpClass::Rvalue,
                            format!("physical slot {} has no name", src_v.0),
                        ));
                    };
                    if !temps.physical_slot.contains(&tmp_idx) {
                        temps.physical_slot.push(tmp_idx);
                    }
                    temps.word32.retain(|&idx| idx != tmp_idx);
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(tmp_buf),
                        jsast::id(format!("{src_name}$buf")),
                    ));
                    out.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(tmp_off),
                        jsast::id(format!("{src_name}$off")),
                    ));
                    return Ok(true);
                }
            }
        }
        let CopyOperand::Value(value) = copy.dst else {
            return Ok(false);
        };
        if !self.plan.physical_slices.is_empty() && self.plan.physical_slices.contains(&value) {
            let (src, may_be_undef) = match copy.src {
                CopyOperand::Value(v) => (self.expr_of(v)?, self.ssa_value_may_be_undef_dummy(v)),
                CopyOperand::Temp(_) => (jsast::id(self.copy_operand_name(copy.src)?), true),
            };
            out.extend(self.assign_physical_slice(value, src, may_be_undef)?);
            return Ok(true);
        }
        if !self.plan.physical_slots.is_empty() && self.plan.physical_slots.contains(&value) {
            let (src, may_be_undef) = if let Some(bv) = self.byte_view(value) {
                match copy.src {
                    CopyOperand::Value(v) => (
                        mires_jsast::ptr::slot(
                            self.byte_view_base_expr(bv, value)?,
                            self.byte_view_off_expr(v)?,
                        ),
                        false,
                    ),
                    CopyOperand::Temp(_) => (jsast::id(self.copy_operand_name(copy.src)?), true),
                }
            } else {
                match copy.src {
                    CopyOperand::Value(v) if self.is_plain_physical_slot_local(v) => {
                        (self.expr_of(v)?, false)
                    }
                    CopyOperand::Value(v) if self.is_const_unit_slot_value(v) => {
                        (jsast::undefined(), false)
                    }
                    CopyOperand::Value(v) => {
                        (self.expr_of(v)?, self.ssa_value_may_be_undef_dummy(v))
                    }
                    CopyOperand::Temp(tmp_idx) if temps.physical_slot.contains(&tmp_idx) => {
                        let tmp_off = self.copy_temp_lane_var(tmp_idx, 1);
                        (
                            mires_jsast::ptr::slot(
                                jsast::id(self.copy_operand_name(copy.src)?),
                                jsast::id(tmp_off),
                            ),
                            false,
                        )
                    }
                    CopyOperand::Temp(_) => (jsast::id(self.copy_operand_name(copy.src)?), true),
                }
            };
            out.extend(self.assign_physical_slot(value, src, may_be_undef)?);
            return Ok(true);
        }
        Ok(false)
    }

    fn emit_edge_copy(
        &mut self,
        copy: plan::EdgeCopy,
        temps: &mut EdgeCopyTemps,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        if self.try_emit_physical_lane_edge_copy(copy, temps, out)? {
            return Ok(());
        }
        if let CopyOperand::Temp(tmp_idx) = copy.dst {
            temps.physical_slot.retain(|&idx| idx != tmp_idx);
        }
        if self.has_i64_values() {
            let dst_is_i64 = match copy.dst {
                CopyOperand::Value(v) => self.is_i64_pair_value(v),
                CopyOperand::Temp(_) => false,
            };
            let src_is_i64 = match copy.src {
                CopyOperand::Value(v) => self.is_i64_pair_value(v),
                CopyOperand::Temp(_) => false,
            };
            if dst_is_i64 || src_is_i64 {
                let dst_base = self.copy_operand_name(copy.dst)?;
                let (dst_lo, dst_hi) = super::i64_pair::pair_names(&dst_base);
                let src_pair = match copy.src {
                    CopyOperand::Value(v) => self.pair_of(v)?,
                    CopyOperand::Temp(_) => {
                        let src_base = self.copy_operand_name(copy.src)?;
                        let (slo, shi) = super::i64_pair::pair_names(&src_base);
                        super::i64_pair::I64PairExpr::from_names(slo, shi)
                    }
                };
                let mut pair_stmts = Vec::new();
                super::i64_pair::emit_assign_pair(
                    self,
                    &mut pair_stmts,
                    &dst_lo,
                    &dst_hi,
                    src_pair,
                );
                out.extend(pair_stmts);
                return Ok(());
            }
        }
        if self.has_i128_limbs() {
            let dst_is_i128 =
                matches!(copy.dst, CopyOperand::Value(v) if self.is_i128_limbs_value(v));
            let temp_from_i128 = matches!(copy.dst, CopyOperand::Temp(_))
                && matches!(copy.src, CopyOperand::Value(v) if self.is_i128_limbs_value(v));
            if dst_is_i128 || temp_from_i128 {
                let dst_base = self.copy_operand_name(copy.dst)?;
                let dst = super::i128_limbs::limb_names(&dst_base);
                let mut limb_stmts = Vec::new();
                let src_limbs = match copy.src {
                    CopyOperand::Value(v) => self.limbs_of_stmts(&mut limb_stmts, v)?,
                    CopyOperand::Temp(_) => {
                        let src_base = self.copy_operand_name(copy.src)?;
                        super::i128_limbs::I128LimbsExpr::from_names(super::i128_limbs::limb_names(
                            &src_base,
                        ))
                    }
                };
                super::i128_limbs::emit_assign_limbs(
                    self,
                    &mut limb_stmts,
                    [&dst[0], &dst[1], &dst[2], &dst[3]],
                    src_limbs,
                );
                out.extend(limb_stmts);
                return Ok(());
            }
        }
        if !self.env.i64_analysis.null_niche_i64.values.is_empty() {
            let is_null_niche_copy = match (copy.dst, copy.src) {
                (CopyOperand::Value(d), _) => self.is_null_niche_i64_value(d),
                (CopyOperand::Temp(_), CopyOperand::Value(s)) => self.is_null_niche_i64_value(s),
                (CopyOperand::Temp(_), CopyOperand::Temp(_)) => false,
            };
            if is_null_niche_copy {
                let (dst_lo, dst_hi) = match copy.dst {
                    CopyOperand::Value(d) => self.null_niche_slot_names(d)?,
                    CopyOperand::Temp(tmp_idx) => (
                        self.copy_operand_name(copy.dst)?,
                        self.copy_temp_lane_var(tmp_idx, 1),
                    ),
                };
                let src_pair = match copy.src {
                    CopyOperand::Value(s) => self.null_niche_pair_of(s)?,
                    CopyOperand::Temp(tmp_idx) => super::i64_pair::I64PairExpr::from_names(
                        self.copy_operand_name(copy.src)?,
                        self.copy_temp_lane_var(tmp_idx, 1),
                    ),
                };
                let mut pair_stmts = Vec::new();
                super::i64_pair::emit_assign_pair(
                    self,
                    &mut pair_stmts,
                    &dst_lo,
                    &dst_hi,
                    src_pair,
                );
                out.extend(pair_stmts);
                return Ok(());
            }
        }
        self.ensure_virtual_carriers();
        if self.state.has_special_values() && self.try_emit_edge_copy_special(copy, out)? {
            return Ok(());
        }
        let dst = self.copy_operand_name(copy.dst)?;
        let src = match (copy.dst, copy.src) {
            (CopyOperand::Value(dst_val), CopyOperand::Value(v))
                if self
                    .byte_view(dst_val)
                    .is_some_and(super::ByteView::is_thin_ptr) =>
            {
                self.byte_view_off_expr(v)?
            }
            (CopyOperand::Value(dst_val), CopyOperand::Value(v)) if self.is_word32_u32(dst_val) => {
                self.word32_of(v)?.into_expr()
            }
            (CopyOperand::Temp(tmp_idx), CopyOperand::Value(v)) => {
                if self.is_word32_u32(v) {
                    if !temps.word32.contains(&tmp_idx) {
                        temps.word32.push(tmp_idx);
                    }
                    self.expr_of_raw(v)?
                } else {
                    temps.word32.retain(|&idx| idx != tmp_idx);
                    self.expr_of(v)?
                }
            }
            (CopyOperand::Value(dst_val), CopyOperand::Temp(tmp_idx)) => {
                let tmp_id = jsast::id(self.copy_operand_name(copy.src)?);
                let tmp_is_w32 = temps.word32.contains(&tmp_idx);
                let dst_is_w32 = self.is_word32_u32(dst_val);
                match (dst_is_w32, tmp_is_w32) {
                    (true, true) | (false, false) => tmp_id,
                    (true, false) => {
                        super::word32::Word32Expr::coerce_from_expr(tmp_id).into_expr()
                    }
                    (false, true) => super::word32::Word32Expr::from_raw(tmp_id)
                        .into_uint32()
                        .into_expr(),
                }
            }
            (CopyOperand::Temp(dst_idx), CopyOperand::Temp(src_idx)) => {
                if temps.word32.contains(&src_idx) {
                    if !temps.word32.contains(&dst_idx) {
                        temps.word32.push(dst_idx);
                    }
                } else {
                    temps.word32.retain(|&idx| idx != dst_idx);
                }
                jsast::id(self.copy_operand_name(copy.src)?)
            }
            (_, CopyOperand::Value(v)) => self.expr_of(v)?,
        };
        let src = if let CopyOperand::Value(dst_val) = copy.dst {
            if self.is_soa_boxed_value(dst_val) {
                if let Some(layout) = self.soa_layout(self.ty_of(dst_val)?) {
                    self.soa_box_one_expr(layout, src, out)
                } else {
                    src
                }
            } else {
                src
            }
        } else {
            src
        };
        out.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), src));
        Ok(())
    }

    fn try_emit_edge_copy_special(
        &mut self,
        copy: plan::EdgeCopy,
        out: &mut Vec<Stmt>,
    ) -> Res<bool> {
        let anchor = match (copy.dst, copy.src) {
            (CopyOperand::Value(v), _) | (CopyOperand::Temp(_), CopyOperand::Value(v)) => v,
            (CopyOperand::Temp(_), CopyOperand::Temp(_)) => return Ok(false),
        };
        match self.state.special_value(anchor) {
            Some(super::SpecialValueRepr::VirtualSentinel(vs)) => {
                let vs = vs.clone();
                let shares_err = vs.shape.shares_err_slot();
                let ok_lanes = vs.shape.ok_lanes() as usize;
                match (copy.dst, copy.src) {
                    (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                        let super::VirtualSentinelRep::Slot {
                            lane_vars, err_var, ..
                        } = vs.rep
                        else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual sentinel edge copy target has no slot",
                            ));
                        };
                        out.extend(self.emit_assign_virtual_sentinel(
                            &lane_vars,
                            err_var.as_deref(),
                            shares_err,
                            src_v,
                        )?);
                        return Ok(true);
                    }
                    (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) => {
                        let mut dst_lanes = Vec::with_capacity(ok_lanes);
                        dst_lanes.push(self.copy_operand_name(copy.dst)?);
                        for lane_idx in 1..ok_lanes {
                            dst_lanes.push(self.copy_temp_lane_var(tmp_idx, lane_idx));
                        }
                        let dst_err = if shares_err {
                            Some(dst_lanes[1].clone())
                        } else {
                            vs.shape
                                .err_field
                                .map(|_| self.copy_temp_lane_var(tmp_idx, ok_lanes))
                        };
                        out.extend(self.emit_assign_virtual_sentinel(
                            &dst_lanes,
                            dst_err.as_deref(),
                            shares_err,
                            src_v,
                        )?);
                        return Ok(true);
                    }
                    (CopyOperand::Value(_), CopyOperand::Temp(tmp_idx)) => {
                        let super::VirtualSentinelRep::Slot {
                            lane_vars, err_var, ..
                        } = vs.rep
                        else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual sentinel edge copy target has no slot",
                            ));
                        };
                        let src_val = jsast::id(self.copy_operand_name(copy.src)?);
                        out.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lane_vars[0].clone()),
                            src_val,
                        ));
                        for (lane_idx, dst_var) in lane_vars.iter().enumerate().skip(1) {
                            let src_var = self.copy_temp_lane_var(tmp_idx, lane_idx);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst_var.clone()),
                                jsast::id(src_var),
                            ));
                        }
                        if !shares_err {
                            if let Some(de) = err_var {
                                let src_err = jsast::id(self.copy_temp_lane_var(tmp_idx, ok_lanes));
                                out.push(jsast::assign_stmt(
                                    jsast::AssignTarget::ident(de),
                                    src_err,
                                ));
                            }
                        }
                        return Ok(true);
                    }
                    (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                }
            }
            Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                let vnp = vnp.clone();
                match (copy.dst, copy.src) {
                    (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                        let super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual niche product edge copy target has no slot",
                            ));
                        };
                        out.extend(self.emit_assign_virtual_niche_product(&lane_vars, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) => {
                        let lane_count = vnp.shape.fields() as usize;
                        let mut dst_lanes = Vec::with_capacity(lane_count);
                        dst_lanes.push(self.copy_operand_name(copy.dst)?);
                        for lane_idx in 1..lane_count {
                            dst_lanes.push(self.copy_temp_lane_var(tmp_idx, lane_idx));
                        }
                        out.extend(self.emit_assign_virtual_niche_product(&dst_lanes, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Value(_), CopyOperand::Temp(tmp_idx)) => {
                        let super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual niche product edge copy target has no slot",
                            ));
                        };
                        let src_primary = jsast::id(self.copy_operand_name(copy.src)?);
                        out.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lane_vars[0].clone()),
                            src_primary,
                        ));
                        for (lane_idx, dst_var) in lane_vars.iter().enumerate().skip(1) {
                            let src_var = self.copy_temp_lane_var(tmp_idx, lane_idx);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst_var.clone()),
                                jsast::id(src_var),
                            ));
                        }
                        return Ok(true);
                    }
                    (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                }
            }
            Some(super::SpecialValueRepr::VirtualTagged(vt)) => {
                let vt = vt.clone();
                match (copy.dst, copy.src) {
                    (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                        let super::VirtualTaggedRep::Slot { lane_vars } = vt.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual tagged edge copy target has no slot",
                            ));
                        };
                        out.extend(self.emit_assign_virtual_tagged(&lane_vars, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) => {
                        let lane_count = 1 + vt.shape.payload_lanes as usize;
                        let mut dst_lanes = Vec::with_capacity(lane_count);
                        dst_lanes.push(self.copy_operand_name(copy.dst)?);
                        for lane_idx in 1..lane_count {
                            dst_lanes.push(self.copy_temp_lane_var(tmp_idx, lane_idx));
                        }
                        out.extend(self.emit_assign_virtual_tagged(&dst_lanes, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Value(_), CopyOperand::Temp(tmp_idx)) => {
                        let super::VirtualTaggedRep::Slot { lane_vars } = vt.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual tagged edge copy target has no slot",
                            ));
                        };
                        let src_primary = jsast::id(self.copy_operand_name(copy.src)?);
                        out.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lane_vars[0].clone()),
                            src_primary,
                        ));
                        for (lane_idx, dst_var) in lane_vars.iter().enumerate().skip(1) {
                            let src_var = self.copy_temp_lane_var(tmp_idx, lane_idx);
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(dst_var.clone()),
                                jsast::id(src_var),
                            ));
                        }
                        return Ok(true);
                    }
                    (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                }
            }
            Some(super::SpecialValueRepr::VirtualByValueOptRef(vb)) => {
                let vb = vb.clone();
                match (copy.dst, copy.src) {
                    (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                        let super::VirtualByValueOptRefRep::Slot { val_var } = vb.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual by-value opt ref edge copy target has no slot",
                            ));
                        };
                        out.extend(self.emit_assign_virtual_by_value_opt_ref(&val_var, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Temp(_), CopyOperand::Value(src_v)) => {
                        let dst_val = self.copy_operand_name(copy.dst)?;
                        out.extend(self.emit_assign_virtual_by_value_opt_ref(&dst_val, src_v)?);
                        return Ok(true);
                    }
                    (CopyOperand::Value(_), CopyOperand::Temp(_)) => {
                        let super::VirtualByValueOptRefRep::Slot { val_var } = vb.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual by-value opt ref edge copy target has no slot",
                            ));
                        };
                        let src_val = jsast::id(self.copy_operand_name(copy.src)?);
                        out.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(val_var),
                            src_val,
                        ));
                        return Ok(true);
                    }
                    (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                }
            }
            _ => {}
        }
        Ok(false)
    }

    /// The name a copy operand is assigned through.
    fn copy_operand_name(&self, operand: CopyOperand) -> Res<String> {
        match operand {
            CopyOperand::Value(v) => self.name_of(v).map(str::to_owned).ok_or_else(|| {
                decline(
                    OpClass::Terminator,
                    format!("copy of unnamed value {}", v.0),
                )
            }),
            CopyOperand::Temp(index) => self
                .plan
                .copy_temps
                .get(index as usize)
                .cloned()
                .ok_or_else(|| {
                    decline(
                        OpClass::Terminator,
                        format!("copy temporary {index} is not in the plan"),
                    )
                }),
        }
    }

    /// Appends the marker for `loc`, unless it would repeat the last one.
    fn mark(&self, out: &mut Vec<Stmt>, last: &mut Option<Loc>, loc: Option<Loc>) {
        let Some(loc) = loc else { return };
        if last.as_ref() == Some(&loc) {
            return;
        }
        out.push(Stmt::Loc(loc.clone()));
        *last = Some(loc);
    }

    fn op_loc(&self, op: &Op) -> Option<Loc> {
        self.loc_of(super::super::plan::origin_opt(op.origin))
    }

    /// The op at `(block, index)`.
    fn op(&self, block: RBlockId, index: u32) -> Res<&'a Op> {
        self.func
            .blocks
            .get(block)
            .and_then(|block| block.op(index as usize))
            .ok_or_else(|| {
                decline(
                    OpClass::Other,
                    format!("op {index} of block {} is out of range", block.0),
                )
            })
    }

    /// The `Loc` of a block's terminator, through the origin table's terminator row.
    fn term_loc(&self, block: RBlockId) -> Option<Loc> {
        if !self.emit_locs() {
            return None;
        }
        let origins = self.origins?;
        let origin = origins
            .terminators
            .get(crate::jir::semantic::BlockId(block.0))?;
        self.loc_of(super::super::plan::origin_opt(*origin))
    }
}
