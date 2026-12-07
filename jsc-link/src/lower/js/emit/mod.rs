//! The region tree as JavaScript statements, and the ops of one block as the statements and
//! expressions they become (v1 `backend/src/emit.rs` plus the statement half of `base.rs`).
//!
//! # Ops
//!
//! A block's payload is its ops in order. An op whose result the plan inlined becomes an
//! expression cached on the context and consumed at its use site (`JsCx::expr_of`); every other
//! value-producing op is an assignment to its `let` name (declared once in the prelude, as v1
//! declares every local); an effect is a statement. Every op is preceded by the `Stmt::Loc` marker
//! of its origin under `js-source-map=on`, deduplicated per block exactly as v1 `names.rs::Locs`.
//!
//! # Regions
//!
//! Labels are `L0..`, structurizer temporaries `$s0..`; tests are spelled by [`Emitter::test`]
//! with the sign-bias decode over `TypeTable::int_info`; a switch on a tag enum spells its cases
//! as variant names.
//!
//! # Module layout
//!
//! - `mod.rs`: naming helpers, [`ScrutRepr`], [`Emitter`] driver, block payload & edge copies.
//! - `terms.rs`: branches, switches, dispatch loops, scrutinees, terminators, and returns.
//! - `ops.rs`: general value/effect/call ops, assertions, and panic lang-item helpers.
//! - `places.rs`: field/SoA/union/deref/slice-view/ptr-to-int/physical-lane/`SetField`/`StoreThrough`.
//! - `i64.rs`: 64-bit integer pairs, pair arrays, fused div/rem, and `NullNicheI64` lowering.
//! - `byte_view.rs`: closed byte-string view (`js-str=bytes`) lowering.
//! - `sentinel.rs`: virtual `SentinelResult` and `NicheProduct` flat-ABI lowering.

mod byte_view;
mod i64;
mod ops;
mod places;
mod sentinel;
mod terms;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{Op, OpKind, RBlockId, RTerm, ValueId};
use mires_jsast::jsast::{self, Expr, Loc, Stmt};
use rcgjs_object::item::JsName;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::semantic::TypeId;
use structurizer::{Label, Region, Scrut, SelId, TmpId};

use super::super::plan::{self, BlockPayload, CopyOperand, RScrut};
use super::{decline, shim_call, JsCx, Res};

pub(crate) use ops::{names_lang_fn, panic_function};

/// The name of a structurizer label.
pub fn label_name(label: Label) -> String {
    format!("L{}", label.0)
}

/// The name of a structurizer temporary (`emit.rs::tmp_name`).
pub fn tmp_name(tmp: TmpId) -> String {
    format!("$s{}", tmp.0)
}

/// The name of a structurizer dispatch selector.
pub fn sel_name(sel: SelId) -> String {
    format!("$s{}", sel.0)
}

/// The name spill register `index` would prefer, one-based: `$r1`, `$r2`, ...
///
/// Each register is a module-scope `let` the link step synthesizes as an item of its own
/// (`jsc_link::plan::abi_flat::AbiPlan::spill_items`), so both the reader and the writer name it
/// the same way and the reachability walk follows it like any other reference. Preferred rather
/// than fixed because the program may already call something `$r1`, in which case the plan
/// allocates the register a name around it and hands the printer the list ([`spill_name_of`]).
pub fn spill_name(index: u32) -> String {
    format!("$r{index}")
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
    },
    /// Scalarized 64-bit zero-niche `NullNiche` enum (`lo | hi === 0` <=> `none_variant`).
    NullNicheI64 {
        ty: TypeId,
        enum_ty: TypeId,
        none_variant: u32,
        some_variant: u32,
    },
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
            | Self::NullNicheI64 { ty, .. } => ty,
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
                    jsast::id(lo.clone()),
                    jsast::id(hi.clone()),
                ),
            ))
        })
        .collect();
    for (v, expr) in null_niche_pre_exprs {
        cx.cache_expr(v, expr);
    }
    let mut emitter = Emitter {
        cx,
        tmps: BTreeMap::new(),
        sels: BTreeSet::new(),
        next_switch_label: 0,
    };
    let body = emitter.region(region)?;
    let mut decls: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for (&tmp, &scrut) in &emitter.tmps {
        let base = tmp_name(tmp);
        let names = if scrut.is_scalar_value() && emitter.cx.is_i64_ty(scrut.ty()) {
            let (lo, hi) = super::i64_pair::pair_names(&base);
            vec![lo, hi]
        } else {
            vec![base]
        };
        decls.insert(tmp.0, names);
    }
    for &sel in &emitter.sels {
        debug_assert!(
            !decls.contains_key(&sel.0),
            "dispatch selector {sel:?} collides with scrutinee temporary id",
        );
        decls.entry(sel.0).or_insert_with(|| vec![sel_name(sel)]);
    }
    let mut tmps: Vec<String> = decls.into_values().flatten().collect();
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
    /// Every bound scrutinee temporary the tree names, with the scrutinee representation tests
    /// read back.
    tmps: BTreeMap<TmpId, ScrutRepr>,
    /// Every dispatch selector variable the tree names.
    sels: BTreeSet<SelId>,
    next_switch_label: u32,
}

impl Emitter<'_, '_> {
    fn region(&mut self, region: Region<BlockPayload, RScrut>) -> Res<Vec<Stmt>> {
        Ok(match region {
            Region::Seq(regions) => {
                let mut out = Vec::new();
                for region in regions {
                    out.extend(self.region(region)?);
                }
                out
            }
            Region::Block(payload) => self.cx.payload(&payload)?,
            Region::Labeled { label, body } => {
                let body = self.region(*body)?;
                vec![jsast::labeled(label_name(label), Stmt::Block(body))]
            }
            Region::Loop { label, body } => self.loop_(label, *body)?,
            Region::LetTmp { tmp, value } => {
                let loc = self.scrutinee_loc(&Scrut::Payload(value));
                let scrut = self.cx.scrut_repr(&value);
                if scrut.is_scalar_value() && self.cx.is_i64_ty(scrut.ty()) {
                    if let RScrut::Value { value: val_id, .. } = value {
                        if self.cx.is_i64_pair_value(val_id) {
                            let (lo, hi) = self.cx.pair_of(val_id)?;
                            self.tmps.insert(tmp, scrut);
                            let (dst_lo, dst_hi) = super::i64_pair::pair_names(&tmp_name(tmp));
                            return Ok(with_loc(
                                loc,
                                vec![
                                    jsast::assign_stmt(jsast::AssignTarget::ident(dst_lo), lo),
                                    jsast::assign_stmt(jsast::AssignTarget::ident(dst_hi), hi),
                                ],
                            ));
                        }
                    }
                }
                let (expr, ty) = self.cx.scrutinee(&value)?;
                self.tmps.insert(tmp, ty);
                with_loc(
                    loc,
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(tmp_name(tmp)),
                        expr,
                    )],
                )
            }
            Region::If {
                scrut,
                test,
                then_,
                else_,
            } => self.if_(scrut, test, *then_, *else_)?,
            Region::Switch {
                scrut,
                arms,
                default,
                label,
            } => self.switch(scrut, arms, *default, label)?,
            Region::Dispatch {
                sel,
                label,
                cases,
                trailing_break,
            } => vec![self.dispatch(sel, label, cases, trailing_break)?],
            Region::SetSel { sel, case } => {
                self.sels.insert(sel);
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(sel_name(sel)),
                    jsast::num(case.0),
                )]
            }
            Region::Break(label) => vec![Stmt::Break(label.map(label_name))],
            Region::Continue(label) => vec![Stmt::Continue(label.map(label_name))],
            Region::Return => vec![self.cx.return_stmt()?],
            Region::Unreachable => vec![jsast::throw_abort(
                "rustc_codegen_js: entered unreachable code",
            )],
            Region::Throw if self.cx.func.has_invoke() => Vec::new(),
            Region::Throw => vec![jsast::throw_abort(
                "rustc_codegen_js: unwinding is not supported",
            )],
        })
    }

    fn loop_(
        &mut self,
        label: Option<Label>,
        body: Region<BlockPayload, RScrut>,
    ) -> Res<Vec<Stmt>> {
        let mut body = self.region(body)?;
        // A marker-only body belongs to the executable empty loop itself.
        if body.iter().all(|stmt| matches!(stmt, Stmt::Loc(_))) {
            body.push(maybe_labeled_loop(label, Vec::new()));
            return Ok(body);
        }
        Ok(match as_while(&mut body) {
            Some((test, inner)) => {
                // `as_while` leaves the condition's leading source markers in `body`.
                let statement = match label {
                    Some(label) => jsast::labeled(label_name(label), jsast::while_(test, inner)),
                    None => jsast::while_(test, inner),
                };
                body.push(statement);
                body
            }
            None => vec![maybe_labeled_loop(label, body)],
        })
    }
}

fn maybe_labeled_loop(label: Option<Label>, body: Vec<Stmt>) -> Stmt {
    match label {
        Some(label) => jsast::loop_forever(label_name(label), body),
        None => Stmt::LoopForever(body),
    }
}

fn with_loc(loc: Option<Loc>, mut statements: Vec<Stmt>) -> Vec<Stmt> {
    if !statements.is_empty() {
        if let Some(loc) = loc {
            statements.insert(0, Stmt::Loc(loc));
        }
    }
    statements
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
    /// The statements of one block payload: its ops in order, each behind its source marker,
    /// then the edge copies of the edge it carries.
    pub fn payload(&mut self, payload: &BlockPayload) -> Res<Vec<Stmt>> {
        let mut out = Vec::new();
        let mut last: Option<Loc> = None;
        if let BlockPayload::Block { id, op_count, .. } = *payload {
            for index in 0..op_count {
                let op = self.op(id, index)?;
                self.at(super::super::plan::origin_opt(op.origin));
                let mut stmts = match op.kind {
                    OpKind::CellAlloc(cell) if self.plan.fresh_allocs.contains(&(id, index)) => {
                        self.fresh_container(cell)?
                    }
                    _ => self.op_stmts(op)?,
                };
                let block = &self.func.blocks[id];
                if block.is_invoke_op(index as usize) {
                    let (success, exception, binding) = self
                        .plan
                        .invoke
                        .as_ref()
                        .and_then(|inv| inv.for_block(id))
                        .ok_or_else(|| {
                            decline(OpClass::Terminator, "invoke control names missing")
                        })?;
                    let mut body = Vec::new();
                    self.mark(&mut body, &mut None, self.op_loc(op));
                    body.append(&mut stmts);
                    body.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(success),
                        jsast::num(1.0),
                    ));
                    let mut handler = vec![jsast::if_(
                        shim_call(ShimHelper::IsAbort, vec![jsast::id(binding)]),
                        vec![jsast::throw(jsast::id(binding))],
                    )];
                    if self.track_panic_unwind {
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
                    stmts.push(Stmt::TryCatch {
                        body,
                        binding: binding.to_owned(),
                        handler,
                    });
                }
                if stmts.is_empty() {
                    continue;
                }
                self.mark(&mut out, &mut last, self.op_loc(op));
                out.extend(stmts);
            }
            // What the block's terminator runs before it transfers control: a thrown value, and the
            // returned value parked for the `Region::Return` that follows.
            let stmts = self.term_stmts(id)?;
            if !stmts.is_empty() {
                self.mark(&mut out, &mut last, self.term_loc(id));
                out.extend(stmts);
            }
        }
        if let Some(edge) = payload.edge() {
            if let Some(copies) = self.plan.copies.get(&edge) {
                for copy in copies {
                    // An expression fused into an edge assignment has no standalone op marker.
                    // Keep its definition's source, including an imported provider's origin.
                    if let CopyOperand::Value(value) = copy.src {
                        if self.is_inline(value) {
                            let loc = self.def_of(value).and_then(|op| self.op_loc(op));
                            self.mark(&mut out, &mut last, loc);
                        }
                    }
                    self.emit_edge_copy(*copy, &mut out)?;
                }
            }
        }
        while matches!(out.last(), Some(Stmt::Loc(_))) {
            out.pop();
        }
        // An empty self-loop still executes its backedge. Its marker belongs
        // on the recovered loop header rather than an absent body statement.
        if out.is_empty() {
            if let BlockPayload::Block { id: block, .. } = *payload {
                if matches!(&self.func.blocks[block].term, RTerm::Goto(target) if target.block == block)
                {
                    self.mark(&mut out, &mut last, self.term_loc(block));
                }
            }
        }
        Ok(out)
    }

    fn emit_edge_copy(&mut self, copy: plan::EdgeCopy, out: &mut Vec<Stmt>) -> Res<()> {
        if let CopyOperand::Value(value) = copy.dst {
            if self.plan.physical_slices.contains(&value) {
                let src = match copy.src {
                    CopyOperand::Value(v) => self.expr_of(v)?,
                    CopyOperand::Temp(_) => jsast::id(self.copy_operand_name(copy.src)?),
                };
                out.extend(self.assign_physical_slice(value, src)?);
                return Ok(());
            }
            if self.plan.physical_slots.contains(&value) {
                let src = if let Some(bv) = self.byte_view(value) {
                    match copy.src {
                        CopyOperand::Value(v) => mires_jsast::ptr::slot(
                            self.byte_view_base_expr(bv, value)?,
                            self.byte_view_off_expr(v)?,
                        ),
                        CopyOperand::Temp(_) => jsast::id(self.copy_operand_name(copy.src)?),
                    }
                } else {
                    match copy.src {
                        CopyOperand::Value(v) => self.expr_of(v)?,
                        CopyOperand::Temp(_) => jsast::id(self.copy_operand_name(copy.src)?),
                    }
                };
                out.extend(self.assign_physical_slot(value, src)?);
                return Ok(());
            }
        }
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
            let (src_lo, src_hi) = match copy.src {
                CopyOperand::Value(v) => self.pair_of(v)?,
                CopyOperand::Temp(_) => {
                    let src_base = self.copy_operand_name(copy.src)?;
                    let (slo, shi) = super::i64_pair::pair_names(&src_base);
                    (jsast::id(slo), jsast::id(shi))
                }
            };
            let mut pair_stmts = Vec::new();
            super::i64_pair::emit_assign_pair(
                self,
                &mut pair_stmts,
                &dst_lo,
                &dst_hi,
                (src_lo, src_hi),
            );
            out.extend(pair_stmts);
            return Ok(());
        }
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
            let (src_lo, src_hi) = match copy.src {
                CopyOperand::Value(s) => self.null_niche_pair_of(s)?,
                CopyOperand::Temp(tmp_idx) => (
                    jsast::id(self.copy_operand_name(copy.src)?),
                    jsast::id(self.copy_temp_lane_var(tmp_idx, 1)),
                ),
            };
            let mut pair_stmts = Vec::new();
            super::i64_pair::emit_assign_pair(
                self,
                &mut pair_stmts,
                &dst_lo,
                &dst_hi,
                (src_lo, src_hi),
            );
            out.extend(pair_stmts);
            return Ok(());
        }
        let anchor = match (copy.dst, copy.src) {
            (CopyOperand::Value(v), _) | (CopyOperand::Temp(_), CopyOperand::Value(v)) => Some(v),
            (CopyOperand::Temp(_), CopyOperand::Temp(_)) => None,
        };
        if let Some(anchor) = anchor {
            match self.special_value(anchor).cloned() {
                Some(super::SpecialValueRepr::VirtualSentinel(vs)) => match (copy.dst, copy.src) {
                    (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                        let super::VirtualSentinelRep::Slot { val_var, err_var } = vs.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual sentinel edge copy target has no slot",
                            ));
                        };
                        out.extend(self.emit_assign_virtual_sentinel(
                            &val_var,
                            err_var.as_deref(),
                            src_v,
                        )?);
                        return Ok(());
                    }
                    (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) => {
                        let dst_val = self.copy_operand_name(copy.dst)?;
                        let dst_err = vs
                            .shape
                            .err_field
                            .map(|_| self.copy_temp_lane_var(tmp_idx, 1));
                        out.extend(self.emit_assign_virtual_sentinel(
                            &dst_val,
                            dst_err.as_deref(),
                            src_v,
                        )?);
                        return Ok(());
                    }
                    (CopyOperand::Value(_), CopyOperand::Temp(tmp_idx)) => {
                        let super::VirtualSentinelRep::Slot { val_var, err_var } = vs.rep else {
                            return Err(decline(
                                OpClass::Terminator,
                                "virtual sentinel edge copy target has no slot",
                            ));
                        };
                        let src_val = jsast::id(self.copy_operand_name(copy.src)?);
                        out.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(val_var),
                            src_val,
                        ));
                        if let Some(de) = err_var {
                            let src_err = jsast::id(self.copy_temp_lane_var(tmp_idx, 1));
                            out.push(jsast::assign_stmt(jsast::AssignTarget::ident(de), src_err));
                        }
                        return Ok(());
                    }
                    (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                },
                Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                    match (copy.dst, copy.src) {
                        (CopyOperand::Value(_), CopyOperand::Value(src_v)) => {
                            let super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep else {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "virtual niche product edge copy target has no slot",
                                ));
                            };
                            out.extend(self.emit_assign_virtual_niche_product(&lane_vars, src_v)?);
                            return Ok(());
                        }
                        (CopyOperand::Temp(tmp_idx), CopyOperand::Value(src_v)) => {
                            let lane_count = vnp.shape.fields() as usize;
                            let mut dst_lanes = Vec::with_capacity(lane_count);
                            dst_lanes.push(self.copy_operand_name(copy.dst)?);
                            for lane_idx in 1..lane_count {
                                dst_lanes.push(self.copy_temp_lane_var(tmp_idx, lane_idx));
                            }
                            out.extend(self.emit_assign_virtual_niche_product(&dst_lanes, src_v)?);
                            return Ok(());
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
                            return Ok(());
                        }
                        (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
                    }
                }
                _ => {}
            }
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
            (_, CopyOperand::Value(v)) => self.expr_of(v)?,
            (_, CopyOperand::Temp(_)) => jsast::id(self.copy_operand_name(copy.src)?),
        };
        out.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst), src));
        Ok(())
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

    /// Appends the marker for `loc`, unless it would repeat the last one (`names.rs::Locs`).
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
        if !self.opts.link.source_map {
            return None;
        }
        let origins = self.origins?;
        let origin = origins
            .terminators
            .get(crate::jir::semantic::BlockId(block.0))?;
        self.loc_of(super::super::plan::origin_opt(*origin))
    }
}
