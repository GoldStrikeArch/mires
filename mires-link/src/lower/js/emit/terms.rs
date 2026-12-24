//! Terminator, switch, branch, scrutinee, and flat-lane return lowering.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, RBlockId, RTerm};
use mires_jsast::jsast::{self, BinOp, Expr, Loc, Stmt};
use mires_object::jir::semantic::{BinaryOp, TypeId};
use mires_object::jir::types::{IntRepr, IntWidth, TypeKind};
use mires_runtime::rt_helper::ShimHelper;
use structurizer::{CaseId, Label, Region, Scrut, SelId, SwitchArm, Test, TmpId};

use crate::lower::plan::{self, BlockPayload, RScrut};

use super::super::i128_limbs::I128LimbsExpr;
use super::super::i64_pair::I64PairExpr;
use super::super::value;
use super::super::{decline, shim_call, JsCx, Res};
use super::{
    label_name, maybe_labeled_loop, prefixed_u32, sel_name, spill_name_of, tmp_name, Emitter,
    ScrutRepr,
};

impl Emitter<'_, '_> {
    fn scrutinee_i64_pair(
        &mut self,
        scrut: &Scrut<RScrut>,
    ) -> Res<Option<(I64PairExpr, ScrutRepr)>> {
        if !self.cx.has_i64_values() {
            return Ok(None);
        }
        let scrut_repr = match scrut {
            Scrut::Payload(scrutinee) => self.cx.scrut_repr(scrutinee),
            Scrut::Tmp(tmp) => self.tmp_repr(*tmp),
        };
        if !scrut_repr.is_scalar_value() || !self.cx.is_i64_ty(scrut_repr.ty()) {
            return Ok(None);
        }
        let pair = match scrut {
            Scrut::Payload(RScrut::Value { value, .. }) => {
                if !self.cx.is_i64_pair_value(*value) {
                    return Ok(None);
                }
                self.cx.pair_of(*value)?
            }
            Scrut::Tmp(tmp) => {
                let (lo, hi) = super::super::i64_pair::pair_names(&tmp_name(*tmp));
                I64PairExpr::from_names(lo, hi)
            }
            Scrut::Payload(RScrut::Invoke(_)) => return Ok(None),
        };
        Ok(Some((pair, scrut_repr)))
    }

    fn test_i64_pair(
        &mut self,
        setup: &mut Vec<Stmt>,
        pair: I64PairExpr,
        scrut: ScrutRepr,
        test: Test,
        negated: bool,
    ) -> Expr {
        let table = self.cx.table;
        let ty = scrut.ty();
        let signed = super::super::i64_pair::i64_signedness(table, ty).unwrap_or(false);
        let pair = pair.materialize(self.cx, setup);
        let lit = |encoded: u128| I64PairExpr::literal(plan::decode(table, ty, encoded));
        match test {
            Test::IsTrue => {
                let (al, ah) = pair.into_pair();
                let nz = jsast::binary(
                    BinOp::StrictNe,
                    jsast::binary(BinOp::BitOr, al, ah),
                    jsast::num(0.0),
                );
                if negated {
                    jsast::not(nz)
                } else {
                    nz
                }
            }
            Test::Eq(v) => {
                let op = if negated { BinaryOp::Ne } else { BinaryOp::Eq };
                super::super::i64_pair::cmp_pair(self.cx, setup, op, signed, pair, lit(v))
            }
            Test::Lt(v) => {
                let op = if negated { BinaryOp::Le } else { BinaryOp::Gt };
                super::super::i64_pair::cmp_pair(self.cx, setup, op, signed, pair, lit(v))
            }
            Test::Le(v) => {
                let op = if negated { BinaryOp::Lt } else { BinaryOp::Ge };
                super::super::i64_pair::cmp_pair(self.cx, setup, op, signed, pair, lit(v))
            }
            Test::InRange(range) => {
                let lo_pair = lit(range.lo());
                let hi_pair = lit(range.hi_inclusive());
                if negated {
                    let below = super::super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Lt,
                        signed,
                        pair.clone(),
                        lo_pair,
                    );
                    let above = super::super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Gt,
                        signed,
                        pair,
                        hi_pair,
                    );
                    jsast::binary(BinOp::Or, below, above)
                } else {
                    let above = super::super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Ge,
                        signed,
                        pair.clone(),
                        lo_pair,
                    );
                    let below = super::super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Le,
                        signed,
                        pair,
                        hi_pair,
                    );
                    jsast::binary(BinOp::And, above, below)
                }
            }
        }
    }

    fn scrutinee_i128_limbs(
        &mut self,
        scrut: &Scrut<RScrut>,
    ) -> Res<Option<(I128LimbsExpr, ScrutRepr)>> {
        if !self.cx.has_i128_limbs() {
            return Ok(None);
        }
        let scrut_repr = match scrut {
            Scrut::Payload(scrutinee) => self.cx.scrut_repr(scrutinee),
            Scrut::Tmp(tmp) => self.tmp_repr(*tmp),
        };
        if !matches!(scrut_repr, ScrutRepr::I128Limbs { .. }) {
            return Ok(None);
        }
        let limbs = match scrut {
            Scrut::Payload(RScrut::Value { value, .. }) => {
                if !self.cx.is_i128_limbs_value(*value) {
                    return Ok(None);
                }
                self.cx.limbs_of(*value)?
            }
            Scrut::Tmp(tmp) => {
                I128LimbsExpr::from_names(super::super::i128_limbs::limb_names(&tmp_name(*tmp)))
            }
            Scrut::Payload(RScrut::Invoke(_)) => return Ok(None),
        };
        Ok(Some((limbs, scrut_repr)))
    }

    fn test_i128_limbs(
        &mut self,
        setup: &mut Vec<Stmt>,
        limbs: I128LimbsExpr,
        scrut: ScrutRepr,
        test: Test,
        negated: bool,
    ) -> Expr {
        let table = self.cx.table;
        let ty = scrut.ty();
        let signed = super::super::i128_limbs::i128_signedness(table, ty).unwrap_or(false);
        let limbs = limbs.materialize(self.cx, setup);
        let lit = |encoded: u128| I128LimbsExpr::literal(plan::decode(table, ty, encoded));
        match test {
            Test::IsTrue => {
                let op = if negated { BinaryOp::Eq } else { BinaryOp::Ne };
                super::super::i128_limbs::cmp_limbs(
                    self.cx,
                    setup,
                    op,
                    false,
                    limbs,
                    I128LimbsExpr::zero(),
                )
            }
            Test::Eq(v) => {
                let op = if negated { BinaryOp::Ne } else { BinaryOp::Eq };
                super::super::i128_limbs::cmp_limbs(self.cx, setup, op, signed, limbs, lit(v))
            }
            Test::Lt(v) => {
                let op = if negated { BinaryOp::Le } else { BinaryOp::Gt };
                super::super::i128_limbs::cmp_limbs(self.cx, setup, op, signed, limbs, lit(v))
            }
            Test::Le(v) => {
                let op = if negated { BinaryOp::Lt } else { BinaryOp::Ge };
                super::super::i128_limbs::cmp_limbs(self.cx, setup, op, signed, limbs, lit(v))
            }
            Test::InRange(range) => {
                let lo = lit(range.lo());
                let hi = lit(range.hi_inclusive());
                if negated {
                    let below = super::super::i128_limbs::cmp_limbs(
                        self.cx,
                        setup,
                        BinaryOp::Lt,
                        signed,
                        limbs.clone(),
                        lo,
                    );
                    let above = super::super::i128_limbs::cmp_limbs(
                        self.cx,
                        setup,
                        BinaryOp::Gt,
                        signed,
                        limbs,
                        hi,
                    );
                    jsast::binary(BinOp::Or, below, above)
                } else {
                    let above = super::super::i128_limbs::cmp_limbs(
                        self.cx,
                        setup,
                        BinaryOp::Ge,
                        signed,
                        limbs.clone(),
                        lo,
                    );
                    let below = super::super::i128_limbs::cmp_limbs(
                        self.cx,
                        setup,
                        BinaryOp::Le,
                        signed,
                        limbs,
                        hi,
                    );
                    jsast::binary(BinOp::And, above, below)
                }
            }
        }
    }

    pub(super) fn if_into(
        &mut self,
        scrut: Scrut<RScrut>,
        test: Test,
        then_: Region<BlockPayload, RScrut>,
        else_: Region<BlockPayload, RScrut>,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let mut loc = self.scrutinee_loc(&scrut);
        let mut then_ = self.region(then_)?;
        let mut else_ = self.region(else_)?;
        let inline = matches!(scrut, Scrut::Payload(_));
        if let Some((pair, scrut_ty)) = self.scrutinee_i64_pair(&scrut)? {
            let before = out.len();
            match (then_.is_empty(), else_.is_empty()) {
                (false, true) => {
                    let cond = self.test_i64_pair(out, pair, scrut_ty, test, false);
                    out.push(jsast::if_(cond, then_));
                }
                (true, false) => {
                    let cond = self.test_i64_pair(out, pair, scrut_ty, test, true);
                    out.push(jsast::if_(cond, else_));
                }
                (false, false) => {
                    let cond = self.test_i64_pair(out, pair, scrut_ty, test, false);
                    out.push(jsast::if_else(cond, then_, else_));
                }
                (true, true) if inline => {
                    if !pair.lo.is_trivial() {
                        out.push(jsast::expr_stmt(pair.lo.into_expr()));
                    }
                    if !pair.hi.is_trivial() {
                        out.push(jsast::expr_stmt(pair.hi.into_expr()));
                    }
                }
                (true, true) => {}
            }
            if out.len() > before {
                if let Some(loc) = loc {
                    out.insert(before, Stmt::Loc(loc));
                }
            }
            return Ok(());
        }
        if let Some((limbs, scrut_ty)) = self.scrutinee_i128_limbs(&scrut)? {
            let before = out.len();
            match (then_.is_empty(), else_.is_empty()) {
                (false, true) => {
                    let cond = self.test_i128_limbs(out, limbs, scrut_ty, test, false);
                    out.push(jsast::if_(cond, then_));
                }
                (true, false) => {
                    let cond = self.test_i128_limbs(out, limbs, scrut_ty, test, true);
                    out.push(jsast::if_(cond, else_));
                }
                (false, false) => {
                    let cond = self.test_i128_limbs(out, limbs, scrut_ty, test, false);
                    out.push(jsast::if_else(cond, then_, else_));
                }
                (true, true) if inline => {
                    for lane in limbs.0 {
                        if !lane.is_trivial() {
                            out.push(jsast::expr_stmt(lane.into_expr()));
                        }
                    }
                }
                (true, true) => {}
            }
            if out.len() > before {
                if let Some(loc) = loc {
                    out.insert(before, Stmt::Loc(loc));
                }
            }
            return Ok(());
        }
        let (mut value, scrut_ty) = self.scrutinee(scrut)?;
        if let Some((enum_ty, tu)) = self.typeof_union_info(scrut_ty) {
            if !matches!(test, Test::IsTrue) && !(then_.is_empty() && else_.is_empty()) {
                let negated = then_.is_empty();
                let all_mask = (1u8 << tu.len()) - 1;
                let matched_mask =
                    self.typeof_union_test_mask(enum_ty, scrut_ty.ty(), tu, test, negated);
                if matched_mask != 0 && matched_mask != all_mask {
                    let (_, _, _, refs) =
                        value::typeof_subset_test_plan(tu, all_mask, matched_mask);
                    if refs > 1 && !matches!(value, Expr::Ident(_)) {
                        if let Some(loc) = loc.take() {
                            out.push(Stmt::Loc(loc));
                        }
                        let (bind, v_id) = self.cx.temp(value);
                        out.push(bind);
                        value = v_id;
                    }
                }
            }
        }
        if let ScrutRepr::SentinelNiche {
            ty,
            enum_ty,
            sentinel_variant,
            payload_variant,
            deferred_err: Some(def_v),
        } = scrut_ty
        {
            if !matches!(test, Test::IsTrue) {
                let variants = value::enum_variants(self.cx.table, enum_ty);
                let none_d = variants
                    .get(sentinel_variant as usize)
                    .map(|v| self.encoded_variant_discr(ty, v));
                let some_d = variants
                    .get(payload_variant as usize)
                    .map(|v| self.encoded_variant_discr(ty, v));
                let matches_d = |d: Option<u128>| -> bool {
                    let Some(d) = d else {
                        return false;
                    };
                    match test {
                        Test::Eq(v) => d == v,
                        Test::Lt(v) => d > v,
                        Test::Le(v) => d >= v,
                        Test::InRange(range) => d >= range.lo() && d <= range.hi_inclusive(),
                        Test::IsTrue => false,
                    }
                };
                match (matches_d(none_d), matches_d(some_d)) {
                    (true, false) => {
                        self.cx.apply_deferred_sentinel_err_arm(def_v, &mut then_)?;
                    }
                    (false, true) => {
                        self.cx.apply_deferred_sentinel_err_arm(def_v, &mut else_)?;
                    }
                    _ => {}
                }
            }
        }
        let stmt = match (then_.is_empty(), else_.is_empty()) {
            (false, true) => Some(jsast::if_(self.test(value, scrut_ty, test, false), then_)),
            (true, false) => Some(jsast::if_(self.test(value, scrut_ty, test, true), else_)),
            (false, false) => Some(jsast::if_else(
                self.test(value, scrut_ty, test, false),
                then_,
                else_,
            )),
            (true, true) if inline => Some(jsast::expr_stmt(value)),
            (true, true) => None,
        };
        if let Some(stmt) = stmt {
            if let Some(loc) = loc {
                out.push(Stmt::Loc(loc));
            }
            out.push(stmt);
        }
        Ok(())
    }

    pub(super) fn switch_into(
        &mut self,
        scrut: Scrut<RScrut>,
        arms: Vec<SwitchArm<BlockPayload, RScrut>>,
        default: Region<BlockPayload, RScrut>,
        label: Option<Label>,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let loc = self.scrutinee_loc(&scrut);
        if let Some((pair, scrut_ty)) = self.scrutinee_i64_pair(&scrut)? {
            let before = out.len();
            let pair = pair.materialize(self.cx, out);
            let mut compiled_arms = Vec::with_capacity(arms.len());
            for arm in arms {
                let body = self.region(arm.body)?;
                let mut cmp_val = |v: u128| {
                    let lit = I64PairExpr::literal(self.cx.decode(scrut_ty.ty(), v));
                    super::super::i64_pair::cmp_pair(
                        self.cx,
                        out,
                        BinaryOp::Eq,
                        false,
                        pair.clone(),
                        lit,
                    )
                };
                let first = cmp_val(arm.values.first);
                let cond = arm
                    .values
                    .rest
                    .into_iter()
                    .fold(first, |acc, v| jsast::binary(BinOp::Or, acc, cmp_val(v)));
                compiled_arms.push((cond, body));
            }
            let default = self.region(default)?;
            let mut chain = default;
            for (cond, body) in compiled_arms.into_iter().rev() {
                chain = if chain.is_empty() {
                    vec![jsast::if_(cond, body)]
                } else {
                    vec![jsast::if_else(cond, body, chain)]
                };
            }
            let (sw_label, needs_label) = match label {
                Some(label) => (label_name(label), true),
                None => {
                    let id = self.next_switch_label;
                    self.next_switch_label += 1;
                    (prefixed_u32("$sw", id), false)
                }
            };
            let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
            if needs_label || rewrote {
                out.push(jsast::labeled(sw_label, Stmt::Block(chain)));
            } else {
                out.extend(chain);
            }
            if out.len() > before {
                if let Some(loc) = loc {
                    out.insert(before, Stmt::Loc(loc));
                }
            }
            return Ok(());
        }
        if let Some(scrut_limbs) = self.scrutinee_i128_limbs(&scrut)? {
            return self.switch_i128_limbs_into(scrut_limbs, arms, default, label, loc, out);
        }
        let scrut_repr = match &scrut {
            Scrut::Payload(scrutinee) => self.cx.scrut_repr(scrutinee),
            Scrut::Tmp(tmp) => self.tmp_repr(*tmp),
        };
        if let Some((enum_ty, none_variant, some_variant, none_expr)) =
            self.two_variant_niche_info(scrut_repr)
        {
            let deferred_err_v = match scrut_repr {
                ScrutRepr::SentinelNiche { deferred_err, .. } => deferred_err,
                _ => None,
            };
            let before = out.len();
            let (value, _) = self.scrutinee(scrut)?;
            let variants = value::enum_variants(self.cx.table, enum_ty);
            let none_d = variants
                .get(none_variant as usize)
                .map(|v| self.encoded_variant_discr(scrut_repr.ty(), v));
            let some_d = variants
                .get(some_variant as usize)
                .map(|v| self.encoded_variant_discr(scrut_repr.ty(), v));
            let mut seen_none = false;
            let mut seen_some = false;
            let mut used_value = false;
            let mut compiled_arms = Vec::with_capacity(arms.len());
            let mut exhaustive_tail: Option<Vec<Stmt>> = None;
            for arm in arms {
                let mut has_none = false;
                let mut has_some = false;
                for v in arm.values {
                    if Some(v) == none_d {
                        has_none = true;
                    }
                    if Some(v) == some_d {
                        has_some = true;
                    }
                }
                let eff_none = has_none && !seen_none;
                let eff_some = has_some && !seen_some;
                if !eff_none && !eff_some {
                    continue;
                }
                let mut body = self.region(arm.body)?;
                if eff_none && !eff_some {
                    if let Some(def_v) = deferred_err_v {
                        self.cx.apply_deferred_sentinel_err_arm(def_v, &mut body)?;
                    }
                }
                seen_none |= eff_none;
                seen_some |= eff_some;
                // `value === none_expr` and `value !== none_expr` partition every JS value, so
                // once both variants are covered this arm is unconditionally reached as the `else`
                // tail (eliminating redundant `else if (x !== null) ... else throw $ur()`).
                if seen_none && seen_some {
                    exhaustive_tail = Some(body);
                    break;
                }
                let cond = match &none_expr {
                    NicheTestKind::StrictEq(sentinel) => jsast::binary(
                        if eff_none {
                            BinOp::StrictEq
                        } else {
                            BinOp::StrictNe
                        },
                        value.clone(),
                        sentinel.clone(),
                    ),
                    NicheTestKind::Instanceof(ctor) => {
                        let test = jsast::binary(BinOp::Instanceof, value.clone(), ctor.clone());
                        if eff_none {
                            test
                        } else {
                            jsast::not(test)
                        }
                    }
                };
                used_value = true;
                compiled_arms.push((cond, body));
            }
            if !used_value && !jsast::is_droppable(&value) {
                out.push(jsast::expr_stmt(value));
            }
            let mut chain = match exhaustive_tail {
                Some(tail) => tail,
                None => {
                    let mut def_body = self.region(default)?;
                    if !seen_none {
                        if let Some(def_v) = deferred_err_v {
                            self.cx
                                .apply_deferred_sentinel_err_arm(def_v, &mut def_body)?;
                        }
                    }
                    def_body
                }
            };
            for (cond, body) in compiled_arms.into_iter().rev() {
                chain = if chain.is_empty() {
                    vec![jsast::if_(cond, body)]
                } else {
                    vec![jsast::if_else(cond, body, chain)]
                };
            }
            let (sw_label, needs_label) = match label {
                Some(label) => (label_name(label), true),
                None => {
                    let id = self.next_switch_label;
                    self.next_switch_label += 1;
                    (prefixed_u32("$sw", id), false)
                }
            };
            let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
            if needs_label || rewrote {
                out.push(jsast::labeled(sw_label, Stmt::Block(chain)));
            } else {
                out.extend(chain);
            }
            if out.len() > before {
                if let Some(loc) = loc {
                    out.insert(before, Stmt::Loc(loc));
                }
            }
            return Ok(());
        }
        if let Some((enum_ty, tu)) = self.typeof_union_info(scrut_repr) {
            return self.switch_typeof_union_into(
                (scrut, scrut_repr),
                (enum_ty, tu),
                (arms, default),
                (label, loc),
                out,
            );
        }
        let mut cases = Vec::with_capacity(arms.len() + 1);
        for arm in arms {
            let body = self.region(arm.body)?;
            let mut tests = arm
                .values
                .into_iter()
                .map(|v| self.case_literal(scrut_repr, v));
            let Some(first) = tests.next() else {
                continue;
            };
            cases.push(jsast::cases(first, tests.collect(), body));
        }
        let default = self.region(default)?;
        cases.push(jsast::default_case(default));
        let (value, _) = self.scrutinee(scrut)?;
        let switch = jsast::switch(value, cases);
        if let Some(loc) = loc {
            out.push(Stmt::Loc(loc));
        }
        out.push(match label {
            Some(label) => jsast::labeled(label_name(label), switch),
            None => switch,
        });
        Ok(())
    }

    fn switch_i128_limbs_into(
        &mut self,
        (limbs, scrut_ty): (I128LimbsExpr, ScrutRepr),
        arms: Vec<SwitchArm<BlockPayload, RScrut>>,
        default: Region<BlockPayload, RScrut>,
        label: Option<Label>,
        loc: Option<Loc>,
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let before = out.len();
        let limbs = limbs.materialize(self.cx, out);
        let mut compiled_arms = Vec::with_capacity(arms.len());
        for arm in arms {
            let body = self.region(arm.body)?;
            let mut cmp_val = |v: u128| {
                let lit = I128LimbsExpr::literal(self.cx.decode(scrut_ty.ty(), v));
                super::super::i128_limbs::cmp_limbs(
                    self.cx,
                    out,
                    BinaryOp::Eq,
                    false,
                    limbs.clone(),
                    lit,
                )
            };
            let first = cmp_val(arm.values.first);
            let cond = arm
                .values
                .rest
                .into_iter()
                .fold(first, |acc, v| jsast::binary(BinOp::Or, acc, cmp_val(v)));
            compiled_arms.push((cond, body));
        }
        let default = self.region(default)?;
        let mut chain = default;
        for (cond, body) in compiled_arms.into_iter().rev() {
            chain = if chain.is_empty() {
                vec![jsast::if_(cond, body)]
            } else {
                vec![jsast::if_else(cond, body, chain)]
            };
        }
        let (sw_label, needs_label) = match label {
            Some(label) => (label_name(label), true),
            None => {
                let id = self.next_switch_label;
                self.next_switch_label += 1;
                (prefixed_u32("$sw", id), false)
            }
        };
        let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
        if needs_label || rewrote {
            out.push(jsast::labeled(sw_label, Stmt::Block(chain)));
        } else {
            out.extend(chain);
        }
        if out.len() > before {
            if let Some(loc) = loc {
                out.insert(before, Stmt::Loc(loc));
            }
        }
        Ok(())
    }

    /// A fused condition has no statement at its definition. Attribute the
    /// emitted test (or its saved temporary) to that expression's origin.
    pub(super) fn scrutinee_loc(&self, scrut: &Scrut<RScrut>) -> Option<Loc> {
        if !self.cx.emit_locs() {
            return None;
        }
        let Scrut::Payload(scrut) = scrut else {
            return None;
        };
        let RScrut::Value { value, .. } = scrut else {
            return None;
        };
        if !self.cx.is_inline(*value) {
            return None;
        }
        self.cx.def_of(*value).and_then(|op| self.cx.op_loc(op))
    }

    pub(super) fn dispatch(
        &mut self,
        sel: SelId,
        label: Option<Label>,
        cases: Vec<(CaseId, Region<BlockPayload, RScrut>)>,
        trailing_break: bool,
    ) -> Res<Stmt> {
        self.record_sel(sel);
        let selector = jsast::id(sel_name(sel));
        let mut out = Vec::with_capacity(cases.len() + 1);
        for (value, body) in cases {
            let body = self.region(body)?;
            out.push(jsast::case(jsast::num(value.0), body));
        }
        let default_stmt = if self.cx.opts.is_optimized() {
            jsast::throw(shim_call(
                ShimHelper::JsAbort,
                vec![jsast::string("bad block")],
            ))
        } else {
            jsast::throw(jsast::new(
                jsast::id("Error"),
                vec![jsast::binary(
                    BinOp::Add,
                    jsast::string("mires: bad block "),
                    selector.clone(),
                )],
            ))
        };
        out.push(jsast::default_case(vec![default_stmt]));
        let mut body = vec![jsast::switch(selector, out)];
        if trailing_break {
            body.push(Stmt::Break(None));
        }
        Ok(maybe_labeled_loop(label, body))
    }

    /// The expression a branch tests, and the representation that says how to read it.
    fn scrutinee(&mut self, scrut: Scrut<RScrut>) -> Res<(Expr, ScrutRepr)> {
        match scrut {
            Scrut::Payload(scrutinee) => self.cx.scrutinee(&scrutinee),
            Scrut::Tmp(tmp) => Ok((jsast::id(tmp_name(tmp)), self.tmp_repr(tmp))),
        }
    }

    /// The scrutinee representation recorded for a temporary when it was bound.
    fn tmp_repr(&mut self, tmp: TmpId) -> ScrutRepr {
        self.tmps
            .get(tmp.0 as usize)
            .copied()
            .flatten()
            .unwrap_or_else(|| ScrutRepr::Scalar {
                ty: self.cx.usize_ty(),
            })
    }

    /// Returns `(enum_ty, tested_variant, other_variant, test_kind)` when `scrut` tests a
    /// 2-variant `NullNiche`, `SentinelNiche`, `ErrBox`, virtual `SentinelResult`, or virtual
    /// `NicheProduct` scrutinee.
    fn two_variant_niche_info(
        &self,
        scrut: ScrutRepr,
    ) -> Option<(TypeId, u32, u32, NicheTestKind)> {
        match scrut {
            ScrutRepr::SentinelNiche {
                enum_ty,
                sentinel_variant,
                payload_variant,
                ..
            } => {
                let se = self.cx.sentinel_err_expr()?;
                Some((
                    enum_ty,
                    sentinel_variant,
                    payload_variant,
                    NicheTestKind::StrictEq(se),
                ))
            }
            ScrutRepr::NullNicheI64 {
                enum_ty,
                none_variant,
                some_variant,
                ..
            } => Some((
                enum_ty,
                none_variant,
                some_variant,
                NicheTestKind::StrictEq(jsast::num(0.0)),
            )),
            ScrutRepr::EnumTag { enum_ty, .. } => {
                let repr = self.cx.table.enum_repr(self.cx.table.peeled(enum_ty))?;
                if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
                    let none_expr = value::niche_none_expr(self.cx.table, repr)?;
                    return Some((
                        enum_ty,
                        none_variant.as_u32(),
                        some_variant.as_u32(),
                        NicheTestKind::StrictEq(none_expr),
                    ));
                }
                if let Some((ok_variant, _, err_variant, _)) = repr.err_box_variants() {
                    let ctor = value::err_box_ctor_expr(self.cx.table)?;
                    return Some((
                        enum_ty,
                        err_variant.as_u32(),
                        ok_variant.as_u32(),
                        NicheTestKind::Instanceof(ctor),
                    ));
                }
                None
            }
            ScrutRepr::Scalar { .. }
            | ScrutRepr::StrictI32 { .. }
            | ScrutRepr::I128Limbs { .. } => None,
        }
    }

    fn switch_typeof_union_into(
        &mut self,
        (scrut, scrut_repr): (Scrut<RScrut>, ScrutRepr),
        (enum_ty, tu): (TypeId, mires_object::jir::types::TypeofUnionRepr),
        (arms, default): (
            Vec<SwitchArm<BlockPayload, RScrut>>,
            Region<BlockPayload, RScrut>,
        ),
        (label, loc): (Option<Label>, Option<Loc>),
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        let before = out.len();
        let (value, _) = self.scrutinee(scrut)?;
        let variants = value::enum_variants(self.cx.table, enum_ty);
        let encoded_discrs: Vec<Option<u128>> = (0..tu.len())
            .map(|i| {
                variants
                    .get(i)
                    .map(|v| self.encoded_variant_discr(scrut_repr.ty(), v))
            })
            .collect();
        let mut remaining_mask: u8 = (1u8 << tu.len()) - 1;
        let mut pending_arms: Vec<(u8, u8, Vec<Stmt>)> = Vec::with_capacity(arms.len());
        let mut exhaustive_tail: Option<Vec<Stmt>> = None;
        let mut total_refs = 0u32;
        for arm in arms {
            let mut arm_mask = 0u8;
            for v in arm.values {
                for (i, d) in encoded_discrs.iter().enumerate() {
                    if *d == Some(v) && (remaining_mask & (1u8 << i)) != 0 {
                        arm_mask |= 1u8 << i;
                    }
                }
            }
            if arm_mask == 0 {
                continue;
            }
            let body = self.region(arm.body)?;
            let active_before = remaining_mask;
            remaining_mask &= !arm_mask;
            if remaining_mask == 0 {
                exhaustive_tail = Some(body);
                break;
            }
            let (_, _, _, refs) = value::typeof_subset_test_plan(tu, active_before, arm_mask);
            total_refs += refs;
            pending_arms.push((active_before, arm_mask, body));
        }
        let test_val = if total_refs > 1 && !matches!(value, Expr::Ident(_)) {
            let (bind, v_id) = self.cx.temp(value);
            out.push(bind);
            v_id
        } else {
            if total_refs == 0 && !jsast::is_droppable(&value) {
                out.push(jsast::expr_stmt(value.clone()));
            }
            value
        };
        let mut chain = match exhaustive_tail {
            Some(tail) => tail,
            None => self.region(default)?,
        };
        for (active_before, arm_mask, body) in pending_arms.into_iter().rev() {
            let cond = value::typeof_subset_test(tu, active_before, arm_mask, test_val.clone());
            chain = if chain.is_empty() {
                vec![jsast::if_(cond, body)]
            } else {
                vec![jsast::if_else(cond, body, chain)]
            };
        }
        let (sw_label, needs_label) = match label {
            Some(label) => (label_name(label), true),
            None => {
                let id = self.next_switch_label;
                self.next_switch_label += 1;
                (prefixed_u32("$sw", id), false)
            }
        };
        let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
        if needs_label || rewrote {
            out.push(jsast::labeled(sw_label, Stmt::Block(chain)));
        } else {
            out.extend(chain);
        }
        if out.len() > before {
            if let Some(loc) = loc {
                out.insert(before, Stmt::Loc(loc));
            }
        }
        Ok(())
    }

    /// Returns `(enum_ty, repr)` when `scrut` tests a [`SpecializedEnumRepr::TypeofUnion`] enum.
    fn typeof_union_info(
        &self,
        scrut: ScrutRepr,
    ) -> Option<(TypeId, mires_object::jir::types::TypeofUnionRepr)> {
        let ScrutRepr::EnumTag { enum_ty, .. } = scrut else {
            return None;
        };
        let repr = self.cx.table.enum_repr(self.cx.table.peeled(enum_ty))?;
        repr.typeof_union().map(|tu| (enum_ty, tu))
    }

    fn typeof_union_test_mask(
        &self,
        enum_ty: TypeId,
        scrut_ty: TypeId,
        tu: mires_object::jir::types::TypeofUnionRepr,
        test: Test,
        negated: bool,
    ) -> u8 {
        let variants = value::enum_variants(self.cx.table, enum_ty);
        let mut mask = 0u8;
        for i in 0..tu.len() {
            let matched = variants.get(i).is_some_and(|v| {
                let d = self.encoded_variant_discr(scrut_ty, v);
                match test {
                    Test::Eq(x) => d == x,
                    Test::Lt(x) => d > x,
                    Test::Le(x) => d >= x,
                    Test::InRange(range) => d >= range.lo() && d <= range.hi_inclusive(),
                    Test::IsTrue => false,
                }
            });
            if matched ^ negated {
                mask |= 1u8 << i;
            }
        }
        mask
    }

    /// A case value as a JavaScript literal, unbiased back into the scrutinee's own type.
    ///
    /// A tag scrutinee is matched by *name*, so the discriminant the case carries is looked back
    /// up as the variant it belongs to (re-signed through the scrutinee's width, so `255` at `i8`
    /// finds the `-1` variant). A case value naming no variant gets a string no tag can equal.
    fn case_literal(&self, scrut: ScrutRepr, encoded: u128) -> Expr {
        let ty = scrut.ty();
        let raw = self.cx.decode(ty, encoded);
        match scrut {
            ScrutRepr::EnumTag { enum_ty, .. }
            | ScrutRepr::SentinelNiche { enum_ty, .. }
            | ScrutRepr::NullNicheI64 { enum_ty, .. } => {
                let signed = self.cx.case_value(ty, encoded);
                match value::variant_with_logical_discr(self.cx.table, enum_ty, signed) {
                    Some(variant) => {
                        value::variant_tag(self.cx.table, self.cx.interns, enum_ty, variant)
                            .unwrap_or_else(|| jsast::string(format!("$no-variant-{raw}")))
                    }
                    None => jsast::string(format!("$no-variant-{raw}")),
                }
            }
            ScrutRepr::StrictI32 { .. } => jsast::num(f64::from((raw as u32) as i32)),
            ScrutRepr::Scalar { .. } | ScrutRepr::I128Limbs { .. } => {
                value::int_literal(self.cx.table, ty, raw).unwrap_or_else(|| jsast::num(raw as f64))
            }
        }
    }

    /// Monotonic bias-encoded `u128` discriminant matching structurizer `Test` bounds for both
    /// signed and unsigned widths, including `#[repr(u128)]` discriminants >= `2^127`.
    fn encoded_variant_discr(
        &self,
        scrut_ty: TypeId,
        variant: &mires_object::jir::types::VariantDescriptor,
    ) -> u128 {
        let bits = self
            .cx
            .table
            .int_info(scrut_ty)
            .map_or(128, |(_, bits)| bits);
        let raw = if bits == 0 {
            0
        } else if bits < 128 {
            (variant.logical_discr as u128) & ((1u128 << bits) - 1)
        } else {
            variant.logical_discr as u128
        };
        plan::encode(self.cx.table, scrut_ty, raw)
    }

    /// The variants of a tag scrutinee's enum whose encoded discriminant `keep` accepts, as an `||`
    /// chain of equalities (or, negated, an `&&` chain of inequalities).
    fn tag_chain(
        &self,
        value: Expr,
        enum_ty: TypeId,
        scrut_ty: TypeId,
        keep: impl Fn(u128) -> bool,
        negated: bool,
    ) -> Expr {
        let (op, join) = if negated {
            (BinOp::StrictNe, BinOp::And)
        } else {
            (BinOp::StrictEq, BinOp::Or)
        };
        let variants = value::enum_variants(self.cx.table, enum_ty);
        let mut tests: Vec<Expr> = Vec::new();
        for (index, variant) in variants.iter().enumerate() {
            let discr = self.encoded_variant_discr(scrut_ty, variant);
            if !keep(discr) {
                continue;
            }
            let Some(tag) =
                value::variant_tag(self.cx.table, self.cx.interns, enum_ty, index as u32)
            else {
                continue;
            };
            tests.push(jsast::binary(op, value.clone(), tag));
        }
        let mut tests = tests.into_iter();
        let Some(first) = tests.next() else {
            return jsast::boolean(negated);
        };
        tests.fold(first, |acc, test| jsast::binary(join, acc, test))
    }

    /// How a test on a scrutinee reads in JavaScript, or its exact negation (`emit.rs::test`).
    fn test(&self, value: Expr, scrut: ScrutRepr, test: Test, negated: bool) -> Expr {
        let ty = scrut.ty();
        if let Some((enum_ty, none_variant, some_variant, test_kind)) =
            self.two_variant_niche_info(scrut)
        {
            if !matches!(test, Test::IsTrue) {
                let variants = value::enum_variants(self.cx.table, enum_ty);
                let none_d = variants
                    .get(none_variant as usize)
                    .map(|v| self.encoded_variant_discr(ty, v));
                let some_d = variants
                    .get(some_variant as usize)
                    .map(|v| self.encoded_variant_discr(ty, v));
                let matches_d = |d: Option<u128>| -> bool {
                    let Some(d) = d else {
                        return false;
                    };
                    match test {
                        Test::Eq(v) => d == v,
                        Test::Lt(v) => d > v,
                        Test::Le(v) => d >= v,
                        Test::InRange(range) => d >= range.lo() && d <= range.hi_inclusive(),
                        Test::IsTrue => false,
                    }
                };
                let m_none = matches_d(none_d) ^ negated;
                let m_some = matches_d(some_d) ^ negated;
                return match (m_none, m_some) {
                    (true, true) => {
                        if jsast::is_droppable(&value) {
                            jsast::boolean(true)
                        } else {
                            jsast::seq(vec![value, jsast::boolean(true)])
                        }
                    }
                    (false, false) => {
                        if jsast::is_droppable(&value) {
                            jsast::boolean(false)
                        } else {
                            jsast::seq(vec![value, jsast::boolean(false)])
                        }
                    }
                    (true, false) => match test_kind {
                        NicheTestKind::StrictEq(none_expr) => {
                            jsast::binary(BinOp::StrictEq, value, none_expr)
                        }
                        NicheTestKind::Instanceof(ctor) => {
                            jsast::binary(BinOp::Instanceof, value, ctor)
                        }
                    },
                    (false, true) => match test_kind {
                        NicheTestKind::StrictEq(none_expr) => {
                            jsast::binary(BinOp::StrictNe, value, none_expr)
                        }
                        NicheTestKind::Instanceof(ctor) => {
                            jsast::not(jsast::binary(BinOp::Instanceof, value, ctor))
                        }
                    },
                };
            }
        }
        if let Some((enum_ty, tu)) = self.typeof_union_info(scrut) {
            if !matches!(test, Test::IsTrue) {
                let all_mask = (1u8 << tu.len()) - 1;
                let matched_mask = self.typeof_union_test_mask(enum_ty, ty, tu, test, negated);
                if matched_mask == all_mask {
                    return if jsast::is_droppable(&value) {
                        jsast::boolean(true)
                    } else {
                        jsast::seq(vec![value, jsast::boolean(true)])
                    };
                }
                if matched_mask == 0 {
                    return if jsast::is_droppable(&value) {
                        jsast::boolean(false)
                    } else {
                        jsast::seq(vec![value, jsast::boolean(false)])
                    };
                }
                return value::typeof_subset_test(tu, all_mask, matched_mask, value);
            }
        }
        if let ScrutRepr::EnumTag { enum_ty, .. }
        | ScrutRepr::SentinelNiche { enum_ty, .. }
        | ScrutRepr::NullNicheI64 { enum_ty, .. } = scrut
        {
            match test {
                Test::Eq(_) | Test::IsTrue => {}
                Test::Lt(v) => {
                    return self.tag_chain(value, enum_ty, ty, |d| d > v, negated);
                }
                Test::Le(v) => {
                    return self.tag_chain(value, enum_ty, ty, |d| d >= v, negated);
                }
                Test::InRange(range) => {
                    let (low, high) = (range.lo(), range.hi_inclusive());
                    return self.tag_chain(value, enum_ty, ty, |d| d >= low && d <= high, negated);
                }
            }
        }
        let to_unsigned_ordered = |value: Expr, scrut: ScrutRepr| match scrut {
            ScrutRepr::StrictI32 { ty } => (jsast::u32_wrap(value), ScrutRepr::Scalar { ty }),
            other => (value, other),
        };
        match test {
            Test::IsTrue => {
                if negated {
                    jsast::not(value)
                } else {
                    value
                }
            }
            Test::Eq(v) => {
                let rhs = self.case_literal(scrut, v);
                if matches!((&value, &rhs), (Expr::Num(a), Expr::Num(b)) if a.is_finite() && b.is_finite())
                {
                    if let (Expr::Num(a), Expr::Num(b)) = (&value, &rhs) {
                        return jsast::boolean((*a == *b) ^ negated);
                    }
                }
                if let Some(check) = super::super::ptr::simplify_addr_zero_eq(&value, &rhs) {
                    return if negated { jsast::not(check) } else { check };
                }
                let op = if negated {
                    BinOp::StrictNe
                } else {
                    BinOp::StrictEq
                };
                jsast::binary(op, value, rhs)
            }
            Test::Lt(v) => {
                let op = if negated { BinOp::Le } else { BinOp::Gt };
                let (value, scrut) = to_unsigned_ordered(value, scrut);
                jsast::binary(op, value, self.case_literal(scrut, v))
            }
            Test::Le(v) => {
                let op = if negated { BinOp::Lt } else { BinOp::Ge };
                let (value, scrut) = to_unsigned_ordered(value, scrut);
                jsast::binary(op, value, self.case_literal(scrut, v))
            }
            Test::InRange(range) => match self.cx.table.int_repr(ty) {
                IntRepr::Number => {
                    let (value, scrut) = to_unsigned_ordered(value, scrut);
                    let offset = if self.cx.case_value(ty, range.lo()) == 0 {
                        value
                    } else {
                        jsast::binary(BinOp::Sub, value, self.case_literal(scrut, range.lo()))
                    };
                    let op = if negated { BinOp::Ge } else { BinOp::Lt };
                    jsast::binary(
                        op,
                        jsast::u32_wrap(offset),
                        jsast::num(range.len().get() as f64),
                    )
                }
                IntRepr::BigInt => {
                    let (low, high, join) = if negated {
                        (BinOp::Lt, BinOp::Gt, BinOp::Or)
                    } else {
                        (BinOp::Ge, BinOp::Le, BinOp::And)
                    };
                    let above =
                        jsast::binary(low, value.clone(), self.case_literal(scrut, range.lo()));
                    let below =
                        jsast::binary(high, value, self.case_literal(scrut, range.hi_inclusive()));
                    jsast::binary(join, above, below)
                }
            },
        }
    }
}

enum NicheTestKind {
    StrictEq(Expr),
    Instanceof(Expr),
}

fn rewrite_unlabeled_breaks(stmts: &mut [Stmt], label: &str) -> bool {
    let mut found = false;
    for stmt in stmts.iter_mut() {
        match stmt {
            Stmt::Break(None) => {
                *stmt = Stmt::Break(Some(label.to_owned()));
                found = true;
            }
            Stmt::If(_, then_, els) => {
                found |= rewrite_unlabeled_breaks(then_, label);
                if let Some(els) = els {
                    found |= rewrite_unlabeled_breaks(els, label);
                }
            }
            Stmt::Block(inner) => {
                found |= rewrite_unlabeled_breaks(inner, label);
            }
            Stmt::Labeled(_, inner) => {
                found |= rewrite_unlabeled_breaks(std::slice::from_mut(inner), label);
            }
            Stmt::TryCatch { body, handler, .. } => {
                found |= rewrite_unlabeled_breaks(body, label);
                found |= rewrite_unlabeled_breaks(handler, label);
            }
            Stmt::Switch(_, _)
            | Stmt::LoopForever(_)
            | Stmt::While(_, _)
            | Stmt::FunctionDecl { .. } => {}
            _ => {}
        }
    }
    found
}

// ---------------------------------------------------------------------------------------------
// Sign bias
// ---------------------------------------------------------------------------------------------

impl<'a> JsCx<'a> {
    /// The MIR bit pattern an encoded case value stands for (`plan::decode`).
    pub fn decode(&self, ty: TypeId, encoded: u128) -> u128 {
        plan::decode(self.table, ty, encoded)
    }

    /// The Rust value an encoded case value stands for, sign included (`plan::case_value`).
    pub fn case_value(&self, ty: TypeId, encoded: u128) -> i128 {
        plan::case_value(self.table, ty, encoded)
    }

    /// A `usize`-shaped type for a temporary bound with no recorded type: the first 32-bit
    /// unsigned integer in the table, or the scrutinee's own type is used instead.
    fn usize_ty(&mut self) -> TypeId {
        if let Some(ty) = self.state.usize_ty_cache {
            return ty;
        }
        let ty = self
            .table
            .iter()
            .find(|d| {
                matches!(
                    d.kind,
                    TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    }
                )
            })
            .map(|d| d.id)
            .unwrap_or(TypeId(0));
        self.state.usize_ty_cache = Some(ty);
        ty
    }

    /// The algebraic scrutinee representation of an `RScrut`.
    pub fn scrut_repr(&mut self, scrutinee: &RScrut) -> ScrutRepr {
        match *scrutinee {
            RScrut::Value {
                value,
                ty,
                tag_enum: Some(enum_ty),
            } => {
                if self.plan.tag_values.contains(&value) {
                    if let Some(OpKind::Discriminant(base)) = self.def_of(value).map(|op| &op.kind)
                    {
                        if let Some(info) = self.null_niche_i64_info(*base) {
                            return ScrutRepr::NullNicheI64 {
                                ty,
                                enum_ty: info.enum_ty,
                                none_variant: info.none_variant,
                                some_variant: info.some_variant,
                            };
                        }
                        match self.special_value(*base) {
                            Some(super::super::SpecialValueRepr::VirtualSentinel(vs)) => {
                                let deferred_err = matches!(
                                    vs.rep,
                                    super::super::VirtualSentinelRep::Slot {
                                        deferred_err: true,
                                        ..
                                    }
                                )
                                .then_some(*base);
                                return ScrutRepr::SentinelNiche {
                                    ty,
                                    enum_ty: vs.shape.ty,
                                    sentinel_variant: vs.shape.err_variant,
                                    payload_variant: vs.shape.ok_variant,
                                    deferred_err,
                                };
                            }
                            Some(super::super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                                return ScrutRepr::SentinelNiche {
                                    ty,
                                    enum_ty: vnp.shape.ty,
                                    sentinel_variant: vnp.shape.none_variant,
                                    payload_variant: vnp.shape.some_variant,
                                    deferred_err: None,
                                };
                            }
                            _ => {}
                        }
                    }
                }
                ScrutRepr::EnumTag { ty, enum_ty }
            }
            RScrut::Value {
                value,
                ty,
                tag_enum: None,
            } => {
                if self.is_i128_limbs_value(value) {
                    ScrutRepr::I128Limbs { ty }
                } else if self.is_word32_u32(value) {
                    ScrutRepr::StrictI32 { ty }
                } else {
                    ScrutRepr::Scalar { ty }
                }
            }
            RScrut::Invoke(_) => ScrutRepr::Scalar {
                ty: self.usize_ty(),
            },
        }
    }

    /// The expression a scrutinee tests and its representation.
    pub fn scrutinee(&mut self, scrutinee: &RScrut) -> Res<(Expr, ScrutRepr)> {
        let expr = match *scrutinee {
            RScrut::Value { value, .. } => {
                if let Some(&(source, scrut_signed, fold_non_null_zero)) =
                    self.ptr_to_int().switch_zero_eqs.get(&value)
                {
                    if fold_non_null_zero {
                        jsast::num(1.0)
                    } else {
                        let ptr_expr = self.expr_of(source.ptr)?;
                        let addr_call = shim_call(
                            ShimHelper::Addr,
                            vec![ptr_expr, jsast::num(source.stride as f64)],
                        );
                        if scrut_signed {
                            jsast::i32_wrap(addr_call)
                        } else {
                            jsast::u32_wrap(addr_call)
                        }
                    }
                } else if self.is_word32_u32(value) {
                    self.expr_of_raw(value)?
                } else {
                    self.expr_of(value)?
                }
            }
            RScrut::Invoke(block) => jsast::id(
                self.plan
                    .invoke
                    .as_ref()
                    .and_then(|inv| inv.block_flag(block))
                    .ok_or_else(|| decline(OpClass::Terminator, "invoke control name missing"))?,
            ),
        };
        Ok((expr, self.scrut_repr(scrutinee)))
    }
}

impl<'a> JsCx<'a> {
    /// What a terminator runs before it transfers control: a `Throw` throws its value; a
    /// `Return` parks its value for the `Region::Return` that follows (the region carries none).
    pub(super) fn term_stmts_into(&mut self, block: RBlockId, out: &mut Vec<Stmt>) -> Res<()> {
        let Some(term) = self.func.blocks.get(block).map(|b| &b.term) else {
            return Err(decline(
                OpClass::Terminator,
                format!("block {} is out of range", block.0),
            ));
        };
        match term {
            RTerm::Return(Some(v)) => {
                if let Some(shape) = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.sentinel())
                    .cloned()
                {
                    let pending = self.prepare_sentinel_return(*v, shape)?;
                    self.state.pending_return =
                        Some(super::super::PendingReturn::Sentinel(pending));
                    return Ok(());
                }
                if let Some(shape) = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.niche_product())
                    .cloned()
                {
                    let pending = self.prepare_niche_product_return(*v, shape)?;
                    self.state.pending_return =
                        Some(super::super::PendingReturn::NicheProduct(pending));
                    return Ok(());
                }
                if let Some(shape) = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.by_value_opt_ref_shape())
                {
                    let pending = self.prepare_by_value_opt_ref_return(*v, shape)?;
                    self.state.pending_return =
                        Some(super::super::PendingReturn::ByValueOptRef(pending));
                    return Ok(());
                }
                if let Some(shape) = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.tagged())
                    .filter(|shape| shape.is_small_virtual_enum(self.table))
                    .cloned()
                {
                    let pending = self.prepare_tagged_return(*v, shape)?;
                    self.state.pending_return = Some(super::super::PendingReturn::Tagged(pending));
                    return Ok(());
                }
                if self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .is_some_and(|result| result.is_i64_pair())
                {
                    let pair = self.pair_of(*v)?;
                    self.state.pending_return = Some(super::super::PendingReturn::I64Pair(pair));
                    return Ok(());
                }
                // A `()` (or other zero-sized) result lowers to a bare `return`.
                let _ = self.ty_of(*v)?;
                let pending = if self.is_zst_value(*v) {
                    None
                } else {
                    Some(super::super::PendingReturn::Value(self.expr_of(*v)?))
                };
                self.state.pending_return = pending;
                Ok(())
            }
            RTerm::Return(None) => {
                self.state.pending_return = None;
                Ok(())
            }
            RTerm::Throw(Some(v)) => {
                out.push(jsast::throw(self.expr_of(*v)?));
                Ok(())
            }
            RTerm::Throw(None) => {
                if let Some(name) = self.plan.invoke.as_ref().map(|inv| inv.exception.as_str()) {
                    if self.plans.track_panic_unwind {
                        out.push(jsast::expr_stmt(shim_call(
                            ShimHelper::UnwindExit,
                            vec![jsast::id(name)],
                        )));
                    }
                    out.push(jsast::throw(jsast::id(name)));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Builds `($t = ..., $r1 = lanes[1], ..., $rK = lanes[K], lanes[0])` while snapshotting any
    /// later lane or return expression that references an earlier spill register into a fresh local
    /// before overwriting that spill register.
    pub(super) fn emit_flat_lane_return_seq(
        &mut self,
        setup: Option<Expr>,
        mut lanes: Vec<Expr>,
    ) -> Expr {
        let mut ret_val = lanes.remove(0);
        let spill_names: Vec<String> = (0..lanes.len())
            .map(|index| spill_name_of(self.spills(), index as u32 + 1))
            .collect();
        let mut pre_assigns = Vec::new();
        for j in 1..lanes.len() {
            if spill_names[..j]
                .iter()
                .any(|s| super::super::ast_util::expr_mentions_ident(&lanes[j], s))
            {
                let tmp = self.alloc_temp();
                let expr = std::mem::replace(&mut lanes[j], jsast::id(tmp.clone()));
                pre_assigns.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
            }
        }
        if spill_names
            .iter()
            .any(|s| super::super::ast_util::expr_mentions_ident(&ret_val, s))
        {
            let tmp = self.alloc_temp();
            let expr = std::mem::replace(&mut ret_val, jsast::id(tmp.clone()));
            pre_assigns.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
        }
        let mut sequence =
            Vec::with_capacity(usize::from(setup.is_some()) + pre_assigns.len() + lanes.len() + 1);
        sequence.extend(setup);
        sequence.extend(pre_assigns);
        sequence.extend(
            spill_names
                .into_iter()
                .zip(lanes)
                .map(|(name, payload)| jsast::assign(jsast::AssignTarget::ident(name), payload)),
        );
        sequence.push(ret_val);
        if sequence.len() == 1 {
            sequence.pop().expect("len == 1")
        } else {
            jsast::seq(sequence)
        }
    }

    /// `Region::Return`: `return <value>` with the value the returning block parked, or a bare
    /// `return` for a `()` function.
    pub(super) fn return_stmt(&mut self) -> Res<Stmt> {
        match self.state.pending_return.take() {
            Some(super::super::PendingReturn::Sentinel(pending)) => {
                self.emit_sentinel_return(pending)
            }
            Some(super::super::PendingReturn::NicheProduct(pending)) => {
                self.emit_niche_product_return(pending)
            }
            Some(super::super::PendingReturn::ByValueOptRef(pending)) => {
                self.emit_by_value_opt_ref_return(pending)
            }
            Some(super::super::PendingReturn::Tagged(pending)) => self.emit_tagged_return(pending),
            Some(super::super::PendingReturn::I64Pair(pair)) => {
                let (lo, hi) = pair.into_pair();
                let spill_str = spill_name_of(self.spills(), 1);
                if super::super::ast_util::expr_mentions_ident(&lo, &spill_str) {
                    let tmp = self.alloc_temp();
                    Ok(jsast::ret(jsast::seq(vec![
                        jsast::assign(jsast::AssignTarget::ident(tmp.clone()), lo),
                        jsast::assign(jsast::AssignTarget::ident(spill_str), hi),
                        jsast::id(tmp),
                    ])))
                } else {
                    Ok(jsast::ret(jsast::seq(vec![
                        jsast::assign(jsast::AssignTarget::ident(spill_str), hi),
                        lo,
                    ])))
                }
            }
            Some(super::super::PendingReturn::Value(value)) => {
                let tagged = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.tagged());
                let recursive = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| {
                        result
                            .recursive()
                            .cloned()
                            .or_else(|| result.slice_as_recursive())
                    });
                if tagged.is_none() && recursive.is_none() {
                    return Ok(jsast::ret(value));
                }
                let keys = match (tagged, recursive.as_ref()) {
                    (Some(tagged), None) => {
                        value::tagged_product_keys(self.table, self.interns, tagged)
                    }
                    (None, Some(recursive)) => {
                        value::recursive_product_keys(self.table, self.interns, recursive)
                    }
                    _ => None,
                };
                let Some(keys) = keys else {
                    return Err(decline(
                        OpClass::Terminator,
                        "physical return has an unprintable product shape",
                    ));
                };
                let reads = keys.iter().map(String::as_str).collect::<Vec<_>>();
                let (setup, value) = self.reread(value, &reads);
                let lanes = match (tagged, recursive.as_ref()) {
                    (Some(tagged), None) => {
                        value::tagged_product_lanes(self.table, self.interns, tagged, value)
                    }
                    (None, Some(recursive)) => {
                        value::recursive_product_lanes(self.table, self.interns, recursive, value)
                    }
                    _ => None,
                };
                let Some(lanes) = lanes else {
                    return Err(decline(
                        OpClass::Terminator,
                        "physical return lanes do not agree with its type",
                    ));
                };
                Ok(jsast::ret(self.emit_flat_lane_return_seq(setup, lanes)))
            }
            None if self.table.is_zst(self.func.sig.result) => Ok(jsast::ret_void()),
            None => Err(decline(
                OpClass::Terminator,
                "a `Region::Return` with no returning block payload before it",
            )),
        }
    }
}
