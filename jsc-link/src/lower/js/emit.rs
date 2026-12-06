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

use std::collections::{BTreeMap, BTreeSet};

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{
    CellId, Op, OpKind, Proj, RAssertMessage, RBlockId, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr, Loc, Stmt};
use mires_jsast::ptr;
use rcgjs_object::item::JsName;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::semantic::{BinaryOp, CoroutineDesugaring, CoroutineKind, TypeId};
use rcgjs_object::jir::types::{
    AdtKind, EnumRepr, FieldKey, IntRepr, IntWidth, PointerForm, TypeKind,
};
use structurizer::{CaseId, Label, Region, Scrut, SelId, SwitchArm, Test, TmpId};

use super::super::plan::{self, BlockPayload, CopyOperand, RScrut};
use super::call::Lowered;
use super::place::JsPlace;
use super::value::{self, resign};
use super::{decline, shim_call, JsCx, Res, CALLER_LOCATION_PARAM};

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

/// Whether every JIR projection in `path` keeps the reference on the root cell itself (matching
/// `ssa/mod.rs::names_the_local`): only `Downcast` and transparent/ZST `Field` steps qualify.
fn path_stays_on_root(
    table: &rcgjs_object::jir::types::TypeTable,
    start_ty: TypeId,
    path: &[Proj],
) -> bool {
    let mut ty = start_ty;
    let mut variant: Option<u32> = None;
    for step in path {
        match *step {
            Proj::Downcast { variant: v } => variant = Some(v),
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let transparent = table
                    .field(ty, variant, field)
                    .is_some_and(|f| f.key == FieldKey::Transparent);
                if !transparent && table.transparent_field(ty).is_none() && !table.is_zst(ty) {
                    return false;
                }
                ty = field_ty;
                variant = None;
            }
            _ => return false,
        }
    }
    true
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
}

impl ScrutRepr {
    /// Underlying JIR discriminant/scrutinee type.
    #[must_use]
    pub const fn ty(self) -> TypeId {
        match self {
            Self::Scalar { ty }
            | Self::StrictI32 { ty }
            | Self::EnumTag { ty, .. }
            | Self::SentinelNiche { ty, .. } => ty,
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
    let tmps = decls.into_values().flatten().collect();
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

    fn scrutinee_i64_pair(
        &mut self,
        scrut: &Scrut<RScrut>,
    ) -> Res<Option<((Expr, Expr), ScrutRepr)>> {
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
                let (lo, hi) = super::i64_pair::pair_names(&tmp_name(*tmp));
                (jsast::id(lo), jsast::id(hi))
            }
            Scrut::Payload(RScrut::Invoke(_)) => return Ok(None),
        };
        Ok(Some((pair, scrut_repr)))
    }

    fn test_i64_pair(
        &mut self,
        setup: &mut Vec<Stmt>,
        pair: (Expr, Expr),
        scrut: ScrutRepr,
        test: Test,
        negated: bool,
    ) -> Expr {
        let table = self.cx.table;
        let ty = scrut.ty();
        let signed = super::i64_pair::i64_signedness(table, ty).unwrap_or(false);
        let (al, ah) = super::i64_pair::materialize_pair(self.cx, setup, pair);
        let lit = |encoded: u128| super::i64_pair::literal_pair(plan::decode(table, ty, encoded));
        match test {
            Test::IsTrue => {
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
                super::i64_pair::cmp_pair(self.cx, setup, op, signed, (al, ah), lit(v))
            }
            Test::Lt(v) => {
                let op = if negated { BinaryOp::Le } else { BinaryOp::Gt };
                super::i64_pair::cmp_pair(self.cx, setup, op, signed, (al, ah), lit(v))
            }
            Test::Le(v) => {
                let op = if negated { BinaryOp::Lt } else { BinaryOp::Ge };
                super::i64_pair::cmp_pair(self.cx, setup, op, signed, (al, ah), lit(v))
            }
            Test::InRange(range) => {
                let lo_pair = lit(range.lo());
                let hi_pair = lit(range.hi_inclusive());
                if negated {
                    let below = super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Lt,
                        signed,
                        (al.clone(), ah.clone()),
                        lo_pair,
                    );
                    let above = super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Gt,
                        signed,
                        (al, ah),
                        hi_pair,
                    );
                    jsast::binary(BinOp::Or, below, above)
                } else {
                    let above = super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Ge,
                        signed,
                        (al.clone(), ah.clone()),
                        lo_pair,
                    );
                    let below = super::i64_pair::cmp_pair(
                        self.cx,
                        setup,
                        BinaryOp::Le,
                        signed,
                        (al, ah),
                        hi_pair,
                    );
                    jsast::binary(BinOp::And, above, below)
                }
            }
        }
    }

    fn if_(
        &mut self,
        scrut: Scrut<RScrut>,
        test: Test,
        then_: Region<BlockPayload, RScrut>,
        else_: Region<BlockPayload, RScrut>,
    ) -> Res<Vec<Stmt>> {
        let loc = self.scrutinee_loc(&scrut);
        let then_ = self.region(then_)?;
        let else_ = self.region(else_)?;
        let inline = matches!(scrut, Scrut::Payload(_));
        if let Some((pair, scrut_ty)) = self.scrutinee_i64_pair(&scrut)? {
            let mut stmts = Vec::new();
            let branch = match (then_.is_empty(), else_.is_empty()) {
                (false, true) => vec![jsast::if_(
                    self.test_i64_pair(&mut stmts, pair, scrut_ty, test, false),
                    then_,
                )],
                (true, false) => vec![jsast::if_(
                    self.test_i64_pair(&mut stmts, pair, scrut_ty, test, true),
                    else_,
                )],
                (false, false) => vec![jsast::if_else(
                    self.test_i64_pair(&mut stmts, pair, scrut_ty, test, false),
                    then_,
                    else_,
                )],
                (true, true) if inline => {
                    let (lo, hi) = pair;
                    let mut out = Vec::new();
                    if !super::i64_pair::is_trivial(&lo) {
                        out.push(jsast::expr_stmt(lo));
                    }
                    if !super::i64_pair::is_trivial(&hi) {
                        out.push(jsast::expr_stmt(hi));
                    }
                    out
                }
                (true, true) => Vec::new(),
            };
            stmts.extend(branch);
            return Ok(with_loc(loc, stmts));
        }
        let (value, scrut_ty) = self.scrutinee(scrut)?;
        Ok(with_loc(
            loc,
            match (then_.is_empty(), else_.is_empty()) {
                (false, true) => vec![jsast::if_(self.test(value, scrut_ty, test, false), then_)],
                (true, false) => vec![jsast::if_(self.test(value, scrut_ty, test, true), else_)],
                (false, false) => vec![jsast::if_else(
                    self.test(value, scrut_ty, test, false),
                    then_,
                    else_,
                )],
                (true, true) if inline => vec![jsast::expr_stmt(value)],
                (true, true) => Vec::new(),
            },
        ))
    }

    fn switch(
        &mut self,
        scrut: Scrut<RScrut>,
        arms: Vec<SwitchArm<BlockPayload, RScrut>>,
        default: Region<BlockPayload, RScrut>,
        label: Option<Label>,
    ) -> Res<Vec<Stmt>> {
        let loc = self.scrutinee_loc(&scrut);
        if let Some((pair, scrut_ty)) = self.scrutinee_i64_pair(&scrut)? {
            let mut setup = Vec::new();
            let pair = super::i64_pair::materialize_pair(self.cx, &mut setup, pair);
            let mut compiled_arms = Vec::with_capacity(arms.len());
            for arm in arms {
                let body = self.region(arm.body)?;
                let mut cmp_val = |v: u128| {
                    let lit = super::i64_pair::literal_pair(self.cx.decode(scrut_ty.ty(), v));
                    super::i64_pair::cmp_pair(
                        self.cx,
                        &mut setup,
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
                    (format!("$sw{id}"), false)
                }
            };
            let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
            if needs_label || rewrote {
                setup.push(jsast::labeled(sw_label, Stmt::Block(chain)));
            } else {
                setup.extend(chain);
            }
            return Ok(with_loc(loc, setup));
        }
        let scrut_repr = match &scrut {
            Scrut::Payload(scrutinee) => self.cx.scrut_repr(scrutinee),
            Scrut::Tmp(tmp) => self.tmp_repr(*tmp),
        };
        if let Some((enum_ty, none_variant, some_variant, none_expr)) =
            self.two_variant_niche_info(scrut_repr)
        {
            let (value, _) = self.scrutinee(scrut)?;
            let mut setup = Vec::new();
            let variants = value::enum_variants(self.cx.table, enum_ty);
            let (signed, bits) = self
                .cx
                .table
                .int_info(scrut_repr.ty())
                .unwrap_or((false, 128));
            let none_d = variants
                .get(none_variant as usize)
                .map(|v| resign(signed, bits, v.logical_discr as u128));
            let some_d = variants
                .get(some_variant as usize)
                .map(|v| resign(signed, bits, v.logical_discr as u128));
            let mut seen_none = false;
            let mut seen_some = false;
            let mut used_value = false;
            let mut compiled_arms = Vec::with_capacity(arms.len());
            let mut exhaustive_tail: Option<Vec<Stmt>> = None;
            for arm in arms {
                let mut has_none = false;
                let mut has_some = false;
                for v in arm.values {
                    let d = self.cx.case_value(scrut_repr.ty(), v);
                    if Some(d) == none_d {
                        has_none = true;
                    }
                    if Some(d) == some_d {
                        has_some = true;
                    }
                }
                let eff_none = has_none && !seen_none;
                let eff_some = has_some && !seen_some;
                if !eff_none && !eff_some {
                    continue;
                }
                let body = self.region(arm.body)?;
                seen_none |= eff_none;
                seen_some |= eff_some;
                // `value === none_expr` and `value !== none_expr` partition every JS value, so
                // once both variants are covered this arm is unconditionally reached as the `else`
                // tail (eliminating redundant `else if (x !== null) ... else throw $ur()`).
                if seen_none && seen_some {
                    exhaustive_tail = Some(body);
                    break;
                }
                let op = if eff_none {
                    BinOp::StrictEq
                } else {
                    BinOp::StrictNe
                };
                used_value = true;
                compiled_arms.push((jsast::binary(op, value.clone(), none_expr.clone()), body));
            }
            if !used_value && !jsast::is_droppable(&value) {
                setup.push(jsast::expr_stmt(value));
            }
            let mut chain = match exhaustive_tail {
                Some(tail) => tail,
                None => self.region(default)?,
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
                    (format!("$sw{id}"), false)
                }
            };
            let rewrote = rewrite_unlabeled_breaks(&mut chain, &sw_label);
            if needs_label || rewrote {
                setup.push(jsast::labeled(sw_label, Stmt::Block(chain)));
            } else {
                setup.extend(chain);
            }
            return Ok(with_loc(loc, setup));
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
        Ok(with_loc(
            loc,
            match label {
                Some(label) => vec![jsast::labeled(label_name(label), switch)],
                None => vec![switch],
            },
        ))
    }

    /// A fused condition has no statement at its definition. Attribute the
    /// emitted test (or its saved temporary) to that expression's origin.
    fn scrutinee_loc(&self, scrut: &Scrut<RScrut>) -> Option<Loc> {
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

    fn dispatch(
        &mut self,
        sel: SelId,
        label: Option<Label>,
        cases: Vec<(CaseId, Region<BlockPayload, RScrut>)>,
        trailing_break: bool,
    ) -> Res<Stmt> {
        self.sels.insert(sel);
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
                    jsast::string("rustc_codegen_js: bad block "),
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
    fn tmp_repr(&self, tmp: TmpId) -> ScrutRepr {
        self.tmps.get(&tmp).copied().unwrap_or(ScrutRepr::Scalar {
            ty: self.cx.usize_ty(),
        })
    }

    /// Returns `(enum_ty, sentinel_variant, payload_variant, sentinel_expr)` when `scrut`
    /// tests a 2-variant `NullNiche`, `SentinelNiche`, virtual `SentinelResult`, or virtual
    /// `NicheProduct` scrutinee.
    fn two_variant_niche_info(&self, scrut: ScrutRepr) -> Option<(TypeId, u32, u32, Expr)> {
        match scrut {
            ScrutRepr::SentinelNiche {
                enum_ty,
                sentinel_variant,
                payload_variant,
                ..
            } => {
                let se = self.cx.sentinel_err_expr()?;
                Some((enum_ty, sentinel_variant, payload_variant, se))
            }
            ScrutRepr::EnumTag { enum_ty, .. } => {
                let repr = self.cx.table.enum_repr(self.cx.table.peeled(enum_ty))?;
                let (none_variant, some_variant, _) = repr.niche_variants()?;
                let none_expr = value::niche_none_expr(self.cx.table, repr)?;
                Some((enum_ty, none_variant, some_variant, none_expr))
            }
            ScrutRepr::Scalar { .. } | ScrutRepr::StrictI32 { .. } => None,
        }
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
            ScrutRepr::EnumTag { enum_ty, .. } | ScrutRepr::SentinelNiche { enum_ty, .. } => {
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
            ScrutRepr::Scalar { .. } => {
                value::int_literal(self.cx.table, ty, raw).unwrap_or_else(|| jsast::num(raw as f64))
            }
        }
    }

    /// The variants of a tag scrutinee's enum whose discriminant `keep` accepts, as an `||`
    /// chain of equalities (or, negated, an `&&` chain of inequalities).
    fn tag_chain(
        &self,
        value: Expr,
        enum_ty: TypeId,
        scrut_ty: TypeId,
        keep: impl Fn(i128) -> bool,
        negated: bool,
    ) -> Expr {
        let (op, join) = if negated {
            (BinOp::StrictNe, BinOp::And)
        } else {
            (BinOp::StrictEq, BinOp::Or)
        };
        let variants = value::enum_variants(self.cx.table, enum_ty);
        let (signed, bits) = self.cx.table.int_info(scrut_ty).unwrap_or((false, 128));
        let mut tests: Vec<Expr> = Vec::new();
        for (index, variant) in variants.iter().enumerate() {
            let discr = resign(signed, bits, variant.logical_discr as u128);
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
        if let Some((enum_ty, none_variant, some_variant, none_expr)) =
            self.two_variant_niche_info(scrut)
        {
            if !matches!(test, Test::IsTrue) {
                let variants = value::enum_variants(self.cx.table, enum_ty);
                let (signed, bits) = self.cx.table.int_info(ty).unwrap_or((false, 128));
                let none_d = variants
                    .get(none_variant as usize)
                    .map(|v| resign(signed, bits, v.logical_discr as u128));
                let some_d = variants
                    .get(some_variant as usize)
                    .map(|v| resign(signed, bits, v.logical_discr as u128));
                let bound = |v: u128| self.cx.case_value(ty, v);
                let matches_d = |d: Option<i128>| -> bool {
                    let Some(d) = d else {
                        return false;
                    };
                    match test {
                        Test::Eq(v) => d == bound(v),
                        Test::Lt(v) => d > bound(v),
                        Test::Le(v) => d >= bound(v),
                        Test::InRange(range) => {
                            d >= bound(range.lo()) && d <= bound(range.hi_inclusive())
                        }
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
                    (true, false) => jsast::binary(BinOp::StrictEq, value, none_expr),
                    (false, true) => jsast::binary(BinOp::StrictNe, value, none_expr),
                };
            }
        }
        if let ScrutRepr::EnumTag { enum_ty, .. } | ScrutRepr::SentinelNiche { enum_ty, .. } = scrut
        {
            let bound = |v: u128| self.cx.case_value(ty, v);
            match test {
                Test::Eq(_) | Test::IsTrue => {}
                Test::Lt(v) => {
                    let bound = bound(v);
                    return self.tag_chain(value, enum_ty, ty, |d| d > bound, negated);
                }
                Test::Le(v) => {
                    let bound = bound(v);
                    return self.tag_chain(value, enum_ty, ty, |d| d >= bound, negated);
                }
                Test::InRange(range) => {
                    let (low, high) = (bound(range.lo()), bound(range.hi_inclusive()));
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
                if let Some(check) = super::ptr::simplify_addr_zero_eq(&value, &rhs) {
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

// ---------------------------------------------------------------------------------------------
// Sign bias (v1 `cfg_adapter.rs`)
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
    fn usize_ty(&self) -> TypeId {
        self.table
            .descriptors()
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
            .unwrap_or(TypeId(0))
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
                        match self.special_value(*base) {
                            Some(super::SpecialValueRepr::VirtualSentinel(vs)) => {
                                return ScrutRepr::SentinelNiche {
                                    ty,
                                    enum_ty: vs.shape.ty,
                                    sentinel_variant: vs.shape.err_variant,
                                    payload_variant: vs.shape.ok_variant,
                                };
                            }
                            Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                                return ScrutRepr::SentinelNiche {
                                    ty,
                                    enum_ty: vnp.shape.ty,
                                    sentinel_variant: vnp.shape.none_variant,
                                    payload_variant: vnp.shape.some_variant,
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
                if self.is_strict_i32_u32(value) {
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
                if let Some(&(source, scrut_signed)) = self.ptr_to_int().switch_zero_eqs.get(&value)
                {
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

// ---------------------------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------------------------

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

    /// What a terminator runs before it transfers control: a `Throw` throws its value; a
    /// `Return` parks its value for the `Region::Return` that follows (the region carries none).
    fn term_stmts(&mut self, block: RBlockId) -> Res<Vec<Stmt>> {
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
                {
                    let pending = self.prepare_sentinel_return(*v, shape)?;
                    self.state.pending_return = Some(super::PendingReturn::Sentinel(pending));
                    return Ok(Vec::new());
                }
                if let Some(shape) = self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .and_then(|result| result.niche_product())
                    .cloned()
                {
                    let pending = self.prepare_niche_product_return(*v, shape)?;
                    self.state.pending_return = Some(super::PendingReturn::NicheProduct(pending));
                    return Ok(Vec::new());
                }
                if self
                    .target_abi()
                    .and_then(|sig| sig.result.as_ref())
                    .is_some_and(|result| result.is_i64_pair())
                {
                    let (lo, hi) = self.pair_of(*v)?;
                    self.state.pending_return = Some(super::PendingReturn::I64Pair(lo, hi));
                    return Ok(Vec::new());
                }
                // A `()` (or other zero-sized) result is a bare `return`, as v1's unit function.
                let pending = if self.table.is_zst(self.ty_of(*v)?) {
                    None
                } else {
                    Some(super::PendingReturn::Value(self.expr_of(*v)?))
                };
                self.state.pending_return = pending;
                Ok(Vec::new())
            }
            RTerm::Return(None) => {
                self.state.pending_return = None;
                Ok(Vec::new())
            }
            RTerm::Throw(Some(v)) => Ok(vec![jsast::throw(self.expr_of(*v)?)]),
            RTerm::Throw(None) => {
                if let Some(name) = self.plan.invoke.as_ref().map(|inv| inv.exception.as_str()) {
                    let mut stmts = Vec::with_capacity(2);
                    if self.track_panic_unwind {
                        stmts.push(jsast::expr_stmt(shim_call(
                            ShimHelper::UnwindExit,
                            vec![jsast::id(name)],
                        )));
                    }
                    stmts.push(jsast::throw(jsast::id(name)));
                    Ok(stmts)
                } else {
                    Ok(Vec::new())
                }
            }
            _ => Ok(Vec::new()),
        }
    }

    /// Builds `($t = ..., $r1 = lanes[1], ..., $rK = lanes[K], lanes[0])` while snapshotting any
    /// later lane or return expression that references an earlier spill register into a fresh local
    /// before overwriting that spill register.
    fn emit_flat_lane_return_seq(&mut self, setup: Option<Expr>, mut lanes: Vec<Expr>) -> Expr {
        let mut ret_val = lanes.remove(0);
        let spill_names: Vec<String> = (0..lanes.len())
            .map(|index| spill_name_of(self.spills(), index as u32 + 1))
            .collect();
        let mut pre_assigns = Vec::new();
        for j in 1..lanes.len() {
            if spill_names[..j]
                .iter()
                .any(|s| super::ast_util::expr_mentions_ident(&lanes[j], s))
            {
                let tmp = self.alloc_temp();
                let expr = std::mem::replace(&mut lanes[j], jsast::id(tmp.clone()));
                pre_assigns.push(jsast::assign(jsast::AssignTarget::ident(tmp), expr));
            }
        }
        if spill_names
            .iter()
            .any(|s| super::ast_util::expr_mentions_ident(&ret_val, s))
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
    fn return_stmt(&mut self) -> Res<Stmt> {
        match self.state.pending_return.take() {
            Some(super::PendingReturn::Sentinel(pending)) => self.emit_sentinel_return(pending),
            Some(super::PendingReturn::NicheProduct(pending)) => {
                self.emit_niche_product_return(pending)
            }
            Some(super::PendingReturn::I64Pair(lo, hi)) => {
                let spill_str = spill_name_of(self.spills(), 1);
                if super::ast_util::expr_mentions_ident(&lo, &spill_str) {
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
            Some(super::PendingReturn::Value(value)) => {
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

    /// The statements one op becomes: nothing for an inlined value (its expression is cached), an
    /// assignment for a named one, the effect's statements otherwise.
    pub fn op_stmts(&mut self, op: &Op) -> Res<Vec<Stmt>> {
        if let Some(stmts) = self.try_sentinel_or_virtual_op_stmts(op)? {
            return Ok(stmts);
        }
        if let Some(stmts) = self.try_pair_array_op_stmts(op)? {
            return Ok(stmts);
        }
        if let Some(stmts) = self.try_i64_op_stmts(op)? {
            return Ok(stmts);
        }
        if let Some(stmts) = self.try_physical_lane_op_stmts(op)? {
            return Ok(stmts);
        }
        if let Some(stmts) = self.try_ptr_to_int_op_stmts(op)? {
            return Ok(stmts);
        }
        // A call, an intrinsic, a host operation and a drop are lowered as statements plus a
        // value (`call.rs`): whatever the lowering has to run before the result is bound.
        if matches!(
            op.kind,
            OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
        ) && !self.is_byte_view_intrinsic(op)
        {
            return self.emit_call_like_op_stmts(op);
        }
        match op.result {
            Some(result) => self.emit_value_op_stmts(op, result),
            None => self.effect_stmts(op),
        }
    }

    fn try_ptr_to_int_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        let Some(result) = op.result else {
            return Ok(None);
        };
        if self.ptr_to_int().skipped_aliases.contains(&result) {
            return Ok(Some(Vec::new()));
        }
        if let Some(&root_plan) = self.ptr_to_int().roots.get(&result) {
            return match root_plan {
                super::ptr::PtrToIntRootPlan::Deferred(_) => Ok(Some(Vec::new())),
                super::ptr::PtrToIntRootPlan::AlignMask {
                    source,
                    mask,
                    eager_temp,
                } => {
                    if self.is_inline(result) {
                        if !matches!(op.kind, OpKind::Intrinsic { .. }) {
                            return Ok(Some(Vec::new()));
                        }
                        let expr = self.emit_ptr_align_mask_expr(source, mask)?;
                        if eager_temp {
                            let (bind, tmp) = self.temp(expr);
                            self.cache_expr(result, tmp);
                            return Ok(Some(vec![bind]));
                        }
                        self.cache_expr(result, expr);
                        return Ok(Some(Vec::new()));
                    }
                    let expr = self.emit_ptr_align_mask_expr(source, mask)?;
                    self.bind_scalar_result(result, Vec::new(), expr, false)
                        .map(Some)
                }
            };
        }
        if let Some(&info) = self.ptr_to_int().addr_diffs.get(&result) {
            if self.is_inline(result) {
                if info.eager_temp {
                    let expr = self.emit_addr_diff_expr(info)?;
                    let (bind, tmp) = self.temp(expr);
                    self.cache_expr(result, tmp);
                    return Ok(Some(vec![bind]));
                }
                if matches!(op.kind, OpKind::Intrinsic { .. }) {
                    let expr = self.emit_addr_diff_expr(info)?;
                    self.cache_expr(result, expr);
                    return Ok(Some(Vec::new()));
                }
                return Ok(Some(Vec::new()));
            }
            let expr = self.emit_addr_diff_expr(info)?;
            return self
                .bind_scalar_result(result, Vec::new(), expr, false)
                .map(Some);
        }
        if let Some(&info) = self.ptr_to_int().addr_zero_eqs.get(&result) {
            if self.is_inline(result) {
                if info.eager_temp {
                    let expr = self.emit_addr_zero_eq_expr(info)?;
                    let (bind, tmp) = self.temp(expr);
                    self.cache_expr(result, tmp);
                    return Ok(Some(vec![bind]));
                }
                return Ok(Some(Vec::new()));
            }
            let expr = self.emit_addr_zero_eq_expr(info)?;
            return self
                .bind_scalar_result(result, Vec::new(), expr, false)
                .map(Some);
        }
        Ok(None)
    }

    fn emit_ptr_align_mask_expr(
        &mut self,
        source: super::ptr::PtrToIntSource,
        mask: u32,
    ) -> Res<Expr> {
        let ptr_expr = self.expr_of(source.ptr)?;
        Ok(shim_call(
            ShimHelper::PtrAlignMask,
            vec![
                ptr_expr,
                jsast::num(source.stride as f64),
                jsast::num(f64::from(mask)),
            ],
        ))
    }

    fn emit_addr_diff_expr(&mut self, info: super::ptr::AddrDiffLowering) -> Res<Expr> {
        let lhs_ptr = self.expr_of(info.lhs_ptr)?;
        let rhs_ptr = self.expr_of(info.rhs_ptr)?;
        let mut args = vec![lhs_ptr, rhs_ptr];
        if info.stride > 1 {
            args.push(jsast::num(info.stride as f64));
        }
        let call = shim_call(ShimHelper::AddrDiff, args);
        Ok(if info.signed {
            value::simplify_i32_wrap(call)
        } else {
            call
        })
    }

    fn emit_addr_zero_eq_expr(&mut self, info: super::ptr::AddrZeroEqLowering) -> Res<Expr> {
        let ptr_expr = self.expr_of(info.ptr)?;
        let (setup, dup_ptr) = if info.const_u32 == 0 || super::ptr::is_duplicable_ptr(&ptr_expr) {
            (None, ptr_expr)
        } else {
            self.reread(ptr_expr, &[])
        };
        let addr_call = shim_call(
            ShimHelper::Addr,
            vec![dup_ptr, jsast::num(info.stride as f64)],
        );
        let wrapped = if info.cmp_signed {
            jsast::i32_wrap(addr_call)
        } else {
            jsast::u32_wrap(addr_call)
        };
        let const_expr = if info.cmp_signed {
            jsast::num(f64::from(info.const_u32 as i32))
        } else {
            jsast::num(f64::from(info.const_u32))
        };
        let check = super::ptr::simplify_addr_zero_eq(&wrapped, &const_expr)
            .unwrap_or_else(|| jsast::binary(BinOp::StrictEq, wrapped, const_expr));
        let result = if info.negated {
            jsast::not(check)
        } else {
            check
        };
        Ok(super::ptr::sequenced(setup, result))
    }

    fn try_sentinel_or_virtual_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if let OpKind::Drop {
            root: Root::Value(v),
            path,
            glue: rcgjs_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            if path.is_empty()
                && matches!(
                    self.special_value(*v),
                    Some(
                        super::SpecialValueRepr::VirtualSentinel(_)
                            | super::SpecialValueRepr::VirtualNicheProduct(_)
                    )
                )
            {
                return Ok(Some(Vec::new()));
            }
        }
        if let Some(shape) = self.sentinel_call_shape(op) {
            return self.sentinel_call_stmts(op, shape).map(Some);
        }
        if let Some(shape) = self.niche_product_call_shape(op) {
            return self.niche_product_call_stmts(op, &shape).map(Some);
        }
        if let Some(result) = op.result {
            match self.special_value(result).cloned() {
                Some(super::SpecialValueRepr::VirtualSentinel(vs)) => match vs.rep {
                    super::VirtualSentinelRep::InlineAlias(_)
                    | super::VirtualSentinelRep::InlineConstruct => return Ok(Some(Vec::new())),
                    super::VirtualSentinelRep::Slot { val_var, err_var } => match &op.kind {
                        OpKind::Move(src) | OpKind::Copy(src) => {
                            return self
                                .emit_assign_virtual_sentinel(&val_var, err_var.as_deref(), *src)
                                .map(Some);
                        }
                        OpKind::Aggregate { .. }
                        | OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant {
                            ..
                        }) => {
                            return self
                                .emit_construct_virtual_sentinel(
                                    &val_var,
                                    err_var.as_deref(),
                                    vs.shape,
                                    op,
                                )
                                .map(Some);
                        }
                        _ => {}
                    },
                },
                Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => match vnp.rep {
                    super::VirtualNicheProductRep::InlineAlias(_)
                    | super::VirtualNicheProductRep::InlineConstruct => {
                        return Ok(Some(Vec::new()));
                    }
                    super::VirtualNicheProductRep::Slot { lane_vars } => match &op.kind {
                        OpKind::Move(src) | OpKind::Copy(src) => {
                            return self
                                .emit_assign_virtual_niche_product(&lane_vars, *src)
                                .map(Some);
                        }
                        OpKind::Aggregate { .. }
                        | OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant {
                            ..
                        }) => {
                            return self
                                .emit_construct_virtual_niche_product(&lane_vars, &vnp.shape, op)
                                .map(Some);
                        }
                        _ => {}
                    },
                },
                Some(super::SpecialValueRepr::VirtualNichePayload) => {
                    if let OpKind::Field { base, .. } = &op.kind {
                        let resolved = self.resolve_virtual_niche_product(*base);
                        if let Some(vnp) = self.virtual_niche_product(resolved) {
                            if let super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep {
                                let primary = self
                                    .name_of(result)
                                    .ok_or_else(|| {
                                        decline(
                                            OpClass::Place,
                                            "virtual niche payload unwrap has no local name",
                                        )
                                    })?
                                    .to_owned();
                                let mut dst_lanes = Vec::with_capacity(lane_vars.len());
                                dst_lanes.push(primary);
                                for _ in 1..lane_vars.len() {
                                    dst_lanes.push(self.alloc_temp());
                                }
                                let mut stmts = Vec::with_capacity(lane_vars.len());
                                for (dst, src) in dst_lanes.iter().zip(lane_vars.iter()) {
                                    stmts.push(jsast::assign_stmt(
                                        jsast::AssignTarget::ident(dst.clone()),
                                        jsast::id(src.clone()),
                                    ));
                                }
                                let lane_exprs = dst_lanes.into_iter().map(jsast::id).collect();
                                let Some(virt_expr) = value::niche_payload_value(
                                    self.table,
                                    self.interns,
                                    &vnp.shape.payload,
                                    lane_exprs,
                                ) else {
                                    return Err(decline(
                                        OpClass::Place,
                                        "virtual niche payload rebuild failed",
                                    ));
                                };
                                self.bind_tagged_expr(result, virt_expr);
                                return Ok(Some(stmts));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // A tagged result is a virtual canonical object backed by captured scalar locals. Its
        // admission proof permits only field/discriminant reads and Move/Copy aliases leading to
        // those reads or another prepared direct call, so cloning the description would add an
        // `Object.assign` with no observable copy semantics. Propagate the virtual description
        // instead; a true escape was refused by the ABI planner and never reaches this path.
        if let (Some(result), OpKind::Move(source) | OpKind::Copy(source)) = (op.result, &op.kind) {
            match self.state.special_values.get(source).cloned() {
                Some(super::SpecialValueRepr::TaggedExpr(value)) => {
                    self.bind_tagged_expr(result, value);
                    return Ok(Some(Vec::new()));
                }
                Some(super::SpecialValueRepr::I64Overflow { lo, hi, ovf }) => {
                    self.state.bind_i64_overflow(result, lo, hi, ovf);
                    return Ok(Some(Vec::new()));
                }
                _ => {}
            }
        }
        if let (
            Some(result),
            OpKind::Field {
                base,
                variant: None,
                field,
            },
        ) = (op.result, &op.kind)
        {
            if let Some((lo, hi, ovf)) = self
                .state
                .i64_overflow(*base)
                .map(|(lo, hi, ovf)| (lo.clone(), hi.clone(), ovf.clone()))
            {
                return match field {
                    0 => self
                        .bind_i64_pair_result(result, Vec::new(), (lo, hi))
                        .map(Some),
                    1 => self
                        .bind_scalar_result(result, Vec::new(), ovf, false)
                        .map(Some),
                    _ => Err(decline(
                        OpClass::Place,
                        format!("field {field} of an i64 overflow pair"),
                    )),
                };
            }
        }
        Ok(None)
    }

    fn try_pair_array_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if self.pair_arrays().arrays.is_empty() {
            return Ok(None);
        }
        if let OpKind::Drop {
            root,
            path,
            glue: rcgjs_object::jir::semantic::DropGlue::None,
        } = &op.kind
        {
            let tracked = match root {
                Root::Cell(c) => self
                    .pair_arrays()
                    .get(super::i64_pair::PairArrayRoot::Cell(*c))
                    .is_some(),
                Root::Value(v) if path.is_empty() => {
                    let pa = self.pair_arrays();
                    pa.arrays
                        .contains_key(&super::i64_pair::PairArrayRoot::Value(*v))
                        || pa.whole_val_aliases.contains_key(v)
                        || pa.whole_ptrs.contains_key(v)
                        || pa.elem_ptrs.contains_key(v)
                        || pa.virtual_inits.contains(v)
                }
                _ => false,
            };
            if tracked {
                return Ok(Some(Vec::new()));
            }
        }
        if let Some(res) = op.result {
            let pa = self.pair_arrays();
            if pa.virtual_inits.contains(&res)
                || pa.whole_val_aliases.contains_key(&res)
                || pa.whole_ptrs.contains_key(&res)
            {
                return Ok(Some(Vec::new()));
            }
            if pa.elem_ptrs.contains_key(&res) {
                if let Some(init) = pa.dyn_ptr_inits.get(&res).copied() {
                    let idx_expr = match init {
                        super::i64_pair::DynElemPtrInit::FromIndexValue(iv) => self.expr_of(iv)?,
                        super::i64_pair::DynElemPtrInit::FromCapturedPtr(pv) => {
                            let src_name = self.name_of(pv).ok_or_else(|| {
                                decline(
                                    OpClass::Place,
                                    "captured dynamic pair-array pointer source has no name",
                                )
                            })?;
                            jsast::id(src_name)
                        }
                    };
                    let dst = self.name_of(res).ok_or_else(|| {
                        decline(
                            OpClass::Place,
                            "captured dynamic pair-array pointer has no name",
                        )
                    })?;
                    return Ok(Some(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst),
                        idx_expr,
                    )]));
                }
                return Ok(Some(Vec::new()));
            }
            if let Some(info) = pa.get(super::i64_pair::PairArrayRoot::Value(res)).cloned() {
                return self.emit_pair_array_init_from_op(&info, op, res).map(Some);
            }
            if let OpKind::Deref(ptr) = &op.kind {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_read(res, elem_ptr).map(Some);
                }
            }
            return Ok(None);
        }
        match &op.kind {
            OpKind::CellAlloc(cell) => {
                if let Some(info) = self
                    .pair_arrays()
                    .get(super::i64_pair::PairArrayRoot::Cell(*cell))
                    .cloned()
                {
                    if !info.skip_alloc_init {
                        if let super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } =
                            &info.storage
                        {
                            let alloc = || {
                                jsast::new(
                                    jsast::id("Int32Array"),
                                    vec![jsast::num(info.len as f64)],
                                )
                            };
                            return Ok(Some(vec![
                                jsast::assign_stmt(jsast::AssignTarget::ident(lo_arr), alloc()),
                                jsast::assign_stmt(jsast::AssignTarget::ident(hi_arr), alloc()),
                            ]));
                        }
                    }
                    return Ok(Some(Vec::new()));
                }
            }
            OpKind::CellStore { cell, v } => {
                if let Some(info) = self
                    .pair_arrays()
                    .get(super::i64_pair::PairArrayRoot::Cell(*cell))
                    .cloned()
                {
                    return self.emit_pair_array_whole_store(&info, *v).map(Some);
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if let Some(&elem_ptr) = self.pair_arrays().elem_ptrs.get(ptr) {
                    return self.emit_pair_array_elem_write(elem_ptr, *v).map(Some);
                }
                if let Some(&root) = self.pair_arrays().whole_ptrs.get(ptr) {
                    if let Some(info) = self.pair_arrays().get(root).cloned() {
                        return self.emit_pair_array_whole_store(&info, *v).map(Some);
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn pair_array_elem_index_expr(
        &mut self,
        index: super::i64_pair::PairArrayElemIndex,
    ) -> Res<Expr> {
        match index {
            super::i64_pair::PairArrayElemIndex::Const(k) => Ok(jsast::num(k as f64)),
            super::i64_pair::PairArrayElemIndex::InlineDynamic(iv) => self.expr_of(iv),
            super::i64_pair::PairArrayElemIndex::CapturedDynamic(pv) => {
                let name = self.name_of(pv).ok_or_else(|| {
                    decline(
                        OpClass::Place,
                        "captured dynamic pair-array pointer has no name",
                    )
                })?;
                Ok(jsast::id(name))
            }
        }
    }

    fn emit_pair_array_elem_read(
        &mut self,
        res: ValueId,
        elem_ptr: super::i64_pair::PairArrayElemPtr,
    ) -> Res<Vec<Stmt>> {
        let info = self
            .pair_arrays()
            .get(elem_ptr.root)
            .cloned()
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let mut stmts = Vec::new();
        let pair = match &info.storage {
            super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                let super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index else {
                    return Err(decline(
                        OpClass::Place,
                        "dynamic index into scalar-slot pair array",
                    ));
                };
                let (lo_name, hi_name) = slots
                    .get(&k)
                    .ok_or_else(|| decline(OpClass::Place, "missing scalar slot in pair array"))?;
                (jsast::id(lo_name), jsast::id(hi_name))
            }
            super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                let idx = self.pair_array_elem_index_expr(elem_ptr.index)?;
                let idx = super::i64_pair::materialize(self, &mut stmts, idx);
                (
                    jsast::index(jsast::id(lo_arr), idx.clone()),
                    jsast::index(jsast::id(hi_arr), idx),
                )
            }
        };
        self.bind_i64_pair_result(res, stmts, pair)
    }

    fn emit_pair_array_elem_write(
        &mut self,
        elem_ptr: super::i64_pair::PairArrayElemPtr,
        val: ValueId,
    ) -> Res<Vec<Stmt>> {
        let info = self
            .pair_arrays()
            .get(elem_ptr.root)
            .cloned()
            .ok_or_else(|| decline(OpClass::Place, "missing pair-array root metadata"))?;
        let (lo, hi) = self.pair_of(val)?;
        let mut stmts = Vec::new();
        match &info.storage {
            super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                let super::i64_pair::PairArrayElemIndex::Const(k) = elem_ptr.index else {
                    return Err(decline(
                        OpClass::Place,
                        "dynamic index into scalar-slot pair array",
                    ));
                };
                if let Some((lo_name, hi_name)) = slots.get(&k) {
                    super::i64_pair::emit_assign_pair(self, &mut stmts, lo_name, hi_name, (lo, hi));
                }
            }
            super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                let idx = self.pair_array_elem_index_expr(elem_ptr.index)?;
                super::i64_pair::emit_assign_typed_array_pair(
                    self,
                    &mut stmts,
                    lo_arr,
                    hi_arr,
                    idx,
                    (lo, hi),
                );
            }
        }
        Ok(stmts)
    }

    fn emit_pair_array_unpack_expr(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::i64_pair::PairArrayInfo,
        src: Expr,
    ) {
        match &info.storage {
            super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                super::i64_pair::emit_unpack_bigint_array_to_slots(
                    self, stmts, src, info.len, slots,
                );
            }
            super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                super::i64_pair::emit_unpack_bigint_array_to_typed_arrays(
                    self, stmts, src, info.len, lo_arr, hi_arr,
                );
            }
        }
    }

    fn emit_pair_array_elems(
        &mut self,
        stmts: &mut Vec<Stmt>,
        info: &super::i64_pair::PairArrayInfo,
        elem_pairs: Vec<(Expr, Expr)>,
    ) {
        match &info.storage {
            super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                let mut assigns = Vec::with_capacity(slots.len() * 2);
                for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
                    if let Some((lo_name, hi_name)) = slots.get(&k) {
                        assigns.push((lo_name.clone(), lo));
                        assigns.push((hi_name.clone(), hi));
                    } else {
                        if !jsast::is_droppable(&lo) {
                            stmts.push(Stmt::ExprStmt(lo));
                        }
                        if !jsast::is_droppable(&hi) {
                            stmts.push(Stmt::ExprStmt(hi));
                        }
                    }
                }
                super::i64_pair::emit_parallel_scalar_assigns(self, stmts, assigns);
            }
            super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                let self_ref = elem_pairs.iter().any(|(lo, hi)| {
                    super::ast_util::expr_mentions_ident(lo, lo_arr)
                        || super::ast_util::expr_mentions_ident(lo, hi_arr)
                        || super::ast_util::expr_mentions_ident(hi, lo_arr)
                        || super::ast_util::expr_mentions_ident(hi, hi_arr)
                });
                let alloc =
                    || jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)]);
                let (dst_lo, dst_hi) = if self_ref {
                    (self.alloc_temp(), self.alloc_temp())
                } else {
                    (lo_arr.clone(), hi_arr.clone())
                };
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(&dst_lo),
                    alloc(),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(&dst_hi),
                    alloc(),
                ));
                for (k, (lo, hi)) in elem_pairs.into_iter().enumerate() {
                    if super::i64_pair::const_i32(&lo) != Some(0) {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id(&dst_lo), jsast::num(k as f64)),
                            lo,
                        ));
                    }
                    if super::i64_pair::const_i32(&hi) != Some(0) {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(jsast::id(&dst_hi), jsast::num(k as f64)),
                            hi,
                        ));
                    }
                }
                if self_ref {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(lo_arr),
                        jsast::id(dst_lo),
                    ));
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(hi_arr),
                        jsast::id(dst_hi),
                    ));
                }
            }
        }
    }

    fn emit_pair_array_whole_store(
        &mut self,
        info: &super::i64_pair::PairArrayInfo,
        src_v: ValueId,
    ) -> Res<Vec<Stmt>> {
        if self.pair_arrays().virtual_inits.contains(&src_v) {
            let def = self.def_of(src_v).ok_or_else(|| {
                decline(
                    OpClass::Place,
                    "virtual pair-array initializer has no defining op",
                )
            })?;
            return self.emit_pair_array_init_from_op(info, def, src_v);
        }
        let src_expr = self.expr_of(src_v)?;
        let mut stmts = Vec::new();
        self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr);
        Ok(stmts)
    }

    fn emit_pair_array_init_from_op(
        &mut self,
        info: &super::i64_pair::PairArrayInfo,
        op: &Op,
        res: ValueId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        match &op.kind {
            OpKind::Repeat { v, count } if *count as usize == info.len => {
                let (mut el_lo, mut el_hi) = self.pair_of(*v)?;
                match &info.storage {
                    super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                        if slots.len() > 1 {
                            el_lo = super::i64_pair::materialize(self, &mut stmts, el_lo);
                            el_hi = super::i64_pair::materialize(self, &mut stmts, el_hi);
                        }
                        let mut assigns = Vec::with_capacity(slots.len() * 2);
                        for (lo_name, hi_name) in slots.values() {
                            assigns.push((lo_name.clone(), el_lo.clone()));
                            assigns.push((hi_name.clone(), el_hi.clone()));
                        }
                        super::i64_pair::emit_parallel_scalar_assigns(self, &mut stmts, assigns);
                    }
                    super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                        if super::ast_util::expr_mentions_ident(&el_lo, lo_arr)
                            || super::ast_util::expr_mentions_ident(&el_lo, hi_arr)
                        {
                            let (bind, tmp) = self.temp(el_lo);
                            stmts.push(bind);
                            el_lo = tmp;
                        }
                        if super::ast_util::expr_mentions_ident(&el_hi, lo_arr)
                            || super::ast_util::expr_mentions_ident(&el_hi, hi_arr)
                        {
                            let (bind, tmp) = self.temp(el_hi);
                            stmts.push(bind);
                            el_hi = tmp;
                        }
                        let alloc = || {
                            jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)])
                        };
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(lo_arr),
                            alloc(),
                        ));
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(hi_arr),
                            alloc(),
                        ));
                        if super::i64_pair::const_i32(&el_lo) != Some(0) {
                            stmts.push(jsast::expr_stmt(jsast::call(
                                jsast::member(jsast::id(lo_arr), "fill"),
                                vec![el_lo],
                            )));
                        }
                        if super::i64_pair::const_i32(&el_hi) != Some(0) {
                            stmts.push(jsast::expr_stmt(jsast::call(
                                jsast::member(jsast::id(hi_arr), "fill"),
                                vec![el_hi],
                            )));
                        }
                    }
                }
                Ok(stmts)
            }
            OpKind::Aggregate { fields, .. } if fields.len() == info.len => {
                let mut elem_pairs = Vec::with_capacity(fields.len());
                for &fv in fields {
                    elem_pairs.push(self.pair_of(fv)?);
                }
                self.emit_pair_array_elems(&mut stmts, info, elem_pairs);
                Ok(stmts)
            }
            OpKind::Const(tree) => {
                let folded = match tree {
                    rcgjs_object::jir::semantic::ConstTree::Aggregate(elems)
                    | rcgjs_object::jir::semantic::ConstTree::Slice(elems)
                        if elems.len() == info.len =>
                    {
                        elems
                            .iter()
                            .map(|e| self.const_i64_pair(e, info.elem_ty))
                            .collect::<Option<Vec<_>>>()
                    }
                    rcgjs_object::jir::semantic::ConstTree::Unit => {
                        Some(vec![(jsast::num(0.0), jsast::num(0.0)); info.len])
                    }
                    _ => None,
                };
                if let Some(elem_pairs) = folded {
                    self.emit_pair_array_elems(&mut stmts, info, elem_pairs);
                } else {
                    let src = self.op_expr(op, res)?;
                    self.emit_pair_array_unpack_expr(&mut stmts, info, src);
                }
                Ok(stmts)
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                let src_expr = self.expr_of(*src)?;
                self.emit_pair_array_unpack_expr(&mut stmts, info, src_expr);
                Ok(stmts)
            }
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
                if !self.is_byte_view_intrinsic(op) =>
            {
                match self.lower_call_like(op)? {
                    Lowered::Value(mut prelude, expr) | Lowered::Virtual(mut prelude, expr) => {
                        self.emit_pair_array_unpack_expr(&mut prelude, info, expr);
                        Ok(prelude)
                    }
                    Lowered::Done(stmts) => Ok(stmts),
                    Lowered::Pair(..) => Err(decline(
                        OpClass::Call,
                        "pair-array call unexpectedly returned a scalar i64 pair",
                    )),
                }
            }
            _ => {
                let src = self.op_expr(op, res)?;
                self.emit_pair_array_unpack_expr(&mut stmts, info, src);
                Ok(stmts)
            }
        }
    }

    fn emit_fused_divrem_op_stmts(
        &mut self,
        result: ValueId,
        role: super::i64_pair::FusedDivRemRole,
        ty: TypeId,
        l: ValueId,
        r: ValueId,
    ) -> Res<Vec<Stmt>> {
        match role {
            super::i64_pair::FusedDivRemRole::Second { assigned_eagerly } => {
                if assigned_eagerly {
                    return Ok(Vec::new());
                }
                let pair = self
                    .state
                    .fused_divrem_pairs
                    .remove(&result)
                    .ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            format!("missing fused divrem partner value for {}", result.0),
                        )
                    })?;
                self.bind_i64_pair_result(result, Vec::new(), pair)
            }
            super::i64_pair::FusedDivRemRole::First(info) => {
                let signed = super::i64_pair::i64_signedness(self.table, ty).unwrap_or(false);
                let a = self.pair_of(l)?;
                let b = self.pair_of(r)?;
                let mut stmts = Vec::new();
                let (div_pair, rem_pair) =
                    super::i64_pair::div_rem_both_pair(self, &mut stmts, signed, a, b);
                let (first_pair, mut second_pair) = if info.first_is_rem {
                    (rem_pair, div_pair)
                } else {
                    (div_pair, rem_pair)
                };
                if !self.is_inline(result) {
                    if let Some(first_name) = self.name_of(result) {
                        let (first_lo, first_hi) = super::i64_pair::pair_names(first_name);
                        if super::ast_util::expr_mentions_ident(&second_pair.0, &first_lo)
                            || super::ast_util::expr_mentions_ident(&second_pair.0, &first_hi)
                        {
                            let (bind, tmp) = self.temp(second_pair.0);
                            stmts.push(bind);
                            second_pair.0 = tmp;
                        }
                        if super::ast_util::expr_mentions_ident(&second_pair.1, &first_lo)
                            || super::ast_util::expr_mentions_ident(&second_pair.1, &first_hi)
                        {
                            let (bind, tmp) = self.temp(second_pair.1);
                            stmts.push(bind);
                            second_pair.1 = tmp;
                        }
                    }
                }
                if info.assign_partner_eagerly {
                    let mut out = self.bind_i64_pair_result(result, stmts, first_pair)?;
                    let partner_name = self.name_of(info.partner).ok_or_else(|| {
                        decline(
                            OpClass::Rvalue,
                            "eagerly assigned fused divrem partner has no name",
                        )
                    })?;
                    let (p_lo, p_hi) = super::i64_pair::pair_names(partner_name);
                    super::i64_pair::emit_assign_pair(self, &mut out, &p_lo, &p_hi, second_pair);
                    Ok(out)
                } else {
                    let sec_lo = snapshot_scratch(self, &mut stmts, second_pair.0);
                    let sec_hi = snapshot_scratch(self, &mut stmts, second_pair.1);
                    self.state
                        .fused_divrem_pairs
                        .insert(info.partner, (sec_lo, sec_hi));
                    self.bind_i64_pair_result(result, stmts, first_pair)
                }
            }
        }
    }

    fn try_i64_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        if let (Some(result), OpKind::Binary { op: bin, l, r, ty }) = (op.result, &op.kind) {
            if self.is_i64_ty(*ty) {
                let mut stmts = Vec::new();
                if self.carried_pairs.contains_key(&result) {
                    let signed = super::i64_pair::i64_signedness(self.table, *ty).unwrap_or(false);
                    let a = self.pair_of(*l)?;
                    let b = self.pair_of(*r)?;
                    let (lo, hi, ovf) =
                        super::i64_pair::with_overflow_pair(self, &mut stmts, *bin, signed, a, b);
                    let lo = snapshot_scratch(self, &mut stmts, lo);
                    let hi = snapshot_scratch(self, &mut stmts, hi);
                    let ovf = snapshot_scratch(self, &mut stmts, ovf);
                    self.state.bind_i64_overflow(result, lo, hi, ovf);
                    return Ok(Some(stmts));
                }
                let result_ty = self.ty_of(result)?;
                if self.is_i64_ty(result_ty) {
                    if let Some(role) = self.fused_divrem_role(result) {
                        return self
                            .emit_fused_divrem_op_stmts(result, role, *ty, *l, *r)
                            .map(Some);
                    }
                    let pair = self.i64_binary_pair_stmts(&mut stmts, *bin, *ty, *l, *r)?;
                    return self.bind_i64_pair_result(result, stmts, pair).map(Some);
                }
                let expr = self.i64_binary_expr_stmts(&mut stmts, *bin, *ty, result_ty, *l, *r)?;
                return self
                    .bind_scalar_result(result, stmts, expr, false)
                    .map(Some);
            }
        }
        if let (Some(result), OpKind::Cast { kind, v, from, to }) = (op.result, &op.kind) {
            let result_ty = self.ty_of(result)?;
            if self.is_i64_ty(result_ty) {
                let mut stmts = Vec::new();
                let pair = self.i64_cast_pair_stmts(&mut stmts, *kind, *from, *to, *v)?;
                return self.bind_i64_pair_result(result, stmts, pair).map(Some);
            }
            if self.is_i64_ty(*from) {
                let mut stmts = Vec::new();
                let expr = self.i64_cast_expr_stmts(&mut stmts, *kind, *from, *to, *v)?;
                return self
                    .bind_scalar_result(result, stmts, expr, false)
                    .map(Some);
            }
        }
        Ok(None)
    }

    fn try_physical_lane_op_stmts(&mut self, op: &Op) -> Res<Option<Vec<Stmt>>> {
        let is_call_like = matches!(
            op.kind,
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
        ) && !self.is_byte_view_intrinsic(op);
        if let Some(result) = op
            .result
            .filter(|result| self.plan.physical_slices.contains(result))
        {
            if is_call_like {
                let (mut prelude, value) = match self.lower_call_like(op)? {
                    Lowered::Value(prelude, value) | Lowered::Virtual(prelude, value) => {
                        (prelude, value)
                    }
                    Lowered::Done(stmts) => return Ok(Some(stmts)),
                    Lowered::Pair(..) => {
                        return Err(decline(
                            OpClass::Call,
                            "physical slice call unexpectedly returned i64 pair",
                        ));
                    }
                };
                self.record_allocation_origin(result, &value);
                prelude.extend(self.assign_physical_slice(result, value)?);
                return Ok(Some(prelude));
            }
            let value = match &op.kind {
                // A fat slice is a Copy value. Cloning its temporary JavaScript record would
                // reintroduce precisely the allocation the lanes remove.
                OpKind::Copy(source) | OpKind::Move(source) => self.expr_of(*source)?,
                _ => self.op_expr(op, result)?,
            };
            self.record_allocation_origin(result, &value);
            return self.assign_physical_slice(result, value).map(Some);
        }
        if let Some(result) = op
            .result
            .filter(|result| self.plan.physical_slots.contains(result))
        {
            if let Some(bv) = self.byte_view(result) {
                let off = match &op.kind {
                    OpKind::Copy(source) | OpKind::Move(source) => {
                        self.byte_view_off_expr(*source)?
                    }
                    _ => self.op_expr(op, result)?,
                };
                let value = mires_jsast::ptr::slot(self.byte_view_base_expr(bv, result)?, off);
                self.record_allocation_origin(result, &value);
                return self.assign_physical_slot(result, value).map(Some);
            }
            if is_call_like {
                let (mut prelude, value) = match self.lower_call_like(op)? {
                    Lowered::Value(prelude, value) | Lowered::Virtual(prelude, value) => {
                        (prelude, value)
                    }
                    Lowered::Done(stmts) => return Ok(Some(stmts)),
                    Lowered::Pair(..) => {
                        return Err(decline(
                            OpClass::Call,
                            "physical slot call unexpectedly returned i64 pair",
                        ));
                    }
                };
                self.record_allocation_origin(result, &value);
                prelude.extend(self.assign_physical_slot(result, value)?);
                return Ok(Some(prelude));
            }
            let value = match &op.kind {
                OpKind::Copy(source) | OpKind::Move(source) => self.expr_of(*source)?,
                _ => self.op_expr(op, result)?,
            };
            self.record_allocation_origin(result, &value);
            return self.assign_physical_slot(result, value).map(Some);
        }
        Ok(None)
    }

    fn emit_call_like_op_stmts(&mut self, op: &Op) -> Res<Vec<Stmt>> {
        if let Some(result) = op.result.filter(|result| self.is_inline(*result)) {
            // Spelled at its one use site (`JsCx::expr_of`) — but the statements its lowering
            // needs have no position there, so they are emitted here, at the definition, and
            // the value is cached for the use to read back. The plan promises the use is in
            // the same block after the definition with only commuting ops in between, so
            // that is evaluating in order.
            let (prelude, value, virtual_tagged) = match self.lower_call_like(op)? {
                Lowered::Value(prelude, value) => (prelude, value, false),
                Lowered::Virtual(prelude, value) => (prelude, value, true),
                Lowered::Pair(prelude, pair) => {
                    if self.is_bigint_native(result) {
                        let signed =
                            super::i64_pair::i64_signedness(self.table, self.ty_of(result)?)
                                .unwrap_or(false);
                        let packed = super::i64_pair::pack_bigint(signed, pair.0, pair.1);
                        self.cache_expr(result, packed);
                        return Ok(prelude);
                    }
                    return self.bind_i64_pair_result(result, prelude, pair);
                }
                Lowered::Done(_) => {
                    return Err(decline(
                        OpClass::Call,
                        "an inlined call whose lowering produces no value",
                    ));
                }
            };
            if self.is_i64_pair_value(result) {
                let mut out = prelude;
                let value = super::i64_pair::materialize(self, &mut out, value);
                let pair = super::i64_pair::unpack_bigint_exprs(value);
                return self.bind_i64_pair_result(result, out, pair);
            }
            if virtual_tagged {
                self.bind_tagged_expr(result, value);
                return Ok(prelude);
            }
            let repeated = self.reads_pointer_twice(result)?;
            if prelude.is_empty() && !repeated {
                return Ok(Vec::new());
            }
            let mut out = prelude;
            let value = if repeated {
                let (bind, name) = self.temp(value);
                out.push(bind);
                name
            } else {
                value
            };
            self.cache_expr(result, value);
            return Ok(out);
        }
        self.call_stmts(op)
    }

    fn emit_value_op_stmts(&mut self, op: &Op, result: ValueId) -> Res<Vec<Stmt>> {
        let result_ty = self.ty_of(result)?;
        if self.is_i64_pair_value(result) {
            return self.emit_i64_value_op_stmts(op, result, result_ty);
        }
        // An inline value is spelled at its use site (`JsCx::expr_of`).
        if self.is_inline(result) {
            return Ok(Vec::new());
        }
        if let Some(stmts) = self.try_scalarize_soa_view(op, result)? {
            return Ok(stmts);
        }
        let expr = self.op_expr(op, result)?;
        self.record_allocation_origin(result, &expr);
        // A zero-sized value reads as `undefined` everywhere (`expr_of`), so its assignment has
        // nothing to say; a call's effects still run.
        if self.table.is_zst(self.ty_of(result)?)
            && !matches!(
                op.kind,
                OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. }
            )
        {
            return Ok(Vec::new());
        }
        let Some(name) = self.name_of(result) else {
            // A value nobody reads and the plan did not name: evaluated for its effects, which for
            // the ops of this module there are none of, but a call has.
            return Ok(match &op.kind {
                OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. } => {
                    vec![jsast::expr_stmt(expr)]
                }
                _ => Vec::new(),
            });
        };
        Ok(vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(name),
            expr,
        )])
    }

    fn emit_i64_value_op_stmts(
        &mut self,
        op: &Op,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Vec<Stmt>> {
        let mut stmts = Vec::new();
        let pair = match &op.kind {
            OpKind::Const(tree) => match self.const_i64_pair(tree, result_ty) {
                Some(pair) => pair,
                None => {
                    let op_expr = self.op_expr(op, result)?;
                    let expr = super::i64_pair::materialize(self, &mut stmts, op_expr);
                    super::i64_pair::unpack_bigint_exprs(expr)
                }
            },
            OpKind::Copy(v) | OpKind::Move(v) => self.pair_of(*v)?,
            OpKind::Unary { op: un, v, .. } => self.i64_unary_pair_stmts(&mut stmts, *un, *v)?,
            OpKind::Aggregate {
                ty,
                active_field,
                fields,
                ..
            } if self.table.get(*ty).and_then(|d| d.js.transparent).is_some() => {
                let descriptor = self.table.get(*ty).expect("checked transparent");
                let inner = descriptor.js.transparent.expect("checked transparent");
                let is_union = matches!(
                    descriptor.kind,
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    }
                );
                if is_union && active_field.is_some_and(|active| active != inner.field) {
                    (jsast::num(0.0), jsast::num(0.0))
                } else {
                    let idx = if is_union { 0 } else { inner.field as usize };
                    match fields.get(idx) {
                        Some(field) => self.pair_of(*field)?,
                        None => (jsast::num(0.0), jsast::num(0.0)),
                    }
                }
            }
            OpKind::Deref(ptr) if self.opts.is_optimized() => {
                if let Some(pair) = super::intrinsics::try_lower_unscale_scalar_read_pair(
                    self, &mut stmts, result_ty, *ptr,
                )? {
                    pair
                } else {
                    let op_expr = self.op_expr(op, result)?;
                    let expr = super::i64_pair::materialize(self, &mut stmts, op_expr);
                    super::i64_pair::unpack_bigint_exprs(expr)
                }
            }
            _ => {
                let op_expr = self.op_expr(op, result)?;
                let expr = super::i64_pair::materialize(self, &mut stmts, op_expr);
                super::i64_pair::unpack_bigint_exprs(expr)
            }
        };
        self.bind_i64_pair_result(result, stmts, pair)
    }

    fn bind_i64_pair_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        (lo, hi): (Expr, Expr),
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            let lo = snapshot_scratch(self, &mut stmts, lo);
            let hi = snapshot_scratch(self, &mut stmts, hi);
            self.bind_pair(result, lo, hi);
            return Ok(stmts);
        }
        let Some(name) = self.name_of(result) else {
            if !super::i64_pair::is_trivial(&lo) {
                stmts.push(jsast::expr_stmt(lo));
            }
            if !super::i64_pair::is_trivial(&hi) {
                stmts.push(jsast::expr_stmt(hi));
            }
            return Ok(stmts);
        };
        let (dst_lo, dst_hi) = super::i64_pair::pair_names(name);
        super::i64_pair::emit_assign_pair(self, &mut stmts, &dst_lo, &dst_hi, (lo, hi));
        Ok(stmts)
    }

    fn bind_scalar_result(
        &mut self,
        result: ValueId,
        mut stmts: Vec<Stmt>,
        expr: Expr,
        has_effect: bool,
    ) -> Res<Vec<Stmt>> {
        if self.is_inline(result) {
            self.cache_expr(result, expr);
            return Ok(stmts);
        }
        if let Some(name) = self.name_of(result) {
            stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), expr));
        } else if has_effect || !super::i64_pair::is_trivial(&expr) {
            stmts.push(jsast::expr_stmt(expr));
        }
        Ok(stmts)
    }

    /// Assigns the `buf`/`off`/`len` locals that physically carry one logical fat slice.
    fn assign_physical_slice(&mut self, result: ValueId, value: Expr) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slice {} has no name", result.0),
            ));
        };
        let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF, ptr::LEN]);
        let mut out = Vec::with_capacity(4);
        if let Some(setup) = setup {
            out.push(jsast::expr_stmt(setup));
        }
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value.clone())),
            ("$len", ptr::slot_len(value)),
        ] {
            out.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(format!("{name}{suffix}")),
                lane,
            ));
        }
        Ok(out)
    }

    /// Assigns the `buf`/`off` locals that physically carry one logical thin pointer.
    fn assign_physical_slot(&mut self, result: ValueId, value: Expr) -> Res<Vec<Stmt>> {
        let Some(name) = self.name_of(result) else {
            return Err(decline(
                OpClass::Rvalue,
                format!("physical slot {} has no name", result.0),
            ));
        };
        let (setup, value) = self.reread(value, &[ptr::BUF, ptr::OFF]);
        let mut out = Vec::with_capacity(3);
        if let Some(setup) = setup {
            out.push(jsast::expr_stmt(setup));
        }
        for (suffix, lane) in [
            ("$buf", ptr::slot_buf(value.clone())),
            ("$off", ptr::slot_off(value)),
        ] {
            out.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(format!("{name}{suffix}")),
                lane,
            ));
        }
        Ok(out)
    }

    fn is_byte_view_intrinsic(&self, op: &Op) -> bool {
        if !self.bstr_enabled() {
            return false;
        }
        let OpKind::Intrinsic { name, args, .. } = &op.kind else {
            return false;
        };
        let Some(result) = op.result else {
            return false;
        };
        let name_s = self.interns.str(*name).unwrap_or("");
        match name_s {
            "ptr_metadata" | "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                args.first().is_some_and(|v| self.byte_view(*v).is_some())
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned" => {
                args.len() == 2
                    && self
                        .byte_view(args[0])
                        .is_some_and(super::ByteView::is_thin_ptr)
                    && self
                        .byte_view(args[1])
                        .is_some_and(super::ByteView::is_thin_ptr)
            }
            "compare_bytes" => {
                args.len() == 3
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some())
            }
            "raw_eq" => {
                args.len() == 2
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some())
            }
            "transmute" | "transmute_unchecked" => {
                self.byte_view(result).is_some()
                    || (args.len() == 1
                        && self.byte_view(args[0]).is_some()
                        && self.ty_of(result).ok().is_some_and(|ty| {
                            super::byte_view_analysis::is_immutable_str_ref_pub(self.table, ty)
                        }))
            }
            "offset" | "arith_offset" | "slice_get_unchecked" => self.byte_view(result).is_some(),
            _ => false,
        }
    }

    fn member_or_field(expr: Expr, field: &str) -> Expr {
        if let Expr::Object(entries) = &expr {
            if let Some((_, value)) = entries.iter().find(|(k, _)| k == field) {
                return value.clone();
            }
        }
        jsast::member(expr, field)
    }

    fn is_unsigned_u32_val(&self, v: ValueId) -> bool {
        self.ty_of(v).ok().is_some_and(|ty| {
            matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                })
            )
        })
    }

    fn is_already_u32_expr(e: &Expr) -> bool {
        match e {
            Expr::Num(n) => n.is_finite() && *n >= 0.0 && *n <= 4294967295.0 && n.fract() == 0.0,
            Expr::Binary(BinOp::UShr, _, _) => true,
            _ => false,
        }
    }

    fn unsigned_add(a: Expr, b: Expr) -> Expr {
        if matches!(a, Expr::Num(n) if n == 0.0) {
            if Self::is_already_u32_expr(&b) {
                return b;
            }
            return jsast::binary(BinOp::UShr, b, jsast::num(0));
        }
        if matches!(b, Expr::Num(n) if n == 0.0) && Self::is_already_u32_expr(&a) {
            return a;
        }
        jsast::binary(BinOp::UShr, jsast::binary(BinOp::Add, a, b), jsast::num(0))
    }

    fn unsigned_add_val(&mut self, a: Expr, b_val: ValueId) -> Res<Expr> {
        let b = self.expr_of(b_val)?;
        if matches!(a, Expr::Num(n) if n == 0.0)
            && (self.is_unsigned_u32_val(b_val) || Self::is_already_u32_expr(&b))
        {
            return Ok(b);
        }
        Ok(Self::unsigned_add(a, b))
    }

    fn unsigned_sub(a: Expr, b: Expr) -> Expr {
        jsast::binary(BinOp::UShr, jsast::binary(BinOp::Sub, a, b), jsast::num(0))
    }

    fn byte_view_base_value_expr(&mut self, base: super::ByteViewBase) -> Res<Expr> {
        let expr = self.expr_of(base.value)?;
        if base.is_string_obj {
            return Ok(jsast::member(expr, "text"));
        }
        if self
            .byte_view(base.value)
            .is_some_and(|base_bv| matches!(base_bv, super::ByteView::VarSlice { .. }))
        {
            return Ok(Self::member_or_field(expr, mires_jsast::ptr::BUF));
        }
        Ok(expr)
    }

    pub(super) fn byte_view_base_expr(&mut self, bv: super::ByteView, v: ValueId) -> Res<Expr> {
        match bv {
            super::ByteView::FullSlice { base: Some(base) }
            | super::ByteView::VarSlice { base: Some(base) } => {
                self.byte_view_base_value_expr(base)
            }
            super::ByteView::FullSlice { base: None } => self.expr_of(v),
            super::ByteView::VarSlice { base: None } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::BUF,
            )),
            super::ByteView::ThinPtr { source } => match source {
                super::ThinPtrSource::Base(base)
                | super::ThinPtrSource::BaseAndSlice { base, .. } => {
                    self.byte_view_base_value_expr(base)
                }
                super::ThinPtrSource::BorrowSlice(slice_id) => {
                    if let Some(sbv) = self.byte_view(slice_id) {
                        self.byte_view_base_expr(sbv, slice_id)
                    } else {
                        self.expr_of(slice_id)
                    }
                }
            },
        }
    }

    pub(super) fn byte_view_off_expr(&mut self, v: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(v) else {
            return Ok(jsast::num(0));
        };
        match bv {
            super::ByteView::FullSlice { .. } => Ok(jsast::num(0)),
            super::ByteView::VarSlice { .. } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::OFF,
            )),
            super::ByteView::ThinPtr { .. } => {
                if self.plan.physical_slots.contains(&v) {
                    Ok(Self::member_or_field(
                        self.expr_of(v)?,
                        mires_jsast::ptr::OFF,
                    ))
                } else {
                    self.expr_of(v)
                }
            }
        }
    }

    pub(super) fn byte_view_len_expr(&mut self, v: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(v) else {
            return Ok(jsast::member(self.expr_of(v)?, "length"));
        };
        match bv {
            super::ByteView::FullSlice { .. } => {
                if self.plan.physical_slices.contains(&v) {
                    Ok(Self::member_or_field(
                        self.expr_of(v)?,
                        mires_jsast::ptr::LEN,
                    ))
                } else {
                    Ok(jsast::member(self.expr_of(v)?, "length"))
                }
            }
            super::ByteView::VarSlice { .. } => Ok(Self::member_or_field(
                self.expr_of(v)?,
                mires_jsast::ptr::LEN,
            )),
            super::ByteView::ThinPtr { .. } => Ok(jsast::num(0)),
        }
    }

    pub(super) fn byte_view_to_str_expr(&mut self, src: ValueId) -> Res<Expr> {
        let Some(bv) = self.byte_view(src) else {
            return self.expr_of(src);
        };
        match bv {
            super::ByteView::FullSlice { .. } => self.expr_of(src),
            super::ByteView::VarSlice { .. } => {
                let base = self.byte_view_base_expr(bv, src)?;
                let off = self.byte_view_off_expr(src)?;
                let len = self.byte_view_len_expr(src)?;
                let end = if matches!(off, Expr::Num(n) if n == 0.0) {
                    len
                } else {
                    Self::unsigned_add(off.clone(), len)
                };
                Ok(jsast::method_call(base, "slice", vec![off, end]))
            }
            super::ByteView::ThinPtr { .. } => Err(decline(
                OpClass::Place,
                "`js-str=bytes`: thin pointer cannot convert directly to &str".to_owned(),
            )),
        }
    }

    fn byte_view_deref_expr(&mut self, bv: super::ByteView, ptr: ValueId) -> Res<Expr> {
        let base = if let Some(slice_id) = bv.borrow_slice() {
            if self
                .byte_view(slice_id)
                .is_some_and(|s| matches!(s, super::ByteView::FullSlice { .. }))
            {
                self.expr_of(slice_id)?
            } else {
                self.byte_view_base_expr(bv, ptr)?
            }
        } else {
            self.byte_view_base_expr(bv, ptr)?
        };
        let off = self.byte_view_off_expr(ptr)?;
        Ok(jsast::method_call(base, "charCodeAt", vec![off]))
    }

    fn byte_view_op_expr(&mut self, op: &Op, result: ValueId) -> Res<Option<Expr>> {
        if !self.bstr_enabled() {
            return Ok(None);
        }
        if let Some(expr) = self.byte_view_consumer_expr(op, result)? {
            return Ok(Some(expr));
        }
        let Some(res_bv) = self.byte_view(result) else {
            return Ok(None);
        };
        self.byte_view_producer_expr(op, res_bv, result)
    }

    fn byte_view_consumer_expr(&mut self, op: &Op, result: ValueId) -> Res<Option<Expr>> {
        use mires_jir_ssa::repr::Proj;
        use rcgjs_object::jir::semantic::{BinaryOp, UnaryOp};
        match &op.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if self.byte_view(*v).is_some() => Ok(Some(self.byte_view_len_expr(*v)?)),
            OpKind::Deref(ptr) => {
                let Some(bv) = self.byte_view(*ptr) else {
                    return Ok(None);
                };
                Ok(Some(self.byte_view_deref_expr(bv, *ptr)?))
            }
            OpKind::Binary {
                op:
                    bin @ (BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge),
                l,
                r,
                ..
            } if self.byte_view(*l).is_some_and(super::ByteView::is_thin_ptr)
                && self.byte_view(*r).is_some_and(super::ByteView::is_thin_ptr) =>
            {
                let js_op = match bin {
                    BinaryOp::Eq => BinOp::StrictEq,
                    BinaryOp::Ne => BinOp::StrictNe,
                    BinaryOp::Lt => BinOp::Lt,
                    BinaryOp::Le => BinOp::Le,
                    BinaryOp::Gt => BinOp::Gt,
                    BinaryOp::Ge => BinOp::Ge,
                    _ => unreachable!(),
                };
                Ok(Some(jsast::binary(
                    js_op,
                    self.byte_view_off_expr(*l)?,
                    self.byte_view_off_expr(*r)?,
                )))
            }
            OpKind::Intrinsic {
                name, types, args, ..
            } => self.byte_view_intrinsic_consumer_expr(result, *name, types, args),
            OpKind::Cast {
                kind:
                    rcgjs_object::jir::semantic::CastKind::Transmute
                    | rcgjs_object::jir::semantic::CastKind::PtrToPtr
                    | rcgjs_object::jir::semantic::CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if self.byte_view(*src).is_some()
                && super::byte_view_analysis::is_immutable_str_ref_pub(self.table, *to) =>
            {
                Ok(Some(self.byte_view_to_str_expr(*src)?))
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if path.as_slice() == [Proj::Deref]
                && self.byte_view(*src).is_some()
                && self.ty_of(result).ok().is_some_and(|ty| {
                    super::byte_view_analysis::is_immutable_str_ref_pub(self.table, ty)
                }) =>
            {
                Ok(Some(self.byte_view_to_str_expr(*src)?))
            }
            _ => Ok(None),
        }
    }

    fn byte_view_intrinsic_consumer_expr(
        &mut self,
        result: ValueId,
        name: rcgjs_object::jir::interns::StrId,
        types: &[TypeId],
        args: &[ValueId],
    ) -> Res<Option<Expr>> {
        let name_s = self.interns.str(name).unwrap_or("");
        match name_s {
            "ptr_metadata" if args.first().is_some_and(|v| self.byte_view(*v).is_some()) => {
                Ok(Some(self.byte_view_len_expr(args[0])?))
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                let Some((&ptr, bv)) = args
                    .first()
                    .and_then(|v| self.byte_view(*v).map(|bv| (v, bv)))
                else {
                    return Ok(None);
                };
                Ok(Some(self.byte_view_deref_expr(bv, ptr)?))
            }
            "ptr_offset_from" | "ptr_offset_from_unsigned"
                if args.len() == 2
                    && self
                        .byte_view(args[0])
                        .is_some_and(super::ByteView::is_thin_ptr)
                    && self
                        .byte_view(args[1])
                        .is_some_and(super::ByteView::is_thin_ptr) =>
            {
                let diff = jsast::binary(
                    BinOp::Sub,
                    self.byte_view_off_expr(args[0])?,
                    self.byte_view_off_expr(args[1])?,
                );
                let masked = if name_s == "ptr_offset_from" {
                    jsast::binary(BinOp::BitOr, diff, jsast::num(0))
                } else {
                    jsast::binary(BinOp::UShr, diff, jsast::num(0))
                };
                Ok(Some(masked))
            }
            "compare_bytes"
                if args.len() == 3
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some()) =>
            {
                let count = self.expr_of(args[2])?;
                Ok(Some(
                    match (self.byte_view(args[0]), self.byte_view(args[1])) {
                        (Some(bv0), Some(bv1)) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::BstrCmpRange, vec![b0, o0, b1, o1, count])
                        }
                        (Some(bv0), None) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let p1 = self.expr_of(args[1])?;
                            shim_call(ShimHelper::BstrCmpPtr, vec![b0, o0, p1, count])
                        }
                        (None, Some(bv1)) => {
                            let p0 = self.expr_of(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::PtrCmpBstr, vec![p0, b1, o1, count])
                        }
                        (None, None) => unreachable!(),
                    },
                ))
            }
            "raw_eq"
                if args.len() == 2
                    && (self.byte_view(args[0]).is_some() || self.byte_view(args[1]).is_some()) =>
            {
                let arr_len = types
                    .first()
                    .and_then(|t| value::kind(self.table, self.table.peeled(*t)))
                    .and_then(|k| match k {
                        TypeKind::Array { length, .. } => Some(*length),
                        _ => None,
                    });
                let Some(len) = arr_len else {
                    return Ok(None);
                };
                let n = jsast::num(len as f64);
                Ok(Some(
                    match (self.byte_view(args[0]), self.byte_view(args[1])) {
                        (Some(bv0), Some(bv1)) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            jsast::binary(
                                BinOp::StrictEq,
                                shim_call(ShimHelper::BstrCmpRange, vec![b0, o0, b1, o1, n]),
                                jsast::num(0),
                            )
                        }
                        (Some(bv0), None) => {
                            let b0 = self.byte_view_base_expr(bv0, args[0])?;
                            let o0 = self.byte_view_off_expr(args[0])?;
                            let arr = self.expr_of(args[1])?;
                            shim_call(ShimHelper::BstrEqArr, vec![b0, o0, arr, n])
                        }
                        (None, Some(bv1)) => {
                            let arr = self.expr_of(args[0])?;
                            let b1 = self.byte_view_base_expr(bv1, args[1])?;
                            let o1 = self.byte_view_off_expr(args[1])?;
                            shim_call(ShimHelper::BstrEqArr, vec![b1, o1, arr, n])
                        }
                        (None, None) => unreachable!(),
                    },
                ))
            }
            "transmute" | "transmute_unchecked"
                if args.len() == 1
                    && self.byte_view(args[0]).is_some()
                    && self.ty_of(result).ok().is_some_and(|ty| {
                        super::byte_view_analysis::is_immutable_str_ref_pub(self.table, ty)
                    }) =>
            {
                Ok(Some(self.byte_view_to_str_expr(args[0])?))
            }
            _ => Ok(None),
        }
    }

    fn byte_view_const_expr(
        tree: &rcgjs_object::jir::semantic::ConstTree,
        mode: super::ByteViewMode,
    ) -> Option<Expr> {
        let s = super::byte_view_analysis::const_u8_slice_str(tree)?;
        let len = s.chars().count();
        Some(match mode {
            super::ByteViewMode::FullSlice => jsast::string(s),
            super::ByteViewMode::VarSlice => {
                mires_jsast::ptr::fat_slice(jsast::string(s), jsast::num(0), jsast::num(len as f64))
            }
            super::ByteViewMode::ThinPtr => jsast::num(0),
        })
    }

    fn byte_view_producer_expr(
        &mut self,
        op: &Op,
        res_bv: super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        let expr = match &op.kind {
            OpKind::Const(tree) => {
                let Some(expr) = Self::byte_view_const_expr(tree, res_bv.mode()) else {
                    return self.byte_view_adt_or_field_expr(op, res_bv, result);
                };
                expr
            }
            OpKind::Cast {
                kind: rcgjs_object::jir::semantic::CastKind::PointerCoercion,
                v: src,
                ..
            } => {
                if let Some(const_expr) = self
                    .byte_view(*src)
                    .is_none()
                    .then(|| self.def_of(*src))
                    .flatten()
                    .and_then(|def| match &def.kind {
                        OpKind::Const(tree) => Self::byte_view_const_expr(tree, res_bv.mode()),
                        _ => None,
                    })
                {
                    return Ok(Some(const_expr));
                }
                self.byte_view_cast_or_alias(*src, res_bv, result)?
            }
            OpKind::Cast { v, .. } | OpKind::Copy(v) | OpKind::Move(v) => {
                self.byte_view_cast_or_alias(*v, res_bv, result)?
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name).unwrap_or(""),
                    "transmute" | "transmute_unchecked"
                ) && !args.is_empty() =>
            {
                self.byte_view_cast_or_alias(args[0], res_bv, result)?
            }
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            } => return self.byte_view_index_or_subslice_expr(*v, path, res_bv, result),
            OpKind::SliceView { ptr, len } => {
                self.byte_view_slice_view_expr(*ptr, *len, res_bv, result)?
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                let off = self.byte_view_off_expr(*l)?;
                self.unsigned_add_val(off, *r)?
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name).unwrap_or(""),
                    "offset" | "arith_offset" | "slice_get_unchecked"
                ) && args.len() >= 2 =>
            {
                let off = self.byte_view_off_expr(args[0])?;
                self.unsigned_add_val(off, args[1])?
            }
            _ => return self.byte_view_adt_or_field_expr(op, res_bv, result),
        };
        Ok(Some(expr))
    }

    fn byte_view_index_or_subslice_expr(
        &mut self,
        v: ValueId,
        path: &[mires_jir_ssa::repr::Proj],
        res_bv: super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        use mires_jir_ssa::repr::Proj;
        let expr = match path {
            [Proj::Deref] => self.byte_view_cast_or_alias(v, res_bv, result)?,
            [Proj::Deref, Proj::Index(idx)] => {
                let base_off = self.byte_view_off_expr(v)?;
                self.unsigned_add_val(base_off, *idx)?
            }
            [Proj::Deref, Proj::ConstantIndex {
                offset, from_end, ..
            }] => {
                let base_off = self.byte_view_off_expr(v)?;
                let idx = if *from_end {
                    if let Some(arr_len) = self.ty_of(v).ok().and_then(|ty| {
                        super::byte_view_analysis::is_immutable_byte_array_ptr(self.table, ty)
                    }) {
                        jsast::num(arr_len.saturating_sub(*offset) as f64)
                    } else {
                        Self::unsigned_sub(self.byte_view_len_expr(v)?, jsast::num(*offset as f64))
                    }
                } else {
                    jsast::num(*offset as f64)
                };
                if matches!(base_off, Expr::Num(n) if n == 0.0) {
                    idx
                } else {
                    Self::unsigned_add(base_off, idx)
                }
            }
            [Proj::Deref, Proj::Subslice { from, to, from_end }] => {
                let base = if let Some(sbv) = self.byte_view(v) {
                    self.byte_view_base_expr(sbv, v)?
                } else {
                    self.byte_view_base_expr(res_bv, result)?
                };
                let base_off = self.byte_view_off_expr(v)?;
                let new_off = if *from == 0 {
                    base_off
                } else if matches!(base_off, Expr::Num(n) if n == 0.0) {
                    jsast::num(*from as f64)
                } else {
                    Self::unsigned_add(base_off, jsast::num(*from as f64))
                };
                let new_len = if *from_end {
                    let base_len = self.byte_view_len_expr(v)?;
                    let trimmed = from.saturating_add(*to);
                    if trimmed == 0 {
                        base_len
                    } else {
                        Self::unsigned_sub(base_len, jsast::num(trimmed as f64))
                    }
                } else {
                    jsast::num(to.saturating_sub(*from) as f64)
                };
                mires_jsast::ptr::fat_slice(base, new_off, new_len)
            }
            _ => return Ok(None),
        };
        Ok(Some(expr))
    }

    fn byte_view_slice_view_expr(
        &mut self,
        ptr: ValueId,
        len: ValueId,
        res_bv: super::ByteView,
        result: ValueId,
    ) -> Res<Expr> {
        let base = if let Some(pbv) = self.byte_view(ptr) {
            self.byte_view_base_expr(pbv, ptr)?
        } else {
            self.byte_view_base_expr(res_bv, result)?
        };
        if matches!(res_bv, super::ByteView::FullSlice { .. }) {
            Ok(base)
        } else {
            let off = self.byte_view_off_expr(ptr)?;
            let len_expr = self.expr_of(len)?;
            Ok(mires_jsast::ptr::fat_slice(base, off, len_expr))
        }
    }

    fn byte_view_adt_or_field_expr(
        &mut self,
        op: &Op,
        res_bv: super::ByteView,
        result: ValueId,
    ) -> Res<Option<Expr>> {
        let expr = match &op.kind {
            OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant { variant, .. })
                if self.ty_of(result).ok().is_some_and(|ty| {
                    super::byte_view_analysis::direct_null_niche_byte_payload(self.table, ty)
                        .is_some_and(|(none_v, _, _, _, _)| *variant == none_v)
                }) =>
            {
                jsast::null()
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
                ..
            } => {
                if let Some((none_v, some_v, fidx, _, _)) =
                    super::byte_view_analysis::direct_null_niche_byte_payload(self.table, *ty)
                {
                    if *variant == none_v {
                        jsast::null()
                    } else if *variant == some_v {
                        let Some(&src) = fields.get(fidx as usize) else {
                            return Ok(None);
                        };
                        self.byte_view_cast_or_alias(src, res_bv, result)?
                    } else {
                        return Ok(None);
                    }
                } else if fields.len() == 2
                    && matches!(
                        self.table.get(*ty).map(|d| &d.kind),
                        Some(TypeKind::RawPointer { .. })
                    )
                {
                    self.byte_view_slice_view_expr(fields[0], fields[1], res_bv, result)?
                } else if let Some((d, inner)) = self
                    .table
                    .get(*ty)
                    .and_then(|d| d.js.transparent.map(|inner| (d, inner)))
                {
                    let is_union = matches!(
                        d.kind,
                        TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                    );
                    if is_union && active_field.is_some_and(|a| a != inner.field) {
                        return Ok(None);
                    }
                    let idx = if is_union { 0 } else { inner.field as usize };
                    let Some(&src) = fields.get(idx) else {
                        return Ok(None);
                    };
                    self.byte_view_cast_or_alias(src, res_bv, result)?
                } else {
                    return Ok(None);
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if self.ty_of(*base).ok().is_some_and(|bty| {
                super::byte_view_analysis::direct_null_niche_byte_payload(self.table, bty)
                    .is_some_and(|(_, some_v, fidx, _, _)| {
                        *variant == Some(some_v) && *field == fidx
                    })
            }) =>
            {
                self.byte_view_cast_or_alias(*base, res_bv, result)?
            }
            OpKind::Field { base, field, .. }
                if self
                    .ty_of(*base)
                    .ok()
                    .and_then(|bty| self.table.get(bty))
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|inner| inner.field == *field) =>
            {
                self.byte_view_cast_or_alias(*base, res_bv, result)?
            }
            _ => return Ok(None),
        };
        Ok(Some(expr))
    }

    fn byte_view_cast_or_alias(
        &mut self,
        src: ValueId,
        res_bv: super::ByteView,
        result: ValueId,
    ) -> Res<Expr> {
        match res_bv {
            super::ByteView::FullSlice { .. } => self.expr_of(src),
            super::ByteView::VarSlice { base } => {
                if self
                    .byte_view(src)
                    .is_some_and(|sbv| matches!(sbv, super::ByteView::VarSlice { .. }))
                {
                    self.expr_of(src)
                } else {
                    let base = if let Some(sbv) = self.byte_view(src) {
                        self.byte_view_base_expr(sbv, src)?
                    } else if base.is_some() {
                        self.byte_view_base_expr(res_bv, result)?
                    } else {
                        self.expr_of(src)?
                    };
                    let len = if self.byte_view(src).is_some() {
                        self.byte_view_len_expr(src)?
                    } else {
                        jsast::member(base.clone(), "length")
                    };
                    Ok(mires_jsast::ptr::fat_slice(base, jsast::num(0), len))
                }
            }
            super::ByteView::ThinPtr { .. } => self.byte_view_off_expr(src),
        }
    }

    /// The expression of a value-producing op (v1 `codegen_rvalue`/`codegen_operand`).
    pub(super) fn op_expr(&mut self, op: &Op, result: ValueId) -> Res<Expr> {
        let table = self.table;
        let result_ty = self.ty_of(result)?;
        // Every zero-sized value is `undefined` (`rvalue.rs:35-37`), whatever op produced it —
        // except a call, whose effects run either way, and a view, which describes a place even
        // when the SSA builder uses its zero-sized pointee type as a placeholder.
        let zst = table.is_zst(result_ty)
            && !matches!(
                op.kind,
                OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
            );
        if zst {
            // The operands are values, so reading them has no effect to preserve.
            return Ok(jsast::undefined());
        }
        if let Some(expr) = self.byte_view_op_expr(op, result)? {
            return Ok(expr);
        }
        match &op.kind {
            OpKind::Const(tree) => {
                if let Some(expr) = self.soa_const_expr(tree, result_ty)? {
                    return Ok(expr);
                }
                let expr = self.const_expr(tree, result_ty)?;
                Ok(self.normalize_uniform_enum_expr(result_ty, expr))
            }
            OpKind::Copy(v) => self.emit_copy_op(*v, result),
            OpKind::Move(v) => self.expr_of(*v),
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => self.emit_aggregate_op(*ty, *variant, *active_field, fields),
            OpKind::Repeat { v, count } => {
                let element_ty = self.ty_of(*v)?;
                let is_constant = self.is_inline(*v)
                    && self
                        .def_of(*v)
                        .is_some_and(|def| matches!(def.kind, OpKind::Const(_)));
                let elem_expr = self.expr_of(*v)?;
                Ok(self.repeat(element_ty, elem_expr, *count, is_constant))
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => self.emit_field_op(*base, *variant, *field, result, result_ty),
            OpKind::Discriminant(base) => self.emit_discriminant_op(*base, result, result_ty),
            OpKind::CellLoad(cell) => self.cell_expr(*cell),
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => self.borrow_view(root, path, *mutable),
            OpKind::RawView {
                root,
                path,
                mutable,
            } => {
                if self.is_direct_ref_copy_cast(result) || self.is_direct_swap_bare_arg(result) {
                    match (root, path.as_slice()) {
                        (Root::Value(v), [mires_jir_ssa::repr::Proj::Deref]) => {
                            return self.expr_of(*v);
                        }
                        (Root::Value(v), []) if self.is_direct_swap_bare_arg(result) => {
                            return self.expr_of(*v);
                        }
                        (Root::Cell(cell), []) if self.is_direct_swap_bare_arg(result) => {
                            return self.cell_expr(*cell);
                        }
                        _ => {}
                    }
                }
                self.raw_view(root, path, *mutable)
            }
            OpKind::SliceView { ptr: pointer, len } => {
                self.emit_slice_view_op(*pointer, *len, result_ty)
            }
            OpKind::Deref(pointer) => self.emit_deref_op(*pointer, result),
            OpKind::Binary { op: bin, l, r, ty } => {
                self.emit_binary_op(*bin, *l, *r, *ty, result, result_ty)
            }
            // `js-str=bytes`: closed byte-string views are handled by `byte_view_op_expr` above.
            OpKind::Unary { op: un, v, ty } => {
                let operand = self.expr_of(*v)?;
                let int32_only = self.is_int32_only(result);
                self.unary(*un, *ty, operand, int32_only)
            }
            OpKind::Cast { kind, v, from, to } => {
                if let Some(super::ptr::PtrToIntRootPlan::AlignMask { source, mask, .. }) =
                    self.ptr_to_int().roots.get(&result).copied()
                {
                    self.emit_ptr_align_mask_expr(source, mask)
                } else if self.is_direct_ref_copy_cast(result)
                    || self.is_direct_swap_bare_arg(result)
                {
                    self.expr_of(*v)
                } else {
                    let operand = self.expr_of(*v)?;
                    let int32_only = self.is_int32_only(result);
                    let smi_i31 = self.is_smi_i31_u32(result);
                    self.cast_with_flags(*kind, *from, *to, operand, int32_only, smi_i31)
                }
            }
            OpKind::Call { .. } | OpKind::Intrinsic { .. } | OpKind::Host { .. } => {
                self.call_expr(op)
            }
            // A spill register: a module-scope `let` the flat direct-call ABI writes on the way
            // out of a callee and the caller reads back (`jsc_link::plan::abi_flat`).
            OpKind::SpillRead(index) => Ok(jsast::id(spill_name_of(self.spills(), index.get()))),
            OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::Zombie(_)
            | OpKind::SpillWrite { .. } => {
                Err(decline(OpClass::Statement, "an effect op carries a result"))
            }
        }
    }

    fn emit_copy_op(&mut self, v: ValueId, result: ValueId) -> Res<Expr> {
        let value = self.expr_of(v)?;
        // A carried overflow pair is a scalar (`rvalue::carried_overflow_pairs`), and nothing
        // mutates one: its copy is the same value.
        if self.carried_pairs.contains_key(&result) {
            return Ok(value);
        }
        let ty = self.ty_of(v)?;
        // A committed carrier is cloned at its own shape: the baseline field-wise clone reads a
        // structure the value no longer has (Phase 4).
        match self.func.values[v].carrier {
            mires_jir_ssa::repr::Carrier::HostString | mires_jir_ssa::repr::Carrier::NativeMap => {
                Ok(value)
            }
            _ => Ok(if self.table.needs_clone(ty) {
                value::clone_expr_with(self.table, self.interns, ty, value, self.nested_clone)
            } else {
                value
            }),
        }
    }

    fn emit_aggregate_op(
        &mut self,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) -> Res<Expr> {
        let data_ty = fields.first().map(|field| self.ty_of(*field)).transpose()?;
        let values = fields
            .iter()
            .enumerate()
            .map(|(fi, field)| {
                let expr = self.expr_of(*field)?;
                if variant == 0
                    && active_field.is_none()
                    && self.is_smi_u32_field(ty, fi as u32)
                    && !self.is_strict_i32_u32(*field)
                {
                    Ok(JsCx::smi_i32_store(expr))
                } else {
                    Ok(expr)
                }
            })
            .collect::<Res<Vec<_>>>()?;
        let expr = self.aggregate(ty, variant, active_field, values, data_ty)?;
        Ok(self.normalize_uniform_enum_expr(ty, expr))
    }

    /// Normalizes an internal `EnumRepr::IntTag { fieldless: false }` variant object literal
    /// (`variants.len() >= 2`, `1..=12` plain non-ZST payload keys) to a single uniform V8 Hidden
    /// Class (padding absent payload keys with `undefined`) and hoists fieldless variants of deeply
    /// immutable (`!needs_clone`) enums into shared module-level singletons (`$es_h<hash>`).
    fn normalize_uniform_enum_expr(&mut self, ty: TypeId, expr: Expr) -> Expr {
        if !self.opts.is_optimized() {
            return expr;
        }
        let Expr::Object(entries) = expr else {
            return expr;
        };
        let peeled = self.table.peeled(ty);
        let Some(desc) = self.table.get(peeled) else {
            return Expr::Object(entries);
        };
        if !matches!(
            self.table.enum_repr(peeled),
            Some(EnumRepr::IntTag { fieldless: false })
        ) || desc.tag_key().is_some()
        {
            return Expr::Object(entries);
        }
        let is_multi_variant = matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if variants.len() >= 2
        );
        if !is_multi_variant {
            return Expr::Object(entries);
        }
        let Some((tag_key, tag_val)) = entries.first() else {
            return Expr::Object(entries);
        };
        if tag_key != "TAG" || !matches!(tag_val, Expr::Num(_)) {
            return Expr::Object(entries);
        }

        let normalized = value::pad_uniform_int_tag_expr(
            self.table,
            self.interns,
            peeled,
            Expr::Object(entries),
        );

        // Shared fieldless singleton hoisting when `plan::enum_repr` proved deep immutability
        // (`!needs_clone`) and we are lowering inside a linked module (`!self.items.is_empty()`).
        if !self.table.needs_clone(peeled) && !self.items.is_empty() {
            if let Expr::Object(ref final_entries) = normalized {
                let is_fieldless_const = final_entries
                    .first()
                    .is_some_and(|(k, v)| k == "TAG" && matches!(v, Expr::Num(_)))
                    && final_entries[1..]
                        .iter()
                        .all(|(_, v)| matches!(v, Expr::Undefined));
                if is_fieldless_const {
                    let key = jsast::expr_to_string(&normalized);
                    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                    for b in key.as_bytes() {
                        h ^= u64::from(*b);
                        h = h.wrapping_mul(0x0100_0000_01b3);
                    }
                    let name = format!("$es_h{h:016x}");
                    self.state
                        .hoisted_consts
                        .entry(rcgjs_object::item::JsName::new(name.clone()))
                        .or_insert(normalized);
                    return jsast::id(name);
                }
            }
        }

        normalized
    }

    fn emit_field_op(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        let table = self.table;
        if let Some(&pair) = self.carried_pairs.get(&base) {
            return self.carried_pair_field(pair, base, field);
        }
        match self.special_value(base).cloned() {
            Some(super::SpecialValueRepr::VirtualSentinel(vs)) => {
                if table.is_zst(result_ty) {
                    return Ok(jsast::undefined());
                }
                let resolved = self.resolve_virtual_sentinel(base);
                let super::VirtualSentinelRep::Slot { val_var, err_var } =
                    self.virtual_sentinel(resolved).expect("checked").rep
                else {
                    return Err(decline(
                        OpClass::Place,
                        "virtual sentinel field read has no backing slot",
                    ));
                };
                let vi = variant.unwrap_or(0);
                if vi == vs.shape.ok_variant && vs.shape.ok_field.is_some_and(|(f, _)| f == field) {
                    return Ok(jsast::id(val_var));
                }
                if vi == vs.shape.err_variant && vs.shape.err_field.is_some_and(|(f, _)| f == field)
                {
                    let Some(ev) = err_var else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual sentinel err payload slot missing",
                        ));
                    };
                    return Ok(jsast::id(ev));
                }
                return Err(decline(
                    OpClass::Place,
                    format!("field {field} on variant {vi} of virtual sentinel result"),
                ));
            }
            Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                if table.is_zst(result_ty) {
                    return Ok(jsast::undefined());
                }
                let resolved = self.resolve_virtual_niche_product(base);
                let super::VirtualNicheProductRep::Slot { lane_vars } =
                    self.virtual_niche_product(resolved).expect("checked").rep
                else {
                    return Err(decline(
                        OpClass::Place,
                        "virtual niche product field read has no backing slot",
                    ));
                };
                let vi = variant.unwrap_or(0);
                if vi == vnp.shape.some_variant && field == vnp.shape.some_field {
                    let lanes = lane_vars.into_iter().map(jsast::id).collect();
                    let Some(expr) = value::niche_payload_canonical_value(
                        self.table,
                        self.interns,
                        &vnp.shape.payload,
                        lanes,
                        self.opts.is_optimized(),
                    ) else {
                        return Err(decline(
                            OpClass::Place,
                            "virtual niche product payload reconstruction failed",
                        ));
                    };
                    return Ok(expr);
                }
                return Err(decline(
                    OpClass::Place,
                    format!("field {field} on variant {vi} of virtual niche product result"),
                ));
            }
            _ => {}
        }
        let base_ty = self.ty_of(base)?;
        if table.is_zst(result_ty)
            && matches!(
                table.enum_repr(table.peeled(base_ty)),
                Some(
                    EnumRepr::IntTag { fieldless: true }
                        | EnumRepr::NullNiche { .. }
                        | EnumRepr::SentinelNiche { .. }
                )
            )
        {
            return Ok(jsast::undefined());
        }
        let Some(descriptor) = table.field(base_ty, variant, field) else {
            return Err(decline(
                OpClass::Place,
                format!("field {field} of a type with no such field"),
            ));
        };
        if variant.is_none() && !table.is_zst(result_ty) {
            if let Some(soa_expr) = self.try_emit_soa_field_proj(base, field, result, result_ty)? {
                return Ok(soa_expr);
            }
            if let Some(punned) =
                self.try_emit_union_field_pun(base, base_ty, field, descriptor.key, result_ty)?
            {
                return Ok(punned);
            }
        }
        let base_expr = self.expr_of(base)?;
        let expr = value::field_expr(self.interns, base_expr, descriptor.key);
        if variant.is_none()
            && self.is_smi_u32_field(base_ty, field)
            && !self.is_strict_i32_u32(result)
        {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    /// Directly reads a single SoA column or flattened sub-aggregate when `OpKind::Field`
    /// projects through an inlined `OpKind::Deref` (and optional inlined `Field`/`Copy`/`Move`
    /// chain) of an SoA pointer, avoiding full element materialization (`({ kind, span }).kind`).
    fn try_emit_soa_field_proj(
        &mut self,
        base: ValueId,
        field: u32,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        if self.soa.is_none() || self.table.is_zst(result_ty) {
            return Ok(None);
        }
        let mut fields_rev = vec![field];
        let mut cur = base;
        let mut deref_ptr = None;
        for _ in 0..8 {
            if !self.is_inline(cur) {
                return Ok(None);
            }
            let Some(def) = self.def_of(cur) else {
                return Ok(None);
            };
            match &def.kind {
                OpKind::Move(prev) | OpKind::Copy(prev) => cur = *prev,
                OpKind::Field {
                    base: prev,
                    variant: None,
                    field: prev_field,
                } => {
                    fields_rev.push(*prev_field);
                    cur = *prev;
                }
                OpKind::Deref(ptr) => {
                    deref_ptr = Some(*ptr);
                    break;
                }
                _ => return Ok(None),
            }
        }
        let Some(ptr) = deref_ptr else {
            return Ok(None);
        };
        if self.unboxed_map_key_cell(ptr).is_some() {
            return Ok(None);
        }
        let (elem_ty, base_sub_path) = if let Some(sub) = self.state.soa_sub_ref(ptr) {
            (sub.elem_ty, sub.sub_path.clone())
        } else if let Ok(ptr_ty) = self.ty_of(ptr) {
            let Some(pt) = value::pointee_of(self.table, ptr_ty) else {
                return Ok(None);
            };
            if self.soa_layout(pt).is_none() {
                return Ok(None);
            }
            (pt, Vec::new())
        } else {
            return Ok(None);
        };
        let Some(layout) = self.soa_layout(elem_ty) else {
            return Ok(None);
        };
        let Some(mut cur_agg) = layout.aggregate_at(&base_sub_path) else {
            return Ok(None);
        };

        // Pre-validate the entire projection chain before lowering `pointee_place(ptr)`.
        enum Target {
            Leaf(crate::plan::soa_vec::SoaColIdx),
            Nested(Vec<u32>),
        }
        let mut full_sub_path = base_sub_path.clone();
        let mut landed_leaf: Option<(crate::plan::soa_vec::SoaColIdx, TypeId)> = None;
        for &fi in fields_rev.iter().rev() {
            if let Some((_, ref mut leaf_ty)) = landed_leaf {
                let Some(fdesc) = self.table.field(*leaf_ty, None, fi) else {
                    return Ok(None);
                };
                if !matches!(fdesc.key, FieldKey::Transparent) || self.table.is_zst(fdesc.ty) {
                    return Ok(None);
                }
                *leaf_ty = fdesc.ty;
                continue;
            }
            let Some(child) = cur_agg.child(fi) else {
                return Ok(None);
            };
            match &child.kind {
                crate::plan::soa_vec::SoaChildKind::Leaf { col_idx } => {
                    landed_leaf = Some((*col_idx, child.ty));
                }
                crate::plan::soa_vec::SoaChildKind::Nested(sub) => {
                    full_sub_path.push(fi);
                    cur_agg = sub;
                }
            }
        }
        let target = match landed_leaf {
            Some((col_idx, _)) => Target::Leaf(col_idx),
            None => Target::Nested(full_sub_path),
        };

        let walk = self.pointee_place(ptr)?;
        let super::place::JsPlace::SoaElem {
            buf,
            off,
            elem_ty: walk_elem,
            sub_path: walk_sub,
        } = walk.place
        else {
            return Ok(None);
        };
        if walk_elem != elem_ty || walk_sub != base_sub_path {
            return Ok(None);
        }

        match target {
            Target::Leaf(col_idx) => {
                let col = &layout.fields[col_idx];
                let raw = jsast::index(jsast::member(buf, col.col_name.clone()), off);
                if col.scalar.is_bool() {
                    Ok(Some(super::soa::decode_bool(raw)))
                } else if col.scalar == crate::plan::soa_vec::SoaScalar::SmiU32
                    && !self.is_strict_i32_u32(result)
                {
                    Ok(Some(jsast::u32_wrap(raw)))
                } else {
                    Ok(Some(raw))
                }
            }
            Target::Nested(sub_path) => {
                let Some(sub_agg) = layout.aggregate_at(&sub_path) else {
                    return Ok(None);
                };
                Ok(Some(self.soa_read_agg(layout, sub_agg, buf, off)))
            }
        }
    }

    /// Reinterprets a read of an inactive field of a multi-field `union` (e.g.
    /// `zerocopy::util::transmute_unchecked`'s `Transmute { src: ManuallyDrop::new(x) }.dst`)
    /// by transmuting from the active field via [`Self::try_transmute`].
    fn try_emit_union_field_pun(
        &mut self,
        base: ValueId,
        base_ty: TypeId,
        dst_field: u32,
        dst_key: FieldKey,
        result_ty: TypeId,
    ) -> Res<Option<Expr>> {
        let table = self.table;
        let peeled_base = table.peeled(base_ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Union {
                fields: ufields, ..
            },
            ..
        }) = table.get(peeled_base).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        if ufields.len() <= 1 || matches!(dst_key, FieldKey::Transparent) {
            return Ok(None);
        }

        // 1. Static fast path: trace `base` through `Copy`/`Move` to an `Aggregate` with a known
        //    `active_field`. If the active field differs from `dst_field`, transmute directly
        //    without allocating or reading an undefined property.
        let mut cur = base;
        let mut hops = 0usize;
        let mut static_active: Option<(u32, Option<ValueId>, bool)> = None;
        while hops < 8 {
            let Some(def) = self.def_of(cur) else {
                break;
            };
            match &def.kind {
                OpKind::Copy(v) | OpKind::Move(v) => {
                    cur = *v;
                    hops += 1;
                }
                OpKind::Aggregate {
                    active_field: Some(active),
                    fields,
                    ..
                } => {
                    let can_bypass_union = hops == 0 && self.is_inline(base);
                    static_active = Some((*active, fields.first().copied(), can_bypass_union));
                    break;
                }
                _ => break,
            }
        }
        if let Some((active, active_val, can_bypass_union)) = static_active {
            if active == dst_field {
                return Ok(None);
            }
            let Some(src_desc) = ufields.get(active as usize) else {
                return Ok(None);
            };
            if table.is_zst(src_desc.ty) {
                return Ok(None);
            }
            if can_bypass_union {
                let Some(val) = active_val else {
                    return Ok(None);
                };
                let src_expr = self.expr_of(val)?;
                if let Some(converted) =
                    self.try_transmute(src_desc.ty, result_ty, src_expr.clone(), 0)?
                {
                    return Ok(Some(converted));
                }
                let union_obj = self.aggregate(base_ty, 0, Some(active), vec![src_expr], None)?;
                return Ok(Some(value::field_expr(self.interns, union_obj, dst_key)));
            }
            let base_expr = self.expr_of(base)?;
            let src_expr = value::field_expr(self.interns, base_expr.clone(), src_desc.key);
            if let Some(converted) = self.try_transmute(src_desc.ty, result_ty, src_expr, 0)? {
                return Ok(Some(converted));
            }
            return Ok(Some(value::field_expr(self.interns, base_expr, dst_key)));
        }

        // 2. Dynamic fallback: `base` came from a cell, parameter, or deref so its active field is
        //    only known at runtime. If `u.<dst>` is `undefined`, check any other non-ZST union
        //    field that can be losslessly transmuted to `result_ty`.
        let other_fields: Vec<(FieldKey, TypeId)> = ufields
            .iter()
            .enumerate()
            .filter(|&(idx, f)| {
                idx != dst_field as usize
                    && !table.is_zst(f.ty)
                    && !matches!(f.key, FieldKey::Transparent)
            })
            .map(|(_, f)| (f.key, f.ty))
            .collect();
        if other_fields.is_empty() {
            return Ok(None);
        }
        let base_expr = self.expr_of(base)?;
        let (setup, u_ref) = self.reread(base_expr, &[]);
        let dst_read = value::field_expr(self.interns, u_ref.clone(), dst_key);
        let mut alternatives: Vec<(Expr, Expr)> = Vec::new();
        for (other_key, other_ty) in other_fields {
            let other_read = value::field_expr(self.interns, u_ref.clone(), other_key);
            if let Some(converted) =
                self.try_transmute(other_ty, result_ty, other_read.clone(), 0)?
            {
                alternatives.push((other_read, converted));
            }
        }
        if alternatives.is_empty() {
            return Ok(Some(super::ptr::sequenced(setup, dst_read)));
        }
        let mut fallback = dst_read.clone();
        for (other_read, converted) in alternatives.into_iter().rev() {
            fallback = jsast::cond(
                jsast::binary(BinOp::StrictNe, other_read, jsast::undefined()),
                converted,
                fallback,
            );
        }
        let expr = jsast::cond(
            jsast::binary(BinOp::StrictNe, dst_read.clone(), jsast::undefined()),
            dst_read,
            fallback,
        );
        Ok(Some(super::ptr::sequenced(setup, expr)))
    }

    fn emit_discriminant_op(
        &mut self,
        base: ValueId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        let table = self.table;
        match self.special_value(base).cloned() {
            Some(super::SpecialValueRepr::VirtualSentinel(vs)) => {
                let resolved = self.resolve_virtual_sentinel(base);
                let super::VirtualSentinelRep::Slot { val_var, .. } =
                    self.virtual_sentinel(resolved).expect("checked").rep
                else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual sentinel discriminant read has no backing slot",
                    ));
                };
                if self.plan.tag_values.contains(&result) {
                    return Ok(jsast::id(val_var));
                }
                let Some(se) = self.sentinel_err_expr() else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual sentinel discriminant missing sentinel binding",
                    ));
                };
                let discr_repr = table.int_repr(result_ty);
                return Ok(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id(val_var), se),
                    value::discriminant_literal(
                        table,
                        vs.shape.ty,
                        vs.shape.err_variant,
                        discr_repr,
                    ),
                    value::discriminant_literal(
                        table,
                        vs.shape.ty,
                        vs.shape.ok_variant,
                        discr_repr,
                    ),
                ));
            }
            Some(super::SpecialValueRepr::VirtualNicheProduct(vnp)) => {
                let resolved = self.resolve_virtual_niche_product(base);
                let super::VirtualNicheProductRep::Slot { lane_vars } =
                    self.virtual_niche_product(resolved).expect("checked").rep
                else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual niche product discriminant read has no backing slot",
                    ));
                };
                if self.plan.tag_values.contains(&result) {
                    return Ok(jsast::id(lane_vars[0].clone()));
                }
                let Some(se) = self.sentinel_err_expr() else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "virtual niche product discriminant missing sentinel binding",
                    ));
                };
                let discr_repr = table.int_repr(result_ty);
                return Ok(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id(lane_vars[0].clone()), se),
                    value::discriminant_literal(
                        table,
                        vnp.shape.ty,
                        vnp.shape.none_variant,
                        discr_repr,
                    ),
                    value::discriminant_literal(
                        table,
                        vnp.shape.ty,
                        vnp.shape.some_variant,
                        discr_repr,
                    ),
                ));
            }
            _ => {}
        }
        let base_ty = self.ty_of(base)?;
        let as_tag = self.plan.tag_values.contains(&result);
        let base_expr = self.expr_of(base)?;
        self.discriminant(base_ty, base_expr, result_ty, as_tag)
    }

    fn emit_slice_view_op(
        &mut self,
        pointer: ValueId,
        len: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        let table = self.table;
        let pointer_ty = self.ty_of(pointer)?;
        let data = self.expr_of(pointer)?;
        let len = self.expr_of(len)?;
        let Some(pointee) = value::pointee_of(table, result_ty) else {
            return Err(decline(OpClass::Rvalue, "SliceView at a non-pointer type"));
        };
        // A reference to an array: the array object is the buffer when the slice's element type
        // matches the array's element type. The test is on the pointee as well as the form,
        // because a thin form says only that the pointer is its pointee's reference form.
        // `from_raw_parts` takes its data half as any thin pointer (`*const ()`,
        // `*mut MaybeUninit<[T; N]>`, etc.); `build_fat` converts it from `pointer_ty` to the
        // slice element pointer, as v1's `aggregate_raw_ptr` does.
        let array_reference = table.pointer_form(pointer_ty) == Some(PointerForm::Thin)
            && matches!(
                (
                    value::pointee_of(table, pointer_ty)
                        .and_then(|pointee| value::kind(table, pointee)),
                    value::kind(table, pointee),
                ),
                (
                    Some(TypeKind::Array {
                        element: arr_element,
                        ..
                    }),
                    Some(TypeKind::Slice(slice_element)),
                ) if table.peeled(*arr_element) == table.peeled(*slice_element)
            );
        if array_reference {
            Ok(ptr::fat_slice(data, jsast::num(0), len))
        } else if matches!(value::kind(table, pointee), Some(TypeKind::Dynamic { .. })) {
            Ok(shim_call(ShimHelper::DynFromRaw, vec![data, len]))
        } else {
            self.build_fat(
                pointee,
                self.is_fat_str_ptr(result_ty),
                Some(pointer_ty),
                data,
                len,
            )
        }
    }

    /// Resolves an immutable constant `&&str` (`ConstTree::Reference(ConstTree::Reference(ConstTree::Str(id)))`)
    /// directly to its string text so `Deref` of `&"literal"` (from `<&str as PartialEq>::eq`) emits
    /// the string literal directly instead of hoisting `const $ms$h... = ["literal"];` + `$ms$h...[0]`.
    fn const_deref_str_text(&self, mut pointer: ValueId, result_ty: TypeId) -> Option<&str> {
        if self.is_fat_str() || !crate::lower::bstr::is_str_pointer(self.table, result_ty) {
            return None;
        }
        for _ in 0..8 {
            let ty = self.ty_of(pointer).ok()?;
            if !matches!(
                value::kind(self.table, self.table.peeled(ty)),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                return None;
            }
            let def = self.def_of(pointer)?;
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: rcgjs_object::jir::semantic::CastKind::Subtype,
                    v: src,
                    ..
                } => pointer = *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if path.is_empty() => pointer = *src,
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Reference(inner)) => {
                    if let rcgjs_object::jir::semantic::ConstTree::Reference(inner2) =
                        inner.as_ref()
                    {
                        if let rcgjs_object::jir::semantic::ConstTree::Str(id) = inner2.as_ref() {
                            return self.interns.str(*id);
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn emit_deref_op(&mut self, pointer: ValueId, result: ValueId) -> Res<Expr> {
        if self.unboxed_map_key_cell(pointer).is_some() {
            return self.expr_of(pointer);
        }
        if let Ok(result_ty) = self.ty_of(result) {
            if let Some(text) = self.const_deref_str_text(pointer, result_ty) {
                let text = text.to_owned();
                return Ok(self.string_literal(&text));
            }
        }
        let walk = self.pointee_place(pointer)?;
        let expr = self.read_place(&walk.place);
        if (walk.is_smi_u32() || self.is_smi_u32_ptr(pointer)) && !self.is_strict_i32_u32(result) {
            Ok(jsast::u32_wrap(expr))
        } else {
            Ok(expr)
        }
    }

    fn emit_binary_op(
        &mut self,
        bin: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        result: ValueId,
        result_ty: TypeId,
    ) -> Res<Expr> {
        if let Some(&pair) = self.carried_pairs.get(&result) {
            let (lhs, rhs) = (self.expr_of(l)?, self.expr_of(r)?);
            return self.carried_pair_value(pair.carrier, bin, ty, lhs, rhs);
        }
        if let Some(&info) = self.ptr_to_int().addr_diffs.get(&result) {
            return self.emit_addr_diff_expr(info);
        }
        if let Some(&info) = self.ptr_to_int().addr_zero_eqs.get(&result) {
            return self.emit_addr_zero_eq_expr(info);
        }
        if matches!(bin, BinaryOp::BitAnd | BinaryOp::Rem)
            && self.table.int_repr(result_ty) == IntRepr::Number
        {
            if let Some((res_signed, res_bits)) = self.table.int_info(result_ty) {
                if res_bits <= 32 {
                    let const_u32 = |v: ValueId| -> Option<u32> {
                        let raw = self.const_scalar_i32(v)? as u32;
                        Some(if res_bits < 32 {
                            raw & ((1u32 << res_bits) - 1)
                        } else {
                            raw
                        })
                    };
                    match bin {
                        BinaryOp::BitAnd => {
                            if let (Some(&m_val), Some(m_use)) =
                                (self.ptr_to_int().align_masked_values.get(&l), const_u32(r))
                            {
                                if (m_val & !m_use) == 0 {
                                    return self.expr_of(l);
                                }
                            }
                            if let (Some(&m_val), Some(m_use)) =
                                (self.ptr_to_int().align_masked_values.get(&r), const_u32(l))
                            {
                                if (m_val & !m_use) == 0 {
                                    return self.expr_of(r);
                                }
                            }
                        }
                        BinaryOp::Rem if !res_signed => {
                            if let (Some(&m_val), Some(c)) =
                                (self.ptr_to_int().align_masked_values.get(&l), const_u32(r))
                            {
                                if matches!(c, 2 | 4 | 8 | 16) && (m_val & !(c - 1)) == 0 {
                                    return self.expr_of(l);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let rhs_ty = self.ty_of(r)?;
        let (lhs, rhs) = if matches!(bin, BinaryOp::Eq | BinaryOp::Ne)
            && self.table.int_repr(ty) == rcgjs_object::jir::types::IntRepr::Number
            && self.table.int_info(ty) == Some((false, 32))
        {
            let l_strict = self.is_strict_i32_u32(l);
            let r_strict = self.is_strict_i32_u32(r);
            let lhs = if r_strict && !l_strict {
                if let Some(bits) = self.const_u32_bits(l) {
                    jsast::num(f64::from((bits as u32) as i32))
                } else {
                    self.expr_of(l)?
                }
            } else {
                self.expr_of(l)?
            };
            let rhs = if l_strict && !r_strict {
                if let Some(bits) = self.const_u32_bits(r) {
                    jsast::num(f64::from((bits as u32) as i32))
                } else {
                    self.expr_of(r)?
                }
            } else {
                self.expr_of(r)?
            };
            (lhs, rhs)
        } else {
            (self.expr_of(l)?, self.expr_of(r)?)
        };
        self.binary(super::rvalue::BinaryArgs {
            op: bin,
            ty,
            rhs_ty,
            result_ty,
            lhs,
            rhs,
            norm: self.u32_norm(result),
        })
    }

    /// A `CellAlloc` that creates its cell's container ([`plan::Plan::fresh_allocs`]): the cell
    /// holds an aggregate that MIR assembles field by field, so its storage is a new empty array or
    /// object (v1 `assembly.rs`). Under optimization, plain structs and uniform `IntTag` enums
    /// pre-populate canonical keys with `undefined` for monomorphic V8 Hidden Classes.
    fn fresh_container(&self, cell: CellId) -> Res<Vec<Stmt>> {
        if let Some(info) = self
            .pair_arrays()
            .get(super::i64_pair::PairArrayRoot::Cell(cell))
        {
            return Ok(match &info.storage {
                super::i64_pair::PairArrayStorage::ScalarSlots { .. } => Vec::new(),
                super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    let alloc =
                        || jsast::new(jsast::id("Int32Array"), vec![jsast::num(info.len as f64)]);
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::ident(lo_arr), alloc()),
                        jsast::assign_stmt(jsast::AssignTarget::ident(hi_arr), alloc()),
                    ]
                }
            });
        }
        let Some(container) = value::fresh_container_for(
            self.table,
            self.interns,
            self.cell_ty(cell)?,
            self.opts.is_optimized(),
        ) else {
            return Ok(Vec::new());
        };
        Ok(vec![jsast::assign_stmt(self.cell_target(cell)?, container)])
    }

    /// The statements of an op with no result.
    fn effect_stmts(&mut self, op: &Op) -> Res<Vec<Stmt>> {
        let table = self.table;
        match &op.kind {
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let base_ty = self.ty_of(*base)?;
                let Some(descriptor) = table.field(base_ty, *variant, *field) else {
                    return Err(decline(
                        OpClass::Place,
                        format!("field {field} of a type with no such field"),
                    ));
                };
                if table.is_zst(descriptor.ty)
                    && matches!(
                        table.enum_repr(table.peeled(base_ty)),
                        Some(
                            EnumRepr::IntTag { fieldless: true }
                                | EnumRepr::NullNiche { .. }
                                | EnumRepr::SentinelNiche { .. }
                        )
                    )
                {
                    let val = self.expr_of(*v)?;
                    return Ok(if jsast::is_droppable(&val) {
                        Vec::new()
                    } else {
                        vec![jsast::expr_stmt(val)]
                    });
                }
                if table.is_zst(descriptor.ty) {
                    // Nothing to store; the value is a JS value with no effect to keep.
                    let _ = self.expr_of(*v)?;
                    return Ok(Vec::new());
                }
                if matches!(descriptor.key, FieldKey::Transparent)
                    && self.is_i64_pair_value(*base)
                    && self.is_i64_ty(descriptor.ty)
                {
                    let Some(name) = self.name_of(*base) else {
                        return Err(decline(
                            OpClass::Place,
                            "a write to a place whose expression is not assignable (an inlined value used as storage)",
                        ));
                    };
                    let (dst_lo, dst_hi) = super::i64_pair::pair_names(name);
                    let (src_lo, src_hi) = self.pair_of(*v)?;
                    let mut stmts = Vec::new();
                    super::i64_pair::emit_assign_pair(
                        self,
                        &mut stmts,
                        &dst_lo,
                        &dst_hi,
                        (src_lo, src_hi),
                    );
                    return Ok(stmts);
                }
                let value = self.expr_of(*v)?;
                let value = if variant.is_none()
                    && self.is_smi_u32_field(base_ty, *field)
                    && !self.is_strict_i32_u32(*v)
                {
                    JsCx::smi_i32_store(value)
                } else {
                    value
                };
                let target = value::field_expr(self.interns, self.expr_of(*base)?, descriptor.key);
                self.write_place(JsPlace::Var(target), descriptor.ty, value)
            }
            OpKind::SetDiscriminant { base, variant } => {
                let base_ty = self.ty_of(*base)?;
                let target = self.expr_of(*base)?;
                self.set_discriminant(JsPlace::Var(target), base_ty, *variant)
            }
            // The prelude declares the cell (`let x = []` when boxed); bringing it into existence
            // is nothing at the alloc site, exactly as v1 declared every local once. The allocs
            // that make an aggregate's container are `payload`'s (`fresh_container`).
            OpKind::CellAlloc(_) => Ok(Vec::new()),
            OpKind::CellStore { cell, v } => {
                if self.is_dead_encode_utf8_scratch_cell(*cell) {
                    return Ok(Vec::new());
                }
                let value = self.expr_of(*v)?;
                // A boxed parameter cell: v1 builds the box in the prelude, `x = [x];`, so the
                // parameter's own binding becomes the box — only when the parameter's canonical
                // name is actually a formal parameter in the JS signature (not expanded into lanes).
                if self.plan.param_cells.get(cell).is_some_and(|p| p == v) {
                    let cell_name = self.cell_name(*cell)?;
                    if self.is_formal_param_name(cell_name) {
                        if !self.cell_boxed(*cell) {
                            return Ok(Vec::new());
                        }
                        return Ok(vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(cell_name),
                            jsast::array(vec![value]),
                        )]);
                    }
                }
                let cell_target = self.cell_target(*cell)?;
                let cell_ty = self.cell_ty(*cell)?;
                if !self.cell_boxed(*cell) && self.cell_preserves_identity(*cell, cell_ty) {
                    let cell_expr = cell_target.to_expr();
                    let overwrite =
                        self.overwrite_indirect(cell_ty, cell_expr.clone(), value.clone())?;
                    return Ok(vec![jsast::if_else(
                        jsast::binary(BinOp::StrictNe, cell_expr, jsast::undefined()),
                        overwrite,
                        vec![jsast::assign_stmt(cell_target, value)],
                    )]);
                }
                Ok(vec![jsast::assign_stmt(cell_target, value)])
            }
            OpKind::StoreThrough { ptr: pointer, v } => {
                // The store-back idiom an in-place mutation leaves behind
                // (`ssa.rs::set_discriminant`: `Deref` the view, mutate, store it back). Storing
                // a value back where it was just read from is a no-op — for an object pointee
                // the mutation already happened where the object lives, and for a scalar one the
                // value is unchanged — and `__rt.overwrite` implements a whole-aggregate write by
                // clearing the target first, so spelling it would *erase* the object.
                if self.stores_back(*pointer, *v)
                    && (!self.is_soa_ptr(*pointer) || !self.value_has_set_field(*v))
                {
                    return Ok(Vec::new());
                }
                let inline_whole_indirect_borrow = self.is_inline(*pointer)
                    && matches!(
                        self.def_of(*pointer),
                        Some(Op {
                            kind: OpKind::BorrowView {
                                root: Root::Value(_),
                                path,
                                ..
                            },
                            ..
                        }) if path.is_empty()
                    );
                let walk = self.pointee_place(*pointer)?;
                let value = self.expr_of(*v)?;
                let value = if (walk.is_smi_u32() || self.is_smi_u32_ptr(*pointer))
                    && !self.is_strict_i32_u32(*v)
                {
                    JsCx::smi_i32_store(value)
                } else {
                    value
                };
                if inline_whole_indirect_borrow && self.table.is_indirect(walk.ty) {
                    if let super::place::JsPlace::Var(target) = walk.place {
                        return self.overwrite_indirect(walk.ty, target, value);
                    }
                }
                self.write_place(walk.place, walk.ty, value)
            }
            OpKind::Assert {
                cond,
                expected,
                msg,
                track_caller,
            } => self.assert_stmts(*cond, *expected, msg, *track_caller),
            OpKind::Zombie(message) => {
                let message = self.interns.str(*message).unwrap_or("").to_owned();
                Ok(vec![jsast::expr_stmt(self.zombie(message))])
            }
            OpKind::SpillWrite { index, v } => Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(spill_name_of(self.spills(), index.get())),
                self.expr_of(*v)?,
            )]),
            // A call, an intrinsic, a host operation and a drop never reach here: `op_stmts`
            // routes them through `call.rs` before it looks at the result.
            _ => Err(decline(OpClass::Statement, "a value op carries no result")),
        }
    }

    /// The expression of a call-shaped op at a use site the plan inlined it into.
    ///
    /// An inlined value has no statement position, so a lowering that needs one is folded into a
    /// comma expression where every statement is an assignment, and declined otherwise.
    fn call_expr(&mut self, op: &Op) -> Res<Expr> {
        let lowered = self.lower_call_like(op)?;
        lowered.into_expr().ok_or_else(|| {
            decline(
                OpClass::Call,
                "an inlined call whose lowering needs a statement position",
            )
        })
    }

    /// The statements of a call-shaped op: what its lowering has to run, then the binding of its
    /// result (`base.rs`'s `write_place` after a call).
    fn call_stmts(&mut self, op: &Op) -> Res<Vec<Stmt>> {
        let (mut out, value) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            Lowered::Pair(prelude, pair) => {
                let Some(result) = op.result else {
                    let mut out = prelude;
                    if !super::i64_pair::is_trivial(&pair.0) {
                        out.push(jsast::expr_stmt(pair.0));
                    }
                    return Ok(out);
                };
                if self.is_bigint_native(result) {
                    let signed = super::i64_pair::i64_signedness(self.table, self.ty_of(result)?)
                        .unwrap_or(false);
                    let packed = super::i64_pair::pack_bigint(signed, pair.0, pair.1);
                    (prelude, packed)
                } else {
                    return self.bind_i64_pair_result(result, prelude, pair);
                }
            }
            Lowered::Virtual(prelude, value) => {
                let Some(result) = op.result else {
                    return Err(decline(
                        OpClass::Call,
                        "a virtual tagged call result has no JIR value",
                    ));
                };
                self.bind_tagged_expr(result, value);
                return Ok(prelude);
            }
        };
        if let Some(result) = op.result {
            if self.is_i64_pair_value(result) {
                let value = super::i64_pair::materialize(self, &mut out, value);
                let pair = super::i64_pair::unpack_bigint_exprs(value);
                return self.bind_i64_pair_result(result, out, pair);
            }
        }
        // A `Callee::Nop` call is nothing at all, and a zero-sized result is `undefined`
        // everywhere (`expr_of`), so neither is worth a statement of its own.
        if matches!(value, Expr::Undefined) {
            return Ok(out);
        }
        let mut named = None;
        if let Some(result) = op.result {
            if !self.table.is_zst(self.ty_of(result)?) {
                named = self.name_of(result);
            }
        }
        match named {
            Some(name) => out.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), value)),
            // Evaluated for its effects, which a call has and nothing else reaching here does.
            None => out.push(jsast::expr_stmt(value)),
        }
        Ok(out)
    }

    /// Lowers a direct call to a `SentinelResult` callee: captures into a virtual `(val, err)`
    /// pair on the fast unboxed path, materializes canonical `{ TAG, ... }` at escaping call
    /// sites, or clears `$r1` when the result is discarded.
    fn sentinel_call_stmts(
        &mut self,
        op: &Op,
        shape: crate::plan::abi_flat::SentinelResultShape,
    ) -> Res<Vec<Stmt>> {
        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "sentinel result call did not produce a JS call expression",
                ));
            }
        };
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Call,
                "sentinel result call missing sentinel error binding",
            ));
        };
        if let Some(result) = op.result {
            if let Some(vs) = self.virtual_sentinel(result) {
                let super::VirtualSentinelRep::Slot { val_var, err_var } = &vs.rep else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual sentinel call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(val_var.clone()),
                    call_expr,
                ));
                if shape.err_field.is_some() {
                    let spill_name = spill_name_of(self.spills(), 1);
                    let mut err_stmts = Vec::with_capacity(2);
                    if let Some(ev) = err_var {
                        err_stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(ev.clone()),
                            jsast::id(spill_name.clone()),
                        ));
                    }
                    err_stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(spill_name),
                        jsast::undefined(),
                    ));
                    out.push(jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id(val_var.clone()), se),
                        err_stmts,
                    ));
                }
                return Ok(out);
            }
            let dst = if self.is_inline(result) {
                let tmp_out = self.alloc_temp();
                self.cache_expr(result, jsast::id(tmp_out.clone()));
                Some(tmp_out)
            } else {
                self.name_of(result).map(str::to_owned)
            };
            if let Some(dst) = dst {
                let (bind, raw_id) = self.temp(call_expr);
                out.push(bind);
                let ok_obj = self.build_canonical_sentinel_variant(
                    shape,
                    shape.ok_variant,
                    shape.ok_field.map(|_| raw_id.clone()),
                )?;
                let spill_name = shape.err_field.map(|_| spill_name_of(self.spills(), 1));
                let err_obj = self.build_canonical_sentinel_variant(
                    shape,
                    shape.err_variant,
                    spill_name.as_deref().map(jsast::id),
                )?;
                let mut then_stmts = vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst.clone()),
                    err_obj,
                )];
                if let Some(spill_name) = spill_name {
                    then_stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(spill_name),
                        jsast::undefined(),
                    ));
                }
                let else_stmts = vec![jsast::assign_stmt(jsast::AssignTarget::ident(dst), ok_obj)];
                out.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, raw_id, se),
                    then_stmts,
                    else_stmts,
                ));
                return Ok(out);
            }
        }
        // Discarded result: still clear `$r1` on `Err` so GC does not retain the error value.
        if shape.err_field.is_some() {
            let spill_name = spill_name_of(self.spills(), 1);
            out.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, call_expr, se),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(spill_name),
                    jsast::undefined(),
                )],
            ));
        } else {
            out.push(jsast::expr_stmt(call_expr));
        }
        Ok(out)
    }

    /// Rebuilds the canonical `{ TAG, ... }` enum object for one variant of `SentinelResultShape`
    /// at an escaping call site.
    fn build_canonical_sentinel_variant(
        &self,
        shape: crate::plan::abi_flat::SentinelResultShape,
        variant: u32,
        payload: Option<Expr>,
    ) -> Res<Expr> {
        let variants = value::enum_variants(self.table, shape.ty);
        let Some(vdesc) = variants.get(variant as usize) else {
            return Err(decline(
                OpClass::Call,
                "sentinel result variant out of range",
            ));
        };
        let active_field = if variant == shape.ok_variant {
            shape.ok_field.map(|(f, _)| f)
        } else {
            shape.err_field.map(|(f, _)| f)
        };
        let mut entries = Vec::with_capacity(vdesc.fields.len());
        let mut payload = payload;
        for (fi, field) in vdesc.fields.iter().enumerate() {
            if matches!(field.key, rcgjs_object::jir::types::FieldKey::Transparent) {
                continue;
            }
            let key = match field.key {
                rcgjs_object::jir::types::FieldKey::Name(id) => {
                    self.interns.str(id).unwrap_or("").to_owned()
                }
                rcgjs_object::jir::types::FieldKey::Index(i) => i.to_string(),
                rcgjs_object::jir::types::FieldKey::Transparent => unreachable!(),
            };
            let expr = if active_field == Some(fi as u32) {
                payload.take().unwrap_or_else(jsast::undefined)
            } else {
                jsast::undefined()
            };
            entries.push((key, expr));
        }
        let expr = value::enum_value(self.table, self.interns, shape.ty, variant, entries)
            .ok_or_else(|| {
                decline(
                    OpClass::Call,
                    "sentinel result canonical materialization failed",
                )
            })?;
        Ok(if self.opts.is_optimized() {
            value::pad_uniform_int_tag_expr(
                self.table,
                self.interns,
                self.table.peeled(shape.ty),
                expr,
            )
        } else {
            expr
        })
    }

    /// Extracts `(is_ok, payload_expr)` from a virtual `Aggregate` or `Const(Variant)` op.
    fn extract_sentinel_construct(
        &mut self,
        shape: crate::plan::abi_flat::SentinelResultShape,
        op: &Op,
    ) -> Res<(bool, Option<Expr>)> {
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if *variant == shape.ok_variant {
                    let expr = match shape.ok_field {
                        Some((fi, _)) => Some(self.expr_of(fields[fi as usize])?),
                        None => None,
                    };
                    Ok((true, expr))
                } else if *variant == shape.err_variant {
                    let expr = match shape.err_field {
                        Some((fi, _)) => Some(self.expr_of(fields[fi as usize])?),
                        None => None,
                    };
                    Ok((false, expr))
                } else {
                    Err(decline(
                        OpClass::Rvalue,
                        "sentinel result aggregate variant out of range",
                    ))
                }
            }
            OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                if *variant == shape.ok_variant {
                    let expr = match shape.ok_field {
                        Some((fi, fty)) => Some(self.const_expr(&fields[fi as usize], fty)?),
                        None => None,
                    };
                    Ok((true, expr))
                } else if *variant == shape.err_variant {
                    let expr = match shape.err_field {
                        Some((fi, fty)) => Some(self.const_expr(&fields[fi as usize], fty)?),
                        None => None,
                    };
                    Ok((false, expr))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "sentinel result constant variant out of range",
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual sentinel construct",
            )),
        }
    }

    /// Writes a constructed `Ok(v)` / `Err(e)` directly into virtual sentinel slot `(dst_val, dst_err)`.
    fn emit_construct_virtual_sentinel(
        &mut self,
        dst_val: &str,
        dst_err: Option<&str>,
        shape: crate::plan::abi_flat::SentinelResultShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        let (is_ok, payload) = self.extract_sentinel_construct(shape, op)?;
        if is_ok {
            Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_val),
                payload.unwrap_or_else(jsast::undefined),
            )])
        } else {
            let Some(se) = self.sentinel_err_expr() else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual sentinel construct missing sentinel error binding",
                ));
            };
            let mut stmts = vec![jsast::assign_stmt(jsast::AssignTarget::ident(dst_val), se)];
            if let (Some(de), Some(err_expr)) = (dst_err, payload) {
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(de), err_expr));
            }
            Ok(stmts)
        }
    }

    /// Copies a virtual sentinel value `src` into `(dst_val, dst_err)`.
    fn emit_assign_virtual_sentinel(
        &mut self,
        dst_val: &str,
        dst_err: Option<&str>,
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_sentinel(src);
        let Some(vs) = self.virtual_sentinel(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual sentinel assignment source is not virtual",
            ));
        };
        match vs.rep {
            super::VirtualSentinelRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual sentinel construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_sentinel(dst_val, dst_err, vs.shape, def)
            }
            super::VirtualSentinelRep::Slot { val_var, err_var } => {
                let mut stmts = Vec::with_capacity(2);
                if dst_val != val_var {
                    stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_val),
                        jsast::id(val_var),
                    ));
                }
                if let (Some(de), Some(se)) = (dst_err, err_var.as_deref()) {
                    if de != se {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(de),
                            jsast::id(se),
                        ));
                    }
                }
                Ok(stmts)
            }
            super::VirtualSentinelRep::InlineAlias(_) => unreachable!("resolved above"),
        }
    }

    /// Parks the pending return payload for a callee returning `SentinelResultShape`.
    fn prepare_sentinel_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::SentinelResultShape,
    ) -> Res<super::PendingSentinelReturn> {
        if let Some(vs) = self.virtual_sentinel(v) {
            if vs.shape == shape {
                let resolved = self.resolve_virtual_sentinel(v);
                let vs = self.virtual_sentinel(resolved).expect("checked");
                return match vs.rep {
                    super::VirtualSentinelRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline sentinel return construct has no defining op",
                            ));
                        };
                        let (is_ok, payload) = self.extract_sentinel_construct(shape, def)?;
                        if is_ok {
                            Ok(super::PendingSentinelReturn::Ok(
                                payload.unwrap_or_else(jsast::undefined),
                            ))
                        } else {
                            Ok(super::PendingSentinelReturn::Err(payload))
                        }
                    }
                    super::VirtualSentinelRep::Slot { val_var, err_var } => {
                        Ok(super::PendingSentinelReturn::Virtual {
                            val: jsast::id(val_var),
                            err: err_var.map(jsast::id),
                        })
                    }
                    super::VirtualSentinelRep::InlineAlias(_) => unreachable!("resolved above"),
                };
            }
        }
        Ok(super::PendingSentinelReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    /// Emits `return` for a callee returning `SentinelResultShape`.
    fn emit_sentinel_return(&mut self, pending: super::PendingSentinelReturn) -> Res<Stmt> {
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Terminator,
                "sentinel result return missing sentinel error binding",
            ));
        };
        match pending {
            super::PendingSentinelReturn::Ok(expr) => {
                if matches!(expr, Expr::Undefined) {
                    Ok(jsast::ret_void())
                } else {
                    Ok(jsast::ret(expr))
                }
            }
            super::PendingSentinelReturn::Err(Some(err_expr)) => {
                let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                Ok(jsast::ret(jsast::seq(vec![
                    jsast::assign(spill, err_expr),
                    se,
                ])))
            }
            super::PendingSentinelReturn::Err(None) => Ok(jsast::ret(se)),
            super::PendingSentinelReturn::Virtual { val, err: None } => Ok(jsast::ret(val)),
            super::PendingSentinelReturn::Virtual {
                val,
                err: Some(err_expr),
            } => {
                let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                Ok(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, val.clone(), se.clone()),
                    jsast::seq(vec![jsast::assign(spill, err_expr), se]),
                    val,
                )))
            }
            super::PendingSentinelReturn::Canonical { value, shape } => {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical sentinel return at non-enum type",
                    ));
                };
                let Some(err_tag) =
                    value::variant_tag(self.table, self.interns, shape.ty, shape.err_variant)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical sentinel return err variant tag missing",
                    ));
                };
                let ok_key = shape
                    .ok_field
                    .and_then(|(f, _)| self.table.field(shape.ty, Some(shape.ok_variant), f))
                    .map(|fd| fd.key);
                let err_key = shape
                    .err_field
                    .and_then(|(f, _)| self.table.field(shape.ty, Some(shape.err_variant), f))
                    .map(|fd| fd.key);
                let mut read_names = vec![value::TAG.to_owned()];
                for key in ok_key.into_iter().chain(err_key) {
                    if let rcgjs_object::jir::types::FieldKey::Name(id) = key {
                        if let Some(s) = self.interns.str(id) {
                            read_names.push(s.to_owned());
                        }
                    }
                }
                let reads: Vec<&str> = read_names.iter().map(String::as_str).collect();
                let (setup, v) = self.reread(value, &reads);
                let is_err =
                    jsast::binary(BinOp::StrictEq, value::tag_expr(repr, v.clone()), err_tag);
                let err_branch = match err_key {
                    Some(key) => {
                        let spill = jsast::AssignTarget::ident(spill_name_of(self.spills(), 1));
                        jsast::seq(vec![
                            jsast::assign(spill, value::field_expr(self.interns, v.clone(), key)),
                            se,
                        ])
                    }
                    None => se,
                };
                let ok_branch = match ok_key {
                    Some(key) => value::field_expr(self.interns, v, key),
                    None => jsast::undefined(),
                };
                let body = jsast::cond(is_err, err_branch, ok_branch);
                Ok(jsast::ret(match setup {
                    Some(setup) => jsast::seq(vec![setup, body]),
                    None => body,
                }))
            }
        }
    }

    /// Lowers a direct call to a `NicheProduct` callee: captures lanes into a virtual slot on the
    /// unboxed path, materializes canonical `none_expr` / rebuilt payload at escaping call sites,
    /// or clears object-holding spill registers on `Some` when the result is discarded.
    fn niche_product_call_stmts(
        &mut self,
        op: &Op,
        shape: &crate::plan::abi_flat::NicheProductResultShape,
    ) -> Res<Vec<Stmt>> {
        let (mut out, call_expr) = match self.lower_call_like(op)? {
            Lowered::Done(stmts) => return Ok(stmts),
            Lowered::Value(prelude, value) => (prelude, value),
            _ => {
                return Err(decline(
                    OpClass::Call,
                    "niche product call did not produce a JS call expression",
                ));
            }
        };
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Call,
                "niche product call missing sentinel error binding",
            ));
        };
        let fields = shape.fields();
        let may_hold_obj = value::niche_payload_lane_may_hold_object(self.table, &shape.payload);
        if let Some(result) = op.result {
            if let Some(vnp) = self.virtual_niche_product(result) {
                let super::VirtualNicheProductRep::Slot { lane_vars } = vnp.rep else {
                    return Err(decline(
                        OpClass::Call,
                        "virtual niche product call result has no backing slot",
                    ));
                };
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane_vars[0].clone()),
                    call_expr,
                ));
                let mut some_stmts = Vec::with_capacity((fields as usize - 1) * 2);
                for index in 1..fields {
                    let spill_name = spill_name_of(self.spills(), index);
                    some_stmts.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(lane_vars[index as usize].clone()),
                        jsast::id(spill_name.clone()),
                    ));
                    if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                        some_stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name),
                            jsast::undefined(),
                        ));
                    }
                }
                if !some_stmts.is_empty() {
                    out.push(jsast::if_(
                        jsast::binary(BinOp::StrictNe, jsast::id(lane_vars[0].clone()), se),
                        some_stmts,
                    ));
                }
                return Ok(out);
            }
            let dst = if self.is_inline(result) {
                let tmp_out = self.alloc_temp();
                self.cache_expr(result, jsast::id(tmp_out.clone()));
                Some(tmp_out)
            } else {
                self.name_of(result).map(str::to_owned)
            };
            if let Some(dst) = dst {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical materialization at non-enum type",
                    ));
                };
                let Some(none_expr) = value::niche_none_expr(self.table, repr) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical materialization missing none expression",
                    ));
                };
                let (bind, raw_id) = self.temp(call_expr);
                out.push(bind);
                let then_stmts = vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst.clone()),
                    none_expr,
                )];
                let mut else_stmts = Vec::with_capacity((fields as usize) * 2);
                let mut lanes = Vec::with_capacity(fields as usize);
                lanes.push(raw_id.clone());
                for index in 1..fields {
                    let spill_name = spill_name_of(self.spills(), index);
                    let (bind_lane, lane_id) = self.temp(jsast::id(spill_name.clone()));
                    else_stmts.push(bind_lane);
                    if may_hold_obj.get(index as usize).copied().unwrap_or(false) {
                        else_stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(spill_name),
                            jsast::undefined(),
                        ));
                    }
                    lanes.push(lane_id);
                }
                let Some(some_obj) = value::niche_payload_canonical_value(
                    self.table,
                    self.interns,
                    &shape.payload,
                    lanes,
                    self.opts.is_optimized(),
                ) else {
                    return Err(decline(
                        OpClass::Call,
                        "niche product canonical payload materialization failed",
                    ));
                };
                else_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst),
                    some_obj,
                ));
                out.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, raw_id, se),
                    then_stmts,
                    else_stmts,
                ));
                return Ok(out);
            }
        }
        // Discarded result: clear any object-holding spill registers on `Some`.
        let clear_stmts: Vec<Stmt> = (1..fields)
            .filter(|index| may_hold_obj.get(*index as usize).copied().unwrap_or(false))
            .map(|index| {
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(spill_name_of(self.spills(), index)),
                    jsast::undefined(),
                )
            })
            .collect();
        if clear_stmts.is_empty() {
            out.push(jsast::expr_stmt(call_expr));
        } else {
            out.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, call_expr, se),
                clear_stmts,
            ));
        }
        Ok(out)
    }

    /// Extracts `(is_some, payload_expr)` from a virtual `Aggregate` or `Const(Variant)` op for a
    /// `NicheProductResultShape`.
    fn extract_niche_product_construct(
        &mut self,
        shape: &crate::plan::abi_flat::NicheProductResultShape,
        op: &Op,
    ) -> Res<(bool, Option<Expr>)> {
        match &op.kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if *variant == shape.none_variant {
                    Ok((false, None))
                } else if *variant == shape.some_variant {
                    let Some(&payload_v) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Rvalue,
                            "niche product aggregate payload field out of range",
                        ));
                    };
                    Ok((true, Some(self.expr_of(payload_v)?)))
                } else {
                    Err(decline(
                        OpClass::Rvalue,
                        "niche product aggregate variant out of range",
                    ))
                }
            }
            OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Variant { variant, fields }) => {
                if *variant == shape.none_variant {
                    Ok((false, None))
                } else if *variant == shape.some_variant {
                    let Some(payload_tree) = fields.get(shape.some_field as usize) else {
                        return Err(decline(
                            OpClass::Constant,
                            "niche product constant payload field out of range",
                        ));
                    };
                    let Some(field_desc) =
                        self.table
                            .field(shape.ty, Some(shape.some_variant), shape.some_field)
                    else {
                        return Err(decline(
                            OpClass::Constant,
                            "niche product constant payload descriptor missing",
                        ));
                    };
                    Ok((true, Some(self.const_expr(payload_tree, field_desc.ty)?)))
                } else {
                    Err(decline(
                        OpClass::Constant,
                        "niche product constant variant out of range",
                    ))
                }
            }
            _ => Err(decline(
                OpClass::Rvalue,
                "expected Aggregate or Const(Variant) for virtual niche product construct",
            )),
        }
    }

    /// Writes a constructed `None` / `Some(payload)` directly into virtual `NicheProduct` slot
    /// `dst_lanes`.
    fn emit_construct_virtual_niche_product(
        &mut self,
        dst_lanes: &[String],
        shape: &crate::plan::abi_flat::NicheProductResultShape,
        op: &Op,
    ) -> Res<Vec<Stmt>> {
        let (is_some, payload) = self.extract_niche_product_construct(shape, op)?;
        if !is_some {
            let Some(se) = self.sentinel_err_expr() else {
                return Err(decline(
                    OpClass::Rvalue,
                    "virtual niche product construct missing sentinel error binding",
                ));
            };
            return Ok(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(dst_lanes[0].clone()),
                se,
            )]);
        }
        let Some(payload_expr) = payload else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product Some construct missing payload",
            ));
        };
        let Some(keys) = value::niche_payload_keys(self.table, self.interns, &shape.payload) else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product construct has an unprintable payload shape",
            ));
        };
        let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
        let (setup, payload_expr) = self.reread(payload_expr, &reads);
        let Some(mut lanes) =
            value::niche_payload_lanes(self.table, self.interns, &shape.payload, payload_expr)
        else {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product construct lanes do not agree with its type",
            ));
        };
        if lanes.len() != dst_lanes.len() {
            return Err(decline(
                OpClass::Rvalue,
                "virtual niche product lane count mismatch",
            ));
        }
        let mut stmts = Vec::with_capacity(usize::from(setup.is_some()) + lanes.len() * 2);
        if let Some(setup) = setup {
            stmts.push(jsast::expr_stmt(setup));
        }
        for j in 1..lanes.len() {
            if dst_lanes[..j]
                .iter()
                .any(|d| super::ast_util::expr_mentions_ident(&lanes[j], d))
            {
                let tmp = self.alloc_temp();
                let expr = std::mem::replace(&mut lanes[j], jsast::id(tmp.clone()));
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(tmp), expr));
            }
        }
        for (dst, lane) in dst_lanes.iter().zip(lanes) {
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(dst.clone()),
                lane,
            ));
        }
        Ok(stmts)
    }

    /// Copies a virtual `NicheProduct` value `src` into `dst_lanes`.
    fn emit_assign_virtual_niche_product(
        &mut self,
        dst_lanes: &[String],
        src: ValueId,
    ) -> Res<Vec<Stmt>> {
        let resolved = self.resolve_virtual_niche_product(src);
        let Some(vnp) = self.virtual_niche_product(resolved) else {
            return Err(decline(
                OpClass::Terminator,
                "virtual niche product assignment source is not virtual",
            ));
        };
        match vnp.rep {
            super::VirtualNicheProductRep::InlineConstruct => {
                let Some(def) = self.def_of(resolved) else {
                    return Err(decline(
                        OpClass::Rvalue,
                        "inline virtual niche product construct has no defining op",
                    ));
                };
                self.emit_construct_virtual_niche_product(dst_lanes, &vnp.shape, def)
            }
            super::VirtualNicheProductRep::Slot { lane_vars } => {
                let mut stmts = Vec::with_capacity(dst_lanes.len());
                for (dst, src_var) in dst_lanes.iter().zip(lane_vars.iter()) {
                    if dst != src_var {
                        stmts.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident(dst.clone()),
                            jsast::id(src_var.clone()),
                        ));
                    }
                }
                Ok(stmts)
            }
            super::VirtualNicheProductRep::InlineAlias(_) => unreachable!("resolved above"),
        }
    }

    /// Parks the pending return payload for a callee returning `NicheProductResultShape`.
    fn prepare_niche_product_return(
        &mut self,
        v: ValueId,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    ) -> Res<super::PendingNicheProductReturn> {
        if let Some(vnp) = self.virtual_niche_product(v) {
            if vnp.shape == shape {
                let resolved = self.resolve_virtual_niche_product(v);
                let vnp = self.virtual_niche_product(resolved).expect("checked");
                return match vnp.rep {
                    super::VirtualNicheProductRep::InlineConstruct => {
                        let Some(def) = self.def_of(resolved) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "inline niche product return construct has no defining op",
                            ));
                        };
                        let (is_some, payload) =
                            self.extract_niche_product_construct(&shape, def)?;
                        if is_some {
                            let Some(expr) = payload else {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "niche product Some return missing payload",
                                ));
                            };
                            Ok(super::PendingNicheProductReturn::Some { expr, shape })
                        } else {
                            Ok(super::PendingNicheProductReturn::None)
                        }
                    }
                    super::VirtualNicheProductRep::Slot { lane_vars } => {
                        Ok(super::PendingNicheProductReturn::Virtual {
                            lanes: lane_vars.into_iter().map(jsast::id).collect(),
                        })
                    }
                    super::VirtualNicheProductRep::InlineAlias(_) => unreachable!("resolved above"),
                };
            }
        }
        Ok(super::PendingNicheProductReturn::Canonical {
            value: self.expr_of(v)?,
            shape,
        })
    }

    /// Emits `return` for a callee returning `NicheProductResultShape`.
    fn emit_niche_product_return(
        &mut self,
        pending: super::PendingNicheProductReturn,
    ) -> Res<Stmt> {
        let Some(se) = self.sentinel_err_expr() else {
            return Err(decline(
                OpClass::Terminator,
                "niche product return missing sentinel error binding",
            ));
        };
        match pending {
            super::PendingNicheProductReturn::None => Ok(jsast::ret(se)),
            super::PendingNicheProductReturn::Some { expr, shape } => {
                let Some(keys) =
                    value::niche_payload_keys(self.table, self.interns, &shape.payload)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "niche product return has an unprintable payload shape",
                    ));
                };
                let reads: Vec<&str> = keys.iter().map(String::as_str).collect();
                let (setup, expr) = self.reread(expr, &reads);
                let Some(lanes) =
                    value::niche_payload_lanes(self.table, self.interns, &shape.payload, expr)
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "niche product return lanes do not agree with its type",
                    ));
                };
                Ok(jsast::ret(self.emit_flat_lane_return_seq(setup, lanes)))
            }
            super::PendingNicheProductReturn::Virtual { lanes } => {
                let l0 = lanes[0].clone();
                let some_seq = self.emit_flat_lane_return_seq(None, lanes);
                Ok(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, l0, se.clone()),
                    se,
                    some_seq,
                )))
            }
            super::PendingNicheProductReturn::Canonical { value, shape } => {
                let peeled = self.table.peeled(shape.ty);
                let Some(repr) = self.table.enum_repr(peeled) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return at non-enum type",
                    ));
                };
                let Some(none_expr) = value::niche_none_expr(self.table, repr) else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return missing none expression",
                    ));
                };
                let (setup, v) = self.reread(value, &[]);
                let Some(lanes) =
                    value::niche_payload_lanes(self.table, self.interns, &shape.payload, v.clone())
                else {
                    return Err(decline(
                        OpClass::Terminator,
                        "canonical niche product return lanes do not agree with its type",
                    ));
                };
                let some_seq = self.emit_flat_lane_return_seq(None, lanes);
                let body = jsast::cond(jsast::binary(BinOp::StrictEq, v, none_expr), se, some_seq);
                Ok(jsast::ret(match setup {
                    Some(setup) => jsast::seq(vec![setup, body]),
                    None => body,
                }))
            }
        }
    }

    /// Whether the one use of an inlined pointer value reads the pointer record more than once.
    ///
    /// A `{ buf, off }` slot is dereferenced as `p.buf[p.off]` and a `{ ptr, meta }` fat pointer
    /// as `p.ptr`/`p.meta`, so a *call* spelled there would run once per field. Such a value is
    /// bound to a temporary at its definition instead, which is what v1's `ptr.rs::reread` does
    /// for every pointer expression it repeats. Everything else — an argument, a field read, an
    /// operand of an operator — spells its operand once and keeps the call inline.
    fn reads_pointer_twice(&self, v: ValueId) -> Res<bool> {
        let v_ty = self.ty_of(v)?;
        let repeatable = matches!(
            self.table.pointer_form(v_ty),
            Some(
                PointerForm::Slot
                    | PointerForm::FatSlice
                    | PointerForm::FatDyn
                    | PointerForm::FatTail
            )
        ) || self.is_fat_str_ptr(v_ty)
            || self.is_soa_ptr(v);
        if !repeatable {
            return Ok(false);
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if !op.kind.uses().contains(&v) {
                    continue;
                }
                return Ok(match &op.kind {
                    OpKind::Deref(pointer) | OpKind::StoreThrough { ptr: pointer, .. } => {
                        *pointer == v
                    }
                    OpKind::BorrowView {
                        root: Root::Value(root),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Value(root),
                        ..
                    } => *root == v,
                    OpKind::SliceView { ptr: pointer, .. } => *pointer == v,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => *l == v,
                    _ => false,
                });
            }
        }
        Ok(false)
    }

    /// Whether `v` is the value `Deref` of `pointer` produced, carried by renames and by copies
    /// that alias rather than clone.
    ///
    /// A `Move`, and a `Copy` of a type that does not `needs_clone`, are the same JavaScript
    /// value; a `Copy` that clones is a different object and a store of it is a real write.
    fn stores_back(&self, pointer: ValueId, v: ValueId) -> bool {
        let mut value = v;
        for _ in 0..8 {
            let Some(def) = self.def_of(value) else {
                return false;
            };
            match def.kind {
                OpKind::Deref(source) => return source == pointer,
                OpKind::Move(inner) => value = inner,
                OpKind::Copy(inner) => {
                    let Ok(ty) = self.ty_of(inner) else {
                        return false;
                    };
                    if self.table.needs_clone(ty) {
                        return false;
                    }
                    value = inner;
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether an unboxed indirect cell holds a struct/tuple/array that is both bare-borrowed and
    /// overwritten multiple times, so subsequent stores must overwrite the existing JS object in
    /// place to keep synthetic addresses stable. Must match `ssa/mod.rs::identity_preserved_locals`
    /// (which only clones moves of bare-borrowed locals, never field-only-borrowed locals).
    fn cell_preserves_identity(&self, cell: CellId, cell_ty: TypeId) -> bool {
        if !self.table.is_indirect(cell_ty)
            || self.table.is_zst(cell_ty)
            || self.table.crosses_transparent_union(cell_ty)
            || !matches!(
                self.table.get(self.table.peeled(cell_ty)).map(|d| &d.kind),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                )
            )
        {
            return false;
        }
        let mut stores = 0usize;
        let mut bare_borrowed = false;
        for block in &self.func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell: c, .. } if *c == cell => stores += 1,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if *c == cell && path_stays_on_root(self.table, cell_ty, path) => {
                        bare_borrowed = true;
                    }
                    _ => {}
                }
            }
        }
        stores > 1 && bare_borrowed
    }

    fn value_has_set_field(&self, v: ValueId) -> bool {
        let mut target = v;
        for _ in 0..8 {
            if self.func.blocks.iter().any(|b| {
                b.all_ops()
                    .any(|op| matches!(op.kind, OpKind::SetField { base, .. } if base == target))
            }) {
                return true;
            }
            match self.def_of(target).map(|op| &op.kind) {
                Some(OpKind::Move(inner) | OpKind::Copy(inner)) => target = *inner,
                _ => break,
            }
        }
        false
    }

    /// The place a pointer value points at: the walked place itself for an inline synthetic view
    /// (`plan.rs`, "Synthetic views": a `BorrowView` consumed by exactly one `Deref`/`StoreThrough`
    /// is spelled as v1's read/write of the place, never as a pointer record), and the `Deref`
    /// of the pointer expression otherwise.
    pub(crate) fn pointee_place(&mut self, pointer: ValueId) -> Res<super::place::Walk> {
        if let Some(binding) = self.state.soa_binding(pointer).cloned() {
            let ty = value::pointee_of(self.table, self.ty_of(pointer)?)
                .ok_or_else(|| decline(OpClass::Place, "SoA view without pointee"))?;
            let place = match binding {
                super::SoaBinding::BoolElem(r) => super::place::JsPlace::SoaBool {
                    buf: r.buf,
                    col: r.col,
                    off: r.off,
                },
                super::SoaBinding::SubField(r) => super::place::JsPlace::SoaElem {
                    buf: r.buf,
                    off: r.off,
                    elem_ty: r.elem_ty,
                    sub_path: r.sub_path,
                },
                super::SoaBinding::Elem(r) => super::place::JsPlace::SoaElem {
                    buf: r.buf,
                    off: r.off,
                    elem_ty: ty,
                    sub_path: Vec::new(),
                },
            };
            return Ok(super::place::Walk {
                place,
                ty,
                meta: super::place::PlaceMeta::Plain,
            });
        }
        if self.is_inline(pointer) {
            if let Some(Op {
                kind: OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                ..
            }) = self.def_of(pointer)
            {
                return self.walk_place(root, path);
            }
        }
        if self.is_direct_ref_copy_cast(pointer) && !self.is_soa_ptr(pointer) {
            let ty = self.ty_of(pointer)?;
            if let Some(pointee) = value::pointee_of(self.table, ty) {
                let expr = self.expr_of(pointer)?;
                return Ok(super::place::Walk {
                    place: super::place::JsPlace::Deref(expr),
                    ty: pointee,
                    meta: if super::place::is_object(self.table, pointee) {
                        super::place::PlaceMeta::ObjectValue
                    } else {
                        super::place::PlaceMeta::Plain
                    },
                });
            }
        }
        self.walk_place(&Root::Value(pointer), &[mires_jir_ssa::repr::Proj::Deref])
    }

    /// An `Assert` (`base.rs:707-723`, `857-901`): `if (!cond) { <panic> }`.
    /// Optional overflow checks from crates compiled with `-Coverflow-checks=off` are already
    /// dropped at JIR encode time (`backend/src/jir/encode/mir.rs`), so every `Assert` reaching
    /// `jsc-link` is active and emitted faithfully.
    fn assert_stmts(
        &mut self,
        cond: ValueId,
        expected: bool,
        msg: &RAssertMessage,
        track_caller: CallerLocation,
    ) -> Res<Vec<Stmt>> {
        let condition = self.expr_of(cond)?;
        let failed = if expected {
            jsast::not(condition)
        } else {
            condition
        };
        Ok(vec![jsast::if_(
            failed,
            self.assert_failure(msg, track_caller)?,
        )])
    }

    /// The body of the `if` an `Assert` guards (`base.rs::codegen_assert_failure`).
    fn assert_failure(
        &mut self,
        msg: &RAssertMessage,
        track_caller: CallerLocation,
    ) -> Res<Vec<Stmt>> {
        let (lang_fn, args): (&str, Vec<ValueId>) = match msg {
            RAssertMessage::BoundsCheck { length, index } => {
                ("panic_bounds_check", vec![*index, *length])
            }
            RAssertMessage::MisalignedPointer { required, found } => (
                "panic_misaligned_pointer_dereference",
                vec![*required, *found],
            ),
            RAssertMessage::InvalidEnum(source) => {
                ("panic_invalid_enum_construction", vec![*source])
            }
            other => (panic_function(other), Vec::new()),
        };
        // The panic lang item is a `Direct` call the encoder did not record: it is found among
        // the item's baseline references by its path's last segment.
        let candidates: Vec<&JsName> = self
            .summary
            .deps
            .iter()
            .filter(|dep| names_lang_fn(dep.as_str(), lang_fn))
            .collect();
        match candidates.as_slice() {
            [name] => {
                let mut arguments = args
                    .iter()
                    .map(|arg| self.expr_of(*arg))
                    .collect::<Res<Vec<_>>>()?;
                // The panic lang items are `#[track_caller]`: prefer the MIR-resolved
                // `track_caller` fact (which handles MIR-inlined `#[track_caller]` frames as
                // well as non-`#[track_caller]` helpers inlined into a `#[track_caller]` body),
                // then `$loc` inside a `#[track_caller]` body, and finally the assert's origin.
                match track_caller {
                    CallerLocation::Site(fact_id) => {
                        let Some(fact) = self.interns.source_fact(fact_id) else {
                            return Err(decline(
                                OpClass::Terminator,
                                "an assert whose track_caller source fact is missing",
                            ));
                        };
                        arguments.push(self.caller_location_value(fact)?);
                    }
                    CallerLocation::Forward => {
                        if !self.func.sig.abi.caller_location {
                            return Err(decline(
                                OpClass::Terminator,
                                "an assert forwarding caller location outside a `#[track_caller]` body",
                            ));
                        }
                        arguments.push(jsast::id(CALLER_LOCATION_PARAM));
                    }
                    CallerLocation::None | CallerLocation::NotTracked => {
                        if self.func.sig.abi.caller_location {
                            arguments.push(jsast::id(CALLER_LOCATION_PARAM));
                        } else {
                            let Some(fact) = self.current_fact() else {
                                return Err(decline(
                                    OpClass::Terminator,
                                    "an assert whose panic takes a caller location has no source fact",
                                ));
                            };
                            arguments.push(self.caller_location_value(fact)?);
                        }
                    }
                }
                let call = jsast::call(jsast::id(name.as_str()), arguments);
                let stmt = if self.opts.is_optimized() {
                    jsast::throw(call)
                } else {
                    jsast::expr_stmt(call)
                };
                Ok(vec![stmt])
            }
            [] => {
                let call = shim_call(
                    ShimHelper::JsAbort,
                    vec![jsast::string(assert_message(msg))],
                );
                let stmt = if self.opts.is_optimized() {
                    jsast::throw(call)
                } else {
                    jsast::expr_stmt(call)
                };
                Ok(vec![stmt])
            }
            _ => Err(decline(
                OpClass::Terminator,
                format!("the `{lang_fn}` panic function is ambiguous among the item's references"),
            )),
        }
    }
}

/// Whether an emitted item name is `<path>$<lang_fn>$h<hash>`.
pub(crate) fn names_lang_fn(name: &str, lang_fn: &str) -> bool {
    let Some((stem, hash)) = name.rsplit_once("$h") else {
        return false;
    };
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    stem == lang_fn || stem.ends_with(&format!("${lang_fn}"))
}

/// The lang item function name of an `AssertKind` (`AssertKind::panic_function`).
pub(crate) fn panic_function(msg: &RAssertMessage) -> &'static str {
    match msg {
        RAssertMessage::Overflow { op, .. } => match op {
            BinaryOp::Add => "panic_const_add_overflow",
            BinaryOp::Sub => "panic_const_sub_overflow",
            BinaryOp::Mul => "panic_const_mul_overflow",
            BinaryOp::Div => "panic_const_div_overflow",
            BinaryOp::Rem => "panic_const_rem_overflow",
            BinaryOp::Shr => "panic_const_shr_overflow",
            BinaryOp::Shl => "panic_const_shl_overflow",
            _ => "panic_const_generic_overflow",
        },
        RAssertMessage::OverflowNeg(_) => "panic_const_neg_overflow",
        RAssertMessage::DivisionByZero(_) => "panic_const_div_by_zero",
        RAssertMessage::RemainderByZero(_) => "panic_const_rem_by_zero",
        RAssertMessage::ResumedAfterReturn(kind) => match kind {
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
        RAssertMessage::ResumedAfterPanic(kind) => match kind {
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
        RAssertMessage::ResumedAfterDrop(kind) => match kind {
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
        RAssertMessage::NullPointer => "panic_null_pointer_dereference",
        RAssertMessage::NullReference => "panic_null_reference_construction",
        RAssertMessage::BoundsCheck { .. } => "panic_bounds_check",
        RAssertMessage::MisalignedPointer { .. } => "panic_misaligned_pointer_dereference",
        RAssertMessage::InvalidEnum(_) => "panic_invalid_enum_construction",
    }
}

/// What a failed assertion says when the program defines no panic lang item (`base.rs:1022`).
fn assert_message(msg: &RAssertMessage) -> &'static str {
    match msg {
        RAssertMessage::BoundsCheck { .. } => "index out of bounds",
        RAssertMessage::DivisionByZero(..) => "attempt to divide by zero",
        RAssertMessage::RemainderByZero(..) => {
            "attempt to calculate the remainder with a divisor of zero"
        }
        RAssertMessage::OverflowNeg(..) => "attempt to negate with overflow",
        RAssertMessage::Overflow { .. } => "attempt to compute with overflow",
        _ => "assertion failed",
    }
}

fn snapshot_scratch(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, expr: Expr) -> Expr {
    let is_scratch = matches!(
        &expr,
        Expr::Ident(name)
            if name.as_str() == super::i64_pair::HELPER_HI
                || name.as_str() == super::i64_pair::HELPER_OVF
                || name.as_str() == super::i64_pair::HELPER_RL
                || name.as_str() == super::i64_pair::HELPER_RH
    );
    if is_scratch {
        let (bind, ident) = cx.temp(expr);
        stmts.push(bind);
        ident
    } else {
        expr
    }
}

/// Keeps `EnumRepr` in scope for the documentation of the tag rules above.
#[allow(dead_code, reason = "keeps EnumRepr in scope for rustdoc links")]
fn _repr(_: EnumRepr) {}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block sentinel lowering fixtures inline"
)]
mod sentinel_tests {
    use mires_jir_ssa::repr::{
        BlockTarget, Func, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase, ThrowingOpKind,
    };
    use mires_jsast::jsast;
    use rcgjs_object::item::JsName;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use rcgjs_object::jir::summary::ItemSummary;
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PinnedBoundary, TypeDescriptor,
        TypeKind, VariantDescriptor,
    };
    use rcgjs_object::opts::{LinkOpts, OptimizerConfig, Opts, Profile};

    use crate::lower::fuse;
    use crate::lower::js::JsCx;
    use crate::plan::abi_flat::{AbiPlan, FlatResult, FlatSig, SentinelResultShape};

    fn render_func(
        name: &str,
        func: &Func,
        interns: &Interns,
        abi: Option<&AbiPlan>,
        target_abi: Option<&FlatSig>,
    ) -> String {
        let opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..LinkOpts::default()
        });
        let plan = fuse::plan(func, None, &interns.types, interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let active_abi = abi.map(|plan| crate::lower::ActiveAbi::new(plan).with_target(target_abi));
        let mut cx = JsCx::with_plans(
            func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            crate::lower::js::ProgramPlans {
                active_abi,
                ..crate::lower::js::ProgramPlans::for_opts(&opts)
            },
        );
        let structured = crate::lower::structure::structure(func, &plan, &interns.types, false)
            .expect("structure");
        let (body, _tmps) = super::emit(&mut cx, structured.region).expect("emit");
        let params = func
            .params()
            .iter()
            .map(|v| plan.names.get(v).cloned().unwrap_or_default())
            .collect();
        let decl = jsast::function(name.to_owned(), params, body);
        jsast::stmt_to_string(&decl)
    }

    fn base_facts(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    #[test]
    fn sentinel_niche_lowers_switch_const_and_aggregate_without_tag_objects() {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");

        let t_u32 = TypeId(1);
        let t_js = TypeId(2);
        let t_opt_js = TypeId(3);

        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_d);
        interns.types.insert(TypeDescriptor {
            id: t_js,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Opaque,
                meta: rcgjs_object::jir::types::AdtMeta {
                    boundary: PinnedBoundary::Host,
                    ..Default::default()
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_js),
        });
        let mut opt_js = TypeDescriptor {
            id: t_opt_js,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: vec![t_js],
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_js,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                        rcgjs_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_opt_js),
        };
        opt_js.js.enum_repr =
            Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_js);
        interns.types.set_specialized_enum_repr(
            t_opt_js,
            rcgjs_object::jir::types::SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_opt_js],
                result: t_opt_js,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(t_opt_js, OriginId(0));
        let b_none = b.block();
        let b_some = b.block();
        let discr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(p),
            t_u32,
            OriginId(0),
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_none)],
                default: BlockTarget::bare(b_some),
            },
        );
        let none_v = b.op(
            b_none,
            OpKind::Const(ConstTree::Variant {
                variant: 0,
                fields: Vec::new(),
            }),
            t_opt_js,
            OriginId(0),
        );
        b.terminate(b_none, RTerm::Return(Some(none_v)));
        let inner = b.op(
            b_some,
            OpKind::Field {
                base: p,
                variant: Some(1),
                field: 0,
            },
            t_js,
            OriginId(0),
        );
        let some_v = b.op(
            b_some,
            OpKind::Aggregate {
                ty: t_opt_js,
                variant: 1,
                active_field: None,
                fields: vec![inner],
            },
            t_opt_js,
            OriginId(0),
        );
        b.terminate(b_some, RTerm::Return(Some(some_v)));
        let func = b.finish();

        let js = render_func("id_opt_js", &func, &interns, None, None);
        assert!(js.contains("=== $sn"), "expected `=== $sn` in:\n{js}");
        assert!(
            js.contains("return $sn;"),
            "expected `return $sn;` in:\n{js}"
        );
        assert!(
            !js.contains("TAG"),
            "SentinelNiche must not emit TAG objects:\n{js}"
        );
    }

    #[test]
    fn sentinel_result_lowers_recursive_invoke_zero_alloc_and_materializes_escaping_caller() {
        let mut interns = Interns::new();
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("_0");
        let s_eval = interns.intern_str("eval");

        let t_u32 = TypeId(1);
        let t_res = TypeId(2);
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_d);
        let mut res_d = TypeDescriptor {
            id: t_res,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: vec![t_u32, t_u32],
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                        rcgjs_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(rcgjs_object::jir::types::DropKind::Structural),
            js: base_facts(t_res),
        };
        res_d.js.is_indirect = true;
        res_d.js.needs_clone = true;
        res_d.js.enum_repr = Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_d);
        interns.types.set_specialized_enum_repr(
            t_res,
            rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );

        let eval_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 30,
            },
            instantiation: 0,
        };
        let shape = SentinelResultShape {
            ty: t_res,
            ok_variant: 0,
            ok_field: Some((0, t_u32)),
            err_variant: 1,
            err_field: Some((0, t_u32)),
        };
        let eval_sig = FlatSig {
            params: vec![None],
            result: Some(FlatResult::sentinel_result(t_res, shape)),
            spill: 1,
            returns_out_field: false,
        };
        let abi =
            AbiPlan::for_target_test(eval_id, JsName::new("eval".to_owned()), eval_sig.clone())
                .with_sentinel_err_test(JsName::new("$se".to_owned()));

        // Recursive `eval` with `RTerm::Invoke`, `?`, and block-param join before return.
        let mut eb = FuncBuilder::new(
            eval_id,
            Signature {
                arguments: vec![t_u32],
                result: t_res,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let x = eb.param(t_u32, OriginId(0));
        let b_rec = eb.block();
        let b_norm = eb.block();
        let b_unwind = eb.block();
        let b_ok = eb.block();
        let b_err = eb.block();
        let b_ret = eb.block();
        let p_ret = eb.block_param(b_ret, t_res, OriginId(0));
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: x,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_rec)],
                default: BlockTarget::bare(b_ret),
            },
        );
        // Fix up default arm cleanly via a separate base block.
        let b_base = eb.block();
        let base_ok = eb.op(
            b_base,
            OpKind::Aggregate {
                ty: t_res,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            t_res,
            OriginId(0),
        );
        eb.terminate(b_base, RTerm::Goto(BlockTarget::new(b_ret, vec![base_ok])));
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: x,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_base)],
                default: BlockTarget::bare(b_rec),
            },
        );

        let sub = eb.invoke_op(
            b_rec,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: eval_id,
                    link_name: s_eval,
                },
                args: vec![x],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_res,
            OriginId(0),
            BlockTarget::bare(b_norm),
            BlockTarget::bare(b_unwind),
        );
        eb.terminate(b_unwind, RTerm::Throw(None));
        let discr = eb.op(b_norm, OpKind::Discriminant(sub), t_u32, OriginId(0));
        eb.terminate(
            b_norm,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_ok)],
                default: BlockTarget::bare(b_err),
            },
        );
        let ok_v = eb.op(
            b_ok,
            OpKind::Field {
                base: sub,
                variant: Some(0),
                field: 0,
            },
            t_u32,
            OriginId(0),
        );
        let ret_ok = eb.op(
            b_ok,
            OpKind::Aggregate {
                ty: t_res,
                variant: 0,
                active_field: None,
                fields: vec![ok_v],
            },
            t_res,
            OriginId(0),
        );
        eb.terminate(b_ok, RTerm::Goto(BlockTarget::new(b_ret, vec![ret_ok])));
        let err_v = eb.op(
            b_err,
            OpKind::Field {
                base: sub,
                variant: Some(1),
                field: 0,
            },
            t_u32,
            OriginId(0),
        );
        let ret_err = eb.op(
            b_err,
            OpKind::Aggregate {
                ty: t_res,
                variant: 1,
                active_field: None,
                fields: vec![err_v],
            },
            t_res,
            OriginId(0),
        );
        eb.terminate(b_err, RTerm::Goto(BlockTarget::new(b_ret, vec![ret_err])));
        eb.terminate(b_ret, RTerm::Return(Some(p_ret)));
        let eval_func = eb.finish();

        let eval_js = render_func("eval", &eval_func, &interns, Some(&abi), Some(&eval_sig));
        assert!(
            eval_js.contains("try {"),
            "Invoke must stay guarded:\n{eval_js}"
        );
        assert!(
            eval_js.contains("=== $se"),
            "must test against $se:\n{eval_js}"
        );
        assert!(
            eval_js.contains("$r1 = void 0") || eval_js.contains("$r1 = undefined"),
            "must clear $r1 after capturing err:\n{eval_js}"
        );
        assert!(
            !eval_js.contains("TAG"),
            "recursive SentinelResult callee must emit ZERO {{ TAG }} allocations:\n{eval_js}"
        );

        // Escaping canonical wrapper calling `eval` (no `target_abi`).
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 31,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_res,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let wx = wb.param(t_u32, OriginId(0));
        let wres = wb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: eval_id,
                    link_name: s_eval,
                },
                args: vec![wx],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_res,
            OriginId(0),
        );
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wres)));
        let wrapper_func = wb.finish();

        let wrapper_js = render_func("wrapper", &wrapper_func, &interns, Some(&abi), None);
        assert!(
            wrapper_js.contains("=== $se"),
            "escaping caller must branch on $se:\n{wrapper_js}"
        );
        assert!(
            wrapper_js.contains("TAG: 0") && wrapper_js.contains("TAG: 1"),
            "escaping caller must materialize canonical Ok/Err objects:\n{wrapper_js}"
        );
        assert!(
            wrapper_js.contains("$r1 = void 0") || wrapper_js.contains("$r1 = undefined"),
            "escaping caller must clear $r1 on Err:\n{wrapper_js}"
        );
    }

    #[test]
    fn uniform_gt4_int_tag_enum_pads_hidden_class_and_hoists_immutable_fieldless_singleton() {
        let mut interns = Interns::new();
        let s_f0 = interns.intern_str("_0");
        let s_f1 = interns.intern_str("_1");
        let v_names: Vec<_> = (0..5)
            .map(|i| interns.intern_str(&format!("V{i}")))
            .collect();
        let t_u32 = TypeId(1);
        let t_enum_immut = TypeId(2);
        let t_enum_mut = TypeId(3);

        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_u32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let mk_enum = |id: TypeId, hash: u64, needs_clone: bool| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_names[0],
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_names[1],
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f1),
                                    ty: t_u32,
                                    offset: 8,
                                },
                            ],
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: v_names[2],
                            fields: Vec::new(),
                            logical_discr: 2,
                        },
                        VariantDescriptor {
                            name: v_names[3],
                            fields: Vec::new(),
                            logical_discr: 3,
                        },
                        VariantDescriptor {
                            name: v_names[4],
                            fields: Vec::new(),
                            logical_discr: 4,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        interns.intern_type(mk_enum(t_enum_immut, 40, false));
        interns.types.set_specialized_enum_repr(
            t_enum_immut,
            rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );
        interns.intern_type(mk_enum(t_enum_mut, 41, true));
        interns.types.set_specialized_enum_repr(
            t_enum_mut,
            rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );

        let build_fn = |enum_ty: TypeId, variant: u32, payload: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 50 + u64::from(variant),
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: enum_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let x = b.param(t_u32, OriginId(0));
            let agg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: enum_ty,
                    variant,
                    active_field: None,
                    fields: if payload { vec![x] } else { Vec::new() },
                },
                enum_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg)));
            b.finish()
        };

        // 1. Mutable 5-variant enum pads both 1-field and fieldless variants to `{ TAG, _0, _1 }`
        //    and does NOT hoist a shared singleton.
        let mut_v0 = build_fn(t_enum_mut, 0, true);
        let mut_v2 = build_fn(t_enum_mut, 2, false);
        let js_mut_v0 = render_func("mut_v0", &mut_v0, &interns, None, None);
        let js_mut_v2 = render_func("mut_v2", &mut_v2, &interns, None, None);
        assert!(
            js_mut_v0.contains("TAG: 0")
                && js_mut_v0.contains("_0:")
                && js_mut_v0.contains("_1: undefined"),
            "1-field variant must be padded to uniform hidden class:\n{js_mut_v0}"
        );
        assert!(
            js_mut_v2.contains("TAG: 2")
                && js_mut_v2.contains("_0: undefined")
                && js_mut_v2.contains("_1: undefined"),
            "fieldless mutable variant must be padded inline:\n{js_mut_v2}"
        );

        // 2. Immutable 5-variant enum (`needs_clone = false`) with linked `items` hoists its
        //    padded fieldless variant into `hoisted_consts` as `$es_h...`.
        let immut_v2 = build_fn(t_enum_immut, 2, false);
        let mut items = crate::lower::js::host::ItemIndex::new();
        items.insert(
            immut_v2.item,
            crate::lower::js::host::ItemEntry {
                name: "immut_v2".to_owned(),
                params: Some(1),
                result: Some(t_enum_immut),
                arguments: vec![t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..LinkOpts::default()
        });
        let plan = fuse::plan(&immut_v2, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("immut_v2"), None);
        let mut cx = JsCx::with_plans(
            &immut_v2,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::ProgramPlans {
                items: &items,
                ..crate::lower::js::ProgramPlans::default()
            },
        );
        let expr = cx
            .op_expr(
                &immut_v2.blocks[FuncBuilder::ENTRY].plain_ops[0],
                mires_jir_ssa::repr::ValueId(1),
            )
            .expect("lower immut_v2");
        let rendered = jsast::expr_to_string(&expr);
        assert!(
            rendered.starts_with("$es_h"),
            "expected hoisted fieldless singleton ident, got: {rendered}"
        );
        let hoisted = cx.take_hoisted_consts();
        assert_eq!(hoisted.len(), 1);
        let init_js = jsast::expr_to_string(hoisted.values().next().unwrap());
        assert!(
            init_js.contains("TAG: 2")
                && init_js.contains("_0: undefined")
                && init_js.contains("_1: undefined"),
            "hoisted singleton must carry uniform padded hidden class: {init_js}"
        );
    }

    #[test]
    fn uniform_2_variant_int_tag_pads_const_aggregate_hoists_singleton_and_trims_dispatch() {
        let mut interns = Interns::new();
        let s_f0 = interns.intern_str("_0");
        let s_f1 = interns.intern_str("_1");
        let v_some = interns.intern_str("Pair");
        let v_none = interns.intern_str("None");
        let t_u32 = TypeId(1);
        let t_enum2 = TypeId(2);
        let t_arr2 = TypeId(3);

        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_u32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_enum2,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 60,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: v_some,
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_u32,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f1),
                                    ty: t_u32,
                                    offset: 8,
                                },
                            ],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_none,
                            fields: Vec::new(),
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_enum2,
                unsized_tail: None,
                enum_repr: Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.set_specialized_enum_repr(
            t_enum2,
            rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );
        interns.intern_type(TypeDescriptor {
            id: t_arr2,
            name: None,
            kind: TypeKind::Array {
                element: t_enum2,
                length: 2,
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_arr2,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        // 1. Nested `ConstTree::Aggregate([Variant(0, [1, 2]), Variant(1, [])])` pads variant 1.
        let mut b_const = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 61,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_arr2,
                abi: AbiSignature::default(),
            },
        );
        let c_arr = b_const.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Variant {
                    variant: 0,
                    fields: vec![
                        ConstTree::Scalar { bits: 1, bytes: 4 },
                        ConstTree::Scalar { bits: 2, bytes: 4 },
                    ],
                },
                ConstTree::Variant {
                    variant: 1,
                    fields: Vec::new(),
                },
            ])),
            t_arr2,
            OriginId(0),
        );
        b_const.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_arr)));
        let f_const = b_const.finish();
        let js_const = render_func("const_arr", &f_const, &interns, None, None);
        assert!(
            js_const.contains("{ TAG: 0, _0: 1, _1: 2 }")
                && js_const.contains("{ TAG: 1, _0: undefined, _1: undefined }"),
            "nested ConstTree::Aggregate enum variant must be uniformly padded:\n{js_const}"
        );

        // 2. 2-variant deeply immutable (`!needs_clone`) fieldless variant hoists to `$es_h...`.
        let mut b_hoist = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 62,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_enum2,
                abi: AbiSignature::default(),
            },
        );
        let agg_none = b_hoist.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_enum2,
                variant: 1,
                active_field: None,
                fields: Vec::new(),
            },
            t_enum2,
            OriginId(0),
        );
        b_hoist.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(agg_none)));
        let f_hoist = b_hoist.finish();
        let mut items = crate::lower::js::host::ItemIndex::new();
        items.insert(
            f_hoist.item,
            crate::lower::js::host::ItemEntry {
                name: "hoist2".to_owned(),
                params: Some(0),
                result: Some(t_enum2),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let opt_opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..LinkOpts::default()
        });
        let plan_h = fuse::plan(&f_hoist, None, &interns.types, &interns, &opt_opts);
        let summary = ItemSummary::synthetic_available(JsName::from("hoist2"), None);
        let mut cx = JsCx::with_plans(
            &f_hoist,
            &plan_h,
            &interns.types,
            &interns,
            &opt_opts,
            &summary,
            crate::lower::js::ProgramPlans {
                items: &items,
                ..crate::lower::js::ProgramPlans::default()
            },
        );
        let expr = cx
            .op_expr(&f_hoist.blocks[FuncBuilder::ENTRY].plain_ops[0], agg_none)
            .expect("lower hoist2");
        assert!(
            jsast::expr_to_string(&expr).starts_with("$es_h"),
            "2-variant immutable IntTag fieldless variant must hoist: {}",
            jsast::expr_to_string(&expr)
        );

        // 3. `Region::Dispatch` trims default throw under optimization and preserves full message unoptimized.
        let mk_dispatch = || structurizer::Region::Dispatch {
            sel: structurizer::SelId(0),
            label: None,
            cases: vec![(
                structurizer::CaseId::ENTRY,
                structurizer::Region::Break(None),
            )],
            trailing_break: true,
        };
        let (opt_stmts, _) = super::emit(&mut cx, mk_dispatch()).expect("emit opt");
        let opt_js = jsast::program_to_string(&opt_stmts);
        assert!(
            opt_js.contains("throw __rt.js_abort(\"bad block\");"),
            "optimized dispatch must emit trimmed js_abort: {opt_js}"
        );

        let unopt_opts = Opts::default();
        let mut cx_unopt = JsCx::with_plans(
            &f_hoist,
            &plan_h,
            &interns.types,
            &interns,
            &unopt_opts,
            &summary,
            crate::lower::js::ProgramPlans::default(),
        );
        let (unopt_stmts, _) = super::emit(&mut cx_unopt, mk_dispatch()).expect("emit unopt");
        let unopt_js = jsast::program_to_string(&unopt_stmts);
        assert!(
            unopt_js.contains("throw new Error(\"rustc_codegen_js: bad block \" + $s0);"),
            "unoptimized dispatch must preserve Error message: {unopt_js}"
        );
    }

    fn render_and_verify_func(
        name: &str,
        func: &Func,
        interns: &Interns,
        abi: Option<&AbiPlan>,
        target_abi: Option<&FlatSig>,
    ) -> String {
        use std::collections::BTreeSet;

        let opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..LinkOpts::default()
        });
        let plan = fuse::plan(func, None, &interns.types, interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let active_abi = abi.map(|plan| crate::lower::ActiveAbi::new(plan).with_target(target_abi));
        let mut cx = JsCx::with_plans(
            func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            crate::lower::js::ProgramPlans {
                active_abi,
                ..crate::lower::js::ProgramPlans::for_opts(&opts)
            },
        );
        let structured = crate::lower::structure::structure(func, &plan, &interns.types, false)
            .expect("structure");
        let (emitted, tmps) = super::emit(&mut cx, structured.region).expect("emit");
        let params: Vec<String> = func
            .params()
            .iter()
            .map(|v| plan.names.get(v).cloned().unwrap_or_default())
            .collect();
        let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
        let mut decl_names: BTreeSet<String> = BTreeSet::new();
        for (&v, local) in &plan.names {
            if param_set.contains(local.as_str()) {
                continue;
            }
            if plan.physical_slices.contains(&v) {
                decl_names.insert(format!("{local}$buf"));
                decl_names.insert(format!("{local}$off"));
                decl_names.insert(format!("{local}$len"));
            } else if plan.physical_slots.contains(&v) {
                decl_names.insert(format!("{local}$buf"));
                decl_names.insert(format!("{local}$off"));
            } else {
                decl_names.insert(local.clone());
            }
        }
        for name in &plan.copy_temps {
            decl_names.insert(name.clone());
        }
        if let Some(invoke) = &plan.invoke {
            for name in invoke.declared_locals() {
                decl_names.insert(name.to_owned());
            }
        }
        for t in cx.temps() {
            decl_names.insert(t);
        }
        for t in tmps {
            decl_names.insert(t);
        }
        let mut body = Vec::with_capacity(decl_names.len() + emitted.len());
        for local in decl_names {
            body.push(jsast::let_uninit(local));
        }
        body.extend(emitted);
        let decl = jsast::function(name.to_owned(), params, body);
        let spills = active_abi.map_or(&[][..], crate::lower::ActiveAbi::spills);
        let mut known_globals: BTreeSet<&str> = BTreeSet::new();
        for spill in spills {
            known_globals.insert(spill.as_str());
        }
        if let Some(se) = active_abi.and_then(crate::lower::ActiveAbi::sentinel_err_name) {
            known_globals.insert(se.as_str());
        }
        known_globals.insert("$sn");
        let cfg = crate::lower::js::verify_ast::VerifyConfig {
            spills,
            spills_exact: true,
            known_globals,
        };
        if let Err(errors) = crate::lower::js::verify_ast::verify_decl(&decl, &cfg) {
            panic!(
                "verify_ast failed for `{name}`:\n{}\nJS:\n{}",
                crate::lower::js::verify_ast::format_errors(&errors),
                jsast::stmt_to_string(&decl)
            );
        }
        jsast::stmt_to_string(&decl)
    }

    #[test]
    fn track_b_all_zst_sentinel_lowers_with_zero_spills_and_passes_verify_ast() {
        let mut interns = Interns::new();
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("_0");
        let s_fmt = interns.intern_str("write_fmt");

        let t_u32 = TypeId(1);
        let t_unit = TypeId(2);
        let t_res = TypeId(3);
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_d);
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_facts(t_unit),
        });
        let mut res_d = TypeDescriptor {
            id: t_res,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 70,
                },
                args: vec![t_unit, t_unit],
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_unit,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_unit,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                        rcgjs_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_facts(t_res),
        };
        res_d.js.is_indirect = true;
        res_d.js.enum_repr = Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_d);

        let shape = SentinelResultShape {
            ty: t_res,
            ok_variant: 0,
            ok_field: None,
            err_variant: 1,
            err_field: None,
        };
        let fmt_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 71,
            },
            instantiation: 0,
        };
        let fmt_sig = FlatSig {
            params: vec![None],
            result: Some(FlatResult::sentinel_result(t_res, shape)),
            spill: 0,
            returns_out_field: false,
        };
        let abi =
            AbiPlan::for_target_test(fmt_id, JsName::new("write_fmt".to_owned()), fmt_sig.clone())
                .with_sentinel_err_test(JsName::new("$se".to_owned()));

        let mut fb = FuncBuilder::new(
            fmt_id,
            Signature {
                arguments: vec![t_u32],
                result: t_res,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let x = fb.param(t_u32, OriginId(0));
        let b_ok = fb.block();
        let b_err = fb.block();
        fb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: x,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_ok)],
                default: BlockTarget::bare(b_err),
            },
        );
        let u0 = fb.op(b_ok, OpKind::Const(ConstTree::Unit), t_unit, OriginId(0));
        let ok = fb.op(
            b_ok,
            OpKind::Aggregate {
                ty: t_res,
                variant: 0,
                active_field: None,
                fields: vec![u0],
            },
            t_res,
            OriginId(0),
        );
        fb.terminate(b_ok, RTerm::Return(Some(ok)));
        let u1 = fb.op(b_err, OpKind::Const(ConstTree::Unit), t_unit, OriginId(0));
        let err = fb.op(
            b_err,
            OpKind::Aggregate {
                ty: t_res,
                variant: 1,
                active_field: None,
                fields: vec![u1],
            },
            t_res,
            OriginId(0),
        );
        fb.terminate(b_err, RTerm::Return(Some(err)));
        let fmt_func = fb.finish();

        // Escaping caller calling `write_fmt`.
        let mut wb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_res,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let wx = wb.param(t_u32, OriginId(0));
        let wres = wb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fmt_id,
                    link_name: s_fmt,
                },
                args: vec![wx],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_res,
            OriginId(0),
        );
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wres)));
        let wrap_func = wb.finish();

        let callee_js =
            render_and_verify_func("write_fmt", &fmt_func, &interns, Some(&abi), Some(&fmt_sig));
        assert!(
            callee_js.contains("return $se;"),
            "expected `return $se;`:\n{callee_js}"
        );
        assert!(
            !callee_js.contains("$r1"),
            "all-ZST sentinel must not touch $r1:\n{callee_js}"
        );
        assert!(
            !callee_js.contains("TAG"),
            "all-ZST sentinel callee must not allocate:\n{callee_js}"
        );

        let wrap_js = render_and_verify_func("wrap_fmt", &wrap_func, &interns, Some(&abi), None);
        assert!(
            wrap_js.contains("=== $se"),
            "escaping caller must test === $se:\n{wrap_js}"
        );
        assert!(
            !wrap_js.contains("$r1"),
            "all-ZST escaping caller must not touch $r1:\n{wrap_js}"
        );
        assert!(
            wrap_js.contains("TAG: \"Ok\"") && wrap_js.contains("TAG: \"Err\""),
            "escaping caller must materialize Ok/Err objects:\n{wrap_js}"
        );
    }

    #[test]
    fn track_b_niche_product_invoke_and_escaping_caller_pass_verify_ast() {
        use crate::plan::abi_flat::{
            LaneComponent, NichePayloadShape, NicheProductResultShape, ProductNode,
        };

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_step = interns.intern_str("next_slice");

        let t_u32 = TypeId(1);
        let t_slice = TypeId(2);
        let t_ref_slice = TypeId(3);
        let t_opt_slice = TypeId(4);
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_d);
        let mut sl_d = TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_u32),
            layout: LayoutFacts::unknown(false),
            js: base_facts(t_slice),
        };
        sl_d.js.is_indirect = true;
        interns.types.insert(sl_d);
        let mut ref_sl_d = TypeDescriptor {
            id: t_ref_slice,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_ref_slice),
        };
        ref_sl_d.js.pointer_form = Some(super::PointerForm::FatSlice);
        interns.types.insert(ref_sl_d);
        let mut opt_d = TypeDescriptor {
            id: t_opt_slice,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 80,
                },
                args: vec![t_ref_slice],
                kind: rcgjs_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_ref_slice,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_opt_slice),
        };
        opt_d.js.is_indirect = true;
        opt_d.js.enum_repr = Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_d);
        interns.types.set_specialized_enum_repr(
            t_opt_slice,
            rcgjs_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );

        let shape = NicheProductResultShape {
            ty: t_opt_slice,
            none_variant: 0,
            some_variant: 1,
            some_field: 0,
            payload: NichePayloadShape::Product(ProductNode::Leaf {
                ty: t_ref_slice,
                components: vec![
                    LaneComponent::Buffer,
                    LaneComponent::Offset,
                    LaneComponent::Length,
                ],
            }),
        };
        let step_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 81,
            },
            instantiation: 0,
        };
        let step_sig = FlatSig {
            params: vec![None],
            result: Some(FlatResult::niche_product_result(t_opt_slice, shape)),
            spill: 2,
            returns_out_field: false,
        };
        let abi = AbiPlan::for_target_test(
            step_id,
            JsName::new("next_slice".to_owned()),
            step_sig.clone(),
        )
        .with_sentinel_err_test(JsName::new("$se".to_owned()));

        // Recursive `next_slice(n)` using `RTerm::Invoke`, unboxed branch, and virtual return.
        let mut sb = FuncBuilder::new(
            step_id,
            Signature {
                arguments: vec![t_u32],
                result: t_opt_slice,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let n = sb.param(t_u32, OriginId(0));
        let b_none = sb.block();
        let b_rec = sb.block();
        let b_norm = sb.block();
        let b_unw = sb.block();
        let b_is_none = sb.block();
        let b_is_some = sb.block();
        sb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: n,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_none)],
                default: BlockTarget::bare(b_rec),
            },
        );
        let none_v = sb.op(
            b_none,
            OpKind::Const(ConstTree::Variant {
                variant: 0,
                fields: Vec::new(),
            }),
            t_opt_slice,
            OriginId(0),
        );
        sb.terminate(b_none, RTerm::Return(Some(none_v)));

        let sub = sb.invoke_op(
            b_rec,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![n],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_opt_slice,
            OriginId(0),
            BlockTarget::bare(b_norm),
            BlockTarget::bare(b_unw),
        );
        sb.terminate(b_unw, RTerm::Throw(None));
        let discr = sb.op(b_norm, OpKind::Discriminant(sub), t_u32, OriginId(0));
        sb.terminate(
            b_norm,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, b_is_none)],
                default: BlockTarget::bare(b_is_some),
            },
        );
        let empty_sl = sb.op(
            b_is_none,
            OpKind::Const(ConstTree::Slice(Vec::new())),
            t_ref_slice,
            OriginId(0),
        );
        let some_empty = sb.op(
            b_is_none,
            OpKind::Aggregate {
                ty: t_opt_slice,
                variant: 1,
                active_field: None,
                fields: vec![empty_sl],
            },
            t_opt_slice,
            OriginId(0),
        );
        sb.terminate(b_is_none, RTerm::Return(Some(some_empty)));

        let sl = sb.op(
            b_is_some,
            OpKind::Field {
                base: sub,
                variant: Some(1),
                field: 0,
            },
            t_ref_slice,
            OriginId(0),
        );
        let ret_some = sb.op(
            b_is_some,
            OpKind::Aggregate {
                ty: t_opt_slice,
                variant: 1,
                active_field: None,
                fields: vec![sl],
            },
            t_opt_slice,
            OriginId(0),
        );
        sb.terminate(b_is_some, RTerm::Return(Some(ret_some)));
        let step_func = sb.finish();

        // Escaping caller materializing canonical `null` / `{ $b, $o, $l }`.
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 82,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_opt_slice,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let ex = eb.param(t_u32, OriginId(0));
        let eres = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![ex],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_opt_slice,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eres)));
        let esc_func = eb.finish();

        let step_js = render_and_verify_func(
            "next_slice",
            &step_func,
            &interns,
            Some(&abi),
            Some(&step_sig),
        );
        assert!(
            step_js.contains("try {"),
            "Invoke must stay inside try:\n{step_js}"
        );
        assert!(
            step_js.contains("!== $se"),
            "must capture spills under !== $se:\n{step_js}"
        );
        assert!(
            step_js.contains("return $se;"),
            "None must return $se:\n{step_js}"
        );
        assert!(
            !step_js.contains("$b:"),
            "unboxed NicheProduct callee must emit ZERO slice object literals:\n{step_js}"
        );

        let esc_js = render_and_verify_func("esc_slice", &esc_func, &interns, Some(&abi), None);
        assert!(
            esc_js.contains("=== $se"),
            "escaping caller must branch on === $se:\n{esc_js}"
        );
        assert!(
            esc_js.contains("null"),
            "NullNiche escaping caller must materialize null:\n{esc_js}"
        );
        assert!(
            esc_js.contains("$b:"),
            "escaping caller must materialize slice object:\n{esc_js}"
        );
    }

    #[test]
    fn track_b_slice_result_lowers_unboxed_and_escaping_callers_and_passes_verify_ast() {
        let mut interns = Interns::new();
        let s_get = interns.intern_str("as_slice");

        let t_u32 = TypeId(1);
        let t_slice = TypeId(2);
        let t_ref_slice = TypeId(3);
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.int = Some(IntFacts {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        });
        interns.types.insert(u32_d);
        let mut sl_d = TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_u32),
            layout: LayoutFacts::unknown(false),
            js: base_facts(t_slice),
        };
        sl_d.js.is_indirect = true;
        interns.types.insert(sl_d);
        let mut ref_sl_d = TypeDescriptor {
            id: t_ref_slice,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_ref_slice),
        };
        ref_sl_d.js.pointer_form = Some(super::PointerForm::FatSlice);
        interns.types.insert(ref_sl_d);

        let get_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 90,
            },
            instantiation: 0,
        };
        let get_sig = FlatSig {
            params: vec![None],
            result: Some(FlatResult::slice_result(t_ref_slice, true)),
            spill: 1,
            returns_out_field: false,
        };
        let abi =
            AbiPlan::for_target_test(get_id, JsName::new("as_slice".to_owned()), get_sig.clone());

        let mut gb = FuncBuilder::new(
            get_id,
            Signature {
                arguments: vec![t_u32],
                result: t_ref_slice,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = gb.param(t_u32, OriginId(0));
        let sl = gb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Slice(Vec::new())),
            t_ref_slice,
            OriginId(0),
        );
        gb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
        let get_func = gb.finish();

        // Unboxed caller reading `.len()` with zero slice object allocation.
        let mut ub = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 91,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let ux = ub.param(t_u32, OriginId(0));
        let usl = ub.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_id,
                    link_name: s_get,
                },
                args: vec![ux],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_slice,
            OriginId(0),
        );
        let ulen = ub.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
                v: usl,
                ty: t_ref_slice,
            },
            t_u32,
            OriginId(0),
        );
        ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ulen)));
        let unboxed_func = ub.finish();

        // Escaping caller materializing `{ $b, $o: 0, $l }` once.
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 92,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_ref_slice,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let ex = eb.param(t_u32, OriginId(0));
        let esl = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_id,
                    link_name: s_get,
                },
                args: vec![ex],
                track_caller: super::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_slice,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(esl)));
        let escaping_func = eb.finish();

        let callee_js =
            render_and_verify_func("as_slice", &get_func, &interns, Some(&abi), Some(&get_sig));
        assert!(
            callee_js.contains("$r1 ="),
            "zero-offset slice callee must write len to $r1:\n{callee_js}"
        );
        assert!(
            !callee_js.contains("$r2"),
            "zero-offset slice callee must not use $r2:\n{callee_js}"
        );

        let unboxed_js =
            render_and_verify_func("read_len", &unboxed_func, &interns, Some(&abi), None);
        assert!(
            !unboxed_js.contains("$b:"),
            "unboxed slice caller must not allocate a slice object:\n{unboxed_js}"
        );

        let esc_js =
            render_and_verify_func("escape_slice", &escaping_func, &interns, Some(&abi), None);
        assert!(
            esc_js.contains("$b:") && esc_js.contains("$o: 0") && esc_js.contains("$l:"),
            "escaping zero-offset slice caller must materialize canonical slice with $o: 0:\n{esc_js}"
        );
    }
}
